"""Sizes a training run for this machine, by running it.

    python -m alphafront.benchmark --config configs/ranked.json --write configs/ranked-here.json

It tries numbers of game processes and games, keeps the pair that plays
fastest, then tries bigger networks at that size. It picks the biggest network
that learns no slower than the games are played: past that point a bigger
network costs experience, which made polytopia-zero's runs worse.

Games are timed near their start, so later play is slower than these numbers.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .net import NetConfig
from .train import TrainConfig, Trainer, read_config

NETS = {"small": NetConfig(64, 32, 2, 1), "medium": NetConfig(128, 64, 3, 2),
        "large": NetConfig(256, 96, 3, 3), "huge": NetConfig(384, 160, 3, 4)}


def measure(cfg: TrainConfig, device: str, length: int, learn: bool) -> dict:
    """Decisions per second of play, and of learning, after a short warm-up."""
    cfg = copy.deepcopy(cfg)
    cfg.length = length
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as d:
        run = Trainer(cfg, Path(d), device)
        try:
            run.collector.collect(2)
            t = time.perf_counter()
            roll = run.collector.collect(length)
            played = time.perf_counter() - t
            out = {"actors": cfg.actors, "games": cfg.games, "play": len(roll) / played}
            if learn:
                run.ppo.cfg.target_kl = 0        # so that no epoch is cut short
                t = time.perf_counter()
                run.ppo.update(roll)
                out["learn"] = len(roll) / (time.perf_counter() - t)
                out["weights"] = sum(p.numel() for p in run.policy.net.parameters())
            if cuda:
                out["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            return out
        finally:
            run.close()


def attempt(cfg, device, length, learn, name) -> dict | None:
    try:
        r = measure(cfg, device, length, learn)
    except torch.OutOfMemoryError:
        print(f"  {name}: does not fit on the GPU", flush=True)
        return None
    rate = f"plays {r['play']:.0f} decisions/s"
    if learn:
        rate += f", learns {r['learn']:.0f}/s, {r['weights'] / 1e6:.1f}M weights"
    if "gpu_gb" in r:
        rate += f", {r['gpu_gb']} GB"
    print(f"  {name}: {rate}", flush=True)
    return r


def choose_net(results: dict[str, dict]) -> str:
    """The biggest network that keeps up with play, or else the smallest."""
    keeps_up = [n for n, r in results.items() if r["learn"] >= r["play"]]
    return (max if keeps_up else min)(keeps_up or results,
                                      key=lambda n: results[n]["weights"])


def main() -> None:
    cores = os.cpu_count() or 1
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--write", help="save the config with the sizes it picked")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--actors", type=int, nargs="+",
                   default=sorted({max(1, cores // 2), max(1, cores - 1)}))
    p.add_argument("--games", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--nets", nargs="+", choices=NETS, default=list(NETS))
    p.add_argument("--length", type=int, default=8, help="decisions per seat timed")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = read_config(a.config, a.set)
    where = torch.cuda.get_device_name() if a.device.startswith("cuda") else "the CPU"
    print(f"{cores} cores, network on {where}\nGames, with the smallest network:")
    cfg.net = NETS[a.nets[0]]
    best = None
    for actors in a.actors:
        last = 0.0
        for games in a.games:
            cfg.actors, cfg.games = actors, games
            r = attempt(cfg, a.device, a.length, False,
                        f"{actors} processes x {games} games")
            if r and (best is None or r["play"] > 1.05 * best["play"]):
                best = r
            # More games in a process only helps until its core is busy.
            if not r or r["play"] < 1.05 * last:
                break
            last = r["play"]
    if best is None:
        raise SystemExit("no size fits on this machine")
    cfg.actors, cfg.games = best["actors"], best["games"]

    print(f"Networks, with {cfg.actors} processes x {cfg.games} games:")
    results = {}
    for name in a.nets:
        cfg.net = NETS[name]
        r = attempt(cfg, a.device, a.length, True, name)
        if r is None:
            break
        results[name] = r
        if r["learn"] < r["play"] / 4:
            break                        # bigger ones can only be slower
    if not results:
        raise SystemExit("no network fits at that size; try fewer --games")
    pick = choose_net(results)
    cfg.net, r = NETS[pick], results[pick]
    each = 1 / (1 / r["play"] + 1 / r["learn"])
    print(f"Picked: {pick} network, {cfg.actors} processes x {cfg.games} games, "
          f"about {each * 3600 / 1e6:.1f} million decisions an hour")
    if r["learn"] < r["play"]:
        print("Learning is the slow part even so; a faster GPU would help most.")
    if a.write:
        Path(a.write).write_text(json.dumps(asdict(cfg), indent=2) + "\n")
        print(f"wrote {a.write}")


if __name__ == "__main__":
    main()
