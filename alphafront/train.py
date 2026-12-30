"""Trains AlphaFront by self-play.

    python -m alphafront.train --config configs/proof.json --out runs/proof

Run the same command again to carry on from the last save. `--set` changes one
value, such as `--set ppo.lr=1e-4`. Each iteration adds a line to
`<out>/log.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import numpy as np
import torch

from .actors import ActorPool, LobbyConfig
from .batch import Policy
from .checkpoint import load_resumable, save_atomic
from .league import League
from .net import TYPE, FrontNet, NetConfig
from .ppo import PPO, PPOConfig
from .rollout import Collector, RewardConfig


@dataclass
class TrainConfig:
    lobby: LobbyConfig = field(default_factory=LobbyConfig)
    net: NetConfig = field(default_factory=NetConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    iterations: int = 100
    length: int = 32               # decisions per seat in each iteration
    actors: int = 3                # game processes
    games: int = 4                 # at once in each process
    save_every: int = 5
    snapshot_every: int = 10
    snapshot_share: float = 0.25   # of games
    seed: int = 1


def build(cls, values: dict):
    """A config from nested dicts. Unknown names are errors."""
    known = {f.name: f for f in fields(cls)}
    extra = set(values) - set(known)
    if extra:
        raise ValueError(f"{cls.__name__} has no {', '.join(sorted(extra))}")
    made = {}
    for k, v in values.items():
        default = getattr(cls(), k)
        made[k] = build(type(default), v) if is_dataclass(default) else type(default)(v)
    return cls(**made)


def read_config(path: str | None, sets: list[str]) -> TrainConfig:
    values = json.loads(Path(path).read_text()) if path else {}
    for item in sets:
        name, _, text = item.partition("=")
        *parents, last = name.split(".")
        at = values
        for p in parents:
            at = at.setdefault(p, {})
        try:
            at[last] = json.loads(text)
        except json.JSONDecodeError:
            at[last] = text
    return build(TrainConfig, values)


class Trainer:
    def __init__(self, cfg: TrainConfig, out: Path, device: str):
        self.cfg, self.out, self.device = cfg, out, device
        blob = load_resumable(out / "latest.pt", device)
        self.iteration = blob["iteration"] if blob else 0
        self.decisions = blob["decisions"] if blob else 0
        # Games in progress are not saved. Each start plays new seeds instead.
        self.starts = blob["starts"] + 1 if blob else 0
        torch.manual_seed(cfg.seed + self.starts)
        self.rng = np.random.default_rng([cfg.seed, self.starts])
        # Blocks of 100,000 below 80 million; evaluation starts at 90 million,
        # and a game's id has room for eight digits.
        first_seed = 1 + (cfg.seed * 50 + self.starts) % 800 * 100_000
        self.pool = ActorPool(cfg.lobby, cfg.actors, cfg.games, first_seed)
        try:
            if blob and blob["spec"] != self.pool.spec:
                raise ValueError("the checkpoint was made with other actions or features")
            if blob and blob["config"]["net"] != asdict(cfg.net):
                raise ValueError("the checkpoint's network has another shape")
            net = FrontNet(self.pool.spec, cfg.net).to(device)
            self.policy = Policy(net, device)
            self.ppo = PPO(self.policy, cfg.ppo, self.rng)
            self.league = League(net, device, cfg.snapshot_share)
            if blob:
                net.load_state_dict(blob["model"])
                self.ppo.opt.load_state_dict(blob["optimizer"])
                for g in self.ppo.opt.param_groups:
                    g["lr"] = cfg.ppo.lr
                self.league.load_state_dict(blob["league"])
            self.collector = Collector(self.pool, self.policy, self.league, cfg.reward,
                                       self.rng, cfg.lobby.learners, cfg.ppo.amp)
        except BaseException:
            self.pool.close()
            raise

    def step(self) -> dict:
        """One iteration: play, learn, and maybe take a snapshot."""
        t0 = time.time()
        roll = self.collector.collect(self.cfg.length)
        t1 = time.time()
        stats = self.ppo.update(roll)
        t2 = time.time()
        self.iteration += 1
        self.decisions += len(roll)
        self.league.record(roll.endings)
        if self.iteration % self.cfg.snapshot_every == 0:
            self.league.add(self.iteration)
        rivals = [e for e in roll.endings if e["rivals"]]
        types = self.pool.spec["types"]
        mix = Counter(types[i] for i in roll.choice[:, TYPE])
        return {"iteration": self.iteration, "decisions": self.decisions,
                "finished": len(roll.endings),
                "vs_snapshots": round(float(np.mean([e["score"] for e in rivals])), 3)
                if rivals else None,
                "play_s": round(t1 - t0, 2), "learn_s": round(t2 - t1, 2), **stats,
                "mix": {t: round(n / len(roll), 3) for t, n in mix.most_common()}}

    def save(self) -> None:
        save_atomic({"model": self.policy.net.state_dict(),
                     "optimizer": self.ppo.opt.state_dict(),
                     "league": self.league.state_dict(), "spec": self.pool.spec,
                     "config": asdict(self.cfg), "iteration": self.iteration,
                     "decisions": self.decisions, "starts": self.starts},
                    self.out / "latest.pt")

    def close(self) -> None:
        self.pool.close()


def hold(out: Path):
    """Keeps a second trainer out of this directory, until this process ends."""
    f = open(out / "lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"another trainer is already using {out}")
    return f


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config")
    p.add_argument("--out", required=True, help="where this run is kept; resumes if it exists")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg, out = read_config(a.config, a.set), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = hold(out)
    run = Trainer(cfg, out, a.device)
    print(f"{'resuming at' if run.iteration else 'starting at'} iteration {run.iteration} "
          f"of {cfg.iterations} on {a.device}", flush=True)
    try:
        while run.iteration < cfg.iterations:
            line = run.step()
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
            print(" ".join(f"{k}={line.get(k)}" for k in (
                "iteration", "decisions", "finished", "vs_snapshots", "kl", "explained",
                "entropy_type", "play_s", "learn_s")), flush=True)
            if run.iteration % cfg.save_every == 0 or run.iteration == cfg.iterations:
                run.save()
    except KeyboardInterrupt:
        # Mid-update weights are still a valid network; the iteration repeats.
        run.save()
        print(f"stopped and saved at iteration {run.iteration}")
    finally:
        run.close()
        lock.close()


if __name__ == "__main__":
    main()
