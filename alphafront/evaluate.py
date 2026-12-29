"""Plays a saved network against one of the built-in players.

    python -m alphafront.evaluate --net runs/proof/latest.pt --field random --games 200

The network takes one seat and `--field` the rest, so equal strength wins one
game in `seats`. The lobby is the one the network was trained in unless given.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace

import numpy as np
import torch

from .actors import ActorPool, LobbyConfig
from .batch import Policy, view
from .net import FrontNet, NetConfig


def load(path: str, device="cpu") -> tuple[Policy, dict]:
    blob = torch.load(path, map_location=device, weights_only=False)
    net = FrontNet(blob["spec"], NetConfig(**blob["config"]["net"])).to(device).eval()
    net.load_state_dict(blob["model"])
    return Policy(net, device), blob


def play(policy: Policy, lobby: LobbyConfig, games: int, actors: int,
         first_seed: int, at_once: int = 8, greedy: bool = False) -> list[dict]:
    """How each game ended for the network's seat."""
    ends: list[dict] = []
    with ActorPool(lobby, actors, at_once, first_seed, games) as pool:
        if pool.spec != policy.net.spec:
            raise ValueError("this network was trained with other actions or features")
        while True:
            tables, ended = pool.observe()
            ends += ended
            if not tables:
                return ends
            steps = [view(t, list(range(len(t.seats)))) for t in tables]
            pool.act(policy.act(steps, greedy=greedy)[0])


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = wins / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def summary(ends: list[dict]) -> dict:
    n, wins = len(ends), sum(e["won"] for e in ends)
    score = np.array([e["score"] for e in ends])
    return {"games": n, "win_rate": wins / n, "win_95": wilson(wins, n),
            "score": float(score.mean()),
            "score_95": 1.96 * float(score.std(ddof=1)) / math.sqrt(n) if n > 1 else None}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--net", required=True)
    p.add_argument("--field", default="random")
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--actors", type=int, default=3)
    p.add_argument("--first-seed", type=int, default=900_000_000,
                   help="training seeds stay below the default")
    p.add_argument("--map")
    p.add_argument("--greedy", action="store_true", help="always take the likeliest action")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    policy, blob = load(a.net, a.device)
    lobby = replace(LobbyConfig(**blob["config"]["lobby"]), learners=1, field=a.field)
    if a.map:
        lobby = replace(lobby, map=a.map)
    ends = play(policy, lobby, a.games, a.actors, a.first_seed, greedy=a.greedy)
    print(json.dumps({"net": a.net, "iteration": blob["iteration"], "field": a.field,
                      "map": lobby.map, "even": 1 / lobby.seats, **summary(ends)}))


if __name__ == "__main__":
    main()
