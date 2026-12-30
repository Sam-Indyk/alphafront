"""Turns games' observations into tensors, and keeps what training needs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .actors import Table
from .net import CELL

WORLD = ("players", "relations", "cells", "shares")


@dataclass
class Step:
    """Some seats of one game at one moment, with the masks of what they chose."""

    cols: int
    rows: int
    world: dict[str, np.ndarray]
    seats: dict[str, np.ndarray]      # one row per seat


def view(table: Table, which: list[int]) -> Step:
    """The seats of a table at positions `which`, before they have chosen."""
    o = table.obs
    world = {k: o[k] for k in WORLD + ("pairs", "owners", "globals")}
    seats = {k: o[k][which] for k in ("row", "self", "type_mask", "player_mask",
                                      "cell_mask", "own", "own_at", "own_count")}
    return Step(table.cols, table.rows, world, seats)


class Masks:
    """Finds a chosen type's masks among those the actor sent."""

    def __init__(self, spec: dict):
        types = spec["types"]
        slot = lambda key: np.array([spec[key].index(t) if t in spec[key] else -1
                                     for t in types])
        self.player, self.cell, self.own = (
            slot("playerTypes"), slot("cellTypes"), slot("ownTypes"))

    def narrow(self, step: Step, kinds: np.ndarray) -> Step:
        """The same step holding only the masks for the types chosen."""
        s, i = step.seats, np.arange(len(kinds))

        def take(name, slots):
            k = slots[kinds]
            a = s[name][i, k]
            a[k < 0] = 0
            return a

        seats = {k: s[k] for k in ("row", "self", "type_mask")}
        seats["player_mask"] = take("player_mask", self.player)
        seats["cell_mask"] = take("cell_mask", self.cell)
        for name in ("own", "own_at", "own_count"):
            seats[name] = take(name, self.own)
        return Step(step.cols, step.rows, step.world, seats)


def compact(step: Step) -> Step:
    """Half precision for storage; the values stay near [0, 1.5]."""
    # Copies free the frame, which holds every type's masks.
    world = {k: a.astype(np.float16) if a.dtype == np.float32 else a.copy()
             for k, a in step.world.items()}
    seats = {k: a.astype(np.float16) if a.dtype == np.float32 else a.copy()
             for k, a in step.seats.items()}
    world["owners"] = world["owners"].astype(np.int16)      # rows, not tiles
    return Step(step.cols, step.rows, world, seats)


def _pad(arrays: list[np.ndarray], rows: int) -> np.ndarray:
    out = np.zeros((len(arrays), rows, *arrays[0].shape[1:]), arrays[0].dtype)
    for o, a in zip(out, arrays):
        o[:len(a)] = a
    return out


def _maps(steps, arrays, H, W) -> np.ndarray:
    """cells x F per game, to games x F x H x W."""
    out = np.zeros((len(arrays), arrays[0].shape[1], H, W), arrays[0].dtype)
    for o, a, s in zip(out, arrays, steps):
        o[:, :s.rows, :s.cols] = a.T.reshape(-1, s.rows, s.cols)
    return out


def collate(steps: list[Step], device="cpu") -> dict[str, torch.Tensor]:
    """The part of a batch that does not depend on the chosen types."""
    P = max(len(s.world["players"]) for s in steps)
    # A multiple of 8 so that halving the map loses no edge.
    H = -(-max(s.rows for s in steps) // 8) * 8
    W = -(-max(s.cols for s in steps) // 8) * 8
    n = [len(s.seats["row"]) for s in steps]
    game = np.repeat(np.arange(len(steps)), n)
    row = np.concatenate([s.seats["row"] for s in steps])
    R = steps[0].world["relations"].shape[1]
    mine_to, to_mine = (np.zeros((len(row), P, R), np.float32) for _ in range(2))
    at = 0
    for s in steps:
        (src, dst), rel = s.world["pairs"].T, s.world["relations"]
        for r in s.seats["row"]:
            out, into = src == r, dst == r
            mine_to[at, dst[out]] = rel[out]
            to_mine[at, src[into]] = rel[into]
            at += 1
    on_map = np.zeros((len(steps), 1, H, W), np.float32)
    present = np.zeros((len(steps), P), bool)
    for i, s in enumerate(steps):
        on_map[i, :, :s.rows, :s.cols] = 1
        present[i, :len(s.world["players"])] = True
    b = {
        "players": _pad([s.world["players"] for s in steps], P),
        "pairs": np.concatenate([s.world["pairs"] + i * P for i, s in enumerate(steps)]),
        "relations": np.concatenate([s.world["relations"] for s in steps]),
        "cells": _maps(steps, [s.world["cells"] for s in steps], H, W),
        "shares": _maps(steps, [s.world["shares"] for s in steps], H, W),
        "owners": _maps(steps, [s.world["owners"] for s in steps], H, W),
        "globals": np.stack([s.world["globals"] for s in steps]),
        "on_map": on_map, "present": present, "game": game, "row": row,
        "mine_to": mine_to, "to_mine": to_mine,
        "self": np.concatenate([s.seats["self"] for s in steps]),
        "type_mask": np.concatenate([s.seats["type_mask"] for s in steps]) > 0,
    }
    return to_torch(b, device)


def collate_masks(steps: list[Step], P: int, H: int, W: int, device="cpu"):
    """The masks of narrowed steps, padded to the batch from `collate`."""
    n = sum(len(s.seats["row"]) for s in steps)
    players = np.zeros((n, P), bool)
    cells = np.zeros((n, H, W), bool)
    at = 0
    own_at = np.concatenate([s.seats["own_at"] for s in steps]).copy()
    for s in steps:
        k = len(s.seats["row"])
        mask = s.seats["player_mask"]
        players[at:at + k, :mask.shape[1]] = mask > 0
        bits = np.unpackbits(s.seats["cell_mask"], axis=1, count=s.rows * s.cols)
        cells[at:at + k, :s.rows, :s.cols] = bits.reshape(k, s.rows, s.cols)
        spot = own_at[at:at + k, :, 0]
        own_at[at:at + k, :, 0] = np.where(spot < 0, -1, repad(spot, s.cols, W))
        at += k
    count = np.concatenate([s.seats["own_count"] for s in steps])
    own = np.concatenate([s.seats["own"] for s in steps])
    return to_torch({
        "player_mask": players, "cell_mask": cells.reshape(n, -1), "own": own,
        "own_at": own_at,
        "own_mask": np.arange(own.shape[1])[None] < count[:, None]}, device)


def repad(cell: np.ndarray, was: int, now: int) -> np.ndarray:
    """A cell's index after the map's width changes from `was` to `now`."""
    return cell // was * now + cell % was


def to_torch(arrays: dict[str, np.ndarray], device) -> dict[str, torch.Tensor]:
    out = {}
    for k, a in arrays.items():
        t = torch.from_numpy(a)
        t = t.float() if t.is_floating_point() else t if t.dtype == torch.bool else t.long()
        out[k] = t.to(device, non_blocking=True)
    return out


class Policy:
    """A network answering for seats of many games at once."""

    def __init__(self, net, device="cpu"):
        self.net, self.device = net, device
        self.masks = Masks(net.spec)

    @torch.no_grad()
    def act(self, steps: list[Step], greedy: bool = False, amp: bool = False):
        """(choices as the actors read them, log-probs, values, narrowed steps)"""
        b = collate(steps, self.device)
        H, W = b["cells"].shape[-2:]
        narrowed: list[Step] = []

        def masks(kind):
            kinds = kind.cpu().numpy()
            at = 0
            for s in steps:
                k = len(s.seats["row"])
                narrowed.append(self.masks.narrow(s, kinds[at:at + k]))
                at += k
            return collate_masks(narrowed, b["players"].shape[1], H, W, self.device)

        with autocast(self.device, amp):
            out = self.net(b, masks, greedy=greedy)
        choice = out["choice"].cpu().numpy()
        cols = np.repeat([s.cols for s in steps], [len(s.seats["row"]) for s in steps])
        choice[:, CELL] = repad(choice[:, CELL], W, cols)
        value = self.net.value.denormalise(out["value"])
        return choice, out["logp"].cpu().numpy(), value.cpu().numpy(), narrowed

    def score(self, steps: list[Step], choice: np.ndarray, amp: bool = False) -> dict:
        """Log-probs, entropies and values of choices already made."""
        b = collate(steps, self.device)
        H, W = b["cells"].shape[-2:]
        m = collate_masks(steps, b["players"].shape[1], H, W, self.device)
        cols = np.repeat([s.cols for s in steps], [len(s.seats["row"]) for s in steps])
        choice = choice.copy()
        choice[:, CELL] = repad(choice[:, CELL], cols, W)
        with autocast(self.device, amp):
            out = self.net(b, lambda _: m, torch.from_numpy(choice).long().to(self.device))
        return {**out, "type_mask": b["type_mask"]}


def autocast(device, on: bool):
    kind = torch.device(device).type
    return torch.autocast(kind, dtype=torch.bfloat16, enabled=on and kind == "cuda")
