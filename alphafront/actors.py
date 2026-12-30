"""Runs the Node processes that play the games. See `env/src/actor.ts`."""
from __future__ import annotations

import json
import os
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DTYPES = {"f4": np.float32, "i4": np.int32, "u1": np.uint8}


@dataclass
class LobbyConfig:
    """The games an actor plays. Field names match `ActorConfig` in TypeScript."""

    seats: int = 5
    learners: int = 5          # seats 0..learners-1 are ours, `field` plays the rest
    field: str = "random"
    map: str = "world"
    compact: bool = True
    minutes: float = 2
    tribes: int = 20


def command() -> list[str]:
    """How to run TypeScript here, without the shell launchers `af` and `af.cmd`."""
    exe = ROOT / ".tools/node" / ("node.exe" if os.name == "nt" else "bin/node")
    return [str(exe) if exe.exists() else "node",
            str(ROOT / "openfront/node_modules/tsx/dist/cli.mjs"),
            "--tsconfig", str(ROOT / "env/tsconfig.json"),
            str(ROOT / "env/src/actor.ts")]


class Actor:
    def __init__(self, lobby: LobbyConfig, games: int, first_seed: int,
                 stride: int = 1, count: int = 0):
        cfg = {**asdict(lobby), "games": games, "firstSeed": first_seed,
               "stride": stride, "count": count}
        self.proc = subprocess.Popen(command() + [json.dumps(cfg)], cwd=ROOT,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.spec = self.receive()[0]["spec"]

    def _read(self, n: int) -> bytes:
        data = self.proc.stdout.read(n)
        if len(data) != n:
            raise RuntimeError(f"a game process stopped (exit code {self.proc.wait()}); "
                               "its error is printed above")
        return data

    def receive(self) -> tuple[dict, dict[str, np.ndarray]]:
        head, body = struct.unpack("<II", self._read(8))
        header = json.loads(self._read(head))
        data = self._read(body)
        arrays, at = {}, 0
        for name, dtype, shape in header.pop("arrays"):
            n = int(np.prod(shape))
            a = np.frombuffer(data, DTYPES[dtype], n, at).reshape(shape)
            arrays[name] = a
            at += -(-a.nbytes // 8) * 8
        return header, arrays

    def send(self, choices: np.ndarray) -> None:
        data = np.ascontiguousarray(choices, dtype=np.int32).tobytes()
        self.proc.stdin.write(struct.pack("<I", len(data)) + data)
        self.proc.stdin.flush()

    def close(self) -> None:
        """Ends the process. Closing its input is the normal way to stop it."""
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        self.proc.stdout.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


@dataclass
class Table:
    """One game's observation. `obs` holds the arrays `tableArrays` lists."""

    key: tuple[int, int, int]      # actor, table, seed
    cols: int
    rows: int
    seats: list[int]
    obs: dict[str, np.ndarray]


class ActorPool:
    """Several actors stepped together: every game waits for one batch."""

    def __init__(self, lobby: LobbyConfig, actors: int, games: int,
                 first_seed: int, count: int = 0):
        """`games` run at once in each actor. `count` in all, or endless if 0."""
        actors = min(actors, count) if count else actors
        self.actors: list[Actor] = []
        self.threads = ThreadPoolExecutor(actors)
        try:
            share = lambda i: len(range(i, count, actors))
            self.actors = list(self.threads.map(
                lambda i: Actor(lobby, games, first_seed + i, actors,
                                share(i) if count else 0), range(actors)))
        except BaseException:
            self.close()
            raise
        self.spec = self.actors[0].spec
        self.done = [False] * actors
        self._sizes = [0] * actors

    def observe(self) -> tuple[list[Table], list[dict]]:
        """The next observation of every game, and how seats' games ended."""
        live = [i for i, d in enumerate(self.done) if not d]
        frames = self.threads.map(lambda i: self.actors[i].receive(), live)
        tables, endings = [], []
        for i, (header, arrays) in zip(live, frames):
            endings += [{**e, "key": (i, e["table"], e["seed"])} for e in header["endings"]]
            self.done[i] = not header["tables"]
            self._sizes[i] = sum(len(t["seats"]) for t in header["tables"])
            by_table: dict[str, dict] = {}
            for name, a in arrays.items():
                t, short = name.split("/")
                by_table.setdefault(t, {})[short] = a
            tables += [Table((i, t["table"], t["seed"]), t["cols"], t["rows"],
                             t["seats"], by_table[str(t["table"])])
                       for t in header["tables"]]
        return tables, endings

    def act(self, choices: np.ndarray) -> None:
        """One row per seat, in the order `observe` listed them."""
        at = 0
        for i, actor in enumerate(self.actors):
            if not self.done[i]:
                actor.send(choices[at:at + self._sizes[i]])
                at += self._sizes[i]
        if at != len(choices):
            raise ValueError(f"{len(choices)} choices for {at} seats")

    def close(self) -> None:
        for a in self.actors:
            a.close()
        self.threads.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
