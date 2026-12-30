"""Past versions of the network, kept as opponents."""
from __future__ import annotations

import copy

import numpy as np

from .batch import Policy


class League:
    def __init__(self, net, device, share: float = 0.25, size: int = 8):
        """`share` of games have a snapshot in some seats; keeps `size` of them."""
        self.net, self.device, self.share, self.size = net, device, share, size
        self.members: dict[int, dict] = {}      # by the iteration it was taken
        self._ready: dict[int, Policy] = {}

    def add(self, iteration: int) -> None:
        state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        self.members[iteration] = {"state": state, "score": 0.5, "games": 0}
        if len(self.members) > self.size:
            # Drop whichever sits closest to its neighbours, keeping the first
            # and the newest, so that the pool stays spread over the run.
            ids = sorted(self.members)
            gaps = [ids[i + 1] - ids[i - 1] for i in range(1, len(ids) - 1)]
            drop = ids[1 + int(np.argmin(gaps))] if gaps else ids[0]
            self.members.pop(drop)

    def joins(self, rng: np.random.Generator) -> bool:
        """Whether snapshots play in a new game."""
        return bool(self.members) and rng.random() < self.share

    def draw(self, rng: np.random.Generator) -> int:
        """A snapshot for one seat, mostly ones that are an even match."""
        ids = sorted(self.members)
        p = np.array([self.members[i]["score"] for i in ids])
        weight = p * (1 - p) + 0.05
        member = int(rng.choice(ids, p=weight / weight.sum()))
        self.policy(member)                     # so it outlasts being dropped
        return member

    def policy(self, member: int) -> Policy:
        if member not in self._ready:
            net = copy.deepcopy(self.net)
            net.load_state_dict(self.members[member]["state"])
            self._ready[member] = Policy(net, self.device)
        return self._ready[member]

    def release(self, playing: set[int]) -> None:
        """Frees networks that were dropped and are in no running game."""
        for i in set(self._ready) - set(self.members) - playing:
            del self._ready[i]

    def record(self, endings: list[dict]) -> None:
        """Moves each snapshot's average of how the learner placed in its games."""
        for e in endings:
            for i in e["rivals"]:
                m = self.members.get(i)
                if m is not None:
                    m["games"] += 1
                    m["score"] += (e["score"] - m["score"]) / min(m["games"] + 1, 50)

    def state_dict(self) -> dict:
        return self.members

    def load_state_dict(self, members: dict) -> None:
        self.members, self._ready = members, {}
