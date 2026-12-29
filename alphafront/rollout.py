"""Plays games with the learner's network and prepares them for training."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .actors import ActorPool, Table
from .batch import Policy, Step, compact, view


@dataclass
class RewardConfig:
    gamma: float = 0.999          # one decision a second
    lam: float = 0.95
    # Final reward: 2 * share of rivals outplaced - 1, blended toward +1 for a
    # win and -1 for anything else as win_weight goes to 1.
    win_weight: float = 0.0
    # Pays for land as it is gained and takes it back at the end, so it adds
    # nothing to what the best policy is (potential-based shaping).
    land_shaping: float = 0.0


@dataclass
class Rollout:
    """`steps[i]` holds the seats of rows first[i] to first[i + 1]."""

    steps: list[Step]
    first: np.ndarray
    choice: np.ndarray
    logp: np.ndarray
    value: np.ndarray
    advantage: np.ndarray
    returns: np.ndarray
    # Finished games of the learner's seats, with the opponent's id or None.
    endings: list[dict] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.choice)


class Collector:
    """Steps a pool. Games carry over from one `collect` to the next.

    In some games a past snapshot plays some seats; those are not trained on.
    """

    def __init__(self, pool: ActorPool, policy: Policy, league, reward: RewardConfig,
                 rng: np.random.Generator, seats: int, amp: bool = False):
        self.pool, self.policy, self.league = pool, policy, league
        self.reward, self.rng, self.seats, self.amp = reward, rng, seats, amp
        self.rivals: dict[tuple, tuple[int | None, set[int]]] = {}
        self.tables, _ = pool.observe()

    def _rival(self, table: Table) -> tuple[int | None, set[int]]:
        """The snapshot in this game, if any, and the seats it plays."""
        if table.key not in self.rivals:
            member = self.league.draw(self.rng) if self.seats > 1 else None
            taken: set[int] = set()
            if member is not None:
                k = int(self.rng.integers(1, self.seats))
                taken = set(self.rng.permutation(self.seats)[:k].tolist())
            self.rivals[table.key] = (member, taken)
        return self.rivals[table.key]

    def _choose(self, keep: bool):
        """Choices for every seat, and the learner's part of them."""
        offsets = np.cumsum([0] + [len(t.seats) for t in self.tables])
        choices = np.zeros((offsets[-1], 7), np.int64)
        groups: dict[int | None, list] = defaultdict(list)
        for t, at in zip(self.tables, offsets):
            member, taken = self._rival(t)
            for who, theirs in ((None, False), (member, True)):
                rows = [i for i, s in enumerate(t.seats) if (s in taken) == theirs]
                if rows:
                    groups[who].append((t, at, rows))
        mine = None
        for who, parts in groups.items():
            if who is not None and not keep:
                continue
            policy = self.policy if who is None else self.league.policy(who)
            policy.net.eval()
            c, logp, value, steps = policy.act([view(t, rows) for t, _, rows in parts],
                                               amp=self.amp)
            choices[np.concatenate([at + np.array(rows) for _, at, rows in parts])] = c
            if who is None:
                mine = (parts, c, logp, value, steps)
        return choices, mine

    def collect(self, length: int) -> Rollout:
        cfg = self.reward
        steps, choice, logp, value, land, tails = [], [], [], [], [], defaultdict(list)
        first, endings, final = [0], [], {}
        for _ in range(length):
            choices, mine = self._choose(keep=True)
            if mine is not None:
                parts, c, lp, v, narrowed = mine
                for (t, _, rows), s in zip(parts, narrowed):
                    for j, i in enumerate(rows):
                        tails[(t.key, t.seats[i])].append(first[-1] + j)
                        land.append(float(t.obs["land"][i]))
                    steps.append(compact(s))
                    first.append(first[-1] + len(rows))
                choice.append(c), logp.append(lp), value.append(v)
            self.pool.act(choices)
            self.tables, ended = self.pool.observe()
            for e in ended:
                member, taken = self.rivals[e["key"]]
                if e["seat"] not in taken:
                    final[(e["key"], e["seat"])] = e
                    endings.append({**e, "rival": member})
        live = {t.key for t in self.tables}
        self.rivals = {k: r for k, r in self.rivals.items() if k in live}
        self.league.release({member for member, _ in self.rivals.values()})

        if not choice:
            raise RuntimeError("no learner seat was alive in this rollout")
        value, land = np.concatenate(value).astype(np.float64), np.array(land)
        # Games still running are valued from where they stand.
        ahead: dict[tuple, tuple[float, float]] = {}
        _, mine = self._choose(keep=False)
        if mine is not None:
            parts, _, _, v, _ = mine
            at = 0
            for t, _, rows in parts:
                for i in rows:
                    ahead[(t.key, t.seats[i])] = (float(v[at]), float(t.obs["land"][i]))
                    at += 1
        adv = np.zeros_like(value)
        for key, rows in tails.items():
            end = final.get(key)
            if end is not None:
                place, won = 2 * end["score"] - 1, 1.0 if end["won"] else -1.0
                last = (1 - cfg.win_weight) * place + cfg.win_weight * won
                next_value, next_land = 0.0, 0.0
            else:
                last, (next_value, next_land) = 0.0, ahead[key]
            run, reward = 0.0, last
            for i in reversed(rows):
                reward += cfg.land_shaping * (cfg.gamma * next_land - land[i])
                delta = reward + cfg.gamma * next_value - value[i]
                run = delta + cfg.gamma * cfg.lam * run
                adv[i], next_value, next_land, reward = run, value[i], land[i], 0.0
        return Rollout(steps, np.array(first), np.concatenate(choice),
                       np.concatenate(logp), value.astype(np.float32),
                       adv.astype(np.float32), (adv + value).astype(np.float32), endings)
