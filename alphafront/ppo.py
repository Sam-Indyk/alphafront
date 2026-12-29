"""PPO updates, with the guards polytopia-zero needed.

Two penalties keep exploration alive. The entropy floor acts on each head's
entropy as a share of what its legal options allow, because a healthy total can
hide one dead head. The action floor acts on every legal type's probability,
because a healthy type head can still hide one dead type.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .batch import Policy
from .net import HEADS
from .rollout import Rollout


@dataclass
class PPOConfig:
    lr: float = 3e-4
    clip: float = 0.2
    epochs: int = 2
    minibatch: int = 256           # decisions; whole games' seats stay together
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    entropy_floor: float = 0.3
    entropy_floor_coef: float = 0.5
    action_floor: float = 0.005
    action_floor_coef: float = 0.05
    max_grad_norm: float = 0.5
    # Stops the update once the policy has moved this far from the one that
    # played the games. 0 turns it off.
    target_kl: float = 0.03
    amp: bool = False              # bf16 on CUDA


class PPO:
    def __init__(self, policy: Policy, cfg: PPOConfig, rng: np.random.Generator):
        self.policy, self.net, self.cfg, self.rng = policy, policy.net, cfg, rng
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)

    def minibatches(self, roll: Rollout):
        order, size = self.rng.permutation(len(roll.steps)), np.diff(roll.first)
        group, n = [], 0
        for i in order:
            group.append(i)
            n += size[i]
            if n >= self.cfg.minibatch:
                yield group
                group, n = [], 0
        if n >= self.cfg.minibatch / 4 or n and len(roll) < self.cfg.minibatch:
            yield group

    def update(self, roll: Rollout) -> dict[str, float]:
        cfg, net, device = self.cfg, self.net, self.policy.device
        net.train()
        move = lambda a: torch.from_numpy(a).to(device)
        returns, adv, old = move(roll.returns), move(roll.advantage), move(roll.logp)
        net.value.update_stats(returns)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        logs: dict[str, list[float]] = {}
        log = lambda k, v: logs.setdefault(k, []).append(
            float(v.detach() if torch.is_tensor(v) else v))
        stop = False
        for _ in range(cfg.epochs):
            for group in self.minibatches(roll):
                rows = np.concatenate([np.arange(roll.first[i], roll.first[i + 1])
                                       for i in group])
                at = move(rows)
                out = self.policy.score([roll.steps[i] for i in group],
                                        roll.choice[rows], amp=cfg.amp)
                change = out["logp"].float() - old[at]
                ratio = change.exp()
                kl = float((ratio - 1 - change).mean().detach())
                log("kl", kl)
                if cfg.target_kl and kl > cfg.target_kl:
                    stop = True
                    break
                a = adv[at]
                policy = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                value = (out["value"] - net.value.normalise(returns[at])).pow(2).mean()
                entropy = out["entropy"].float()
                floor = 0.0
                for k, name in enumerate(HEADS):
                    free = out["room"][:, k] > 0        # had more than one option
                    if bool(free.any()):
                        part = (entropy[free, k] / out["room"][free, k]).mean()
                        floor = floor + torch.relu(cfg.entropy_floor - part) ** 2
                        log(f"entropy_{name}", part)
                legal = out["type_mask"].float()
                short = torch.relu(math.log(cfg.action_floor) - out["type_logp"]) * legal
                starved = (short.sum(-1) / legal.sum(-1).clamp(min=1)).mean()
                loss = (policy + cfg.value_coef * value
                        - cfg.entropy_coef * entropy.sum(-1).mean()
                        + cfg.entropy_floor_coef * floor
                        + cfg.action_floor_coef * starved)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                if not torch.isfinite(norm):
                    raise FloatingPointError("the gradient is not finite")
                self.opt.step()
                log("policy_loss", policy), log("value_loss", value)
                log("clipped", ((ratio - 1).abs() > cfg.clip).float().mean())
                log("starved", starved), log("grad_norm", norm)
            if stop:
                break
        spread = roll.returns.var()
        logs["explained"] = [1 - (roll.returns - roll.value).var() / spread if spread > 0 else 0]
        logs["updates"] = [len(logs.get("policy_loss", []))]
        return {k: round(float(np.mean(v)), 5) for k, v in logs.items()}
