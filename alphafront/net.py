"""AlphaFront's network.

One game is encoded once and every seat in it asks its own question:

    players   a token each; relations between them pass messages
    cells     features plus the tokens of the players holding the cell, then a
              small U-Net over the map
    seat      its own token, its relation to every player, the land it holds

The seat then picks an action in steps, each masked to what is legal and each
seeing the steps before it: type, own unit, player or cell, and last the amount,
emoji or chat line. Players and cells are chosen by pointing at them, so one set
of weights serves every map size and lobby size.

`PopArt`, `masked_log_softmax` and `sample_masked` come from polytopia-zero.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e9
# Columns of a choice, as the actor reads them.
TYPE, PLAYER, OWN, CELL, AMOUNT, EMOJI, CHAT = range(7)
HEADS = ("type", "player", "own", "cell", "amount", "emoji", "chat")


@dataclass
class NetConfig:
    dim: int = 64              # player tokens and the seat's state
    channels: int = 32         # map
    depth: int = 2             # times the map is halved
    blocks: int = 1            # residual blocks at each scale
    relation_layers: int = 2


class PopArt(nn.Module):
    """Value head that keeps its output when the scale of its targets moves."""

    def __init__(self, in_features: int, beta: float = 3e-4, eps: float = 1e-4):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)
        self.beta, self.eps = beta, eps
        self.register_buffer("mu", torch.zeros(1))
        self.register_buffer("sigma", torch.ones(1))
        self.register_buffer("nu", torch.ones(1))

    def forward(self, x):
        return self.linear(x).squeeze(-1)

    def denormalise(self, v):
        return v * self.sigma + self.mu

    def normalise(self, v):
        return (v - self.mu) / self.sigma

    @torch.no_grad()
    def update_stats(self, targets):
        mu, sigma = self.mu.clone(), self.sigma.clone()
        self.mu.mul_(1 - self.beta).add_(self.beta * targets.mean())
        self.nu.mul_(1 - self.beta).add_(self.beta * (targets ** 2).mean())
        self.sigma.copy_((self.nu - self.mu ** 2).clamp(min=self.eps).sqrt())
        self.linear.weight.mul_(sigma / self.sigma)
        self.linear.bias.mul_(sigma / self.sigma).add_((mu - self.mu) / self.sigma)


def masked_log_softmax(logits, mask):
    """Log-softmax over `mask`. A row with nothing legal becomes uniform."""
    logits = torch.nan_to_num(logits.float(), nan=NEG_INF, posinf=0.0, neginf=NEG_INF)
    safe = mask | ~mask.any(-1, keepdim=True)
    return torch.log_softmax(logits.masked_fill(~safe, NEG_INF), -1)


def pick(logits, mask, given=None, greedy=False):
    """(index, its log-probability, entropy); samples unless `given`."""
    logp = masked_log_softmax(logits, mask)
    p = logp.exp()
    if given is not None:
        idx = given
    elif greedy:
        idx = p.argmax(-1)
    else:
        idx = torch.multinomial(p, 1).squeeze(-1)
    return idx, logp.gather(-1, idx[:, None]).squeeze(-1), -(p * logp).sum(-1)


def mlp(*sizes: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class CellNorm(nn.Module):
    """Normalises each cell over its channels.

    GroupNorm would average over the map, padding included, so a game's answer
    would depend on the sizes of the other maps in its batch.
    """

    def __init__(self, c: int):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(1, c, 1, 1))

    def forward(self, x):
        return x * self.gain * (x.pow(2).mean(1, keepdim=True) + 1e-4).rsqrt()


class ResBlock(nn.Module):
    def __init__(self, c: int, d: int):
        super().__init__()
        self.conv1, self.conv2 = (nn.Conv2d(c, c, 3, padding=1) for _ in range(2))
        self.norm1, self.norm2 = CellNorm(c), CellNorm(c)
        self.shift = nn.Linear(d, c)

    def forward(self, x, g, on_map):
        h = self.conv1(F.relu(self.norm1(x))) + self.shift(g)[:, :, None, None]
        h = self.conv2(F.relu(self.norm2(h)) * on_map)
        return x + h * on_map


class UNet(nn.Module):
    """Off-map cells are zero before every convolution, like the map's edge."""

    def __init__(self, c: int, d: int, depth: int, blocks: int):
        super().__init__()
        stage = lambda: nn.ModuleList(ResBlock(c, d) for _ in range(blocks))
        self.down = nn.ModuleList(stage() for _ in range(depth + 1))
        self.up = nn.ModuleList(stage() for _ in range(depth))
        self.shrink = nn.ModuleList(nn.Conv2d(c, c, 3, 2, 1) for _ in range(depth))

    def forward(self, x, g, on_map):
        skips = []
        x = x * on_map
        for i, stage in enumerate(self.down):
            for block in stage:
                x = block(x, g, on_map)
            if i < len(self.shrink):
                skips.append((x, on_map))
                on_map = F.max_pool2d(on_map, 2)
                x = self.shrink[i](x) * on_map
        for stage, (skip, on_map) in zip(self.up, reversed(skips)):
            x = skip + F.interpolate(x, scale_factor=2, mode="nearest") * on_map
            for block in stage:
                x = block(x, g, on_map)
        return x


class FrontNet(nn.Module):
    def __init__(self, spec: dict, cfg: NetConfig | None = None):
        super().__init__()
        self.spec, self.cfg = spec, cfg or NetConfig()
        d, c = self.cfg.dim, self.cfg.channels
        size = {k: len(spec[k + "Features"])
                for k in ("player", "relation", "cell", "global", "seat", "own")}
        self.n_types = len(spec["types"])
        # Which heads each type uses: a (types, heads) table of 0 and 1.
        uses = torch.zeros(self.n_types, len(HEADS))
        for i, t in enumerate(spec["types"]):
            uses[i, TYPE] = 1
            for arg in spec["args"][t]:
                uses[i, HEADS.index(arg)] = 1
        self.register_buffer("uses", uses, persistent=False)

        self.globals = mlp(size["global"], d, d)
        self.unclaimed = nn.Parameter(torch.zeros(d))       # row 0 is nobody's land
        self.player_in = mlp(size["player"] + d, d, d)
        self.message = nn.ModuleList(
            mlp(2 * d + size["relation"], d, 2 * d) for _ in range(self.cfg.relation_layers))
        self.absorb = nn.ModuleList(
            mlp(3 * d, d, d) for _ in range(self.cfg.relation_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(self.cfg.relation_layers))

        self.cell_in = nn.Conv2d(size["cell"], c, 3, padding=1)
        self.owner_in = nn.Linear(d, c)
        self.unet = UNet(c, d, self.cfg.depth, self.cfg.blocks)

        # A player as one seat sees it: the relation each way, and "is me".
        self.view = mlp(d + 2 * size["relation"] + 1, d, d)
        self.seat = mlp(3 * d + 2 * c + size["seat"], 2 * d, d)
        self.type_head = mlp(d, d, self.n_types)
        self.value = PopArt(d)

        self.type_embed = nn.Embedding(self.n_types, d)
        self.own_in = mlp(size["own"] + c + d, d, d)
        self.ask = nn.ModuleDict({"own": mlp(2 * d, d, d), "player": mlp(2 * d, d, d),
                                  "cell": mlp(3 * d, d, d)})
        self.cell_key = nn.Conv2d(c, d, 1)
        # Per type: how much a cell being mine, or near mine, counts.
        self.near = nn.Embedding(self.n_types, 2)
        self.last = mlp(3 * d + c, d, d)
        self.amount = nn.Linear(d, spec["amounts"])
        self.emoji = nn.Linear(d, spec["emojis"])
        self.chat = nn.Linear(d, spec["chats"])
        # Start close to uniform over what is legal, whatever the widths.
        for layer in (self.type_head[-1], self.amount, self.emoji, self.chat,
                      *(m[-1] for m in self.ask.values())):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.near.weight)

    # --- encoding -----------------------------------------------------------
    def encode(self, b: dict):
        """`b` is a batch from `batch.collate`: B games, P rows, HxW cells."""
        B, P = b["players"].shape[:2]
        H, W = b["cells"].shape[-2:]
        g = self.globals(b["globals"])
        tok = self.player_in(torch.cat(
            [b["players"], g[:, None].expand(-1, P, -1)], -1)).flatten(0, 1)
        nobody = torch.arange(0, B * P, P, device=tok.device)
        tok = tok.index_add(0, nobody, self.unclaimed.to(tok.dtype).expand(B, -1))
        src, dst = b["pairs"].unbind(-1)
        n_out = torch.zeros(B * P, 1, device=tok.device).index_add(
            0, src, torch.ones(len(src), 1, device=tok.device)).clamp(min=1)
        n_in = torch.zeros(B * P, 1, device=tok.device).index_add(
            0, dst, torch.ones(len(dst), 1, device=tok.device)).clamp(min=1)
        for message, absorb, norm in zip(self.message, self.absorb, self.norms):
            t = norm(tok)
            m = message(torch.cat([t[src], t[dst], b["relations"]], -1)).to(t.dtype)
            to_src, to_dst = m.chunk(2, -1)
            zero = torch.zeros_like(t)
            tok = tok + absorb(torch.cat(
                [t, zero.index_add(0, src, to_src) / n_out,
                 zero.index_add(0, dst, to_dst) / n_in], -1))
        tok = tok.view(B, P, -1)

        # Each cell: who holds it, weighted by how much of it they hold.
        owners, shares = b["owners"], b["shares"]           # B, K, H, W
        held = self.owner_in(tok)
        cells = self.cell_in(b["cells"])
        games = torch.arange(B, device=tok.device)[:, None, None]
        for k in range(owners.shape[1]):
            cells = cells + (held[games, owners[:, k]] * shares[:, k, ..., None]
                             ).permute(0, 3, 1, 2)
        fmap = self.unet(cells, g, b["on_map"])

        game, row = b["game"], b["row"]                     # one per seat
        n = len(game)
        seats = torch.arange(n, device=tok.device)
        mine = ((owners[game] == row[:, None, None, None]) * shares[game]).sum(1)
        view = self.view(torch.cat(
            [tok[game], b["mine_to"], b["to_mine"],
             F.one_hot(row, P).to(tok.dtype)[..., None]], -1))
        f = fmap[game].flatten(2)
        here = (f * mine.flatten(1)[:, None]).sum(-1) / mine.sum((1, 2)).clamp(min=1e-3)[:, None]
        everywhere = f.sum(-1) / b["on_map"][game].sum((1, 2, 3)).clamp(min=1)[:, None]
        others = view.masked_fill(~b["present"][game][..., None], NEG_INF).max(1).values
        state = F.relu(self.seat(torch.cat(
            [tok[game, row], others, g[game], here, everywhere, b["self"]], -1)))
        near = F.max_pool2d(mine[:, None], 5, 1, 2)[:, 0]
        return {"state": state, "view": view, "fmap": fmap, "tok": tok,
                "mine": mine, "near": near, "seats": seats}

    # --- choosing -----------------------------------------------------------
    def forward(self, b: dict, masks, choice=None, greedy: bool = False) -> dict:
        """Picks actions, or scores `choice` when given.

        `masks(types)` returns the masks and own units for the chosen types.
        """
        e = self.encode(b)
        s, game, seats = e["state"], b["game"], e["seats"]
        n, d = s.shape
        given = (lambda k: None) if choice is None else (lambda k: choice[:, k])
        logp = s.new_zeros((n, len(HEADS)), dtype=torch.float32)
        ent, room = logp.clone(), logp.clone()
        out = torch.zeros((n, len(HEADS)), dtype=torch.long, device=s.device)

        def head(k, logits, mask, use):
            idx, lp, h = pick(logits, mask, given(k), greedy)
            nonlocal logp, ent
            logp = logp + F.one_hot(use.new_full((), k).long(), len(HEADS)) * (lp * use)[:, None]
            ent = ent + F.one_hot(use.new_full((), k).long(), len(HEADS)) * (h * use)[:, None]
            room[:, k] = mask.float().sum(-1).clamp(min=1).log() * use
            out[:, k] = idx * use.long()
            return idx

        type_logits = self.type_head(s)
        kind = head(TYPE, type_logits, b["type_mask"], s.new_ones(n, dtype=torch.float32))
        uses = self.uses[kind]
        m = masks(kind)
        q = torch.cat([s, self.type_embed(kind)], -1)
        scale = d ** -0.5
        W = b["cells"].shape[-1]

        # Own unit: described by its features, the cell it is on, and its row.
        at, row = m["own_at"].unbind(-1)
        f = e["fmap"].flatten(2).transpose(1, 2)            # B, HW, C
        g = game[:, None]
        spot = f[g, at.clamp(min=0)] * (at >= 0)[..., None]
        own = self.own_in(torch.cat([m["own"], spot, e["tok"][g, row.clamp(min=0)]], -1))
        idx = head(OWN, (own * self.ask["own"](q)[:, None]).sum(-1) * scale,
                   m["own_mask"], uses[:, OWN])
        chosen_own = own[seats, idx] * uses[:, OWN, None]

        idx = head(PLAYER, (e["view"] * self.ask["player"](q)[:, None]).sum(-1) * scale,
                   m["player_mask"], uses[:, PLAYER])
        chosen_player = e["view"][seats, idx] * uses[:, PLAYER, None]

        key = self.cell_key(e["fmap"]).flatten(2)           # B, D, HW
        ask = self.ask["cell"](torch.cat([q, chosen_own], -1))
        logits = (key[game] * ask[..., None]).sum(1) * scale
        bias = self.near(kind)
        logits = logits + bias[:, :1] * e["mine"].flatten(1) + bias[:, 1:] * e["near"].flatten(1)
        idx = head(CELL, logits, m["cell_mask"], uses[:, CELL])
        chosen_cell = f[game, idx] * uses[:, CELL, None]

        z = F.relu(self.last(torch.cat([q, chosen_player, chosen_cell], -1)))
        for k, layer in ((AMOUNT, self.amount), (EMOJI, self.emoji), (CHAT, self.chat)):
            logits = layer(z)
            head(k, logits, torch.ones_like(logits, dtype=torch.bool), uses[:, k])

        return {"choice": out, "logp": logp.sum(-1), "entropy": ent, "room": room,
                "type_logp": masked_log_softmax(type_logits, b["type_mask"]),
                "value": self.value(s).float()}
