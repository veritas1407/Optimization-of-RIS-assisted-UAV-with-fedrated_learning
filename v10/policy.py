"""One policy for any number of drones, sensors and panels: the planner plus learned corrections.

Every drone looks at a set of things: sensors, other drones, panels and the nearest obstacles. Each
is turned into a vector and combined by attention, so neither their number nor their order matters.
From that the network predicts, in percent of the mission's result, what would change if this drone
left the planner's choice for the next ``COMMIT`` slots and did something else: headed for another
sensor, flew lower, faster or wider, or held its place. The policy follows the planner unless a
change is predicted to pay. The drones share these predictions the way they already share their
targets: in every slot, the most promising change of all drones is made.
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn

from . import physics as ph
from .planner import HOLD, STYLES, PlannerParams, assign, fly_to, scores

SCALE = 200.0
N_OBST = 6
COMMIT = 6                         # slots a change is kept for
F_EGO, F_SEN, F_DRONE, F_PANEL, F_OBST = 20, 20, 9, 10, 9


def observe(w, val, goal, committed):
    """Everything the policy sees, as arrays (E, D, ...).

    ``val``: the planner's scores, ``goal``: the present targets, ``committed``: drones bound by a change."""
    E, D, S = w.E, w.D, w.S
    t, T = (w.slot * w.dt)[:, None], w.T[:, None]
    alive = val > 0
    pos, vel = w.pos, w.vel
    home = w.home - pos[..., :2]
    dh = np.linalg.norm(home, axis=-1)
    left = w.time_left()[:, None]
    span = np.maximum(w.alt[:, 1] - w.alt[:, 0], 1)[:, None]
    has_b = np.isfinite(w.battery)
    trip = (dh / 15 + 10) * 1.5 * ph.P_MIN
    batt = np.where(has_b, np.clip(np.where(has_b, w.battery, 0) / trip, 0, 5) / 5, 1)
    o = np.ones((E, D), np.float32)
    ego = np.stack([
        vel[..., 0] / 20, vel[..., 1] / 20, vel[..., 2] / 5, (pos[..., 2] - w.alt[:, None, 0]) / span,
        left / T * o, np.minimum(left / 150, 1) * o, home[..., 0] / SCALE, home[..., 1] / SCALE,
        np.clip((left * .8 * w.v_max[:, None] - dh) / 1000, -1, 2), batt, has_b,
        w.wind[:, None, 0] / 10 * o, w.wind[:, None, 1] / 10 * o, np.log10(w.ghz)[:, None] * o,
        w.channels[:, None] / 2 * o, w.nd[:, None] / 6 * o,
        ((w.left * w.smask).sum(1) / np.maximum(w.data.sum(1), 1))[:, None] * o,
        w.v_max[:, None] / 20 * o, w.dt[:, None] / 2.5 * o, goal >= 0], -1)

    rel = w.sen[:, None, :, :2] - pos[:, :, None, :2]
    d = np.linalg.norm(rel, axis=-1)
    b = lambda x: np.broadcast_to(x[:, None], (E, D, S))                       # noqa: E731
    slots = lambda r: np.clip(np.log2(np.maximum(w.left[:, None], 1)            # noqa: E731
                                      / np.maximum(r.transpose(0, 2, 1) * w.dt[:, None, None], 1)), -4, 10) / 5
    pair = np.where(w.dmask[:, :, None], d, np.inf)
    # distance of the nearest other drone to each sensor
    order = np.sort(pair, axis=1)
    other = np.where(pair <= order[:, :1], order[:, 1:2] if D > 1 else np.inf, order[:, :1])
    me = np.arange(D)[None, :, None]
    aimed = (np.arange(S) == goal[..., None]) & (goal[..., None] >= 0)
    others = (aimed.sum(1, keepdims=True) - aimed) > 0
    sen = np.stack([
        rel[..., 0] / SCALE, rel[..., 1] / SCALE, d / SCALE, b(w.left / np.maximum(w.data, 1)),
        b(w.left / np.maximum(w.data.max(1), 1)[:, None]), b(w.w0 <= t),
        b(np.clip(w.w0 - t, 0, None) / T), b(np.clip(w.w1 - np.maximum(t, w.w0), 0, None) / T),
        np.minimum(w.ob_db.transpose(0, 2, 1), 80) / 40, slots(w.r_dir), slots(w.r_best), b(w.hard),
        np.clip(np.log(np.maximum(val, 1e-4)) / 4, -2, 1), (np.arange(S) == goal[..., None]) & (goal[..., None] >= 0),
        others & alive,
        np.minimum(other / SCALE, 4), b(w.last_drone) == me, (b(w.last_drone) >= 0) & (b(w.last_drone) != me),
        b(w.sen_v[..., 0]) / 10, b(w.sen_v[..., 1]) / 10], -1)

    dr = pos[:, None] - pos[:, :, None]
    dd = np.linalg.norm(dr[..., :2], axis=-1)
    dv = np.broadcast_to(vel[:, None], dr.shape)
    dro = np.concatenate([dr[..., :2] / SCALE, dr[..., 2:] / 50, dd[..., None] / SCALE, dv / 20,
                          np.broadcast_to(w.landed[:, None, :, None], dd.shape + (1,)),
                          np.broadcast_to(committed[:, None, :, None], dd.shape + (1,))], -1)
    dro_m = np.broadcast_to(w.dmask[:, None], dd.shape) & ~np.eye(D, dtype=bool)

    pr = w.pan[:, None] - pos[:, :, None]
    pd = np.linalg.norm(pr, axis=-1)
    q = lambda x: np.broadcast_to(x[:, None], (E, D, w.P))                      # noqa: E731
    side = -(pr * w.pan_n[:, None]).sum(-1) / np.maximum(pd, 1)
    pan = np.stack([pr[..., 0] / SCALE, pr[..., 1] / SCALE, pr[..., 2] / 50, pd / SCALE, q(w.pan_n[..., 0]),
                    q(w.pan_n[..., 1]), side, q(w.pan_transmit), q(np.log10(np.maximum(w.pan_amp, 1))) / 4,
                    q(w.pan_size)], -1)
    pan_m = np.broadcast_to(w.pmask[:, None], pd.shape)

    boxes = np.concatenate([w.box, np.concatenate([w.zone, np.full(w.zone.shape[:2] + (1,), 1e3)], -1)], 1)
    bm = np.concatenate([w.bmask, w.zmask], 1)
    n = min(N_OBST, boxes.shape[1])
    br = boxes[:, None, :, :2] - pos[:, :, None, :2]
    bd = np.where(bm[:, None], np.linalg.norm(br, axis=-1) - boxes[:, None, :, 2:4].max(-1), np.inf)
    near = np.argsort(bd, -1)[..., :n]
    ae, ad = np.arange(E)[:, None, None], np.arange(D)[None, :, None]
    bx, br = boxes[ae, near], br[ae, ad, near]
    obs = np.concatenate([br / SCALE, bx[..., 2:4] / 50, bx[..., 4:6],
                          np.clip((bx[..., 6:7] - pos[:, :, None, 2:3]) / 50, -2, 2),
                          bx[..., 6:7] + 8 > w.alt[:, None, None, 1:2], np.minimum(bx[..., 6:7], 200) / 100], -1)
    obs_m = np.isfinite(bd[ae, ad, near])
    f = lambda x: np.nan_to_num(np.asarray(x, np.float32), posinf=4, neginf=-4)  # noqa: E731
    return {"ego": f(ego), "sen": f(sen), "dro": f(dro), "pan": f(pan), "obs": f(obs),
            "sen_m": alive, "dro_m": dro_m, "pan_m": pan_m, "obs_m": obs_m}


def mlp(*sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.GELU()]
    return nn.Sequential(*layers[:-1])


class Encoder(nn.Module):
    """Ego vector that has attended to every set twice."""

    def __init__(self, dim=64, heads=4):
        super().__init__()
        self.ego = mlp(F_EGO, dim, dim)
        self.sets = nn.ModuleDict({k: mlp(f, dim, dim) for k, f in
                                   (("sen", F_SEN), ("dro", F_DRONE), ("pan", F_PANEL), ("obs", F_OBST))})
        self.kind = nn.ParameterDict({k: nn.Parameter(torch.randn(dim) * .1) for k in self.sets})
        self.nothing = nn.Parameter(torch.randn(1, 1, dim) * .1)    # always there to attend to
        self.q = nn.ModuleList([nn.Linear(dim, dim) for _ in range(2)])
        self.kv = nn.ModuleList([nn.Linear(dim, 2 * dim) for _ in range(2)])
        self.ff = nn.ModuleList([mlp(2 * dim, dim, dim) for _ in range(2)])
        self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])
        self.tn = nn.LayerNorm(dim)
        self.h = heads

    def forward(self, o):
        """o: tensors with one row per drone. Returns the ego vector and the sensor vectors."""
        x = self.ego(o["ego"])
        n, dim = x.shape
        sen = self.sets["sen"](o["sen"])
        tok = [self.nothing.expand(n, 1, dim)]
        mask = [torch.ones(n, 1, dtype=torch.bool)]
        for k in self.sets:
            tok.append((sen if k == "sen" else self.sets[k](o[k])) + self.kind[k])
            mask.append(o[k + "_m"])
        tok, mask = self.tn(torch.cat(tok, 1)), torch.cat(mask, 1)
        for q, kv, ff, norm in zip(self.q, self.kv, self.ff, self.norm):
            k, v = kv(tok).view(n, -1, self.h, 2 * dim // self.h).chunk(2, -1)
            a = torch.einsum("nhd,nthd->nht", q(norm(x)).view(n, self.h, -1), k) / (dim // self.h) ** .5
            a = a.masked_fill(~mask[:, None], -1e9).softmax(-1)
            x = x + ff(torch.cat([norm(x), torch.einsum("nht,nthd->nhd", a, v).reshape(n, dim)], -1))
        return x, sen


class Advantage(nn.Module):
    """Predicted change, in percent, of every option of every drone."""

    def __init__(self, dim=64):
        super().__init__()
        self.enc = Encoder(dim)
        self.go = mlp(2 * dim, dim, len(STYLES))         # to a sensor, in one of the ways of flying
        self.hold = mlp(dim, dim, 1)
        for m in (self.go[-1], self.hold[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, o, base):
        """``base``: present target of each row (-1 = none). Returns (n, S, styles) and (n,)."""
        x, sen = self.enc(o)
        q = self.go(torch.cat([sen, x[:, None].expand_as(sen)], -1))
        stay = q[torch.arange(len(q)), base.clamp(min=0), 0] * (base >= 0)       # changing nothing = 0
        return q - stay[:, None, None], self.hold(x).squeeze(-1) - stay


def rows(o, sel):
    """Rows of the selected drones as tensors."""
    return {k: torch.as_tensor(v[sel]) for k, v in o.items()}


class Learned:
    name = "learned"

    def __init__(self, net=None, params: PlannerParams | None = None, margin=0.3):
        self.net, self.p, self.margin = net, params or PlannerParams.tuned(), margin
        self.flight = None

    # what the drones have agreed on: target, way of flying, slots left
    def start(self, w):
        self.flight = w.flight
        self.goal = np.full((w.E, w.D), -1)
        self.style = np.zeros((w.E, w.D), int)
        self.left = np.zeros((w.E, w.D), int)

    def state(self):
        return self.goal.copy(), self.style.copy(), self.left.copy()

    def set_state(self, s):
        self.goal, self.style, self.left = (x.copy() for x in s)

    def plan(self, w):
        """Scores and targets with the present agreements."""
        if self.flight != w.flight:
            self.start(w)
        val = scores(w, self.p)
        gone = np.take_along_axis(val, np.maximum(self.goal, 0)[..., None], 2)[..., 0] <= 0
        self.left[(self.style != HOLD) & gone] = 0            # target finished, too late, or drone down
        free = self.left <= 0
        self.goal[free], self.style[free] = -1, 0
        v = np.where((self.style == HOLD)[..., None], 0, val)
        return val, assign(v, np.where(free, -1, self.goal)), free

    def change(self, e, k, g, m):
        """Drone k of mission e does (g, m) from now on. Arrays of equal length."""
        self.goal[e, k], self.style[e, k], self.left[e, k] = np.where(m == HOLD, -1, g), m, COMMIT

    def command(self, w, goal):
        self.left -= 1
        return fly_to(w, goal, self.p, self.style)

    @torch.no_grad()
    def __call__(self, w):
        val, goal, free = self.plan(w)
        if self.net is None:
            return self.command(w, goal)
        sel = free & w.dmask & ~w.landed & ~w.overridden & (w.slot < w.slots)[:, None]
        if sel.any():
            o = rows(observe(w, val, goal, ~free), sel)
            q, hold = self.net(o, torch.as_tensor(goal[sel]))
            taken = np.zeros((w.E, w.S), bool)
            e, k = np.nonzero(~free & (self.goal >= 0))
            taken[e, self.goal[e, k]] = True
            q = q.masked_fill(~o["sen_m"][..., None], -1e9).numpy()
            n, E_, D_ = len(q), *np.nonzero(sel)
            q[taken[E_]] = -1e9
            flat = np.concatenate([q.reshape(n, -1), hold.numpy()[:, None]], 1)
            best = np.full((w.E, w.D), -1e9, np.float32)
            pick = np.zeros((w.E, w.D), int)
            best[sel], pick[sel] = flat.max(1), flat.argmax(1)
            k = best.argmax(1)
            e = np.flatnonzero(best[np.arange(w.E), k] > self.margin)
            if len(e):
                k = k[e]
                j, ns = pick[e, k], len(STYLES)
                is_hold = j == w.S * ns
                self.change(e, k, np.where(is_hold, -1, j // ns), np.where(is_hold, HOLD, j % ns))
                val, goal, free = self.plan(w)
        return self.command(w, goal)

    @staticmethod
    def load(path) -> "Learned":
        c = torch.load(path, weights_only=True)
        net = Advantage(c["dim"])
        net.load_state_dict(c["net"])
        return Learned(net.eval(), PlannerParams(**c["planner"]), c["margin"])

    def save(self, path) -> None:
        torch.save({"dim": self.net.hold[0].in_features, "net": self.net.state_dict(), "planner": asdict(self.p),
                    "margin": float(self.margin)}, path)
