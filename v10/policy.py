"""One policy for any number of drones, sensors and panels.

Every drone looks at a set of things: sensors, other drones, panels and the nearest obstacles. Each
is turned into a vector and combined by attention, so neither their number nor their order matters.
The policy corrects the planner instead of starting from nothing:
  * which sensor to head for: the planner's value of each sensor plus a learned term;
  * how to fly there: the planner's velocity plus a learned change of up to 8 m/s (3 m/s vertical).
Before training both corrections are zero and the policy flies like the planner. (One difference: once
every useful sensor has a drone, a spare drone helps out instead of going home.)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import physics as ph
from .planner import PlannerParams, assign, fly_to, scores

SCALE = 200.0
N_OBST = 6
PRIOR = 6.0                        # sharpness of the planner's preference
TAKEN = 0.02                       # value left to a sensor another drone already heads for
DV = np.array([8.0, 8.0, 3.0], np.float32)
F_EGO, F_SEN, F_DRONE, F_PANEL, F_OBST = 19, 20, 8, 10, 9


def observe(w, P: PlannerParams):
    """Everything the policy sees, as arrays (E, D, ...), plus the planner's preference."""
    E, D, S = w.E, w.D, w.S
    t, T = (w.slot * w.dt)[:, None], w.T[:, None]
    val = scores(w, P)
    goal = assign(val)
    seq = val.copy()                                        # what each drone saw when it chose
    ar = np.arange(E)
    for k in range(D - 1):
        ok = goal[:, k] >= 0
        seq[ar[ok], k + 1:, goal[ok, k]] *= TAKEN
    alive = val > 0
    top = np.maximum(seq.max(-1, keepdims=True), 1e-9)
    prior = np.where(alive, PRIOR * np.log(np.maximum(seq / top, 1e-6)), -1e9)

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
        w.v_max[:, None] / 20 * o, w.dt[:, None] / 2.5 * o], -1)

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
    sen = np.stack([
        rel[..., 0] / SCALE, rel[..., 1] / SCALE, d / SCALE, b(w.left / np.maximum(w.data, 1)),
        b(w.left / np.maximum(w.data.max(1), 1)[:, None]), b(w.w0 <= t),
        b(np.clip(w.w0 - t, 0, None) / T), b(np.clip(w.w1 - np.maximum(t, w.w0), 0, None) / T),
        np.minimum(w.ob_db.transpose(0, 2, 1), 80) / 40, slots(w.r_dir), slots(w.r_best), b(w.hard),
        np.clip(np.log(np.maximum(val, 1e-4)) / 4, -2, 1), np.maximum(prior, -20) / 10,
        np.arange(S) == goal[..., None],
        np.minimum(other / SCALE, 4), b(w.last_drone) == me, (b(w.last_drone) >= 0) & (b(w.last_drone) != me),
        b(w.sen_v[..., 0]) / 10, b(w.sen_v[..., 1]) / 10], -1)

    dr = pos[:, None] - pos[:, :, None]
    dd = np.linalg.norm(dr[..., :2], axis=-1)
    dv = np.broadcast_to(vel[:, None], dr.shape)
    dro = np.concatenate([dr[..., :2] / SCALE, dr[..., 2:] / 50, dd[..., None] / SCALE, dv / 20,
                          np.broadcast_to(w.landed[:, None, :, None], dd.shape + (1,))], -1)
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
            "sen_m": alive, "dro_m": dro_m, "pan_m": pan_m, "obs_m": obs_m, "prior": prior.astype(np.float32)}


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


class Actor(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.enc = Encoder(dim)
        self.pick = mlp(2 * dim, dim, 1)
        self.fly = mlp(2 * dim + 3, dim, 3)
        self.log_std = nn.Parameter(torch.full((3,), -1.6))
        for m in (self.pick[-1], self.fly[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def logits(self, o):
        x, sen = self.enc(o)
        z = self.pick(torch.cat([sen, x[:, None].expand_as(sen)], -1)).squeeze(-1)
        z = (5 * torch.tanh(z / 5) + o["prior"]).masked_fill(~o["sen_m"], -1e9)
        return x, sen, z

    def velocity(self, x, sen, o, goal):
        """Mean of the velocity change (before tanh), given the chosen sensor."""
        i = torch.arange(len(goal))
        g = goal.clamp(min=0)
        has = (goal >= 0).float()[:, None]
        return self.fly(torch.cat([x, sen[i, g] * has, o["sen"][i, g, :3] * has], -1))

    def evaluate(self, o, goal, u):
        x, sen, z = self.logits(o)
        none = goal < 0
        lp = z.log_softmax(-1)
        i = torch.arange(len(goal))
        pick = lp[i, goal.clamp(min=0)].masked_fill(none, 0.0)
        ent = -(lp.exp() * lp.clamp(min=-50)).sum(-1).masked_fill(none, 0.0)
        g = torch.distributions.Normal(self.velocity(x, sen, o, goal), self.log_std.clamp(-3, 0).exp())
        return pick + g.log_prob(u).sum(-1), ent + g.entropy().sum(-1)


class Critic(nn.Module):
    """Value of the mission as seen by each drone, knowing all drones (training only)."""

    def __init__(self, dim=64):
        super().__init__()
        self.enc = Encoder(dim)
        self.v = mlp(2 * dim, dim, 1)

    def forward(self, o, group, n_groups):
        x, _ = self.enc(o)
        total = torch.zeros(n_groups, x.shape[1]).index_add(0, group, x)
        count = torch.zeros(n_groups).index_add(0, group, torch.ones(len(x)))
        return self.v(torch.cat([x, (total / count.clamp(min=1)[:, None])[group]], -1)).squeeze(-1)


def rows(o, sel):
    """Rows of the flying drones as tensors."""
    return {k: torch.as_tensor(v[sel]) for k, v in o.items()}


class Learned:
    name = "learned"

    def __init__(self, actor: Actor, params: PlannerParams | None = None):
        self.actor, self.p = actor, params or PlannerParams.tuned()

    @staticmethod
    def load(path) -> "Learned":
        ck = torch.load(path, weights_only=True)
        a = Actor(ck["dim"])
        a.load_state_dict(ck["actor"])
        return Learned(a.eval(), PlannerParams(**ck["planner"]))

    def save(self, path) -> None:
        from dataclasses import asdict
        torch.save({"dim": self.actor.pick[0].in_features // 2,
                    "actor": self.actor.state_dict(), "planner": asdict(self.p)}, path)

    @torch.no_grad()
    def act(self, w, sample=False):
        """Command plus what training needs to remember."""
        o = observe(w, self.p)
        sel = w.dmask & ~w.landed
        t = rows(o, sel)
        x, sen, z = self.actor.logits(t)
        none = ~t["sen_m"].any(-1)
        goal = torch.distributions.Categorical(logits=z).sample() if sample else z.argmax(-1)
        goal = goal.masked_fill(none, -1)
        u = self.actor.velocity(x, sen, t, goal)
        if sample:
            u = u + self.actor.log_std.clamp(-3, 0).exp() * torch.randn_like(u)
        g, du = np.full((w.E, w.D), -1), np.zeros((w.E, w.D, 3), np.float32)
        g[sel], du[sel] = goal.numpy(), u.numpy()
        cmd = fly_to(w, g, self.p) + np.tanh(du) * DV
        return cmd, o, sel, g, du

    def __call__(self, w):
        return self.act(w)[0]
