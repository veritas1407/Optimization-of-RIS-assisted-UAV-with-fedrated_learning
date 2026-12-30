"""What to install, where, and at what angle, for a given budget.

Choices: RIS panels, storage boxes (an antenna, a battery and a disk; drones fetch the data), wired
receivers (box plus network cable) and extra drones. Each place on a wall or roof gets a quick score
from the link model; the best few of every kind are then tried out by flying the same missions with
and without them. The item that collects the most extra data per unit of money is bought, and so on
until the budget is spent. Prices are the user's: ``PRICES`` are assumptions, not quotes.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from v10 import physics as ph
from v10.placement import normal, poses
from v10.planner import Planner, fly
from v10.scenario import Panel

from .atlas import Model, atlas
from .world import BOX_DBM, FADE_BLOCKED, FLOOR, World, floor_map

PRICES = {"panel": 2.0, "box": 1.0, "wired": 4.0, "drone": 8.0}       # thousand of any currency
ARRAY_DB = 18.0                                                        # 64 antennas
KINDS = ("panel", "box", "wired", "drone")


def places(s, keep=250):
    """(n, 3) points on walls and roofs near the sensors, and the walls' outward directions (nan = roof)."""
    sen = np.array(s.sensors[0].positions)
    B = s.buildings
    c = np.array([[b.x, b.y, b.w / 2, b.d / 2, math.radians(b.angle), b.h] for b in B])
    P, O = [], []
    for k in range(4):
        a = c[:, 4] + k * math.pi / 2
        r = c[:, 2 + k % 2] + 0.5
        P.append(np.stack([c[:, 0] + r * np.cos(a), c[:, 1] + r * np.sin(a), np.minimum(.9 * c[:, 5], 30)], 1))
        O.append(np.degrees(a) % 360)
    P.append(np.stack([c[:, 0], c[:, 1], c[:, 5] + 2.5], 1))
    O.append(np.full(len(B), np.nan))
    P, O = np.concatenate(P), np.concatenate(O)
    ok = (P[:, :2] > 2).all(1) & (P[:, :2] < np.array(s.area) - 2).all(1) & (P[:, 2] < s.fleet.altitude[1])
    dx, dy = P[:, None, 0] - c[None, :, 0], P[:, None, 1] - c[None, :, 1]
    u, v = np.cos(c[:, 4]) * dx + np.sin(c[:, 4]) * dy, -np.sin(c[:, 4]) * dx + np.cos(c[:, 4]) * dy
    ok &= ~((np.abs(u) < c[:, 2]) & (np.abs(v) < c[:, 3]) & (P[:, None, 2] < c[None, :, 5])).any(1)
    d = np.linalg.norm(P[:, None, :2] - sen[None], axis=-1)
    order = np.argsort(np.where(ok, -(1 / np.maximum(d, 20) ** 2).sum(1), np.inf), kind="stable")
    order = order[:min(keep, int(ok.sum()))]
    return P[order], O[order]


class Site:
    """Quick scores of every place in one neighbourhood."""

    def __init__(self, s, model=None, keep=250, air=90, seed=0):
        self.s, self.m = s, model or Model(s)
        g = s.sensors[0]
        self.sen = np.array([[*p, g.height] for p in g.positions])
        self.P, self.out = places(s, keep)
        rng = np.random.default_rng([13, seed])
        F, A = floor_map(s, s.area), []
        while len(A) < air:                                             # anywhere a drone may be
            q = rng.uniform([10, 10, s.fleet.altitude[0]], [s.area[0] - 10, s.area[1] - 10, s.fleet.altitude[0] + 40])
            if F[int(q[0] / FLOOR), int(q[1] / FLOOR)] <= q[2]:
                A.append(q)
        self.air = np.array(A)
        self.noise = 10 ** ((-174 + s.radio.noise_figure_db + 10 * math.log10(s.radio.bandwidth_mhz * 1e6) - 30) / 10)
        self.rx = 10 ** (s.radio.rx_gain_db / 10)
        self.p = 10 ** ((g.power_dbm - 30) / 10)
        self.need = 8e6 * np.mean(g.data_mb) / (g.window_s or s.duration_s)          # bit/s
        self.direct = self.m.gain(self.sen, self.air)
        self.leg_s, self.leg_a = self.m.gain(self.P, self.sen, True).T, self.m.gain(self.P, self.air, True).T
        self.box_s, self.box_a = self.m.gain(self.sen, self.P), self.m.gain(self.P, self.air).T
        f = lambda X: (lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True))(X[:, None] - self.P[None])  # noqa: E731
        self.dir_s, self.dir_a = f(self.sen), f(self.air)

    def done(self, gain, power, rx=None):
        """Share of a sensor's data that fits through a link while it is awake."""
        snr = gain * power * (self.rx if rx is None else rx) / self.noise * FADE_BLOCKED
        r = self.s.radio.bandwidth_mhz * 1e6 * ph.spectral_efficiency(snr, self.s.radio.rate_model == "shannon")
        return np.minimum(r / self.need, 1.0)

    def panel(self, j, size=1.0, bits=2, turn=True):
        """(best score, facing, tilt) of a panel at place j: what it adds over all sensors and drone positions."""
        side = max(1, round(size / (ph.C / (self.s.radio.ghz * 1e9) / 2)))
        el = (side * side * float(ph.quantisation(bits))) ** 2 * np.pi * 2 * (ph.ELEM_Q + 1) * ph.FADE ** 4
        F, T = poses((0, 0, 0, None if np.isnan(self.out[j]) else self.out[j]), turn)
        n = normal(F, T)
        cs, ca = np.maximum(self.dir_s[:, j] @ n.T, 0) ** ph.ELEM_Q, np.maximum(self.dir_a[:, j] @ n.T, 0) ** ph.ELEM_Q
        via = el * np.einsum("sk,ak->ksa", cs * self.leg_s[:, j, None], ca * self.leg_a[:, j, None])
        v = self.done(self.direct + via, self.p).mean((1, 2)) - self.done(self.direct, self.p).mean()
        k = int(v.argmax())
        return float(v[k]), float(F[k]), float(T[k])

    def panels(self, n=6, size=1.0, **kw):
        """The n best places for a panel, at least 15 m apart."""
        side = max(1, round(size / (ph.C / (self.s.radio.ghz * 1e9) / 2)))
        top = side ** 4 * np.pi * 2 * (ph.ELEM_Q + 1) * self.leg_s[:, None] * self.leg_a[None]      # best case
        bound = self.done(self.direct[..., None] + top, self.p).mean((0, 1))
        found = []
        for j in np.argsort(-bound, kind="stable")[:60]:
            found.append((*self.panel(j, size, **kw), int(j)))
        return [{"kind": "panel", "x": float(self.P[j, 0]), "y": float(self.P[j, 1]), "z": float(self.P[j, 2]),
                 "facing": f, "tilt": t, "size": size, "score": v} for v, f, t, j in self._spread(found, n)]

    def boxes(self, n=6, kind="box", array_db=ARRAY_DB):
        a = 10 ** (array_db / 10)
        have = self.done(self.direct, self.p).mean(1)                                               # per sensor
        inn = self.done(self.box_s * a / self.rx, self.p)
        if kind == "box":
            inn = inn * self.done(self.box_a * a, 10 ** ((BOX_DBM - 30) / 10)).mean(0)
        v = np.maximum(inn - have[:, None], 0).mean(0)
        found = [(float(v[j]), int(j)) for j in np.argsort(-v, kind="stable")[:60]]
        return [{"kind": kind, "x": float(self.P[j, 0]), "y": float(self.P[j, 1]), "z": float(self.P[j, 2]),
                 "array_db": array_db, "score": q} for q, j in self._spread(found, n)]

    def _spread(self, found, n):
        out = []
        for f in sorted(found, reverse=True):
            if all(np.linalg.norm(self.P[f[-1]] - self.P[g[-1]]) > 15 for g in out):
                out.append(f)
            if len(out) == n:
                break
        return out


def equipped(s, items):
    """Scenario with panels and extra drones, and the list of other devices. ``items``: dicts; a drone
    is {"kind": "drone"}."""
    s = copy.copy(s)
    s.fleet = copy.copy(s.fleet)
    s.fleet.count += sum(i["kind"] == "drone" for i in items)
    s.panels = [Panel(i["x"], i["y"], i["z"], i["facing"], i["tilt"], i["size"], i.get("bits", 2))
                for i in items if i["kind"] == "panel"]
    return s, [i for i in items if i["kind"] in ("box", "wired")]


class Bench:
    """Flies missions with any set of items; every item's radio maps are computed once."""

    def __init__(self, s, model, base=None):
        self.s, self.m, self.known = s, model, {}
        g = s.sensors[0]
        self.sen = np.array([[*p, g.height] for p in g.positions])
        self.base = base or atlas(model, self.sen)

    def maps(self, items):
        items = sorted((i for i in items if i["kind"] != "drone"), key=lambda i: i["kind"] != "panel")
        parts = []
        for i in items:
            k = (i["kind"] == "panel", i["x"], i["y"], i["z"])
            if k not in self.known:
                p, straight = np.array([[i["x"], i["y"], i["z"]]]), i["kind"] == "panel"
                self.known[k] = (self.m.maps(p, straight), self.m.gain(p, self.sen, True).T if straight else self.m.gain(self.sen, p))
            parts.append((k[0], *self.known[k]))
        out = dict(self.base)
        for name, is_panel, w, axis in (("pan_air", True, 1, 0), ("sen_pan", True, 2, 1), ("dev_air", False, 1, 0),
                                        ("sen_dev", False, 2, 1)):
            x = [p[w] for p in parts if p[0] == is_panel]
            if x:
                out[name] = np.concatenate(x, axis)
        return out

    def fly(self, designs, seeds, policy=None, truth=None):
        """Results of every design on the same missions: dict of (designs, missions) arrays."""
        S, D, M, T = [], [], [], []
        for items in designs:
            s, d = equipped(self.s, items)
            m = self.maps(items)
            t = truth.maps(items) if truth else None
            for _ in seeds:
                S.append(s), D.append(d), M.append(m), T.append(t)
        w = World(S, devices=D, maps=M, truth=T if truth else None)
        r = fly(w, policy or Planner(), np.tile(seeds, len(designs)))
        return {k: np.asarray(v).reshape(len(designs), len(seeds)) for k, v in r.items()}


def design(s, budget, prices=PRICES, kinds=KINDS, missions=24, tries=3, site=None, bench=None, size=1.0, array_db=ARRAY_DB,
           seed=700_000, log=None):
    """Greedy purchase. Returns (items, [collected share after each purchase])."""
    model = site.m if site else Model(s)
    bench = bench or Bench(s, model)
    site = site or Site(s, model)
    offers = []
    if "panel" in kinds:
        offers += site.panels(tries + 3, size)
    for k in ("box", "wired"):
        if k in kinds:
            offers += site.boxes(tries + 3, k, array_db)
    seeds, have, spent = seed + np.arange(missions), [], 0.0
    now = bench.fly([[]], seeds)["delivered"].mean()
    trace = [float(now)]
    while True:
        left = budget - spent
        C, n = [], {}
        for o in offers:                                                # the best few of every kind
            if prices[o["kind"]] <= left + 1e-9 and n.get(o["kind"], 0) < tries:
                if all(math.dist((o["x"], o["y"], o["z"]), (h["x"], h["y"], h["z"])) > 5 for h in have if h["kind"] != "drone"):
                    C.append(o)
                    n[o["kind"]] = n.get(o["kind"], 0) + 1
        if "drone" in kinds and prices["drone"] <= left + 1e-9:
            C.append({"kind": "drone"})
        if not C:
            break
        got = bench.fly([have + [c] for c in C], seeds)["delivered"].mean(1)
        rate = (got - now) / np.array([prices[c["kind"]] for c in C])
        j = int(rate.argmax())
        if got[j] - now < 1e-3:
            break
        have, now, spent = have + [C[j]], got[j], spent + prices[C[j]["kind"]]
        trace.append(float(now))
        if log:
            log(f"{C[j]['kind']:6s} collected {100 * now:.1f} %  spent {spent:g}")
    return have, trace
