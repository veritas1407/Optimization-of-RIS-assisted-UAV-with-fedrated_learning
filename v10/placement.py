"""Where to put a panel and which way to turn it.

Physics in three rules (derived and tested in docs/ris_panel.md):
  * distance: received power falls with (d1 d2)^2, so a panel belongs close to one end of the link;
  * angle: a panel only works in front of itself. For one sensor and one drone the best normal is the
    bisector of the two directions, and turning away from it costs little until one end nears the back;
  * beam: the direction of the beam is set by the elements' phases, not by turning the panel.

``place`` tries every wall and roof of a scenario with many angles. The value of a pose is
  sum over sensors, drone positions of  min(rate x waking time / data, 1)
i.e. how surely a sensor can empty itself, averaged over where the drones fly. Every link uses the best
single panel, so the value of a SET of panels is a facility-location function: monotone and
submodular. One panel fits per place (a partition matroid), so adding equal panels greedily gains at
least half of what the best set on this grid gains. Choosing among the shortlist by flying gives up
that guarantee for a better measure of what matters.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from . import physics as ph
from .env import MEAN_FADE, World
from .planner import Planner, fly
from .scenario import CLEARANCE, Panel, Scenario, ScenarioError, _inside

try:
    from numba import njit
except ImportError:                                         # pragma: no cover
    def njit(**_):
        return lambda f: f

FACING = np.arange(-60, 61, 20.0)          # swivel from the wall's normal, degrees
TILT = np.arange(-60, 46, 15.0)


def bisector(panel, a, b):
    """Best unit normal for a link a -> panel -> b."""
    u, v = (np.asarray(p, float) - panel for p in (a, b))
    n = u / np.linalg.norm(u) + v / np.linalg.norm(v)
    return n / np.linalg.norm(n)


def normal(facing, tilt):
    a, t = np.radians(facing), np.radians(tilt)
    return np.stack([np.cos(a) * np.cos(t), np.sin(a) * np.cos(t), np.sin(t) * np.ones_like(a)], -1)


def candidates(s: Scenario, modes=("reflect", "transmit")):
    """[(x, y, z, outward direction or None on roofs, mode, host)]"""
    out = []
    for i, b in enumerate(s.buildings):
        a = math.radians(b.angle)
        c, q = math.cos(a), math.sin(a)
        put = lambda u, v: (b.x + c * u - q * v, b.y + q * u + c * v)              # noqa: E731
        for k in range(4):
            half, width = (b.w / 2, b.d) if k % 2 == 0 else (b.d / 2, b.w)
            out_dir = (b.angle + 90 * k) % 360
            for along in (-.3, 0, .3):
                u, v = [(half + .5, along * width), (-along * width, half + .5), (-half - .5, along * width),
                        (along * width, -half - .5)][k]
                for z in {round(min(b.h * .9, 60.0), 1), round(min(b.h * .55, 35.0), 1)}:
                    for m in modes:
                        if m == "reflect" or any(g.indoor == i for g in s.sensors):
                            out.append((*put(u, v), z, out_dir, m, i if m == "transmit" else None))
        if "reflect" in modes and b.h + CLEARANCE <= s.fleet.altitude[1]:
            for u, v in ((0, 0), (.45, 0), (-.45, 0), (0, .45), (0, -.45)):
                out.append((*put(u * b.w, v * b.d), b.h + 2.5, None, "reflect", None))
    keep = []
    for x, y, z, o, m, h in out:
        ok = 0 <= x <= s.area[0] and 0 <= y <= s.area[1]
        if ok and not any(_inside(b, x, y) and z < b.h for j, b in enumerate(s.buildings) if j != h):
            keep.append((x, y, z, o, m, h))
    return keep


def flights(s: Scenario, missions=16, seed=900_000, points=90):
    """Sensors and drone positions of example missions flown WITHOUT panels."""
    bare = copy.deepcopy(s)
    bare.panels = []
    w = World([bare] * missions)
    _, log = fly(w, Planner(), seed + np.arange(missions), record=True)
    pos = np.concatenate([x["pos"].reshape(-1, 3) for x in log])
    rng = np.random.default_rng(seed)
    P = pos[rng.choice(len(pos), points // 2, replace=False)]
    # half where the drones fly today, half anywhere: with a panel they may fly elsewhere
    any_ = rng.uniform([0, 0, w.alt[0, 0]], [*s.area, w.alt[0, 1]], (points - len(P), 3))
    w.reset(seed + np.arange(missions))
    pick = rng.choice(np.flatnonzero(w.smask.ravel()), min(160, int(w.smask.sum())), replace=False)
    f = lambda a: a.reshape(-1, *a.shape[2:])[pick]                                # noqa: E731
    return f(w.sen), f(w.data) / (f(w.w1) - f(w.w0)), f(w.p_w), np.concatenate([P, any_]).astype(np.float32)


class Site:
    """Links of one scenario to every candidate place, ready for scoring poses."""

    def __init__(self, s: Scenario, places, **kw):
        self.s, self.places = s, places
        w = World([Scenario.from_dict({**s.to_dict(), "panels": []})])
        self.w = w
        self.sen, need, power, self.air = flights(s, **kw)
        S, G = self.sen[None], self.air[None]
        ob, blocked = ph.obstruction_db(S, G, w.box, w.wall, w.ghz)
        loss, _ = ph.direct_link(S, G, ob, blocked, w.ghz)
        self.direct = MEAN_FADE * 10.0 ** (-loss[0] / 20.0)
        pan = np.array([[p[:3] for p in places]], np.float32)
        host = np.array([-1 if p[5] is None else p[5] for p in places])
        self.leg_s, self.dir_s = self._leg(S, pan, host)
        self.leg_g, self.dir_g = self._leg(G, pan, host)
        self.snr = power / w.noise_w[0]
        self.scale = w.bw[0] / need                              # efficiency needed to finish in time
        self.shannon = bool(w.shannon[0])
        self.have = self.value(self.direct)

    def _leg(self, X, pan, host):
        w = self.w
        skip = np.broadcast_to(host, (1, X.shape[1], len(host)))
        ob, _ = ph.obstruction_db(X, pan, w.box, w.wall, w.ghz, skip)
        v = X[0][:, None] - pan[0][None]
        d = np.maximum(np.linalg.norm(v, axis=-1), 1.0)
        amp = (np.pi * 2 * (ph.ELEM_Q + 1)) ** .25 * ph.FADE * 10.0 ** (-(ph.fspl_db(d, w.ghz[0]) + ob[0]) / 20.0)
        return amp, v / d[..., None]

    def value(self, amp):
        se = ph.spectral_efficiency(amp ** 2 * self.snr[:, None], self.shannon)
        return np.minimum(se * self.scale[:, None], 1.0)

    def value_many(self, via):
        """Value with the direct path plus panel paths (K, sensors, drone positions)."""
        amp = self.direct[None] + via
        return np.minimum(ph.spectral_efficiency(amp ** 2 * self.snr[None, :, None], self.shannon)
                          * self.scale[None, :, None], 1.0)

    def gain(self, size, bits):
        side = max(1, round(size / (ph.C / (float(self.w.ghz[0]) * 1e9) / 2)))
        return side * side * float(ph.quantisation(bits))

    def scores(self, j, n, size, bits, have):
        f = lambda a: np.ascontiguousarray(a, np.float64)                          # noqa: E731
        return _scores(f(self.direct), f(have), f(self.snr), f(self.scale), self.shannon, f(self.leg_s[:, j]),
                       f(self.leg_g[:, j]), f(self.dir_s[:, j] @ n.T), f(self.dir_g[:, j] @ n.T),
                       self.places[j][4] == "reflect", ph.ELEM_Q, self.gain(size, bits))

    def links(self, j, n, size, bits=2):
        """Panel amplitude (sensors, drone positions) at place j for normals n (K, 3)."""
        cs, cg = self.dir_s[:, j] @ n.T, self.dir_g[:, j] @ n.T                   # (S, K), (G, K)
        front = lambda c: np.where(c > 0, np.abs(c), 0) ** (ph.ELEM_Q / 2)         # noqa: E731
        back = lambda c: np.where(c < 0, np.abs(c), 0) ** (ph.ELEM_Q / 2)          # noqa: E731
        A = lambda x, y: np.einsum("sk,gk->ksg", x * self.leg_s[:, j, None], y * self.leg_g[:, j, None])  # noqa: E731
        a = A(front(cs), front(cg)) if self.places[j][4] == "reflect" else \
            A(front(cs), back(cg)) + A(back(cs), front(cg))
        return a * self.gain(size, bits)


@njit(cache=True, fastmath=True)
def _scores(direct, have, snr, scale, shannon, legs, legg, coss, cosg, reflect, q, gain):
    """Mean value of each pose (columns of coss, cosg) of one place, given what other panels achieve."""
    S, G = direct.shape
    K = coss.shape[1]
    out = np.zeros(K)
    rest = have.sum()
    for k in range(K):
        fs = np.abs(coss[:, k]) ** (q / 2) * legs * gain
        fg = np.abs(cosg[:, k]) ** (q / 2) * legg
        more = 0.0
        for i in range(S):
            for g in range(G):
                h = have[i, g]
                if h < 1.0 and ((coss[i, k] > 0) == (cosg[g, k] > 0)) == reflect and (coss[i, k] > 0 or not reflect):
                    a = direct[i, g] + fs[i] * fg[g]
                    se = np.log2(1.0 + a * a * snr[i])
                    if not shannon:
                        se = min(0.75 * se, 7.4)
                    more += max(min(se * scale[i], 1.0) - h, 0.0)
        out[k] = (rest + more) / (S * G)
    return out


def poses(place, turn=True):
    out = place[3]
    if out is None:
        F, T = np.meshgrid(np.arange(0, 360, 30.0), TILT, indexing="ij")
    elif turn:
        F, T = np.meshgrid(out + FACING, TILT, indexing="ij")
    else:
        F, T = np.array([out]), np.array([0.0])
    return F.ravel() % 360, T.ravel()


def place(s: Scenario, sizes=None, bits=2, turn=True, modes=("reflect", "transmit"), shortlist=6, missions=48,
          site=None, **kw):
    """Panels of the given sizes, placed one after the other. Returns (panels, value after each).

    The link value above picks the ``shortlist`` best places, each with its best angle; then the
    planner flies example missions with each of them and the most efficient one is kept.
    ``shortlist=1`` skips the flights. ``turn=False`` mounts panels flat on walls (roof panels can
    still face anywhere)."""
    sizes = [p.size for p in s.panels] if sizes is None else sizes
    site = site or Site(s, candidates(s, modes), **kw)
    have, panels, used, trace = site.have, [], set(), [float(site.have.mean())]
    bound = {}                                     # gains only shrink, so an old gain bounds the new one
    for size in sizes:
        found, limit = [], bound.setdefault(size, {})
        for j in sorted(range(len(site.places)), key=lambda j: -limit.get(j, 9.0)):
            if j in used:
                continue
            if len(found) >= shortlist and have.mean() + limit.get(j, 9.0) <= found[shortlist - 1][0]:
                break
            F, T = poses(site.places[j], turn)
            u = site.scores(j, normal(F, T), size, bits, have)
            k = int(u.argmax())
            found.append((float(u[k]), j, float(F[k]), float(T[k])))
            found.sort(reverse=True)
            limit[j] = float(u[k]) - float(have.mean()) + 1e-9
        make = lambda c: Panel(round(float(site.places[c[1]][0]), 2), round(float(site.places[c[1]][1]), 2),  # noqa: E731
                               float(site.places[c[1]][2]), c[2], c[3], size, bits, *site.places[c[1]][4:])
        top = found[:shortlist]
        if len(top) > 1:
            w = World([with_panels(s, panels + [make(c)]) for c in top for _ in range(missions)])
            r = fly(w, Planner(), np.tile(800_000 + np.arange(missions), len(top)))
            score = np.log(np.maximum(r["bits_per_joule"], 1e-9)).reshape(len(top), -1).mean(1)
            top = [top[int(score.argmax())]]
        value, j, f, t = top[0]
        panels.append(make(top[0]))
        have = np.maximum(have, site.value_many(site.links(j, normal(np.array([f]), np.array([t])), size, bits))[0])
        used.add(j)
        trace.append(value)
    return panels, trace


def with_panels(s: Scenario, panels) -> Scenario:
    d = s.to_dict()
    d["panels"] = [p if isinstance(p, dict) else vars(p) for p in panels]
    return Scenario.from_dict(d)


def random_panels(s: Scenario, seed=0):
    """As many panels of the same size, anywhere on a wall or roof, turned anyhow."""
    rng = np.random.default_rng([4, seed])
    C, out = candidates(s), []
    for old in s.panels:
        for _ in range(100):
            x, y, z, o, m, h = C[rng.integers(len(C))]
            F, T = poses((x, y, z, o, m, h))
            k = rng.integers(len(F))
            p = Panel(float(x), float(y), float(z), float(F[k]), float(T[k]), old.size, old.bits, m, h)
            try:
                with_panels(s, out + [p])
            except ScenarioError:
                continue
            out.append(p)
            break
    return out
