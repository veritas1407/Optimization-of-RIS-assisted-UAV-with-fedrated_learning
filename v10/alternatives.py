"""Is the panel worth it? The same missions with what a sceptic would install instead.

``Variant`` is a World with one thing changed:
  receivers   ordinary receivers (one sensor at a time) fixed at given places; they need power and a
              network cable, a panel needs power and a control link
  store       these receivers have no cable: they keep the data until a drone comes to fetch it
  array_db    antenna array gain of these receivers, in dB (they have none by default)
  plate       every panel is a plain metal plate of the same size: it cannot steer
  update_s    a panel aims at the drone only every ``update_s`` seconds; the drone moves meanwhile
  aim_error   standard deviation of the drone position the panel aims at, metres
  clutter     sensor -> panel links suffer the same street clutter as sensor -> drone links
"""
from __future__ import annotations

import copy

import numpy as np

from . import physics as ph
from .env import MEAN_FADE, World
from .scenario import SensorGroup

STORE_DBM = 23.0                                            # transmit power of a storage box

if ph.njit is None:                                         # pragma: no cover
    def njit(**_):
        return lambda f: f
else:
    from numba import njit


def axes(n):
    """Two directions in the plane of a panel with normals n (..., 3)."""
    up = np.where(np.abs(n[..., 2:]) > .95, [1.0, 0, 0], [0, 0, 1.0])
    u = np.cross(up, n)
    u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-9)      # unused slots have no normal
    return u, np.cross(n, u)


@njit(cache=True)
def _plate(us, ds, ug, dg, sides, pitch, k):
    """|sum over elements of exp(j phase)| / elements for a surface that adds no phase of its own.

    us, ug (E, N, P, 2): unit vectors to both ends along the panel's axes; ds, dg: distances. Second
    order in the element position (valid in the near field), cross terms left out."""
    E, S, P = ds.shape
    D = dg.shape[1]
    out = np.zeros((E, S, D, P), np.float32)
    for e in range(E):
        for p in range(P):
            n = sides[e, p]
            for i in range(S):
                for d in range(D):
                    amp = 1.0
                    for a in range(2):
                        x, y = us[e, i, p, a], ug[e, d, p, a]
                        lin = k[e] * (x + y)
                        quad = k[e] / 2 * ((1 - x * x) / ds[e, i, p] + (1 - y * y) / dg[e, d, p])
                        re, im = 0.0, 0.0
                        for m in range(n):
                            r = (m - (n - 1) / 2) * pitch[e]
                            f = -lin * r + quad * r * r
                            re += np.cos(f)
                            im += np.sin(f)
                        amp *= np.sqrt(re * re + im * im) / max(n, 1)
                    out[e, i, d, p] = amp
    return out


class Variant(World):
    def __init__(self, scenarios, receivers=None, store=False, array_db=0.0, plate=False, update_s=0.0, aim_error=0.0,
                 clutter=False):
        self.receivers, self.store, self.plate, self.update_s, self.aim_error, self.clutter = \
            receivers, store, plate, update_s, aim_error, clutter
        self.array_db, self.boxes = array_db, None
        if store:                                      # a storage box is a sensor whose data arrives later
            R, host = receivers
            scenarios = copy.deepcopy(scenarios)
            self.boxes = np.zeros(host.shape, int)
            for e, s in enumerate(scenarios):
                here = [R[e, i] for i in range(len(host[e])) if host[e, i] > -9]
                self.boxes[e] = s.n_sensors + np.arange(host.shape[1])
                for x in here:
                    s.sensors.append(SensorGroup(positions=[[float(x[0]), float(x[1])]], height=float(x[2]),
                                                 data_mb=[1e-9, 1e-9], power_dbm=STORE_DBM + array_db, window_s=None))
        super().__init__(scenarios)

    def reset(self, seeds):
        if self.P:
            self.ax_u, self.ax_v = axes(self.pan_n)
        self.miss = np.random.default_rng(int(np.sum(seeds)) + 1).normal(size=(self.E, self.M, self.D, 3)) * self.aim_error
        super().reset(seeds)
        if self.store:
            self.real = self.data.sum(1)

    def _clutter(self, target):
        """Extra loss factor (amplitude) of sensor -> target (E, P, 3), as on sensor -> drone links."""
        v = target[:, None] - self.sen[:, :, None]
        d = np.maximum(np.linalg.norm(v, axis=-1), 1)
        elev = np.degrees(np.arcsin(np.clip(np.abs(v[..., 2]) / d, 0, 1)))
        p = 1 / (1 + ph.ALH_A * np.exp(-ph.ALH_B * (elev - ph.ALH_A)))
        inside = (self.indoor >= 0)[..., None]                       # indoor links have no street
        return np.where(inside, 1.0, 10 ** (-(p * ph.ETA_LOS + (1 - p) * ph.ETA_NLOS) / 20))

    def _sensor_panel(self):
        super()._sensor_panel()
        if self.P and self.clutter:
            self.a_sp = self.a_sp * self._clutter(self.pan)

    def _directions(self, x):
        v = x[:, :, None] - self.pan[:, None]
        d = np.maximum(np.linalg.norm(v, axis=-1), 1.0)
        u = v / d[..., None]
        return np.stack([(u * self.ax_u[:, None]).sum(-1), (u * self.ax_v[:, None]).sum(-1)], -1), d

    def _amps(self, pos):
        amp, kappa, via, ob = super()._amps(pos)
        if not self.P:
            return amp, kappa, via, ob
        lam = ph.C / (self.ghz * 1e9)
        if self.plate:
            us, ds = self._directions(self.sen)
            ug, dg = self._directions(pos)
            sides = np.maximum(1, np.round(self.pan_size / (lam[:, None] / 2))).astype(np.int64)
            f64 = lambda a: a.astype(np.float64)                                   # noqa: E731
            af = _plate(f64(us), f64(ds), f64(ug), f64(dg), sides, f64(lam / 2), f64(2 * np.pi / lam))
            ideal = np.maximum(self.pan_amp, 1e-9) / np.maximum(sides ** 2, 1)     # undo phase-step loss
            via = via * af / ideal[:, None, None]
        if self.update_s or self.aim_error:
            here, _ = self._directions(pos)
            err = self.miss[:, min(self.slot, self.M - 1)]
            keep = 0.0
            lags = np.linspace(-.4, .4, 5) if self.update_s else [0.0]
            for t in lags:                                # the panel aims at the middle of each interval
                off, _ = self._directions(pos + (self.vel * t * self.update_s + err).astype(np.float32))
                x = (off - here) * (self.pan_size / lam[:, None])[:, None, :, None]
                keep = keep + np.abs(np.sinc(x).prod(-1)) / len(lags)
            via = via * keep[:, None]
        return amp, kappa, via, ob

    def _communicate(self, mid, fly):
        if self.receivers is None:
            return super()._communicate(mid, fly)
        got, into = np.zeros((self.E, self.S)), np.zeros((self.E, self.S))
        run = self.slot < self.slots
        on = self.active(self.slot * self.dt + .5 * self.dt) & run[:, None]
        R, host = self.receivers
        skip = np.broadcast_to(host[:, None], (self.E, self.S, R.shape[1]))
        ob, _ = ph.obstruction_db(self.sen, R, self.box, self.wall, self.ghz, skip)
        d = np.maximum(np.linalg.norm(self.sen[:, :, None] - R[:, None], axis=-1), 1.0)
        amp = MEAN_FADE * 10 ** ((self.array_db - ph.fspl_db(d, self.ghz[:, None, None]) - ob) / 20)
        if self.clutter:
            amp = amp * self._clutter(R)
        val = np.minimum(self._rate(amp) * self.dt[:, None, None], self.left[..., None]) * on[..., None]
        val = val * (host[:, None] > -9)
        if self.store:                                    # boxes do not listen to boxes
            np.put_along_axis(val, self.boxes_in(val), 0, 1)
        ar = np.arange(self.E)
        for _ in range(R.shape[1]):                       # each receiver takes its best free sensor
            j = val.reshape(self.E, -1).argmax(1)
            i, r = np.unravel_index(j, val.shape[1:])
            b = val[ar, i, r]
            got[ar, i] += b
            if self.store:
                np.add.at(into, (ar, np.minimum(self.boxes[ar, r], self.S - 1)), b)
            val[ar, i] = 0
            val[ar, :, r] = 0
        keep = self.left.copy()
        self.left = np.where(got > 0, 0, self.left)       # these sensors are busy: not for the drones
        bits, served, used = super()._communicate(mid, fly)
        self.left = np.where(got > 0, np.maximum(keep - got, 0), self.left).astype(np.float32)
        if self.store:                                    # counts only once a drone has it
            self.left = (self.left + into).astype(np.float32)
            self.data = (self.data + into).astype(np.float32)
            return bits, served, used
        self.bits += got
        return bits + got, served, used

    def boxes_in(self, val):
        b = np.minimum(self.boxes, self.S - 1)
        return np.broadcast_to(b[..., None], b.shape + val.shape[2:])

    def results(self):
        r = super().results()
        if self.store:
            r["delivered"] = self.bits.sum(1) / self.real
            r["hard_delivered"] = np.full(self.E, np.nan)       # a box does not say whose data it holds
        return r


def receivers_at_panels(scenarios):
    """An ordinary receiver exactly where each panel hangs."""
    n = max(len(s.panels) for s in scenarios)
    R, host = np.zeros((len(scenarios), n, 3), np.float32), np.full((len(scenarios), n), -10)
    for e, s in enumerate(scenarios):
        for i, p in enumerate(s.panels):
            R[e, i] = p.x, p.y, p.z
            host[e, i] = p.host if p.mode == "transmit" else -1
    return R, host


def changed(s, panels=None, drones=0):
    s = copy.deepcopy(s)
    if panels is not None:
        s.panels = panels
    s.fleet.count += drones
    return s


def grounded(policy):
    """Drones that stay at home: what the receivers collect alone."""
    def p(w):
        w.landed[:] = True
        return np.zeros((w.E, w.D, 3), np.float32)
    return p
