"""Radio maps of a place: the gain from every fixed point (sensor, panel, box) to the air above it.

Two makers, one format:
  * ``model``  v11/radio.py, about 25 times cheaper; drones plan with it;
  * ``traced`` Sionna RT, v11/raytrace.py; the world the final tests fly in.
A map holds the mean power gain, free-space loss included, on a grid of cells x cells x heights.
"""
from __future__ import annotations

import numpy as np

from v10 import physics as ph
from v10.scenario import MATERIALS

from . import radio

CELL = 12.5
STRAIGHT = slice(0, 4)               # path families that arrive close to the straight direction


def grid(size, altitude, levels=3, cell=CELL):
    n = int(round(size / cell))
    c = (np.arange(n) + 0.5) * cell
    return c, np.linspace(altitude[0], altitude[1], levels)


class Model:
    """Links of one scenario by the fast model."""

    def __init__(self, s):
        self.s, ghz = s, s.radio.ghz
        self.box, self.wall, self.eps = (x[None] for x in radio.boxes(s.buildings, ghz, MATERIALS))
        self.ghz, self.ground = np.array([ghz]), np.array([radio.permittivity("concrete", ghz)])

    def gain(self, A, B, straight=False, host=None, use_b=None):
        """Power gain (A, B). ``straight``: only paths a panel can aim at. ``host``: building index per A
        whose walls that end does not pay for (transmissive panels)."""
        A, B = np.asarray(A, float)[None], np.asarray(B, float)[None]
        if A.shape[1] == 0 or B.shape[1] == 0:
            return np.zeros((A.shape[1], B.shape[1]))
        skip = None if host is None else np.broadcast_to(np.asarray(host)[None, :, None], (1, A.shape[1], B.shape[1]))
        seen = (np.zeros((1, A.shape[1], 1, 8)), np.full((1, A.shape[1]), -1)) if straight else None
        P, _ = radio.links(A, B, self.box, self.wall, self.eps, self.ground, self.ghz, skip=skip, seen=seen,
                           use_b=None if use_b is None else use_b[None], second=not straight)
        p = P[0][..., STRAIGHT].sum(-1) if straight else radio.total(P[0])
        d = np.linalg.norm(A[0][:, None] - B[0][None], axis=-1)
        return p * 10 ** (-ph.fspl_db(d, self.ghz[0]) / 10)

    def maps(self, A, straight=False, host=None, levels=3):
        """(A, levels, n, n) maps; cells inside buildings are 0."""
        s = self.s
        c, z = grid(s.area[0], s.fleet.altitude, levels)
        P = np.stack(np.meshgrid(z, c, c, indexing="ij"), -1)[..., [1, 2, 0]]
        inside = np.zeros(P.shape[:-1], bool)
        for b in self.box[0]:
            dx, dy = P[..., 0] - b[0], P[..., 1] - b[1]
            inside |= (np.abs(b[4] * dx + b[5] * dy) < b[2]) & (np.abs(-b[5] * dx + b[4] * dy) < b[3]) & (P[..., 2] < b[6])
        out = self.gain(A, P.reshape(-1, 3), straight, host, use_b=~inside.ravel())
        return out.reshape(len(A), *inside.shape).astype(np.float32) * ~inside


class Traced:
    """Links of one scenario by ray tracing; needs the raw outlines from Overture."""

    def __init__(self, s, raw):
        from . import raytrace
        self.s, self.rt, self.sc = s, raytrace, raytrace.scene(raw, s.radio.ghz)

    def gain(self, A, B, straight=False, host=None):
        if len(A) == 0 or len(B) == 0:
            return np.zeros((len(A), len(B)))
        return self.rt.links(self.sc, A, B, **({"specular_reflection": False} if straight else {}))

    def maps(self, A, straight=False, host=None, levels=3, samples=1_000_000):
        s = self.s
        _, z = grid(s.area[0], s.fleet.altitude, levels)
        if len(A) == 0:
            n = int(round(s.area[0] / CELL))
            return np.zeros((0, levels, n, n), np.float32)
        return self.rt.maps(self.sc, A, s.area[0], z, CELL, samples, **({"specular_reflection": False} if straight else {}))


def atlas(maker, sensors, devices=()):
    """Everything the world needs. ``devices``: dicts with kind panel | box | wired and x, y, z."""
    P = [d for d in devices if d["kind"] == "panel"]
    R = [d for d in devices if d["kind"] != "panel"]
    f = lambda D: np.array([[d["x"], d["y"], d["z"]] for d in D], float).reshape(-1, 3)   # noqa: E731
    sen, p, r = np.asarray(sensors, float), f(P), f(R)
    host = [-1 if d.get("host") is None else d["host"] for d in P]
    return {"sen_air": maker.maps(sen), "pan_air": maker.maps(p, True, host), "dev_air": maker.maps(r),
            "sen_pan": maker.gain(p, sen, True, host).T, "sen_dev": maker.gain(sen, r)}
