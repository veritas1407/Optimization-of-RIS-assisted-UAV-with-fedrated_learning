"""3D replay of a mission in a real neighbourhood: one HTML file that works offline."""
from __future__ import annotations

import numpy as np

from v10.planner import fly
from v10.view import page

from .atlas import Model
from .design import Bench, equipped
from .world import FLOOR, World

KEY = '<div><i style="background:#6a4fc0"></i>storage box or receiver</div>'


def replay(s, items=(), policy=None, seed=0, raw=None, bench=None):
    b = bench or Bench(s, Model(s))
    sc, dev = equipped(s, list(items))
    w = World([sc], devices=[dev], maps=[b.maps(items)])
    res, log = fly(w, policy, [seed], record=True)
    D, S = sc.fleet.count, s.n_sensors
    box = {int(k): i for i, k in enumerate(w.dev_box[0]) if k >= 0}               # sensor slot -> device
    r = lambda a, k=1: np.round(np.asarray(a, float), k).tolist()                 # noqa: E731
    w0, w1 = r(w.w0[0, :S]), r(w.w1[0, :S])
    total, got = float(w.real[0]), 0.0
    w.reset([seed])
    data = np.maximum(r(w.data[0, :S] / 1e3), 1e-3).tolist()
    frame = lambda pos, sen, left, kj, link: {"pos": r(pos), "sen": r(sen), "left": r(left / 1e3),   # noqa: E731
                                              "kj": round(float(kj) / 1e3, 2), "link": link, "got": round(got / total, 4)}
    T = [frame(w.pos[0, :D], w.sen[0, :S], w.left[0, :S], w.energy[0].sum(), [])]
    before, still = w.pos[0, :D].copy(), np.zeros(D, int)
    for x in log[:sc.n_slots]:
        got += float(x["bits"][0].sum())
        link = [[S + box[i] if i in box else i, int(k), int(p)]
                for i, (k, p) in enumerate(zip(x["served"][0], x["panel"][0])) if k >= 0]
        pos = x["pos"][0, :D].copy()
        still = np.where(np.abs(pos - before).sum(1) < 1e-3, still + 1, 0)
        before = pos.copy()
        for k in np.flatnonzero(still > 1):                                       # landed: show it on the ground
            f = w.floor[0, int(pos[k, 0] / FLOOR), int(pos[k, 1] / FLOOR)]
            pos[k, 2] = max(f - 8, 0) + 2 if np.isfinite(f) else pos[k, 2]
        T.append(frame(pos, x["sensors"][0, :S], x["left"][0, :S], x["energy"][0].sum(), link))
    d = sc.to_dict()
    m = {k: d[k] for k in ("area", "slot_s", "buildings", "panels", "no_fly")}
    m |= {"altitude": sc.fleet.altitude, "home": sc.fleet.home, "home_radius": sc.fleet.home_radius, "data": data,
          "w0": w0, "w1": w1, "t": T, "devices": dev}
    if raw:
        known = [q["height"] for q in raw["buildings"] if q["height"]]
        usual = float(np.median(known)) if known else 9.0
        m["outlines"] = [{"polygon": q["polygon"], "h": q["height"] or usual} for q in raw["buildings"]]
    return m, {k: float(v[0]) for k, v in res.items()}


def write(path, s, items=(), policy=None, seed=0, raw=None, bench=None):
    m, res = replay(s, items, policy, seed, raw, bench)
    return page(path, m, res, s, policy, KEY)
