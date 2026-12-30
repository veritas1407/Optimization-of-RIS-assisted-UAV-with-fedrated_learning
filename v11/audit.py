"""Fly missions and check every stretch of every flight, in v10's world and in v11's.

    python -m v11.audit [out.json]            v10's 240 test scenarios
    python -m v11.audit out.json FOLDER       the 52 missions in real cities, 20 flights each

Between two slots the check follows the drones' actual motion: constant acceleration, or for a v11 drone
that brakes at once, full braking. Distances are taken at 41 moments per slot.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v10.env import World as World10, in_rects
from v10.evaluate import unseen
from v10.planner import Planner

from .world import World

U = np.linspace(0, 1, 41)[:, None, None, None]


def paths(w, x0, v0, v1):
    """Positions (41, E, D, 3) during the slot that led from x0 to w.pos."""
    x1, T, a = w.pos, w.dt[:, None, None], w.a_max[:, None, None]
    P = x0 + (v0 * U + (v1 - v0) * U * U / 2) * T
    s = np.linalg.norm(v0[..., :2], axis=-1, keepdims=True)
    t = np.minimum(U * T, s / a)
    brake = x0 + v0 * (t - a * t * t / 2 / np.maximum(s, 1e-9))
    miss = lambda Q: np.linalg.norm(Q[-1, ..., :2] - x1[..., :2], axis=-1)          # noqa: E731
    P = np.where((miss(P) > .02)[None, ..., None], np.where((miss(brake) < .05)[None, ..., None], brake, x0 + U * (x1 - x0)), P)
    P[..., 2] = (x0 + U * (x1 - x0))[..., 2]
    return P


def audit(w, policy, seeds):
    """Counts per mission: crossings, closest approach (share of the separation), acceleration, idle energy."""
    w.reset(seeds)
    n, cross = 0, np.zeros(w.E)
    gap, acc, idle, over = np.full(w.E, np.inf), np.zeros(w.E), np.zeros(w.E), 0
    for _ in range(w.M):
        x0, v0, e0 = w.pos.astype(float), w.vel.astype(float), w.energy.sum(1)
        fly = w.dmask & ~w.landed & (w.slot < w.slots)[:, None]
        none = ~((w.left > 1) & w.smask & (w.w1 > (w.slot * w.dt)[:, None])).any(1)
        w.step(policy(w))
        v1 = getattr(w, "v_end", w.vel).astype(float)
        idle += (w.energy.sum(1) - e0) * none
        P = paths(w, x0, v0, v1)
        hit = np.zeros_like(fly)
        for Q in P:
            hit |= (in_rects(Q[..., :2].astype(np.float32), w.box, 0.0) & (Q[..., 2:3] < w.box[:, None, :, 6])).any(-1)
        cross += (hit & fly).sum(1)
        d = np.linalg.norm(P[:, :, :, None] - P[:, :, None], axis=-1).min(0)
        both = fly[:, :, None] & fly[:, None] & ~np.eye(w.D, dtype=bool)
        gap = np.minimum(gap, np.where(both, d, np.inf).min((1, 2)) / w.sep)
        a = np.linalg.norm(v1[..., :2] - v0[..., :2], axis=-1) / w.dt[:, None] / w.a_max[:, None] * fly
        acc = np.maximum(acc, a.max(1))
        over += int((a > 1.01).sum())
        n += int(fly.sum())
    return {"flown_slots": n, "crossings": cross, "gap": gap, "acceleration": acc, "too_hard": over, "idle": idle,
            "energy": w.energy.sum(1), "home": w.results()["home"]}


def _job(a):
    kind, i = a
    s = unseen()[i::8]
    return audit((World10 if kind == "v10" else World)(s), Planner(), np.arange(240)[i::8])


def _city(f):
    from .evaluate import make
    from .study import load
    d = load(f)
    return audit(World([d["scenario"]] * 20, maps=[d["maps"]] * 20), make("planner"), np.arange(900, 920))


def summary(R):
    c = lambda k: np.concatenate([r[k] for r in R])                                 # noqa: E731
    return {"missions": len(c("gap")), "flown_slots": sum(r["flown_slots"] for r in R),
            "missions_through_a_building": int((c("crossings") > 0).sum()),
            "missions_closer_than_the_separation": int((c("gap") < .99).sum()),
            "missions_closer_than_a_quarter_of_it": int((c("gap") < .25).sum()),
            "slots_over_the_acceleration_limit": sum(r["too_hard"] for r in R),
            "hardest_acceleration": float(c("acceleration").max()),
            "energy_with_nothing_left_to_do_percent": float(100 * c("idle").sum() / c("energy").sum()),
            "all_home_percent": float(100 * c("home").mean())}


def main(out=None, folder=None):
    res = {}
    with ProcessPoolExecutor(4) as ex:
        if folder:
            res["cities"] = summary(list(ex.map(_city, sorted(Path(folder).glob("*.pkl")))))
        else:
            res = {kind: summary(list(ex.map(_job, [(kind, i) for i in range(8)]))) for kind in ("v10", "v11")}
    print(json.dumps(res, indent=1))
    if out:
        Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
