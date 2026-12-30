"""Tune the planner and train the network in the corrected world, on the 40 training neighbourhoods.

    python -m v11.data train D && python -m v11.train D OUT [minutes]

The method is v10/train.py's: fly, rewind, change one drone's plan, fly the rest again, learn what the
change was worth. The last eight neighbourhoods are kept for choosing settings.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from v10 import physics as ph
from v10.planner import GRID, Planner, PlannerParams, fly
from v10.train import explained, fit, what_if

from .cities import names
from .data import load
from .evaluate import MODELS, params
from .world import World

HELD_OUT = 8


def pool(folder, part="train"):
    held = set(names("train")[-HELD_OUT:])
    return [m for m in load(folder) if (m[0].name.rsplit("-", 1)[0] in held) == (part == "val")]


def vary(s, rng):
    """The same place with another team, demand, wind, battery; its radio maps stay valid."""
    s = copy.deepcopy(s)
    g, f = s.sensors[0], s.fleet
    n0, old = f.count, s.duration_s
    f.count = int(rng.integers(1, 7))
    f.channels = int(rng.choice([1, 1, 2]))
    s.duration_s = float(rng.choice([75, 100, 125, 150, 200]))
    k = rng.uniform(.5, 1.6) * f.count * f.channels / n0 * s.duration_s / old
    g.data_mb = [float(k * x) for x in g.data_mb]
    g.window_s = float(rng.uniform(.25, .6) * s.duration_s)
    a = rng.uniform(0, 2 * np.pi)
    s.wind = (rng.uniform(0, 7) * np.array([np.cos(a), np.sin(a)])).tolist()
    if rng.random() < .3:
        f.battery_kj = float(rng.uniform(.7, 1.1) * s.duration_s * 1.25 * ph.P_MIN / 1e3)
    return s


def world(missions, **kw):
    s, d, m = zip(*missions)
    return World(list(s), devices=list(d), maps=list(m), **kw)


def _varied(P, rng, n):
    out = []
    while len(out) < n:
        s, d, m = P[rng.integers(len(P))]
        v = vary(s, rng)
        try:
            v.validate()
            world([(v, d, m)])
        except ValueError:                                       # no room for that many drones here
            continue
        out.append((v, d, m))
    return out


def _score(a):
    folder, p = a
    P = pool(folder)
    M = _varied(P, np.random.default_rng(21), 64)
    return np.log(np.maximum(fly(world(M), Planner(p), np.arange(64))["bits_per_joule"], 1e-3))


def tune(folder, n=64, rounds=3, workers=4):
    rng, base = np.random.default_rng(0), PlannerParams.tuned()
    draw = lambda: PlannerParams(**{k: float(rng.uniform(*r)) for k, r in GRID.items()} |        # noqa: E731
                                 {"reach": float(np.exp(rng.uniform(np.log(20), np.log(1000))))})
    C, tried, val, ref = [base] + [draw() for _ in range(n - 1)], [], [], None
    with ProcessPoolExecutor(workers) as ex:
        for r in range(rounds + 1):
            v = np.array(list(ex.map(_score, [(folder, c) for c in C])))
            ref = v[0] if r == 0 else ref
            tried, val = tried + C, val + (v - ref).mean(1).tolist()
            C = []
            for i in np.argsort(val)[::-1][:8]:
                for _ in range(n // 16):
                    c = asdict(tried[i])
                    for k, (a, b) in GRID.items():
                        if rng.random() < .6:
                            z = rng.normal() * .15 * .6 ** r
                            c[k] = float(np.clip(c[k] * np.exp(3 * z) if k == "reach" else c[k] + z * (b - a), a, b))
                    C.append(PlannerParams(**c))
    j = int(np.argmax(val))
    return {"params": asdict(tried[j]), "gain_over_v10_planner": float(np.exp(val[j]) - 1), "candidates": len(tried)}


def _collect(a):
    import torch
    from v10.policy import Learned
    folder, seed, minutes, passes = a
    torch.set_num_threads(1)
    rng, P, pol = np.random.default_rng([31, seed]), pool(folder), Learned(params=params())
    parts, t0 = [], time.time()
    while time.time() - t0 < 60 * minutes:
        M = sorted(_varied(P, rng, 48), key=lambda m: m[0].n_slots)
        for c in (0, 24):
            parts.append(what_if(world(M[c:c + 24]), rng.integers(0, 2 ** 31, 24), pol, rng, passes))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def collect(folder, out, minutes=10.0, workers=4, passes=16, seed=0):
    with ProcessPoolExecutor(workers) as ex:
        R = list(ex.map(_collect, [(folder, 100 * seed + i, float(minutes), passes) for i in range(workers)]))
    np.savez(out, **{k: np.concatenate([r[k] for r in R]) for k in R[0]})
    return sum(len(r["y"]) for r in R)


def fit_seed(folder, data, out, seed=0, epochs=6, start=None):
    """One network. ``start``: weights to begin from (v10's network has seen many other worlds)."""
    import torch
    from v10.policy import Advantage, Learned
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    d = dict(np.load(data))
    n = len(d["y"])
    cut = int(.95 * n)
    net = Learned.load(start).net if start else Advantage(64)
    mse = fit(net, d, epochs=epochs, lr=1e-3 if start else 3e-3, rng=np.random.default_rng([3, seed]), idx=np.arange(cut))
    r2 = explained(net, d, np.arange(cut, n))
    M = _varied(pool(folder, "val"), np.random.default_rng(22), 96)
    w, tried = world(M), {}
    ref = np.log(fly(w, Planner(params()), np.arange(96))["bits_per_joule"])
    for m in (.1, .2, .4, .7, 1.0, 1.5):
        tried[m] = float(np.exp((np.log(fly(w, Learned(net, params(), m), np.arange(96))["bits_per_joule"]) - ref).mean()) - 1)
    best = max(tried, key=tried.get)
    Learned(net, params(), best).save(out)
    info = {"seed": seed, "labels": cut, "epochs": epochs, "start": "v10" if start else "random", "train_mse": mse,
            "explained_variance": r2, "margin": best, "validation_gain": tried}
    Path(out).with_suffix(".json").write_text(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    D, OUT = sys.argv[1], Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "whatif.npz").exists():                        # otherwise go on from the finished data
        MODELS.mkdir(exist_ok=True)
        MODELS.joinpath("planner.json").write_text(json.dumps(tune(D), indent=1))
        print(collect(D, OUT / "whatif.npz", *map(float, sys.argv[3:4])), "labels", flush=True)
    V10 = Path(__file__).parent.parent / "v10" / "models"
    jobs = [(i, start) for i in range(3) for start in (None, V10 / f"seed{i}.pt")]      # from scratch and from v10
    with ProcessPoolExecutor(3) as ex:                           # each holds all the data in memory
        R = list(ex.map(fit_seed, [D] * 6, [OUT / "whatif.npz"] * 6, [OUT / f"{i}-{'v10' if s else 'new'}.pt" for i, s in jobs],
                        [i for i, _ in jobs], [6] * 6, [s for _, s in jobs]))
    for i in range(3):                                           # the better of the two on validation places
        best = max((r for r in R if r["seed"] == i), key=lambda r: max(r["validation_gain"].values()))
        for end in (".pt", ".json"):
            MODELS.joinpath(f"seed{i}{end}").write_bytes((OUT / f"{i}-{best['start'] if best['start'] == 'v10' else 'new'}{end}").read_bytes())
    print(json.dumps(R, indent=1))
