"""Paired tests on scenarios nobody was trained or tuned on.

Every policy flies the same missions. Because scenarios differ by orders of magnitude in bits, the
summary is the geometric mean of the per-scenario ratio to the planner, with a 95 % bootstrap
interval over scenarios.
"""
from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .env import World
from .generate import LARGE, SIZES, split
from .planner import Planner, Straight, fly

KEYS = ("bits_per_joule", "delivered", "hard_delivered", "energy_kj", "home", "battery_ok", "panel_share")


def make(policy):
    if policy == "planner":
        return Planner()
    if policy == "straight":
        return Straight()
    import torch

    from .policy import Learned
    torch.set_num_threads(1)
    return Learned.load(policy)


def without_panels(s):
    s = copy.deepcopy(s)
    s.panels = []
    return s


def _job(a):
    policy, scenarios, seeds = a
    r = fly(World(scenarios), make(policy), seeds)
    return {k: r[k] for k in KEYS}


def run(policy, scenarios, seeds=None, workers=4, chunk=25):
    """Results of one policy on every scenario, one mission each."""
    seeds = np.arange(len(scenarios)) if seeds is None else np.asarray(seeds)
    order = np.argsort([s.fleet.count * s.n_sensors * s.n_slots for s in scenarios], kind="stable")
    parts = [order[i:i + chunk] for i in range(0, len(order), chunk)]    # similar sizes together
    jobs = [(policy, [scenarios[i] for i in p], seeds[p]) for p in parts]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_job, jobs))
    else:
        res = [_job(j) for j in jobs]
    back = np.argsort(np.concatenate(parts))
    return {k: np.concatenate([r[k] for r in res])[back] for k in KEYS}


def ratio(a, b, n=4000):
    """Geometric mean gain of a over b in percent, with a 95 % bootstrap interval."""
    x = np.log(np.asarray(a) / np.asarray(b))
    rng = np.random.default_rng(0)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    f = lambda v: float(100 * (np.exp(v) - 1))                                   # noqa: E731
    return f(x.mean()), f(np.quantile(m, .025)), f(np.quantile(m, .975))


def points(a, b, n=4000):
    """Mean difference in percentage points, ignoring scenarios where it is undefined."""
    d = 100 * (np.asarray(a) - np.asarray(b))
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))


def test_sets(n=250, n_large=100):
    return {"unseen": split("test", n, sizes=SIZES), "larger": split("test", n_large, 10_000, sizes=LARGE)}


def full_test(models, n=250, n_large=100, workers=4):
    """Everything reported in the README. ``models``: checkpoint paths, one per training seed."""
    out = {}
    for name, sc in test_sets(n, n_large).items():
        base = run("planner", sc, workers=workers)
        line = run("straight", sc, workers=workers)
        R = {m: run(m, sc, workers=workers) for m in models}
        d = {"scenarios": len(sc), "planner": _mean(base), "straight": _mean(line),
             "planner_vs_straight": ratio(base["bits_per_joule"], line["bits_per_joule"])}
        kinds = np.array([s.name.split("-")[0] for s in sc])
        if models:
            d["learned"] = {m: _mean(r) for m, r in R.items()}
            d["learned_vs_planner_each_seed"] = [ratio(r["bits_per_joule"], base["bits_per_joule"]) for r in R.values()]
            avg = np.exp(np.mean([np.log(r["bits_per_joule"]) for r in R.values()], 0))
            d["learned_vs_planner"] = ratio(avg, base["bits_per_joule"])
            d["learned_delivered_points"] = points(np.mean([r["delivered"] for r in R.values()], 0), base["delivered"])
            d["learned_hard_points"] = points(np.mean([r["hard_delivered"] for r in R.values()], 0),
                                              base["hard_delivered"])
            d["by_kind"] = {k: ratio(avg[kinds == k], base["bits_per_joule"][kinds == k]) for k in np.unique(kinds)}
        has = np.array([len(s.panels) > 0 for s in sc])
        some = [s for s in sc if s.panels]
        seeds = np.flatnonzero(has)
        off = run("planner", [without_panels(s) for s in some], seeds, workers=workers)
        d["panels_with_planner"] = {
            "scenarios": len(some), "bits_per_joule": ratio(base["bits_per_joule"][has], off["bits_per_joule"]),
            "delivered_points": points(base["delivered"][has], off["delivered"]),
            "hard_points": points(base["hard_delivered"][has], off["hard_delivered"]),
            "by_kind": {k: ratio(base["bits_per_joule"][has][kinds[has] == k], off["bits_per_joule"][kinds[has] == k])
                        for k in np.unique(kinds[has])}}
        out[name] = d
    return out


def _mean(r):
    return {k: float(np.nanmean(v)) for k, v in r.items()}
