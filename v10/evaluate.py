"""Paired tests on scenarios nobody was trained or tuned on.

Every policy flies the same missions. Because scenarios differ by orders of magnitude in bits, the
summary is the geometric mean of the per-scenario ratio to the planner, with a 95 % bootstrap
interval over scenarios.
"""
from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .env import World
from .generate import LARGE, SIZES, split
from .planner import Planner, Straight, fly

KEYS = ("bits_per_joule", "delivered", "hard_delivered", "energy_kj", "home", "battery_ok", "panel_share")


MODEL = Path(__file__).parent / "models" / "seed0.pt"


def make(policy):
    """straight | planner | network | look-ahead-rules | look-ahead; the network and the look-ahead
    take another model as ``network:file.pt`` and ``look-ahead:file.pt``."""
    name, _, path = str(policy).partition(":")
    if name == "planner":
        return Planner()
    if name == "straight":
        return Straight()
    import torch

    from .lookahead import LookAhead
    from .policy import Learned
    torch.set_num_threads(1)
    if name == "look-ahead-rules":
        return LookAhead()
    if name in ("network", "look-ahead"):
        return (Learned if name == "network" else LookAhead).load(path or MODEL)
    raise ValueError(f"unknown policy '{policy}': straight, planner, network, look-ahead-rules or look-ahead")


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


def unseen(n=240):
    return split("test", n, sizes=SIZES)


def larger(n=60):
    """7-10 drones and 45-80 sensors; training had 1-6 drones and 6-42 sensors."""
    return split("test", n, 10_000, sizes=LARGE)


def full_test(models, n=240, n_large=60, workers=4, log=print):
    """Everything reported in v10/README.md. ``models``: one file per training seed."""
    out = {}
    for name, sc in (("unseen", unseen(n)), ("larger", larger(n_large))):
        kinds = np.array([s.name.split("-")[0] for s in sc])
        R = {}
        for p in ["planner", "straight", "look-ahead-rules"] + [f"{k}:{m}" for k in ("network", "look-ahead") for m in models]:
            R[p] = run(p, sc, workers=workers, chunk=20)
            log(name, p, "%+.2f %% [%.2f, %.2f]" % ratio(R[p]["bits_per_joule"], R["planner"]["bits_per_joule"]), flush=True)
        # the seeds of one method count as one policy: average their results per scenario
        for k in ("network", "look-ahead"):
            r = [R.pop(f"{k}:{m}") for m in models]
            if r:
                R[k] = {q: np.mean([x[q] for x in r], 0) for q in KEYS}
                R[k]["bits_per_joule"] = np.exp(np.mean([np.log(x["bits_per_joule"]) for x in r], 0))
                R[k]["seeds"] = [ratio(x["bits_per_joule"], R["planner"]["bits_per_joule"]) for x in r]
        base = R["planner"]
        d = {"scenarios": len(sc), "policies": {}}
        for p, r in R.items():
            d["policies"][p] = {"mean": _mean(r), "gain_percent": ratio(r["bits_per_joule"], base["bits_per_joule"]),
                                "collected_points": points(r["delivered"], base["delivered"]),
                                "shadowed_points": points(r["hard_delivered"], base["hard_delivered"]),
                                "by_kind": {k: ratio(r["bits_per_joule"][kinds == k], base["bits_per_joule"][kinds == k])
                                            for k in np.unique(kinds)}} | ({"seeds": r["seeds"]} if "seeds" in r else {})
        if "look-ahead" in R:
            d["learned_against_rule_proposals"] = ratio(R["look-ahead"]["bits_per_joule"],
                                                        R["look-ahead-rules"]["bits_per_joule"])
        has = np.array([len(s.panels) > 0 for s in sc])
        off = run("planner", [without_panels(s) for s in sc if s.panels], np.flatnonzero(has), workers=workers)
        d["panels"] = {
            "scenarios": int(has.sum()), "gain_percent": ratio(base["bits_per_joule"][has], off["bits_per_joule"]),
            "collected_points": points(base["delivered"][has], off["delivered"]),
            "shadowed_points": points(base["hard_delivered"][has], off["hard_delivered"]),
            "by_kind": {k: ratio(base["bits_per_joule"][has][kinds[has] == k], off["bits_per_joule"][kinds[has] == k])
                        for k in np.unique(kinds[has])}}
        out[name] = d
    return out


def _mean(r):
    return {k: float(np.nanmean(r[k])) for k in KEYS}
