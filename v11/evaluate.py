"""Policies by name, and paired tests in the 26 test neighbourhoods flown in the ray-traced world."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v10.planner import Planner, PlannerParams, Straight, fly

MODELS = Path(__file__).parent / "models"
OLD = Path(__file__).parent.parent / "v10" / "models" / "seed0.pt"
KEYS = ("bits_per_joule", "delivered", "hard_delivered", "energy_kj", "home")


def params():
    f = MODELS / "planner.json"
    return PlannerParams(**json.loads(f.read_text())["params"]) if f.exists() else PlannerParams.tuned()


def make(policy="planner"):
    """straight | planner | v10-planner | v10-look-ahead | network[:file] | rules | look-ahead[:file]"""
    name, _, path = str(policy).partition(":")
    if name == "straight":
        return Straight()
    if name == "planner":
        return Planner(params())
    if name == "v10-planner":
        return Planner()
    import torch

    from v10.lookahead import LookAhead
    from v10.policy import Learned
    torch.set_num_threads(1)
    if name == "v10-look-ahead":
        return LookAhead.load(OLD)
    if name == "rules":
        return LookAhead(params=params())
    if name in ("network", "look-ahead"):
        return (Learned if name == "network" else LookAhead).load(path or MODELS / "seed0.pt")
    raise ValueError(f"unknown policy '{policy}'")


def ratio(x, city, n=4000):
    """Geometric mean of the ratios in percent with a 95 % interval; neighbourhoods are resampled, not missions."""
    x, city = np.log(np.asarray(x)), np.asarray(city)
    m, lo, hi = mean(x, city, n)
    f = lambda v: 100 * (np.exp(v) - 1)                                          # noqa: E731
    return float(f(m)), float(f(lo)), float(f(hi))


def mean(x, city, n=4000):
    """Mean over neighbourhoods with a 95 % bootstrap interval over neighbourhoods."""
    x = np.asarray(x, float)
    c = np.array([np.nanmean(x[city == k]) for k in np.unique(city) if np.isfinite(x[city == k]).any()])
    b = c[np.random.default_rng(0).integers(0, len(c), (n, len(c)))].mean(1)
    return float(c.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def _job(a):
    import pickle

    from .design import Bench
    from .study import load
    f, policy, design, flights, world = a
    d, t = load(f), pickle.loads(Path(f).with_suffix(".traced").read_bytes())
    mine, real = Bench(d["scenario"], None, d["maps"]), Bench(d["scenario"], None, t["base"])
    items = []
    if design != "nothing":
        from .atlas import Model
        mine.m, real.known = Model(d["scenario"]), t["known"]
        items = json.loads(Path(f).with_suffix(".designs.json").read_text())[design]
    r = mine.fly([items], np.arange(flights), make(policy), real if world == "traced" else None)
    return {k: r[k][0] for k in KEYS}


def test(folder, policies, design="nothing", flights=16, world="traced", workers=4, log=print):
    F = sorted(str(f) for f in Path(folder).glob("*.pkl"))
    city = np.array([Path(f).stem.rsplit("-", 1)[0] for f in F])
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        for p in policies:
            r = list(ex.map(_job, [(f, p, design, flights, world) for f in F]))
            out[p] = {k: np.array([x[k] for x in r]) for k in KEYS}
            g = np.exp(np.log(out[p]["bits_per_joule"] / out[policies[0]]["bits_per_joule"]).mean(1))
            log(p, "%+.2f %% [%.2f, %.2f]" % ratio(g, city), "collected %.1f %%" % (100 * out[p]["delivered"].mean()),
                "home", out[p]["home"].mean(), flush=True)
    return city, out


if __name__ == "__main__":
    test(sys.argv[1], sys.argv[2:])
