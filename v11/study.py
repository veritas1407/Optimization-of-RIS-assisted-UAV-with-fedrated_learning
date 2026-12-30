"""What is worth installing? 26 real neighbourhoods, two radio bands, judged by the ray tracer.

    python -m v11.data test D            missions and the drones' own (fast) maps
    python -m v11.study choose D         what to install where, by the fast model only
    python -m v11.study trace D          ray-traced maps of the same missions (needs Sionna RT)
    python -m v11.study fly D OUT.json   fly everything in the ray-traced world

Nothing is chosen with the ray tracer, so it is a fair judge of the choices.
"""
from __future__ import annotations

import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v10.scenario import Scenario

from . import cities
from .atlas import Model
from .design import ARRAY_DB, KINDS, PRICES, Bench, Site, design

BUDGET = 8.0                                     # the price of one more drone
SINGLES = {"panel 1 m": ("panel", dict(size=1.0)), "panel 2 m": ("panel", dict(size=2.0)),
           "box, 1 antenna": ("box", dict(array_db=0.0)), "box, 64 antennas": ("box", dict(array_db=ARRAY_DB)),
           "wired receiver": ("wired", dict(array_db=ARRAY_DB))}
MIXES = {"best mix": KINDS, "panels only": ("panel",), "boxes only": ("box",)}
FLIGHTS = 40


def load(f):
    d = pickle.loads(Path(f).read_bytes())
    return d | {"scenario": Scenario.from_dict(d["scenario"])}


def choose(f):
    out = Path(f).with_suffix(".designs.json")
    if out.exists():
        return str(out)
    d = load(f)
    s = d["scenario"]
    m = Model(s)
    b, site = Bench(s, m, d["maps"]), Site(s, m)
    D = {"nothing": [], "one more drone": [{"kind": "drone"}]}
    for name, (kind, kw) in SINGLES.items():
        price = {k: 1.0 for k in PRICES}
        D[name] = design(s, 1.0, price, (kind,), site=site, bench=b, tries=4, **kw)[0]
    # a panel that did not pay in the fast model is still installed, at the best place found
    for name, (kind, kw) in SINGLES.items():
        if not D[name]:
            D[name] = site.panels(1, **kw) if kind == "panel" else site.boxes(1, kind, **kw)
    for name, kinds in MIXES.items():
        D[name] = design(s, BUDGET, PRICES, kinds, site=site, bench=b, tries=2)[0]
    out.write_text(json.dumps(D, indent=1))
    return str(out)


def trace(f):
    from .atlas import Traced
    out = Path(f).with_suffix(".traced")
    if out.exists():
        return
    d = load(f)
    s = d["scenario"]
    m = Traced(s, cities.raw(Path(f).stem.rsplit("-", 1)[0]))
    b = Bench(s, m)
    for items in json.loads(Path(f).with_suffix(".designs.json").read_text()).values():
        b.maps(items)
    out.write_bytes(pickle.dumps({"base": b.base, "known": b.known}))


def _mean(x):
    return float(np.nanmean(x)) if np.isfinite(x).any() else None


def score(job):
    """Every design, flown in the fast model and in the ray-traced world: {design: {world: results}}."""
    f, policy = job
    from .evaluate import make
    d, t = load(f), pickle.loads(Path(f).with_suffix(".traced").read_bytes())
    D = json.loads(Path(f).with_suffix(".designs.json").read_text())
    s, m = d["scenario"], Model(d["scenario"])
    mine, real = Bench(s, m, d["maps"]), Bench(s, None, t["base"])
    real.known = t["known"]
    seeds, out = np.arange(FLIGHTS), {}
    for world, truth in (("model", None), ("traced", real)):
        r = mine.fly(list(D.values()), seeds, make(policy), truth)
        for i, k in enumerate(D):
            out.setdefault(k, {})[world] = {q: _mean(r[q][i]) for q in
                                            ("delivered", "energy_kj", "bits_per_joule", "home", "panel_share", "hard_delivered")}
    return {"file": Path(f).stem, "ghz": s.radio.ghz, "drones": s.fleet.count, "designs": D, "results": out}


def main(what, folder, out=None, workers=4):
    F = sorted(str(f) for f in Path(folder).glob("*.pkl"))
    if what == "trace":
        for i, f in enumerate(F):
            trace(f)
            print(i + 1, len(F), f, flush=True)
        return
    with ProcessPoolExecutor(int(workers)) as ex:
        if what == "choose":
            for i, f in enumerate(ex.map(choose, F)):
                print(i + 1, len(F), f, flush=True)
        else:
            R = list(ex.map(score, [(f, "planner") for f in F]))
            Path(out).write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
