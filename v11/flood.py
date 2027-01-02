"""A use case: the mobile network is down after a flood, and drones fetch what the street sensors have stored.

    python -m v11.flood plan D           scenarios and where to hang battery boxes (fast model only)
    python -m v11.flood trace D          ray-traced maps of the same scenarios (needs Sionna RT)
    python -m v11.flood fly D OUT.json   all flights, judged by the ray tracer

The streets are the Fort district of Mumbai. The flood is an assumption: nothing here uses data from a real one.
Only equipment that works without power or network from outside is allowed, so drones and battery boxes.
"""
from __future__ import annotations

import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v10.scenario import Scenario, SensorGroup

from . import cities
from .atlas import Model
from .design import PRICES, Bench, Site, design

PLACE, LAYOUTS, BOXES, FLIGHTS = "mumbai", 8, 3, 20


def scenario(k, place=PLACE):
    """Sensor layout ``k``: 24 sensors at 1.5 m with 10 to 30 MB each (readings and a dozen photos), three drones, 200 s."""
    d = cities.raw(place)
    s = cities.mission(d, 9_000 + k, "3.5", sensors=24, drones=3, name=f"{place}-flood-{k}")
    s.radio.bandwidth_mhz = 1.0
    s.duration_s = 200.0
    g = s.sensors[0]
    s.sensors = [SensorGroup(positions=g.positions, height=1.5, power_dbm=14.0, data_mb=[10.0, 30.0], window_s=100.0)]
    s.validate()
    return s


def plan(f):
    s = scenario(int(Path(f).stem))
    m = Model(s)
    b = Bench(s, m)
    boxes = design(s, float(BOXES), PRICES, ("box",), site=Site(s, m), bench=b, tries=3)[0]
    Path(f).write_bytes(pickle.dumps({"scenario": s.to_dict(), "maps": b.maps([]), "boxes": boxes}))
    return f"{s.name}: {len(boxes)} boxes"


def load(f):
    d = pickle.loads(Path(f).read_bytes())
    return d | {"scenario": Scenario.from_dict(d["scenario"])}


def trace(f):
    from .atlas import Traced
    out, d = Path(f).with_suffix(".traced"), load(f)
    if not out.exists():
        b = Bench(d["scenario"], Traced(d["scenario"], cities.raw(PLACE)))
        b.maps(d["boxes"])
        out.write_bytes(pickle.dumps({"base": b.base, "known": b.known}))


def benches(f):
    """(what the drones know, what really arrives)"""
    d, t = load(f), pickle.loads(Path(f).with_suffix(".traced").read_bytes())
    s = d["scenario"]
    mine, real = Bench(s, Model(s), d["maps"]), Bench(s, None, t["base"])
    real.known = t["known"]
    return d, mine, real


def score(job):
    from .evaluate import MODELS, make
    f, policy = job
    d, mine, real = benches(f)
    p = f"look-ahead:{MODELS / 'seed0.pt'}" if policy == "look-ahead" else policy
    r = mine.fly([[], d["boxes"]], np.arange(FLIGHTS), make(p), real)
    return Path(f).stem, policy, {k: np.nanmean(r[k], 1).tolist() for k in ("delivered", "home", "energy_kj")}


def main(what, folder, out=None):
    Path(folder).mkdir(parents=True, exist_ok=True)
    F = [str(Path(folder) / f"{k}.pkl") for k in range(LAYOUTS)]
    if what == "trace":
        for f in F:
            trace(f)
            print(f, flush=True)
        return
    with ProcessPoolExecutor(4) as ex:
        if what == "plan":
            print("\n".join(ex.map(plan, F)))
            return
        R = list(ex.map(score, [(f, p) for p in ("straight", "planner", "look-ahead") for f in F]))
    res = {"layouts": LAYOUTS, "flights_per_layout": FLIGHTS, "boxes": BOXES}
    for p in ("straight", "planner", "look-ahead"):
        v = [r for _, q, r in R if q == p]
        for i, name in enumerate(("drones only", "with battery boxes")):
            x = np.array([r["delivered"][i] for r in v])
            b = x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1)
            res[f"{p}, {name}"] = {"collected_percent": [round(float(100 * q), 1) for q in (x.mean(), *np.quantile(b, [.025, .975]))],
                                   "per_layout": [round(float(100 * q), 1) for q in x],
                                   "all_home_percent": round(float(100 * np.mean([r["home"][i] for r in v])), 2)}
    print(json.dumps(res, indent=1))
    if out:
        Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
