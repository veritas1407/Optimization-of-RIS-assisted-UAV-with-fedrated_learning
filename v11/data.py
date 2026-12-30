"""Training and test missions in the shipped neighbourhoods, with their radio maps.

``python -m v11.data train FOLDER``  120 missions in 40 training neighbourhoods, some with a panel or a box
``python -m v11.data test FOLDER``   52 missions in 26 test neighbourhoods: one at 3.5 and one at 28 GHz
"""
from __future__ import annotations

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import cities
from .atlas import Model
from .design import Bench, Site, equipped


def seed_of(name, k):
    return 100 * (cities.names("test") + cities.names("train")).index(name) + k


def make(job):
    kind, name, k, folder = job
    f = Path(folder) / f"{name}-{k}.pkl"
    if f.exists():
        return str(f)
    band = "28" if k == (2 if kind == "train" else 1) else "3.5"
    seed = seed_of(name, k)
    s = cities.mission(cities.raw(name), seed, band, name=f"{name}-{band}")
    m, items = Model(s), []
    b = Bench(s, m)
    if kind == "train":                                         # let the network see panels and boxes
        rng = np.random.default_rng([15, seed])
        what = rng.choice(["nothing", "panels", "box", "both"], p=[.3, .3, .2, .2])
        site = Site(s, m) if what != "nothing" else None
        if what in ("panels", "both"):
            items += site.panels(int(rng.integers(1, 3)))
        if what in ("box", "both"):
            items += site.boxes(1, array_db=float(rng.choice([0, 18])))
    sc, dev = equipped(s, items)
    f.write_bytes(pickle.dumps({"scenario": sc.to_dict(), "devices": dev, "maps": b.maps(items), "items": items}))
    return str(f)


def build(kind, folder, workers=4):
    Path(folder).mkdir(parents=True, exist_ok=True)
    jobs = [(kind, n, k, str(folder)) for k in range(3 if kind == "train" else 2) for n in cities.names(kind)]
    with ProcessPoolExecutor(workers) as ex:
        for i, f in enumerate(ex.map(make, jobs)):
            print(i + 1, len(jobs), f, flush=True)


def load(folder):
    """[(scenario, devices, maps)] of a folder written by ``build``; only read folders you made yourself."""
    from v10.scenario import Scenario
    out = []
    for f in sorted(Path(folder).glob("*.pkl")):
        d = pickle.loads(f.read_bytes())
        out.append((Scenario.from_dict(d["scenario"]), d["devices"], d["maps"]))
    return out


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
