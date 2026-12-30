"""How far are v10's and v11's links from a ray tracer? docs/radio_check.md

    python -m v11.check_radio trace FOLDER          links between random street points and drones (needs Sionna RT)
    python -m v11.check_radio compare FOLDER OUT    fit the two numbers of radio.MORE on training places, test on the others
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from v10 import physics as ph
from v10.scenario import MATERIALS

from . import cities, radio, shapes

CAP = 60.0                                       # dB below free space: nobody uses a weaker link
TRAIN = ("athens", "bogota", "boston", "denver", "kolkata", "lisbon", "madrid", "munich", "osaka", "philadelphia", "pune", "rio",
         "taipei", "warsaw")                     # the 14 places the two numbers were fitted on
BANDS = (3.5, 28.0)


def points(d, n, rng, z, street):
    """Random points: in the open at street level, or at flying height outside buildings."""
    from shapely.geometry import Point, Polygon
    B = [(Polygon(b["polygon"]).buffer(1.5), b["height"] or 9) for b in d["buildings"]]
    out = []
    while len(out) < n:
        p = np.array([*rng.uniform(30, d["size"] - 30, 2), rng.uniform(*z)])
        if not any((street or h > p[2] - 3) and q.contains(Point(p[:2])) for q, h in B):
            out.append(p)
    return np.array(out)


def trace(folder):
    from . import raytrace
    for c in cities.names("test") + list(TRAIN):
        d = cities.raw(c)
        for ghz in BANDS:
            f = Path(folder) / f"{c}_{ghz}.npz"
            if f.exists():
                continue
            rng = np.random.default_rng(1)
            tx, rx = points(d, 30, rng, (1.5, 1.5), True), points(d, 60, rng, (40, 100), False)
            sc = raytrace.scene(d, ghz)
            free = 20 * np.log10(np.linalg.norm(tx[:, None] - rx[None], axis=-1) * 4 * np.pi * ghz * 1e9 / raytrace.SPEED)
            loss = lambda **kw: -10 * np.log10(np.maximum(raytrace.links(sc, tx, rx, **kw), 1e-30)) - free     # noqa: E731
            np.savez(f, tx=tx, rx=rx, fs=free, all=loss(),
                     los=loss(depth=0, refraction=False, diffraction=False, specular_reflection=False))
            print(f, flush=True)


def load(folder, names):
    out = []
    for f in sorted(Path(folder).glob("*.npz")):
        c, ghz = f.stem.rsplit("_", 1)
        if c not in names:
            continue
        ghz, z = np.array([float(ghz)]), np.load(f)
        tx, rx = z["tx"][None], z["rx"][None]
        box, wall, eps = radio.boxes(shapes.buildings(cities.raw(c))[0], ghz[0], MATERIALS)
        parts, blocked = radio.links(tx, rx, box[None], wall[None], eps[None], np.array([radio.permittivity("concrete", ghz[0])]), ghz)
        old, b = ph.obstruction_db(tx, rx, box[None, :, :7], wall[None], ghz)
        out.append({"city": c, "ghz": ghz[0], "parts": parts[0], "blocked": blocked[0], "traced": z["all"], "clear": z["los"] < 3,
                    "v10": ph.direct_link(tx, rx, old, b, ghz)[0][0] - z["fs"]})
    return out


def total(P, a, b):
    return -10 * np.log10(P.sum(-1) + a * np.maximum(P[..., 2], P[..., 3]) ** b + 1e-12)


def compare(folder, out):
    from scipy.optimize import minimize
    test = cities.names("test")
    fit_on, D = load(folder, set(TRAIN)), load(folder, set(test))

    def miss(x):
        e = []
        for d in fit_on:
            n = ~d["clear"] & d["blocked"]
            e.append(np.abs(np.minimum(total(d["parts"][n], np.exp(x[0]), x[1]), CAP) - np.minimum(d["traced"][n], CAP)).mean())
        return np.mean(e)
    x = min((minimize(miss, [a, b], method="Nelder-Mead") for a in (-3, -1, 1) for b in (.3, .6, 1)), key=lambda r: r.fun).x
    a, b = float(np.exp(x[0])), float(x[1])
    models = {"v10": lambda d: d["v10"], "v11": lambda d: total(d["parts"], a, b)}
    res = {"fit": [a, b], "fitted_on": len({d["city"] for d in fit_on}), "tested_on": len({d["city"] for d in D}),
           "clear_share": float(np.mean([d["clear"].mean() for d in D])),
           "agree_on_clear": float(np.mean([(d["blocked"] == ~d["clear"]).mean() for d in D]))}
    q = [10, 25, 50, 75, 90]
    for g in BANDS:
        E = [d for d in D if d["ghz"] == g]
        cut = lambda y, d: np.minimum(y, CAP)[~d["clear"]]                          # noqa: E731
        r = res[f"{g:g} GHz"] = {"blocked_loss_percentiles": {"ray tracer": np.mean([np.percentile(cut(d["traced"], d), q) for d in E], 0).round(1).tolist()}}
        for k, f in models.items():
            e = [cut(f(d), d) - cut(d["traced"], d) for d in E]
            r[k] = {"clear_error_db": float(np.mean([(f(d) - d["traced"])[d["clear"]].mean() for d in E])),
                    "blocked_error_db": float(np.mean([v.mean() for v in e])),
                    "blocked_typical_miss_db": float(np.mean([np.abs(v).mean() for v in e])),
                    "blocked_correlation": float(np.mean([np.corrcoef(cut(f(d), d), cut(d["traced"], d))[0, 1] for d in E]))}
            r["blocked_loss_percentiles"][k] = np.mean([np.percentile(cut(f(d), d), q) for d in E], 0).round(1).tolist()
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"trace": trace, "compare": compare}[sys.argv[1]](*sys.argv[2:])
