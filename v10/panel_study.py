"""The panel study: is a panel worth it, and does it matter where it hangs and how it is turned?

    python -m v10.panel_study alternatives results_v10/panel_alternatives.json
    python -m v10.panel_study placement results_v10/panel_placement.json
    python -m v10.panel_study optimised results_v10/panel_optimised.json
    python -m v10.panel_study separate results_v10/panel_separate.json
    python -m v10.panel_study separate results_v10/panel_separate_cos1.json 151 4 1.0

Scenarios are the unseen test scenarios of v10 that have panels; every variant flies the same missions
with the tuned planner. ``optimised`` repeats the comparison with alternatives at the places and angles
that ``placement`` found, so run that first. ``separate`` tells location and angle apart: a random place
with its best angles, and the best place with random angles, on the same missions. Its last argument is the power of
cos(angle) by which each element's gain falls: 0.57 in v10, 1 for a flat opening, more for narrow elements.
Another power than 0.57 repeats the search too, by link value only."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import physics as ph
from .alternatives import Variant, changed, grounded, receivers_at_panels
from .evaluate import points, ratio, unseen
from .planner import Planner, fly
from .placement import Site, candidates, place, poses, random_panels, with_panels
from .scenario import Panel, ScenarioError

KEYS = ("bits_per_joule", "delivered", "hard_delivered", "energy_kj")
PANEL = {"panel": {}, "panel, street clutter": {"clutter": True}, "panel, aimed every 2.5 s": {"update_s": 2.5},
         "panel, aimed every 1 s": {"update_s": 1.0}, "panel, aimed every 0.2 s": {"update_s": .2},
         "panel, aim off by 1 m": {"aim_error": 1.0}, "panel, aim off by 3 m": {"aim_error": 3.0},
         "panel, aim off by 10 m": {"aim_error": 10.0}, "metal plate, same place and angle": {"plate": True}}


def _alternatives(a):
    sc, seeds = a
    out, R = {}, receivers_at_panels(sc)
    bare, more = [changed(s, []) for s in sc], [changed(s, [], drones=1) for s in sc]
    out["nothing"] = fly(Variant(bare), Planner(), seeds)
    out["one more drone"] = fly(Variant(more), Planner(), seeds)
    for k, kw in PANEL.items():
        out[k] = fly(Variant(sc, **kw), Planner(), seeds)
    for k, kw in (("receiver", {}), ("receiver, street clutter", {"clutter": True})):
        w = Variant(bare, receivers=R, **kw)
        out[k] = fly(w, Planner(), seeds)
        out[k + ", no drones"] = fly(w, grounded(None), seeds)
    for k, kw in (("storage box", {}), ("storage box, street clutter", {"clutter": True})):
        out[k] = fly(Variant(bare, receivers=R, store=True, **kw), Planner(), seeds)
    # 64 antennas (18 dB) on the box, as a real 28 GHz device would have
    out["storage box, 64 antennas"] = fly(Variant(bare, receivers=R, store=True, array_db=18.0), Planner(), seeds)
    return {k: {q: v[q].tolist() for q in KEYS} for k, v in out.items()}


def turned(s, plate_only=True):
    """The scenario with every panel turned in 25 ways around its present angle."""
    out = []
    for df in (-40, -20, 0, 20, 40):
        for dt in (-40, -20, 0, 20, 40):
            q = [Panel(**{**vars(p), "facing": (p.facing + df) % 360, "tilt": float(np.clip(p.tilt + dt, -85, 85))})
                 for p in s.panels]
            try:
                out.append(with_panels(s, q))
            except ScenarioError:
                pass
    return out


def _placement(a):
    s, seed, missions = a
    seeds = 3_000_000 + 1000 * seed + np.arange(missions)
    n = len(s.panels)
    V = {"nothing": changed(s, []), "rule of thumb": s, "random place and angle": with_panels(s, random_panels(s, seed))}
    site = Site(s, candidates(s))
    best, trace = place(s, shortlist=6, missions=24, site=site)
    V["optimised"] = with_panels(s, best)
    V["optimised, flat on the wall"] = with_panels(s, place(s, shortlist=6, missions=24, turn=False, site=site)[0])
    V["optimised, link value only"] = with_panels(s, place(s, shortlist=1, site=site)[0])
    # turn the optimised panels away from their best angle
    for d in (30, 60, 90):
        V[f"optimised, turned {d} degrees away"] = with_panels(
            s, [Panel(**{**vars(p), "facing": (p.facing + d) % 360}) for p in best])
    res = {k: fly(Variant([v] * missions), Planner(), seeds) for k, v in V.items()}
    # a metal plate gets its own best angle, chosen on other missions
    T, m = turned(s), 6
    r = fly(Variant([t for t in T for _ in range(m)], plate=True), Planner(), np.tile(np.arange(m) + 700_000, len(T)))
    k = int(np.log(np.maximum(r["bits_per_joule"], 1e-9)).reshape(len(T), m).mean(1).argmax())
    res["metal plate, own best angle"] = fly(Variant([T[k]] * missions, plate=True), Planner(), seeds)
    return {"scenario": s.name, "panels": n, "value": trace, "poses": [vars(p) for p in best],
            "results": {k: {q: _mean(q, v[q]) for q in KEYS} for k, v in res.items()}}


def _spot(C, p):
    """Index of the candidate place where panel p hangs."""
    return min(range(len(C)), key=lambda j: abs(C[j][0] - p.x) + abs(C[j][1] - p.y) + abs(C[j][2] - p.z)
               + 1e3 * (C[j][4] != p.mode))


def element_power(q):
    """Change the element pattern to cos^q, keeping the gain straight ahead."""
    old = (ph.ELEM_Q + 1) ** .25
    ph.ELEM_Q = q
    ph.FADE *= old / (q + 1) ** .25


def _separate(a):
    s, seed, missions, best = a
    if ph.ELEM_Q != .57:
        best = [vars(p) for p in place(s, shortlist=1)[0]]
    seeds = 3_000_000 + 1000 * seed + np.arange(missions)
    C, rng = candidates(s), np.random.default_rng([5, seed])
    where = [C[_spot(C, p)] for p in random_panels(s, seed)]
    spun = []
    for p in best:
        F, T = poses(C[_spot(C, Panel(**p))])
        for k in rng.permutation(len(F)):
            q = Panel(**{**p, "facing": float(F[k]), "tilt": float(T[k])})
            try:
                with_panels(s, spun + [q])
            except ScenarioError:
                continue
            spun.append(q)
            break
    V = {"nothing": changed(s, []), "optimised": with_panels(s, best),
         "random place, best angle": with_panels(s, place(s, shortlist=1, site=Site(s, where))[0]),
         "best place, random angle": with_panels(s, spun),
         "optimised, flat on the wall": with_panels(s, place(s, shortlist=1, turn=False)[0]), "rule of thumb": s}
    res = {k: fly(Variant([v] * missions), Planner(), seeds) for k, v in V.items()}
    return {"scenario": s.name, "results": {k: {q: _mean(q, v[q]) for q in KEYS} for k, v in res.items()}}


def _mean(q, x):
    return float(np.exp(np.log(np.maximum(x, 1e-9)).mean())) if q == "bits_per_joule" else float(np.mean(x))


def summary(R, base="nothing"):
    b = R[base]
    out = {}
    for k, v in R.items():
        x = np.maximum(np.array(v["bits_per_joule"]), 1e-9)
        out[k] = {"collected": float(np.mean(v["delivered"])), "collected_points": points(v["delivered"], b["delivered"])}
        if np.isfinite(v["hard_delivered"]).any():
            out[k]["shadowed"] = float(np.nanmean(v["hard_delivered"]))
            out[k]["shadowed_points"] = points(v["hard_delivered"], b["hard_delivered"])
        if np.mean(v["energy_kj"]) > 0:
            out[k]["bits_per_joule_percent"] = ratio(x, b["bits_per_joule"])
    return out


def scenarios():
    return [(i, s) for i, s in enumerate(unseen()) if s.panels]


def main(what, path, n=None, workers=4, power=ph.ELEM_Q):
    element_power(float(power))
    sc = scenarios()[:n and int(n)]
    if what in ("optimised", "separate"):
        found = {r["scenario"]: r["poses"] for r in
                 json.loads(Path(path).with_name("panel_placement.json").read_text())["raw"]}
    if what == "optimised":
        sc = [(i, with_panels(s, found[s.name])) for i, s in sc]
    with ProcessPoolExecutor(int(workers)) as ex:
        if what in ("alternatives", "optimised"):
            order = sorted(sc, key=lambda x: (x[1].n_slots, x[1].fleet.count))
            jobs = [order[i:i + 13] for i in range(0, len(order), 13)]
            parts = list(ex.map(_alternatives, [([s for _, s in j], np.array([i for i, _ in j])) for j in jobs]))
            R = {k: {q: sum((p[k][q] for p in parts), []) for q in KEYS} for k in parts[0]}
            meta = [{"name": s.name, "ghz": s.radio.ghz, "panels": len(s.panels), "size": s.panels[0].size,
                     "drones": s.fleet.count} for _, s in order]
            out = {"scenarios": meta, "summary": summary(R), "raw": R}
        else:
            rows = []
            jobs = [(s, i, 24) + ((found[s.name],) if what == "separate" else ()) for i, s in sc]
            for r in ex.map(_separate if what == "separate" else _placement, jobs):
                rows.append(r)
                print(r["scenario"], flush=True)
            R = {k: {q: [r["results"][k][q] for r in rows] for q in KEYS} for k in rows[0]["results"]}
            out = {"summary": summary(R), "raw": rows}
    json.dump(out, open(path, "w"), indent=0)
    for k, v in out["summary"].items():
        print(f"{k:38s}", "bit/J %+6.1f %% [%.1f, %.1f]" % v.get("bits_per_joule_percent", (np.nan,) * 3),
              "collected %.1f %%" % (100 * v["collected"]), "(%+.1f [%.1f, %.1f])" % v["collected_points"],
              "shadowed %+.1f [%.1f, %.1f]" % v.get("shadowed_points", (np.nan,) * 3))


if __name__ == "__main__":
    main(*sys.argv[1:])
