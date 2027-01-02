"""Everything the film shows, from real runs: python media/film_v11/src/export.py DATA/flood LAYOUT SEED

DATA/flood is the folder of v11.flood plan and trace. Flights use the look-ahead and are judged by ray-traced maps.
"""
import json
import sys
from pathlib import Path

import numpy as np

from v10.planner import fly
from v11 import cities, flood
from v11.design import equipped
from v11.evaluate import MODELS, make
from v11.world import FLOOR, World

OUT = Path(__file__).parent


def flight(f, boxes, seed):
    d, mine, real = flood.benches(f)
    s, items = d["scenario"], d["boxes"] if boxes else []
    sc, dev = equipped(s, items)
    w = World([sc], devices=[dev], maps=[mine.maps(items)], truth=[real.maps(items)])
    res, log = fly(w, make(f"look-ahead:{MODELS / 'seed0.pt'}"), [seed], record=True)
    S, D = s.n_sensors, s.fleet.count
    box = {int(k): i for i, k in enumerate(w.dev_box[0]) if k >= 0}
    r = lambda a, k=1: np.round(np.asarray(a, float), k).tolist()                 # noqa: E731
    w0, w1, total = r(w.w0[0, :S]), r(w.w1[0, :S]), float(w.real[0])
    w.reset([seed])
    start, data, got, T = w.pos[0, :D].copy(), w.data[0, :S].copy(), 0.0, []
    still, before = np.zeros(D, int), start.copy()
    for x in log[:sc.n_slots]:
        got += float(x["bits"][0].sum())
        pos = x["pos"][0, :D].copy()
        still = np.where(np.abs(pos - before).sum(1) < 1e-3, still + 1, 0)
        before = pos.copy()
        for k in np.flatnonzero(still > 1):                                       # landed: show it on the roof or ground
            g = w.floor[0, int(pos[k, 0] / FLOOR), int(pos[k, 1] / FLOOR)]
            pos[k, 2] = max(g - 8, 0) + 2 if np.isfinite(g) else pos[k, 2]
        # a link is [sensor or 1000 + box, drone or 1000 + box]
        T.append({"pos": r(pos), "left": r(x["left"][0, :S] / data, 3), "got": round(got / total, 4),
                  "link": [[1000 + box[i] if i in box else i, int(k) if k < D else 1000 + int(k) - D]
                           for i, k in enumerate(x["served"][0]) if k >= 0]})
    print(len(items), "boxes", {k: round(float(v[0]), 3) for k, v in res.items() if k in ("delivered", "home")})
    return {"start": r(start), "slot_s": sc.slot_s, "w0": w0, "w1": w1, "t": T, "boxes": items, "sensors": r(w.sen[0, :S]),
            "mb": r(data / 8e6), "ghz": s.radio.ghz, "home": sc.fleet.home, "delivered": float(res["delivered"][0])}


def main(folder, layout, seed):
    f = Path(folder) / f"{layout}.pkl"
    M = {"without": flight(f, False, int(seed)), "with": flight(f, True, int(seed))}
    small = {}
    for c in [flood.PLACE, *cities.names("test")]:
        q = cities.raw(c)
        known = [b["height"] for b in q["buildings"] if b["height"]]
        usual = float(np.median(known)) if known else 9.0
        small[c] = [{"p": np.round(b["polygon"], 1 if c == flood.PLACE else 0).tolist(), "h": round(b["height"] or usual, 1)} for b in q["buildings"]]
    (OUT / "mission.json").write_text(json.dumps(M))
    (OUT / "cities.json").write_text(json.dumps(small))


if __name__ == "__main__":
    main(*sys.argv[1:])
