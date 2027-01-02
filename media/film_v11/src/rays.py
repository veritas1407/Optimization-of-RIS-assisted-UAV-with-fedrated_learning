"""Ray-traced paths of one blocked link in the film's flight (needs Sionna RT): python media/film_v11/src/rays.py

Of the links that the flight without boxes uses behind a building, takes the one with the most paths among those short enough to fit the picture.
"""
import json
from pathlib import Path

import numpy as np
import sionna.rt as rt

from v11 import cities, flood, raytrace

OUT = Path(__file__).parent


def main():
    F = json.loads((OUT / "mission.json").read_text())["without"]
    sc = raytrace.scene(cities.raw(flood.PLACE), F["ghz"])
    best, seen = (0, None), set()
    for i, x in enumerate(F["t"]):
        for s, k in x["link"]:
            if (s, k) in seen or s >= 1000 or len(seen) > 24:
                continue
            tx, rx = np.array(F["sensors"][s], float), np.array(x["pos"][k], float)
            if not 70 < np.linalg.norm(tx - rx) < 150:
                continue
            seen.add((s, k))
            raytrace._put(sc, tx[None], rx[None])
            P = rt.PathSolver()(sc, max_depth=3, samples_per_src=100_000, refraction=False, diffraction=True)
            g = (np.array(P.a[0]) ** 2 + np.array(P.a[1]) ** 2).reshape(-1, np.array(P.a[0]).shape[-1]).sum(0)
            v, kind = np.array(P.vertices), np.array(P.interactions)
            v, kind = v.reshape(v.shape[0], -1, 3), kind.reshape(kind.shape[0], -1)
            if not len(g) or (kind == 0).all(0).any():                            # no path, or a clear view
                continue
            free = (raytrace.SPEED / F["ghz"] / 1e9 / 4 / np.pi / np.linalg.norm(tx - rx)) ** 2
            db = 10 * np.log10(np.maximum(g, 1e-30) / free)
            keep = [j for j in np.argsort(-g) if db[j] > -45][:14]
            total = float(10 * np.log10(g.sum() / free))
            print(i, s, k, "paths", len(g), "kept", len(keep), "all together %.1f dB" % total, "%.0f m" % np.linalg.norm(tx - rx), flush=True)
            if len(keep) > best[0]:
                paths = [{"db": round(float(db[j]), 1), "p": [tx.tolist()] + [np.round(v[q, j].astype(float), 1).tolist() for q in range(len(v)) if kind[q, j]]
                          + [rx.tolist()]} for j in keep]
                best = (len(keep), {"slot": i, "sensor": s, "drone": k, "total_db": round(total, 1), "paths": paths})
    (OUT / "rays.json").write_text(json.dumps(best[1]))
    print({k: v for k, v in best[1].items() if k != "paths"}, [(p["db"], len(p["p"]) - 2) for p in best[1]["paths"]])


main()
