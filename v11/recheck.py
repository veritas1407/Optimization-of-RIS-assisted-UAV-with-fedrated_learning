"""v10's test scenarios flown again in the corrected world: what is left of the panel's gain, and why.

    python -m v11.recheck [out.json]
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v10.env import World as World10
from v10.evaluate import ratio, unseen, without_panels
from v10.planner import Planner, fly

from .world import World


def _job(a):
    i, kind = a
    P = [(k, s) for k, s in enumerate(unseen()) if s.panels][i::8]
    seeds = np.array([k for k, _ in P])
    on, off = [s for _, s in P], [without_panels(s) for _, s in P]
    W = World10 if kind == "v10" else World
    r = [fly(W(x), Planner(), seeds) for x in (on, off)]
    return [[x[k] for k in ("bits_per_joule", "delivered")] for x in r]


def main(out=None):
    res = {}
    with ProcessPoolExecutor(4) as ex:
        for kind in ("v10", "v11"):
            R = list(ex.map(_job, [(i, kind) for i in range(8)]))
            on, off = (np.concatenate([np.array(r[j]) for r in R], 1) for j in (0, 1))
            res[kind] = {"scenarios": on.shape[1], "panel_gain_percent": ratio(on[0], off[0]),
                         "collected_with": float(on[1].mean()), "collected_without": float(off[1].mean())}
            print(kind, res[kind], flush=True)
    if out:
        Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
