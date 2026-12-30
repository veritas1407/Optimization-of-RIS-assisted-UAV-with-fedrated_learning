"""Tables from the study's raw results: python -m v11.summary RAW.json OUT.json"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .design import PRICES
from .evaluate import mean, ratio


def table(R, world="traced"):
    city = np.array([r["file"].rsplit("-", 1)[0] for r in R])
    get = lambda d, q: np.array([r["results"][d][world][q] for r in R])              # noqa: E731
    out = {}
    for d in R[0]["designs"]:
        if d == "nothing":
            continue
        out[d] = {"more_collected_points": mean(100 * (get(d, "delivered") - get("nothing", "delivered")), city),
                  "bits_per_joule_percent": ratio(get(d, "bits_per_joule") / get("nothing", "bits_per_joule"), city),
                  "collected_percent": float(100 * mean(get(d, "delivered"), city)[0])}
    out["nothing"] = {"collected_percent": float(100 * mean(get("nothing", "delivered"), city)[0])}
    return out


def main(raw, out):
    R = json.loads(Path(raw).read_text())
    res = {"neighbourhoods": len({r["file"].rsplit("-", 1)[0] for r in R}), "missions_per_design": 40, "prices": PRICES}
    for name, part in (("all", R), ("3.5 GHz", [r for r in R if r["ghz"] < 6]), ("28 GHz", [r for r in R if r["ghz"] > 6])):
        res[name] = {"ray traced": table(part), "fast model": table(part, "model")}
    kinds = [i["kind"] for r in R for i in r["designs"]["best mix"]]
    res["bought_in_best_mixes"] = {k: kinds.count(k) for k in PRICES}
    g = lambda d, w: np.array([r["results"][d][w]["delivered"] - r["results"]["nothing"][w]["delivered"] for r in R])   # noqa: E731
    names = [d for d in R[0]["designs"] if d != "nothing"]
    a, b = (np.concatenate([g(d, w) for d in names]) for w in ("model", "traced"))
    res["fast_model_against_ray_tracer"] = {"correlation_of_gains": float(np.corrcoef(a, b)[0, 1]),
                                            "mean_gain_model_points": float(100 * a.mean()), "mean_gain_traced_points": float(100 * b.mean())}
    res["all_home_percent"] = float(100 * np.mean([r["results"][d]["traced"]["home"] for r in R for d in r["designs"]]))
    Path(out).write_text(json.dumps(res, indent=1))
    for k in ("all", "3.5 GHz", "28 GHz"):
        print(k, "nothing", round(res[k]["ray traced"]["nothing"]["collected_percent"], 1), "model", round(res[k]["fast model"]["nothing"]["collected_percent"], 1))
        for d in names:
            t, m = res[k]["ray traced"][d], res[k]["fast model"][d]
            print("  %-18s +%5.1f [%5.1f,%5.1f]  bpj %+6.1f [%5.1f,%5.1f]   model +%5.1f" % (d, *t["more_collected_points"], *t["bits_per_joule_percent"], m["more_collected_points"][0]))
    print({k: res[k] for k in ("bought_in_best_mixes", "fast_model_against_ray_tracer", "all_home_percent")})


if __name__ == "__main__":
    main(*sys.argv[1:])
