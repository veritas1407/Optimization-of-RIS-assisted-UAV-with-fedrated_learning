"""Fly one mission and write it as a 3D replay: a single HTML file that works offline."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np

from .env import World
from .planner import fly

HERE = Path(__file__).parent / "viewer"


def replay(scenario, policy, seed=0) -> tuple[dict, dict]:
    w = World([scenario])
    res, log = fly(w, policy, [seed], record=True)
    n, s = scenario.fleet.count, scenario.n_sensors
    r = lambda a, k=1: np.round(np.asarray(a, float), k).tolist()                # noqa: E731
    w0, w1 = r(w.w0[0, :s]), r(w.w1[0, :s])
    w.reset([seed])
    frames = [{"pos": r(w.pos[0, :n]), "sen": r(w.sen[0, :s]), "left": r(w.left[0, :s] / 1e3), "kj": 0.0, "link": []}]
    for x in log[:scenario.n_slots]:
        link = [[i, int(k), int(p)] for i, (k, p) in enumerate(zip(x["served"][0], x["panel"][0])) if k >= 0]
        frames.append({"pos": r(x["pos"][0, :n]), "sen": r(x["sensors"][0, :s]), "left": r(x["left"][0, :s] / 1e3),
                       "kj": round(float(x["energy"][0].sum()) / 1e3, 2), "link": link})
    d = scenario.to_dict()
    m = {k: d[k] for k in ("area", "slot_s", "buildings", "panels", "no_fly")}
    m |= {"altitude": scenario.fleet.altitude, "home": scenario.fleet.home, "home_radius": scenario.fleet.home_radius,
          "data": r(w.data[0, :s] / 1e3), "w0": w0, "w1": w1, "t": frames}
    return m, {k: float(v[0]) for k, v in res.items()}


def write(path, scenario, policy, seed=0) -> dict:
    return page(path, *replay(scenario, policy, seed), scenario, policy)


def page(path, m, res, scenario, policy, key="") -> dict:
    data = json.dumps(m, separators=(",", ":")).replace("</", "<\\/")
    text = (HERE / "page.html").read_text()
    for k, v in (("__TITLE__", html.escape(f"{scenario.name}, {getattr(policy, 'name', 'policy')}")),
                 ("__NOTES__", html.escape(scenario.notes)), ("__KEY__", key), ("__CODE__", (HERE / "viewer.js").read_text()), ("__DATA__", data)):
        text = text.replace(k, v)
    Path(path).write_text(text)
    return res
