"""Missions in real neighbourhoods.

``python -m v11 city LAT LON out.json`` makes a mission for any place. The repo ships 66 squares of
600 m: 26 for testing, listed before any result was known, and 40 for training and calibration.
Buildings: Overture Maps, (c) OpenStreetMap contributors and others, ODbL.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np

from v10 import physics as ph
from v10.env import landing_pads
from v10.scenario import CLEARANCE, Fleet, Radio, Scenario, SensorGroup, _inside

from .shapes import buildings

HERE = Path(__file__).parent / "cities"
BANDS = {"3.5": dict(ghz=3.5, rx_gain_db=0.0), "28": dict(ghz=28.0, rx_gain_db=20.0, bandwidth_mhz=100.0)}


def names(kind="test"):
    return json.loads((HERE / "list.json").read_text())[kind]


def raw(name):
    """Building outlines: a shipped neighbourhood or a file written by ``save``."""
    p = HERE / f"{name}.json.gz"
    return json.loads(gzip.open(p if p.exists() else name, "rt").read())


def save(d, path):
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(json.dumps(d, separators=(",", ":")).encode())


def street_points(d, B, n, rng, margin=25.0):
    """Points outside every building, by the real outlines and by the boxes."""
    from shapely import STRtree, points
    from shapely.geometry import Polygon
    from v10.env import _rect, in_rects
    tree = STRtree([Polygon(b["polygon"]).buffer(1.5) for b in d["buildings"]])
    rect = np.array([[_rect(b) for b in B]], np.float32)
    out = np.zeros((0, 2))
    for _ in range(100):
        p = rng.uniform(margin, d["size"] - margin, (4 * n, 2))
        bad = np.zeros(len(p), bool)
        bad[tree.query(points(p), predicate="within")[0]] = True
        out = np.vstack([out, p[~bad & ~in_rects(p[None], rect, 1.0)[0].any(-1)]])
        if len(out) >= n:
            return out[:n].round(2)
    raise ValueError("hardly any street in this square")


def mission(d, seed=0, band="3.5", sensors=20, drones=None, name="city", points=None):
    """One mission in the neighbourhood ``d``: fixed sensors on the streets, one base, random demand."""
    rng = np.random.default_rng([11, seed])
    B, info = buildings(d)
    B = [b for b in B if b.w > 1 and b.d > 1]
    P = street_points(d, B, sensors, np.random.default_rng([12, seed])) if points is None else points
    z = d["size"]
    fleet = Fleet(count=int(drones or rng.integers(2, 6)), altitude=[40.0, 120.0])
    radio = Radio(**({"bandwidth_mhz": float(rng.choice([0.18, 1.0, 5.0]))} | BANDS[band]))
    power = 26.0 if band == "28" else float(rng.uniform(8, 20))
    s = Scenario(name=name, area=[z, z], duration_s=float(rng.choice([100, 125, 150, 200])), fleet=fleet, radio=radio,
                 buildings=B, notes=f"lat {d['lat']}, lon {d['lon']}. Buildings: Overture Maps {d['release']}, "
                 f"(c) OpenStreetMap contributors and others, ODbL. {info['height_guessed_percent']} % of the area has "
                 "no height on the map; the usual height of the neighbours is used.")
    a, w = rng.uniform(0, 2 * np.pi), rng.uniform(0, 7)
    s.wind = [float(w * math.cos(a)), float(w * math.sin(a))]
    fleet.start = fleet.home = base(s, rng)
    snr = 10 ** ((power + radio.rx_gain_db - ph.fspl_db(115.0, radio.ghz) + 174 - radio.noise_figure_db
                  - 10 * np.log10(radio.bandwidth_mhz * 1e6)) / 10)
    easy = radio.bandwidth_mhz * float(ph.spectral_efficiency(snr, False)) / 8                       # MB/s
    each = rng.uniform(.6, 1.6) * easy * s.duration_s * min(fleet.count, sensors) / sensors
    s.sensors = [SensorGroup(positions=P.tolist(), height=1.5, power_dbm=power, data_mb=[.5 * each, 1.5 * each],
                             window_s=float(rng.uniform(.3, .6) * s.duration_s))]
    s.validate()
    return s


def base(s, rng):
    """A spot where the fleet can stand and take off, near the edge of the square."""
    z = s.area[0]
    for r in (0.0, 60.0, 120.0, 200.0):                          # further in if the edge is full
        for _ in range(60):
            t, side = rng.uniform(50, z - 50), rng.integers(4)
            c = [(t, 45 + r), (t, z - 45 - r), (45 + r, t), (z - 45 - r, t)][side]
            try:
                p = landing_pads(s, np.array(c), s.fleet.count)
            except ValueError:
                continue
            if np.linalg.norm(p - c, axis=1).max() < 60 and not any(
                    b.h + CLEARANCE > s.fleet.altitude[1] and _inside(b, *c, 6.0) for b in s.buildings):
                return [round(float(x), 1) for x in c]
    raise ValueError(f"{s.name}: nowhere to take off")
