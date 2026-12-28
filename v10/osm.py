"""Buildings from a map file: GeoJSON, OpenStreetMap XML (.osm) or Overpass JSON.

Every outline becomes the smallest rectangle around it, which is exact for rectangular houses and
too large for L-shapes; the import says by how much. Heights come from ``height`` or
``building:levels`` (3.2 m each), else ``default_height``. Export a file for example from
https://www.openstreetmap.org/export or https://overpass-turbo.eu. Map data (c) OpenStreetMap
contributors, ODbL.
"""
from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .scenario import Building

WALLS = {"glass": "coated_glass", "mirror": "coated_glass", "wood": "wood", "timber_framing": "wood"}


def outlines(path):
    """[(points (n, 2) in lon/lat, tags)] of every building in the file."""
    text = Path(path).read_text(encoding="utf8")
    out = []
    if text.lstrip().startswith("<"):
        if re.search(r"<!(DOCTYPE|ENTITY)", text):
            raise ValueError("map file declares XML entities; refusing to read it")
        root = ET.fromstring(text)
        node = {n.get("id"): (float(n.get("lon")), float(n.get("lat"))) for n in root.iter("node")}
        for w in root.iter("way"):
            tags = {t.get("k"): t.get("v") for t in w.iter("tag")}
            if tags.get("building", "no") != "no":
                out.append(([node[r.get("ref")] for r in w.iter("nd") if r.get("ref") in node], tags))
    else:
        d = json.loads(text)
        if "features" in d:
            for f in d["features"]:
                tags, g = f.get("properties") or {}, f.get("geometry") or {}
                if tags.get("building", "no") in ("no", None):
                    continue
                polys = {"Polygon": [g.get("coordinates")], "MultiPolygon": g.get("coordinates")}.get(g.get("type"), [])
                out += [([tuple(p[:2]) for p in poly[0]], tags) for poly in polys]
        elif "elements" in d:
            node = {n["id"]: (n["lon"], n["lat"]) for n in d["elements"] if n["type"] == "node" and "lon" in n}
            for w in d["elements"]:
                tags = w.get("tags", {})
                if w["type"] == "way" and tags.get("building", "no") != "no":
                    pts = [(p["lon"], p["lat"]) for p in w["geometry"] if p] if "geometry" in w else \
                        [node[i] for i in w.get("nodes", []) if i in node]
                    out.append((pts, tags))
        else:
            raise ValueError("not GeoJSON or Overpass JSON")
    return [(np.array(p, float), t) for p, t in out if len(p) >= 4]


def number(text):
    m = re.match(r"\s*([\d.]+)\s*(m|ft|')?", str(text))
    return float(m[1]) * (0.3048 if m[2] in ("ft", "'") else 1.0) if m else None


def smallest_rectangle(p):
    """(cx, cy, w, d, angle in degrees) of the smallest rectangle around points (n, 2)."""
    best = None
    e = np.diff(np.vstack([p, p[:1]]), axis=0)
    for a in np.unique(np.round(np.arctan2(e[:, 1], e[:, 0]) % (math.pi / 2), 6)):
        q = p @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        lo, hi = q.min(0), q.max(0)
        if best is None or np.prod(hi - lo) < best[0]:
            c = (lo + hi) / 2
            best = (np.prod(hi - lo), c[0] * math.cos(a) - c[1] * math.sin(a),
                    c[0] * math.sin(a) + c[1] * math.cos(a), *(hi - lo), math.degrees(a))
    # the best rectangle has a side along a hull edge; the edges of a polygon include all hull edges
    # except across notches, where the result can be slightly larger than optimal
    return best[1:]


def import_map(path, centre=None, size=600.0, default_height=9.0, default_wall="concrete", min_area=20.0):
    """Buildings within a square of ``size`` metres around ``centre`` (lon, lat; default: the middle).

    Returns (buildings in local metres with the origin at the south-west corner, summary)."""
    B = outlines(path)
    if not B:
        raise ValueError(f"{path}: no buildings found")
    allp = np.vstack([p for p, _ in B])
    lon, lat = centre if centre is not None else (allp.min(0) + allp.max(0)) / 2
    k = np.array([111_320.0 * math.cos(math.radians(lat)), 110_574.0])
    out, real, guess = [], [], 0
    for p, tags in B:
        q = (p - [lon, lat]) * k + size / 2
        x, y, w, d, ang = smallest_rectangle(q)
        r = math.hypot(w, d) / 2
        a = .5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
        if a < min_area or x < r or y < r or x > size - r or y > size - r:
            continue
        h = number(tags["height"]) if tags.get("height") else None
        if h is None and tags.get("building:levels"):
            n = number(tags["building:levels"])
            h = n and 3.2 * n
        guess += h is None or h <= 0
        wall = WALLS.get(tags.get("building:material"), default_wall)
        out.append(Building(*(round(float(v), 2) for v in (x, y, w, d)), round(float(h or default_height), 1),
                            round(float(ang), 2), wall))
        real.append(a)
    boxes = sum(b.w * b.d for b in out)
    return out, {"buildings": len(out), "outside_or_tiny": len(B) - len(out), "height_guessed": guess,
                 "extra_area_percent": round(100 * (boxes / max(sum(real), 1e-9) - 1), 1),
                 "centre_lon_lat": [float(lon), float(lat)]}
