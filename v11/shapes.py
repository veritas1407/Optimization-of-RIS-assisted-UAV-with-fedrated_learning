"""Real building outlines -> rotated boxes, the shape the simulator traces links through.

Houses in one block that touch and differ by less than about 4 m in height become one building. Its outline is then
cut into rectangles where that saves area, so L-shapes, courtyards and curved blocks keep their gaps.
"""
from __future__ import annotations

import math

import numpy as np

from v10.scenario import Building

WALLS = {"glass": "coated_glass", "mirror": "coated_glass", "wood": "wood", "timber_framing": "wood"}
STEP = 4.0                         # metres: heights within one step may merge


def _rectangle(p):
    """Smallest rotated rectangle around a polygon: (cx, cy, w, d, angle in radians)."""
    r = p.minimum_rotated_rectangle
    if r.geom_type != "Polygon":
        return None
    c = np.array(r.exterior.coords)[:4]
    u, v = c[1] - c[0], c[2] - c[1]
    m = c.mean(0)
    return m[0], m[1], float(np.hypot(*u)), float(np.hypot(*v)), math.atan2(u[1], u[0])


def rectangles(p, fill=0.88, depth=4, min_area=25.0):
    """Rotated rectangles that cover polygon p; it is cut until each is at least ``fill`` full."""
    from shapely import affinity
    from shapely.geometry import box
    out = []
    todo = [(q, depth) for q in getattr(p, "geoms", [p])]
    while todo:
        q, n = todo.pop()
        if q.geom_type != "Polygon" or q.area < min_area:
            continue
        r = _rectangle(q)
        if r is None:
            continue
        x, y, w, d, a = r
        if q.area / (w * d) >= fill or n == 0:
            out.append(r)
            continue
        f = affinity.rotate(affinity.translate(q, -x, -y), -math.degrees(a), origin=(0, 0))
        pts = np.vstack([np.array(f.exterior.coords)] + [np.array(i.coords) for i in f.interiors])
        best = None
        for axis, size in ((0, w), (1, d)):
            cuts = np.unique(np.round(np.concatenate([pts[:, axis], [0.0, -size / 4, size / 4]]), 1))
            cuts = cuts[np.abs(cuts) < size / 2 - 2.0]
            if len(cuts) > 24:
                cuts = cuts[np.linspace(0, len(cuts) - 1, 24).astype(int)]
            for c in cuts:
                lo, hi = ((box(-1e4, -1e4, c, 1e4), box(c, -1e4, 1e4, 1e4)) if axis == 0 else
                          (box(-1e4, -1e4, 1e4, c), box(-1e4, c, 1e4, 1e4)))
                parts = [g for h in (lo, hi) for g in getattr(f.intersection(h), "geoms", [f.intersection(h)])
                         if g.geom_type == "Polygon" and g.area > 1]
                cost = sum(g.minimum_rotated_rectangle.area for g in parts) + 0.02 * w * d * len(parts)
                if best is None or cost < best[0]:
                    best = (cost, parts)
        if best is None or best[0] > 0.97 * w * d:
            out.append(r)
            continue
        todo += [(affinity.translate(affinity.rotate(g, math.degrees(a), origin=(0, 0)), x, y), n - 1)
                 for g in best[1]]
    return out


def buildings(raw, wall="concrete", min_height=3.0):
    """Boxes for the buildings of ``overture.fetch``, and a summary of what was guessed or changed."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    B = raw["buildings"]
    known = [b["height"] for b in B if b["height"]]
    usual = float(np.median(known)) if known else 9.0
    groups, area, guessed = {}, 0.0, 0.0
    for b in B:
        p = Polygon(b["polygon"]).buffer(0)
        h = b["height"] or usual
        area += p.area
        guessed += p.area * (b["height"] is None)
        if h >= min_height and p.area > 0:
            groups.setdefault((round(h / STEP), WALLS.get(b["material"], wall)), []).append((p, h))
    out = []
    for (_, mat), g in sorted(groups.items()):
        u = unary_union([p.buffer(0.4, join_style="mitre") for p, _ in g]).buffer(-0.4, join_style="mitre")
        h = sum(p.area * h for p, h in g) / sum(p.area for p, _ in g)
        for q in getattr(u, "geoms", [u]):
            near = [(p, k) for p, k in g if p.intersects(q)]
            hq = sum(p.area * k for p, k in near) / max(sum(p.area for p, _ in near), 1e-9) if near else h
            for x, y, w, d, a in rectangles(q.simplify(0.5)):
                out.append(Building(*(round(float(v), 2) for v in (x, y, w, d)), round(float(hq), 1),
                                    round(math.degrees(a) % 180, 2), mat))
    boxes = sum(b.w * b.d for b in out)
    return out, {"outlines": len(B), "boxes": len(out), "height_guessed_percent": round(100 * guessed / max(area, 1)),
                 "usual_height": usual, "extra_area_percent": round(100 * (boxes / max(area, 1) - 1), 1)}
