"""Ray-traced radio with NVIDIA Sionna RT: the reference that v11 is checked against and flies in.

Optional: ``pip install -r requirements_raytrace.txt``. Runs on a CPU with LLVM installed. Walls are 20 cm
concrete unless the map says otherwise, the ground is concrete; up to three reflections, diffraction
at edges, no diffuse scattering. Real walls scatter a little, which would brighten shadows further.
"""
from __future__ import annotations

import glob
import os
import tempfile
from pathlib import Path

import numpy as np

if "DRJIT_LIBLLVM_PATH" not in os.environ:
    found = sorted(glob.glob("/usr/lib/*/libLLVM-1[5-9].so") + glob.glob("/usr/lib/*/libLLVM.so.*"))
    if found:
        os.environ["DRJIT_LIBLLVM_PATH"] = found[0]

SPEED = 299_792_458.0


def scene(raw, ghz, scattering=0.0):
    """Sionna scene of the outlines from ``overture.fetch``, with isotropic antennas."""
    import mitsuba as mi                                                      # noqa: F401
    import sionna.rt as rt
    import trimesh
    from shapely.geometry import Polygon
    known = [b["height"] for b in raw["buildings"] if b["height"]]
    usual = float(np.median(known)) if known else 9.0
    parts = []
    for b in raw["buildings"]:
        p = Polygon(b["polygon"]).buffer(0)
        for q in getattr(p, "geoms", [p]):
            if q.area >= 15 and (b["height"] or usual) >= 3:
                parts.append(trimesh.creation.extrude_polygon(q.simplify(0.3), float(b["height"] or usual)))
    z = raw["size"]
    corners = [[-200, -200, 0], [z + 200, -200, 0], [z + 200, z + 200, 0], [-200, z + 200, 0]]
    ground = trimesh.Trimesh(corners, [[0, 1, 2], [0, 2, 3]], process=False)
    sc = rt.load_scene()
    sc.frequency = ghz * 1e9
    wall = rt.ITURadioMaterial("wall", "concrete", thickness=0.2, scattering_coefficient=scattering)
    floor = rt.ITURadioMaterial("ground", "concrete", thickness=1.0, scattering_coefficient=scattering)
    with tempfile.TemporaryDirectory() as d:
        a, b = str(Path(d) / "b.ply"), str(Path(d) / "g.ply")
        trimesh.util.concatenate(parts).export(a)
        ground.export(b)
        sc.edit(add=[rt.SceneObject(fname=a, name="buildings", radio_material=wall),
                     rt.SceneObject(fname=b, name="floor", radio_material=floor)])
    sc.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    sc.rx_array = sc.tx_array
    return sc


def _put(sc, tx, rx=()):
    import mitsuba as mi
    import sionna.rt as rt
    for n in list(sc.transmitters) + list(sc.receivers):
        sc.remove(n)
    for i, p in enumerate(tx):
        sc.add(rt.Transmitter(f"t{i}", mi.Point3f(*map(float, p))))
    for i, p in enumerate(rx):
        sc.add(rt.Receiver(f"r{i}", mi.Point3f(*map(float, p))))


def links(sc, tx, rx, samples=200_000, depth=3, **kw):
    """Power gain (tx, rx) of single links; phases average out over small movements, so powers add."""
    import sionna.rt as rt
    _put(sc, tx, rx)
    kw = {"refraction": True, "diffraction": True} | kw
    a = rt.PathSolver()(sc, max_depth=depth, samples_per_src=samples, max_num_paths_per_src=1_000_000, **kw).a
    g = np.array(a[0]) ** 2 + np.array(a[1]) ** 2
    return g.sum(-1).reshape(len(rx), len(tx)).T


def maps(sc, tx, size, heights, cell=12.5, samples=1_000_000, depth=3, batch=10, **kw):
    """Mean power gain in every cell of horizontal maps: (tx, heights, nx, ny)."""
    import mitsuba as mi
    import sionna.rt as rt
    n = int(round(size / cell))
    out = np.zeros((len(tx), len(heights), n, n), np.float32)
    solve = rt.RadioMapSolver()
    kw = {"refraction": True, "diffraction": True} | kw
    for i in range(0, len(tx), batch):
        _put(sc, tx[i:i + batch])
        for j, z in enumerate(heights):
            m = solve(sc, center=mi.Point3f(size / 2, size / 2, float(z)), orientation=mi.Point3f(0, 0, 0),
                      size=mi.Point2f(size, size), cell_size=mi.Point2f(cell, cell), samples_per_tx=samples,
                      max_depth=depth, **kw)
            out[i:i + batch, j] = np.array(m.path_gain).transpose(0, 2, 1)
    return out
