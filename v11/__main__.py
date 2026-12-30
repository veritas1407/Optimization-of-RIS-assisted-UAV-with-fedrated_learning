"""python -m v11 <command>. Every command has --help."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from v10.scenario import Scenario, ScenarioError

from . import cities
from .design import KINDS, PRICES


def _open(name, a):
    """A shipped neighbourhood by name or a mission file: (scenario, outlines or None)."""
    if name in cities.names("test") + cities.names("train"):
        d = cities.raw(name)
        return cities.mission(d, a.seed, name=name), d
    p = Path(name)
    d = cities.raw(p.with_suffix(".outlines.gz")) if p.with_suffix(".outlines.gz").exists() else None
    return Scenario.load(p), d


def _items(a):
    return json.loads(Path(a.items).read_text()) if a.items else []


def cmd_list(a):
    for k in ("test", "train"):
        print(f"{k}: " + ", ".join(cities.names(k)))


def cmd_city(a):
    from .overture import fetch
    d = fetch(a.lat, a.lon, a.size)
    if not d["buildings"]:
        raise SystemExit("no buildings on the map here")
    s = cities.mission(d, a.seed, a.band, a.sensors, a.drones, name=Path(a.out).stem)
    s.save(a.out)
    cities.save(d, Path(a.out).with_suffix(".outlines.gz"))
    print(f"{a.out}: {len(d['buildings'])} buildings, {s.fleet.count} drones, {s.n_sensors} sensors. {s.notes}")


def cmd_design(a):
    from .design import design
    s, _ = _open(a.place, a)
    prices = PRICES | {k: float(v) for k, v in (x.split("=") for x in a.price)}
    if set(prices) != set(PRICES):
        raise SystemExit(f"prices are for {', '.join(PRICES)}")
    print("prices: " + ", ".join(f"{k} {v:g}" for k, v in prices.items()) + f"; budget {a.budget:g}")
    items, trace = design(s, a.budget, prices, a.only or KINDS, size=a.panel_size, log=print)
    print(f"collected without: {100 * trace[0]:.1f} %, with: {100 * trace[-1]:.1f} %")
    for i in items:
        if i["kind"] != "drone":
            print(f"  {i['kind']} at x {i['x']:.0f}, y {i['y']:.0f}, height {i['z']:.0f} m"
                  + (f", facing {i['facing']:.0f}, tilt {i['tilt']:+.0f}" if i["kind"] == "panel" else ""))
    if a.out:
        Path(a.out).write_text(json.dumps(items, indent=1))


def cmd_run(a):
    from .atlas import Model
    from .design import Bench
    from .evaluate import make
    s, _ = _open(a.place, a)
    b = Bench(s, Model(s))
    print(f"{s.name}: {a.missions} missions each\n{'':16s}{'bit/J':>12s}{'collected':>11s}{'energy kJ':>11s}{'all home':>10s}")
    for p in a.policy:
        r = {k: float(np.nanmean(v)) for k, v in b.fly([_items(a)], np.arange(a.missions), make(p)).items()}
        print(f"{p:16s}{r['bits_per_joule']:12,.0f}{r['delivered']:11.1%}{r['energy_kj']:11.1f}{r['home']:10.0%}")


def cmd_view(a):
    from .evaluate import make
    from .view import write
    s, d = _open(a.place, a)
    out = a.out or f"{s.name}.html"
    r = write(out, s, _items(a), make(a.policy), a.mission, d)
    print(f"{out}: {r['delivered']:.0%} collected. Open it in a browser.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m v11", description=__doc__)
    sub = ap.add_subparsers(required=True)

    def add(name, f, text, place=True):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(f=f)
        p.add_argument("--seed", type=int, default=0, help="which random mission of the place")
        if place:
            p.add_argument("place", help="shipped neighbourhood (see list) or a file made by 'city'")
        return p

    add("list", cmd_list, "neighbourhoods that come with the project", False)
    p = add("city", cmd_city, "make a mission in the real streets around any point on Earth", False)
    p.add_argument("lat", type=float)
    p.add_argument("lon", type=float)
    p.add_argument("out")
    p.add_argument("--size", type=float, default=600, help="side of the square, metres")
    p.add_argument("--band", choices=["3.5", "28"], default="3.5", help="GHz")
    p.add_argument("--sensors", type=int, default=20)
    p.add_argument("--drones", type=int)
    p = add("design", cmd_design, "what to install for a budget, where, and at what angle")
    p.add_argument("budget", type=float)
    p.add_argument("--price", nargs="*", default=[], metavar="KIND=X", help=f"default: {PRICES}, assumptions, not quotes")
    p.add_argument("--only", nargs="+", choices=KINDS)
    p.add_argument("--panel-size", type=float, default=1.0, help="side of a panel, metres")
    p.add_argument("--out", help="write the items to this file")
    p = add("run", cmd_run, "fly many missions and print the averages")
    p.add_argument("--policy", nargs="+", default=["straight", "planner"], help="straight, planner, network, look-ahead")
    p.add_argument("--missions", type=int, default=20)
    p.add_argument("--items", help="file written by design")
    p = add("view", cmd_view, "write one mission as a 3D replay (HTML, works offline)")
    p.add_argument("--policy", default="planner")
    p.add_argument("--mission", type=int, default=0)
    p.add_argument("--items", help="file written by design")
    p.add_argument("--out")
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    try:
        main()
    except (ScenarioError, FileNotFoundError, ValueError) as e:
        raise SystemExit(f"error: {e}") from None
