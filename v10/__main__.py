"""python -m v10 <command>. Every command has --help."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

def cmd_list(a):
    from .library import load, names
    for n in names():
        s = load(n)
        print(f"{n:16s} {s.fleet.count} drones, {s.n_sensors} sensors, {len(s.buildings)} buildings, "
              f"{len(s.panels)} panels, {s.radio.ghz:g} GHz. {s.notes}")


def cmd_run(a):
    from .evaluate import KEYS, run, without_panels
    from .library import load
    s = load(a.scenario)
    rows = [(p, s) for p in a.policy] + ([(f"{p}, no panels", without_panels(s)) for p in a.policy]
                                         if a.without_panels and s.panels else [])
    print(f"{s.name}: {a.missions} missions each\n{'':24s}{'bit/J':>12s}{'collected':>11s}{'shadowed':>10s}"
          f"{'energy kJ':>11s}{'all home':>10s}")
    out = {}
    for label, sc in rows:
        r = run(label.split(",")[0], [sc] * a.missions, workers=a.workers)
        m = {k: float(np.nanmean(r[k])) if np.isfinite(r[k]).any() else float("nan") for k in KEYS}
        out[label] = m
        print(f"{label:24s}{m['bits_per_joule']:12,.0f}{m['delivered']:11.1%}{m['hard_delivered']:10.1%}"
              f"{m['energy_kj']:11.1f}{m['home']:10.0%}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


def cmd_view(a):
    from .evaluate import make
    from .library import load
    from .view import write
    s = load(a.scenario)
    out = a.out or f"{s.name}-{a.policy.split(':')[0]}.html"
    r = write(out, s, make(a.policy), a.seed)
    print(f"{out}: {r['delivered']:.0%} collected, {r['bits_per_joule']:,.0f} bit/J. Open it in a browser.")


def cmd_new(a):
    from .generate import random_scenario
    s = random_scenario(a.seed, a.kind)
    s.save(a.out)
    print(f"{a.out}: {s.fleet.count} drones, {s.n_sensors} sensors, {len(s.buildings)} buildings, "
          f"{len(s.panels)} panels, {s.radio.ghz:g} GHz")


def cmd_map(a):
    from .osm import import_map
    from .scenario import Fleet, Radio, Scenario, SensorGroup
    b, info = import_map(a.file, a.centre, a.size, a.height, a.wall)
    m = 0.05 * a.size
    s = Scenario(Path(a.file).stem, [a.size, a.size], max(100.0, 2.5 * round(a.size / 10)), buildings=b,
                 fleet=Fleet(count=a.drones, start=[m, m], home=[a.size - m, a.size - m]),
                 radio=Radio(ghz=a.ghz, bandwidth_mhz=1.0),
                 sensors=[SensorGroup(count=a.sensors, region=[m, m, a.size - m, a.size - m], data_mb=[5, 15],
                                      power_dbm=16, window_s=None)],
                 notes="Buildings from a map file; sensors placed at random.")
    s = Scenario.from_dict(s.to_dict())
    s.save(a.out)
    print(f"{a.out}: {json.dumps(info)}")


def cmd_check(a):
    from .env import World
    from .scenario import Scenario
    for f in a.files:
        World([Scenario.load(f)])
        print(f"{f}: ok")


def cmd_place(a):
    from .library import load
    from .placement import place, with_panels
    s = load(a.scenario)
    panels, value = place(s, a.sizes, turn=not a.flat, shortlist=a.shortlist)
    if not panels:
        raise SystemExit("this scenario has no panels: say how many and how large, for example --sizes 1.0 1.0")
    for p, v in zip(panels, value[1:]):
        print(f"{p.size:g} m panel ({'in the wall' if p.mode == 'transmit' else 'reflecting'}) at "
              f"x {p.x:.0f}, y {p.y:.0f}, height {p.z:.0f} m, facing {p.facing:.0f}, tilt {p.tilt:+.0f}; link value {v:.3f}")
    print(f"link value without panels {value[0]:.3f}")
    if a.out:
        with_panels(s, panels).save(a.out)
        print(f"{a.out}: saved")


def cmd_tune(a):
    from .generate import split
    from .planner import TUNED, tune
    r = tune(split("val", a.scenarios), np.arange(a.scenarios), workers=a.workers)
    TUNED.parent.mkdir(exist_ok=True)
    TUNED.write_text(json.dumps(r, indent=1))
    print(r)


def cmd_train(a):
    from .train import train
    train(a.folder, a.minutes, a.seeds, a.epochs, a.workers)


def cmd_test(a):
    from .evaluate import full_test
    r = full_test(a.models, a.scenarios, a.large, a.workers)
    text = json.dumps(r, indent=1)
    Path(a.out).write_text(text) if a.out else print(text)


def cmd_federated(a):
    from .federated import collect_areas, compare
    if a.collect:
        collect_areas(a.folder, a.collect, a.workers)
    compare(a.folder, a.out, a.seeds, a.labels, a.rounds, noises=a.noise, workers=a.workers)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m v10", description=__doc__)
    sub = ap.add_subparsers(required=True)

    def add(name, f, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(f=f)
        p.add_argument("--workers", type=int, default=4, help="processes (default 4)")
        return p

    add("list", cmd_list, "scenarios that come with the project")
    p = add("run", cmd_run, "fly a scenario many times and print the averages")
    p.add_argument("scenario", help="library name or path of a scenario file")
    p.add_argument("--policy", nargs="+", default=["straight", "planner"],
                   metavar="POLICY",
                   help="straight, planner, network, look-ahead-rules, look-ahead (default: straight planner)")
    p.add_argument("--missions", type=int, default=20)
    p.add_argument("--without-panels", action="store_true", help="also fly it without its panels")
    p.add_argument("--json", help="write the averages to this file")
    p = add("view", cmd_view, "write one mission as a 3D replay (HTML, works offline)")
    p.add_argument("scenario")
    p.add_argument("--policy", default="planner", help="as in run")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p = add("new", cmd_new, "make a random scenario file to edit")
    p.add_argument("out")
    p.add_argument("--kind", choices=["open", "courtyard", "streets", "campus", "towers"])
    p.add_argument("--seed", type=int, default=0)
    p = add("map", cmd_map, "make a scenario from an OpenStreetMap or GeoJSON file")
    p.add_argument("file")
    p.add_argument("out")
    p.add_argument("--centre", nargs=2, type=float, metavar=("LON", "LAT"))
    p.add_argument("--size", type=float, default=600)
    p.add_argument("--height", type=float, default=9, help="height where the map has none (m)")
    p.add_argument("--wall", default="concrete", choices=["concrete", "glass", "coated_glass", "wood"])
    p.add_argument("--ghz", type=float, default=3.5)
    p.add_argument("--drones", type=int, default=3)
    p.add_argument("--sensors", type=int, default=24)
    p = add("place", cmd_place, "find the best walls or roofs and angles for a scenario's panels")
    p.add_argument("scenario", help="library name or path of a scenario file")
    p.add_argument("out", nargs="?", help="write the scenario with the new panels to this file")
    p.add_argument("--sizes", nargs="+", type=float, metavar="M", help="side of each panel (default: as now)")
    p.add_argument("--flat", action="store_true", help="mount panels flat on walls instead of turning them")
    p.add_argument("--shortlist", type=int, default=6, help="places compared in flight per panel; 1 = no flights")
    p = add("check", cmd_check, "check scenario files")
    p.add_argument("files", nargs="+")
    p = add("tune", cmd_tune, "tune the planner on validation scenarios")
    p.add_argument("--scenarios", type=int, default=100)
    p = add("train", cmd_train, "collect what-if flights and train the network on them")
    p.add_argument("folder")
    p.add_argument("--minutes", type=float, default=12, help="time for collecting (default 12)")
    p.add_argument("--seeds", type=int, default=1, help="networks to train")
    p.add_argument("--epochs", type=float, default=5)
    p = add("test", cmd_test, "the full test on unseen scenarios")
    p.add_argument("models", nargs="*")
    p.add_argument("--scenarios", type=int, default=240)
    p.add_argument("--large", type=int, default=60)
    p.add_argument("--out")
    p = add("federated", cmd_federated, "federated against local and pooled training on eight different areas")
    p.add_argument("folder", help="where the areas keep their data")
    p.add_argument("--collect", type=float, metavar="MINUTES", help="first collect data, minutes per area")
    p.add_argument("--labels", type=int, default=12000, help="flights compared per area")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--rounds", type=int, default=120)
    p.add_argument("--noise", type=float, nargs="*", default=[0.1, 0.5], help="privacy noise / clipping norm")
    p.add_argument("--out", default="federated.jsonl")
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    from .scenario import ScenarioError
    try:
        main()
    except (ScenarioError, FileNotFoundError, ValueError) as e:
        raise SystemExit(f"error: {e}") from None
