"""python -m v10 <command>. Every command has --help."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MODEL = Path(__file__).parent / "models" / "policy.pt"


def policy_name(p):
    return str(MODEL) if p == "learned" else p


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
        r = run(policy_name(label.split(",")[0]), [sc] * a.missions, workers=a.workers)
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
    out = a.out or f"{s.name}-{a.policy}.html"
    r = write(out, s, make(policy_name(a.policy)), a.seed)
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


def cmd_tune(a):
    from .generate import split
    from .planner import TUNED, tune
    r = tune(split("val", a.scenarios), np.arange(a.scenarios), workers=a.workers)
    TUNED.parent.mkdir(exist_ok=True)
    TUNED.write_text(json.dumps(r, indent=1))
    print(r)


def cmd_train(a):
    import torch
    torch.set_num_threads(1)
    from .train import train
    _, best = train(a.out, a.seed, 10 ** 6 if a.iterations is None else a.iterations, a.batch, a.lr,
                    minutes=a.minutes if a.iterations is None else None)
    print(f"{a.out}: {best:+.2%} against the planner on validation scenarios")


def cmd_test(a):
    from .evaluate import full_test
    r = full_test(a.models, a.scenarios, a.large, a.workers)
    text = json.dumps(r, indent=1)
    Path(a.out).write_text(text) if a.out else print(text)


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
                   help="straight, planner, learned or a model file")
    p.add_argument("--missions", type=int, default=20)
    p.add_argument("--without-panels", action="store_true", help="also fly it without its panels")
    p.add_argument("--json", help="write the averages to this file")
    p = add("view", cmd_view, "write one mission as a 3D replay (HTML, works offline)")
    p.add_argument("scenario")
    p.add_argument("--policy", default="planner")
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
    p = add("check", cmd_check, "check scenario files")
    p.add_argument("files", nargs="+")
    p = add("tune", cmd_tune, "tune the planner on validation scenarios")
    p.add_argument("--scenarios", type=int, default=100)
    p = add("train", cmd_train, "train the policy")
    p.add_argument("out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--iterations", type=int)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--lr", type=float, default=1e-3)
    p = add("test", cmd_test, "the full test on unseen scenarios")
    p.add_argument("models", nargs="*")
    p.add_argument("--scenarios", type=int, default=250)
    p.add_argument("--large", type=int, default=100)
    p.add_argument("--out")
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    from .scenario import ScenarioError
    try:
        main()
    except (ScenarioError, FileNotFoundError, ValueError) as e:
        raise SystemExit(f"error: {e}") from None
