"""Random scenarios of many kinds, for training one policy and testing it on unseen ones.

``random_scenario(seed)`` is deterministic. Seed ranges keep the splits apart:
training 0-999 999, validation 1 000 000+, test 2 000 000+ (``split``).
"""
from __future__ import annotations

import math

import numpy as np

from . import physics as ph
from .scenario import (CLEARANCE, Building, Fleet, Panel, Radio, Scenario, ScenarioError, SensorGroup,
                       Zone, _inside, trip_energy_kj)

KINDS = ("open", "courtyard", "streets", "campus", "towers")
VAL, TEST = 1_000_000, 2_000_000
SIZES = {"drones": (1, 6), "open": (6, 30), "blocked": (4, 12)}
LARGE = {"drones": (7, 10), "open": (45, 60), "blocked": (12, 20)}    # beyond anything in training


def split(name: str, n: int, start: int = 0, **kw):
    base = {"train": 0, "val": VAL, "test": TEST}[name] + start
    return [random_scenario(base + i, **kw) for i in range(n)]


def random_scenario(seed: int, kind: str | None = None, sizes: dict = SIZES) -> Scenario:
    rng = np.random.default_rng([77, seed])
    kind = kind or KINDS[seed % len(KINDS)]
    for _ in range(200):
        s = _build(rng, kind, sizes, f"{kind}-{seed}")
        try:
            s.validate()
            from .env import landing_pads
            landing_pads(s, s.fleet.start, s.fleet.count)
            landing_pads(s, s.fleet.home, s.fleet.count)
            return s
        except (ScenarioError, ValueError):
            continue
    raise RuntimeError(f"no valid scenario for seed {seed}")


def _build(rng, kind, sizes, name):
    U = rng.uniform
    size = float(U(400, 750))
    dur = float(rng.choice([75, 100, 125, 150]))
    corners = np.array([[.05, .05], [.95, .95], [.05, .95], [.95, .05]]) * size
    a = rng.integers(4)
    if rng.random() < 0.3:
        start = home = corners[a]                            # round trip from one base
    else:
        start, home = corners[a], corners[[1, 0, 3, 2][a]]
    ghz = float(rng.choice([0.7, 2.4, 3.5, 3.5, 28.0]))
    wide = ghz > 20
    radio = Radio(ghz=ghz, bandwidth_mhz=100.0 if wide else float(rng.choice([0.18, 1.0, 5.0])),
                  rx_gain_db=20.0 if wide else 0.0)
    fleet = Fleet(count=int(rng.integers(sizes["drones"][0], sizes["drones"][1] + 1)),
                  start=start.tolist(), home=home.tolist(), altitude=[40.0, float(U(70, 120))],
                  channels=int(rng.choice([1, 1, 2])))
    s = Scenario(name=name, area=[size, size], duration_s=dur, fleet=fleet, radio=radio,
                 wind=(U(0, 7) * _dir(U(0, 2 * np.pi))).tolist())
    power = 26.0 if wide else float(U(8, 20))
    n_open = int(rng.integers(sizes["open"][0], sizes["open"][1] + 1))
    n_blocked = int(rng.integers(sizes["blocked"][0], sizes["blocked"][1] + 1))
    material = lambda: str(rng.choice(["concrete", "concrete", "coated_glass", "glass", "wood"]))  # noqa: E731
    panels = int(rng.integers(0, 4))
    P = dict(power_dbm=power, window_s=float(U(0.25, 0.5) * dur))
    mid = np.array([size / 2, size / 2])

    if kind == "courtyard":
        for c in _spots(rng, size, int(rng.integers(1, 3)), 130, [start, home]):
            _courtyard(rng, s, c, material(), panels > 0, max(2, n_blocked // 2), P)
    elif kind == "streets":
        pitch, ang = U(90, 130), U(0, 90)
        for i in range(-3, 4):
            for j in range(-3, 4):
                c = mid + _rot(ang) @ (np.array([i, j]) * pitch)
                if rng.random() < .75 and _clear(c, size, 45, [start, home]):
                    s.buildings.append(Building(*c.tolist(), float(U(35, 60)), float(U(35, 60)),
                                                float(U(15, 60)), float(ang), material()))
        _facade_panels(rng, s, panels, mid)
        n_open += n_blocked
    elif kind == "campus":
        for c in _spots(rng, size, int(rng.integers(2, 5)), 60, [start, home]):
            s.buildings.append(Building(*c.tolist(), float(U(40, 90)), float(U(25, 45)), float(U(10, 25)),
                                        float(U(0, 90)), str(rng.choice(["concrete", "coated_glass"]))))
        for i in range(len(s.buildings)):
            s.sensors.append(SensorGroup(count=max(1, n_blocked // len(s.buildings)), indoor=i, **P))
        for i in range(min(panels, len(s.buildings))):
            b = s.buildings[i]
            side = int(np.argmin([np.linalg.norm(_face(b, k)[0] - mid) for k in range(4)]))
            xy, facing = _face(b, side)
            s.panels.append(Panel(*xy.tolist(), z=b.h * 0.7, facing=facing, tilt=20.0, mode="transmit",
                                  host=i, size=float(U(.5, 1.5))))
    elif kind == "towers":
        for c in _spots(rng, size, int(rng.integers(3, 8)), 45, [start, home]):
            s.buildings.append(Building(*c.tolist(), float(U(25, 45)), float(U(25, 45)), float(U(50, 150)),
                                        float(U(0, 90)), material()))
        _facade_panels(rng, s, panels, mid)
        n_open += n_blocked
    if rng.random() < 0.3:
        for c in _spots(rng, size, 1, 60, [start, home]):
            s.no_fly.append(Zone(*c.tolist(), float(U(40, 100)), float(U(40, 100)), float(U(0, 90))))
    n_move = int(n_open * U(.2, .6)) if rng.random() < 0.25 else 0
    m = 0.03 * size
    region = [m, m, size - m, size - m]
    s.sensors.append(SensorGroup(count=max(1, n_open - n_move), region=region, **P))
    if n_move:
        s.sensors.append(SensorGroup(count=n_move, region=region, speed=float(U(1, 12)), **P))
    # data: 40-110 % of what the fleet could receive over an easy 100 m link all mission long
    snr = 10 ** ((power + radio.rx_gain_db - ph.fspl_db(115.0, ghz) - ph.ETA_LOS + 174
                  - radio.noise_figure_db - 10 * np.log10(radio.bandwidth_mhz * 1e6)) / 10)
    easy = radio.bandwidth_mhz * float(ph.spectral_efficiency(snr, False)) / 8          # MB/s
    each = U(.4, 1.1) * easy * dur * min(fleet.count * fleet.channels, s.n_sensors) / s.n_sensors
    for g in s.sensors:
        g.data_mb = [float(.5 * each), float(1.5 * each)]
    if rng.random() < 0.3:                                    # battery for 60-110 % of the mission
        fleet.battery_kj = max(float(U(.6, 1.1) * dur * 1.25 * ph.P_MIN / 1e3), 1.1 * trip_energy_kj(s))
    return s


def _dir(a):
    return np.array([math.cos(a), math.sin(a)])


def _rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _clear(c, size, r, keep):
    return r < c[0] < size - r and r < c[1] < size - r and all(np.linalg.norm(c - k) > r + 45 for k in keep)


def _spots(rng, size, n, r, keep):
    """Up to n centres at least 2r apart, away from the bases."""
    out = []
    for _ in range(400):
        c = rng.uniform(0, size, 2)
        if _clear(c, size, r, keep) and all(np.linalg.norm(c - o) > 2 * r for o in out):
            out.append(c)
            if len(out) == n:
                break
    return out


def _face(b, k):
    """Midpoint (0.5 m outside) and outward direction of wall k of a building."""
    ang = b.angle + 90 * k
    return np.array([b.x, b.y]) + (0.5 + (b.w if k % 2 == 0 else b.d) / 2) * _dir(math.radians(ang)), ang % 360


def _facade_panels(rng, s, n, mid):
    """Panels near the roof of random buildings, facing the middle of the map, tilted down."""
    B = [i for i, b in enumerate(s.buildings)]
    rng.shuffle(B)
    for i in B:
        if len(s.panels) == n:
            return
        b = s.buildings[i]
        k = int(np.argmin([np.linalg.norm(_face(b, k)[0] - mid) for k in range(4)]))
        xy, facing = _face(b, k)
        if not any(_inside(o, *xy) for j, o in enumerate(s.buildings) if j != i):
            s.panels.append(Panel(*xy.tolist(), z=min(b.h * 0.9, 50.0), facing=facing, tilt=-5.0,
                                  size=float(rng.uniform(.5, 1.5))))


def _courtyard(rng, s, c, mat, panel, n, P):
    """Four buildings around a yard with sensors in it, and a rooftop panel looking down and out."""
    U = rng.uniform
    L, W, dep, ang = U(80, 140), U(25, 40), U(20, 32), U(0, 180)
    R, h = _rot(ang), float(U(25, 45))
    parts = [((0, -(W + dep) / 2), (L, dep), h), ((0, (W + dep) / 2), (L, dep), h - U(0, 8)),
             ((-(L + 18) / 2, 0), (18, W + 2 * dep), h - U(0, 8)), (((L + 18) / 2, 0), (18, W + 2 * dep), h - U(0, 8))]
    for off, (w, d), hh in parts:
        xy = c + R @ np.array(off)
        s.buildings.append(Building(*xy.tolist(), float(w), float(d), float(hh), float(ang), mat))
    spots = [(c + R @ (rng.uniform(-.5, .5, 2) * [L - 10, W - 8])).tolist() for _ in range(n)]
    s.sensors.append(SensorGroup(positions=spots, **P))
    if panel:
        xy = c + R @ np.array([U(-.2, .2) * L, -W / 2 + .5])
        s.panels.append(Panel(*xy.tolist(), z=h + 3, facing=float((ang + 90) % 360), tilt=-25.0,
                              size=float(U(.7, 1.5))))
