"""Scenario description: everything about a mission in one JSON file.

A scenario lists its buildings (with wall materials), drones, sensor groups, panels, radio and
mission settings. Nothing else in the package assumes a number of drones, sensors or panels.
Unknown keys and impossible values raise ``ScenarioError`` with the place of the problem.
Lengths are metres, angles degrees counter-clockwise from +x, data megabytes, energy kilojoules.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

# Wall penetration loss in dB for a frequency in GHz: 3GPP TR 38.901, Table 7.4.3-1.
MATERIALS = {
    "glass": lambda f: 2.0 + 0.2 * f,
    "coated_glass": lambda f: 23.0 + 0.3 * f,
    "concrete": lambda f: 5.0 + 4.0 * f,
    "wood": lambda f: 4.85 + 0.12 * f,
}


class ScenarioError(ValueError):
    pass


@dataclass
class Building:
    x: float                       # centre
    y: float
    w: float                       # size along its own first axis
    d: float                       # size along its own second axis
    h: float
    angle: float = 0.0
    material: str = "concrete"


@dataclass
class Panel:
    x: float
    y: float
    z: float
    facing: float = 0.0            # direction the panel looks (its outward normal), degrees
    tilt: float = 0.0              # degrees up (+) or down (-)
    size: float = 1.0              # side of the square panel
    bits: int = 2                  # phase resolution, 0 = continuous
    mode: str = "reflect"          # "reflect" | "transmit" (passes signals through its wall)
    host: int | None = None        # transmit only: index of the building it is mounted on


@dataclass
class SensorGroup:
    count: int = 0
    region: list | None = None     # [x0, y0, x1, y1]: random positions, new for every mission
    positions: list | None = None  # or fixed [[x, y], ...]
    indoor: int | None = None      # or random positions inside this building (index)
    height: float = 1.0
    data_mb: list = field(default_factory=lambda: [1.25, 3.75])
    power_dbm: float = 10.0
    window_s: float | None = 30.0  # how long each sensor is awake; None = always
    speed: float = 0.0             # m/s, moves in a straight line and bounces off the map edge


@dataclass
class Fleet:
    count: int = 3
    start: list = field(default_factory=lambda: [20.0, 20.0])
    home: list = field(default_factory=lambda: [480.0, 480.0])
    home_radius: float = 40.0
    altitude: list = field(default_factory=lambda: [40.0, 100.0])   # [lowest, highest]
    v_max: float = 20.0
    climb_max: float = 4.0
    a_max: float = 5.0
    separation: float = 20.0
    battery_kj: float | None = None
    channels: int = 1              # sensors one drone can receive at once


@dataclass
class Radio:
    ghz: float = 2.4
    bandwidth_mhz: float = 0.18    # per channel; channels do not interfere
    noise_figure_db: float = 7.0
    rx_gain_db: float = 0.0        # drone antenna gain
    rate_model: str = "nr"         # "nr": 0.75 x Shannon, capped at 7.4 bit/s/Hz | "shannon"


@dataclass
class Zone:                        # no-fly zone, all altitudes
    x: float
    y: float
    w: float
    d: float
    angle: float = 0.0


@dataclass
class Scenario:
    name: str = "scenario"
    area: list = field(default_factory=lambda: [500.0, 500.0])
    duration_s: float = 100.0
    slot_s: float = 2.5
    wind: list = field(default_factory=lambda: [0.0, 0.0])          # m/s, direction it blows to
    fleet: Fleet = field(default_factory=Fleet)
    radio: Radio = field(default_factory=Radio)
    buildings: list = field(default_factory=list)
    panels: list = field(default_factory=list)
    sensors: list = field(default_factory=list)
    no_fly: list = field(default_factory=list)
    notes: str = ""

    # ---- sizes
    @property
    def n_slots(self) -> int:
        return int(round(self.duration_s / self.slot_s))

    @property
    def n_sensors(self) -> int:
        return sum(len(g.positions) if g.positions else g.count for g in self.sensors)

    # ---- files
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @staticmethod
    def load(path) -> "Scenario":
        try:
            d = json.loads(Path(path).read_text())
        except json.JSONDecodeError as e:
            raise ScenarioError(f"{path}: not valid JSON ({e})") from None
        return Scenario.from_dict(d)

    @staticmethod
    def from_dict(d: dict) -> "Scenario":
        d = dict(d)
        lists = {"buildings": Building, "panels": Panel, "sensors": SensorGroup, "no_fly": Zone}
        for key, cls in lists.items():
            d[key] = [_make(cls, v, f"{key}[{i}]") for i, v in enumerate(d.get(key, []))]
        for key, cls in (("fleet", Fleet), ("radio", Radio)):
            d[key] = _make(cls, d.get(key, {}), key)
        s = _make(Scenario, d, "scenario")
        s.validate()
        return s

    # ---- checks
    def validate(self) -> None:
        def need(ok, where, why):
            if not ok:
                raise ScenarioError(f"{self.name}: {where}: {why}")

        W, H = self.area
        f = self.fleet
        need(W > 0 and H > 0, "area", "must be positive")
        need(self.n_slots >= 2, "duration_s", "needs at least two slots")
        need(f.count >= 1, "fleet.count", "needs at least one drone")
        need(self.n_sensors >= 1, "sensors", "needs at least one sensor")
        need(0 < f.altitude[0] <= f.altitude[1], "fleet.altitude", "must be [lowest, highest]")
        need(f.channels >= 1, "fleet.channels", "must be at least 1")
        need(self.radio.ghz > 0 and self.radio.bandwidth_mhz > 0, "radio", "must be positive")
        need(self.radio.rate_model in ("nr", "shannon"), "radio.rate_model", "is 'nr' or 'shannon'")
        for name in ("start", "home"):
            x, y = getattr(f, name)
            need(0 <= x <= W and 0 <= y <= H, f"fleet.{name}", "is outside the area")
            need(not any(_inside(z, x, y, 5.0) for z in self.no_fly), f"fleet.{name}",
                 "is inside or next to a no-fly zone")
            need(not any(_inside(b, x, y, 5.0) for b in self.buildings
                         if b.h + CLEARANCE > f.altitude[1]), f"fleet.{name}",
                 "is at a building taller than the drones can fly")
        dist = math.dist(f.start, f.home)
        need(dist <= 0.8 * f.v_max * self.duration_s, "fleet.home",
             f"is {dist:.0f} m away, too far to reach in {self.duration_s:.0f} s")
        need(f.battery_kj is None or f.battery_kj >= trip_energy_kj(self), "fleet.battery_kj",
             f"is too small to fly home (needs {trip_energy_kj(self):.1f} kJ)")
        for i, b in enumerate(self.buildings):
            need(b.material in MATERIALS, f"buildings[{i}].material", f"is one of {sorted(MATERIALS)}")
            need(b.w > 0 and b.d > 0 and b.h > 0, f"buildings[{i}]", "needs a positive size")
        for i, p in enumerate(self.panels):
            need(p.mode in ("reflect", "transmit"), f"panels[{i}].mode", "is 'reflect' or 'transmit'")
            need(p.size > 0, f"panels[{i}].size", "must be positive")
            if p.mode == "transmit":
                need(p.host is not None and 0 <= p.host < len(self.buildings), f"panels[{i}].host",
                     "must be the index of the building the panel is mounted on")
            for j, b in enumerate(self.buildings):
                need(j == p.host or not (_inside(b, p.x, p.y) and p.z < b.h), f"panels[{i}]",
                     f"is inside buildings[{j}]")
        for i, g in enumerate(self.sensors):
            ways = sum(v is not None for v in (g.region, g.positions, g.indoor))
            need(ways == 1, f"sensors[{i}]", "needs exactly one of region, positions, indoor")
            need(g.indoor is None or 0 <= g.indoor < len(self.buildings), f"sensors[{i}].indoor",
                 "must be the index of a building")
            need(0 < g.data_mb[0] <= g.data_mb[1], f"sensors[{i}].data_mb", "must be [low, high]")
            need(g.window_s is None or 0 < g.window_s <= self.duration_s, f"sensors[{i}].window_s",
                 "must fit in the mission")


CLEARANCE = 8.0    # metres a drone keeps above roofs


def trip_energy_kj(s) -> float:
    """Energy of the direct flight home at 15 m/s in the scenario's wind, with 20 % and 15 s spare."""
    from .physics import P_MIN, flight_power
    f = s.fleet
    d = math.dist(f.start, f.home)
    v = [15.0 * (h - a) / d - w for a, h, w in zip(f.start, f.home, s.wind)] if d > 0 else [0.0, 0.0]
    return 1.2 * (d / 15.0 + 15.0) * max(float(flight_power(math.hypot(*v))), 1.5 * P_MIN) / 1e3


def _inside(b, x, y, margin=0.0) -> bool:
    a = math.radians(b.angle)
    dx, dy = x - b.x, y - b.y
    u, v = math.cos(a) * dx + math.sin(a) * dy, -math.sin(a) * dx + math.cos(a) * dy
    return abs(u) <= b.w / 2 + margin and abs(v) <= b.d / 2 + margin


def _make(cls, v, where):
    if is_dataclass(v):
        return v
    if not isinstance(v, dict):
        raise ScenarioError(f"{where}: expected an object")
    known = {f.name for f in fields(cls)}
    extra = set(v) - known
    if extra:
        raise ScenarioError(f"{where}: unknown {sorted(extra)}; known: {sorted(known)}")
    try:
        return cls(**v)
    except TypeError as e:
        raise ScenarioError(f"{where}: {e}") from None
