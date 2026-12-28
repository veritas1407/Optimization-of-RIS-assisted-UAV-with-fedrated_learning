"""Ready-made scenarios. ``python -m v10.library`` writes them to v10/scenarios/*.json."""
from __future__ import annotations

from pathlib import Path

from .scenario import Building, Fleet, Panel, Radio, Scenario, SensorGroup, Zone

FOLDER = Path(__file__).parent / "scenarios"


def names():
    return sorted(p.stem for p in FOLDER.glob("*.json"))


def load(name: str) -> Scenario:
    """A library scenario by name, or any scenario file by path."""
    p = Path(name)
    if not p.exists():
        p = FOLDER / f"{name}.json"
    if not p.exists():
        raise SystemExit(f"no scenario '{name}'. Library: {', '.join(names())}")
    return Scenario.load(p)


def courtyard():
    B = lambda x, y, w, d, h: Building(x, y, w, d, h, 0, "concrete")            # noqa: E731
    return Scenario(
        "courtyard", [500, 500], 100.0, fleet=Fleet(count=3), radio=Radio(ghz=3.5),
        buildings=[B(250, 208, 120, 26, 35), B(250, 292, 120, 26, 32), B(176, 250, 28, 110, 30),
                   B(324, 250, 28, 110, 30)],
        panels=[Panel(250, 221.5, 38, facing=90, tilt=-25, size=1.2)],
        sensors=[SensorGroup(count=24, region=[20, 20, 480, 480], data_mb=[2, 5], window_s=35),
                 SensorGroup(positions=[[215, 240], [235, 262], [262, 238], [285, 258]], data_mb=[2, 5],
                             window_s=45)],
        notes="Sensors inside a closed courtyard; a rooftop panel looks down into it (as in v8 and v9).")


def campus_5g():
    return Scenario(
        "campus-5g", [600, 600], 125.0, fleet=Fleet(count=4, start=[30, 30], home=[570, 570], channels=2),
        radio=Radio(ghz=3.5, bandwidth_mhz=5.0),
        buildings=[Building(180, 220, 90, 40, 18, 15, "coated_glass"), Building(330, 330, 70, 45, 22, 0, "concrete"),
                   Building(440, 190, 80, 36, 15, -20, "glass"), Building(210, 450, 60, 60, 20, 30, "coated_glass")],
        panels=[Panel(330, 353, 16, facing=90, tilt=20, size=1.0, mode="transmit", host=1),
                Panel(180 + 20.5 * -0.2588, 220 + 20.5 * 0.9659, 13, facing=105, tilt=20, size=1.0, mode="transmit",
                      host=0)],
        sensors=[SensorGroup(count=8, indoor=0, data_mb=[15, 40], window_s=50),
                 SensorGroup(count=8, indoor=1, data_mb=[15, 40], window_s=50),
                 SensorGroup(count=4, indoor=2, data_mb=[15, 40], window_s=50),
                 SensorGroup(count=4, indoor=3, data_mb=[15, 40], window_s=50),
                 SensorGroup(count=12, region=[30, 30, 570, 570], data_mb=[15, 40], window_s=50)],
        notes="5G campus: most sensors are indoors. Two panels in the walls let the signal out.")


def high_rise():
    B = lambda x, y, h, a=0.0: Building(x, y, 38, 38, h, a, "coated_glass")      # noqa: E731
    return Scenario(
        "high-rise", [600, 600], 150.0, wind=[4, 2], fleet=Fleet(count=4, start=[30, 30], home=[30, 570],
                                                               altitude=[40, 110]),
        radio=Radio(ghz=3.5, bandwidth_mhz=1.0),
        buildings=[B(180, 180, 130), B(290, 170, 90), B(410, 190, 150), B(180, 300, 70), B(300, 300, 160, 45),
                   B(420, 310, 95), B(190, 420, 140), B(300, 430, 60), B(420, 430, 120)],
        panels=[Panel(290, 189.5, 45, facing=90, tilt=-10, size=1.2), Panel(420, 329.5, 45, facing=90, tilt=-10, size=1.2),
                Panel(209.5, 420, 45, facing=0, tilt=-10, size=1.2)],
        sensors=[SensorGroup(count=30, region=[120, 120, 480, 480], data_mb=[6, 16], window_s=50)],
        no_fly=[Zone(520, 120, 90, 90)],
        notes="Towers up to 160 m: the drones fly between them, not over them. Wind and a no-fly zone.")


def warehouse():
    return Scenario(
        "warehouse", [400, 400], 100.0, fleet=Fleet(count=2, start=[30, 30], home=[30, 30], channels=2),
        radio=Radio(ghz=3.5, bandwidth_mhz=5.0),
        buildings=[Building(210, 210, 150, 90, 14, 0, "concrete")],
        panels=[Panel(210, 255.5, 10, facing=90, tilt=25, size=1.5, mode="transmit", host=0)],
        sensors=[SensorGroup(count=20, indoor=0, height=1.5, data_mb=[10, 30], window_s=None)],
        notes="Everything is behind concrete. One transmitting panel in the north wall.")


def disaster():
    return Scenario(
        "disaster-area", [750, 750], 150.0, wind=[-7, 3],
        fleet=Fleet(count=5, start=[40, 40], home=[40, 40], battery_kj=26.0), radio=Radio(ghz=0.7, bandwidth_mhz=0.18),
        buildings=[Building(300, 280, 60, 40, 12, 20, "concrete"), Building(520, 430, 80, 30, 9, -35, "wood"),
                   Building(260, 560, 50, 50, 15, 5, "concrete")],
        sensors=[SensorGroup(count=30, region=[60, 60, 700, 700], data_mb=[1, 3], window_s=60, power_dbm=14),
                 SensorGroup(count=3, indoor=0, data_mb=[1, 3], window_s=60, power_dbm=14)],
        notes="No infrastructure, strong wind, limited batteries; every drone has to return to the base.")


def mmwave():
    return Scenario(
        "mmwave-plaza", [400, 400], 75.0, fleet=Fleet(count=3, start=[30, 30], home=[370, 370]),
        radio=Radio(ghz=28.0, bandwidth_mhz=100.0, rx_gain_db=20.0),
        buildings=[Building(120, 200, 40, 120, 45, 0, "coated_glass"), Building(280, 200, 40, 120, 45, 0, "concrete"),
                   Building(200, 300, 90, 30, 25, 0, "coated_glass")],
        panels=[Panel(140.5, 200, 38, facing=0, tilt=-15, size=0.5), Panel(259.5, 180, 38, facing=180, tilt=-15, size=0.5)],
        sensors=[SensorGroup(count=20, region=[30, 30, 370, 370], data_mb=[150, 500], power_dbm=26, window_s=30)],
        notes="28 GHz: walls stop almost everything, but a 0.5 m panel holds over 8 000 elements.")


def vehicles():
    return Scenario(
        "moving-vehicles", [700, 700], 125.0, fleet=Fleet(count=4, start=[40, 660], home=[660, 40]),
        radio=Radio(ghz=2.4, bandwidth_mhz=1.0),
        buildings=[Building(x, y, 60, 60, 25, 0, "concrete") for x in (200, 350, 500) for y in (200, 350, 500)],
        panels=[Panel(350, 380.5, 23, facing=90, tilt=-5, size=1.2)],
        sensors=[SensorGroup(count=18, region=[30, 30, 670, 670], data_mb=[6, 16], power_dbm=16, window_s=60, speed=10.0),
                 SensorGroup(count=8, region=[30, 30, 670, 670], data_mb=[6, 16], power_dbm=16, window_s=60)],
        notes="18 vehicles driving at 36 km/h between buildings, plus 8 fixed sensors.")


def large_fleet():
    B = [Building(150 + 150 * i, 150 + 150 * j, 55, 55, 20 + 7 * ((i * 3 + j * 5) % 5), 0,
                  ["concrete", "coated_glass", "glass"][(i + j) % 3]) for i in range(5) for j in range(5)]
    P = [Panel(300, 178, 20, facing=90, tilt=-5), Panel(450, 422, 20, facing=270, tilt=-5),
         Panel(600, 628, 18, facing=90, tilt=-5), Panel(178, 600, 18, facing=0, tilt=-5)]
    return Scenario(
        "large-fleet", [900, 900], 150.0, fleet=Fleet(count=8, start=[45, 45], home=[855, 855], altitude=[40, 110]),
        radio=Radio(ghz=3.5, bandwidth_mhz=1.0), buildings=B, panels=P,
        sensors=[SensorGroup(count=80, region=[30, 30, 870, 870], data_mb=[5, 14], power_dbm=16, window_s=60)],
        notes="8 drones, 80 sensors, 25 buildings, 4 panels: larger than anything in training.")


ALL = (courtyard, campus_5g, high_rise, warehouse, disaster, mmwave, vehicles, large_fleet)

if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    for f in ALL:
        s = Scenario.from_dict(f().to_dict())
        s.save(FOLDER / f"{s.name}.json")
        print(s.name)
