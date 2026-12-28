import json
import math

import numpy as np
import pytest

from v10 import library
from v10.__main__ import main
from v10.env import World
from v10.osm import import_map, number, smallest_rectangle
from v10.scenario import Scenario

LAT, LON = 28.54, 77.19


def ll(x, y):
    return [LON + x / (111_320 * math.cos(math.radians(LAT))), LAT + y / 110_574]


def rect(x, y, w, d, deg):
    a = math.radians(deg)
    p = [(x + math.cos(a) * u - math.sin(a) * v, y + math.sin(a) * u + math.cos(a) * v)
         for u, v in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))]
    return [ll(*q) for q in p + p[:1]]


@pytest.fixture
def geojson(tmp_path):
    f = lambda c, **t: {"type": "Feature", "properties": t, "geometry": {"type": "Polygon", "coordinates": [c]}}  # noqa: E731
    p = tmp_path / "site.geojson"
    p.write_text(json.dumps({"type": "FeatureCollection", "features": [
        f(rect(-100, 0, 60, 30, 30), building="yes", height="21 m"),
        f(rect(100, 50, 40, 40, 0), building="office", **{"building:levels": "5", "building:material": "glass"}),
        f(rect(0, -100, 50, 20, 0), building="house"), f(rect(0, 100, 50, 20, 0), highway="footway")]}))
    return p


def test_map_import_finds_position_size_angle_height_and_wall(geojson):
    b, info = import_map(geojson, centre=(LON, LAT), size=600)
    assert len(b) == 3 and info["height_guessed"] == 1 and abs(info["extra_area_percent"]) < 1
    a = b[0]
    assert (a.x, a.y, a.h) == (pytest.approx(200, abs=.5), pytest.approx(300, abs=.5), 21)
    assert sorted((a.w, a.d)) == pytest.approx([30, 60], abs=.5) and (a.angle % 90) == pytest.approx(30, abs=.2)
    assert b[1].h == 16 and b[1].material == "coated_glass" and b[2].h == 9


def test_osm_xml_and_overpass(tmp_path):
    c = rect(0, 0, 40, 20, 0)[:4]
    (tmp_path / "a.osm").write_text("<osm>" + "".join(f'<node id="{i}" lon="{p[0]}" lat="{p[1]}"/>' for i, p in enumerate(c))
                                    + '<way id="9">' + "".join(f'<nd ref="{i}"/>' for i in (0, 1, 2, 3, 0))
                                    + '<tag k="building" v="yes"/></way></osm>')
    (tmp_path / "a.json").write_text(json.dumps({"elements": [{"type": "way", "tags": {"building": "yes"},
                                     "geometry": [{"lon": p[0], "lat": p[1]} for p in c + c[:1]]}]}))
    for n in ("a.osm", "a.json"):
        b, _ = import_map(tmp_path / n)
        assert len(b) == 1 and b[0].w * b[0].d == pytest.approx(800, rel=.01)
    (tmp_path / "x.osm").write_text('<!DOCTYPE a [<!ENTITY b "c">]><osm/>')
    with pytest.raises(ValueError, match="entities"):
        import_map(tmp_path / "x.osm")


def test_rectangle_and_numbers():
    x, y, w, d, a = smallest_rectangle(np.array([[0, 0], [10, 0], [10, 4], [0, 4]], float))
    assert (x, y, w * d) == (5, 2, 40)
    assert number("12.5 m") == 12.5 and number("10 ft") == pytest.approx(3.048) and number("tall") is None


def test_library_files_are_current_and_fly():
    made = {f().name: Scenario.from_dict(f().to_dict()) for f in library.ALL}
    assert sorted(made) == library.names()
    for n, s in made.items():
        assert library.load(n).to_dict() == s.to_dict(), f"run python -m v10.library ({n})"
    World(list(made.values()))


def test_command_line(tmp_path, geojson, capsys):
    main(["list"])
    main(["map", str(geojson), str(tmp_path / "m.json"), "--centre", str(LON), str(LAT)])
    main(["new", str(tmp_path / "n.json"), "--kind", "streets", "--seed", "3"])
    main(["check", str(tmp_path / "m.json"), str(tmp_path / "n.json")])
    main(["run", str(tmp_path / "m.json"), "--missions", "2", "--workers", "1", "--json", str(tmp_path / "r.json")])
    main(["view", "warehouse", "--out", str(tmp_path / "v.html")])
    out = capsys.readouterr().out
    assert "large-fleet" in out and "all home" in out and out.count(": ok") == 2
    page = (tmp_path / "v.html").read_text()
    assert "__DATA__" not in page and "window.MISSION={" in page and "http-equiv" not in page
    assert json.loads((tmp_path / "r.json").read_text())["planner"]["delivered"] > 0


def test_replay_text_cannot_break_out_of_the_page(tmp_path):
    from v10.planner import Straight
    from v10.view import write
    s = library.load("warehouse")
    s.name, s.notes = "<script>alert(1)</script>", "</script><b>"
    write(tmp_path / "v.html", s, Straight())
    assert "<script>alert(1)" not in (tmp_path / "v.html").read_text() and "</script><b>" not in (tmp_path / "v.html").read_text()
