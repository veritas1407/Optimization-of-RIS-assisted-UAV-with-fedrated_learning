import copy
import json
import math

import numpy as np
import pytest

from v10 import physics as ph
from v10.env import in_rects
from v10.generate import LARGE, split
from v10.planner import Planner, fly
from v10.scenario import MATERIALS, Building, Fleet, Scenario, SensorGroup
from v11 import atlas, cities, design, radio, shapes
from v11.world import World


def link(buildings, a, b, ghz=3.5):
    box, wall, eps = radio.boxes(buildings, ghz, MATERIALS)
    P, blocked = radio.links(np.array([[a]], float), np.array([[b]], float), box[None], wall[None], eps[None],
                             np.array([radio.permittivity("concrete", ghz)]), np.array([ghz]))
    return P[0, 0, 0], bool(blocked[0, 0, 0])


def fresnel(cosi, ghz, vertical):
    a, b = radio.permittivity("concrete", ghz)
    e = complex(a, b)
    r = np.sqrt(e - (1 - cosi ** 2))
    return abs((cosi - r) / (cosi + r) if vertical else (e * cosi - r) / (e * cosi + r)) ** 2


# ---------------------------------------------------------------- radio

def test_open_field_is_free_space_plus_ground():
    a, b = np.array([0, 0, 2.0]), np.array([100, 0, 50.0])
    P, blocked = link([Building(5000, 5000, 1, 1, 1)], a, b)
    d1, d2 = np.linalg.norm(b - a), math.hypot(100, 52)
    assert not blocked and P[0] == pytest.approx(1)
    assert P[4] == pytest.approx((d1 / d2) ** 2 * fresnel(52 / d2, 3.5, False), rel=1e-6)


def test_wall_reflection_by_hand():
    # a wall along y at x = 50; both ends 50 m in front of it, 80 m apart, so the echo is 128 m long
    B = [Building(60, 0, 20, 400, 60)]
    P, _ = link(B, [0, -40, 10], [0, 40, 10])
    echo = math.hypot(100, 80)
    ground = math.hypot(80, 20)
    want = (80 / echo) ** 2 * fresnel(100 / echo, 3.5, True) + (80 / ground) ** 2 * fresnel(20 / ground, 3.5, False)
    assert P[4] == pytest.approx(want, rel=1e-6)


def test_street_canyon_double_bounce_and_symmetry():
    B = [Building(0, 30, 300, 40, 40), Building(0, -30, 300, 40, 40, 90 * 2)]
    a, b = [-60, 2, 5], [50, -4, 30]
    P, _ = link(B, a, b)
    Q, _ = link(B, b, a)
    assert P[5] > 0
    np.testing.assert_allclose(P, Q, rtol=1e-6)


def test_wall_in_the_way_costs_the_3gpp_loss():
    B = [Building(0, 0, 10, 2000, 500)]
    P, blocked = link(B, [-50, 0, 20], [50, 0, 20])
    assert blocked and P[0] == 0
    assert -10 * np.log10(P[1]) == pytest.approx(2 * MATERIALS["concrete"](3.5) + 10 * ph.INDOOR_DB_PER_M, abs=.01)


def test_a_reflection_never_passes_through_a_building():
    B = [Building(60, 0, 20, 400, 60), Building(30, 0, 10, 60, 60)]             # something in front of the wall
    P, _ = link(B, [0, -20, 10], [0, 20, 10])
    ground = math.hypot(40, 20)
    front = math.hypot(40, 50)                                                  # only the front block reflects
    want = (40 / ground) ** 2 * fresnel(20 / ground, 3.5, False) + (40 / front) ** 2 * fresnel(50 / front, 3.5, True)
    assert P[4] == pytest.approx(want, rel=1e-6)


# ---------------------------------------------------------------- shapes and cities

def test_an_l_shape_keeps_its_gap():
    raw = {"size": 100, "buildings": [{"polygon": [[0, 0], [40, 0], [40, 10], [10, 10], [10, 40], [0, 40]], "height": 12.0,
                                       "material": None}]}
    B, info = shapes.buildings(raw)
    assert len(B) == 2 and sum(b.w * b.d for b in B) == pytest.approx(700, rel=.03)
    assert not in_rects(np.array([[[30, 30]]], np.float32),
                        np.array([[[b.x, b.y, b.w / 2, b.d / 2, math.cos(math.radians(b.angle)),
                                    math.sin(math.radians(b.angle))] for b in B]], np.float32), 0).any()


def test_shipped_neighbourhoods():
    test, train = cities.names("test"), cities.names("train")
    assert len(test) == 26 and len(train) == 40 and not set(test) & set(train)
    s = cities.mission(cities.raw("berlin"), 3)
    t = cities.mission(cities.raw("berlin"), 3)
    assert s.to_dict() == t.to_dict() and "OpenStreetMap" in s.notes


# ---------------------------------------------------------------- flight

def audit(w, policy, seeds):
    """Fly and check every metre: buildings, distances between drones, acceleration."""
    w.reset(seeds)
    gap, acc = np.inf, 0.0
    u = np.linspace(0, 1, 41)[:, None, None, None]
    for _ in range(w.M):
        x0, v0 = w.pos.astype(float), w.vel.copy()
        fly_ = w.dmask & ~w.landed & (w.slot < w.slots)[:, None]
        w.step(policy(w))
        x1, v1, T = w.pos, w.v_end, w.dt[:, None, None]
        P = x0 + (v0 * u + (v1 - v0) * u * u / 2) * T
        s = np.linalg.norm(v0[..., :2], axis=-1, keepdims=True)
        t = np.minimum(u * T, s / w.a_max[:, None, None])
        brake = x0 + v0 * (t - w.a_max[:, None, None] * t * t / 2 / np.maximum(s, 1e-9))
        off = np.linalg.norm(P[-1, ..., :2] - x1[..., :2], axis=-1) > .02       # braked at once, or landed after the slot
        P = np.where(off[None, ..., None], brake, P)
        P[..., 2] = (x0 + u * (x1 - x0))[..., 2]
        assert np.abs((P[-1] - x1)[fly_]).max(initial=0) < .05
        for Q in P[::2]:
            hit = in_rects(Q[..., :2].astype(np.float32), w.box, 0.0) & (Q[..., 2:3] < w.box[:, None, :, 6])
            assert not (hit.any(-1) & fly_).any()
        d = np.linalg.norm(P[:, :, :, None] - P[:, :, None], axis=-1)
        both = fly_[:, :, None] & fly_[:, None] & ~np.eye(w.D, dtype=bool)
        gap = min(gap, float((np.where(both, d, np.inf) / w.sep[:, None, None]).min()))
        a = np.linalg.norm(v1[..., :2] - v0[..., :2], axis=-1) / w.dt[:, None] / w.a_max[:, None]
        acc = max(acc, float(a[fly_ & ~w.landed].max(initial=0)))
    assert gap > .995 and acc < 1.001
    return w.results()


@pytest.mark.parametrize("seed", [0, 1])
def test_flights_are_safe_and_all_come_home(seed):
    r = audit(World(split("test", 12, 5000 + 12 * seed)), Planner(), np.arange(12))
    assert (r["home"] == 1).all() and (r["battery_ok"] == 1).all()


def test_big_teams_are_safe():
    r = audit(World(split("test", 4, 7000, sizes=LARGE)), Planner(), np.arange(4))
    assert r["home"].mean() == 1


def test_even_a_mad_pilot_cannot_crash():
    rng = np.random.default_rng(0)

    def mad(w):
        v = rng.uniform(-30, 30, (w.E, w.D, 3))
        v[..., :2] += 3 * (w.pos[:, ::-1, :2] - w.pos[..., :2])                 # and they aim at each other
        return v
    audit(World(split("test", 10, 6000)), mad, np.arange(10))


def small(**kw):
    s = Scenario(area=[300, 300], duration_s=60, fleet=Fleet(count=2, start=[60, 60], home=[60, 60]),
                 buildings=[Building(150, 150, 60, 30, 25)],
                 sensors=[SensorGroup(positions=[[120, 100], [180, 200], [230, 120]], height=1.5, window_s=None, **kw)])
    s.validate()
    return s


def test_drones_land_when_the_work_is_done():
    r = fly(World([small(data_mb=[.01, .02])]), Planner(), [0])
    t = fly(World([small(data_mb=[30, 40])]), Planner(), [0])
    assert r["delivered"][0] == pytest.approx(1) and r["energy_kj"][0] < .75 * t["energy_kj"][0]


def test_rewind_repeats_exactly():
    w = World(split("test", 4, 5100))
    w.reset(np.arange(4))
    p = Planner()
    for _ in range(8):
        w.step(p(w))
    snap = w.snapshot()
    runs = []
    for _ in range(2):
        w.restore(snap)
        while w.slot < w.M:
            w.step(p(w))
        runs.append((w.bits.copy(), w.energy.copy(), w.home.copy()))
    for a, b in zip(*runs):
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------- maps, devices, design

BOX = {"kind": "box", "x": 150.0, "y": 134.0, "z": 20.0, "array_db": 0.0}


def test_maps_agree_with_links_on_the_spot():
    s = small()
    a = atlas.atlas(atlas.Model(s), [[*p, 1.5] for p in s.sensors[0].positions], [])
    live, table = World([s]), World([s], maps=[a])
    for w in (live, table):
        w.reset([0])
    c = (np.array([[9, 8], [17, 5]]) + .5) * atlas.CELL                         # cell centres
    q = np.concatenate([c, [[40.0], [100.0]]], 1)[None].astype(np.float32)
    np.testing.assert_allclose(live.gains(q)[0], table.gains(q)[0], rtol=1e-3)


@pytest.mark.parametrize("kind", ["box", "wired"])
def test_devices_neither_lose_nor_invent_data(kind):
    s = small(data_mb=[2, 3])
    w = World([s, s], devices=[[BOX | {"kind": kind}], []])
    r = fly(w, Planner(), [5, 5])
    assert (r["delivered"] <= 1 + 1e-6).all()
    first = w.real
    still = (w.left * w.smask).sum(1)
    np.testing.assert_allclose(w.bits.sum(1) + still, first, rtol=1e-5)
    assert r["delivered"][0] >= r["delivered"][1] - .02


def test_design_respects_the_budget_and_helps():
    s = small(data_mb=[20, 30])
    items, trace = design.design(s, 5.0, missions=6, tries=2)
    assert sum(design.PRICES[i["kind"]] for i in items) <= 5
    assert trace == sorted(trace) and len(trace) == len(items) + 1


def test_panel_angle_search_finds_the_bisector():
    s = Scenario(area=[300, 300], fleet=Fleet(start=[60, 60], home=[60, 60]), buildings=[Building(150, 250, 60, 30, 45)],
                 sensors=[SensorGroup(positions=[[90, 150]], height=1.5, data_mb=[300, 300])])
    site = design.Site(s, air=5)
    j = int(np.argmin(np.linalg.norm(site.P - [150, 234.5, 30], axis=1)))
    site.air = np.array([[210.0, 150.0, 60.0]])
    site.direct, site.leg_a = site.m.gain(site.sen, site.air) * 0, site.m.gain(site.P, site.air, True).T
    v = site.air[:, None] - site.P[None]
    site.dir_a = v / np.linalg.norm(v, axis=-1, keepdims=True)
    _, f, t = site.panel(j)
    from v10.placement import bisector, normal
    best = bisector(site.P[j], site.sen[0], site.air[0])
    assert math.degrees(math.acos(normal(f, t) @ best)) < 16                    # within the search grid


def test_scenarios_survive_a_round_trip(tmp_path):
    s = cities.mission(cities.raw("cairo"), 0)
    s.save(tmp_path / "s.json")
    assert Scenario.load(tmp_path / "s.json").to_dict() == json.loads(json.dumps(copy.deepcopy(s).to_dict()))
