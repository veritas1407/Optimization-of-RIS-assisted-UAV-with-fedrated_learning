import numpy as np
import pytest

from v10.env import World, in_rects, landing_pads, way_home
from v10.generate import KINDS, LARGE, random_scenario, split
from v10.planner import Planner, PlannerParams, Straight, assign, fly
from v10.scenario import CLEARANCE, Scenario, ScenarioError, SensorGroup

P = PlannerParams()


class Wild:
    """Random commands far beyond the limits."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, w):
        return self.rng.normal(0, 30, (w.E, w.D, 3)).astype(np.float32)


def test_a_mission_does_not_depend_on_the_batch_it_runs_in():
    sc = split("val", 12)
    seeds = np.arange(12) + 50
    alone = [fly(World([sc[i]]), Planner(P), seeds[i:i + 1]) for i in (0, 4, 7, 11)]
    together = fly(World(sc), Planner(P), seeds)
    for i, a in zip((0, 4, 7, 11), alone):
        for k in ("bits_per_joule", "delivered", "energy_kj"):
            assert together[k][i] == pytest.approx(a[k][0], rel=1e-5), (sc[i].name, k)


def test_same_seed_same_mission_and_other_seed_other_mission():
    w = World(split("val", 5))
    a, b, c = (fly(w, Planner(P), np.full(5, s))["bits_per_joule"] for s in (1, 1, 2))
    assert (a == b).all() and (a != c).all()


@pytest.mark.parametrize("policy", [Planner(P), Straight(), Wild()], ids=["planner", "straight", "random"])
def test_safety_rules_hold_for_every_policy(policy):
    sc = split("val", 60, 300)
    w = World(sc)
    r, log = fly(w, policy, np.arange(60), record=True)
    assert r["home"].mean() >= .98 and (r["battery_ok"] == 1).all()
    prev = np.concatenate([w.start, np.broadcast_to(w.alt[:, None, :1], (w.E, w.D, 1))], -1)
    for i, x in enumerate(log):
        p = x["pos"]
        go = w.dmask & (i < w.slots)[:, None]
        assert (p[go] >= -1e-3).all() and ((p[..., :2] <= w.area[:, None] + 1e-3).all(-1) | ~go).all()
        assert not (in_rects(p[..., :2], w.keepout, 0).any(-1) & go).any()
        over = in_rects(p[..., :2], w.low, 0)
        assert (p[..., 2] >= np.where(over, w.low[:, None, :, 6] + CLEARANCE, 0).max(-1, initial=0) - 1e-2)[go].all()
        step = np.linalg.norm(p[..., :2] - prev[..., :2], axis=-1)
        assert (step <= (w.v_max * w.dt)[:, None] * 1.01 + 1e-3)[go].all()
        prev = p


def test_drones_keep_their_distance_away_from_base():
    w = World(split("val", 40, 700))
    _, log = fly(w, Wild(3), np.arange(40), record=True)
    for x in log:
        p = x["pos"]
        d = np.linalg.norm(p[:, None] - p[:, :, None], axis=-1)
        far = np.linalg.norm(p[..., :2] - w.base[:, None], axis=-1) > (w.base_r + 4 * w.sep)[:, None] + 60
        far &= np.linalg.norm(p[..., :2] - w.start, axis=-1) > 60
        pair = far[:, None] & far[:, :, None] & ~np.eye(w.D, dtype=bool) & w.dmask[:, None] & w.dmask[:, :, None]
        assert (d >= w.sep[:, None, None] - 1e-2)[pair].all()


def test_delivered_data_is_bounded_and_scheduling_limits_hold():
    w = World(split("val", 30))
    r, log = fly(w, Planner(P), np.arange(30), record=True)
    assert (w.bits <= w.data * 1.0001 + 1).all() and (r["delivered"] <= 1.0001).all()
    for x in log:
        for e in range(30):
            s = x["served"][e]
            per = np.bincount(s[s >= 0], minlength=w.D)
            assert (per <= w.channels[e]).all()
            q = x["panel"][e]
            assert np.bincount(q[q >= 0], minlength=1).max() <= 1


def test_nothing_is_received_before_wake_up_or_after_the_deadline():
    w = World(split("val", 20))
    _, log = fly(w, Planner(P), np.arange(20), record=True)
    for i, x in enumerate(log):
        t = ((i + .5) * w.dt)[:, None]
        assert (x["bits"][(t < w.w0) | (t >= w.w1)] == 0).all()


def test_a_battery_that_is_too_small_forces_an_early_return():
    base = dict(area=[600, 600], duration_s=150, sensors=[SensorGroup(count=10, region=[50, 50, 550, 550])],
                fleet=dict(count=2, start=[50, 50], home=[50, 50], battery_kj=12.0))
    w = World([Scenario.from_dict(Scenario(**{**base, "fleet": {}}).to_dict() | {"fleet": base["fleet"]})])
    r = fly(w, Planner(P), [0])
    assert w.landed.all() and r["battery_ok"][0] == 1 and r["home"][0] == 1 and r["energy_kj"][0] < 24


def test_way_home_goes_around_a_wall():
    wall = np.array([[250, 200, 10, 200, 1, 0]], np.float32)        # from y = 0 to 400
    d = way_home((500, 500), wall, (450, 50))
    assert d[4, 4] > 750 and d[37, 10] < 100


def test_impossible_scenarios_are_refused_with_the_reason():
    ok = Scenario(sensors=[SensorGroup(count=3, region=[0, 0, 400, 400])]).to_dict()
    with pytest.raises(ScenarioError, match="material"):
        Scenario.from_dict({**ok, "buildings": [{"x": 100, "y": 100, "w": 10, "d": 10, "h": 10, "material": "jelly"}]})
    with pytest.raises(ScenarioError, match="battery"):
        Scenario.from_dict({**ok, "fleet": {"battery_kj": 0.5}})
    with pytest.raises(ScenarioError, match="sensorz"):
        Scenario.from_dict({**ok, "sensorz": []})


def test_scenarios_survive_saving(tmp_path):
    s = random_scenario(4)
    s.save(tmp_path / "s.json")
    assert Scenario.load(tmp_path / "s.json").to_dict() == s.to_dict()


def test_generator_covers_every_kind_and_the_splits_differ():
    names = {s.name.split("-")[0] for s in split("test", 10)}
    assert names == set(KINDS)
    assert split("val", 1)[0].to_dict() != split("test", 1)[0].to_dict()
    big = split("test", 5, sizes=LARGE)
    assert min(s.fleet.count for s in big) >= 7 and min(s.n_sensors for s in big) >= 45


def test_no_two_drones_get_the_same_target():
    val = np.random.default_rng(0).random((20, 5, 8))
    assert all(len(set(g)) == 5 for g in assign(val))
    assert (assign(np.ones((1, 3, 2))) == [[0, 1, -1]]).all()


def test_landing_pads_keep_drones_apart():
    s = Scenario()
    p = landing_pads(s, s.fleet.start, 6)
    d = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.eye(6) * 1e3
    assert d.min() >= s.fleet.separation
