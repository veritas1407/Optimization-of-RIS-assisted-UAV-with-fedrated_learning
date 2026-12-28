import numpy as np
import pytest

from v10.env import World
from v10.evaluate import make, points, ratio, run
from v10.generate import split
from v10.lookahead import LookAhead
from v10.planner import Planner, PlannerParams, fly
from v10.scenario import Fleet, Scenario, SensorGroup

P = PlannerParams()


@pytest.fixture(params=["look-ahead-rules", "look-ahead"])
def pol(request):
    p = make(request.param)
    p.options = 3
    return p


def test_forecast_does_not_know_the_future_fading(pol):
    """Same past, different future fading: the drones must decide the same."""
    w = World(split("val", 6))
    cmds = []
    for other in (False, True):
        w.reset(np.arange(6))
        for _ in range(3):
            w.step(pol(w))
        if other:
            w.fade[:, w.slot:] = np.random.default_rng(1).permutation(w.fade[:, w.slot:], axis=1) * 2
        cmds.append(pol(w))
    assert np.array_equal(*cmds)


def test_looking_ahead_leaves_the_real_mission_untouched(pol):
    w = World(split("val", 5))
    w.reset(np.arange(5))
    for _ in range(3):
        w.step(pol(w))
    a = w.snapshot()
    pol(w)
    b = w.snapshot()
    assert w.imagined is False and a["slot"] == b["slot"]
    for k in w.STATE:
        assert np.array_equal(a[k], b[k]), k
    for k in a["stats"]:
        assert np.array_equal(a["stats"][k], b["stats"][k]), k


def test_result_does_not_depend_on_the_batch(pol):
    sc = split("val", 5)
    both = fly(World(sc), pol, np.arange(5))["bits_per_joule"]
    assert np.isclose(fly(World([sc[3]]), pol, [3])["bits_per_joule"][0], both[3], rtol=1e-3)


def test_look_ahead_beats_the_planner_on_validation_missions():
    sc = split("val", 12, 7000)
    a = run("look-ahead", sc, workers=1)["bits_per_joule"]
    b = run("planner", sc, workers=1)["bits_per_joule"]
    assert ratio(a, b)[0] > 1


def test_nothing_to_choose_from():
    s = Scenario("one", [400, 400], 50.0, fleet=Fleet(count=1, home=[380, 380]), sensors=[SensorGroup(positions=[[200, 200]])])
    w = World([Scenario.from_dict(s.to_dict())])
    a, b = fly(w, LookAhead(None, P), [0]), fly(w, Planner(P), [0])
    assert a["delivered"][0] >= .95 * b["delivered"][0]


def test_summary_statistics():
    assert ratio([2, 2], [1, 1]) == pytest.approx((100, 100, 100))
    assert points([.5, np.nan], [.4, .3])[0] == pytest.approx(10)
    with pytest.raises(ValueError, match="unknown policy"):
        make("magic")
