import numpy as np
import torch

from v10.env import World
from v10.generate import LARGE, split
from v10.planner import HOLD, Planner, PlannerParams, assign, fly, scores
from v10.policy import Advantage, Learned, observe, rows
from v10.train import explained, finish, fit, what_if

P = PlannerParams()


def moved_net(seed=0):
    torch.manual_seed(seed)
    a = Advantage()
    with torch.no_grad():
        for m in (a.go[-1], a.hold[-1]):
            m.weight.normal_(0, .5)
    return a


def view(w):
    val = scores(w, P)
    goal = assign(val)
    return rows(observe(w, val, goal, np.zeros((w.E, w.D), bool)), w.dmask), torch.as_tensor(goal[w.dmask])


def test_untrained_policy_flies_exactly_like_the_planner():
    w = World(split("val", 20))
    a, b = fly(w, Planner(P), np.arange(20)), fly(w, Learned(Advantage(), P), np.arange(20))
    np.testing.assert_allclose(a["bits_per_joule"], b["bits_per_joule"], rtol=1e-4)


def test_policy_result_does_not_depend_on_the_batch():
    sc = split("val", 8)
    pol = Learned(moved_net(), P)
    both = fly(World(sc), pol, np.arange(8))["bits_per_joule"]
    for i in (0, 5):
        assert np.isclose(fly(World([sc[i]]), pol, [i])["bits_per_joule"][0], both[i], rtol=1e-3)


def test_order_of_sensors_does_not_matter():
    o, goal = view(World(split("val", 4)))
    net = moved_net()
    perm = torch.randperm(o["sen"].shape[1])
    where = torch.argsort(perm)
    q, h = net(o, goal)
    q2, h2 = net({**o, "sen": o["sen"][:, perm], "sen_m": o["sen_m"][:, perm]},
                 torch.where(goal >= 0, where[goal.clamp(min=0)], -1))
    assert torch.allclose(q[:, perm], q2, atol=1e-3) and torch.allclose(h, h2, atol=1e-3)


def test_doing_what_the_planner_does_is_worth_zero():
    o, goal = view(World(split("val", 4)))
    q, _ = moved_net()(o, goal)
    i = torch.nonzero(goal >= 0).squeeze(-1)
    assert (q[i, goal[i], 0] == 0).all()


def test_changes_are_kept_and_other_drones_avoid_the_target():
    w = World(split("val", 5))
    w.reset(np.arange(5))
    pol = Learned(None, P)
    _, goal, _ = pol.plan(w)
    e = np.flatnonzero((goal[:, :2] >= 0).all(1) & (w.nd >= 2))
    pol.change(e, np.zeros(len(e), int), goal[e, 1], np.full(len(e), 1))    # drone 0 takes drone 1's target
    _, new, free = pol.plan(w)
    assert (new[e, 0] == goal[e, 1]).all() and (new[e, 1] != goal[e, 1]).all() and not free[e, 0].any()


def test_rewinding_a_mission_and_changing_nothing_changes_nothing():
    w = World(split("val", 10))
    pol = Learned(None, P)
    w.reset(np.arange(10))
    for _ in range(12):
        w.step(pol(w))
    snap, st = w.snapshot(), pol.state()
    a = finish(w, pol)
    w.restore(snap)
    pol.set_state(st)
    b = finish(w, pol)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_what_if_labels_can_be_learned():
    d = what_if(split("train", 16), np.arange(16), Learned(None, P), np.random.default_rng(0), passes=8)
    assert len(d["y"]) > 40 and np.isfinite(d["y"]).all() and set(d["style"]) <= set(range(HOLD + 1))
    torch.manual_seed(0)
    net = Advantage()
    i = np.arange(len(d["y"]))
    assert abs(explained(net, d, i)) < .3
    fit(net, d, steps=60, lr=3e-3, size=64)
    assert explained(net, d, i) > .5


def test_runs_on_fleets_larger_than_any_in_training():
    r = fly(World(split("test", 3, sizes=LARGE)), Learned(moved_net(), P), np.arange(3))
    assert np.isfinite(r["bits_per_joule"]).all()


def test_save_and_load(tmp_path):
    pol = Learned(moved_net(), P, margin=.7)
    pol.save(tmp_path / "p.pt")
    w = World(split("val", 3))
    q = Learned.load(tmp_path / "p.pt")
    assert q.margin == .7
    assert (fly(w, pol, np.arange(3))["delivered"] == fly(w, q, np.arange(3))["delivered"]).all()
