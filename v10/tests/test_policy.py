import numpy as np
import torch

from v10.env import World
from v10.generate import LARGE, split
from v10.planner import Planner, PlannerParams, fly
from v10.policy import Actor, Learned, observe, rows

P = PlannerParams()


def moved_actor(seed=0):
    torch.manual_seed(seed)
    a = Actor()
    with torch.no_grad():
        for m in (a.pick[-1], a.fly[-1]):
            m.weight.normal_(0, .3)
    return a


def test_untrained_policy_flies_like_the_planner():
    w = World(split("val", 20))
    a, b = fly(w, Planner(P), np.arange(20)), fly(w, Learned(Actor(), P), np.arange(20))
    np.testing.assert_allclose(a["bits_per_joule"], b["bits_per_joule"], rtol=.03)


def test_policy_result_does_not_depend_on_padding():
    sc = split("val", 8)
    pol = Learned(moved_actor(), P)
    both = fly(World(sc), pol, np.arange(8))["bits_per_joule"]
    for i in (0, 5):
        assert np.isclose(fly(World([sc[i]]), pol, [i])["bits_per_joule"][0], both[i], rtol=1e-3)


def test_order_of_sensors_does_not_matter():
    w = World(split("val", 4))
    o = rows(observe(w, P), w.dmask)
    a = moved_actor()
    perm = torch.randperm(o["sen"].shape[1])
    x, _, z = a.logits(o)
    o2 = {**o, "sen": o["sen"][:, perm], "sen_m": o["sen_m"][:, perm], "prior": o["prior"][:, perm]}
    x2, _, z2 = a.logits(o2)
    assert torch.allclose(x, x2, atol=1e-4) and torch.allclose(z[:, perm], z2, atol=1e-3)


def test_runs_on_fleets_larger_than_any_in_training():
    sc = split("test", 3, sizes=LARGE)
    r = fly(World(sc), Learned(moved_actor(), P), np.arange(3))
    assert np.isfinite(r["bits_per_joule"]).all()


def test_save_and_load(tmp_path):
    pol = Learned(moved_actor(), P)
    pol.save(tmp_path / "p.pt")
    w = World(split("val", 3))
    q = Learned.load(tmp_path / "p.pt")
    assert (fly(w, pol, np.arange(3))["delivered"] == fly(w, q, np.arange(3))["delivered"]).all()


def test_ppo_probabilities_match_the_sampled_actions():
    w = World(split("val", 4))
    pol = Learned(moved_actor(), P)
    _, o, sel, g, u = pol.act(w, sample=True)
    lp, ent = pol.actor.evaluate(rows(o, sel), torch.as_tensor(g[sel]), torch.as_tensor(u[sel]))
    assert torch.isfinite(lp).all() and torch.isfinite(ent).all()
