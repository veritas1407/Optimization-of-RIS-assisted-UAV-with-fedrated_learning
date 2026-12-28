import numpy as np
import torch

from v10.federated import AREAS, AreaPool, area_scenarios, epsilon, federated, flat, single
from v10.policy import Advantage, Learned
from v10.train import what_if


def data(i):
    return what_if(area_scenarios(i, 0, 6), np.arange(6), Learned(), np.random.default_rng(i), passes=6)


def test_areas_have_their_own_fleet_size_and_training_and_test_scenarios_differ():
    for i, (kind, n) in enumerate(AREAS):
        s = area_scenarios(i, 0, 2)
        assert {x.fleet.count for x in s} == {n} and all(x.name.startswith(kind) for x in s)
    a = {x.name for x in AreaPool(0)(np.random.default_rng(0))}
    assert not a & {x.name for x in area_scenarios(0, 7_000_000, 40)}


def test_federated_rounds_over_areas_with_different_team_sizes():
    D = [data(0), data(3), data(5)]
    idx = [np.arange(len(d["y"])) for d in D]
    net, n = federated(D, idx, "ideal", 2, 2, 1e-3, 0)
    assert n == {"on time": 6, "late": 0, "lost": 0}
    torch.manual_seed(0)
    assert float((flat(net) - flat(Advantage())).norm()) > 0
    again, _ = federated(D, idx, "ideal", 2, 2, 1e-3, 0)
    assert torch.equal(flat(net), flat(again))
    _, n = federated(D * 2, idx * 2, "realistic", 6, 1, 1e-3, 0)
    assert sum(n.values()) == 18 and n["lost"] > 0 and n["late"] > 0
    single(D[0], idx[0], 2, 2, 1e-3, 0, stop_early=True)


def test_private_updates_are_clipped():
    D = [data(0)]
    idx = [np.arange(len(D[0]["y"]))]
    torch.manual_seed(1)
    start = flat(Advantage())
    net, _ = federated(D, idx, "private", 1, 3, 1e-2, 1, noise=1e-9, clip=.01)
    assert float((flat(net) - start).norm()) <= .0101


def test_privacy_accounting():
    # one release with noise 1: known optimum of a/2 + log(1/d)/(a-1)
    assert abs(epsilon(1.0, 1) - (.5 + np.sqrt(2 * np.log(1e5)))) < .01
    assert epsilon(1.0, 30) > epsilon(2.0, 30) and epsilon(0, 5) == float("inf")
