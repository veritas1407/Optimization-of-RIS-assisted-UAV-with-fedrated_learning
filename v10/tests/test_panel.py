import numpy as np
import pytest

from v10 import library
from v10 import physics as ph
from v10.alternatives import Variant, changed, grounded, receivers_at_panels
from v10.env import World
from v10.generate import split
from v10.placement import Site, bisector, candidates, normal, place, poses, random_panels, with_panels
from v10.planner import Planner, PlannerParams, fly
from v10.scenario import Panel, Scenario, SensorGroup

P = PlannerParams()


def free(**kw):
    return Scenario.from_dict(Scenario(sensors=[SensorGroup(positions=[[100.0, 100.0]], height=1.0)], **kw).to_dict())


def panel_amp(p, drone, ghz=3.5, **kw):
    w = Variant([free(radio={"ghz": ghz}, panels=[p])], **kw)
    return w._amps(np.broadcast_to(np.float32(drone), (1, w.D, 3)))[2][0, 0, 0, 0]


def test_received_amplitude_falls_with_the_product_of_the_distances():
    a = panel_amp(Panel(100, 200, 1, facing=270), [100, 100, 1])
    b = panel_amp(Panel(100, 300, 1, facing=270), [100, 100, 1])
    assert a / b == pytest.approx(4, rel=.01)               # both legs doubled: amplitude / 4, power / 16


def test_the_bisector_is_the_best_angle():
    c, s, d = np.array([0., 0, 30]), np.array([60., 20, 0]), np.array([30., -90, 80])
    best = bisector(c, s, d)
    F, T = np.meshgrid(np.arange(0, 360, 2.), np.arange(-88, 89, 2.))
    N = normal(F.ravel(), T.ravel())
    u, v = (x - c for x in (s, d))
    cu, cv = N @ u / np.linalg.norm(u), N @ v / np.linalg.norm(v)
    g = np.where((cu > 0) & (cv > 0), cu * cv, 0)
    assert np.degrees(np.arccos(N[g.argmax()] @ best)) < 2.5
    psi = np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
    assert g.max() == pytest.approx(np.cos(psi / 2) ** 2, rel=.002)


def test_site_links_equal_the_simulator():
    s = library.load("campus-5g")
    C = candidates(s)
    site = Site(s, C, missions=2, points=10)
    for j in (0, len(C) // 2, len(C) - 1):
        x, y, z, out, mode, host = C[j]
        f, t = (0.0 if out is None else out), 15.0
        w = World([with_panels(s, [Panel(x, y, z, f, t, 1.0, 2, mode, host)])])
        w.sen = np.resize(site.sen, (1, w.S, 3)).astype(np.float32)
        w._sensor_panel()
        pos = np.resize(site.air, (1, w.D, 3)).astype(np.float32)
        a = w._amps(pos)[2][0, :, :, 0]
        b = site.links(j, normal(np.array([f]), np.array([t])), 1.0)[0]
        n = min(w.S, len(site.sen))
        np.testing.assert_allclose(a[:n], b[:n, :w.D], rtol=2e-3, atol=1e-12)


def test_value_of_panels_is_submodular():
    """The gain of adding a panel never grows when others are already there."""
    s = library.load("high-rise")
    C = candidates(s)
    site = Site(s, C, missions=2)
    rng = np.random.default_rng(0)
    U = [np.maximum(site.value_many(site.links(j, normal(np.array([C[j][3] or 0.]), np.array([0.])), 1.2))[0], site.have)
         for j in rng.choice(len(C), 12, replace=False)]
    f = lambda idx: np.maximum.reduce([site.have] + [U[i] for i in idx]).mean()     # noqa: E731
    for _ in range(50):
        q = rng.permutation(12)
        a, b, x = q[:2], q[:6], q[7]
        assert f([*a, x]) - f(a) >= f([*b, x]) - f(b) - 1e-9


def test_fast_scores_equal_the_plain_ones():
    for name in ("campus-5g", "mmwave-plaza"):
        s = library.load(name)
        C = candidates(s)
        site = Site(s, C, missions=2, points=20)
        have = np.maximum(site.have, .3)
        for j in (0, len(C) - 1):
            F, T = poses(C[j])
            slow = np.maximum(site.value_many(site.links(j, normal(F, T), 1.0)), have).mean((1, 2))
            np.testing.assert_allclose(site.scores(j, normal(F, T), 1.0, 2, have), slow, rtol=1e-4)


def test_optimised_panel_is_valid_and_better_than_none():
    s = library.load("warehouse")
    p, trace = place(s, shortlist=2, missions=6)
    assert len(p) == 1 and trace[1] > trace[0]
    a, b = (fly(World([x] * 10), Planner(P), np.arange(10))["delivered"].mean() for x in (with_panels(s, p), changed(s, [])))
    assert a > b
    assert len(random_panels(library.load("high-rise"), 1)) == 3


def test_plate_matches_the_exact_sum_and_only_works_at_the_mirror_angle():
    lam = ph.C / 3.5e9
    p = Panel(100, 220, 20, facing=270, tilt=0, size=1.0, bits=0)
    side = round(1.0 / (lam / 2))
    r = (np.arange(side) - (side - 1) / 2) * lam / 2
    el = np.array([100., 220, 20]) + np.stack([np.repeat(r, side), np.zeros(side ** 2), np.tile(r, side)], 1)
    for d in ([100., 100, 39], [110., 60, 45], [170., 120, 60]):       # the first is the mirror direction
        path = np.linalg.norm(el - [100, 100, 1], axis=1) + np.linalg.norm(el - d, axis=1)
        exact = abs(np.exp(-2j * np.pi / lam * path).mean())
        got = panel_amp(p, d, plate=True) / panel_amp(p, d)
        assert got == pytest.approx(exact, abs=.02), d
    assert panel_amp(p, [100, 100, 39], plate=True) / panel_amp(p, [100, 100, 39]) > .85
    assert panel_amp(p, [170, 120, 60], plate=True) / panel_amp(p, [170, 120, 60]) < .1


def test_stale_beam_loses_more_at_higher_frequency():
    p, keep = Panel(100, 220, 40, facing=270, size=.5), {}
    for ghz in (3.5, 28.0):
        w = Variant([free(radio={"ghz": ghz}, panels=[p])], update_s=2.5)
        w.vel[..., 0] = 14
        pos = np.broadcast_to(np.float32([100, 120, 60]), (1, w.D, 3))
        keep[ghz] = w._amps(pos)[2][0, 0, 0, 0] / panel_amp(p, [100, 120, 60], ghz)
    assert keep[28.0] < .3 < keep[3.5] < 1


def test_unchanged_variant_is_the_world_and_receivers_respect_the_data():
    sc = [s for s in split("val", 20) if s.panels][:5]
    a, b = (fly(k(sc), Planner(P), np.arange(5))["bits_per_joule"] for k in (World, Variant))
    assert np.array_equal(a, b)
    w = Variant([changed(s, []) for s in sc], receivers=receivers_at_panels(sc))
    r = fly(w, Planner(P), np.arange(5))
    assert (w.bits <= w.data * 1.0001 + 1).all() and np.allclose(w.data - w.left, w.bits, rtol=1e-3, atol=100)
    base = fly(World([changed(s, []) for s in sc]), Planner(P), np.arange(5))
    assert r["delivered"].mean() > base["delivered"].mean()
    alone = fly(w, grounded(None), np.arange(5))
    assert (alone["energy_kj"] == 0).all() and alone["delivered"].max() > 0


def test_place_command_writes_a_scenario(tmp_path, capsys):
    from v10.__main__ import main
    out = tmp_path / "s.json"
    main(["place", "warehouse", str(out), "--shortlist", "1", "--sizes", "0.8"])
    assert "facing" in capsys.readouterr().out
    s = Scenario.load(out)
    assert len(s.panels) == 1 and s.panels[0].size == 0.8
