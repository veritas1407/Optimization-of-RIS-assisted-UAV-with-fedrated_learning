import numpy as np
import pytest

from v10 import physics as ph
from v10.env import World
from v10.generate import split
from v10.scenario import MATERIALS, Building, Panel, Scenario, SensorGroup


def scene(**kw):
    kw.setdefault("sensors", [SensorGroup(positions=[[250.0, 250.0]])])
    return Scenario.from_dict(Scenario(**kw).to_dict())


def boxes(*b):
    w = World([scene(buildings=list(b))])
    return w.box, w.wall, w.ghz


def loss(p, q, *b, skip=None):
    f = lambda v: np.array([[v]], np.float32)  # noqa: E731
    sk = None if skip is None else np.array([[[skip]]])
    return ph.obstruction_db(f(p), f(q), *boxes(*b), sk)


def test_material_losses_are_3gpp_table_7_4_3_1():
    assert {m: round(f(3.5), 2) for m, f in MATERIALS.items()} == {
        "glass": 2.7, "coated_glass": 24.05, "concrete": 19.0, "wood": 5.27}


def test_clear_link_has_no_obstruction():
    l, b = loss([100, 100, 1], [100, 400, 60], Building(300, 250, 40, 40, 30))
    assert l[0, 0, 0] == 0 and not b[0, 0, 0]


def test_two_walls_plus_indoor_distance_when_the_roof_is_far_above():
    b = Building(250, 250, 20, 20, 400, material="wood")       # 400 m high: nothing goes over it
    l, blocked = loss([200, 250, 1], [300, 250, 1], b)
    assert blocked[0, 0, 0] and l[0, 0, 0] == pytest.approx(2 * (4.85 + .12 * 2.4) + 0.5 * 20, abs=.2)


def test_indoor_sensor_crosses_one_wall_and_cannot_use_the_roof_path():
    b = Building(250, 250, 40, 40, 20, material="concrete")
    l, _ = loss([250, 250, 1], [400, 250, 5], b)
    assert l[0, 0, 0] == pytest.approx(5 + 4 * 2.4 + 0.5 * 20, abs=.2)
    own, blocked = loss([250, 250, 1], [400, 250, 5], b, skip=0)
    assert own[0, 0, 0] == pytest.approx(10, abs=.2) and not blocked[0, 0, 0]


def test_rotated_building():
    b = Building(250, 250, 100, 10, 50, angle=45)
    assert loss([200, 200, 1], [300, 300, 1], b)[1][0, 0, 0]
    assert loss([180, 250, 1], [250, 330, 1], b)[1][0, 0, 0] == False  # noqa: E712
    assert loss([290, 210, 1], [210, 290, 1], b)[1][0, 0, 0]


def test_diffraction_matches_the_textbook_edge():
    # a thin 50 m screen half way between two ends 200 m apart, both at 1 m height
    b = Building(250, 250, 0.01, 400, 50, material="coated_glass")
    b2 = Building(250, 250, 0.01, 400, 50, material="concrete")
    nu = 49 * np.sqrt(2 / (ph.C / 2.4e9) * (1 / 100 + 1 / 100))
    edge = 6.9 + 20 * np.log10(np.sqrt((nu - .1) ** 2 + 1) + nu - .1)
    for x in (b, b2):
        wall = 2 * MATERIALS[x.material](2.4)
        both = -10 * np.log10(10 ** (-edge / 10) + 10 ** (-wall / 10))
        assert loss([150, 250, 1], [350, 250, 1], x)[0][0, 0, 0] == pytest.approx(both, abs=.2)


def test_compiled_and_numpy_versions_agree():
    w = World(split("val", 30))
    skip = np.broadcast_to(np.arange(w.S)[None, :, None] % 4 - 1, (w.E, w.S, w.D))
    q = (w.pos + [150, 120, 10]).astype(np.float32)
    a, b = (f(w.sen, q, w.box, w.wall, w.ghz, skip) for f in (ph.obstruction_numpy, ph.obstruction_db))
    np.testing.assert_allclose(np.minimum(a[0], 200), np.minimum(b[0], 200), atol=1e-2)
    assert (a[1] == b[1]).all()


@pytest.mark.parametrize("bits", [0, 1, 2])
@pytest.mark.parametrize("ghz", [2.4, 3.5])
def test_closed_form_panel_gain_matches_v9_element_by_element(bits, ghz):
    """The formula used here against v9's sum over every element with fading and quantised phases."""
    from dataclasses import replace

    from v9 import physics as p9
    from v9.config import get_preset
    side = round(1.0 / (ph.C / (ghz * 1e9) / 2))
    c = get_preset("building")
    c = replace(c, fc=ghz * 1e9, buildings=(), ris=replace(c.ris, center=(250., 250., 40.), normal=(1., 0., 0.),
                                                          ny=side, nz=side, bits=bits))
    s, d = np.array([[300., 230., 0.]]), np.array([[400., 330., 60.]])
    el = p9.ris_elements(c.ris.center, c.ris.normal, side, side, p9.wavelength(c.fc) / 2)
    rng = np.random.default_rng(0)
    got = []
    for _ in range(300):
        h1, _ = p9.ris_side_channel(s, el, c.ris.center, c.ris.normal, c, np.zeros((0, 6)), rng, "los")
        h2, _ = p9.ris_side_channel(d, el, c.ris.center, c.ris.normal, c, np.zeros((0, 6)), rng, "los")
        th = p9.aligned_phases(np.array(1.0), h2[0], h1[0], bits)
        got.append(abs((h2[0] * np.exp(1j * th) * h1[0]).sum()))
    w = World([scene(radio={"ghz": ghz}, panels=[Panel(250, 250, 40, facing=0, size=1.0, bits=bits)],
                     sensors=[SensorGroup(positions=[[300.0, 230.0]], height=0.0)])])
    _, _, via, _ = w._amps(np.broadcast_to(d.astype(np.float32)[None], (1, w.D, 3)))
    assert via[0, 0, 0, 0] == pytest.approx(np.mean(got), rel=0.03)


def test_reflecting_panel_needs_both_ends_in_front_and_transmitting_opposite_sides():
    b = Building(200, 250, 40, 40, 20)
    P = dict(x=220.5, y=250, z=10, facing=0)
    w = World([scene(buildings=[b], panels=[Panel(**P), Panel(**P, mode="transmit", host=0)],
                     sensors=[SensorGroup(positions=[[260., 250.]]), SensorGroup(count=1, indoor=0)])])
    pos = np.broadcast_to(np.array([300, 260, 50], np.float32), (1, w.D, 3))
    via = w._amps(pos)[2][0, :, 0] > 0
    assert via.tolist() == [[True, False], [False, True]]


def test_mmwave_panel_has_tens_of_thousands_of_elements():
    w = World([scene(radio={"ghz": 28.0}, panels=[Panel(100, 100, 40, bits=0)])])
    assert w.pan_amp[0, 0] == pytest.approx(187 ** 2)
