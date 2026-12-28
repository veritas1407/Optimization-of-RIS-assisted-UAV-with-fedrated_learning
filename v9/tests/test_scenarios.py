"""5G band x building material scenarios."""
import numpy as np
import pytest

from v9.config import get_preset
from v9.scenarios import MATERIALS, blocked_loss_db, roof_diffraction_db, scenario


def test_wall_losses_match_38901_table():
    # 3GPP TR 38.901 Table 7.4.3-1, evaluated by hand at 3.5 GHz
    got = {m: f(3.5) for m, f in MATERIALS.items()}
    assert got == pytest.approx({"glass": 2.7, "wood": 5.27, "concrete": 19.0, "coated_glass": 24.05})


@pytest.mark.parametrize("f", [0.7, 2.4, 3.5])
def test_blocked_loss_never_exceeds_either_path(f):
    for m, wall in MATERIALS.items():
        loss = blocked_loss_db(m, f)
        assert loss <= min(2 * wall(f), roof_diffraction_db(f)) + 1e-9
        assert loss >= min(2 * wall(f), roof_diffraction_db(f)) - 3.02   # two equal paths add 3 dB


def test_default_scenario_is_the_published_one():
    assert scenario(2.4, None) == get_preset("building")
    assert scenario(2.4, None, ris=False) == get_preset("building_noris")


def test_panel_keeps_its_size_across_bands():
    for f in (0.7, 2.4, 3.5):
        c = scenario(f, "concrete")
        assert 0.9 < c.ris.ny * 0.299792458 / f / 2 < 1.1
        assert c.fc == f * 1e9 and np.isclose(c.building_loss_db, blocked_loss_db("concrete", f))


def test_bits_scheduler_never_picks_a_worse_first_pair():
    """bits-first scheduling gives the first receiver to the pair that delivers most."""
    from dataclasses import replace

    from v9.env import RISUAVEnv

    for sched in ("urgent", "bits"):
        env = RISUAVEnv(replace(get_preset("building_noris"), sched=sched))
        env.reset(seed=1)
        total = 0.0
        for _ in range(10):
            *_, info = env.step(np.zeros((env.n_agents, 2)))
            served = info["served"][info["served"] >= 0]
            assert len(set(served.tolist())) == len(served)      # one sensor per receiver
            total += info["bits"]
        if sched == "urgent":
            base = total
    assert total >= base
