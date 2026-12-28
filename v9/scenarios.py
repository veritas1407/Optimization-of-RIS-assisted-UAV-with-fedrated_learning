"""5G band x building material scenarios for the v9 urban scene (no retraining).

    python -m v9.scenarios --band 3.5 --material concrete --policy ctde --seed 0 --n 100 --out DIR

The v9 default uses one fixed 20 dB loss for any link blocked by a building. Here that loss is
computed from the wall material and the carrier frequency:
  * wall penetration: 3GPP TR 38.901, Table 7.4.3-1 (f in GHz, dB);
  * a blocked link crosses two exterior walls (into the building and out of it);
  * in parallel, the signal diffracts over the roof: single knife edge, ITU-R P.526, evaluated once
    for a representative courtyard link; the two contributions add in power.
The panel keeps its ~1 m side at every band, so its element count changes with wavelength.
Everything else, including the trained policies, is unchanged from the default scene.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

MATERIALS = {"glass": lambda f: 2 + 0.2 * f, "wood": lambda f: 4.85 + 0.12 * f,
             "concrete": lambda f: 5 + 4 * f, "coated_glass": lambda f: 23 + 0.3 * f}


def roof_diffraction_db(f_ghz: float, h: float = 40.0, d1: float = 15.0, d2: float = 200.0) -> float:
    lam = 0.299792458 / f_ghz
    v = h * np.sqrt(2 / lam * (1 / d1 + 1 / d2))
    return float(6.9 + 20 * np.log10(np.sqrt((v - 0.1) ** 2 + 1) + v - 0.1))


def blocked_loss_db(material: str, f_ghz: float) -> float:
    through = 2 * MATERIALS[material](f_ghz)
    return float(-10 * np.log10(10 ** (-through / 10) + 10 ** (-roof_diffraction_db(f_ghz) / 10)))


def scenario(f_ghz: float, material: str | None, ris: bool = True, sched: str = "urgent"):
    from .config import get_preset
    cfg = get_preset("building" if ris else "building_noris", sched=sched)
    if material is None:                       # published default: 2.4 GHz, 20 dB
        return cfg
    n = int(round(1.0 / (0.299792458 / f_ghz / 2)))
    return replace(cfg, fc=f_ghz * 1e9, building_loss_db=blocked_loss_db(material, f_ghz),
                   ris=replace(cfg.ris, ny=n, nz=n))


def policy(cfg, name: str, seed: int):
    """The policy trained (ctde) or tuned (greedy) for this scene and scheduler."""
    from .animate import make_policy
    from .baselines import tuned_greedy
    if cfg.sched == "urgent" or name == "straight":
        return make_policy(cfg.name, name, seed, cfg)
    if name.startswith("greedy"):
        return tuned_greedy(cfg.name + "_bits", name == "greedy_tuned")
    return make_policy(cfg.name, name + "_bits", seed, cfg)


def main(argv=None):
    import torch

    from .baselines import TEST_SEED_BASE, evaluate
    p = argparse.ArgumentParser()
    p.add_argument("--band", type=float, default=2.4)
    p.add_argument("--material", choices=[*MATERIALS, "default"], default="default")
    p.add_argument("--sched", choices=["bits", "urgent"], default="bits")
    p.add_argument("--policy", default="ctde", help="ctde, greedy_dec, greedy_tuned or straight")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", default="results_v9/scenarios")
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    mat = None if a.material == "default" else a.material
    ee = {}
    for ris in (False, True):
        cfg = scenario(a.band, mat, ris, a.sched)
        pol = policy(cfg, a.policy, a.seed)   # each arm flies the policy trained/tuned for it
        ee["ris" if ris else "noris"] = {
            k: v[0] for k, v in evaluate(cfg, pol, a.n, TEST_SEED_BASE).items()
            if k in ("ee", "delivered_frac", "shadow_delivered_frac", "completed_frac")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    c = scenario(a.band, mat)
    (out / f"{a.band}_{a.material}_{a.policy}_{a.seed}.json").write_text(json.dumps(
        {"band_ghz": a.band, "material": a.material, "policy": a.policy, "sched": a.sched, "seed": a.seed,
         "blocked_loss_db": c.building_loss_db, "elements": c.ris.L, **ee}))
    print(f"{a.band} GHz {a.material:12s} {a.policy} s{a.seed} loss {c.building_loss_db:4.1f} dB L={c.ris.L:3d}  "
          f"noRIS {ee['noris']['ee']:6.0f}  RIS {ee['ris']['ee']:6.0f}")


if __name__ == "__main__":
    main()
