"""Rule-based planner and the flight controller it shares with the learned policy.

The planner gives every drone a target sensor: much data left, close by, awake or waking soon, and
hard to serve from where the drone is now. Drones choose one after the other and never the same
sensor. It sees exactly what the learned policy sees. Its parameters are tuned on random validation
scenarios (``python -m v10 tune``).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import physics as ph

TUNED = Path(__file__).parent / "models" / "planner.json"


@dataclass
class PlannerParams:
    reach: float = 300.0           # distance at which a sensor's value halves (m)
    easy: float = 0.4              # weight of a sensor that will finish from here anyway
    waiting: float = 0.4           # weight of a sensor that has not woken up yet
    speed: float = 15.0            # approach speed (m/s)
    orbit: float = 20.0            # radius of the circle flown at the sensor (m)
    height: float = 0.2            # flight height, 0 = lowest allowed, 1 = highest
    share: float = 0.5             # 0: value = data left; 1: value = share of its data left

    @staticmethod
    def tuned() -> "PlannerParams":
        return PlannerParams(**json.loads(TUNED.read_text())["params"]) if TUNED.exists() else PlannerParams()


def scores(w, P: PlannerParams):
    """Value of every sensor for every drone, (E, D, S); 0 = nothing to gain."""
    t = (w.slot * w.dt)[:, None]
    alive = w.smask & (w.left > 1.0) & (w.w1 > t)
    awake = alive & (w.w0 <= t)
    data = np.where(w.smask, w.left, 0)
    size = P.share * data / np.maximum(w.data, 1) + (1 - P.share) * data / np.maximum(w.data.max(1), 1)[:, None]
    d = np.linalg.norm(w.sen[:, None, :, :2] - w.pos[:, :, None, :2], axis=-1)
    time = np.maximum(w.w1 - np.maximum(t, w.w0), 0)[:, None]
    easy = w.r_best.transpose(0, 2, 1) * time >= w.left[:, None]
    val = size[:, None] / (1 + d / P.reach) * np.where(easy, P.easy, 1.0)
    return val * np.where(awake, 1.0, P.waiting)[:, None] * alive[:, None] * w.dmask[..., None]


def assign(val):
    """Targets (E, D), chosen drone by drone without repeats; -1 = none left."""
    E, D, S = val.shape
    val = val.copy()
    goal = np.full((E, D), -1)
    ar = np.arange(E)
    for k in range(D):
        j = val[:, k].argmax(1)
        ok = val[ar, k, j] > 0
        goal[:, k] = np.where(ok, j, -1)
        val[ar[ok], :, j[ok]] = 0
    return goal


def fly_to(w, goal, P: PlannerParams):
    """Velocity command that flies to the target sensors and circles them; home if no target."""
    ar = np.arange(w.E)[:, None]
    g = np.maximum(goal, 0)
    spot = w.sen[ar, g, :2] + w.sen_v[ar, g] * w.dt[:, None, None]
    spot = np.where((goal >= 0)[..., None], spot, w.home)
    to = spot - w.pos[..., :2]
    d = np.linalg.norm(to, axis=-1, keepdims=True)
    unit = to / np.maximum(d, 1e-6)
    cruise = ph.V_CRUISE
    speed = np.clip(d / (2 * w.dt[:, None, None]), cruise, max(P.speed, cruise))
    circle = np.stack([-unit[..., 1], unit[..., 0]], -1)
    v = np.where(d > P.orbit, unit * speed, circle * cruise)
    z = w.alt[:, None, 0] + P.height * (w.alt[:, None, 1] - w.alt[:, None, 0])
    vz = (z - w.pos[..., 2]) / w.dt[:, None]
    return np.concatenate([v, vz[..., None]], -1).astype(np.float32)


class Planner:
    name = "planner"

    def __init__(self, params: PlannerParams | None = None):
        self.p = params or PlannerParams.tuned()

    def __call__(self, w):
        return fly_to(w, assign(scores(w, self.p)), self.p)


class Straight:
    """Constant-speed straight line from start to home."""
    name = "straight"

    def __call__(self, w):
        v = (w.home - w.pos[..., :2]) / np.maximum(w.time_left(), w.dt)[:, None, None]
        return np.concatenate([v, np.zeros(v.shape[:2] + (1,))], -1).astype(np.float32)


def fly(w, policy, seeds, record=False):
    """Run complete missions. Returns the results and, if asked, a log of every slot."""
    w.reset(seeds)
    log = []
    for _ in range(w.M):
        _, _, info = w.step(policy(w))
        if record:
            log.append({"pos": w.pos.copy(), "sensors": w.sen.copy(), "energy": w.energy.copy(),
                        "left": w.left.copy(), **{k: v.copy() for k, v in info.items()}})
    return (w.results(), log) if record else w.results()


GRID = {"reach": (20, 1000), "easy": (.05, 1), "waiting": (.02, 1), "speed": (10.5, 20),
        "orbit": (5, 80), "height": (0, 1), "share": (0, 1)}


def tune(scenarios, seeds, n: int = 80, rounds: int = 3, seed: int = 0, workers: int = 4) -> dict:
    """Random search, then ``rounds`` of small changes around the best eight candidates."""
    from concurrent.futures import ProcessPoolExecutor
    rng = np.random.default_rng(seed)
    base = PlannerParams()
    cands = [base] + [PlannerParams(**{k: float(rng.uniform(*r)) for k, r in GRID.items()}
                                    | {"reach": float(np.exp(rng.uniform(np.log(20), np.log(1000))))})
                      for _ in range(n - 1)]
    tried, rel = [], []
    with ProcessPoolExecutor(workers) as ex:
        for r in range(rounds + 1):
            val = np.array(list(ex.map(_score, [(scenarios, seeds, c) for c in cands])))
            if r == 0:
                ref = val[0]
            tried += cands
            rel += np.log(val / ref).mean(1).tolist()         # every scenario counts the same
            top = [tried[i] for i in np.argsort(rel)[::-1][:8]]
            cands = []
            for i in range(n // 2):
                c = asdict(top[i % len(top)])
                for k, (a, b) in GRID.items():
                    if rng.random() < .6:
                        step = rng.normal() * .15 * .6 ** r
                        c[k] = c[k] * np.exp(3 * step) if k == "reach" else c[k] + step * (b - a)
                        c[k] = float(np.clip(c[k], a, b))
                cands.append(PlannerParams(**c))
    best = int(np.argmax(rel))
    return {"params": asdict(tried[best]), "gain_over_default": float(np.exp(rel[best]) - 1),
            "candidates": len(tried), "scenarios": len(scenarios)}


def _score(job):
    from .env import World
    sc, seeds, p = job
    return fly(World(sc), Planner(p), seeds)["bits_per_joule"]
