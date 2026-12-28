"""Federated learning between areas that differ in layout and in the number of drones.

Every area makes its own what-if flights and keeps them. Only network weights travel. Because the
network accepts any number of drones, sensors and panels, one model serves all areas.

Ways of training, all with the same labels and the same number of local steps:
  alone      every area only on its own data, stopped where it does best on a tenth it sets aside
  ideal      FedAvg, every area in every round
  realistic  half of the areas are asked per round; an update is lost with 20 % probability and
             late with 20 %: it then arrives in the next round at half weight
  private    ideal + every update clipped and Gaussian noise added to the sum
  pooled     all data in one place: the upper bound that federated learning tries to reach
"""
from __future__ import annotations

import copy
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .env import World
from .generate import SIZES, TEST, random_scenario
from .planner import Planner, fly
from .policy import Advantage, Learned
from .train import batch, collect, explained, gain_over, predict

AREAS = [("open", 1), ("courtyard", 2), ("streets", 3), ("campus", 4), ("towers", 5), ("open", 6), ("streets", 2),
         ("campus", 3)]


def area_scenarios(i, start, n):
    kind, drones = AREAS[i]
    return [random_scenario(start + 10_000 * i + j, kind, SIZES | {"drones": (drones, drones)}) for j in range(n)]


class AreaPool:
    """Training scenarios of one area (can be sent to worker processes)."""

    def __init__(self, i):
        self.i = i

    def __call__(self, rng):
        return area_scenarios(self.i, 100_000 + int(rng.integers(0, 90)) * 100_000, 64)


def local_steps(net, data, idx, steps, lr, rng, size=256):
    """What an area does between two exchanges."""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    net.train()
    for _ in range(steps):
        o, base, g, m, y = batch(data, np.sort(rng.choice(idx, min(size, len(idx)), replace=False)))
        loss = ((predict(net, o, base, g, m) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    net.eval()
    return net


def flat(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach().clone()


def epsilon(noise, rounds, delta=1e-5):
    """Privacy loss of ``rounds`` Gaussian releases with every area taking part (Renyi accounting).

    ``noise`` is the standard deviation divided by the clipping norm; the unit protected is a whole
    area's data."""
    if noise == 0:
        return math.inf
    return min(rounds * a / (2 * noise ** 2) + math.log(1 / delta) / (a - 1) for a in np.arange(1.05, 200, .05))


def federated(datasets, train_idx, how, rounds, steps, lr, seed, noise=0.0, clip=1.0):
    """Returns the final model and how many updates arrived on time, late, or never."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([8, seed])
    net, n = Advantage(), len(datasets)
    late, count = [], {"on time": 0, "late": 0, "lost": 0}
    for r in range(rounds):
        w0 = flat(net)
        now = np.arange(n) if how != "realistic" else rng.choice(n, n // 2, replace=False)
        arrive, late = late, []
        rate = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * r / rounds)))
        for i in now:
            d = flat(local_steps(copy.deepcopy(net), datasets[i], train_idx[i], steps, rate, rng)) - w0
            luck = rng.random() if how == "realistic" else 1.0
            if luck < .2:
                count["lost"] += 1
            elif luck < .4:
                count["late"] += 1
                late.append((d, .5))
            else:
                count["on time"] += 1
                arrive.append((d, 1.0))
        if not arrive:
            continue
        if noise > 0:
            total = sum(d * min(1.0, clip / float(d.norm())) for d, _ in arrive)
            step = (total + noise * clip * torch.randn_like(total)) / len(arrive)
        else:
            step = sum(d * a for d, a in arrive) / sum(a for _, a in arrive)
        torch.nn.utils.vector_to_parameters(w0 + step, net.parameters())
    return net, count


def single(data, idx, rounds, steps, lr, seed, stop_early=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng([9, seed])
    net = Advantage()
    aside = np.sort(idx)[-len(idx) // 10:] if stop_early else None       # the newest flights
    use = np.setdiff1d(idx, aside) if stop_early else idx
    best, keep = -np.inf, None
    for r in range(rounds):
        rate = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * r / rounds)))
        local_steps(net, data, use, steps, rate, rng)
        if stop_early:
            now = explained(net, data, aside)
            if now > best:
                best, keep = now, copy.deepcopy(net)
    return keep or net


def _run(a):
    how, seed, folder, per_area, rounds, steps, lr, noise, clip, missions, margin = a
    torch.set_num_threads(1)
    D = [dict(np.load(Path(folder) / f"area{i}.npz")) for i in range(len(AREAS))]
    test = [np.arange(len(d["y"]) - min(3000, len(d["y"]) // 4), len(d["y"])) for d in D]
    rng = np.random.default_rng([10, seed])
    train = [rng.choice(t[0], min(per_area, t[0]), replace=False) for t in test]
    count = None
    if how == "alone":
        nets = [single(d, i, rounds, steps, lr, seed, stop_early=True) for d, i in zip(D, train)]
    elif how == "pooled":
        off = np.cumsum([0] + [len(d["y"]) for d in D])
        both = {k: np.concatenate([d[k] for d in D]) for k in D[0]}
        nets = [single(both, np.concatenate([i + o for i, o in zip(train, off)]), rounds, steps * len(D), lr, seed)] * len(D)
    else:
        net, count = federated(D, train, how, rounds, steps, lr, seed, noise, clip)
        nets = [net] * len(D)
    r2 = [explained(n, d, t) for n, d, t in zip(nets, D, test)]
    gain = []
    for i, n in enumerate(nets):
        w = World(area_scenarios(i, TEST + 5_000_000, missions))
        s = np.arange(missions)
        gain.append(gain_over(fly(w, Learned(n, margin=margin), s), fly(w, Planner(), s)))
    return {"how": how, "seed": seed, "noise": noise, "per_area": per_area, "rounds": rounds, "explained": r2, "gain": gain,
            "updates": count, "epsilon": epsilon(noise, rounds) if noise else None}


def collect_areas(folder, minutes, workers=4, seed=0):
    Path(folder).mkdir(parents=True, exist_ok=True)
    for i in range(len(AREAS)):
        d = collect(minutes, seed=5000 + 100 * seed + i, workers=workers, passes=16, pool=AreaPool(i))
        np.savez(Path(folder) / f"area{i}.npz", **d)
        print(AREAS[i], len(d["y"]), "labels", flush=True)


def compare(folder, out, seeds=3, per_area=12000, rounds=30, steps=8, lr=1.5e-3, missions=40, margin=0.4, clip=1.0,
            noises=(0.1, 0.5), workers=4,
            ways=("alone", "ideal", "realistic", "pooled", "private")):
    kinds = [(h, 0) for h in ways if h != "private"] + [("private", z) for z in noises if "private" in ways]
    jobs = [(h, s, folder, per_area, rounds, steps, lr, z, clip, missions, margin) for s in range(seeds) for h, z in kinds]
    with ProcessPoolExecutor(workers) as ex, open(out, "w") as f:
        for r in ex.map(_run, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["how"], r["seed"], r["noise"], f"explained {np.mean(r['explained']):.3f} gain {np.mean(r['gain']):+.2%}",
                  flush=True)
