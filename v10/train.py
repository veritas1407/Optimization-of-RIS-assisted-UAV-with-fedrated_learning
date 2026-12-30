"""Learning from what-if flights.

Fly a mission. Rewind it to one moment, let ONE drone do something else for a few slots, and fly
the rest again with the same fading. The difference in the result is what that change was worth.
Thousands of such differences, collected on random scenarios, are the training data; the network
learns to predict them. A second round repeats this around the policy learned in the first.

The result of a flight is (bits - price x energy) / bits of the original flight, in percent, where
the price of energy is the original flight's bits per joule: positive exactly when the changed
flight is the more efficient one.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .env import World
from .generate import SIZES, random_scenario, split
from .planner import HOLD, STYLES, Planner, fly
from .policy import Advantage, Learned, observe

PAD = {"sen": 60, "dro": 6, "pan": 4, "obs": 6}
CLIP = 15.0                        # percent; larger differences are cut off


def finish(w, pol):
    while w.slot < w.M:
        w.step(pol(w))
    return w.bits.sum(1), w.energy.sum(1)


def what_if(scenarios, seeds, pol, rng, passes=12):
    """Labels from ``passes`` changed flights of every mission around policy ``pol``.

    ``scenarios`` may be a ready World instead of a list."""
    w = scenarios if isinstance(scenarios, World) else World(scenarios)
    w.reset(seeds)
    ar, snaps = np.arange(w.E), []
    while w.slot < w.M:
        snap = w.snapshot()
        act = pol(w)
        snaps.append((snap, pol.state()))
        w.step(act)
    b0, e0 = w.bits.sum(1), w.energy.sum(1)
    price = b0 / e0
    out = []
    for t in rng.permutation(w.M)[:passes]:
        snap, st = snaps[t]
        w.restore(snap)
        pol.set_state(snaps[t - 1][1]) if t else pol.start(w)
        val, goal, free = pol.plan(w)
        can = free & w.dmask & ~w.landed & ~w.overridden & (w.slot < w.slots)[:, None]
        k = np.where(can, rng.random(can.shape), -1).argmax(1)
        v = val[ar, k].copy()
        e, q = np.nonzero(~free & (pol.goal >= 0))
        v[e, pol.goal[e, q]] = 0                                # bound to another drone
        order = np.argsort(-v, 1)
        near = rng.integers(0, 6, w.E) if w.S >= 6 else np.zeros(w.E, int)
        g = np.where(rng.random(w.E) < .75, order[ar, near], np.where(v > 0, rng.random(v.shape), -1).argmax(1))
        m = np.where(rng.random(w.E) < .4, 0, rng.integers(1, HOLD + 1, w.E))
        base = goal[ar, k]
        g = np.where((m > 0) & (m < HOLD) & (rng.random(w.E) < .5) & (base >= 0), base, g)   # same target, other way
        ok = can[ar, k] & ((v[ar, g] > 0) | (m == HOLD)) & ~((g == base) & (m == 0)) & (b0 > 0)
        i = np.flatnonzero(ok)
        if not len(i):
            continue
        o = observe(w, val, goal, ~free)
        o = {x: y[i, k[i]] for x, y in o.items()}
        pol.change(i, k[i], g[i], m[i])
        net, pol.net = pol.net, None                          # no second change in the same slot
        act = pol(w)
        pol.net = net
        w.step(act)
        b, en = finish(w, pol)
        y = 100 * ((b - price * en) / np.maximum(b0, 1))[i]
        out.append(pack(o) | {"base": base[i], "goal": g[i], "style": m[i], "y": y.astype(np.float32)})
    return {x: np.concatenate([p[x] for p in out]) for x in out[0]}


def pack(o):
    """Pad every set to a fixed size and store in half precision."""
    r = {}
    for k, v in o.items():
        n = PAD.get(k[:3])
        if n is not None:
            v = v[:, :n]
            v = np.concatenate([v, np.zeros((len(v), n - v.shape[1]) + v.shape[2:], v.dtype)], 1)
        r[k] = v if v.dtype == bool else v.astype(np.float16)
    return r


def _collect(a):
    seed, minutes, path, passes, kw = a
    torch.set_num_threads(1)
    rng = np.random.default_rng([11, seed])
    pol = Learned.load(path) if path else Learned()
    parts, t0 = [], time.time()
    while time.time() - t0 < minutes * 60:
        start = int(rng.integers(0, 900_000))
        pool = kw["pool"](rng) if "pool" in kw else [random_scenario(start + i, sizes=SIZES) for i in range(128)]
        order = np.argsort([s.n_slots * 1000 + s.n_sensors for s in pool])
        for c in range(0, len(pool), 32):
            if time.time() - t0 >= minutes * 60:
                break
            parts.append(what_if([pool[i] for i in order[c:c + 32]], rng.integers(0, 2 ** 31, len(order[c:c + 32])),
                                 pol, rng, passes))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def collect(minutes, policy=None, seed=0, workers=4, passes=12, **kw):
    """What-if data collected for ``minutes`` on every worker."""
    with ProcessPoolExecutor(workers) as ex:
        R = list(ex.map(_collect, [(seed * 1000 + i, minutes, policy, passes, kw) for i in range(workers)]))
    return {k: np.concatenate([r[k] for r in R]) for k in R[0]}


def batch(data, idx):
    f = lambda v: torch.as_tensor(v[idx].astype(np.float32) if v.dtype == np.float16 else v[idx])  # noqa: E731
    o = {k: f(v) for k, v in data.items() if k not in ("base", "goal", "style", "y")}
    ns = int(torch.nonzero(o["sen_m"].any(0)).max()) + 1
    o["sen"], o["sen_m"] = o["sen"][:, :ns], o["sen_m"][:, :ns]
    base = f(data["base"])
    base = torch.where(base < ns, base, -1)
    return o, base, f(data["goal"]), f(data["style"]), f(data["y"]).clamp(-CLIP, CLIP)


def predict(net, o, base, goal, style):
    q, hold = net(o, base)
    s = style.clamp(max=len(STYLES) - 1)
    g = goal.clamp(max=q.shape[1] - 1)
    return torch.where(style == HOLD, hold, q[torch.arange(len(g)), g, s])


def fit(net, data, steps=None, epochs=5, lr=3e-3, size=512, rng=None, idx=None, on_grad=None, opt=None):
    """Regression on the labels. Returns the mean squared error of the last tenth."""
    rng = rng or np.random.default_rng(0)
    idx = np.arange(len(data["y"])) if idx is None else idx
    steps = steps or max(1, int(epochs * len(idx) / size))
    opt = opt or torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=.1)
    err = []
    net.train()
    for _ in range(steps):
        o, base, g, m, y = batch(data, np.sort(rng.choice(idx, min(size, len(idx)), replace=False)))
        loss = ((predict(net, o, base, g, m) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        if on_grad:
            on_grad(net)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        err.append(float(loss.detach()))
    net.eval()
    return float(np.mean(err[-max(1, steps // 10):]))


@torch.no_grad()
def explained(net, data, idx, size=2048):
    """Share of the labels' variance the network predicts on rows it has not seen."""
    p, t = [], []
    for c in range(0, len(idx), size):
        o, base, g, m, y = batch(data, idx[c:c + size])
        p.append(predict(net, o, base, g, m))
        t.append(y)
    p, t = torch.cat(p), torch.cat(t)
    return float(1 - ((p - t) ** 2).mean() / t.var())


def gain_over(res, ref):
    """Mean improvement in bits per joule over the reference, every scenario counting the same."""
    return float(np.exp(np.mean(np.log(res["bits_per_joule"] / ref["bits_per_joule"]))) - 1)


def choose_margin(net, params=None, n=100, start=5000, margins=(.1, .2, .4, .7, 1.0, 1.5)):
    """Smallest predicted gain worth acting on, chosen on validation scenarios."""
    sc = split("val", n, start)
    w = World(sc)
    ref = fly(w, Planner(params), np.arange(n))
    g = {m: gain_over(fly(w, Learned(net, params, m), np.arange(n)), ref) for m in margins}
    best = max(g, key=g.get)
    return best, g


def load(files):
    """What-if data from one or more files, the first file last (its end is the held-out part)."""
    D = [dict(np.load(f)) for f in files][::-1]
    return {k: np.concatenate([d[k] for d in D]) for k in D[0]}


def fit_seed(files, out, seed=0, epochs=5, dim=64):
    """Train one network on collected data and save it as a policy."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data = load(files)
    n = len(data["y"])
    cut = int(.95 * n)                                        # the last 5 % are other scenarios
    net = Advantage(dim)
    t0 = time.time()
    mse = fit(net, data, epochs=epochs, rng=np.random.default_rng([3, seed]), idx=np.arange(cut))
    r2 = explained(net, data, np.arange(cut, n))
    margin, tried = choose_margin(net)
    Learned(net, margin=margin).save(out)
    info = {"seed": seed, "labels": cut, "epochs": epochs, "train_mse": mse, "explained_variance": r2,
            "margin": margin, "validation_gain": tried, "minutes": (time.time() - t0) / 60}
    Path(out).with_suffix(".json").write_text(json.dumps(info, indent=1))
    return info


def train(folder, minutes=12.0, seeds=1, epochs=5, workers=4):
    """Collect what-if flights, then train ``seeds`` networks on them."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    d = collect(minutes, seed=1, workers=workers, passes=16)
    np.savez(folder / "whatif.npz", **d)
    print(f"{len(d['y'])} labels", flush=True)
    with ProcessPoolExecutor(min(workers, seeds)) as ex:
        jobs = [ex.submit(fit_seed, [folder / "whatif.npz"], folder / f"seed{s}.pt", s, epochs) for s in range(seeds)]
        for j in jobs:
            print(j.result(), flush=True)
