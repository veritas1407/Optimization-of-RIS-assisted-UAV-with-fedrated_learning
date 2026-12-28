"""PPO on random scenarios, starting from the planner.

Every iteration draws new scenarios. The planner flies each one first; its efficiency on that very
mission is the price of energy, so reward = (bits - price x energy) / planner's bits is positive
exactly when the policy beats the planner there. All drones share the reward; the critic sees all of
them during training, the policy only its own view.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import World
from .generate import split
from .planner import Planner, PlannerParams, fly
from .policy import Actor, Critic, Learned, rows

GAMMA, LAM, CLIP = 0.995, 0.95, 0.2


def rollout(w, pol, critic, seeds, price, ref_bits):
    """One batch of missions flown with exploration. Returns training rows."""
    w.reset(seeds)
    steps, R, V, live = [], [], [], []
    for _ in range(w.M):
        run = w.slot < w.slots
        cmd, o, sel, g, u = pol.act(w, sample=True)
        sel = sel & run[:, None]
        e, d = np.nonzero(sel)
        t = rows(o, sel)
        grp = torch.as_tensor(e)
        ga, ua = torch.as_tensor(g[sel]), torch.as_tensor(u[sel])
        with torch.no_grad():
            lp, _ = pol.actor.evaluate(t, ga, ua)
            v = critic(t, grp, w.E).numpy()
        val = np.zeros((w.E, w.D), np.float32)
        val[sel] = v
        # when the shield flies the drone home, the drone's own choice had no effect
        bits, energy, _ = w.step(cmd)
        own = torch.as_tensor(~w.overridden[sel])
        steps.append(dict(o=t, e=grp, d=torch.as_tensor(d), g=ga, u=ua, lp=lp, own=own))
        R.append((bits - price * energy) / ref_bits * 10 * run)
        V.append(val)
        live.append(sel)
    V, live = np.stack(V + [np.zeros_like(V[0])]), np.stack(live + [np.zeros_like(live[0])])
    adv = np.zeros_like(V)
    for i in range(w.M - 1, -1, -1):
        nxt = live[i + 1]
        delta = R[i][:, None] + GAMMA * V[i + 1] * nxt - V[i]
        adv[i] = (delta + GAMMA * LAM * nxt * adv[i + 1]) * live[i]
    for i, s in enumerate(steps):
        e, d = s["e"].numpy(), s["d"].numpy()
        s["adv"], s["ret"] = torch.as_tensor(adv[i][e, d]), torch.as_tensor((adv[i] + V[i])[e, d])
    return steps


def update(pol, critic, opt, steps, epochs=3, slots_per_batch=6, clip_grad=0.5, prox=None):
    adv = torch.cat([s["adv"][s["own"]] for s in steps])
    mean, std = adv.mean(), adv.std() + 1e-6
    params = [p for g in opt.param_groups for p in g["params"]]
    kls = []
    for _ in range(epochs):
        for idx in torch.randperm(len(steps)).split(slots_per_batch):
            B = [steps[i] for i in idx if len(steps[i]["g"])]
            if not B:
                continue
            o = {k: torch.cat([b["o"][k] for b in B]) for k in B[0]["o"]}
            n = int(max(int(b["e"].max()) for b in B)) + 1
            grp = torch.cat([b["e"] + i * n for i, b in enumerate(B)])
            c = lambda k: torch.cat([b[k] for b in B])                            # noqa: E731
            own = c("own").float()
            lp, ent = pol.actor.evaluate(o, c("g"), c("u"))
            ratio = (lp - c("lp")).clamp(-10, 10).exp()
            a = (c("adv") - mean) / std
            gain = torch.minimum(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a)
            m = own.sum().clamp(min=1)
            v = critic(o, grp, n * len(B))
            loss = -(gain * own).sum() / m - .003 * (ent * own).sum() / m \
                + .5 * torch.nn.functional.smooth_l1_loss(v, c("ret"))
            if prox is not None:
                loss = loss + prox()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip_grad)
            opt.step()
            kls.append(float((((ratio - 1) - ratio.log()) * own).sum() / m))
        if np.mean(kls[-3:]) > .03:
            break
    return float(np.mean(kls))


def gain_over(res, ref):
    """Mean improvement in bits per joule over the reference, every scenario counting the same."""
    return float(np.exp(np.mean(np.log(res["bits_per_joule"] / ref["bits_per_joule"]))) - 1)


def train(out, seed=0, iterations=150, batch=48, lr=5e-4, dim=64, minutes=None, kinds=None,
          start=None, log_every=10, val_n=60):
    torch.manual_seed(seed)
    rng = np.random.default_rng([5, seed])
    params = PlannerParams.tuned()
    planner = Planner(params)
    pol = start or Learned(Actor(dim), params)
    critic = Critic(dim)
    opt = torch.optim.Adam([{"params": pol.actor.parameters(), "lr": lr},
                            {"params": critic.parameters(), "lr": 2 * lr}], eps=1e-5)
    val = World(split("val", val_n, 5000))
    vs = np.arange(val_n)
    ref = fly(val, planner, vs)
    best, best_state, hist, t0 = gain_over(fly(val, pol, vs), ref), copy.deepcopy(pol.actor.state_dict()), [], time.time()
    hist.append({"iteration": 0, "val_gain": best})
    for it in range(1, iterations + 1):
        share = max(it / iterations, 0 if minutes is None else (time.time() - t0) / 60 / minutes)
        for g, b in zip(opt.param_groups, (lr, 2 * lr)):
            g["lr"] = b * max(1 - share, .1)
        w = World(split("train", batch, int(rng.integers(0, 900_000))))
        seeds = rng.integers(0, 2 ** 31, batch)
        r0 = fly(w, planner, seeds)
        bits0 = np.maximum(r0["delivered"] * w.data.sum(1), 1)
        steps = rollout(w, pol, critic, seeds, r0["bits_per_joule"], bits0)
        flown = gain_over(w.results(), r0)
        kl = update(pol, critic, opt, steps)
        last = it == iterations or share >= 1
        rec = {"iteration": it, "train_gain": flown, "kl": kl, "minutes": (time.time() - t0) / 60}
        if it % log_every == 0 or last:
            rec["val_gain"] = gain_over(fly(val, pol, vs), ref)
            if rec["val_gain"] > best:
                best, best_state = rec["val_gain"], copy.deepcopy(pol.actor.state_dict())
            print(json.dumps({k: round(v, 4) for k, v in rec.items()}), flush=True)
        hist.append(rec)
        if last:
            break
    pol.actor.load_state_dict(best_state)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pol.save(out)
    out.with_suffix(".json").write_text(json.dumps({"seed": seed, "best_val_gain": best, "batch": batch,
                                                    "history": hist}, indent=0))
    return pol, best
