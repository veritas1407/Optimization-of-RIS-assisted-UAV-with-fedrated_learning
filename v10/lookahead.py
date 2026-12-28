"""Look before you leap: check a few changes of plan in simulation before flying one.

Every ``every`` slots the team simulates the rest of the mission: once as planned and once for each
of ``options`` proposed changes. It adopts the best change if that is forecast to gain at least
``margin`` percent. The forecast knows what the planner knows (map, data left, wake-up times, wind)
and uses the average link quality; the real fading of the future stays hidden from it.

Proposals come from simple rules (``net=None``) or from the trained network, which has learned which
changes tend to pay.
"""
from __future__ import annotations

import numpy as np
import torch

from .planner import HOLD, STYLES
from .policy import Learned, observe, rows


class LookAhead(Learned):
    name = "look-ahead"

    def __init__(self, net=None, params=None, options=8, every=3, margin=0.3, seed=0):
        super().__init__(None, params, margin)
        self.guide, self.options, self.every, self.seed = net, options, every, seed

    @staticmethod
    def load(path, **kw) -> "LookAhead":
        p = Learned.load(path)
        return LookAhead(p.net, p.p, **kw)

    def rules(self, w, val, goal, free, can):
        """Random free drone, one of its six best targets, random way of flying."""
        E, n, ar = w.E, self.options, np.arange(w.E)
        out = []
        for i in range(n):
            r = np.stack([np.random.default_rng([self.seed, w.slot, i, int(1e6 * w.data[e, 0] % 1e9)]).random(4)
                          for e in range(E)])
            k = np.where(can, (np.arange(w.D) / w.D + r[:, :1]) % 1, -1).argmax(1)
            v = val[ar, k]
            m = np.where(r[:, 1] < .4, 0, 1 + (r[:, 2] * HOLD).astype(int))
            rank = np.minimum((r[:, 3] * 6).astype(int), w.S - 1)
            g = np.argsort(-v, 1, kind="stable")[ar, rank]
            ok = can[ar, k] & ((v[ar, g] > 0) | (m == HOLD)) & ~((g == goal[ar, k]) & (m == 0))
            out.append((ok, k, g, m))
        return out

    @torch.no_grad()
    def learned(self, w, val, goal, free, can):
        """The changes the network expects most from, at most two ways of flying per target."""
        o = rows(observe(w, val, goal, ~free), can)
        q, hold = self.guide(o, torch.as_tensor(goal[can]))
        q = q.masked_fill(~o["sen_m"][..., None], -1e9)
        e, k = np.nonzero(can)
        q[torch.arange(len(e)), torch.as_tensor(np.maximum(goal[can], 0)), 0] = -1e9        # the plan itself
        top, way = q.topk(2, -1)
        F = np.full((w.E, w.D, w.S * 2 + 1), -1e9, np.float32)
        W = np.zeros((w.E, w.D, w.S * 2 + 1), int)
        F[e, k, :-1], W[e, k, :-1] = top.reshape(len(e), -1).numpy(), way.reshape(len(e), -1).numpy()
        F[e, k, -1], W[..., -1] = hold.numpy(), HOLD
        flat, ways, ar = F.reshape(w.E, -1), W.reshape(w.E, -1), np.arange(w.E)
        order = np.argsort(-flat, 1, kind="stable")[:, :self.options]
        return [(flat[ar, j] > -1e8, j // F.shape[2], np.minimum(j % F.shape[2] // 2, w.S - 1), ways[ar, j])
                for j in order.T]

    def imagine(self, w):
        while w.slot < w.M:
            _, goal, _ = self.plan(w)
            w.step(self.command(w, goal))
        return w.bits.sum(1), w.energy.sum(1)

    def __call__(self, w):
        val, goal, free = self.plan(w)
        can = free & w.dmask & ~w.landed & ~w.overridden & (w.slot < w.slots)[:, None]
        if w.slot % self.every == 0 and can.any():
            props = (self.rules if self.guide is None else self.learned)(w, val, goal, free, can)
            snap, st = w.snapshot(), self.state()
            w.imagined = True
            b0, e0 = self.imagine(w)
            price = b0 / np.maximum(e0, 1e-9)
            best, choice = np.full(w.E, self.margin), np.full(w.E, -1)
            for n, (ok, k, g, m) in enumerate(props):
                i = np.flatnonzero(ok)
                if not len(i):
                    continue
                w.restore(snap)
                self.set_state(st)
                self.change(i, k[i], np.where(m[i] == HOLD, -1, g[i]), m[i])
                b, en = self.imagine(w)
                gain = np.where(ok, 100 * (b - price * en) / np.maximum(b0, 1), -1e9)
                choice = np.where(gain > best, n, choice)
                best = np.maximum(best, gain)
            w.restore(snap)
            self.set_state(st)
            w.imagined = False
            for n, (_, k, g, m) in enumerate(props):
                i = np.flatnonzero(choice == n)
                self.change(i, k[i], np.where(m[i] == HOLD, -1, g[i]), m[i])
            val, goal, free = self.plan(w)
        return self.command(w, goal)
