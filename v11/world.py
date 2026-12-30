"""The mission simulator with v10's loopholes closed. Everything not mentioned here is v10/env.py.

What changed (measured in docs/audit_v10.md):
  * radio: reflections, corners and roofs instead of a statistical city loss on top of real buildings
    (v11/radio.py), or ray-traced maps (v11/atlas.py). Drones always PLAN with the fast model;
    with ``truth`` maps the bits they actually receive come from the ray tracer;
  * fading averages out within a slot, as it does at flying speed; nobody profits from lucky slots;
  * panel and direct signal add in power: aiming a panel needs the drone's position, not the phase
    of a channel nobody measured;
  * moves: every drone always keeps a full-braking path that is clear of buildings, no-fly zones and
    the braking paths of all others. A new move is allowed only if it ends in such a path again, so
    a safe option always exists. The acceleration limit holds in evasive moves, too;
  * drones with nothing left to do land; take-off and landing cost energy;
  * storage boxes and wired receivers compete with the drones for each sensor on equal terms.
"""
from __future__ import annotations

import copy
import math

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from scipy.special import exp1

from v10 import physics as ph
from v10.env import GRID, MOVES, PANEL_MIN_GAIN, World as World10, _dijkstra, _rect, in_rects
from v10.scenario import CLEARANCE, MATERIALS, SensorGroup

from . import radio
from .atlas import CELL, STRAIGHT

BOX_DBM = 23.0                       # transmit power of a storage box
BOX_WORTH = 0.5                      # a bit in a box still has to be fetched
FLOOR = 2.0                          # metres per cell of the height map
KEEP = 3.0                           # metres kept from walls, as in v10
STEP = 5.0                           # metres between checks along a path
K_CLEAR = 10 ** 0.5                  # Rician factor of a clear path


def mean_fade(k):
    """exp(E ln |h|^2): the constant gain with (nearly) the same average rate as Rician fading."""
    return math.exp(math.log(k / (k + 1)) + float(exp1(k))) if k > 0 else math.exp(-0.5772156649)


FADE_CLEAR, FADE_BLOCKED = mean_fade(K_CLEAR), mean_fade(0.0)


def floor_map(s, area):
    """Lowest height a drone may have in each cell; inf where it may not fly at all."""
    n = [int(math.ceil(a / FLOOR)) for a in area]
    c = np.stack(np.meshgrid(*[(np.arange(k) + .5) * FLOOR for k in n], indexing="ij"), -1)
    out = np.zeros(n)
    m = KEEP + FLOOR * math.sqrt(.5)
    for b, h in [(b, b.h + CLEARANCE) for b in s.buildings] + [(z, np.inf) for z in s.no_fly]:
        r = _rect(b)
        reach = math.hypot(r[2], r[3]) + m
        i0, i1 = (np.clip([(r[0] - reach) / FLOOR, (r[0] + reach) / FLOOR + 1], 0, n[0])).astype(int)
        j0, j1 = (np.clip([(r[1] - reach) / FLOOR, (r[1] + reach) / FLOOR + 1], 0, n[1])).astype(int)
        dx, dy = c[i0:i1, j0:j1, 0] - r[0], c[i0:i1, j0:j1, 1] - r[1]
        hit = (np.abs(r[4] * dx + r[5] * dy) < r[2] + m) & (np.abs(-r[5] * dx + r[4] * dy) < r[3] + m)
        out[i0:i1, j0:j1] = np.where(hit, np.maximum(out[i0:i1, j0:j1], h), out[i0:i1, j0:j1])
    return out


@njit(cache=True)
def _power(vx, vy, climb):
    v2 = vx * vx + vy * vy
    v02 = ph.V0 * ph.V0
    ind = math.sqrt(max(math.sqrt(1 + v2 * v2 / (4 * v02 * v02)) - v2 / (2 * v02), 0.0))
    return (ph.P_BLADE * (1 + 3 * v2 / ph.U_TIP ** 2) + ph.P_INDUCED * ind
            + 0.5 * ph.DRAG * ph.RHO * ph.SOLIDITY * ph.DISC * v2 ** 1.5 + ph.WEIGHT * max(climb, 0.0))


@njit(cache=True)
def _path(p, v0, v1, vz, hard, a, dt, h, n, m, out):
    """Positions at 0, h, ..., m h: one slot from v0 to v1 (``hard``: brake at once), then braking."""
    for j in range(m + 1):
        t = j * h
        if hard:
            u, q = math.sqrt(v0[0] ** 2 + v0[1] ** 2), min(t, dt)
            tb = min(t, u / a)
            f = (tb - 0.5 * a * tb * tb / max(u, 1e-9)) if u > 0 else 0.0
            out[j, 0], out[j, 1] = p[0] + v0[0] * f, p[1] + v0[1] * f
            out[j, 2] = p[2] + vz * q
        else:
            q = min(t, dt)
            x = p[0] + v0[0] * q + (v1[0] - v0[0]) * q * q / (2 * dt)
            y = p[1] + v0[1] * q + (v1[1] - v0[1]) * q * q / (2 * dt)
            if t > dt:
                u = math.sqrt(v1[0] ** 2 + v1[1] ** 2)
                tb = min(t - dt, u / a)
                f = (tb - 0.5 * a * tb * tb / max(u, 1e-9)) if u > 0 else 0.0
                x, y = x + v1[0] * f, y + v1[1] * f
            out[j, 0], out[j, 1], out[j, 2] = x, y, p[2] + vz * q


@njit(cache=True)
def _rise(path, z0, floor, area, n, m, h, dt):
    """Climb rate that clears everything below the path; inf if it cannot be flown."""
    need = -np.inf
    for j in range(1, m + 1):
        x, y = path[j, 0], path[j, 1]
        if x < 0 or y < 0 or x > area[0] or y > area[1]:
            return np.inf
        f = floor[min(int(x / FLOOR), floor.shape[0] - 1), min(int(y / FLOOR), floor.shape[1] - 1)]
        if f > 0:
            need = max(need, (f - z0) / min(j * h, dt))
    return need


@njit(cache=True)
def _apart(A, B, gap, m):
    """Do two flights sampled at the same times always keep ``gap`` metres?"""
    g2 = gap * gap
    x0, y0, z0 = A[0, 0] - B[0, 0], A[0, 1] - B[0, 1], A[0, 2] - B[0, 2]
    for j in range(1, m + 1):
        x1, y1, z1 = A[j, 0] - B[j, 0], A[j, 1] - B[j, 1], A[j, 2] - B[j, 2]
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        s = dx * dx + dy * dy + dz * dz
        t = min(max(-(x0 * dx + y0 * dy + z0 * dz) / s, 0.0), 1.0) if s > 1e-12 else 0.0
        if (x0 + t * dx) ** 2 + (y0 + t * dy) ** 2 + (z0 + t * dz) ** 2 < g2:
            return False
        x0, y0, z0 = x1, y1, z1
    return True


@njit(cache=True)
def _fly(pos, vel, cmd, fly, floor, area, alt, dt, a_max, climb, v_max, sep, wind, moves, end, new, mid, energy, evasive):
    E, D = pos.shape[0], pos.shape[1]
    for e in range(E):
        T, a = dt[e], a_max[e]
        n = max(4, int(math.ceil(T * v_max[e] / STEP)))
        n += n % 2
        h = T / n
        m = n + int(math.ceil(v_max[e] / a / h)) + 1
        plan = np.zeros((D, m + 1, 3))
        for k in range(D):                                       # until it has a new plan: full braking
            if fly[e, k]:
                _path(pos[e, k], vel[e, k], vel[e, k], 0.0, True, a, T, h, n, m, plan[k])
        path = np.zeros((m + 1, 3))
        for k in range(D):
            if not fly[e, k]:
                end[e, k], new[e, k], mid[e, k] = pos[e, k], 0.0, pos[e, k]
                continue
            p, v0 = pos[e, k], vel[e, k]
            u = math.sqrt(cmd[e, k, 0] ** 2 + cmd[e, k, 1] ** 2)
            f = min(1.0, v_max[e] / max(u, 1e-6))
            wx, wy = cmd[e, k, 0] * f, cmd[e, k, 1] * f
            lo, hi = max((alt[e, 0] - p[2]) / T, -climb[e]), min((alt[e, 1] - p[2]) / T, climb[e])
            vz0 = min(max(cmd[e, k, 2], lo), hi)
            pick, v1, vz, hard = -1, np.zeros(2), 0.0, False
            for c in range(len(moves) + 2):
                if c < len(moves):
                    tx = moves[c, 0] * wx - moves[c, 1] * wy
                    ty = moves[c, 1] * wx + moves[c, 0] * wy
                    dx, dy = tx - v0[0], ty - v0[1]
                    q = min(1.0, a * T / max(math.sqrt(dx * dx + dy * dy), 1e-9))
                    v1[0], v1[1] = v0[0] + q * dx, v0[1] + q * dy
                    hard, vz = False, vz0 if moves[c, 2] == 0 else (hi if moves[c, 2] > 0 else lo)
                else:                                            # brake: with, then without climbing
                    hard, vz = True, vz0 if c == len(moves) else 0.0
                    w = math.sqrt(v0[0] ** 2 + v0[1] ** 2)
                    q = max(0.0, 1 - a * T / max(w, 1e-9))
                    v1[0], v1[1] = v0[0] * q, v0[1] * q
                _path(p, v0, v1, 0.0, hard, a, T, h, n, m, path)
                if c <= len(moves):
                    need = _rise(path, p[2], floor[e], area[e], n, m, h, T)
                    if need > hi + 1e-6:
                        if c == 0 and need < np.inf:
                            vz0 = hi                             # a roof ahead: climb meanwhile
                        continue
                    vz = max(vz, need)
                for j in range(m + 1):
                    path[j, 2] = p[2] + vz * min(j * h, T)
                ok = True
                for o in range(D):
                    if o != k and fly[e, o] and not _apart(path, plan[o], sep[e], m):
                        ok = False
                        break
                if ok or c == len(moves) + 1:
                    pick = c
                    break
            plan[k] = path
            end[e, k], mid[e, k] = path[n], path[n // 2]
            new[e, k, 0], new[e, k, 1], new[e, k, 2] = v1[0], v1[1], vz
            evasive[e, k] = pick > 0
            tot = 0.0
            w0 = math.sqrt(v0[0] ** 2 + v0[1] ** 2)
            for j in range(n + 1):
                t = j * h
                if hard:
                    q = max(0.0, 1 - a * t / max(w0, 1e-9))
                    vx, vy = v0[0] * q, v0[1] * q
                else:
                    vx, vy = v0[0] + (v1[0] - v0[0]) * t / T, v0[1] + (v1[1] - v0[1]) * t / T
                tot += (1 if j in (0, n) else (4 if j % 2 else 2)) * _power(vx - wind[e, 0], vy - wind[e, 1], vz)
            energy[e, k] = tot * h / 3


WAY = 3                              # height-map cells per cell of the way-home maps
_ways = {}                           # finished maps, because studies fly the same place many times


def ways_home(floor, top, pads):
    """Shortest distance to every pad around everything too high to fly over: (pads, nx, ny)."""
    n = [k // WAY for k in floor.shape]
    f = floor[:n[0] * WAY, :n[1] * WAY]
    wall = (f > top).reshape(n[0], WAY, n[1], WAY).any((1, 3))
    key = hash((wall.tobytes(), pads.tobytes()))
    if key not in _ways:
        if len(_ways) > 500:
            _ways.clear()
        out = np.zeros((len(pads), *n))
        c = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1)
        for i, p in enumerate(pads):                              # start at the free cell nearest to the pad
            d = np.where(wall, np.inf, ((c + .5 - np.asarray(p) / (WAY * FLOOR)) ** 2).sum(-1))
            j = np.unravel_index(d.argmin(), d.shape)
            out[i] = _dijkstra(wall, int(j[0]), int(j[1])) * WAY * FLOOR / GRID
        _ways[key] = out
    return _ways[key]


@njit(cache=True)
def _line(floor, top, x, y, u, v):
    """(free of anything above ``top``, highest floor) on the straight line from (x, y) to (u, v)."""
    a, b, a1, b1 = int(x / FLOOR), int(y / FLOOR), int(u / FLOOR), int(v / FLOOR)
    dx, dy = u - x, v - y
    sa, sb = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    ta = ((a + (dx > 0)) * FLOOR - x) / dx if dx != 0 else np.inf           # when it enters the next cell
    tb = ((b + (dy > 0)) * FLOOR - y) / dy if dy != 0 else np.inf
    da, db = (FLOOR / abs(dx) if dx != 0 else np.inf), (FLOOR / abs(dy) if dy != 0 else np.inf)
    high = 0.0
    for _ in range(abs(a1 - a) + abs(b1 - b) + 1):
        f = floor[min(max(a, 0), floor.shape[0] - 1), min(max(b, 0), floor.shape[1] - 1)]
        if f > top:
            return False, high
        high = max(high, f)
        if ta < tb:
            a, ta = a + sa, ta + da
        else:
            b, tb = b + sb, tb + db
    return True, high


@njit(cache=True)
def _around(pos, home, pad, floor, top, field, size, use, d, unit, far, high):
    """Way home for every drone: length, direction, distance to the next turn, height needed on it."""
    c = WAY * FLOOR
    for e in range(len(pos)):
        for k in range(pos.shape[1]):
            if not use[e, k]:
                continue
            x, y = pos[e, k, 0], pos[e, k, 1]
            ok, h = _line(floor[e], top[e], x, y, home[e, k, 0], home[e, k, 1])
            high[e, k] = h
            if ok or size[e, 0] == 0:
                continue
            nx, ny, f = size[e, 0], size[e, 1], field[e, pad[e, k]]
            i, j = min(int(x / c), nx - 1), min(int(y / c), ny - 1)
            if not np.isfinite(f[i, j]):                         # at the edge of a wall: nearest free cell
                best = np.inf
                for a in range(max(i - 3, 0), min(i + 4, nx)):
                    for b in range(max(j - 3, 0), min(j + 4, ny)):
                        q = (a - i) ** 2 + (b - j) ** 2
                        if np.isfinite(f[a, b]) and q < best:
                            best, i2, j2 = q, a, b
                if not np.isfinite(best):
                    continue
                i, j = i2, j2
            d[e, k] = max(d[e, k], 1.25 * f[i, j])               # turns cost time
            wx, wy, wh, seen, i0, j0 = (i + .5) * c, (j + .5) * c, 0.0, False, i, j
            for step in range(30):
                a0, b0 = i, j
                for a in range(max(i - 1, 0), min(i + 2, nx)):
                    for b in range(max(j - 1, 0), min(j + 2, ny)):
                        if f[a, b] < f[a0, b0]:
                            a0, b0 = a, b
                if a0 == i and b0 == j:
                    break
                i, j = a0, b0
                ok, h = _line(floor[e], top[e], x, y, (i + .5) * c, (j + .5) * c)
                if ok:
                    wx, wy, wh, seen = (i + .5) * c, (j + .5) * c, h, True
                elif step > 2:
                    break
            if not seen:                                         # in a corner: best free cell nearby in clear view
                best = np.inf
                for a in range(max(i0 - 3, 0), min(i0 + 4, nx)):
                    for b in range(max(j0 - 3, 0), min(j0 + 4, ny)):
                        u, w = (a + .5) * c, (b + .5) * c
                        q = math.sqrt((u - x) ** 2 + (w - y) ** 2)
                        if q > 2 and f[a, b] + q < best:
                            ok, h = _line(floor[e], top[e], x, y, u, w)
                            if ok:
                                best, wx, wy, wh = f[a, b] + q, u, w, h
            q = math.sqrt((wx - x) ** 2 + (wy - y) ** 2)
            if q > .5:
                unit[e, k, 0], unit[e, k, 1] = (wx - x) / q, (wy - y) / q
            far[e, k], high[e, k] = q, wh


@njit(cache=True)
def _look(maps, pos, size, lo, hi, out):
    """Gain of every source at drone positions: nearest cell, linear in height."""
    E, S, L = maps.shape[0], maps.shape[1], maps.shape[2]
    for e in range(E):
        n = size[e]
        for d in range(pos.shape[1]):
            i, j = min(max(int(pos[e, d, 0] / CELL), 0), n - 1), min(max(int(pos[e, d, 1] / CELL), 0), n - 1)
            z = min(max((pos[e, d, 2] - lo[e]) / max(hi[e] - lo[e], 1e-9), 0.0), 1.0) * (L - 1)
            k = min(int(z), L - 2) if L > 1 else 0
            t = z - k
            for s in range(S):
                a = maps[e, s, k, i, j]
                b = maps[e, s, min(k + 1, L - 1), i, j]
                if a == 0:
                    a = b
                elif b == 0:
                    b = a
                out[e, s, d] = a * (1 - t) + b * t


def box_group(d):
    return SensorGroup(positions=[[float(d["x"]), float(d["y"])]], height=float(d["z"]), data_mb=[1e-9, 1e-9],
                       power_dbm=BOX_DBM + d.get("array_db", 0.0), window_s=None)


class World(World10):
    """``devices``: per scenario a list of dicts, kind "box" or "wired", x, y, z, array_db, host.
    ``maps``, ``truth``: per scenario an atlas (v11/atlas.py) made for the scenario's sensors and
    its panels + devices, in this order. Without maps, links are computed as the drones fly.
    ``bands``: links the whole team may use at once (None: every drone channel has its own)."""

    def __init__(self, scenarios, devices=None, maps=None, truth=None, bands=None, ground_energy=True):
        devices = devices or [[] for _ in scenarios]
        self.real_s = np.array([s.n_sensors for s in scenarios])
        self.bands, self.ground_energy = bands, ground_energy
        S = []
        for s, dev in zip(scenarios, devices):
            if any(d["kind"] == "box" for d in dev):            # a box is a sensor whose data arrives later
                s = copy.copy(s)
                s.sensors = list(s.sensors) + [box_group(d) for d in dev if d["kind"] == "box"]
            S.append(s)
        E, B = len(S), max((len(d) for d in devices), default=0)
        self.B = B
        self.dev = np.zeros((E, B, 3))
        self.dev_gain, self.dev_box = np.zeros((E, B)), np.full((E, B), -1)
        self.dev_mask = np.zeros((E, B), bool)
        for e, dev in enumerate(devices):
            k = self.real_s[e]
            for i, d in enumerate(dev):
                self.dev[e, i] = d["x"], d["y"], d["z"]
                self.dev_gain[e, i] = 10 ** (d.get("array_db", 0.0) / 10)
                self.dev_mask[e, i] = True
                if d["kind"] == "box":
                    self.dev_box[e, i] = k
                    k += 1
        self.maps = self.truth = None
        self._raw = (maps, truth)
        super().__init__(S)

    def _setup(self):
        s0 = self.sc
        self.floor = np.full((self.E, *(int(math.ceil(a / FLOOR)) for a in self.area.max(0))), np.inf)
        for e, s in enumerate(s0):
            f = floor_map(s, s.area)
            self.floor[e, :f.shape[0], :f.shape[1]] = f
        n = max((len(s.buildings) for s in s0), default=0)
        self.rbox, self.rwall, self.reps = np.zeros((self.E, n, 8)), np.zeros((self.E, n)), np.zeros((self.E, n, 2))
        for e, s in enumerate(s0):
            if s.buildings:
                b, w, q = radio.boxes(s.buildings, s.radio.ghz, MATERIALS)
                self.rbox[e, :len(b)], self.rwall[e, :len(b)], self.reps[e, :len(b)] = b, w, q
        self.reps[self.rbox[..., 6] <= 0] = 1.0
        self.ground = np.array([radio.permittivity("concrete", float(g)) for g in self.ghz])
        self.fspl0 = 20 * np.log10(4 * np.pi * self.ghz * 1e9 / ph.C)
        maps, truth = self._raw
        self.maps = self._pack(maps) if maps is not None else None
        self.truth = self._pack(truth) if truth is not None else None
        m = np.array([[k[0], k[1], k[2]] for k in
                      [(math.cos(math.radians(a)) * r, math.sin(math.radians(a)) * r, z) for r, a, z in
                       [(r, a, 0) for r, a in MOVES[:3]] + [(1, 0, 1), (1, 0, -1)] +
                       [(r, a, 0) for r, a in MOVES[3:-1]] + [(.5, 0, 1), (.5, 0, -1)]]])
        self.moves = m
        t = self.alt[:, 0] / self.climb                          # up, and down at hover power
        hover = ph.flight_power(0.0)
        self.pad_energy = (t * (2 * hover + ph.WEIGHT * self.climb)) if self.ground_energy else 0 * t
        self.roofs = (self.rbox[..., 6] + CLEARANCE > self.alt[:, :1]).any(1)
        tall = [(np.isfinite(self.floor[e]) & (self.floor[e] > self.alt[e, 1])).any() or bool(x.no_fly) for e, x in enumerate(s0)]
        W = {e: ways_home(floor_map(s0[e], s0[e].area), self.alt[e, 1], self.home[e, :self.nd[e]]) for e in np.flatnonzero(tall)}
        self.field_n = np.array([W[e].shape[1:] if e in W else (0, 0) for e in range(self.E)])
        self.fields = np.full((self.E, self.D, *np.maximum(self.field_n.max(0), 1)), np.inf)
        for e, f in W.items():
            self.fields[e, :f.shape[0], :f.shape[1], :f.shape[2]] = f
        self.routes = dict.fromkeys(range(self.E))                # v10 asks for a way home only if this is not empty
        self.corners = np.array(tall)
        self.pads, self.ready = self.home.copy(), True

    def _pack(self, atlases):
        """List of atlases -> padded arrays; boxes become sources after the sensors."""
        E, S, P, B = self.E, self.S, self.P, self.B
        L, n = atlases[0]["sen_air"].shape[1], max(a["sen_air"].shape[-1] for a in atlases)
        air, pan = np.zeros((E, S, L, n, n), np.float32), np.zeros((E, P, L, n, n), np.float32)
        sp, sd = np.zeros((E, S, P)), np.zeros((E, S, B))
        self.cells = np.array([a["sen_air"].shape[-1] for a in atlases])
        for e, a in enumerate(atlases):
            k, m, r = self.real_s[e], a["sen_air"].shape[-1], a["sen_dev"].shape[1]
            air[e, :k, :, :m, :m] = a["sen_air"]
            for i in range(r):
                if self.dev_box[e, i] >= 0:
                    air[e, self.dev_box[e, i], :, :m, :m] = a["dev_air"][i]
            q = len(a["pan_air"])
            pan[e, :q, :, :m, :m] = a["pan_air"]
            sp[e, :k, :q], sd[e, :k, :r] = a["sen_pan"], a["sen_dev"]
        return {"air": air, "pan": pan, "sp": sp, "sd": sd}

    # ------------------------------------------------------------------ reset

    def reset(self, seeds):
        if not hasattr(self, "ready"):
            self._setup()
        self.home = self.pads.copy()
        self.pad_of = np.broadcast_to(np.arange(self.D), (self.E, self.D)).copy()
        self.is_box = np.arange(self.S) >= self.real_s[:, None]
        self.kept = None
        super().reset(seeds)
        self.vel = self.vel.astype(np.float64)
        self.energy += self.pad_energy[:, None] * self.dmask
        self.real = (self.data * ~self.is_box).sum(1)

    # ------------------------------------------------------------------ links

    def _gain_live(self, A, B, straight, host=None, use=None):
        """Links computed on the spot, (E, A, B)."""
        E, N, M = A.shape[0], A.shape[1], B.shape[1]
        if N == 0 or M == 0:
            return np.zeros((E, N, M))
        skip = None if host is None else np.broadcast_to(host[:, :, None], (E, N, M))
        seen = (np.zeros((E, N, 1, 8)), np.full((E, N), -1)) if straight else None
        if not straight and A is self.sen and not self.moving:
            if self.kept is None:
                self.kept = radio.facing(A, self.rbox, self.smask)
            seen = self.kept
        P, _ = radio.links(A, B, self.rbox, self.rwall, self.reps, self.ground, self.ghz, skip=skip, seen=seen, use=use,
                           second=not straight)
        p = P[..., STRAIGHT].sum(-1) if straight else radio.total(P)
        d = np.maximum(np.linalg.norm(A[:, :, None] - B[:, None], axis=-1), 1.0)
        return p / d ** 2 * 10 ** (-self.fspl0 / 10)[:, None, None]

    def _host(self):
        return np.where(self.pan_transmit, self.pan_host, -1)

    def _sensor_panel(self):
        """Links that do not involve a drone."""
        self.sp = self.sd = self.sp_true = self.sd_true = None
        if self.maps is not None:
            self.sp, self.sd = self.maps["sp"], self.maps["sd"]
        else:
            self.sp = self._gain_live(self.pan, self.sen, True, self._host()).transpose(0, 2, 1)
            self.sd = self._gain_live(self.sen, self.dev, False, use=self.smask) if self.B else np.zeros((self.E, self.S, 0))
        t = self.truth
        self.sp_true, self.sd_true = (t["sp"], t["sd"]) if t else (self.sp, self.sd)
        if self.P:
            v = self.sen[:, :, None] - self.pan[:, None]
            self.cos_s = (v * self.pan_n[:, None]).sum(-1) / np.maximum(np.linalg.norm(v, axis=-1), 1.0)

    def _table(self, maps, pos):
        out = np.zeros((self.E, maps.shape[1], pos.shape[1]))
        if maps.shape[1]:
            _look(maps, pos.astype(np.float64), self.cells, self.alt[:, 0].astype(float), self.alt[:, 1].astype(float), out)
        return out

    def gains(self, pos, true=False):
        """Mean power gain sensor -> drone (E, S, D) and through each panel (E, S, D, P)."""
        t = (self.truth or self.maps) if true else self.maps
        if t is not None:
            g, pa = self._table(t["air"], pos), self._table(t["pan"], pos)
        else:
            g = self._gain_live(self.sen, pos, False, use=self.smask)
            pa = self._gain_live(self.pan, pos, True, self._host())
        if self.P == 0:
            return g, np.zeros(g.shape + (0,))
        sp = self.sp_true if true else self.sp
        v = pos[:, :, None] - self.pan[:, None]
        cd = (v * self.pan_n[:, None]).sum(-1) / np.maximum(np.linalg.norm(v, axis=-1), 1.0)
        cs, cd = self.cos_s[:, :, None], cd[:, None]
        ok = np.where(self.pan_transmit[:, None, None], cs * cd < 0, (cs > 0) & (cd > 0)) & self.pmask[:, None, None]
        elem = np.pi * 2 * (ph.ELEM_Q + 1) * np.abs(cs * cd) ** ph.ELEM_Q * ph.FADE ** 4 * self.pan_amp[:, None, None] ** 2
        return g, elem * sp[:, :, None] * pa.transpose(0, 2, 1)[:, None] * ok

    def rate(self, g, pos=None, d=None):
        """Average bit/s over the fading for mean power gains (E, S, ...)."""
        if d is None:
            d = np.linalg.norm(self.sen[:, :, None] - pos[:, None], axis=-1)
        x = (slice(None),) + (None,) * (g.ndim - 1)
        while d.ndim < g.ndim:
            d = d[..., None]
        free = 10 ** (-self.fspl0[x] / 10) / np.maximum(d, 1.0) ** 2
        snr = g * self.p_w[(...,) + (None,) * (g.ndim - 2)] / self.noise_w[x]
        snr = snr * np.where(g > 0.25 * free, FADE_CLEAR, FADE_BLOCKED)
        return self.bw[x] * ph.spectral_efficiency(snr, self.shannon[x])

    def _links(self):
        g, via = self.gains(self.pos)
        d = np.maximum(np.linalg.norm(self.sen[:, :, None] - self.pos[:, None], axis=-1), 1.0)
        self.r_dir = self.rate(g, d=d)
        self.r_best = np.maximum(self.rate(g + via.max(-1), d=d), self.r_dir) if self.P else self.r_dir
        self.ob_db = np.maximum(-10 * np.log10(np.maximum(g, 1e-30)) - self.fspl0[:, None, None] - 20 * np.log10(d), 0)

    def _hard_sensors(self):
        """Sensors that lose 10 dB or more to obstacles from 80 % of the map."""
        k = (np.arange(5) + 0.5) / 5
        xy = np.stack(np.meshgrid(k, k), -1).reshape(-1, 2)[None] * self.area[:, None]
        q = np.concatenate([xy, np.full((self.E, 25, 1), 1.0) * self.alt.mean(1)[:, None, None]], -1)
        g = self._table(self.maps["air"], q) if self.maps is not None else self._gain_live(self.sen, q, False, use=self.smask)
        d = np.maximum(np.linalg.norm(self.sen[:, :, None] - q[:, None], axis=-1), 1.0)
        loss = -10 * np.log10(np.maximum(g, 1e-30)) - self.fspl0[:, None, None] - 20 * np.log10(d)
        return ((loss >= 10).mean(-1) >= 0.8) & self.smask & ~self.is_box

    # ------------------------------------------------------------------ step

    def step(self, cmd):
        run = self.slot < self.slots
        fly = self.dmask & ~self.landed & run[:, None]
        self._dismiss(fly)
        cmd = self._return_home(np.array(cmd, np.float32), fly)
        end, v1, mid, e, evasive = self._move(cmd, fly)
        self.v_end = v1                                          # before landing, for audits
        self.energy += e
        self.battery = np.maximum(self.battery - e, 0.0)
        self.stats["evasive"] += (evasive & fly).sum(1)
        if self.moving:
            self._move_sensors(run)
        bits, served, panel = self._communicate(mid, fly)
        self.pos, self.vel = end.astype(np.float32), v1
        self.slot += 1
        self.last_drone = np.where(served < self.D, served, -1)
        d_home = np.linalg.norm(self.pos[..., :2] - self.home, axis=-1)
        slow = np.linalg.norm(self.vel[..., :2], axis=-1) < 5.0
        down = (d_home < 8.0) & slow & ~self.landed & self.dmask
        self.landed |= down & (self.overridden | self.returning)
        self.vel = np.where(self.landed[..., None], 0, self.vel)
        self._links()
        self.obs_cache = None
        return bits.sum(1), e.sum(1), {"served": served, "panel": panel, "bits": bits}

    def _dismiss(self, fly):
        """Send drones home for good when there are more of them than things left to fetch."""
        t = (self.slot * self.dt)[:, None]
        alive = self.smask & (self.left > 1.0) & (self.w1 > t)
        real = (alive & ~self.is_box).sum(1)
        jobs = np.where(real > 0, real + (self.is_box & self.smask).sum(1), alive.sum(1))
        out = fly & ~self.returning
        for e in np.flatnonzero(out.sum(1) > jobs):              # the farthest from the work goes first
            k = np.flatnonzero(out[e])
            if jobs[e]:
                d = np.linalg.norm(self.pos[e, k, None, :2] - self.sen[e, alive[e], :2][None], axis=-1).min(1)
                k = k[np.argsort(-d, kind="stable")[:len(k) - jobs[e]]]
            self.returning[e, k] = True

    def _return_home(self, cmd, fly):
        if self.overridden.any():                                # swap pads so that ways home do not cross
            for e in np.flatnonzero((self.overridden & fly).any(1)):
                k = np.flatnonzero(fly[e])
                pads = self.pad_of[e, k].copy()
                d = np.linalg.norm(self.pos[e, k, None, :2] - self.pads[e, pads][None], axis=-1)
                self.pad_of[e, k] = pads[linear_sum_assignment(d)[1]]
                self.home[e, k] = self.pads[e, self.pad_of[e, k]]
        self.turn, self.high = np.full(fly.shape, np.inf), np.zeros(fly.shape)
        # big teams queue to land, roofs cost time to climb and corners time to round: start home earlier
        self.queue = 2 * ((self.nd >= 5) + self.roofs.astype(int) + self.corners) * self.dt
        cmd = super()._return_home(cmd, fly)
        self.queue = 0.0
        go = self.overridden
        # no faster than the next turn allows, and high enough for the roofs on the way
        a, T = self.a_max[:, None], self.dt[:, None]
        v = np.maximum(a * (np.sqrt(T ** 2 + 2 * (np.minimum(self.turn, 1e4) + 10) / a) - T), 4.0)
        now = np.linalg.norm(cmd[..., :2], axis=-1)
        cmd[..., :2] *= np.where(go, np.minimum(1, v / np.maximum(now, 1e-6)), 1)[..., None]
        climb = (self.high + 1 - self.pos[..., 2]) / T
        cmd[..., 2] = np.where(go & (self.high > 0), np.maximum(climb, 0), cmd[..., 2])
        return cmd

    def _detours(self, d, unit):
        """Way home around towers and no-fly zones, by the height map instead of v10's coarse map."""
        d, unit = d.astype(np.float64), unit.astype(np.float64)
        f = lambda x: x.astype(np.float64)                                          # noqa: E731
        _around(f(self.pos), f(self.home), self.pad_of, self.floor, f(self.alt[:, 1]), self.fields, self.field_n,
                self.dmask & ~self.landed, d, unit, self.turn, self.high)
        return d, unit

    queue = 0.0

    def time_left(self):
        return np.maximum(super().time_left() - self.queue, 0.0)

    def _move(self, cmd, fly):
        f = lambda x: np.ascontiguousarray(x, np.float64)                          # noqa: E731
        end, new, mid = np.zeros((3, self.E, self.D, 3))
        energy, evasive = np.zeros((self.E, self.D)), np.zeros((self.E, self.D), bool)
        _fly(f(self.pos), f(self.vel), f(cmd), fly, self.floor, f(self.area), f(self.alt), f(self.dt), f(self.a_max),
             f(self.climb), f(self.v_max), f(self.sep), f(self.wind), self.moves, end, new, mid, energy, evasive)
        return end, new, mid.astype(np.float32), energy, evasive

    def _communicate(self, mid, fly):
        E, S, D, P, B = self.E, self.S, self.D, self.P, self.B
        true = not self.imagined
        g, via = self.gains(mid, true)
        dt = self.dt[:, None, None]
        d = np.maximum(np.linalg.norm(self.sen[:, :, None] - mid[:, None], axis=-1), 1.0)
        on = self.active(self.slot * self.dt + 0.5 * self.dt)
        run = (self.slot < self.slots)[:, None]
        cap = np.concatenate([self.rate(g, d=d)[..., None], self.rate(g[..., None] + via, d=d)], -1)
        val = np.minimum(cap * dt[..., None], self.left[:, :, None, None]) * (on[:, :, None, None] & fly[:, None, :, None])
        key = val.copy()
        key[..., 1:] /= PANEL_MIN_GAIN
        val, key = val.reshape(E, S, -1), key.reshape(E, S, -1)
        if B:                                                    # boxes do not listen to boxes
            dd = np.maximum(np.linalg.norm(self.sen[:, :, None] - self.dev[:, None], axis=-1), 1.0)
            r = self.rate((self.sd_true if true else self.sd) * self.dev_gain[:, None], d=dd)
            v = np.minimum(r * dt, self.left[..., None]) * (on & ~self.is_box & run)[..., None] * self.dev_mask[:, None]
            val = np.concatenate([val, v], -1)
            key = np.concatenate([key, v * np.where(self.dev_box >= 0, BOX_WORTH, 1.0)[:, None]], -1)
        free = np.repeat(self.channels[:, None], D, 1)
        served, used = np.full((E, S), -1), np.full((E, S), -1)
        bits, into, ar = np.zeros((E, S)), np.zeros((E, S)), np.arange(E)
        for n in range(int((self.channels * self.nd).max()) + B):
            if self.bands is not None and n >= self.bands:
                break
            j = key.reshape(E, -1).argmax(1)
            i, q = np.unravel_index(j, key.shape[1:])
            good = key[ar, i, q] > 1.0
            if not good.any():
                break
            e, i, q = ar[good], i[good], q[good]
            k, p = q // (P + 1), q % (P + 1)
            dev = q >= D * (P + 1)
            b = val[e, i, q]
            key[e, i] = 0
            m = ~dev
            bits[e[m], i[m]] = b[m]
            served[e[m], i[m]], used[e[m], i[m]] = k[m], p[m] - 1
            free[e[m], k[m]] -= 1
            for x, y in zip(e[m], k[m]):
                if free[x, y] <= 0:
                    key[x, :, y * (P + 1):(y + 1) * (P + 1)] = 0
            for x, y in zip(e[m & (p > 0)], p[m & (p > 0)]):
                key[x, :, y:D * (P + 1):P + 1] = 0
            for x, s, y, c in zip(e[dev], i[dev], q[dev] - D * (P + 1), b[dev]):
                key[x, :, D * (P + 1) + y] = 0
                served[x, s] = D + y
                if self.dev_box[x, y] >= 0:
                    into[x, self.dev_box[x, y]] += c
                    self.left[x, s] = max(self.left[x, s] - c, 0)
                else:
                    bits[x, s] = c
        self.left = (np.maximum(self.left - bits, 0) + into).astype(np.float32)
        self.data = (self.data + into).astype(np.float32)
        self.bits += bits
        self.stats["panel_bits"] += (bits * (used >= 0)).sum(1)
        return bits, served, used

    STATE = World10.STATE + ("data", "home", "pad_of")

    def results(self):
        r = super().results()
        t = self.real if hasattr(self, "real") else self.data.sum(1)
        r["delivered"] = self.bits.sum(1) / t
        if self.is_box.any():                                    # a box does not say whose data it holds
            r["hard_delivered"] = np.where((self.is_box & self.smask).any(1), np.nan, r["hard_delivered"])
        r["bits"] = self.bits.sum(1)
        r["home"] = (((np.linalg.norm(self.pos[..., :2] - self.home, axis=-1) <= 15.0) | ~self.dmask).all(1)).astype(float)
        return r


def in_buildings(s, p):
    """Is any of the points (n, 3) inside or closer than allowed to a building? Exact, for audits."""
    b = np.array([_rect(x) + [x.h] for x in s.buildings])
    if not len(b):
        return np.zeros(len(p), bool)
    return (in_rects(p[None, :, :2], b[None], 0.0)[0] & (p[:, None, 2] < b[None, :, 6])).any(-1)
