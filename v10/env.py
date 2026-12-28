"""Batched mission simulator: many different scenarios, each of any size, stepped together.

``World([scenario, ...])`` pads the scenarios to a common shape and keeps masks. Every mission's
randomness (sensor positions, data, wake windows, fading) comes from its own seed, so a mission is
the same whichever batch it runs in.

One step takes a velocity command per drone (E, D, 3) in m/s. The world then applies, for every
policy alike:
  * return home: fly back when the time or battery left is just enough;
  * safety: no-fly zones, buildings, roof clearance, map edge and minimum separation at slot ends
    (halved around the home base, where drones queue to land);
  * scheduling: the (sensor, drone, panel) triple that delivers the most bits is served first; a
    sensor uses one drone, a drone ``channels`` sensors, and a panel one link per slot. The panel's
    phases are aligned for that link.
"""
from __future__ import annotations

import heapq
import itertools
import math

import numpy as np

from . import physics as ph
from .scenario import CLEARANCE, MATERIALS, Scenario

RETURN_SPEED = 0.8                 # share of top speed assumed when timing the way home
PANEL_MIN_GAIN = 1.02              # use a panel only if it adds at least 2 %
RETURN_SPARE = 5                   # slots kept in hand for the way home (more for fleets over 6)
MEAN_FADE = 0.95                    # mean fading amplitude, roughly
PAD_RADIUS = 15.0                  # metres from its own pad that count as home, like the home radius
# manoeuvres tried in order when the commanded one is unsafe: (share of the move, turn in degrees)
MOVES = [(1, 0), (.75, 0), (1, 30), (1, -30), (.5, 0), (1, 60), (1, -60), (.5, 60), (.5, -60),
         (1, 90), (1, -90), (.25, 0), (.5, 120), (.5, -120), (0, 0)]
_MV = np.array([[s * math.cos(math.radians(a)), s * math.sin(math.radians(a))] for s, a in MOVES],
               np.float32)


def _pad(rows, width, fill=0.0):
    """List of (n_e, width) lists -> (E, max n, width) array and mask."""
    n = max((len(r) for r in rows), default=0)
    out = np.full((len(rows), n, width), fill, np.float32)
    mask = np.zeros((len(rows), n), bool)
    for e, r in enumerate(rows):
        if len(r):
            out[e, :len(r)] = r
            mask[e, :len(r)] = True
    return out, mask


def _rect(b):
    a = math.radians(b.angle)
    return [b.x, b.y, b.w / 2, b.d / 2, math.cos(a), math.sin(a)]


def in_rects(xy, rect, margin):
    """Points (E, ..., 2) inside rectangles (E, R, 6+): (E, ..., R)."""
    r = rect.reshape(rect.shape[0], *([1] * (xy.ndim - 2)), rect.shape[1], rect.shape[2])
    dx, dy = xy[..., None, 0] - r[..., 0], xy[..., None, 1] - r[..., 1]
    u, v = r[..., 4] * dx + r[..., 5] * dy, -r[..., 5] * dx + r[..., 4] * dy
    return (np.abs(u) < r[..., 2] + margin) & (np.abs(v) < r[..., 3] + margin) & (r[..., 2] > 0)


def landing_pads(s: Scenario, centre, n):
    """n pads around a point, 1.25 x the separation apart, inside the map and off obstacles."""
    f = s.fleet
    step = 1.25 * f.separation
    k = int(math.ceil(math.sqrt(n))) + 4
    g = np.arange(-k, k + 1) * step
    p = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) + np.asarray(centre, float)
    p = p[np.argsort(np.linalg.norm(p - centre, axis=1), kind="stable")]
    rects = [_rect(z) for z in s.no_fly] + [_rect(b) for b in s.buildings
                                            if b.h + CLEARANCE > f.altitude[0]]
    ok = (p[:, 0] >= 5) & (p[:, 1] >= 5) & (p[:, 0] <= s.area[0] - 5) & (p[:, 1] <= s.area[1] - 5)
    if rects:
        ok &= ~in_rects(p[None], np.array([rects], np.float32), 6.0)[0].any(-1)
    p = p[ok][:n]
    if len(p) < n:
        raise ValueError(f"{s.name}: no room for {n} drones around {list(centre)}")
    return p


GRID = 12.0                         # metres per cell of the way-home map


def way_home(area, keepout, home):
    """Shortest flying distance to ``home`` around the keep-out areas, on a grid (Dijkstra)."""
    nx, ny = int(math.ceil(area[0] / GRID)) + 1, int(math.ceil(area[1] / GRID)) + 1
    xy = np.stack(np.meshgrid(np.arange(nx) * GRID, np.arange(ny) * GRID, indexing="ij"), -1)
    wall = in_rects(xy.reshape(1, -1, 2).astype(np.float32), keepout[None], 6.0)[0].any(-1).reshape(nx, ny)
    a = np.minimum(np.round(np.asarray(home) / GRID).astype(int), [nx - 1, ny - 1])
    dist = _dijkstra(wall, int(a[0]), int(a[1]))
    # cells inside a keep-out: far, but finite so that they compare
    return np.where(np.isfinite(dist), dist, 3 * sum(area)).astype(np.float32)


def _dijkstra(wall, ax, ay):
    nx, ny = wall.shape
    dist = np.full((nx, ny), np.inf)
    dist[ax, ay] = 0.0
    heap = [(0.0, ax, ay)]
    while heap:
        d, x, y = heapq.heappop(heap)
        if d > dist[x, y]:
            continue
        for i in range(-2, 3):
            for j in range(-2, 3):
                if (i == 0 and j == 0) or (i % 2 == 0 and j % 2 == 0):
                    continue                              # reached by two smaller steps
                if (i == 0 and abs(j) == 2) or (j == 0 and abs(i) == 2):
                    continue
                u, v = x + i, y + j
                if 0 <= u < nx and 0 <= v < ny and not wall[u, v]:
                    c = d + GRID * math.sqrt(i * i + j * j)
                    if c < dist[u, v]:
                        dist[u, v] = c
                        heapq.heappush(heap, (c, u, v))
    return dist


if ph.njit is not None:
    _dijkstra = ph.njit(cache=True)(_dijkstra)


FLIGHTS = itertools.count(1)


class World:
    def __init__(self, scenarios):
        self.sc = list(scenarios)
        S = self.sc
        self.E = len(S)
        arr = lambda f: np.array([f(s) for s in S], np.float32)          # noqa: E731
        self.dt = arr(lambda s: s.slot_s)
        self.slots = np.array([s.n_slots for s in S])
        self.M = int(self.slots.max())
        self.T = self.slots * self.dt
        self.area = arr(lambda s: s.area)
        self.wind = arr(lambda s: s.wind)
        self.ghz = arr(lambda s: s.radio.ghz)
        self.bw = arr(lambda s: s.radio.bandwidth_mhz * 1e6)
        noise = arr(lambda s: -174 + s.radio.noise_figure_db - s.radio.rx_gain_db) + 10 * np.log10(self.bw)
        self.noise_w = 10 ** ((noise - 30) / 10)
        self.shannon = np.array([s.radio.rate_model == "shannon" for s in S])
        F = [s.fleet for s in S]
        farr = lambda f: np.array([f(x) for x in F], np.float32)         # noqa: E731
        self.v_max, self.climb = farr(lambda f: f.v_max), farr(lambda f: f.climb_max)
        self.a_max, self.sep = farr(lambda f: f.a_max), farr(lambda f: f.separation)
        self.alt = farr(lambda f: f.altitude)
        self.battery0 = farr(lambda f: np.inf if f.battery_kj is None else f.battery_kj * 1e3)
        self.channels = np.array([f.channels for f in F])
        self.base, self.base_r = farr(lambda f: f.home), farr(lambda f: f.home_radius)
        self.start, self.dmask = _pad([landing_pads(s, s.fleet.start, s.fleet.count) for s in S], 2)
        self.home, _ = _pad([landing_pads(s, s.fleet.home, s.fleet.count) for s in S], 2)
        self.D = self.dmask.shape[1]
        self.nd = self.dmask.sum(1)
        self.box, self.bmask = _pad([[_rect(b) + [b.h] for b in s.buildings] for s in S], 7)
        self.wall = np.zeros(self.bmask.shape, np.float32)
        for e, s in enumerate(S):
            for j, b in enumerate(s.buildings):
                self.wall[e, j] = MATERIALS[b.material](s.radio.ghz)
        self.zone, self.zmask = _pad([[_rect(z) for z in s.no_fly] for s in S], 6)
        # buildings the drones cannot fly over are no-fly zones for them
        tall = self.box[..., 6] + CLEARANCE > self.alt[:, None, 1]
        self.keepout = np.concatenate([self.zone, np.where(tall[..., None], self.box[..., :6], 0)], 1)
        self.routes = {e: way_home(self.area[e], self.keepout[e], S[e].fleet.home)
                       for e in range(self.E) if (self.keepout[e, :, 2] > 0).any()}
        self.low = np.where(tall[..., None], 0, self.box)
        rows = [[self._panel_row(s, p) for p in s.panels] for s in S]
        pan, self.pmask = _pad(rows, 10)
        self.P = pan.shape[1]
        self.pan, self.pan_n = pan[..., :3], pan[..., 3:6]
        self.pan_amp = pan[..., 6]                     # elements x quantisation loss
        self.pan_transmit, self.pan_host = pan[..., 7] > 0, pan[..., 8].astype(int)
        self.pan_size = pan[..., 9]
        self.S = max(s.n_sensors for s in S)
        self.reset(np.arange(self.E))

    @staticmethod
    def _panel_row(s, p):
        a, t = math.radians(p.facing), math.radians(p.tilt)
        n = [math.cos(a) * math.cos(t), math.sin(a) * math.cos(t), math.sin(t)]
        side = max(1, round(p.size / (ph.C / (s.radio.ghz * 1e9) / 2)))       # half-wavelength grid
        return [p.x, p.y, p.z, *n, side * side * float(ph.quantisation(p.bits)),
                p.mode == "transmit", -1 if p.host is None else p.host, p.size]

    # ------------------------------------------------------------------ reset

    def reset(self, seeds):
        E, S, D = self.E, self.S, self.D
        self.flight = next(FLIGHTS)            # lets policies with a memory notice a new mission
        self.sen = np.zeros((E, S, 3), np.float32)
        self.sen_v = np.zeros((E, S, 2), np.float32)
        self.sen_box = np.zeros((E, S, 4), np.float32)          # where a moving sensor may go
        self.smask = np.zeros((E, S), bool)
        self.data = np.zeros((E, S), np.float32)
        self.w0 = np.zeros((E, S), np.float32)
        self.w1 = np.zeros((E, S), np.float32)
        self.p_w = np.zeros((E, S), np.float32)
        self.indoor = np.full((E, S), -1)
        self.fade = np.zeros((E, self.M, S, D), np.complex64)
        for e, s in enumerate(self.sc):
            rng = np.random.default_rng(int(seeds[e]))
            i = 0
            for g in s.sensors:
                xy = self._place(s, g, rng)
                n = len(xy)
                j = slice(i, i + n)
                self.sen[e, j, :2], self.sen[e, j, 2] = xy, g.height
                self.smask[e, j] = True
                self.data[e, j] = rng.uniform(*g.data_mb, n) * 8e6
                if g.window_s is None:
                    self.w1[e, j] = self.T[e]
                else:
                    self.w0[e, j] = rng.uniform(0, max(self.T[e] - g.window_s, 0), n)
                    self.w1[e, j] = self.w0[e, j] + g.window_s
                self.p_w[e, j] = 10 ** ((g.power_dbm - 30) / 10)
                if g.indoor is not None:
                    self.indoor[e, j] = g.indoor
                if g.speed > 0:
                    a = rng.uniform(0, 2 * np.pi, n)
                    self.sen_v[e, j] = g.speed * np.stack([np.cos(a), np.sin(a)], 1)
                self.sen_box[e, j] = g.region or [0, 0, *s.area]
                i += n
            nd = s.fleet.count
            z = rng.standard_normal((s.n_slots, i, nd, 2)).astype(np.float32) / np.sqrt(2)
            self.fade[e, :s.n_slots, :i, :nd] = z[..., 0] + 1j * z[..., 1]
        self.left = self.data.copy()
        self.pos = np.concatenate([self.start, np.broadcast_to(self.alt[:, None, :1], (E, D, 1))], -1)
        self.pos = self.pos.astype(np.float32)
        self.vel = np.zeros((E, D, 3), np.float32)
        self.battery = np.repeat(self.battery0[:, None], D, 1)
        self.landed = ~self.dmask.copy()
        self.slot = 0
        self.energy = np.zeros((E, D), np.float64)
        self.returning = np.zeros((E, D), bool)
        self.overridden = np.zeros((E, D), bool)
        self.last_drone = np.full((E, S), -1)
        self.imagined = False
        self.stats = {k: np.zeros(E) for k in ("overridden", "evasive", "panel_bits")}
        self.bits = np.zeros((E, S), np.float64)
        self.moving = bool(np.any(self.sen_v))
        self._sensor_panel()
        self._links()
        self.hard = self._hard_sensors()
        self.obs_cache = None

    @staticmethod
    def _place(s, g, rng):
        if g.positions:
            return np.asarray(g.positions, float)
        if g.indoor is not None:
            b = s.buildings[g.indoor]
            u = rng.uniform(-1, 1, (g.count, 2)) * [max(b.w / 2 - 2, 0.1), max(b.d / 2 - 2, 0.1)]
            a = math.radians(b.angle)
            c, q = math.cos(a), math.sin(a)
            return np.stack([b.x + c * u[:, 0] - q * u[:, 1], b.y + q * u[:, 0] + c * u[:, 1]], 1)
        x0, y0, x1, y1 = g.region
        rects = np.array([[_rect(b) for b in s.buildings]], np.float32)
        pts = np.zeros((0, 2))
        for _ in range(200):
            p = rng.uniform([x0, y0], [x1, y1], (max(4 * g.count, 8), 2))
            if len(s.buildings):
                p = p[~in_rects(p[None], rects, 1.0)[0].any(-1)]
            pts = np.vstack([pts, p])
            if len(pts) >= g.count:
                return pts[:g.count]
        raise ValueError(f"{s.name}: a sensor region is covered by buildings")

    def _hard_sensors(self):
        """Sensors whose direct link is obstructed by 10 dB or more from 80 % of the map."""
        g = (np.arange(5) + 0.5) / 5
        xy = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)[None] * self.area[:, None]
        q = np.concatenate([xy, np.full((self.E, 25, 1), 1.0) * self.alt.mean(1)[:, None, None]], -1)
        loss, _ = ph.obstruction_db(self.sen, q.astype(np.float32), self.box, self.wall, self.ghz)
        return ((loss >= 10).mean(-1) >= 0.8) & self.smask

    # ------------------------------------------------------------------ links

    def _sensor_panel(self):
        if self.P == 0:
            return
        skip = np.where(self.pan_transmit, self.pan_host, -1)
        ob, _ = ph.obstruction_db(self.sen, self.pan, self.box, self.wall, self.ghz,
                                  np.broadcast_to(skip[:, None], (self.E, self.S, self.P)))
        self.a_sp, self.side_s = ph.panel_leg(self.sen, self.pan, self.pan_n, ob, self.ghz)

    def _amps(self, pos):
        """Direct amplitude, Rician factor and panel amplitude at drone positions (E, D, 3)."""
        ob, blocked = ph.obstruction_db(self.sen, pos, self.box, self.wall, self.ghz)
        loss, kappa = ph.direct_link(self.sen, pos, ob, blocked, self.ghz)
        amp = 10.0 ** (-loss / 20.0)
        if self.P == 0:
            return amp, kappa, np.zeros((self.E, self.S, self.D, 0), np.float32), ob
        skip = np.where(self.pan_transmit, self.pan_host, -1)
        obp, _ = ph.obstruction_db(pos, self.pan, self.box, self.wall, self.ghz,
                                   np.broadcast_to(skip[:, None], (self.E, self.D, self.P)))
        a_dp, side_d = ph.panel_leg(pos, self.pan, self.pan_n, obp, self.ghz)
        ss, sd = self.side_s[:, :, None], side_d[:, None]
        ok = np.where(self.pan_transmit[:, None, None], ss * sd < 0, (ss > 0) & (sd > 0))
        via = self.pan_amp[:, None, None] * self.a_sp[:, :, None] * a_dp[:, None] * ok
        return amp, kappa, via * self.pmask[:, None, None], ob

    def _rate(self, amp):
        """bit/s for amplitudes (E, S, D, ...)."""
        x = (slice(None),) + (None,) * (amp.ndim - 1)
        snr = amp ** 2 * self.p_w[(...,) + (None,) * (amp.ndim - 2)] / self.noise_w[x]
        return self.bw[x] * ph.spectral_efficiency(snr, self.shannon[x])

    def _links(self):
        """Expected links at the current positions, used by the planner and the policy."""
        amp, kappa, via, self.ob_db = self._amps(self.pos)
        amp = amp * MEAN_FADE
        self.r_dir = self._rate(amp)
        best = via.max(-1) if self.P else np.zeros_like(amp)
        self.r_best = np.maximum(self._rate(amp + best), self.r_dir)

    # ------------------------------------------------------------------ step

    def time_left(self):
        return np.maximum(self.T - self.slot * self.dt, 0.0)

    def active(self, t=None):
        t = (self.slot * self.dt if t is None else t)[:, None]
        return self.smask & (self.w0 <= t) & (t < self.w1) & (self.left > 1.0)

    def step(self, cmd):
        """cmd: (E, D, 3) wanted velocity in m/s. Returns per-scenario bits and energy of the slot."""
        dt = self.dt[:, None]
        run = self.slot < self.slots                       # shorter missions idle at the end
        fly = self.dmask & ~self.landed & run[:, None]
        cmd = self._return_home(np.array(cmd, np.float32), fly)
        end, v1, mid, evasive = self._safe_move(cmd, fly)
        # energy: Simpson on the velocity, which changes linearly within the slot
        e = 0.0
        climb = np.maximum((end[..., 2] - self.pos[..., 2]) / dt, 0)
        n = 6
        for i in range(n + 1):
            v = self.vel[..., :2] + (v1[..., :2] - self.vel[..., :2]) * i / n - self.wind[:, None]
            c = 1 if i in (0, n) else (4 if i % 2 else 2)
            e = e + c * ph.flight_power(np.linalg.norm(v, axis=-1), climb)
        e = e * dt / (3 * n) * fly
        self.energy += e
        self.battery = np.maximum(self.battery - e, 0.0)
        self.stats["evasive"] += (evasive & fly).sum(1)

        if self.moving:
            self._move_sensors(run)
        bits, served, panel = self._communicate(mid, fly)
        self.pos, self.vel = end, np.where(fly[..., None], v1, 0).astype(np.float32)
        self.slot += 1
        self.last_drone = served
        d_home = np.linalg.norm(self.pos[..., :2] - self.home, axis=-1)
        # a drone that came back for its battery lands and stays down
        self.landed |= self.returning & (d_home < 8.0) & np.isfinite(self.battery)
        self._links()
        self.obs_cache = None
        return bits.sum(1), e.sum(1), {"served": served, "panel": panel, "bits": bits}

    def _return_home(self, cmd, fly):
        to = self.home - self.pos[..., :2]
        d = np.linalg.norm(to, axis=-1)
        unit = to / np.maximum(d, 1e-6)[..., None]
        brake = d
        if self.routes:
            d, unit = self._detours(d, unit)
        speed = RETURN_SPEED * self.v_max[:, None]
        spare = np.maximum(RETURN_SPARE, self.nd - 1)
        after = (self.time_left() - spare * self.dt)[:, None]
        turn = np.linalg.norm(unit * self.v_max[:, None, None] - self.vel[..., :2], axis=-1)
        late = d >= speed * np.maximum(after - turn / self.a_max[:, None], 0) - 1e-6
        # battery: energy to fly home at 15 m/s into the actual wind, plus six slots and 20 %
        v = np.minimum(15.0, self.v_max)[:, None]
        p_home = ph.flight_power(np.linalg.norm(unit * v[..., None] - self.wind[:, None], axis=-1))
        need = 1.2 * (d / v + 6 * self.dt[:, None]) * np.maximum(p_home, 1.5 * ph.P_MIN)
        self.returning |= self.battery <= need
        go = (late | self.returning) & fly
        # behind schedule: up to full speed
        rush = d / np.maximum(self.time_left()[:, None] - 2 * self.dt[:, None], self.dt[:, None])
        speed = np.clip(rush, speed, self.v_max[:, None])
        # slowing down as 0.4 d / dt settles on the pad without overshoot
        v_home = np.minimum(np.where(self.returning & ~late, v, speed), 0.4 * brake / self.dt[:, None])
        cmd[..., :2] = np.where(go[..., None], unit * v_home[..., None], cmd[..., :2])
        self.stats["overridden"] += go.sum(1)
        self.overridden = go
        return cmd

    def _detours(self, d, unit):
        """Distance and direction home where a keep-out area is in the way."""
        d, unit = d.copy(), unit.copy()
        a = np.arange(32) * 2 * np.pi / 32
        ring = np.stack([np.cos(a), np.sin(a)], 1)
        for e, field in self.routes.items():
            n = self.nd[e]
            p, h = self.pos[e, :n, :2], self.home[e, :n]
            t = np.linspace(0, 1, 40)[:, None, None]
            line = (p + t * (h - p)).reshape(1, -1, 2)
            hit = in_rects(line, self.keepout[e:e + 1], 4.0)[0].any(-1).reshape(40, n).any(0)
            if not hit.any():
                continue
            q = p[:, None] + 1.8 * GRID * ring                        # one look around the drone
            top = np.array(field.shape) - 1
            look = lambda x: field[tuple(np.clip(np.round(x / GRID).astype(int), 0, top)      # noqa: E731
                                         .reshape(-1, 2).T)].reshape(x.shape[:-1])
            out = ((q < 0) | (q > self.area[e])).any(-1)
            best = np.where(out, np.inf, look(q)).argmin(1)
            d[e, :n] = np.where(hit, np.maximum(look(p), d[e, :n]), d[e, :n])
            unit[e, :n] = np.where(hit[:, None], ring[best], unit[e, :n])
        return d, unit

    def _safe_move(self, cmd, fly):
        E, D, dt = self.E, self.D, self.dt[:, None]
        sp = np.linalg.norm(cmd[..., :2], axis=-1, keepdims=True)
        want = cmd[..., :2] * np.minimum(1, self.v_max[:, None, None] / np.maximum(sp, 1e-6))
        dv = want - self.vel[..., :2]
        nd = np.linalg.norm(dv, axis=-1, keepdims=True)
        v1 = self.vel[..., :2] + dv * np.minimum(1, (self.a_max * self.dt)[:, None, None] / np.maximum(nd, 1e-6))
        move = 0.5 * (self.vel[..., :2] + v1) * dt[..., None]
        rise = np.clip(cmd[..., 2], -self.climb[:, None], self.climb[:, None]) * dt
        z_want = np.clip(self.pos[..., 2] + rise, self.alt[:, None, 0], self.alt[:, None, 1])
        z_top = np.minimum(self.pos[..., 2] + self.climb[:, None] * dt, self.alt[:, None, 1])

        c, s = _MV[:, 0], _MV[:, 1]                         # rotate and shrink the move
        dx, dy = move[..., None, 0], move[..., None, 1]
        cand = np.stack([c * dx - s * dy, s * dx + c * dy], -1) + self.pos[..., None, :2]   # E,D,C,2
        half = 0.5 * (cand + self.pos[..., None, :2])
        ok = ((cand >= 0) & (cand <= self.area[:, None, None])).all(-1)
        if self.keepout.shape[1]:
            ok &= ~in_rects(cand, self.keepout, 3.0).any(-1) & ~in_rects(half, self.keepout, 3.0).any(-1)
        z = np.broadcast_to(z_want[..., None], ok.shape).copy()
        if self.low.shape[1]:
            h = self.low[:, None, None, :, 6] + CLEARANCE
            f_end = np.where(in_rects(cand, self.low, 3.0), h, 0).max(-1)
            f_mid = np.where(in_rects(half, self.low, 3.0), h, 0).max(-1)
            z = np.maximum(z, np.maximum(f_end, 2 * f_mid - self.pos[..., None, 2]))
            # a roof in the way of the wanted move that is too high to clear yet: climb meanwhile
            wait = z[..., :1] > z_top[..., None] + 1e-3
            z = np.where(wait, np.maximum(z, z_top[..., None]), z)
            z_want = np.where(wait[..., 0], z_top, z_want)
        ok &= z <= z_top[..., None] + 1e-3
        ok[..., -1] = True                                  # staying put is always possible
        z[..., -1] = np.clip(z_want, self.pos[..., 2], None)

        end = self.pos.copy()
        pick = np.zeros((E, D), int)
        ar = np.arange(E)
        near_base = (np.linalg.norm(self.pos[..., :2] - self.base[:, None], axis=-1)
                     <= self.base_r[:, None] + 4 * self.sep[:, None])
        for k in range(D):                                  # one after the other: later drones yield
            p = np.concatenate([cand[:, k], z[:, k, :, None]], -1)                          # E,C,3
            dist = np.linalg.norm(p[:, :, None] - end[:, None], axis=-1)
            dist[:, :, k] = np.inf
            dist = np.where((self.dmask & ~self.landed)[:, None], dist, np.inf)
            both = (near_base & near_base[:, k:k + 1])[:, None]      # closer spacing around the base
            gap = np.where(both, 0.5, 1.0) * self.sep[:, None, None]
            free = ok[:, k] & (dist >= gap).all(-1)
            stay = np.append(self.pos[:, k, :2], self.pos[:, k, 2:], 1)
            j = np.where(free.any(1), free.argmax(1), len(MOVES))
            pick[:, k] = j
            chosen = np.where((j < len(MOVES))[:, None], p[ar, np.minimum(j, len(MOVES) - 1)], stay)
            end[:, k] = np.where(fly[:, k, None], chosen, self.pos[:, k])
        evasive = pick > 0
        shift = (end[..., :2] - self.pos[..., :2]) / dt[..., None]
        v_new = np.where(evasive[..., None], shift, v1)
        mid = 0.5 * (self.pos + end)
        nominal = self.pos[..., :2] + (3 * self.vel[..., :2] + v1) / 8 * dt[..., None]
        mid[..., :2] = np.where((evasive | ~fly)[..., None], mid[..., :2], nominal)
        vz = (end[..., 2] - self.pos[..., 2]) / dt
        return end.astype(np.float32), np.concatenate([v_new, vz[..., None]], -1), mid.astype(np.float32), evasive

    def _move_sensors(self, run):
        step = self.sen_v * (self.dt * run)[:, None, None]
        new = self.sen[..., :2] + step
        out = (new < self.sen_box[..., :2]) | (new > self.sen_box[..., 2:])
        if self.box.shape[1]:
            out |= in_rects(new, self.box, 0.5).any(-1)[..., None] & (self.indoor < 0)[..., None]
        self.sen_v = np.where(out, -self.sen_v, self.sen_v)
        self.sen[..., :2] = np.where(out.any(-1, keepdims=True), self.sen[..., :2], new)
        self._sensor_panel()

    def _communicate(self, mid, fly):
        E, S, D, P = self.E, self.S, self.D, self.P
        amp, kappa, via, _ = self._amps(mid)
        f = self.fade[:, min(self.slot, self.M - 1)]
        h = amp * np.abs(np.sqrt(kappa / (kappa + 1)) + np.sqrt(1 / (kappa + 1)) * f)
        if self.imagined:                                   # a drone's own forecast: no fading known
            h = amp * MEAN_FADE
        t = self.slot * self.dt + 0.5 * self.dt
        on = self.active(t)[:, :, None, None] & fly[:, None, :, None]
        cap = np.concatenate([self._rate(h)[..., None], self._rate(h[..., None] + via)], -1)
        val = np.minimum(cap * self.dt[:, None, None, None], self.left[:, :, None, None]) * on
        key = val.copy()
        key[..., 1:] /= PANEL_MIN_GAIN
        free = np.repeat(self.channels[:, None], D, 1)
        served, used = np.full((E, S), -1), np.full((E, S), -1)
        bits = np.zeros((E, S), np.float64)
        ar = np.arange(E)
        for _ in range(int((self.channels * self.nd).max())):
            flat = key.reshape(E, -1)
            j = flat.argmax(1)
            good = flat[ar, j] > 1.0
            if not good.any():
                break
            i, k, p = np.unravel_index(j, (S, D, P + 1))
            g = ar[good]
            i, k, p = i[good], k[good], p[good]
            bits[g, i], served[g, i], used[g, i] = val[g, i, k, p], k, p - 1
            free[g, k] -= 1
            key[g, i] = 0
            full = free[g, k] <= 0
            key[g[full], :, k[full]] = 0
            r = p > 0
            key[g[r], :, :, p[r]] = 0
        self.left = np.maximum(self.left - bits, 0).astype(np.float32)
        self.bits += bits
        self.stats["panel_bits"] += (bits * (used >= 0)).sum(1)
        return bits, served, used

    # ------------------------------------------------------------------ rewind

    STATE = ("sen", "sen_v", "left", "pos", "vel", "battery", "landed", "energy", "returning", "overridden", "last_drone", "bits",
             "r_dir", "r_best", "ob_db")

    def snapshot(self):
        return {k: getattr(self, k).copy() for k in self.STATE} | {
            "slot": self.slot, "stats": {k: v.copy() for k, v in self.stats.items()}}

    def restore(self, snap):
        """Go back to a snapshot of this very mission."""
        for k in self.STATE:
            setattr(self, k, snap[k].copy())
        self.slot = snap["slot"]
        self.stats = {k: v.copy() for k, v in snap["stats"].items()}
        if self.moving:
            self._sensor_panel()

    # ------------------------------------------------------------------ results

    def results(self) -> dict:
        """Per-scenario results of the finished missions."""
        b, e = self.bits.sum(1), self.energy.sum(1)
        d = np.linalg.norm(self.pos[..., :2] - self.home, axis=-1)
        centre = np.linalg.norm(self.pos[..., :2] - self.base[:, None], axis=-1)
        hard = self.hard.any(1)
        return {
            "bits_per_joule": b / np.maximum(e, 1e-9),
            "delivered": b / self.data.sum(1),
            "hard_delivered": np.where(hard, (self.bits * self.hard).sum(1)
                                       / np.maximum((self.data * self.hard).sum(1), 1), np.nan),
            "sensors_done": ((self.left <= 1) & self.smask).sum(1) / self.smask.sum(1),
            "energy_kj": e / 1e3,
            "home": ((d <= PAD_RADIUS) | (centre <= self.base_r[:, None]) | ~self.dmask).all(1).astype(float),
            "battery_ok": ((self.battery > 0) | ~self.dmask).all(1).astype(float),
            "panel_share": self.stats["panel_bits"] / np.maximum(b, 1),
            "evasive_share": self.stats["evasive"] / (self.nd * self.slots),
        }
