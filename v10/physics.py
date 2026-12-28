"""Batched physics: walls, diffraction, air-to-ground links, panels, flight power.

Array shapes start with the batch axis E (one entry per scenario), then N sensors, D drones,
P panels, B buildings. Padding is handled by the callers with masks.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError:                # works without numba, about ten times slower
    njit = None

C = 299_792_458.0
INDOOR_DB_PER_M = 0.5              # 3GPP TR 38.901, 7.4.3
KAPPA_DIRECT_DB, KAPPA_PANEL_DB = 5.0, 10.0
ALH_A, ALH_B, ETA_LOS, ETA_NLOS = 9.61, 0.16, 1.0, 20.0   # Al-Hourani et al. 2014, urban
ELEM_Q = 0.57                      # element pattern cos^q (same model as v9, Tang et al. 2021)
NO_PATH_DB = 400.0


def fspl_db(d, ghz):
    return 20.0 * np.log10(np.maximum(d, 1.0)) + 20.0 * np.log10(4.0 * np.pi * ghz * 1e9 / C)


def local_xy(p, box):
    """Points (E, N, >=2) in the frame of every box (E, B, 7): (E, N, B, 2)."""
    dx = p[:, :, None, 0] - box[:, None, :, 0]
    dy = p[:, :, None, 1] - box[:, None, :, 1]
    c, s = box[:, None, :, 4], box[:, None, :, 5]
    return np.stack([c * dx + s * dy, -s * dx + c * dy], -1)


def obstruction_numpy(p, q, box, wall_db, ghz, skip_p=None):
    """Extra loss (E, N, M) of the straight links p (E, N, 3) -> q (E, M, 3), and a blocked flag.

    Two parallel paths add in power: through the walls (every wall crossed plus 0.5 dB per metre
    indoors) and over the roof that sticks out most (single knife edge, ITU-R P.526).
    box: (E, B, 7) = cx, cy, half w, half d, cos, sin, height; unused boxes have height 0.
    skip_p: (E, N, M) index of a building whose walls the link does not pay for (-1 = none).
    """
    E, N, M = p.shape[0], p.shape[1], q.shape[1]
    B = box.shape[1]
    if B == 0:
        return np.zeros((E, N, M), np.float32), np.zeros((E, N, M), bool)
    lp, lq = local_xy(p, box), local_xy(q, box)
    a = np.empty((E, N, 1, B, 3), np.float32)
    a[..., :2] = lp[:, :, None]
    a[..., 2] = p[:, :, None, None, 2]
    b = np.empty((E, 1, M, B, 3), np.float32)
    b[..., :2] = lq[:, None]
    b[..., 2] = q[:, None, :, None, 2]
    d = b - a
    d = np.where(np.abs(d) < 1e-6, 1e-6, d)
    half = box[:, None, None, :, 2:4]
    lo = np.concatenate([-half, np.full(half.shape[:-1] + (1,), -1.0, np.float32)], -1)
    hi = np.concatenate([half, box[:, None, None, :, 6:7]], -1)
    t1, t2 = (lo - a) / d, (hi - a) / d
    t_in, t_out = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
    hit = (t_in < t_out) & (t_out > 1e-5) & (t_in < 1 - 1e-5) & (box[:, None, None, :, 6] > 0)
    t0, t3 = np.clip(t_in, 0, 1), np.clip(t_out, 0, 1)
    length = np.linalg.norm(q[:, None] - p[:, :, None], axis=-1)[..., None]
    walls = (t_in > 1e-5).astype(np.float32) + (t_out < 1 - 1e-5)
    loss_b = walls * wall_db[:, None, None, :]
    own = np.zeros_like(hit)
    if skip_p is not None:
        own = np.arange(B) == skip_p[..., None]
        loss_b = np.where(own, 0.0, loss_b)
    loss_b = loss_b + INDOOR_DB_PER_M * (t3 - t0) * length
    through = np.where(hit, loss_b, 0.0).sum(-1)

    # knife edge at the entry or exit of each box, whichever obstructs more
    lam = (C / (ghz * 1e9))[:, None, None, None]
    ground = np.sqrt(np.sum((q[:, None, :, :2] - p[:, :, None, :2]) ** 2, -1))[..., None]
    nu = np.full(hit.shape, -9.0, np.float32)
    for t in (t0, t3):
        d1 = np.maximum(t * ground, 1.0)
        d2 = np.maximum((1 - t) * ground, 1.0)
        rise = box[:, None, None, :, 6] - (a[..., 2] + t * d[..., 2])
        nu = np.maximum(nu, rise * np.sqrt(2.0 / lam * (1.0 / d1 + 1.0 / d2)))
    knife = 6.9 + 20.0 * np.log10(np.sqrt((nu - 0.1) ** 2 + 1.0) + nu - 0.1)
    inside = (t_in <= 1e-5) | (t_out >= 1 - 1e-5)            # an indoor end cannot go over the roof
    knife = np.where(inside & ~own, NO_PATH_DB, np.maximum(knife, 0.0))
    over = np.where(hit, knife, 0.0).max(-1)
    blocked = (hit & ~own).any(-1)
    loss = -10.0 * np.log10(10.0 ** (-np.minimum(through, NO_PATH_DB) / 10.0)
                            + 10.0 ** (-over / 10.0) + 1e-45)
    # with only its own building in the way there is no roof path to add
    only_own = hit.any(-1) & ~blocked
    loss = np.where(only_own, through, np.where(blocked, np.maximum(loss, 0.0), 0.0))
    return loss.astype(np.float32), blocked


def _obstruction_loops(p, q, box, wall_db, ghz, skip, loss, blocked):
    """Same as ``obstruction_numpy``, one link at a time (compiled)."""
    eps = 1e-5
    for e in range(p.shape[0]):
        lam = C / (ghz[e] * 1e9)
        for n in range(p.shape[1]):
            px, py, pz = p[e, n, 0], p[e, n, 1], p[e, n, 2]
            for m in range(q.shape[1]):
                vx, vy, vz = q[e, m, 0] - px, q[e, m, 1] - py, q[e, m, 2] - pz
                ground = np.sqrt(vx * vx + vy * vy)
                length = np.sqrt(ground * ground + vz * vz)
                through, over, hit_own, hit_other = 0.0, 0.0, False, False
                for b in range(box.shape[1]):
                    h = box[e, b, 6]
                    if h <= 0:
                        continue
                    dx, dy, c, s = px - box[e, b, 0], py - box[e, b, 1], box[e, b, 4], box[e, b, 5]
                    ax, ay = c * dx + s * dy, -s * dx + c * dy
                    ux, uy = c * vx + s * vy, -s * vx + c * vy
                    t_in, t_out = -1e30, 1e30
                    for a, u, lo, hi in ((ax, ux, -box[e, b, 2], box[e, b, 2]),
                                         (ay, uy, -box[e, b, 3], box[e, b, 3]), (pz, vz, -1.0, h)):
                        if abs(u) < 1e-6:
                            u = 1e-6
                        t1, t2 = (lo - a) / u, (hi - a) / u
                        t_in, t_out = max(t_in, min(t1, t2)), min(t_out, max(t1, t2))
                    if not (t_in < t_out and t_out > eps and t_in < 1 - eps):
                        continue
                    own = skip[e, n, m] == b
                    t0, t3 = max(t_in, 0.0), min(t_out, 1.0)
                    if not own:
                        through += wall_db[e, b] * ((t_in > eps) + (t_out < 1 - eps))
                    through += INDOOR_DB_PER_M * (t3 - t0) * length
                    if own:
                        hit_own = True
                    else:
                        hit_other = True
                        if t_in <= eps or t_out >= 1 - eps:
                            over = NO_PATH_DB
                            continue
                    nu = -9.0
                    for t in (t0, t3):
                        d1, d2 = max(t * ground, 1.0), max((1 - t) * ground, 1.0)
                        nu = max(nu, (h - pz - t * vz) * np.sqrt(2 / lam * (1 / d1 + 1 / d2)))
                    over = max(over, 6.9 + 20 * np.log10(np.sqrt((nu - .1) ** 2 + 1) + nu - .1), 0.0)
                if hit_other:
                    x = 10 ** (-min(through, NO_PATH_DB) / 10) + 10 ** (-over / 10) + 1e-45
                    loss[e, n, m] = max(-10 * np.log10(x), 0.0)
                    blocked[e, n, m] = True
                elif hit_own:
                    loss[e, n, m] = through


if njit is not None:
    _obstruction_loops = njit(cache=True, fastmath={"contract", "arcp", "nsz"})(_obstruction_loops)


def obstruction_db(p, q, box, wall_db, ghz, skip_p=None):
    """Loss (E, N, M) in dB and blocked flag; see ``obstruction_numpy``."""
    if njit is None or box.shape[1] == 0:
        return obstruction_numpy(p, q, box, wall_db, ghz, skip_p)
    shape = (p.shape[0], p.shape[1], q.shape[1])
    loss, blocked = np.zeros(shape, np.float32), np.zeros(shape, np.bool_)
    skip = np.full(shape, -1) if skip_p is None else np.ascontiguousarray(skip_p).astype(np.int64)
    f = lambda x: np.ascontiguousarray(x, dtype=np.float64)          # noqa: E731
    _obstruction_loops(f(p), f(q), f(box), f(wall_db), f(ghz), skip, loss, blocked)
    return loss, blocked


def direct_link(sensor, drone, obstruction, blocked, ghz):
    """Large-scale loss (dB) and Rician factor of sensor -> drone links, (E, N, D)."""
    v = drone[:, None] - sensor[:, :, None]
    d = np.maximum(np.linalg.norm(v, axis=-1), 1.0)
    elev = np.degrees(np.arcsin(np.clip(np.abs(v[..., 2]) / d, 0.0, 1.0)))
    p_los = 1.0 / (1.0 + ALH_A * np.exp(-ALH_B * (elev - ALH_A)))    # street clutter
    loss = fspl_db(d, ghz[:, None, None]) + p_los * ETA_LOS + (1 - p_los) * ETA_NLOS + obstruction
    return loss, np.where(blocked, 0.0, p_los * 10.0 ** (KAPPA_DIRECT_DB / 10.0))


def rician_mean_amp(kappa_db: float) -> float:
    """E|h| of a unit-power Rician coefficient."""
    k = 10.0 ** (kappa_db / 10.0)
    x = k / 2.0
    t = np.linspace(0.0, np.pi, 4001)
    i0 = np.trapezoid(np.exp(x * (np.cos(t) - 1)), t) / np.pi     # e^-x I0(x)
    i1 = np.trapezoid(np.exp(x * (np.cos(t) - 1)) * np.cos(t), t) / np.pi
    return float(np.sqrt(np.pi / (4 * (k + 1))) * ((1 + k) * i0 + k * i1))


FADE = rician_mean_amp(KAPPA_PANEL_DB)


def panel_leg(points, panel, normal, obstruction, ghz):
    """One hop point <-> panel: amplitude per element (E, N, P) and the side of the panel (+1/-1)."""
    v = points[:, :, None] - panel[:, None]
    d = np.maximum(np.linalg.norm(v, axis=-1), 1.0)
    cos = (v * normal[:, None]).sum(-1) / d
    gain = np.sqrt(np.pi * 2.0 * (ELEM_Q + 1.0)) * np.abs(cos) ** ELEM_Q
    loss = fspl_db(d, ghz[:, None, None]) + obstruction
    return np.sqrt(gain) * 10.0 ** (-loss / 20.0) * FADE, np.sign(cos)


def quantisation(bits):
    """Mean amplitude kept by b-bit phases: sinc(1 / 2^b)."""
    bits = np.asarray(bits)
    return np.where(bits > 0, np.sinc(1.0 / 2.0 ** np.maximum(bits, 1)), 1.0)


def spectral_efficiency(snr, shannon):
    se = np.log2(1.0 + snr)
    return np.where(shannon, se, np.minimum(0.75 * se, 7.4))


# ---- flight: Zeng, Xu, Zhang 2019 rotary-wing model, plus lifting the drone's weight when climbing
P_BLADE, P_INDUCED, U_TIP, V0, DRAG, RHO, SOLIDITY, DISC, WEIGHT = (
    79.8563, 88.6279, 120.0, 4.03, 0.6, 1.225, 0.05, 0.503, 20.0)


def flight_power(airspeed, climb=0.0):
    v = airspeed
    induced = np.sqrt(np.maximum(np.sqrt(1 + v ** 4 / (4 * V0 ** 4)) - v ** 2 / (2 * V0 ** 2), 0.0))
    return (P_BLADE * (1 + 3 * v ** 2 / U_TIP ** 2) + P_INDUCED * induced
            + 0.5 * DRAG * RHO * SOLIDITY * DISC * v ** 3 + WEIGHT * np.maximum(climb, 0.0))


_vs = np.linspace(0, 30, 3001)
V_CRUISE = float(_vs[np.argmin(flight_power(_vs))])     # most efficient airspeed
P_MIN = float(flight_power(V_CRUISE))
