"""Links between buildings: clear paths, reflections off walls and ground, roofs, corners, walls.

v10 knew only the straight path. Compared with ray tracing in real streets (docs/radio_check.md) that made blocked links
about 30 dB too weak: it ignored signals bouncing off other buildings and charged a statistical city loss on top of the
real buildings. Here every link adds the power of
  * the straight path, if clear;
  * single reflections off the buildings' walls and the ground (image method, Fresnel coefficients);
  * two-wall reflections (the same method, nearest walls only);
  * bending over roofs and around corners (knife edge, ITU-R P.526);
  * the way straight through the walls (3GPP TR 38.901 losses).
Loss is relative to free space over the straight distance. All arrays have the batch axis E first, as in v10.
"""
from __future__ import annotations

import math

import numpy as np

from v10.physics import C, INDOOR_DB_PER_M

try:
    from numba import njit
except ImportError as e:                                    # pragma: no cover
    raise ImportError("v11 needs numba: pip install numba") from e

# ITU-R P.2040-3: relative permittivity a f^b and conductivity c f^d (f in GHz)
ITU = {"concrete": (5.24, 0.0, 0.0462, 0.7822), "coated_glass": (6.31, 0.0, 0.0036, 1.3394),
       "glass": (6.31, 0.0, 0.0036, 1.3394), "wood": (1.99, 0.0, 0.0047, 1.0718)}
COATED = 0.8                        # metal-coated glass reflects most of the power at every angle


def permittivity(material, ghz):
    a, b, c, d = ITU[material]
    return a * ghz ** b, -17.98 * c * ghz ** d / ghz


@njit(cache=True, fastmath=True)
def _reflect(cosi, er, ei, vertical):
    """Power reflected at a wall (field along the wall's height: ``vertical``) or the ground."""
    if er < 0:                                              # marks coated glass
        return -er
    eps = complex(er, ei)
    root = np.sqrt(eps - (1 - cosi * cosi))
    r = (cosi - root) / (cosi + root) if vertical else (eps * cosi - root) / (eps * cosi + root)
    return r.real ** 2 + r.imag ** 2


@njit(cache=True, fastmath=True)
def _clear(ax, ay, az, bx, by, bz, box, own1, own2, n):
    """Is the segment a-b free of buildings? ``own`` boxes are touched at the end points only."""
    vx, vy, vz = bx - ax, by - ay, bz - az
    L2 = vx * vx + vy * vy + 1e-12
    low = min(az, bz)
    for b in range(n):
        h = box[b, 6]
        if h <= low:
            continue
        dx, dy = box[b, 0] - ax, box[b, 1] - ay
        t = min(max((dx * vx + dy * vy) / L2, 0.0), 1.0)
        ex, ey = dx - t * vx, dy - t * vy
        if ex * ex + ey * ey > box[b, 7]:
            continue
        c, s = box[b, 4], box[b, 5]
        px, py = -(c * dx + s * dy), -(-s * dx + c * dy)
        ux, uy = c * vx + s * vy, -s * vx + c * vy
        shrink = 0.02 if (b == own1 or b == own2) else 0.0
        t0, t1 = 0.0, 1.0
        for p, u, r in ((px, ux, box[b, 2] - shrink), (py, uy, box[b, 3] - shrink)):
            if abs(u) < 1e-9:
                if abs(p) >= r:
                    t0 = 2.0
                    break
            else:
                k1, k2 = (-r - p) / u, (r - p) / u
                if k1 > k2:
                    k1, k2 = k2, k1
                t0, t1 = max(t0, k1), min(t1, k2)
        if t0 >= t1:
            continue
        z0, z1 = az + t0 * vz, az + t1 * vz
        if min(z0, z1) < h - shrink:
            return False
    return True


@njit(cache=True, fastmath=True)
def _straight(ax, ay, az, bx, by, bz, box, wall, lam, skip, n):
    """Straight path: (blocked by others, dB through walls, dB over roofs, dB around corners, own dB)."""
    vx, vy, vz = bx - ax, by - ay, bz - az
    ground = math.sqrt(vx * vx + vy * vy)
    length = math.sqrt(ground * ground + vz * vz)
    L2 = ground * ground + 1e-12
    low = min(az, bz)
    through, roof, side, own, blocked = 0.0, 0.0, 0.0, 0.0, False
    for b in range(n):
        h = box[b, 6]
        if h <= low:
            continue
        dx, dy = box[b, 0] - ax, box[b, 1] - ay
        t = min(max((dx * vx + dy * vy) / L2, 0.0), 1.0)
        ex, ey = dx - t * vx, dy - t * vy
        if ex * ex + ey * ey > box[b, 7]:
            continue
        c, s = box[b, 4], box[b, 5]
        px, py = -(c * dx + s * dy), -(-s * dx + c * dy)
        ux, uy = c * vx + s * vy, -s * vx + c * vy
        t0, t1 = -1e30, 1e30
        for p, u, r in ((px, ux, box[b, 2]), (py, uy, box[b, 3])):
            if abs(u) < 1e-9:
                u = 1e-9
            k1, k2 = (-r - p) / u, (r - p) / u
            t0, t1 = max(t0, min(k1, k2)), min(t1, max(k1, k2))
        if abs(vz) > 1e-9:                                   # below the roof only
            k = (h - az) / vz
            if vz > 0:
                t1 = min(t1, k)
            else:
                t0 = max(t0, k)
        if not (t0 < t1 and t1 > 1e-5 and t0 < 1 - 1e-5):
            continue
        a, e = max(t0, 0.0), min(t1, 1.0)
        loss = INDOOR_DB_PER_M * (e - a) * length
        if b == skip:
            own += loss
            continue
        blocked = True
        ends = t0 <= 1e-5 or t1 >= 1 - 1e-5
        through += loss + wall[b] * ((t0 > 1e-5) + (t1 < 1 - 1e-5))
        if ends:                                             # one end is indoors
            roof, side = 400.0, 400.0
            continue
        nu = -9.0
        for q in (a, e):
            d1, d2 = max(q * ground, 1.0), max((1 - q) * ground, 1.0)
            nu = max(nu, (h - az - q * vz) * math.sqrt(2 / lam * (1 / d1 + 1 / d2)))
        roof = max(roof, 6.9 + 20 * math.log10(math.sqrt((nu - .1) ** 2 + 1) + nu - .1))
        # around the nearer side: how far the outermost corner sticks out of the path on each side
        left, right, dl, dr = 0.0, 0.0, 1.0, 1.0
        for i in (-1, 1):
            for j in (-1, 1):
                gx, gy = i * box[b, 2] - px, j * box[b, 3] - py
                along, off = (gx * ux + gy * uy) / ground, (gx * uy - gy * ux) / ground
                if off > left:
                    left, dl = off, along
                if -off > right:
                    right, dr = -off, along
        nu = 1e9
        for off, along in ((left, dl), (right, dr)):
            d1, d2 = max(along, 1.0), max(ground - along, 1.0)
            nu = min(nu, off * math.sqrt(2 / lam * (1 / d1 + 1 / d2)))
        side = max(side, 6.9 + 20 * math.log10(math.sqrt((nu - .1) ** 2 + 1) + nu - .1))
    return blocked, through, roof, side, own


@njit(cache=True, fastmath=True)
def _visible(ax, ay, az, box, b, nx, ny, cx, cy, half, n):
    """Is any of 15 points spread over a wall in view of a?"""
    h = box[b, 6]
    for z in (0.5 * h, 0.95 * h, min(2.0, 0.2 * h)):
        for u in (0.0, -0.5, 0.5, -0.95, 0.95):
            x, y = cx - ny * u * half + 0.03 * nx, cy + nx * u * half + 0.03 * ny
            if _clear(ax, ay, az, x, y, z, box, b, -1, n):
                return True
    return False


@njit(cache=True, fastmath=True)
def _walls(ax, ay, az, box, reach, n, seen, out):
    """Walls that face point a, if ``seen`` only those it can see some of: rows (box, normal x, y, distance, corner, along x, y, half length, height)."""
    m = 0
    for b in range(n):
        if box[b, 6] <= 0:
            continue
        dx, dy = ax - box[b, 0], ay - box[b, 1]
        if dx * dx + dy * dy > (reach + box[b, 2] + box[b, 3]) ** 2:
            continue
        c, s = box[b, 4], box[b, 5]
        for k in range(4):
            nx, ny = (c, s) if k == 0 else (-s, c) if k == 1 else (-c, -s) if k == 2 else (s, -c)
            off = box[b, 2] if k % 2 == 0 else box[b, 3]
            d = dx * nx + dy * ny - off
            if d > 0.05:
                if seen and not _visible(ax, ay, az, box, b, nx, ny, box[b, 0] + nx * off, box[b, 1] + ny * off,
                                         box[b, 3] if k % 2 == 0 else box[b, 2], n):
                    continue
                out[m, 0], out[m, 1], out[m, 2], out[m, 3] = b, nx, ny, d
                out[m, 4], out[m, 5] = box[b, 0] + nx * off, box[b, 1] + ny * off
                out[m, 6] = box[b, 3] if k % 2 == 0 else box[b, 2]
                out[m, 7] = box[b, 6]
                m += 1
    return m


@njit(cache=True, fastmath=True)
def _bounce(ix, iy, iz, bx, by, bz, W):
    """Where the segment from an image point i to b crosses wall W: (hit, x, y, z)."""
    nx, ny = W[1], W[2]
    di, db = (ix - W[4]) * nx + (iy - W[5]) * ny, (bx - W[4]) * nx + (by - W[5]) * ny
    if di >= 0 or db <= 0.05:
        return False, 0.0, 0.0, 0.0
    t = di / (di - db)
    x, y, z = ix + t * (bx - ix), iy + t * (by - iy), iz + t * (bz - iz)
    if z <= 0 or z >= W[7] or abs(-(x - W[4]) * ny + (y - W[5]) * nx) >= W[6]:
        return False, 0.0, 0.0, 0.0
    return True, x, y, z


@njit(cache=True, fastmath=True)
def _echoes(ax, ay, az, bx, by, bz, box, eps, g_eps, n, WA, ma, WB, mb, second):
    """Power of all reflections, relative to free space over the straight distance."""
    d0 = (bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2
    total, two = 0.0, 0.0
    # ground
    t = az / max(az + bz, 1e-9)
    gx, gy = ax + t * (bx - ax), ay + t * (by - ay)
    d = d0 + 4 * az * bz
    if _clear(ax, ay, az, gx, gy, 0.0, box, -1, -1, n) and _clear(gx, gy, 0.0, bx, by, bz, box, -1, -1, n):
        total += d0 / d * _reflect((az + bz) / math.sqrt(d), g_eps[0], g_eps[1], False)
    for i in range(ma):
        W = WA[i]
        ix, iy = ax - 2 * W[3] * W[1], ay - 2 * W[3] * W[2]
        ok, x, y, z = _bounce(ix, iy, az, bx, by, bz, W)
        k = int(W[0])
        if ok:
            d = (bx - ix) ** 2 + (by - iy) ** 2 + (bz - az) ** 2
            cosi = abs((bx - ix) * W[1] + (by - iy) * W[2]) / math.sqrt(d)
            p = d0 / d * _reflect(cosi, eps[k, 0], eps[k, 1], True)
            if p > 1e-7 and _clear(x, y, z, bx, by, bz, box, k, -1, n) and _clear(ax, ay, az, x, y, z, box, k, -1, n):
                total += p
        if not second:
            continue
        for j in range(mb):                                 # a -> wall W -> wall V -> b
            V = WB[j]
            if V[0] == W[0] or W[1] * V[1] + W[2] * V[2] > 0.95:
                continue
            jx, jy = bx - 2 * V[3] * V[1], by - 2 * V[3] * V[2]          # image of b behind V
            # the images a' and b' see each other through both walls
            di = (ix - W[4]) * W[1] + (iy - W[5]) * W[2]
            dj = (jx - W[4]) * W[1] + (jy - W[5]) * W[2]
            if dj <= 0.05:
                continue
            t = di / (di - dj)
            x, y, z = ix + t * (jx - ix), iy + t * (jy - iy), az + t * (bz - az)
            if z <= 0 or z >= W[7] or abs(-(x - W[4]) * W[2] + (y - W[5]) * W[1]) >= W[6]:
                continue
            ei, ej = (ix - V[4]) * V[1] + (iy - V[5]) * V[2], (jx - V[4]) * V[1] + (jy - V[5]) * V[2]
            if ei <= 0.05 or (x - V[4]) * V[1] + (y - V[5]) * V[2] <= 0.05:
                continue
            u = ei / (ei - ej)
            if u <= t:
                continue
            x2, y2, z2 = ix + u * (jx - ix), iy + u * (jy - iy), az + u * (bz - az)
            if z2 <= 0 or z2 >= V[7] or abs(-(x2 - V[4]) * V[2] + (y2 - V[5]) * V[1]) >= V[6]:
                continue
            d = (jx - ix) ** 2 + (jy - iy) ** 2 + (bz - az) ** 2
            r = math.sqrt(d)
            m = int(V[0])
            p = d0 / d * _reflect(abs((jx - ix) * W[1] + (jy - iy) * W[2]) / r, eps[k, 0], eps[k, 1], True) \
                * _reflect(abs((jx - ix) * V[1] + (jy - iy) * V[2]) / r, eps[m, 0], eps[m, 1], True)
            if p > 1e-7 and _clear(x2, y2, z2, bx, by, bz, box, m, -1, n) and \
                    _clear(x, y, z, x2, y2, z2, box, k, m, n) and _clear(ax, ay, az, x, y, z, box, k, -1, n):
                two += p
    return total, two


@njit(cache=True, fastmath=True)
def _facing(A, box, reach, use):
    """For every point the walls it can see: (E, N, most, 8) and their number (E, N)."""
    E, N = A.shape[0], A.shape[1]
    out, count = np.zeros((E, N, 4 * box.shape[1] + 1, 8)), np.zeros((E, N), np.int64)
    most = 1
    for e in range(E):
        n = 0
        while n < box.shape[1] and box[e, n, 6] > 0:
            n += 1
        for i in range(N):
            if use[e, i]:
                count[e, i] = _walls(A[e, i, 0], A[e, i, 1], A[e, i, 2], box[e], reach, n, True, out[e, i])
                most = max(most, count[e, i])
    return out[:, :, :most].copy(), count


@njit(cache=True, fastmath=True)
def _links(A, B, box, wall, eps, g_eps, ghz, skip, use, use_b, WA, ma, reach, second, parts, blocked):
    E, N, M = A.shape[0], A.shape[1], B.shape[1]
    WB = np.empty((4 * box.shape[1] + 1, 8))
    for e in range(E):
        n = 0
        while n < box.shape[1] and box[e, n, 6] > 0:
            n += 1
        lam = C / (ghz[e] * 1e9)
        for m in range(M):
            if not use_b[e, m]:
                continue
            bx, by, bz = B[e, m, 0], B[e, m, 1], B[e, m, 2]
            mb = _walls(bx, by, bz, box[e], reach, n, False, WB) if second else 0
            for i in range(N):
                if not use[e, i]:
                    continue
                ax, ay, az = A[e, i, 0], A[e, i, 1], A[e, i, 2]
                bad, thr, roof, side, own = _straight(ax, ay, az, bx, by, bz, box[e], wall[e], lam, skip[e, i, m], n)
                blocked[e, i, m] = bad
                parts[e, i, m, 0] = 0.0 if bad else 10 ** (-own / 10)
                parts[e, i, m, 1] = 10 ** (-min(thr, 300.0) / 10) if bad else 0.0
                parts[e, i, m, 2] = 10 ** (-roof / 10) if bad else 0.0
                parts[e, i, m, 3] = 10 ** (-side / 10) if bad else 0.0
                if ma[e, i] >= 0:
                    parts[e, i, m, 4], parts[e, i, m, 5] = _echoes(ax, ay, az, bx, by, bz, box[e], eps[e], g_eps[e],
                                                                   n, WA[e, i], ma[e, i], WB, mb, second)


_f = lambda x: np.ascontiguousarray(x, dtype=np.float64)                           # noqa: E731


def facing(A, box, use=None, reach=400.0):
    """Walls each point sees. Compute once for points that do not move and pass it to ``links``."""
    use = np.ones(A.shape[:2], bool) if use is None else np.ascontiguousarray(use)
    W, m = _facing(_f(A), _f(box), reach, use)
    return W, np.where(use, m, -1)


def links(A, B, box, wall, eps, g_eps, ghz, skip=None, use=None, use_b=None, seen=None, reach=250.0, second=True):
    """Powers of the path families (E, N, M, 6) between points A (E, N, 3) and B (E, M, 3), and whether
    the straight path is blocked. box (E, n, 8): v10's box plus the squared radius around it."""
    E, N, M = A.shape[0], A.shape[1], B.shape[1]
    parts, blocked = np.zeros((E, N, M, 6)), np.zeros((E, N, M), np.bool_)
    skip = np.full((E, N, M), -1) if skip is None else np.ascontiguousarray(skip).astype(np.int64)
    use = np.ones((E, N), bool) if use is None else np.ascontiguousarray(use)
    use_b = np.ones((E, M), bool) if use_b is None else np.ascontiguousarray(use_b)
    W, m = seen or facing(A, box, use)
    _links(_f(A), _f(B), _f(box), _f(wall), _f(eps), _f(g_eps), _f(ghz), skip, use, use_b, _f(W),
           m.astype(np.int64), reach, second, parts, blocked)
    return parts, blocked


# what single formulas miss: paths that bounce three times or bounce and then bend. Fitted on 14
# ray-traced training neighbourhoods at 3.5 and 28 GHz (docs/radio_check.md)
MORE = (0.53, 1.0)


def total(parts):
    """All path families together, relative to free space, with the fitted rest."""
    a, b = MORE
    bend = np.maximum(parts[..., 2], parts[..., 3])
    return parts.sum(-1) + a * bend ** b


def boxes(buildings, ghz, wall_db):
    """One scenario's buildings as arrays: box (n, 8), wall loss (n,), permittivity (n, 2)."""
    box, eps = np.zeros((len(buildings), 8)), np.zeros((len(buildings), 2))
    for i, b in enumerate(buildings):
        a = math.radians(b.angle)
        box[i] = b.x, b.y, b.w / 2, b.d / 2, math.cos(a), math.sin(a), b.h, (b.w ** 2 + b.d ** 2) / 4
        eps[i] = (-COATED, 0.0) if b.material == "coated_glass" else permittivity(b.material, ghz)
    return box, np.array([wall_db[b.material](ghz) for b in buildings]), eps
