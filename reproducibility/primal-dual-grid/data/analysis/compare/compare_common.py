"""Shared unit-sphere polygon geometry for the zone-geometry comparison.

Every polygon is a ring of unit vectors whose consecutive vertices are joined
by minor great-circle arcs (for curved-edge grids the ring is a densified
boundary, see README.md). Rings are stored flattened: ``verts`` (V, 3) and
``counts`` (N,), zone i owning rows offsets[i] : offsets[i] + counts[i].
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

FOUR_PI = 4.0 * math.pi

# --------------------------------------------------------------------------
# WGS84 geodetic <-> authalic latitude (exact closed form for q, Newton inverse)
# --------------------------------------------------------------------------
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
E2 = WGS84_F * (2.0 - WGS84_F)
E = math.sqrt(E2)


def _q(sin_phi):
    s = np.asarray(sin_phi, dtype=float)
    return (1.0 - E2) * (s / (1.0 - E2 * s * s)
                         - (1.0 / (2.0 * E)) * np.log((1.0 - E * s) / (1.0 + E * s)))


Q_P = float(_q(1.0))


def geodetic_to_authalic(phi):
    """Authalic latitude beta(phi) [rad], beta = asin(q(phi)/q_p), evaluated
    with atan2 and 1 - q/q_p formed as (q_p - q)/q_p to stay accurate near
    the poles."""
    phi = np.asarray(phi, dtype=float)
    s = np.sin(phi)
    q = _q(s)
    x = q / Q_P
    one_minus = (Q_P - np.abs(q)) / Q_P
    c = np.sqrt(np.clip(one_minus * (1.0 + np.abs(x)), 0.0, None))
    return np.arctan2(x, c)


def authalic_to_geodetic(beta):
    """Inverse of geodetic_to_authalic by Newton iteration on q(phi) = q_p sin(beta)."""
    beta = np.asarray(beta, dtype=float)
    target = Q_P * np.sin(beta)
    phi = beta.copy()
    for _ in range(12):
        s = np.sin(phi)
        c = np.cos(phi)
        f = _q(s) - target
        # dq/dphi = 2 (1 - e2) cos(phi) / (1 - e2 sin^2 phi)^2
        d = 2.0 * (1.0 - E2) * c / (1.0 - E2 * s * s) ** 2
        step = np.where(np.abs(d) > 1e-300, f / np.where(d == 0, 1, d), 0.0)
        phi = np.clip(phi - step, -math.pi / 2, math.pi / 2)
    return phi


def latlon_to_xyz(lat, lon):
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    cl = np.cos(lat)
    return np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)], axis=-1)


def xyz_to_latlon(p):
    p = np.asarray(p, dtype=float)
    return np.arctan2(p[..., 2], np.hypot(p[..., 0], p[..., 1])), np.arctan2(p[..., 1], p[..., 0])


# --------------------------------------------------------------------------
# Polygon measures
# --------------------------------------------------------------------------

def offsets_of(counts):
    o = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=o[1:])
    return o


def _next_index(counts):
    """Index of the following vertex within each ring (cyclic)."""
    counts = np.asarray(counts, dtype=np.int64)
    off = offsets_of(counts)
    idx = np.arange(off[-1], dtype=np.int64)
    nxt = idx + 1
    nxt[off[1:] - 1] = off[:-1]
    return nxt


def vos_signed(a, b, c):
    """Signed solid angle of the geodesic triangle (a, b, c), Van Oosterom &
    Strackee (1983): tan(E/2) = a.(b x c) / (1 + a.b + b.c + c.a). The triple
    product is formed from differences to limit cancellation for tiny cells."""
    num = np.einsum("...i,...i->...", a, np.cross(b - a, c - a))
    den = 1.0 + np.einsum("...i,...i->...", a, b) + np.einsum("...i,...i->...", b, c) \
        + np.einsum("...i,...i->...", c, a)
    return 2.0 * np.arctan2(num, den)


def arc_length(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.einsum("...i,...i->...", a, b))


def ring_area_perimeter(verts, counts, ref=None):
    """Signed area (fan from ``ref``, default the normalised vertex mean) and
    geodesic perimeter of every ring. Valid for any simple ring contained in
    the open hemisphere centred on its reference point."""
    verts = np.asarray(verts, dtype=float)
    counts = np.asarray(counts, dtype=np.int64)
    off = offsets_of(counts)
    zone = np.repeat(np.arange(len(counts)), counts)
    if ref is None:
        ref = np.add.reduceat(verts, off[:-1], axis=0)
        ref /= np.linalg.norm(ref, axis=1)[:, None]
    nxt = _next_index(counts)
    b = verts
    c = verts[nxt]
    a = ref[zone]
    tri = vos_signed(a, b, c)
    area = np.add.reduceat(tri, off[:-1])
    per = np.add.reduceat(arc_length(b, c), off[:-1])
    return area, per


def ipq(area, perimeter):
    """Spherical isoperimetric quotient (4 pi A - A^2) / P^2 (1 for a cap)."""
    return (FOUR_PI * area - area * area) / (perimeter * perimeter)


def stats(x):
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    return {"n": int(x.size), "mean": m, "sd_pop": float(x.std()), "cv": float(x.std() / m),
            "min": float(x.min()), "max": float(x.max()), "max_over_min": float(x.max() / x.min())}


def area_ipq_summary(area, per, klass):
    """Normalised-area and IPQ statistics; ``klass`` is the topological edge
    count of each zone (5 = pentagon etc.)."""
    n = len(area)
    norm = n * area / FOUR_PI
    q = ipq(area, per)
    s = stats(norm)
    out = {
        "N": n,
        "area_sum_sr_fsum": math.fsum(area.tolist()),
        "closure_rel": math.fsum(area.tolist()) / FOUR_PI - 1.0,
        "mean_area_sr": float(area.mean()),
        "nominal_area_sr": FOUR_PI / n,
        "norm_area": {"cv_percent": 100.0 * s["cv"], "min": s["min"], "max": s["max"],
                      "max_over_min": s["max_over_min"], "mean": s["mean"]},
        "ipq": {"mean": float(q.mean()), "min": float(q.min()), "max": float(q.max())},
        "ipq_by_edge_count": {},
        "norm_area_by_edge_count": {},
        "perimeter_mean_rad": float(per.mean()),
    }
    for k in sorted(set(int(v) for v in np.unique(klass))):
        sel = klass == k
        out["ipq_by_edge_count"][str(k)] = {"n": int(sel.sum()), "mean": float(q[sel].mean()),
                                            "min": float(q[sel].min()), "max": float(q[sel].max())}
        out["norm_area_by_edge_count"][str(k)] = {"n": int(sel.sum()), "mean": float(norm[sel].mean()),
                                                  "min": float(norm[sel].min()),
                                                  "max": float(norm[sel].max())}
    non_hex = klass != 6
    if non_hex.any() and (klass == 6).any():
        out["ipq_non_hexagon"] = {"n": int(non_hex.sum()), "mean": float(q[non_hex].mean()),
                                  "min": float(q[non_hex].min())}
    return out


# --------------------------------------------------------------------------
# Nearest-site (spherical Voronoi) residual
# --------------------------------------------------------------------------

def delaunay_neighbors(centers):
    """Spherical Delaunay neighbours of every site (convex hull of the unit
    vectors). Returns a padded (N, K) array; padding repeats the site itself,
    whose bisector normal is zero and therefore never clips."""
    centers = np.asarray(centers, dtype=float)
    hull = ConvexHull(centers)
    s = hull.simplices
    n = len(centers)
    pairs = np.concatenate([s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]])
    pairs = np.concatenate([pairs, pairs[:, ::-1]])
    pairs = np.unique(pairs, axis=0)
    deg = np.bincount(pairs[:, 0], minlength=n)
    if deg.min() < 3:
        raise ValueError("convex hull left a site with < 3 Delaunay neighbours")
    k = int(deg.max())
    nb = np.repeat(np.arange(n)[:, None], k, axis=1)
    start = offsets_of(deg)
    col = np.arange(len(pairs)) - start[pairs[:, 0]]
    nb[pairs[:, 0], col] = pairs[:, 1]
    return nb, deg


def _clip(poly, normal):
    """Sutherland-Hodgman clip of a great-arc ring by the hemisphere
    {x : x.normal >= 0}; new vertices lie exactly on the bisector great circle."""
    s = poly @ normal
    q = np.roll(poly, -1, axis=0)
    sq = np.roll(s, -1)
    inside = s >= 0.0
    cross = inside != (sq >= 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (s[:, None] * q - sq[:, None] * poly) / (s - sq)[:, None]
        nrm = np.linalg.norm(t, axis=1)
        t = t / np.where(nrm > 0, nrm, 1.0)[:, None]
    stacked = np.stack([poly, t], axis=1).reshape(-1, 3)
    mask = np.stack([inside, cross], axis=1).reshape(-1)
    return stacked[mask]


def _fan_area(poly, ref):
    if len(poly) < 3:
        return 0.0
    return float(vos_signed(ref[None, :], poly, np.roll(poly, -1, axis=0)).sum())


def voronoi_residual(verts, counts, centers, nb, zone_ids=None):
    """Exact fraction of each zone's area lying outside the spherical Voronoi
    cell of its own centre: 1 - area(Z_i n V_i) / area(Z_i).

    V_i is the intersection of the hemispheres x.(c_i - c_j) >= 0 over the
    Delaunay neighbours j of i; Z_i (great-arc ring) is clipped against every
    bisector that any vertex of Z_i violates (strictly negative signed value),
    and both areas are signed fans from c_i. Returns (residual, clipped_flag)."""
    verts = np.asarray(verts, dtype=float)
    counts = np.asarray(counts, dtype=np.int64)
    off = offsets_of(counts)
    n = len(counts)
    if zone_ids is None:
        zone_ids = np.arange(n)
    c = centers[zone_ids]
    normals = c[:, None, :] - centers[nb[zone_ids]]          # (n, K, 3)
    zone = np.repeat(np.arange(n), counts)
    sv = np.einsum("vi,vki->vk", verts, normals[zone])        # (V, K)
    vmin = np.minimum.reduceat(sv, off[:-1], axis=0)          # (n, K)
    need = vmin < 0.0
    res = np.zeros(n)
    clipped = need.any(axis=1)
    for i in np.nonzero(clipped)[0]:
        ring = verts[off[i]:off[i + 1]]
        ci = c[i]
        a0 = _fan_area(ring, ci)
        poly = ring
        for k in np.nonzero(need[i])[0]:
            poly = _clip(poly, normals[i, k])
            if len(poly) < 3:
                break
        a1 = _fan_area(poly, ci) if len(poly) >= 3 else 0.0
        res[i] = 1.0 - a1 / a0
    return res, clipped


def fibonacci_sphere(m):
    """Deterministic spherical Fibonacci lattice (area-uniform), m points."""
    i = np.arange(m, dtype=float) + 0.5
    z = 1.0 - 2.0 * i / m
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    golden = math.pi * (3.0 - math.sqrt(5.0))
    th = golden * np.arange(m, dtype=float)
    return np.stack([r * np.cos(th), r * np.sin(th), z], axis=1)


def lattice_misassigned_fraction(verts, counts, centers, m, chunk=20000):
    """Independent sampling estimate of the area-weighted nearest-site
    residual: fraction of m Fibonacci-lattice points that do NOT lie inside
    the zone of their nearest centre (even-odd test in the gnomonic plane of
    that centre, where great-arc edges are straight)."""
    pts = fibonacci_sphere(m)
    _, near = cKDTree(centers).query(pts)
    counts = np.asarray(counts, dtype=np.int64)
    off = offsets_of(counts)
    kmax = int(counts.max())
    pad = np.empty((len(counts), kmax, 3))
    for k in range(kmax):
        idx = off[:-1] + np.minimum(k, counts - 1)
        pad[:, k, :] = verts[idx]
    outside = 0
    for s0 in range(0, m, chunk):
        p = pts[s0:s0 + chunk]
        z = near[s0:s0 + chunk]
        c = centers[z]
        e1 = np.cross(c, np.where(np.abs(c[:, [2]]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]]))
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        e2 = np.cross(c, e1)
        ring = pad[z]                                            # (b, K, 3)
        dr = np.einsum("bki,bi->bk", ring, c)
        g = ring / dr[:, :, None]
        gx = np.einsum("bki,bi->bk", g, e1)
        gy = np.einsum("bki,bi->bk", g, e2)
        dp = np.einsum("bi,bi->b", p, c)
        px = np.einsum("bi,bi->b", p, e1) / dp
        py = np.einsum("bi,bi->b", p, e2) / dp
        hx, hy = np.roll(gx, -1, axis=1), np.roll(gy, -1, axis=1)
        crosses = (gy > py[:, None]) != (hy > py[:, None])
        with np.errstate(invalid="ignore", divide="ignore"):
            xint = gx + (py[:, None] - gy) * (hx - gx) / (hy - gy)
        inside = (np.sum(crosses & (px[:, None] < xint), axis=1) % 2) == 1
        if (dr <= 0).any() or (dp <= 0).any():
            raise ValueError("gnomonic projection undefined for a sampled zone")
        outside += int((~inside).sum())
    return outside / m
