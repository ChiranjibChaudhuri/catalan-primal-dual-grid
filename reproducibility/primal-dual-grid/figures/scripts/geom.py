"""Shared geometry and drawing helpers for Figures 1 and 2 of Paper A.

All grid geometry comes from the independent Python reference in
data/analysis/validation/verify.py (seed from convex hulls, exact lattice
enumeration per counterclockwise face chart, 60-step bisection of the
slice-and-dice area conditions). This module only imports those functions and
adds an orthographic projection (done with numpy; no cartopy) and drawing
utilities.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, SphericalVoronoi, cKDTree

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]  # .../reproducibility/primal-dual-grid
VALIDATION = PROJECT / "data" / "analysis" / "validation"
FIGDIR = PROJECT / "figures"


def _load_verify():
    spec = importlib.util.spec_from_file_location("paper_a_verify", VALIDATION / "verify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V = _load_verify()

# Re-exported reference functions (not reimplemented).
independent_seed = V.independent_seed
independent_sites = V.independent_sites
inverse_by_area_bisection = V.inverse_by_area_bisection
lattice_barycentrics = V.lattice_barycentrics
spherical_triangle_area = V.spherical_triangle_area
slerp = V.slerp
normalize = V.normalize
ALPHA = V.ALPHA

OMEGA = complex(0.5, np.sqrt(3) / 2)


def alpha_complex(a):
    p, q = ALPHA[a]
    return p + q * OMEGA


def count(a, level):
    return 30 * a ** level + 2


# ----------------------------------------------------------------------------
# Sites and cells
# ----------------------------------------------------------------------------
_SITE_CACHE: dict = {}


def sites(a, level):
    """Independent spherical sites (unit vectors) at aperture a, level `level`."""
    key = (a, level)
    if key not in _SITE_CACHE:
        s, seam, _ = independent_sites(a, level, mirror=False)
        assert len(s) == count(a, level), (a, level, len(s))
        _SITE_CACHE[key] = s
    return _SITE_CACHE[key]


def retained_mask(a, level, tol=1e-12):
    """Boolean mask over sites(a, level): True if the site already exists at level-1."""
    s = sites(a, level)
    if level == 0:
        return np.zeros(len(s), bool)
    prev = sites(a, level - 1)
    d, idx = cKDTree(s).query(prev)
    assert d.max() < tol, d.max()
    mask = np.zeros(len(s), bool)
    mask[idx] = True
    assert mask.sum() == len(prev)
    return mask


def voronoi(s):
    vor = SphericalVoronoi(s, radius=1, center=np.zeros(3), threshold=1e-10)
    vor.sort_vertices_of_regions()
    regions = [vor.vertices[r] for r in vor.regions]
    return vor, regions


def hull_edges(s):
    """Edges of the convex hull of the sites (= spherical Delaunay triangulation)."""
    tri = ConvexHull(s).simplices
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0), tri


def seed_edges():
    pts, faces = independent_seed(False)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return pts, faces, e


# ----------------------------------------------------------------------------
# Orthographic view
# ----------------------------------------------------------------------------
def view_matrix(center, up_hint=(0.0, 0.0, 1.0)):
    """Rows (right, up, center): p_view = R @ p. z > 0 is the visible hemisphere.

    right = up x center keeps a right-handed frame, so the view is from outside
    the sphere (not mirrored).
    """
    c = normalize(np.asarray(center, float))
    u = np.asarray(up_hint, float)
    u = u - np.dot(u, c) * c
    u = normalize(u)
    r = np.cross(u, c)
    return np.vstack([r, u, c])


def project(p, R):
    q = np.asarray(p) @ R.T
    return q


def arc_points(u, v, n=8):
    t = np.linspace(0, 1, n)
    ang = np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v))
    if ang < 1e-12:
        return np.repeat(u[None], n, axis=0)
    return (np.sin((1 - t) * ang)[:, None] * u + np.sin(t * ang)[:, None] * v) / np.sin(ang)


def densify_polygon(poly, per_edge=4):
    out = []
    k = len(poly)
    for i in range(k):
        out.append(arc_points(poly[i], poly[(i + 1) % k], per_edge + 1)[:-1])
    return np.concatenate(out)


def clip_to_limb(q):
    """Map back-hemisphere points (z<0) to the limb circle (orthographic clip)."""
    q = q.copy()
    back = q[:, 2] < 0
    if back.any():
        r = np.linalg.norm(q[back, :2], axis=1, keepdims=True)
        r[r == 0] = 1
        q[back, :2] = q[back, :2] / r
    return q


def visible_polygons(polys, R, per_edge=4, min_z=-0.02):
    """Project spherical polygons, keep those with any front vertex, clip to limb."""
    out, keep = [], []
    for i, poly in enumerate(polys):
        q = project(densify_polygon(poly, per_edge), R)
        if q[:, 2].max() < min_z:
            continue
        q = clip_to_limb(q)
        out.append(q[:, :2])
        keep.append(i)
    return out, np.asarray(keep, int)


def visible_arcs(segments, R, n=10):
    """Great-circle arcs (list of (u, v)) -> list of visible 2-D polylines."""
    lines = []
    for u, v in segments:
        q = project(arc_points(u, v, n), R)
        vis = q[:, 2] >= 0
        if not vis.any():
            continue
        # split into runs of visible points
        idx = np.flatnonzero(vis)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        for r in runs:
            if len(r) >= 2:
                lines.append(q[r, :2])
    return lines


def draw_disk(ax, face="#F4F4F4", edge="#222222", lw=0.6, zorder=0):
    import matplotlib.patches as mpatches
    ax.add_patch(mpatches.Circle((0, 0), 1.0, facecolor=face, edgecolor="none", zorder=zorder))
    ax.add_patch(mpatches.Circle((0, 0), 1.0, facecolor="none", edgecolor=edge, lw=lw, zorder=50))


def globe_axes(ax, pad=0.03):
    ax.set_xlim(-1 - pad, 1 + pad)
    ax.set_ylim(-1 - pad, 1 + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


# A shared generic view for all globes in Figures 1 and 2: centred between a
# degree-five vertex and two degree-six vertices so that one pentagon sits near
# the centre and several others are visible away from the limb.
def default_view():
    pts, faces = independent_seed(False)
    f = faces[0]  # (B, A, C), B is degree five
    B, A, C = pts[f]
    center = normalize(0.55 * B + 0.25 * A + 0.20 * C + 0.25 * normalize(A + C))
    return view_matrix(center, up_hint=normalize(A + C) - B)


def raw_check(a, level, tol=2e-12):
    """Optional cross-check against the native Rust export in validation/raw (gitignored, regenerable).

    Returns None if the raw file is absent. Otherwise compares the independent
    sites with the native centres, and the independently identified retained
    sites with the first N_{L-1} native centres (native order puts retained
    sites first).
    """
    import json as _json
    path = VALIDATION / "raw" / f"a{a}-l{level}.json"
    if not path.exists():
        return None
    raw = _json.loads(path.read_text())
    c = np.asarray(raw["centers"], float)
    s = sites(a, level)
    d1 = cKDTree(c).query(s)[0].max()
    d2 = cKDTree(s).query(c)[0].max()
    out = {"raw_file": f"data/analysis/validation/raw/{path.name}", "native_count": int(len(c)),
           "bidirectional_max_chord": float(max(d1, d2))}
    if level > 0:
        k = count(a, level - 1)
        ret = s[retained_mask(a, level)]
        d3 = cKDTree(ret).query(c[:k])[0].max()
        out["retained_equal_native_first_k"] = bool(len(ret) == k and d3 < tol)
    out["match"] = bool(len(c) == len(s) and out["bidirectional_max_chord"] < tol)
    return out
