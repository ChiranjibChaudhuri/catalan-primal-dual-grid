"""Independent finite reference for Paper A (all apertures 3, 4, 7, 13).

Independence: the seed comes from convex hulls of golden-ratio icosahedron
vertices and normalized face centres. Sites are enumerated exactly as the
lattice alpha_a^{-w} Z[omega] inside each oriented face chart (integer
arithmetic, no Rust masks). They are mapped by numerical bisection of the
slice-and-dice area conditions (no Rust closed-form inverse). SciPy
SphericalVoronoi independently builds the nearest-site diagram.
The native Rust export supplies sites, rings, areas and polygon boundaries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial import ConvexHull, SphericalVoronoi, cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]

# Multiplication by alpha in the basis (1, omega), omega = exp(i pi/3), omega^2 = omega - 1.
# alpha = p + q*omega  ->  alpha*1 = (p, q); alpha*omega = p*omega + q*omega^2 = (-q, p + q).
ALPHA = {3: (1, 1), 4: (2, 0), 7: (2, 1), 13: (3, 1)}


def alpha_matrix(a):
    p, q = ALPHA[a]
    return np.array([[p, -q], [q, p + q]], dtype=object)


def matpow(m, k):
    r = np.array([[1, 0], [0, 1]], dtype=object)
    for _ in range(k):
        r = r.dot(m)
    return r


def normalize(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def spherical_triangle_area(b, a, d):
    det = np.einsum("...i,...i->...", np.cross(a, d), b)
    den = 1 + np.einsum("...i,...i->...", b, a) + np.einsum("...i,...i->...", a, d) + np.einsum("...i,...i->...", d, b)
    return 2 * np.arctan2(np.abs(det), den)


def slerp(a, b, t):
    ang = np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.einsum("...i,...i->...", a, b))
    return normalize((np.sin((1 - t) * ang)[..., None] * a + np.sin(t * ang)[..., None] * b) / np.sin(ang)[..., None])


def inverse_by_area_bisection(points, bary):
    """Solve the two slice-and-dice area conditions numerically. bary = (u_B, u_A, u_C)."""
    b, a, c = points
    bary = np.asarray(bary, dtype=float)
    s = bary[:, 1] + bary[:, 2]
    keep = s > 0
    out = np.broadcast_to(b, (len(bary), 3)).copy()
    m = bary[keep, 2] / s[keep]
    total = spherical_triangle_area(b, a, c)
    lo, hi = np.zeros(len(m)), np.ones(len(m))
    for _ in range(60):
        t = (lo + hi) / 2
        d = slerp(a, c, t)
        left = spherical_triangle_area(b, a, d) < m * total
        lo = np.where(left, t, lo)
        hi = np.where(left, hi, t)
    t = np.where(m == 0, 0, np.where(m == 1, 1, (lo + hi) / 2))
    d = slerp(a, c, t)
    theta = np.arctan2(np.linalg.norm(np.cross(b, d), axis=1), d @ b)
    radial = 2 * np.arcsin(s[keep] * np.sin(theta / 2))
    out[keep] = slerp(b, d, radial / theta)
    return out


def independent_seed(mirror=False):
    phi = (1 + np.sqrt(5)) / 2
    ico = normalize([(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0), (0, -1, phi), (0, 1, phi),
                     (0, -1, -phi), (0, 1, -phi), (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)])
    centres = normalize(ico[ConvexHull(ico).simplices].sum(axis=1))
    pts = np.concatenate((ico, centres))
    faces = ConvexHull(pts).simplices
    deg = np.bincount(faces.ravel(), minlength=32)
    assert len(faces) == 60 and (deg == 5).sum() == 12 and (deg == 6).sum() == 20
    oriented = []
    for f in faces:
        apex = int(np.flatnonzero(deg[f] == 5)[0])
        f = np.roll(f, -apex)
        b, a, c = pts[f]
        positive = np.dot(np.cross(a - b, c - b), b) > 0  # counterclockwise seen from outside
        if positive == mirror:
            f = np.array([f[0], f[2], f[1]])
        oriented.append(f)
    return pts, np.asarray(oriented)


def lattice_barycentrics(a, w):
    """Exact points of alpha^{-w} Z[omega] in the closed chart triangle (0, 1, omega).

    Returns integer numerators (nB, nA, nC) with common denominator a^w.
    """
    den = a ** w
    m_w = matpow(alpha_matrix(a), w)
    adj = np.array([[m_w[1, 1], -m_w[0, 1]], [-m_w[1, 0], m_w[0, 0]]], dtype=object)  # det = a^w
    # Preimage box: q = M^w z for z in the triangle; corners of alpha^w T.
    corners = [m_w.dot(np.array(v, dtype=object)) for v in ((0, 0), (1, 0), (0, 1))]
    xs = [int(c[0]) for c in corners]
    ys = [int(c[1]) for c in corners]
    out = []
    for mm in range(min(xs) - 1, max(xs) + 2):
        for nn in range(min(ys) - 1, max(ys) + 2):
            lam = adj.dot(np.array([mm, nn], dtype=object))  # = den * (lambda_A, lambda_C)
            la, lc = int(lam[0]), int(lam[1])
            if la >= 0 and lc >= 0 and la + lc <= den:
                out.append((den - la - lc, la, lc))
    return np.array(out, dtype=np.int64), den


def independent_sites(a, w, mirror=False):
    pts, faces = independent_seed(mirror)
    nums, den = lattice_barycentrics(a, w)
    bary = nums / den
    all_pts = np.concatenate([inverse_by_area_bisection(pts[f], bary) for f in faces])
    tree = cKDTree(all_pts)
    groups = tree.query_ball_point(all_pts, r=1e-9)
    seen, keep, seam = set(), [], 0.0
    for i, g in enumerate(groups):
        if i in seen:
            continue
        seen.update(g)
        keep.append(i)
        seam = max(seam, float(np.linalg.norm(all_pts[g] - all_pts[i], axis=1).max()))
    sites = all_pts[keep]
    return sites, seam, len(nums)


def set_error(left, right):
    left, right = np.asarray(left), np.asarray(right)
    fwd = cKDTree(right).query(left)[0]
    rev = cKDTree(left).query(right)[0]
    mx = float(max(fwd.max(), rev.max()))
    return {"left_count": len(left), "right_count": len(right), "bidirectional_max_chord": mx,
            "match_2e-12": bool(len(left) == len(right) and mx < 2e-12)}


def arc(u, v):
    return np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.einsum("...i,...i->...", u, v))


def polygon_metrics(site, ring, area):
    ring = np.asarray(ring)
    nxt = np.roll(ring, -1, axis=0)
    lengths = arc(ring, nxt)
    perim = float(lengths.sum())
    ipq = (4 * np.pi * area - area ** 2) / perim ** 2
    cr = np.cross(ring, nxt)
    normals = cr / np.linalg.norm(cr, axis=1, keepdims=True)
    moment = 0.5 * (lengths[:, None] * normals).sum(axis=0)  # integral of x dA (ccw ring)
    centroid = moment / np.linalg.norm(moment)
    offset = float(arc(site, centroid))
    cap_radius = float(np.arccos(1 - area / (2 * np.pi)))
    return ipq, offset / cap_radius


def stats(v):
    v = np.asarray(v, dtype=float)
    return {"n": int(len(v)), "mean": float(v.mean()), "cv": float(v.std() / v.mean()),
            "min": float(v.min()), "max": float(v.max())}


def analyze(raw):
    a, w = raw["aperture"], raw["level"]
    p = np.asarray(raw["centers"], dtype=float)
    n = len(p)
    rec = {"aperture": a, "level": w, "count": n, "count_formula_ok": n == 30 * a ** w + 2}
    vor = SphericalVoronoi(p, radius=1, center=np.zeros(3), threshold=1e-10)
    vor.sort_vertices_of_regions()
    areas = vor.calculate_areas()
    deg = np.asarray([len(r) for r in vor.regions])
    native = np.asarray([np.nan if x is None else x for x in raw["native_areas"]])
    ok = np.isfinite(native)
    owners = [[] for _ in vor.vertices]
    for cell, region in enumerate(vor.regions):
        for vtx in region:
            owners[vtx].append(cell)
    nb = [set() for _ in p]
    for cells in owners:
        for c in cells:
            nb[c].update(x for x in cells if x != c)
    mism = [i for i, ring in enumerate(raw["neighbors"]) if set(ring) != nb[i]]
    err = np.abs(native[ok] - areas[ok])
    rec.update({
        "native_area_failures": int((~ok).sum()),
        "native_degree_hist": {str(k): raw["degrees"].count(k) for k in sorted(set(raw["degrees"]))},
        "voronoi_degree_hist": {str(int(k)): int((deg == k).sum()) for k in np.unique(deg)},
        "neighbor_mismatches": len(mism),
        "max_area_discrepancy_sr": float(err.max()) if len(err) else None,
        "max_rel_area_discrepancy": float((err / areas[ok]).max()) if len(err) else None,
        "independent_closure_sr": float(areas.sum() - 4 * np.pi),
        "native_closure_sr": float(native.sum() - 4 * np.pi) if ok.all() else None,
    })
    # Independent site reference (both chiralities; report which one matches).
    for mirror in (False, True):
        sites, seam, per_face = independent_sites(a, w, mirror)
        rec["reference_mirror" if mirror else "reference"] = {**set_error(p, sites), "seam_residual": seam,
                                                              "lattice_points_per_face": per_face,
                                                              "independent_count": len(sites)}
    # Geometry metrics from native polygons.
    norm = native * n / (4 * np.pi)
    pent = np.asarray(raw["degrees"]) == 5
    ipq, off = [], []
    for i in range(n):
        q, o = polygon_metrics(p[i], raw["native_boundaries"][i], native[i])
        ipq.append(q)
        off.append(o)
    ipq, off = np.asarray(ipq), np.asarray(off)
    b_l = float(norm[pent].mean())
    rec.update({
        "normalized_area": stats(norm),
        "normalized_area_hexagons": stats(norm[~pent]),
        "normalized_area_pentagons": stats(norm[pent]),
        "share_within_0.5pct": float((np.abs(norm - 1) <= 0.005).mean()),
        "pentagon_cv_floor": float(np.sqrt(12 / (n - 12)) * (1 - b_l)) if b_l < 1 else None,
        "ipq_hexagons": stats(ipq[~pent]),
        "ipq_pentagons": stats(ipq[pent]),
        "centroid_offset_over_cap_radius": stats(off),
    })
    return rec


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=HERE / "raw")
    ap.add_argument("--out", type=Path, default=HERE / "results.json")
    args = ap.parse_args()
    records, persistence = [], []
    for a in (3, 4, 7, 13):
        paths = sorted(args.raw.glob(f"a{a}-l*.json"), key=lambda q: int(q.stem.split("-l")[1]))
        prev = None
        for path in paths:
            raw = json.loads(path.read_text())
            rec = analyze(raw)
            records.append(rec)
            ref = rec["reference"]
            print(f"a{a} L{rec['level']}: N={rec['count']} fail={rec['native_area_failures']} nbmis={rec['neighbor_mismatches']} "
                  f"ref={ref['bidirectional_max_chord']:.2e} mirror={rec['reference_mirror']['bidirectional_max_chord']:.2e} "
                  f"CV={rec['normalized_area']['cv']*100:.6f}% min={rec['normalized_area']['min']:.6f} "
                  f"max={rec['normalized_area']['max']:.6f}", flush=True)
            if prev is not None:
                k = len(prev)
                res = float(np.linalg.norm(np.asarray(prev) - np.asarray(raw["centers"][:k]), axis=1).max())
                persistence.append({"aperture": a, "fine_level": raw["level"], "max_chord_residual": res})
            prev = raw["centers"]
            del raw
    out = {"schema": "paper-a-independent-reference-v1", "generated_utc": datetime.now(timezone.utc).isoformat(),
           "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                           "scipy": scipy.__version__},
           "records": records, "site_persistence": persistence,
           "source_sha256": {name: sha256(ROOT / name) for name in
                             ["src/analytic_base.rs", "src/hex_a3.rs", "src/hex_geometry.rs", "src/hex_slice_dice.rs",
                              "src/hex_metric.rs"]},
           "script_sha256": {"verify.py": sha256(HERE / "verify.py"), "src/main.rs": sha256(HERE / "src/main.rs")},
           "raw_sha256": {q.name: sha256(q) for q in sorted(args.raw.glob("a*-l*.json"))}}
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
