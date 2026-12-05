"""Complete-population zone geometry of one grid at one resolution.

    python compare_run.py GRID LEVEL [--refine 1,2,4,...] [--residual]
                          [--residual-r R] [--residual-check] [--lattice M]
                          [--workers W] [--scale S|L]

Writes results/<GRID>-L<LEVEL>.json. See README.md for the method.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from compare_common import (FOUR_PI, area_ipq_summary, delaunay_neighbors,  # noqa: E402
                            lattice_misassigned_fraction, ring_area_perimeter,
                            voronoi_residual)
from compare_providers import CACHE, CURVED, make_grid  # noqa: E402

TOL = 1e-6          # relative-change convergence tolerance
CV_ABS_TOL = 1e-6   # absolute tolerance on CV in percentage points (true CV = 0 designs)

EDGE_NOTES = {
    "cpdg-a4": "great-circle arcs between consecutive circumcentre vertices (exact polygon, no densification)",
    "mbd-analytic16": "geodesic triangles: great-circle arcs between the three spherical vertices (as Mbd::area)",
    "mbd-paper4": "geodesic triangles: great-circle arcs between the three spherical vertices (as Mbd::area)",
    "h3": "great-circle arcs (gnomonic straight edges) between cell_to_boundary vertices, including the extra "
          "icosahedron-edge vertices of Class III resolutions; no densification needed",
    "isea3h": "NOT great-circle arcs: images of straight planar edges under the Snyder ISEA inverse; densified",
    "ivea3h": "NOT great-circle arcs: images of straight planar edges under the IVEA (slice-and-dice) inverse; densified",
    "rhealpix": "NOT great-circle arcs in general (parallels and curved polar-face edges; equatorial-face "
                "meridian edges are great circles); densified in the rHEALPix plane",
}

_W = {}


def _init(grid, level, nb_path, centers_path):
    _W["g"] = make_grid(grid, level, light=True)
    _W["nb"] = np.load(nb_path, mmap_mode="r") if nb_path else None
    _W["centers"] = np.load(centers_path) if centers_path else None  # loaded once per worker


def _work(task):
    start, stop, r, want_res = task
    g = _W["g"]
    idx = np.arange(start, stop)
    V, cnt = g.rings(idx, r)
    A, P = ring_area_perimeter(V, cnt)
    out = {"start": start, "area_signed": A, "perimeter": P, "nverts": cnt}
    if want_res:
        nb = np.asarray(_W["nb"][start:stop])
        centers = _W["centers"]
        # voronoi_residual indexes nb by position within this chunk
        res, clipped = voronoi_residual(V, cnt, centers, _remap_nb(nb, start, stop), zone_ids=idx)
        out["residual"] = res
        out["clipped"] = clipped
    return out


def _remap_nb(nb, start, stop):
    """voronoi_residual reads nb[zone_ids]; give it a view that is indexed by
    global zone id but only populated for this chunk."""
    class _View:
        def __getitem__(self, ids):
            return nb[np.asarray(ids) - start]
    return _View()


def run_pass(pool, n, r, want_res, chunk):
    tasks = [(s, min(n, s + chunk), r, want_res) for s in range(0, n, chunk)]
    area = np.empty(n)
    per = np.empty(n)
    nv = np.empty(n, dtype=np.int64)
    res = np.empty(n) if want_res else None
    clipped = np.empty(n, dtype=bool) if want_res else None
    for o in pool.imap_unordered(_work, tasks):
        s = o["start"]
        e = s + len(o["perimeter"])
        area[s:e] = o["area_signed"]
        per[s:e] = o["perimeter"]
        nv[s:e] = o["nverts"]
        if want_res:
            res[s:e] = o["residual"]
            clipped[s:e] = o["clipped"]
    return area, per, nv, res, clipped


def tracked(summary):
    return {"cv_percent": summary["norm_area"]["cv_percent"], "min": summary["norm_area"]["min"],
            "max": summary["norm_area"]["max"], "max_over_min": summary["norm_area"]["max_over_min"],
            "ipq_mean": summary["ipq"]["mean"], "ipq_min": summary["ipq"]["min"]}


def converged(prev, cur):
    ok = True
    for k, v in cur.items():
        d = abs(v - prev[k])
        if k == "cv_percent":
            ok &= d <= TOL * abs(v) or d <= CV_ABS_TOL
        else:
            ok &= d <= TOL * abs(v)
    return bool(ok)


def versions(uses_dggal):
    import h3
    import scipy
    import importlib.metadata as md
    v = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
         "h3": h3.versions(), "platform": platform.platform(), "dggal": None, "ecrt": None}
    if uses_dggal:  # record DGGAL only where it produced the numbers
        v["dggal"] = md.version("dggal")
        v["ecrt"] = md.version("ecrt")
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("level", type=int)
    ap.add_argument("--refine", default="")
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--residual-r", type=int, default=None)
    ap.add_argument("--residual-check", action="store_true",
                    help="also compute the residual at half the residual densification")
    ap.add_argument("--lattice", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--scale", default="")
    ap.add_argument("--target-verts", type=float, default=3e6)
    a = ap.parse_args()
    t_all = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    G = make_grid(a.grid, a.level)
    n = G.n
    edge_class = np.asarray(G.edge_class)
    centers = np.asarray(G.centers)
    rec = {"grid": a.grid, "level": a.level, "scale": a.scale, "N": n,
           "edge_geometry": EDGE_NOTES[a.grid],
           "centre_used": {"cpdg-a4": "GridQuery::center (generating site)",
                           "mbd-analytic16": "Mbd::center", "mbd-paper4": "Mbd::center",
                           "h3": "h3.cell_to_latlng (H3 cell centre)",
                           }.get(a.grid, "DGGAL getZoneWGS84Centroid, geodetic -> authalic latitude"),
           "edge_class_counts": {str(k): int(v) for k, v in zip(*np.unique(edge_class, return_counts=True))},
           "setup_seconds": None, "versions": versions(a.grid in CURVED)}
    rec["dggal_used"] = rec["versions"]["dggal"] if a.grid in CURVED else None
    if hasattr(G, "meta"):
        rec["rust_export_meta"] = G.meta
    rec["setup_seconds"] = time.time() - t0
    print(f"{a.grid} L{a.level}: N={n} setup {rec['setup_seconds']:.1f}s", flush=True)

    nb_path = centers_path = None
    if a.residual:
        t0 = time.time()
        nb, deg = delaunay_neighbors(centers)
        tag = f"{a.grid}-L{a.level}"
        nb_path = CACHE / f"{tag}-delaunay-nb.npy"
        centers_path = CACHE / f"{tag}-centers.npy"
        np.save(nb_path, nb)
        np.save(centers_path, centers)
        rec["delaunay"] = {"seconds": time.time() - t0,
                           "degree_counts": {str(k): int(v) for k, v in zip(*np.unique(deg, return_counts=True))}}
        print(f"  delaunay {time.time() - t0:.1f}s", flush=True)

    refine = [int(x) for x in a.refine.split(",") if x] if a.grid in CURVED else [None]
    if a.grid in CURVED and not refine:
        raise SystemExit("curved grid needs --refine")
    edges = int(edge_class.max())

    def chunk_for(r):
        per_zone = edges * (r or 1) + 8
        return int(max(50, min(50000, a.target_verts // per_zone)))

    conv = []
    per_zone_area = {}
    per_zone_per = {}
    final = None
    with Pool(a.workers, initializer=_init,
              initargs=(a.grid, a.level, str(nb_path) if nb_path else None,
                        str(centers_path) if centers_path else None)) as pool:
        prev = None
        for r in refine:
            t0 = time.time()
            A, P, nv, _, _ = run_pass(pool, n, r, False, chunk_for(r))
            sign = np.sign(A)
            Aabs = np.abs(A)
            s = area_ipq_summary(Aabs, P, edge_class)
            row = {"r": r, "seconds": time.time() - t0, "total_vertices": int(nv.sum()),
                   "signed_area_sign_counts": {"neg": int((sign < 0).sum()), "pos": int((sign > 0).sum())},
                   "closure_rel": s["closure_rel"], **tracked(s)}
            if prev is not None:
                row["rel_change"] = {k: (v - prev[k]) / abs(v) if v else None for k, v in tracked(s).items()}
                row["converged_vs_previous"] = converged(prev, tracked(s))
            conv.append(row)
            per_zone_area[r] = Aabs
            per_zone_per[r] = P
            print(f"  r={r}: CV={s['norm_area']['cv_percent']:.12f}% min={s['norm_area']['min']:.10f} "
                  f"max={s['norm_area']['max']:.10f} IPQ={s['ipq']['mean']:.10f}/{s['ipq']['min']:.10f} "
                  f"closure={s['closure_rel']:.2e} {row['seconds']:.1f}s"
                  + (f" conv={row['converged_vs_previous']}" if prev else ""), flush=True)
            final = (r, s, Aabs, P)
            if prev is not None and row["converged_vs_previous"]:
                break
            prev = tracked(s)

        r_fin, s_fin, A_fin, P_fin = final
        rec["densification"] = {
            "applies": a.grid in CURVED, "sequence": conv, "final_r": r_fin,
            "converged": bool(conv[-1].get("converged_vs_previous", a.grid not in CURVED)),
            "criterion": f"all of CV, min, max, max/min, IPQ mean, IPQ min change by <= {TOL:g} relative "
                         f"between successive doublings (CV alternatively <= {CV_ABS_TOL:g} percentage points)",
        }
        if a.grid in CURVED and len(per_zone_area) >= 3:
            rs = sorted(per_zone_area)[-3:]
            d1 = per_zone_area[rs[1]] - per_zone_area[rs[0]]
            d2 = per_zone_area[rs[2]] - per_zone_area[rs[1]]
            rec["densification"]["per_zone_contraction_check"] = {
                "r": rs, "zones_with_|dA2|>|dA1|": int((np.abs(d2) > np.abs(d1)).sum()),
                "median_|dA1|/|dA2|": float(np.median(np.abs(d1) / np.maximum(np.abs(d2), 1e-300))),
                "max_rel_|dA2|": float(np.max(np.abs(d2) / per_zone_area[rs[2]])),
                "note": "for O(r^-2) convergence each zone's area change should shrink ~4x per doubling"}
        rec["metrics"] = s_fin
        if G.native_area is not None:
            na = np.asarray(G.native_area)
            nn = n * na / FOUR_PI
            rec["native_area_check"] = {
                "native_norm_area_cv_percent": float(100 * nn.std() / nn.mean()),
                "native_norm_area_min": float(nn.min()), "native_norm_area_max": float(nn.max()),
                "max_rel_diff_measured_vs_native": float(np.max(np.abs(A_fin / na - 1.0))),
                "native_closure_rel": math.fsum(na.tolist()) / FOUR_PI - 1.0,
                "native_source": {"h3": "h3.cell_area(unit='rads^2')",
                                  "cpdg-a4": "SphericalPolygon::area (Rust)",
                                  "mbd-analytic16": "SphericalPolygon::area (Rust)",
                                  "mbd-paper4": "SphericalPolygon::area (Rust)"}.get(
                                      a.grid, "DGGAL getZoneArea rescaled to sum 4 pi")}

        if a.residual:
            rr = a.residual_r if a.residual_r is not None else r_fin
            if a.grid not in CURVED:
                rr = None
            todo = [rr] + ([rr // 2] if a.residual_check and rr and rr >= 2 else [])
            rec["residual"] = []
            for r in todo:
                t0 = time.time()
                A, P, nv, res, clipped = run_pass(pool, n, r, True, chunk_for(r))
                Aabs = np.abs(A)
                item = {"r": r, "seconds": time.time() - t0,
                        "mean": float(res.mean()), "max": float(res.max()), "min": float(res.min()),
                        "median": float(np.median(res)),
                        "area_weighted_global": float((res * Aabs).sum() / FOUR_PI),
                        "zones_clipped": int(clipped.sum()),
                        "zones_residual_gt_1e-9": int((res > 1e-9).sum())}
                for k in sorted(set(edge_class.tolist())):
                    sel = edge_class == k
                    item[f"edge{k}"] = {"n": int(sel.sum()), "mean": float(res[sel].mean()),
                                        "max": float(res[sel].max())}
                rec["residual"].append(item)
                print(f"  residual r={r}: mean={item['mean']:.6e} max={item['max']:.6e} "
                      f"global={item['area_weighted_global']:.6e} {item['seconds']:.1f}s", flush=True)

    if a.lattice:
        t0 = time.time()
        rr = rec["residual"][0]["r"] if a.residual else r_fin
        V, cnt = G.rings(np.arange(n), rr)
        frac = lattice_misassigned_fraction(V, cnt, centers, a.lattice, chunk=max(200, int(2e7 // cnt.max())))
        rec["lattice_check"] = {"points": a.lattice, "r": rr, "misassigned_fraction": frac,
                                "binomial_se": math.sqrt(max(frac * (1 - frac), 1e-300) / a.lattice),
                                "seconds": time.time() - t0,
                                "compare_to": "residual area_weighted_global"}
        print(f"  lattice: {frac:.6e} {time.time() - t0:.1f}s", flush=True)

    rec["total_seconds"] = time.time() - t_all
    out = HERE / "results" / f"{a.grid}-L{a.level}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"  wrote {out.name} total {rec['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
