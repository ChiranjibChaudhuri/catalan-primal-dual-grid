"""Independent finite reference for the direct slice-and-dice primal/dual grid.

The Python reference builds its seed from convex hulls of golden-ratio
icosahedron vertices and normalized face centers. It inverts slice area by
bisection, without the Rust closed-form inverse or Rust refined topology.
SciPy separately constructs the nearest-site spherical Voronoi diagram.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import scipy
from scipy.spatial import ConvexHull, SphericalVoronoi, cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def normalize(v):
    return np.asarray(v, dtype=float) / np.linalg.norm(v, axis=-1, keepdims=True)


def spherical_triangle_area(b, a, d):
    determinant = np.einsum("...i,...i->...", np.cross(a, d), b)
    denominator = 1 + np.einsum("...i,...i->...", b, a) + np.einsum("...i,...i->...", a, d) + np.einsum("...i,...i->...", d, b)
    return 2 * np.arctan2(np.abs(determinant), denominator)


def slerp(a, b, t):
    angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.einsum("...i,...i->...", a, b))
    return normalize((np.sin((1 - t) * angle)[..., None] * a + np.sin(t * angle)[..., None] * b) / np.sin(angle)[..., None])


def inverse_by_area_bisection(points, bary):
    """Numerically solve the two defining slice-and-dice area equations."""
    b, a, c = points
    bary = np.asarray(bary, dtype=float)
    s = bary[:, 1] + bary[:, 2]
    keep = s > 0
    result = np.broadcast_to(b, (len(bary), 3)).copy()
    m = bary[keep, 2] / s[keep]
    total = spherical_triangle_area(b, a, c)
    lower, upper = np.zeros(len(m)), np.ones(len(m))
    for _ in range(58):
        t = (lower + upper) / 2
        d = slerp(a, c, t)
        left = spherical_triangle_area(b, a, d) < m * total
        lower = np.where(left, t, lower)
        upper = np.where(left, upper, t)
    t = np.where(m == 0, 0, np.where(m == 1, 1, (lower + upper) / 2))
    d = slerp(a, c, t)
    theta = np.arctan2(np.linalg.norm(np.cross(b, d), axis=1), d @ b)
    radial_angle = 2 * np.arcsin(s[keep] * np.sin(theta / 2))
    result[keep] = slerp(b, d, radial_angle / theta)
    return result


def independent_pentakis_seed():
    phi = (1 + np.sqrt(5)) / 2
    ico = normalize([(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
                     (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
                     (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)])
    ico_faces = ConvexHull(ico).simplices
    centers = normalize(ico[ico_faces].sum(axis=1))
    points = np.concatenate((ico, centers))
    faces = ConvexHull(points).simplices
    degrees = np.bincount(faces.ravel(), minlength=32)
    assert len(faces) == 60 and np.count_nonzero(degrees == 5) == 12
    assert np.count_nonzero(degrees == 6) == 20
    ordered = []
    for face in faces:
        apex = np.flatnonzero(degrees[face] == 5)
        assert len(apex) == 1
        ordered.append(np.roll(face, -int(apex[0])))
    return points, np.asarray(ordered)


def independent_paper_sites(level):
    seed, faces = independent_pentakis_seed()
    frequency = 2**level
    nums = np.asarray([(frequency-i-j, i, j) for i in range(frequency+1) for j in range(frequency-i+1)])
    sites = {}
    seam_residual = 0.0
    for face in faces:
        points = inverse_by_area_bisection(seed[face], nums / frequency)
        for weights, point in zip(nums, points):
            key = tuple(sorted((int(v), int(w)) for v, w in zip(face, weights) if w))
            if key in sites:
                seam_residual = max(seam_residual, float(np.linalg.norm(point-sites[key])))
            else:
                sites[key] = point
    assert len(sites) == 30 * 4**level + 2
    return np.asarray(list(sites.values())), seam_residual


def set_error(left, right):
    left, right = np.asarray(left), np.asarray(right)
    forward = cKDTree(right).query(left)[0]
    reverse = cKDTree(left).query(right)[0]
    maximum = float(max(forward.max(), reverse.max()))
    return {"left_count": len(left), "right_count": len(right),
            "bidirectional_max_chord_distance": maximum,
            "match_at_2e_minus_12_chord": bool(len(left) == len(right) and maximum < 2e-12)}


def stats(values):
    values = np.asarray(values, dtype=float)
    return {"n": len(values), "mean": float(values.mean()),
            "cv": float(values.std()/values.mean()), "min":float(values.min()), "max":float(values.max())}


def analyze_record(raw):
    p = np.asarray(raw["centers"], dtype=float)
    count = len(p)
    assert count == 30 * raw["aperture"]**raw["level"] + 2
    vor = SphericalVoronoi(p, radius=1, center=np.zeros(3), threshold=1e-10)
    vor.sort_vertices_of_regions()
    areas = vor.calculate_areas()
    degrees = np.asarray([len(region) for region in vor.regions])
    native = np.asarray([np.nan if a is None else a for a in raw["native_areas"]])
    valid = np.isfinite(native)
    area_error = np.abs(native[valid] - areas[valid])
    owners = [[] for _ in vor.vertices]
    for cell, region in enumerate(vor.regions):
        for vertex in region:
            owners[vertex].append(cell)
    oracle_neighbors = [set() for _ in p]
    for cells in owners:
        for cell in cells:
            oracle_neighbors[cell].update(n for n in cells if n != cell)
    mismatches = [i for i, ring in enumerate(raw["neighbors"]) if set(ring) != oracle_neighbors[i]]
    errors = raw["native_area_errors"]
    error_hist = {str(e): errors.count(e) for e in set(errors) if e is not None}
    result = {
        "aperture":raw["aperture"], "level":raw["level"], "count":count,
        "native_area_failures":int((~valid).sum()), "native_area_error_histogram":error_hist,
        "native_degree_histogram":{str(k):raw["degrees"].count(k) for k in sorted(set(raw["degrees"]))},
        "independent_voronoi_degree_histogram":{str(int(k)):int((degrees==k).sum()) for k in np.unique(degrees)},
        "native_vs_independent_neighbor_mismatch_count":len(mismatches),
        "first_neighbor_mismatch_vertices":mismatches[:20],
        "independent_voronoi_vertex_owner_histogram":{str(k):sum(len(o)==k for o in owners) for k in sorted(set(map(len, owners)))},
        "independent_areas_steradians":stats(areas),
        "independent_area_closure_residual_steradians":float(areas.sum() - 4*np.pi),
        "native_area_closure_residual_steradians":float(native.sum()-4*np.pi) if valid.all() else None,
        "max_native_oracle_area_error_steradians":float(area_error.max()) if len(area_error) else None,
        "max_native_oracle_relative_area_error":float((area_error/areas[valid]).max()) if len(area_error) else None,
        "unit_norm_max_residual":float(np.abs(np.linalg.norm(p,axis=1)-1).max()),
        "native_evaluated_sites":raw["evaluated_sites"],
    }
    if raw["aperture"] == 4:
        reference, seam = independent_paper_sites(raw["level"])
        result["independent_numeric_reference"] = set_error(p,reference)
        result["independent_reference_max_seam_chord_residual"] = seam
        result["historical_paper_factory_reference"] = set_error(p,raw["paper_factory_centers"])
        assert result["independent_numeric_reference"]["match_at_2e_minus_12_chord"]
        assert result["historical_paper_factory_reference"]["match_at_2e_minus_12_chord"]
        assert valid.all() and not mismatches
        assert np.count_nonzero(degrees == 5) == 12
        assert np.count_nonzero(degrees == 6) == count - 12
        assert np.abs(areas.sum() - 4*np.pi) < 2e-10
        assert area_error.max() < 2e-12
    return result


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE/"raw")
    args = parser.parse_args()
    capture = json.loads((args.raw/"capture-provenance.json").read_text())
    if not capture["source_unchanged_during_capture"]:
        raise ValueError("native source changed during capture")
    for name, expected_hash in capture["source_sha256"].items():
        if sha256(ROOT/name) != expected_hash:
            raise ValueError(f"native sources changed since capture; rerun capture.py: {name}")
    records = []
    raw_paths = sorted(args.raw.glob("a*-l*.json"))
    if not raw_paths:
        raise ValueError("no native complete-grid exports found")
    for path in raw_paths:
        result = analyze_record(json.loads(path.read_text()))
        records.append(result)
        print(f"a{result['aperture']} L{result['level']}: N={result['count']} failures={result['native_area_failures']} oracle-neighbor-mismatches={result['native_vs_independent_neighbor_mismatch_count']} CV={result['independent_areas_steradians']['cv']:.9g}", flush=True)
    persistence = []
    for aperture in (3,4,7,13):
        paths = sorted(args.raw.glob(f"a{aperture}-l*.json"))
        for coarse_path, fine_path in zip(paths,paths[1:]):
            coarse, fine = json.loads(coarse_path.read_text()), json.loads(fine_path.read_text())
            n = len(coarse["centers"])
            residual = float(np.linalg.norm(np.asarray(coarse["centers"])-np.asarray(fine["centers"][:n]),axis=1).max())
            persistence.append({"aperture":aperture,"coarse_level":coarse["level"],"fine_level":fine["level"],"max_chord_residual":residual})
            assert residual == 0
    sparse_records = json.loads((args.raw/"sparse-probes.json").read_text())
    sparse_summary = []
    for record in sparse_records:
        probes = record.get("probes", [])
        bad_areas = int(sum(p["area_error"] is None and (p["area"] is None or not np.isfinite(p["area"]) or p["area"] <= 0) for p in probes))
        bad_centers = int(sum(p["center_error"] is None and (p["center"] is None or not np.all(np.isfinite(p["center"])) or abs(np.linalg.norm(p["center"])-1) > 1e-12) for p in probes))
        assert not bad_areas and not bad_centers
        assert all(p["evaluated_sites"] <= p["site_budget"] for p in probes)
        sparse_summary.append({"aperture":record["aperture"],"level":record["level"],
                               "global_count":record.get("count"), "probe_count":len(probes),
                               "count_error":record.get("count_error"),
                               "area_failure_count":sum(p["area_error"] is not None for p in probes),
                               "center_failure_count":sum(p["center_error"] is not None for p in probes),
                               "invalid_successful_area_count":bad_areas,"invalid_successful_center_count":bad_centers,
                               "max_evaluated_sites":max((p["evaluated_sites"] for p in probes),default=0),
                               "configured_site_budget":4096})
    source_paths = [HERE/"verify_reference.py", HERE/"src/main.rs", HERE/"Cargo.toml", HERE/"Cargo.lock",
                    ROOT/"src/analytic_base.rs", ROOT/"src/hex_geometry.rs", ROOT/"src/hex_slice_dice.rs",
                    ROOT/"src/hex_a3.rs", ROOT/"src/hex_metric.rs"]
    output = {"schema":"primal-dual-independent-reference-v1", "generated_utc":datetime.now(timezone.utc).isoformat(),
              "environment":{"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"scipy":scipy.__version__,
                             "rustc":subprocess.check_output(["rustc","--version"],text=True).strip()},
              "scope":"Finite complete aperture-4 levels 0..4 and other aperture levels 0..2; no all-level Delaunay proof, CV optimum, or polygon containment claim.",
              "reference_independence":"Python convex-hull canonical seed + 58-step numerical slice-area bisection + integer barycentric enumeration; separately SciPy SphericalVoronoi. The historical Rust paper factory is an additional shared-map, different-topology reference.",
              "records":records,"old_site_persistence":persistence,"bounded_sparse_probes":sparse_summary,
              "capture_provenance":capture,
              "source_sha256":{str(p.relative_to(ROOT)).replace('\\','/'):sha256(p) for p in source_paths},
              "raw_sha256":{str(p.relative_to(HERE)).replace('\\','/'):sha256(p) for p in raw_paths + [args.raw/"sparse-probes.json",args.raw/"capture-provenance.json"]}}
    output_path = HERE/"reference-results.json"
    output_path.write_text(json.dumps(output,indent=2)+"\n")
    print(output_path)


if __name__ == "__main__":
    main()
