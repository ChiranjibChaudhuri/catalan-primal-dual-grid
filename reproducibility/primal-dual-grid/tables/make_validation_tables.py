"""Aggregate the complete-population validation run for Table 3 and Section 6.

Input : ../data/analysis/validation/results.json (21 configurations)
Output: validation_aggregates.json (next to this script)

Only reads results.json; the one new quantity is the closed-form pentagon area
b_L of Theorem 5(ii), eq. (bL), evaluated at 60 digits with mpmath for comparison with the
measured A4 pentagon areas. Run: python -I tables/make_validation_tables.py
"""
import hashlib
import json
import math

import mpmath
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "data" / "analysis" / "validation" / "results.json"
OUT = HERE / "validation_aggregates.json"


def b_formula_mp(L):
    """Closed-form normalized pentagon area b_L for aperture 4 (eq. bL), at 60 digits.

    In binary64, 10*acos(...) - 3*pi cancels badly (error up to ~2e-10 at L=8), so the
    formula is evaluated with mpmath, as in figures/scripts/fig4_area.py."""
    mpmath.mp.dps = 60
    k = mpmath.sqrt((5 + 2 * mpmath.sqrt(5)) / 15)
    r = mpmath.acos(1 - (1 - k) / mpmath.mpf(4) ** L)
    N = 30 * 4 ** L + 2
    area = 10 * mpmath.acos(mpmath.sin(mpmath.pi / 5) * mpmath.cos(r / 2)) - 3 * mpmath.pi
    return N * area / (4 * mpmath.pi)


def b_formula(L):
    return float(b_formula_mp(L))


def diff_mp(x, L):
    """|x - b_L| with b_L at 60 digits (x is a binary64 measurement)."""
    return float(mpmath.mpf(x) - b_formula_mp(L))


def main():
    raw = SRC.read_bytes()
    d = json.loads(raw)
    recs = sorted(d["records"], key=lambda r: (r["aperture"], r["level"]))
    pers = d["site_persistence"]

    per_config = []
    for r in recs:
        na = r["normalized_area"]
        hx = r["normalized_area_hexagons"]
        pt = r["normalized_area_pentagons"]
        cv = na["cv"]
        floor = r["pentagon_cv_floor"]
        row = {
            "aperture": r["aperture"],
            "level": r["level"],
            "N": r["count"],
            "count_formula_ok": r["count_formula_ok"],
            "degree_ok": (r["native_degree_hist"] == r["voronoi_degree_hist"]
                          and r["native_degree_hist"].get("5") == 12
                          and set(r["native_degree_hist"]) <= {"5", "6"}),
            "neighbor_mismatches": r["neighbor_mismatches"],
            "native_area_failures": r["native_area_failures"],
            "site_chord": r["reference"]["bidirectional_max_chord"],
            "site_match": r["reference"]["match_2e-12"],
            "mirror_chord": r["reference_mirror"]["bidirectional_max_chord"],
            "mirror_match": r["reference_mirror"]["match_2e-12"],
            "area_disc_sr": r["max_area_discrepancy_sr"],
            "indep_closure_sr": r["independent_closure_sr"],
            "native_closure_sr": r["native_closure_sr"],
            "cv_pct": 100 * cv,
            "floor_pct": 100 * floor,
            "ratio": cv / floor if floor > 0 else None,
            "min": na["min"],
            "max": na["max"],
            "hex_cv_pct": 100 * hx["cv"],
            "hex_min": hx["min"],
            "hex_max": hx["max"],
            "pent_mean": pt["mean"],
            "ipq_hex_mean": r["ipq_hexagons"]["mean"],
            "ipq_hex_min": r["ipq_hexagons"]["min"],
            "ipq_pent_mean": r["ipq_pentagons"]["mean"],
            "offset_mean": r["centroid_offset_over_cap_radius"]["mean"],
            "offset_max": r["centroid_offset_over_cap_radius"]["max"],
            "share_within_0.5pct": r["share_within_0.5pct"],
        }
        if r["aperture"] == 4:
            bf = b_formula(r["level"])
            row["b_formula"] = bf
            row["pent_minus_formula"] = diff_mp(pt["mean"], r["level"])
            row["pent_maxabs_minus_formula"] = max(abs(diff_mp(pt["min"], r["level"])),
                                                   abs(diff_mp(pt["max"], r["level"])))
        per_config.append(row)

    per_aperture = {}
    for a in (3, 4, 7, 13):
        rows = [x for x in per_config if x["aperture"] == a]
        prs = [p for p in pers if p["aperture"] == a]
        pos = [x for x in rows if x["level"] >= 1]
        per_aperture[str(a)] = {
            "levels": [rows[0]["level"], rows[-1]["level"]],
            "n_configs": len(rows),
            "total_zones": sum(x["N"] for x in rows),
            "all_counts_ok": all(x["count_formula_ok"] for x in rows),
            "all_degrees_ok": all(x["degree_ok"] for x in rows),
            "neighbor_mismatches": sum(x["neighbor_mismatches"] for x in rows),
            "native_area_failures": sum(x["native_area_failures"] for x in rows),
            "max_site_chord": max(x["site_chord"] for x in rows),
            "all_site_match": all(x["site_match"] for x in rows),
            "mirror_chord_range_L>=1": [min(x["mirror_chord"] for x in pos),
                                        max(x["mirror_chord"] for x in pos)],
            "mirror_match_all": all(x["mirror_match"] for x in rows),
            "mirror_match_levels": [x["level"] for x in rows if x["mirror_match"]],
            "max_area_disc_sr": max(x["area_disc_sr"] for x in rows),
            "max_abs_indep_closure_sr": max(abs(x["indep_closure_sr"]) for x in rows),
            "max_abs_native_closure_sr": max(abs(x["native_closure_sr"]) for x in rows),
            "persistence_max_residual": max(p["max_chord_residual"] for p in prs),
            "persistence_pairs": len(prs),
            "ratio_range_L>=1": [min(x["ratio"] for x in pos), max(x["ratio"] for x in pos)],
            "min_area_all_levels": min(x["min"] for x in rows),
            "max_area_all_levels": max(x["max"] for x in rows),
            "min_area_L>=1": min(x["min"] for x in pos),
            "max_area_L>=1": max(x["max"] for x in pos),
            "hex_min_L>=1": min(x["hex_min"] for x in pos),
            "hex_max_L>=1": max(x["hex_max"] for x in pos),
        }

    def ext(rows):
        return {"min": min(x["min"] for x in rows), "max": max(x["max"] for x in rows),
                "argmin": [(x["aperture"], x["level"]) for x in rows if x["min"] == min(y["min"] for y in rows)],
                "argmax": [(x["aperture"], x["level"]) for x in rows if x["max"] == max(y["max"] for y in rows)]}

    a4 = [x for x in per_config if x["aperture"] == 4]
    halving = {f"L{x['level']}/L{x['level'] - 1}": x["cv_pct"] / y["cv_pct"]
               for y, x in zip(a4, a4[1:])}

    out = {
        "source": str(SRC.relative_to(HERE.parent)).replace("\\", "/"),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "totals": {
            "configs": len(per_config),
            "zones": sum(x["N"] for x in per_config),
            "neighbor_mismatches": sum(x["neighbor_mismatches"] for x in per_config),
            "native_area_failures": sum(x["native_area_failures"] for x in per_config),
            "max_site_chord": max(x["site_chord"] for x in per_config),
            "max_area_disc_sr": max(x["area_disc_sr"] for x in per_config),
            "max_abs_indep_closure_sr": max(abs(x["indep_closure_sr"]) for x in per_config),
            "max_abs_native_closure_sr": max(abs(x["native_closure_sr"]) for x in per_config),
            "persistence_max_residual": max(p["max_chord_residual"] for p in pers),
            "ratio_range_L>=1": [min(x["ratio"] for x in per_config if x["level"] >= 1),
                                 max(x["ratio"] for x in per_config if x["level"] >= 1)],
            "extremes_all": ext(per_config),
            "extremes_L>=1": ext([x for x in per_config if x["level"] >= 1]),
            "extremes_L>=2": ext([x for x in per_config if x["level"] >= 2]),
            "hex_extremes_L>=1": {"min": min(x["hex_min"] for x in per_config if x["level"] >= 1),
                                  "max": max(x["hex_max"] for x in per_config if x["level"] >= 1)},
            "hex_to_full_cv_ratio_L>=1": [min(x["cv_pct"] / x["hex_cv_pct"] for x in per_config if x["level"] >= 1),
                                          max(x["cv_pct"] / x["hex_cv_pct"] for x in per_config if x["level"] >= 1)],
            "ipq_hex_mean_L>=1": [min(x["ipq_hex_mean"] for x in per_config if x["level"] >= 1),
                                  max(x["ipq_hex_mean"] for x in per_config if x["level"] >= 1)],
            "ipq_hex_min_L>=1": min(x["ipq_hex_min"] for x in per_config if x["level"] >= 1),
            "ipq_pent_mean_L>=1": [min(x["ipq_pent_mean"] for x in per_config if x["level"] >= 1),
                                   max(x["ipq_pent_mean"] for x in per_config if x["level"] >= 1)],
            "offset_max_all": max(x["offset_max"] for x in per_config),
        },
        "a4_cv_ratio_consecutive": halving,
        "a4_max_abs_pent_minus_formula": max(x["pent_maxabs_minus_formula"] for x in a4),
        "per_aperture": per_aperture,
        "per_config": per_config,
    }
    # A4 L8 from the DGGS comparison run (complete population, same Rust grid).
    l8_path = HERE.parent / "data" / "analysis" / "compare" / "results" / "cpdg-a4-L8.json"
    l8 = json.loads(l8_path.read_text())
    N8 = l8["N"]
    b8 = b_formula(8)
    floor8 = float(mpmath.sqrt(mpmath.mpf(12) / (N8 - 12)) * (1 - b_formula_mp(8)))
    pent8 = l8["metrics"]["norm_area_by_edge_count"]["5"]
    out["a4_L8_from_compare"] = {
        "source": "data/analysis/compare/results/cpdg-a4-L8.json",
        "N": N8,
        "cv_pct": l8["metrics"]["norm_area"]["cv_percent"],
        "min": l8["metrics"]["norm_area"]["min"],
        "max": l8["metrics"]["norm_area"]["max"],
        "pent_mean": pent8["mean"],
        "b_formula": b8,
        "pent_minus_formula": diff_mp(pent8["mean"], 8),
        "floor_pct_from_formula": 100 * floor8,
        "ratio": l8["metrics"]["norm_area"]["cv_percent"] / (100 * floor8),
        "cv_L8_over_L6": l8["metrics"]["norm_area"]["cv_percent"] / a4[-1]["cv_pct"],
    }
    # Hexagon-only CV at L8 from the Rust native areas exported for the comparison
    # (data/analysis/compare/cache/cpdg-a4-L8, regenerable, git-ignored).
    cache = HERE.parent / "data" / "analysis" / "compare" / "cache" / "cpdg-a4-L8"
    if (cache / "lib_area.f64").exists():
        import numpy as np
        area = np.fromfile(cache / "lib_area.f64", dtype="<f8")
        cnt = np.fromfile(cache / "counts.u32", dtype="<u4")
        assert len(area) == len(cnt) == N8
        norm = area * N8 / (4 * math.pi)
        hexa = norm[cnt == 6]
        out["a4_L8_from_compare"].update({
            "hex_cv_pct_from_cache": float(100 * hexa.std() / hexa.mean()),
            "hex_n_from_cache": int(len(hexa)),
            "cache_lib_area_sha256": hashlib.sha256((cache / "lib_area.f64").read_bytes()).hexdigest(),
            "cache_counts_sha256": hashlib.sha256((cache / "counts.u32").read_bytes()).hexdigest(),
        })
    # 2^L * CV_L for aperture 4 (compare with liminf bound c_pent of Theorem 5(ii)).
    out["a4_2L_times_cv"] = {f"L{x['level']}": 2 ** x["level"] * x["cv_pct"] / 100 for x in a4}
    out["a4_2L_times_cv"]["L8"] = 2 ** 8 * out["a4_L8_from_compare"]["cv_pct"] / 100
    l2 = [x for x in per_config if x["level"] >= 2]
    out["totals"]["hex_extremes_L>=2"] = {"min": min(x["hex_min"] for x in l2),
                                          "max": max(x["hex_max"] for x in l2)}
    out["totals"]["a4_extremes_L>=2"] = {"min": min(x["min"] for x in a4 if x["level"] >= 2),
                                         "max": max(x["max"] for x in a4 if x["level"] >= 2)}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["a4_L8_from_compare"], indent=1))
    print(json.dumps({k: out[k] for k in ("a4_2L_times_cv",)}, indent=1))
    print(out["totals"]["hex_extremes_L>=2"], out["totals"]["a4_extremes_L>=2"])
    print(json.dumps({k: out[k] for k in ("totals", "a4_cv_ratio_consecutive",
                                          "a4_max_abs_pent_minus_formula", "per_aperture")}, indent=1))
    hdr = "a L N cv% floor% ratio min max hexcv% hexmin hexmax pent ipqH ipqHmin ipqP offmean offmax within0.5"
    print(hdr)
    for x in per_config:
        print(x["aperture"], x["level"], x["N"], f"{x['cv_pct']:.6f}", f"{x['floor_pct']:.6f}",
              f"{x['ratio']:.4f}" if x["ratio"] else "-", f"{x['min']:.7f}", f"{x['max']:.7f}",
              f"{x['hex_cv_pct']:.5f}", f"{x['hex_min']:.4f}", f"{x['hex_max']:.4f}", f"{x['pent_mean']:.7f}",
              f"{x['ipq_hex_mean']:.4f}", f"{x['ipq_hex_min']:.4f}", f"{x['ipq_pent_mean']:.4f}",
              f"{x['offset_mean']:.5f}", f"{x['offset_max']:.4f}", f"{x['share_within_0.5pct']:.5f}",
              f"bf={x['b_formula']:.9f} d={x['pent_maxabs_minus_formula']:.1e}" if "b_formula" in x else "",
              f"mirror={x['mirror_chord']:.2e}")


if __name__ == "__main__":
    main()
