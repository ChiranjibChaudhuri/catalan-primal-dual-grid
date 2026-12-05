"""Check the comparison claims quoted in Section 6.5 that are not single table entries.

Reads data/analysis/compare/results/*.json and writes tables/compare_claims.json.
Run: python -I tables/check_compare_claims.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "data" / "analysis" / "compare" / "results"
out = {"lattice_vs_exact": {}, "densification": {}, "native_area_max_rel_diff": {}}
for f in sorted(RES.glob("*.json")):
    d = json.loads(f.read_text())
    key = f.stem
    lc = d.get("lattice_check")
    if lc:
        rr = max(d["residual"], key=lambda z: (z["r"] or 0))
        exact = rr["area_weighted_global"]
        diff = lc["misassigned_fraction"] - exact
        se = lc["binomial_se"]
        out["lattice_vs_exact"][key] = {
            "points": lc["points"], "lattice": lc["misassigned_fraction"], "exact_area_weighted": exact,
            "diff": diff, "binomial_se": se,
            "within_one_se": abs(diff) <= se if se > 1e-100 else abs(diff) == 0.0}
    seq = d["densification"].get("sequence") or []
    if d["densification"].get("applies") and len(seq) >= 2:
        a, b = seq[-2], seq[-1]
        out["densification"][key] = {
            "final_r": d["densification"]["final_r"], "converged": d["densification"]["converged"],
            "cv_ratio_last_doubling": a["cv_percent"] / b["cv_percent"] if b["cv_percent"] else None,
            "ipq_mean_abs_change_last": abs(b["ipq_mean"] - a["ipq_mean"]),
            "ipq_min_abs_change_last": abs(b["ipq_min"] - a["ipq_min"]),
            "max_dev_from_1_last": max(1 - b["min"], b["max"] - 1),
            "last_rel_change": b.get("rel_change"),
        }
    nac = d.get("native_area_check")
    if nac:
        out["native_area_max_rel_diff"][key] = {"value": nac["max_rel_diff_measured_vs_native"],
                                                "source": nac["native_source"]}
lat = out["lattice_vs_exact"]
out["summary"] = {
    "all_lattice_within_one_se": all(v["within_one_se"] for v in lat.values()),
    "dggal_native_area_max_rel_diff": max(v["value"] for k, v in out["native_area_max_rel_diff"].items()
                                          if k.startswith(("isea", "ivea", "rhealpix"))),
}
(HERE / "compare_claims.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
