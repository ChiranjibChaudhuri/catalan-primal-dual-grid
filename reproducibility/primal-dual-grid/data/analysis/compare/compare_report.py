"""Aggregate results/*.json into results.json and results.md."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]

ORDER = ["cpdg-a4", "isea3h", "ivea3h", "h3", "rhealpix", "mbd-analytic16", "mbd-paper4"]
LABEL = {"cpdg-a4": "CPDG A4", "isea3h": "ISEA3H (DGGAL)", "ivea3h": "IVEA3H (DGGAL)", "h3": "H3",
         "rhealpix": "rHEALPix (DGGAL)", "mbd-analytic16": "MBD tri, analytic f16 base",
         "mbd-paper4": "MBD tri, P R^4 M_s base"}
CONTRACT = {"cpdg-a4": "Voronoi (nearest-site) cells of prescribed sites; great-arc polygons",
            "isea3h": "equal-area (Snyder ISEA) planar hexagons, inverse-projected",
            "ivea3h": "equal-area (IVEA slice-and-dice) planar hexagons, inverse-projected",
            "h3": "gnomonic-face hexagons (great-arc polygons); not equal-area, not Voronoi",
            "rhealpix": "equal-area rHEALPix squares (inverse-projected)",
            "mbd-analytic16": "MBD triangles; face cells of the triangular mesh (no hexagon dual)",
            "mbd-paper4": "MBD triangles; face cells of the triangular mesh (no hexagon dual)"}

# Published CPDG reference values for the sanity check (task brief / README).
CPDG_REF = {4: {"cv_percent": 0.463054, "min": 0.8907, "max": 1.00479},
            8: {"cv_percent": 0.029}}


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:  # pragma: no cover
        return f"unavailable: {e}"


def _dggal_version():
    import importlib.metadata as md
    try:
        return md.version("dggal")
    except Exception:
        return None


def _dggal_status(recs):
    used = sorted({r["dggal_used"] for r in recs if r.get("dggal_used")})
    if not used:
        return "No DGGAL-based records."
    if len(used) > 1:
        return f"WARNING: mixed DGGAL versions {used}"
    return (f"All ISEA3H/IVEA3H/rHEALPix numbers use dggal {used[0]}; "
            "H3/CPDG/MBD records do not use DGGAL.")


def fmt(x, d=6):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if x == 0:
        return "0"
    if abs(x) < 1e-3 or abs(x) >= 1e5:
        return f"{x:.3e}"
    return f"{x:.{d}f}"


def main():
    recs = [json.loads(p.read_text()) for p in sorted((HERE / "results").glob("*.json"))]
    recs.sort(key=lambda r: (r["scale"] or "Z", ORDER.index(r["grid"]), r["level"]))
    for r in recs:
        r["label"] = LABEL[r["grid"]]
        r["dggal_used"] = r["versions"].get("dggal") if r["grid"] in ("isea3h", "ivea3h", "rhealpix") else None
        if r["dggal_used"] is None and "dggal" in r["versions"]:
            # installed at run time but not used by this grid
            r["versions"]["dggal_installed_not_used"] = r["versions"].pop("dggal")
        r["contract"] = CONTRACT[r["grid"]]
    sanity = []
    for r in recs:
        if r["grid"] == "cpdg-a4" and r["level"] in CPDG_REF:
            ref = CPDG_REF[r["level"]]
            m = r["metrics"]["norm_area"]
            got = {"cv_percent": m["cv_percent"], "min": m["min"], "max": m["max"]}
            sanity.append({"level": r["level"], "reference": ref,
                           "measured": {k: got[k] for k in ref},
                           "agrees_to_reference_rounding": all(
                               round(got[k], len(str(v).split(".")[1])) == v for k, v in ref.items())})
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "repository_head": git("rev-parse", "HEAD"),
           "repository_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
           "rustc": subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip(),
           "dggal_installed": _dggal_version(),
           "dggal_status": _dggal_status(recs),
           "dggal_note_per_record": "records' versions.dggal is the version installed at run time; "
                                    "H3/CPDG/MBD records do not use DGGAL",
           "units": "unit sphere; areas in steradians; normalised area a = N*A/(4*pi)",
           "cpdg_sanity_check": sanity, "records": recs}
    (HERE / "results.json").write_text(json.dumps(out, indent=1))

    L = ["# Zone-geometry comparison on the unit sphere", "",
         f"Generated {out['generated_utc']} from `results/*.json` by `compare_report.py`; "
         f"repository HEAD `{out['repository_head'][:12]}`. Method and caveats: README.md.", "",
         f"**DGGAL:** {out['dggal_status']}", "",
         "Normalised area a = N·A/(4π). CV = population SD / mean. IPQ = (4πA − A²)/P². "
         "Residual = fraction of a zone's area closer to another zone's published centre than to its own "
         "(exact clipping against the spherical Voronoi cell). Curved-edge grids are reported at the final "
         "densification r (points per edge); see the convergence table.", ""]
    for scale in ["S", "L"]:
        rs = [r for r in recs if r["scale"] == scale]
        if not rs:
            continue
        L += [f"## Scale {scale}", "",
              "| Grid | Res | N | r | closure | CV % | min a | max a | max/min | IPQ mean | IPQ min | "
              "IPQ non-hex mean / min | resid. mean | resid. max | time s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
        for r in rs:
            m = r["metrics"]
            na = m["norm_area"]
            nh = m.get("ipq_non_hexagon")
            nh = f"{nh['mean']:.6f} / {nh['min']:.6f} (n={nh['n']})" if nh else "n/a"
            res = r.get("residual", [None])[0] if r.get("residual") else None
            d = r.get("densification", {})
            rr = d.get("final_r")
            rtxt = "-" if rr is None else (f"{rr}" + ("" if d.get("converged") else "†"))
            cv = f"{na['cv_percent']:.6f}" if na["cv_percent"] >= 1e-3 else f"{na['cv_percent']:.2e}"
            L.append(f"| {r['label']} | {r['level']} | {r['N']:,} | {rtxt} | {m['closure_rel']:.1e} | "
                     f"{cv} | {na['min']:.6f} | {na['max']:.6f} | {na['max_over_min']:.6f} | "
                     f"{m['ipq']['mean']:.6f} | {m['ipq']['min']:.6f} | {nh} | "
                     f"{fmt(res['mean']) if res else 'not run'} | {fmt(res['max']) if res else 'not run'} | "
                     f"{r['total_seconds']:.0f} |")
        L += ["", "† densification criterion (all tracked metrics change < 1e-6 relative per doubling) not met "
              "within the refinement range run; see the convergence table.", ""]

    L += ["## Densification convergence (curved-edge grids)", ""]
    for r in recs:
        d = r.get("densification", {})
        if not d.get("applies"):
            continue
        L += [f"### {r['label']} level {r['level']} (scale {r['scale']})", "",
              "| r | vertices | closure | CV % | min a | max a | IPQ mean | IPQ min | max rel. change | s |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in d["sequence"]:
            ch = row.get("rel_change")
            mx = max(abs(v) for v in ch.values()) if ch else None
            L.append(f"| {row['r']} | {row['total_vertices']:,} | {row['closure_rel']:.1e} | "
                     f"{row['cv_percent']:.12f} | {row['min']:.10f} | {row['max']:.10f} | "
                     f"{row['ipq_mean']:.10f} | {row['ipq_min']:.10f} | {fmt(mx)} | {row['seconds']:.1f} |")
        L.append("")
        L.append(f"Converged: **{d['converged']}** at r = {d['final_r']}.")
        if "per_zone_contraction_check" in d:
            c = d["per_zone_contraction_check"]
            L.append(f" Per-zone contraction over r = {c['r']}: zones whose area change did not shrink: "
                     f"{c['zones_with_|dA2|>|dA1|']}; median shrink factor {c['median_|dA1|/|dA2|']:.4f}.")
        if "native_area_check" in r:
            nc = r["native_area_check"]
            L.append(f" DGGAL nominal areas: CV {nc['native_norm_area_cv_percent']:.10f} %, min "
                     f"{nc['native_norm_area_min']:.10f}, max {nc['native_norm_area_max']:.10f}; "
                     f"max |measured/nominal − 1| = {nc['max_rel_diff_measured_vs_native']:.2e}.")
        L.append("")

    L += ["## Nearest-site residual details", "",
          "| Grid | Res | r | mean | median | max | min | area-weighted global | lattice estimate (M pts) | "
          "pentagon mean | s |", "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for r in recs:
        for i, x in enumerate(r.get("residual", [])):
            lat = r.get("lattice_check") if i == 0 else None
            lt = f"{lat['misassigned_fraction']:.6f} ± {lat['binomial_se']:.6f} ({lat['points']:,})" if lat else "-"
            pent = x.get("edge5", {}).get("mean") if "edge6" in x else None
            L.append(f"| {r['label']} | {r['level']} | {x['r'] if x['r'] is not None else '-'} | "
                     f"{fmt(x['mean'])} | {fmt(x['median'])} | {fmt(x['max'])} | {fmt(x['min'])} | "
                     f"{fmt(x['area_weighted_global'])} | {lt} | {fmt(pent)} | {x['seconds']:.0f} |")
    L.append("")

    L += ["## CPDG sanity check against the published values", ""]
    for s in sanity:
        L.append(f"- L{s['level']}: reference {s['reference']}; measured "
                 + ", ".join(f"{k} = {v:.8g}" for k, v in s["measured"].items())
                 + f"; agrees to the reference's rounding: **{s['agrees_to_reference_rounding']}**")
    L.append("")
    L += ["## Native-area cross-checks", "",
          "| Grid | Res | source | max rel. diff measured vs native | native closure |", "|---|---:|---|---:|---:|"]
    for r in recs:
        nc = r.get("native_area_check")
        if nc:
            L.append(f"| {r['label']} | {r['level']} | {nc['native_source']} | "
                     f"{nc['max_rel_diff_measured_vs_native']:.2e} | {nc['native_closure_rel']:.1e} |")
    L.append("")
    (HERE / "results.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("wrote results.json, results.md")


if __name__ == "__main__":
    main()
