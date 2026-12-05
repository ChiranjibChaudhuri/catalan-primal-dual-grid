"""Summarize retained samples without dropping failures or outliers."""
import collections
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
PHASE = sys.argv[1] if len(sys.argv) > 1 else "authalic"


def read(name):
    result = []
    path = RAW / name
    if not path.exists():
        return result
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid retained JSONL at {path.name}:{number}") from exc
    return result


all_groups = collections.defaultdict(list)
for path in sorted(RAW.glob("*.jsonl")):
    for row in read(path.name):
        if "elapsed_ns" in row:
            all_groups[(path.name, row["engine"], row["case"], row["level"], row["count"], row["operation"])].append(row)

stats = []
for key, rows in all_groups.items():
    retained = [r for r in rows if not r["warmup"]]
    successful = [r["elapsed_ns"] / 1e6 for r in retained if r["status"] == "ok"]
    stats.append(dict(zip(["file", "engine", "case", "level", "count", "operation"], key),
                      samples=len(retained), warmups=sum(r["warmup"] for r in rows),
                      errors=sum(r["status"] != "ok" for r in retained),
                      median_ms=statistics.median(successful) if successful else None,
                      min_ms=min(successful) if successful else None,
                      max_ms=max(successful) if successful else None))
with (HERE / "timing-summary.csv").open("w", newline="", encoding="utf-8") as out:
    writer = csv.DictWriter(out, fieldnames=list(stats[0]))
    writer.writeheader()
    writer.writerows(stats)

baseline = read("native-whole.jsonl") + read("native-patch.jsonl")
after = read(f"native-{PHASE}-all.jsonl")
dggal = read("dggal.jsonl")


def median(rows, case, level, operation):
    values = [r["elapsed_ns"] / 1e6 for r in rows if r.get("operation") == operation
              and r["case"] == case and r["level"] == level and not r["warmup"] and r["status"] == "ok"]
    return statistics.median(values) if values else None


def fmt(value):
    return f"{value:.3f}" if value is not None else "N/A"


lines = [
    "# IVEA3H/native benchmark v0.8",
    "",
    f"Phase: `{PHASE}`. All times below are batch medians in milliseconds, seven retained samples after two warmups. Full min/max and all operation groups are in `timing-summary.csv`; original samples, warmups and failures remain in `raw/`.",
    "",
    "Release Rust native code is compared with installed DGGAL 0.0.6 IVEA3H using Python 3.11 CFFI. The direct CFFI columns reuse output buffers and retain Python-loop/FFI overhead. Public Python wrappers allocate additional objects. These are measured application interfaces, not isolated C kernel rankings. Whole-level cell counts match; actual cells and geometry differ.",
    "",
    "Native configuration in this historical report: paper k=0, aperture3, interpolating geometry, WGS84 authalic surface. Intrinsic candidate results are presented first in the combined report.",
    "",
    "## Whole-level geometry",
    "",
    "| Cells / native, IVEA level | Operation | Native before | Native after | IVEA direct CFFI | IVEA Python wrapper | Native speedup |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for level, n in [(3, 812), (4, 2432), (5, 7292)]:
    for op, name in [("centers", "WGS84 centers, reused query"), ("polygons", "WGS84 polygons, reused query")]:
        native_op = f"{op}_wgs84_reused_query"
        b = median(baseline, "whole", level, native_op)
        a = median(after, "whole", level, native_op)
        direct = median(dggal, "whole", level + 1, f"{op}_wgs84_direct_cffi_reused_buffers")
        wrapper = median(dggal, "whole", level + 1, f"{op}_wgs84_reused_grid")
        lines.append(f"| {n} / {level},{level+1} | {name} | {fmt(b)} | {fmt(a)} | {fmt(direct)} | {fmt(wrapper)} | {b/a:.2f}× |")
lines += ["", "Native polygon batches include spherical validity/Delaunay work and conversion; IVEA exports its own projection-defined vertices. No claim of equal polygon kernels is made.",
          "", "## Topology, lookup and physical overlap", "",
          "| Cells | Operation | Native after | IVEA direct CFFI | IVEA Python wrapper |",
          "|---|---|---:|---:|---:|"]
for level,n in [(3,812),(4,2432),(5,7292)]:
    for op in ["neighbors", "parents", "children", "point_lookup_reused_query"]:
        a=median(after,"whole",level,op)
        direct=median(dggal,"whole",level+1,"neighbors_direct_cffi_reused_buffers") if op=="neighbors" else None
        wrapper=median(dggal,"whole",level+1,op)
        lines.append(f"| {n if op!='point_lookup_reused_query' else '64 points'} | {op} | {fmt(a)} | {fmt(direct)} | {fmt(wrapper)} |")
for rows,label in [(baseline,"Before"),(after,"After")]:
    core=median(rows,"whole",3,"geometric_parent_stencil_build")
    complete=median(rows,"whole",3,"geometric_parent_complete_support_export")
    lines += ["",f"{label}, 812-cell physical parent overlap: core **{fmt(core)} ms**, complete support export **{fmt(complete)} ms** ({complete/core:.2f}× core). This is polygon clipping with overlap areas; DGGAL's logical parent/child API is not an equivalent overlap export."]
lines += ["", "## Fine geographic patches", "",
          "Both grids have 430,467,212 global cells at native15/IVEA16, about 1.185 km² mean reference area. Counts and actual mean areas below demonstrate differing partitions and native area variation.", "",
          "| Case | Native cells | Native actual mean km² | IVEA cells | IVEA actual mean km² |",
          "|---|---:|---:|---:|---:|"]
for case in ["ordinary","seam","native_pentagon"]:
    native_case=next((r for r in after if r.get("kind")=="case" and r["case"]==case),None)
    native_area=next((r["result"]["area_m2"]/r["count"]/1e6 for r in after if r.get("operation")=="polygons_unit_vectors_reused_query" and r["case"]==case and r.get("status")=="ok"),None)
    other=next((r for r in dggal if r.get("kind")=="area" and r["case"]==case),None)
    lines.append(f"| {case} | {native_case['count'] if native_case else 'N/A'} | {fmt(native_area)} | {other['count'] if other else 'N/A'} | {fmt(other['actual_mean_area_m2']/1e6) if other else 'N/A'} |")
lines += ["", "The native-pentagon and IVEA-pentagon patches use each grid's own first pentagon center; they are different locations. IVEA's original fine pentagon bbox enumeration failed before emitting a sample: process exit 1, empty stderr, observed working set 14.36 GB. The raw declaration/failure observations are preserved, and that enumeration is no longer run. Ordinary and seam IVEA patches succeeded. No synthetic time or success count replaces the failed case.",
          "", "## Supplementary bounded disks", "",
          "The addendum defines same-coordinate, radius-three BFS with cap256 and a 30-second process timeout. This is a different safe workload with different covered areas, not a substitute for failed bbox enumeration.", "",
          "| Case | Native cells | Native covered km² | IVEA cells | IVEA covered km² |",
          "|---|---:|---:|---:|---:|"]
ns=read(f"native-{PHASE}-supplement.jsonl")
ds=read("dggal-supplement.jsonl")
for case in ["disk_ordinary","disk_seam","disk_ivea3h_pentagon"]:
    nr=next((r for r in ns if r.get("kind")=="case" and r["case"]==case),None)
    na=next((r["result"]["area_m2"]/1e6 for r in ns if r.get("operation")=="polygons_unit_vectors_reused_query" and r["case"]==case and r.get("status")=="ok"),None)
    dr=next((r for r in ds if r.get("kind")=="area" and r["case"]==case),None)
    lines.append(f"| {case} | {nr['count'] if nr else 'N/A'} | {fmt(na)} | {dr['count'] if dr else 'N/A'} | {fmt(dr['actual_mean_area_m2']*dr['count']/1e6) if dr else 'N/A'} |")
lines += ["", "A supplementary first attempt hit an unhashable Python DGGRSZone wrapper; its failed samples/stderr are retained as `dggal-supplement-failed-binding.*`. Converting neighbor wrapper IDs to integers fixed the harness. The successful bounded run is stored separately.",
          "", "## Optimization and validation", "",
          "Inverse authalic conversion previously evaluated the stable forward mapping 60 times per coordinate. The optimized inverse uses its analytic derivative, safeguarded Newton steps, an angular f64 convergence criterion and bounded bisection fallback. E2 and forward authalic math are preserved. No coordinate-system or grid identity change is intended. Dense round-trip/reference/polar tests retain tight numerical assertions; a time-independent evaluation test first failed at60 and now passes at <=8 evaluations across3,604 latitudes.",
          "", "Full `cargo test` passed, including existing/new geographic tests and doctest. Later full release verification passed191 tests; the ignored large release stress test was explicitly run and passed. Strict clippy passed after a test-only support alias fixed an earlier retained lint failure. Source SHA256 manifests, git state, compiler, protocol hash and CPU/runtime metadata are retained. Shared-workstation concurrency and observed batch noise limit ratio generalization.",
          "", "Remaining cost: native full validated polygon construction remains slower than direct IVEA CFFI at the largest measured level; native point lookup also remains slower. Public-wrapper speed alone must not be used to claim universal superiority. Native topology and cached centers are competitive at these sizes. Physical overlap work is separate from logical topology."]

# Verify unchanged non-geographic results and selected IDs across optimization.
def case_map(rows):
    return {(r["case"],r["level"]):r for r in rows if r.get("kind")=="case"}
bmap,amap=case_map(baseline),case_map(after)
ids_unchanged=all(amap[k]["zone_ranks"]==v["zone_ranks"] for k,v in bmap.items() if k in amap)
checks=[]
for case,level in bmap:
    for op in ["centers_unit_vectors_reused_query","polygons_unit_vectors_reused_query","point_lookup_reused_query"]:
        b=next((r["result"] for r in baseline if r.get("operation")==op and r["case"]==case and r["level"]==level and r.get("status")=="ok"),None)
        a=next((r["result"] for r in after if r.get("operation")==op and r["case"]==case and r["level"]==level and r.get("status")=="ok"),None)
        checks.append(dict(case=case,level=level,operation=op,identical=b==a))
(HERE/"output-invariance.json").write_text(json.dumps(dict(selected_zone_ranks_identical=ids_unchanged,checks=checks),indent=2),encoding="utf-8")
lines += ["", f"Selected-zone ranks unchanged: **{ids_unchanged}**. Unit-vector center/polygon summaries and point-query rank checksums unchanged in **{sum(r['identical'] for r in checks)}/{len(checks)}** comparisons. See `output-invariance.json`."]
(HERE/"SUMMARY.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print(f"Wrote {len(stats)} timing groups; phase={PHASE}; invariance={all(r['identical'] for r in checks) and ids_unchanged}")
