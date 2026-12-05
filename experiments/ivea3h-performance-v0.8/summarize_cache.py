"""Policy-separated cache results plus one final quiet subset, no pruning."""
import json
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(file):
    return [json.loads(x) for x in (HERE/"raw"/file).read_text(encoding="utf-8-sig").splitlines()]
def stat(rows,level,operation):
    x=[r["elapsed_ns"]/1e6 for r in rows if r.get("operation")==operation and r["case"]=="whole" and r["level"]==level and not r["warmup"] and r["status"]=="ok"]
    return statistics.median(x),min(x),max(x)
def fmt(x):
    return f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"

ib=read("native-pre-cache-intrinsic-all.jsonl")
ia=read("native-cache-intrinsic-all.jsonl")
lb=read("native-final-all.jsonl")
la=read("native-cache-interpolating-all.jsonl")
iq=read("native-quiet-intrinsic-quiet.jsonl")
lq=read("native-quiet-interpolating-quiet.jsonl")
dq=read("dggal-quiet.jsonl")
lines=["# Final geometry/topology benchmark: intrinsic candidate and IVEA3H", "",
"Primary native candidate: paper k=0, aperture3, intrinsic geometry, WGS84 authalic surface. Comparator: installed DGGAL0.0.6 IVEA3H. Equal whole-level populations do not imply equal cells. Release Rust is in-process; directCFFI retains a Python loop/FFI call per zone with reusable buffers. The public Python wrapper additionally allocates objects. CLI startup is excluded.", "",
"## Final quiet subset", "",
"Root paused heavy CPU/GPU/build work for this one additional subset. Same2 warmups/7 samples; engines sequential. Times are median [min,max] milliseconds. Earlier full runs remain retained; this is not a selection of their best samples.", "",
"|7292 cells, reused query|Native intrinsic|IVEA directCFFI|IVEA public Python wrapper|", "|---|---:|---:|---:|"]
for op in ["centers","polygons"]:
    lines.append(f"|WGS84 {op}|{fmt(stat(iq,5,op+'_wgs84_reused_query'))}|{fmt(stat(dq,6,op+'_wgs84_direct_cffi_reused_buffers'))}|{fmt(stat(dq,6,op+'_wgs84_reused_grid'))}|")
lines.append(f"|Neighbor graph|{fmt(stat(iq,5,'neighbors'))}|{fmt(stat(dq,6,'neighbors_direct_cffi_reused_buffers'))}|{fmt(stat(dq,6,'neighbors'))}|")
lines += ["", "Native polygon and neighbor ranges overlap directIVEA. Centers are faster through the measured native interface. Wrapper-only comparison would overstate the native kernel advantage. Native point lookup remains slower in retained complete runs.", "",
"## Face cache, policy-identical before/after", "",
"These complete phase batches preceded the quiet subset. Center-only timings changed substantially despite unchanged code, indicating workstation noise. Observed ratios describe these runs; deterministic tests separately prove zero new face calculations on a repeated boundary when its cache fits.", "",
"|7292 cells|Operation|Before cache|After cache|Observed ratio|", "|---|---|---:|---:|---:|"]
for label,b,a in [("interpolating",lb,la),("intrinsic",ib,ia)]:
    for op in ["polygons_unit_vectors_fresh_query","polygons_unit_vectors_reused_query","polygons_wgs84_reused_query","centers_wgs84_reused_query"]:
        x,y=stat(b,5,op),stat(a,5,op)
        lines.append(f"|{label}|{op}|{fmt(x)}|{fmt(y)}|{x[0]/y[0]:.2f}×|")
lines += ["", "A metric-policy switch is never counted as a speedup. The cache retains original circumcenter arithmetic, three strict local Delaunay checks and minimum margin, keyed by(level,face). Capacity is at most2×site budget; saturation computes normally and adds no resource rejection.", "",
"## Physical parent support export", "", "|812 cells / stage|Core overlap build|Complete support document|", "|---|---:|---:|"]
for label,rows in [("original interpolating",read("native-whole.jsonl")),("support+authalic interpolating",lb),("final quiet interpolating",lq),("final quiet intrinsic",iq)]:
    lines.append(f"|{label}|{fmt(stat(rows,3,'geometric_parent_stencil_build'))}|{fmt(stat(rows,3,'geometric_parent_complete_support_export'))}|")
lines += ["", "Support export previously repeated geometric construction to validate public fields. Sealed exact-bit provenance now checks arrays/configuration/resource requirements without repeating geometry. DGGAL logical hierarchy is not an equivalent polygon-overlap-area export.", "",
"## Fine intrinsic patches", "",
"Native15/IVEA16 both have430,467,212 global cells (mean reference area~1.185km²). Ordinary/seam geographic bounds match; partitions differ. Own-pentagon locations differ. Native returns polygons intersecting the rectangle, so summed full-cell area includes boundary-crossing pieces.", "",
"|Intrinsic case|Native cells|Mean actual full-cell km²|IVEA bbox cells|", "|---|---:|---:|---:|"]
for case in ["ordinary","seam","native_pentagon"]:
    r=next(r for r in ia if r.get("kind")=="case" and r["case"]==case)
    area=next(r["result"]["area_m2"]/r["count"]/1e6 for r in ia if r.get("operation")=="polygons_unit_vectors_reused_query" and r["case"]==case)
    other={"ordinary":"34","seam":"45","native_pentagon":"N/A: different location"}[case]
    lines.append(f"|{case}|{r['count']}|{area:.6f}|{other}|")
lines += ["", "The original IVEA fine-pentagon bbox attempt exited without a completed sample; observed working set14.36GB, parent exit1, cause not established. It was not repeated. Safe radius3 BFS supplements use same seeds, cap256 and a30s process timeout, with achieved counts/areas recorded separately. All failures are retained, including a corrected Python-ID wrapper issue.", "",
"The legacy interpolating own-pentagon bbox returned142 cells; intrinsic returned47. For legacy, independent straight-edge lat/lon clipping found142/142 positive intersections and summed coverage1.0;113 centers inside. Actual spherical areas154,515–326,252m² (mean278,400). This approximate selector sanity check is in patch-geometry-check.json and must not be attributed to intrinsic geometry.", "",
"## Verification", "",
"Full release suite:191 passed,0 failed,1 normally ignored; explicit ignored large release stress test passed. Strict all-target clippy passed. Face-cache tests compare historical uncached boundary/center/margin/area bits across4 apertures and both metrics; resolution keys, disabled/saturated caches, tiny site budgets and deliberate strict-Delaunay failure are covered. TDD repeated-boundary test failed with6 recomputations and passed with0.", "",
"Inverse-authalic tests retain dense historical-reference/dateline/polar checks and <=8 forward evaluations across3,604 latitudes. E2 and forward authalic math are unchanged. Geometry policies retain distinct IDs; caching does not change them."]
checks=[]
for policy,b,a,bfile,afile in [("interpolating",lb,la,"native-final-supplement.jsonl","native-cache-interpolating-supplement.jsonl"),("intrinsic",ib,ia,"native-pre-cache-intrinsic-supplement.jsonl","native-cache-intrinsic-supplement.jsonl")]:
    b=b+read(bfile); a=a+read(afile)
    cases={(r["case"],r["level"]):r for r in b if r.get("kind")=="case"}
    acases={(r["case"],r["level"]):r for r in a if r.get("kind")=="case"}
    for key,row in cases.items():
        checks.append(dict(policy=policy,case=key[0],level=key[1],check="selected_zone_ranks",identical=row["zone_ranks"]==acases[key]["zone_ranks"]))
        for op in ["centers_unit_vectors_reused_query","polygons_unit_vectors_reused_query","point_lookup_reused_query"]:
            x=next(r["result"] for r in b if r.get("operation")==op and (r["case"],r["level"])==key and r["status"]=="ok")
            y=next(r["result"] for r in a if r.get("operation")==op and (r["case"],r["level"])==key and r["status"]=="ok")
            checks.append(dict(policy=policy,case=key[0],level=key[1],check=op,identical=x==y))
(HERE/"cache-output-invariance.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
lines += ["",f"Selected ranks, unit-vector summaries and point rank checksums are identical in{sum(r['identical'] for r in checks)}/{len(checks)} policy-paired checks. Full source/runtime/protocol hashes, CPU metadata and all raw samples remain in raw/. No GPU used.", "",
"The historical interpolating report follows. Primary supporting artifacts: timing-summary.csv, cache-output-invariance.json, PROTOCOL.md and its optimization/cache/quiet addenda."]
report="\n".join(lines)+"\n"
for old,new in {
    "aperture3":"aperture 3", "DGGAL0.0.6":"DGGAL 0.0.6", "directCFFI":"direct CFFI",
    "directIVEA":"direct IVEA", "Same2 warmups/7":"Same 2 warmups/7", "at most2×":"at most 2×",
    "Native15/IVEA16":"Native L15/IVEA L16", "have430":"have 430", "~1.185km²":"~1.185 km²",
    "set14.36GB":"set 14.36 GB", "exit1":"exit 1", "radius3":"radius 3", "cap256":"cap 256",
    "a30s":"a 30 s", "returned142":"returned 142", "returned47":"returned 47",
    "found142/142":"found 142/142", "coverage1.0":"coverage 1.0", ";113":"; 113",
    "areas154,515":"areas 154,515", "326,252m²":"326,252 m²", "mean278,400":"mean 278,400",
    "suite:191":"suite: 191", "passed,0":"passed, 0", "failed,1":"failed, 1", "across4":"across 4",
    "with6":"with 6", "with0":"with 0", "across3,604":"across 3,604", "in72/72":"in 72/72"
}.items(): report=report.replace(old,new)
(HERE/"FACE_CACHE_RESULTS.md").write_text(report,encoding="utf-8")
historical=(HERE/"SUMMARY.md").read_text(encoding="utf-8")
(HERE/"SUMMARY.md").write_text(report+"\n---\n\n"+historical,encoding="utf-8")
print(f"Cache invariance: {sum(r['identical'] for r in checks)}/{len(checks)} identical")
