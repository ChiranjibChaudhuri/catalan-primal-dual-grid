# Final geometry/topology benchmark: intrinsic candidate and IVEA3H

Primary native candidate: paper k=0, aperture 3, intrinsic geometry, WGS84 authalic surface. Comparator: installed DGGAL 0.0.6 IVEA3H. Equal whole-level populations do not imply equal cells. Release Rust is in-process; direct CFFI retains a Python loop/FFI call per zone with reusable buffers. The public Python wrapper additionally allocates objects. CLI startup is excluded.

## Final quiet subset

Root paused heavy CPU/GPU/build work for this one additional subset. Same 2 warmups/7 samples; engines sequential. Times are median [min,max] milliseconds. Earlier full runs remain retained; this is not a selection of their best samples.

|7292 cells, reused query|Native intrinsic|IVEA direct CFFI|IVEA public Python wrapper|
|---|---:|---:|---:|
|WGS84 centers|2.867 [2.613, 3.548]|7.431 [4.764, 13.377]|27.769 [25.282, 34.467]|
|WGS84 polygons|26.198 [23.413, 28.695]|23.957 [21.326, 25.549]|466.892 [458.221, 505.613]|
|Neighbor graph|6.827 [6.573, 6.919]|5.960 [5.288, 9.684]|173.972 [166.422, 179.859]|

Native polygon and neighbor ranges overlap direct IVEA. Centers are faster through the measured native interface. Wrapper-only comparison would overstate the native kernel advantage. Native point lookup remains slower in retained complete runs.

## Face cache, policy-identical before/after

These complete phase batches preceded the quiet subset. Center-only timings changed substantially despite unchanged code, indicating workstation noise. Observed ratios describe these runs; deterministic tests separately prove zero new face calculations on a repeated boundary when its cache fits.

|7292 cells|Operation|Before cache|After cache|Observed ratio|
|---|---|---:|---:|---:|
|interpolating|polygons_unit_vectors_fresh_query|59.257 [56.393, 66.770]|31.532 [30.177, 35.268]|1.88×|
|interpolating|polygons_unit_vectors_reused_query|57.746 [53.711, 59.897]|24.600 [17.936, 37.497]|2.35×|
|interpolating|polygons_wgs84_reused_query|80.748 [69.572, 87.425]|59.625 [48.455, 74.453]|1.35×|
|interpolating|centers_wgs84_reused_query|3.086 [3.008, 3.607]|6.138 [5.803, 6.724]|0.50×|
|intrinsic|polygons_unit_vectors_fresh_query|47.436 [45.165, 53.339]|35.041 [30.705, 40.838]|1.35×|
|intrinsic|polygons_unit_vectors_reused_query|49.334 [46.672, 51.772]|14.755 [12.622, 17.299]|3.34×|
|intrinsic|polygons_wgs84_reused_query|64.783 [59.797, 71.554]|40.548 [32.810, 48.159]|1.60×|
|intrinsic|centers_wgs84_reused_query|2.859 [2.663, 3.129]|4.168 [4.094, 4.346]|0.69×|

A metric-policy switch is never counted as a speedup. The cache retains original circumcenter arithmetic, three strict local Delaunay checks and minimum margin, keyed by(level,face). Capacity is at most 2×site budget; saturation computes normally and adds no resource rejection.

## Physical parent support export

|812 cells / stage|Core overlap build|Complete support document|
|---|---:|---:|
|original interpolating|29.361 [27.757, 31.918]|62.950 [54.116, 67.086]|
|support+authalic interpolating|27.632 [25.647, 33.290]|28.198 [27.453, 33.833]|
|final quiet interpolating|18.994 [17.947, 19.922]|19.107 [17.925, 26.734]|
|final quiet intrinsic|17.433 [16.516, 19.574]|21.525 [18.404, 22.447]|

Support export previously repeated geometric construction to validate public fields. Sealed exact-bit provenance now checks arrays/configuration/resource requirements without repeating geometry. DGGAL logical hierarchy is not an equivalent polygon-overlap-area export.

## Fine intrinsic patches

Native L15/IVEA L16 both have 430,467,212 global cells (mean reference area~1.185 km²). Ordinary/seam geographic bounds match; partitions differ. Own-pentagon locations differ. Native returns polygons intersecting the rectangle, so summed full-cell area includes boundary-crossing pieces.

|Intrinsic case|Native cells|Mean actual full-cell km²|IVEA bbox cells|
|---|---:|---:|---:|
|ordinary|30|1.234829|34|
|seam|42|1.216309|45|
|native_pentagon|47|0.988277|N/A: different location|

The original IVEA fine-pentagon bbox attempt exited without a completed sample; observed working set 14.36 GB, parent exit 1, cause not established. It was not repeated. Safe radius 3 BFS supplements use same seeds, cap 256 and a 30 s process timeout, with achieved counts/areas recorded separately. All failures are retained, including a corrected Python-ID wrapper issue.

The legacy interpolating own-pentagon bbox returned 142 cells; intrinsic returned 47. For legacy, independent straight-edge lat/lon clipping found 142/142 positive intersections and summed coverage 1.0; 113 centers inside. Actual spherical areas 154,515–326,252 m² (mean 278,400). This approximate selector sanity check is in patch-geometry-check.json and must not be attributed to intrinsic geometry.

## Verification

Full release suite: 191 passed, 0 failed, 1 normally ignored; explicit ignored large release stress test passed. Strict all-target clippy passed. Face-cache tests compare historical uncached boundary/center/margin/area bits across 4 apertures and both metrics; resolution keys, disabled/saturated caches, tiny site budgets and deliberate strict-Delaunay failure are covered. TDD repeated-boundary test failed with 6 recomputations and passed with 0.

Inverse-authalic tests retain dense historical-reference/dateline/polar checks and <=8 forward evaluations across 3,604 latitudes. E2 and forward authalic math are unchanged. Geometry policies retain distinct IDs; caching does not change them.

Selected ranks, unit-vector summaries and point rank checksums are identical in 72/72 policy-paired checks. Full source/runtime/protocol hashes, CPU metadata and all raw samples remain in raw/. No GPU used.

The historical interpolating report follows. Primary supporting artifacts: timing-summary.csv, cache-output-invariance.json, PROTOCOL.md and its optimization/cache/quiet addenda.

---

# IVEA3H/native benchmark v0.8

Phase: `cache-interpolating`. All times below are batch medians in milliseconds, seven retained samples after two warmups. Full min/max and all operation groups are in `timing-summary.csv`; original samples, warmups and failures remain in `raw/`.

Release Rust native code is compared with installed DGGAL 0.0.6 IVEA3H using Python 3.11 CFFI. The direct CFFI columns reuse output buffers and retain Python-loop/FFI overhead. Public Python wrappers allocate additional objects. These are measured application interfaces, not isolated C kernel rankings. Whole-level cell counts match; actual cells and geometry differ.

Native configuration in this historical report: paper k=0, aperture3, interpolating geometry, WGS84 authalic surface. Intrinsic candidate results are presented first in the combined report.

## Whole-level geometry

| Cells / native, IVEA level | Operation | Native before | Native after | IVEA direct CFFI | IVEA Python wrapper | Native speedup |
|---|---|---:|---:|---:|---:|---:|
| 812 / 3,4 | WGS84 centers, reused query | 5.720 | 0.413 | 0.981 | 4.727 | 13.86× |
| 812 / 3,4 | WGS84 polygons, reused query | 43.422 | 3.924 | 3.692 | 70.389 | 11.06× |
| 2432 / 4,5 | WGS84 centers, reused query | 18.323 | 1.064 | 3.331 | 17.062 | 17.22× |
| 2432 / 4,5 | WGS84 polygons, reused query | 99.627 | 11.632 | 9.868 | 264.242 | 8.56× |
| 7292 / 5,6 | WGS84 centers, reused query | 43.190 | 6.138 | 6.826 | 39.873 | 7.04× |
| 7292 / 5,6 | WGS84 polygons, reused query | 459.353 | 59.625 | 38.928 | 944.677 | 7.70× |

Native polygon batches include spherical validity/Delaunay work and conversion; IVEA exports its own projection-defined vertices. No claim of equal polygon kernels is made.

## Topology, lookup and physical overlap

| Cells | Operation | Native after | IVEA direct CFFI | IVEA Python wrapper |
|---|---|---:|---:|---:|
| 812 | neighbors | 0.773 | 1.082 | 26.453 |
| 812 | parents | 0.634 | N/A | 16.306 |
| 812 | children | 1.230 | N/A | 30.420 |
| 64 points | point_lookup_reused_query | 0.353 | N/A | 0.097 |
| 2432 | neighbors | 1.954 | 3.053 | 78.159 |
| 2432 | parents | 1.456 | N/A | 39.372 |
| 2432 | children | 2.877 | N/A | 124.949 |
| 64 points | point_lookup_reused_query | 0.603 | N/A | 0.139 |
| 7292 | neighbors | 7.181 | 7.792 | 390.104 |
| 7292 | parents | 5.490 | N/A | 215.089 |
| 7292 | children | 10.622 | N/A | 308.725 |
| 64 points | point_lookup_reused_query | 0.773 | N/A | 0.070 |

Before, 812-cell physical parent overlap: core **29.361 ms**, complete support export **62.950 ms** (2.14× core). This is polygon clipping with overlap areas; DGGAL's logical parent/child API is not an equivalent overlap export.

After, 812-cell physical parent overlap: core **20.325 ms**, complete support export **26.819 ms** (1.32× core). This is polygon clipping with overlap areas; DGGAL's logical parent/child API is not an equivalent overlap export.

## Fine geographic patches

Both grids have 430,467,212 global cells at native15/IVEA16, about 1.185 km² mean reference area. Counts and actual mean areas below demonstrate differing partitions and native area variation.

| Case | Native cells | Native actual mean km² | IVEA cells | IVEA actual mean km² |
|---|---:|---:|---:|---:|
| ordinary | 29 | 1.211 | 34 | 1.185 |
| seam | 38 | 1.198 | 45 | 1.185 |
| native_pentagon | 142 | 0.278 | N/A | N/A |

The native-pentagon and IVEA-pentagon patches use each grid's own first pentagon center; they are different locations. IVEA's original fine pentagon bbox enumeration failed before emitting a sample: process exit 1, empty stderr, observed working set 14.36 GB. The raw declaration/failure observations are preserved, and that enumeration is no longer run. Ordinary and seam IVEA patches succeeded. No synthetic time or success count replaces the failed case.

## Supplementary bounded disks

The addendum defines same-coordinate, radius-three BFS with cap256 and a 30-second process timeout. This is a different safe workload with different covered areas, not a substitute for failed bbox enumeration.

| Case | Native cells | Native covered km² | IVEA cells | IVEA covered km² |
|---|---:|---:|---:|---:|
| disk_ordinary | 37 | 44.808 | 37 | 43.842 |
| disk_seam | 37 | 44.312 | 37 | 43.842 |
| disk_ivea3h_pentagon | 37 | 45.924 | 31 | 36.535 |

A supplementary first attempt hit an unhashable Python DGGRSZone wrapper; its failed samples/stderr are retained as `dggal-supplement-failed-binding.*`. Converting neighbor wrapper IDs to integers fixed the harness. The successful bounded run is stored separately.

## Optimization and validation

Inverse authalic conversion previously evaluated the stable forward mapping 60 times per coordinate. The optimized inverse uses its analytic derivative, safeguarded Newton steps, an angular f64 convergence criterion and bounded bisection fallback. E2 and forward authalic math are preserved. No coordinate-system or grid identity change is intended. Dense round-trip/reference/polar tests retain tight numerical assertions; a time-independent evaluation test first failed at60 and now passes at <=8 evaluations across3,604 latitudes.

Full `cargo test` passed, including existing/new geographic tests and doctest. Later full release verification passed191 tests; the ignored large release stress test was explicitly run and passed. Strict clippy passed after a test-only support alias fixed an earlier retained lint failure. Source SHA256 manifests, git state, compiler, protocol hash and CPU/runtime metadata are retained. Shared-workstation concurrency and observed batch noise limit ratio generalization.

Remaining cost: native full validated polygon construction remains slower than direct IVEA CFFI at the largest measured level; native point lookup also remains slower. Public-wrapper speed alone must not be used to claim universal superiority. Native topology and cached centers are competitive at these sizes. Physical overlap work is separate from logical topology.

Selected-zone ranks unchanged: **True**. Unit-vector center/polygon summaries and point-query rank checksums unchanged in **18/18** comparisons. See `output-invariance.json`.
