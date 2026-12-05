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
