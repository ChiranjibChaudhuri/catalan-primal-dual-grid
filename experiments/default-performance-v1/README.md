# Default slice-and-dice CPU results

Actual CPU measurements on 2026-10-30, Intel Core i7-12700H (14 physical cores, 20 logical processors), Windows 10 build 26300. Rust 1.98 release; DGGAL 0.0.6 in its existing Python 3.11.14 environment. No GPU compute. OS-managed clocks and affinity; no frequency locking. Two exclusive quiet windows were coordinated with the other workers. All raw warmups, seven retained samples per operation, extrema, process exits and failures are preserved.

The default configuration is exactly `5d5eddf278cd77f8b4a7a3465bc7861328b1790d28e8b1fc89db88f2f2219278`, replayed from [default-configuration.json](default-configuration.json). Primary A4L4 has 7682 cells, versus IVEA3H L6 with 7292: **5.3483% more native cells**. Mean whole-cell area is 66397.5035 km² versus 69948.6590 km². The exact-count A3L5 control has 7292 cells and the latter mean area; it is not the default. Geometries differ.

## Primary whole-grid comparison

The following medians use the complete `optimized1` run for both engines. DGGAL direct CFFI reuses buffers but includes Python loops and boundary calls. Native includes Rust geometry validity checks and the WGS84 conversion. Batch and per-cell figures are both shown; lookup is per point. Ratios are observed API costs, not pure kernel comparisons.

| Operation | Native batch ms | IVEA direct batch ms | Native ns/item | IVEA ns/item | IVEA/native per-item ratio |
|---|---:|---:|---:|---:|---:|
| Warm WGS84 centers | 4.4825 | 10.3685 | 583.5 | 1421.9 | 2.437 |
| Warm WGS84 polygons | 41.8898 | 29.9426 | 5453.0 | 4106.2 | 0.753 |
| Neighbors | 38.0949 | 8.6997 | 4959.0 | 1193.0 | 0.241 |
| 64 fixed point lookups | 2.0257 | 0.0618 | 31651.6 | 965.6 | 0.031 |

A ratio above one favors the native API for this measured operation. Centers favor native; polygons, neighbors and point lookup favor IVEA. The public-wrapper DGGAL results remain in the CSV and raw records; they are not substituted for its faster direct-buffer path.

## Prepared root-frame optimization and its limits

The root-map diagnostic measured 254.67 ns/evaluation before caching; native fresh centers cost 834.26 ns/cell. This motivated caching normalized root-face constants in one immutable validated frame per root face. It does not measure an exclusive sampled-profiler fraction. The public map retains its arithmetic and error behavior; dynamic products retain their original order. Grid identity and exact coordinates remain unchanged.

The strongest comparison below repeats the preserved baseline and optimized binaries in the **same second quiet window**, sequential baseline then optimized. It is not randomized and does not establish a general speedup.

| Default A4L4 operation | Paired baseline ms | Paired optimized ms | Change | Original baseline ms | Full optimized ms |
|---|---:|---:|---:|---:|---:|
| Fresh unit centers | 7.1418 | 5.7857 | -19.0% | 6.4088 | 7.0970 |
| Fresh WGS84 centers | 11.5889 | 8.3759 | -27.7% | 8.8217 | 8.6177 |
| Fresh unit polygons | 85.1418 | 80.5011 | -5.5% | 80.4757 | 75.0282 |
| Fresh WGS84 polygons | 117.1664 | 97.6613 | -16.6% | 101.8388 | 98.9174 |
| Warm WGS84 centers | 4.6727 | 4.4485 | -4.8% | 3.8747 | 4.4825 |
| Warm WGS84 polygons | 42.6334 | 42.8505 | +0.5% | 40.4409 | 41.8898 |
| Neighbors | 41.7437 | 40.1839 | -3.7% | 34.3247 | 38.0949 |
| 64 point lookups | 1.5869 | 1.6986 | +7.0% | 1.4866 | 2.0257 |
| 32 geometric parent intersections | 5.3040 | 4.9378 | -6.9% | 5.9595 | 5.1445 |

The paired cold-center reductions support this narrow cache, but the independent full runs include a fresh-unit-center regression (6.4088 to 7.0970 ms), warm-polygon regression and lookup regression. Even unaffected topology varies, showing host/runtime noise. No broad performance improvement is claimed. This optimization does not address the dominant A4 neighbor/topology work. Retaining it is justified only as a small exact-output arithmetic cache with promising paired cold-query results.

## Exact-count control

| A3L5 operation (7292 cells) | Native batch ms | Native ns/item | IVEA direct ns/item |
|---|---:|---:|---:|
| Warm WGS84 centers | 3.3123 | 454.2 | 1421.9 |
| Warm WGS84 polygons | 37.7628 | 5178.7 | 4106.2 |
| Neighbors | 8.7579 | 1201.0 | 1193.0 |
| 64 fixed point lookups | 0.7455 | 11648.4 | 965.6 |

## Cold setup and geometric support

Cold setup excludes process startup/import. Snapshot replay excludes disk I/O and starts from parsed JSON; snapshot JSON parsing is separate. Geometric rows select the first 32 whole-cell ranks. Complete support export starts from an already built, factory-sealed stencil and includes JSON encoding to bytes; build-plus-export is separate. DGGAL logical parent/child incidence is not equivalent to geometric polygon overlaps and has no ratio here.

| Native default operation | Baseline ms | Optimized ms |
|---|---:|---:|
| `grid_recipe_construction` | 0.5070 | 0.5973 |
| `snapshot_json_parse` | 0.0327 | 0.0410 |
| `snapshot_validated_replay` | 0.2799 | 0.4549 |
| `geometric_parent_stencil_build` | 5.9595 | 5.1445 |
| `geometric_parent_sealed_support_export` | 0.0783 | 0.0758 |
| `geometric_parent_build_and_support_export` | 4.0128 | 5.4941 |

## Fine bounded cases

Native A4L12 has 503316482 cells and 1.0134093358 km² mean reference area; IVEA L16 has 430467212 cells and 1.1849116669 km². These are nearby, unequal scales. Every fine workload uses radius-three BFS, cap 256, 30-second process-tree timeout. No whole fine level or pentagon bounding-box enumeration was attempted.

| Fine case | Native cells | IVEA cells | Native actual mean km² | IVEA actual mean km² |
|---|---:|---:|---:|---:|
| ordinary | 37 | 37 | 1.013409343 | 1.184911672 |
| seam | 37 | 37 | 1.013409043 | 1.184911672 |
| ivea-pentagon | 37 | 31 | 1.013409341 | 1.178541180 |
| own-pentagon | 31 | 31 | 1.006992091 | 1.178541180 |

The common IVEA-pentagon location is an ordinary 37-cell patch in the native orientation. Each own-pentagon case contains 31 cells and is a different geographic location; these are separate defect workloads. Fine timing medians/min/max, native geometric intersections and support costs are all retained in `timing-summary.csv`. All bounded cases succeeded.

## Correctness, retained limitations and reproduction

- Full native release suite: **217 passed, 1 preexisting ignored stress test**. Strict release all-target clippy passed. The ignored larger stress test was not run in this task.
- TDD preparation tests: expected RED for missing frame type, then two GREEN tests over all sixty roots, rigid rotations, accepted near-unit inputs, endpoints, thin faces and invalid inputs against independent historical arithmetic.
- [output-invariance.json](output-invariance.json): exact SHA256 fingerprints agree for whole A4L4, whole A3L5 and all four fine patches. Digests cover every center/polygon/area f64 bit, IDs, ordered neighbors and fixed lookup ranks. These finite cases do not prove all-level Delaunay validity.
- All **444 timing groups** contain two warmups and seven retained successful samples; **0 timed errors** and **0 process timeouts**. No outlier removal.
- Initial `build-baseline` was invalidated by concurrent harness edits during compilation; its log and before/after hashes remain retained. It supplied no timing evidence. `baseline1` was untimed procedural correctness; `baseline2` is the frozen-snapshot timed baseline.
- Raw source/binary/protocol hashes are tied to each labeled build/run. Baseline source copies remain in this new directory; the old v0.8 archive was not edited.

```powershell
python experiments/default-performance-v1/run.py build fresh-label
python experiments/default-performance-v1/run.py check fresh-label
python experiments/default-performance-v1/run.py measure fresh-label --quiet-grant "record ROOT grant here"
python experiments/default-performance-v1/summarize.py
```

Result labels must be fresh: evidence files are opened exclusively. The driver uses `target/default-perf-check`, the existing isolated DGGAL interpreter and copied exact default snapshot. Read PROTOCOL.md and all prospective addenda before reproducing. Construction and API bindings differ; same count is not same geometry, and observed CPU timings do not establish universal speed rankings.
