# Native implementation ledger — plan: docs/superpowers/plans/2026-10-27-native-capabilities.md (internal planning note, not included in this repository)

User instruction: “we dont want dggal implement native”. Proceed inline with
native Rust and CLI capabilities in this folder. The instruction supplies
the implementation route and directs execution; no additional approval loop.

Isolation: existing user-requested standalone directory; parent is not a git
repository. No commits/worktree helpers apply.

Pre-flight: task 1 supplies sparse metrics to task 3; task 2 supplies spherical
and geographic contracts to tasks 3–5; task 3 supplies checked identity and
geometry to tasks 4–5. No conflicting interfaces found.

Ruling: native u128 counts and typed IDs preserve level-30 triangle capability;
do not impose DGGAL's u64 representation on an independently implemented API.

Ruling: custom noncongruent hex geometry uses geometric subzone enumeration,
with bounded output and honest enumeration cost; do not copy ISEA-specific
count formulas or call graph descendants geometric subzones.

Task 1: sparse metric/reference comparisons, nearest-site oracle, selected
level 10/16/22/26/30 center round trips and positive areas pass (4 tests).
Original all-target suite also passes. Existing signed_triangle_area already
uses a stable translated cross product; its new small-cell fixture passes
without a production change.

Task 2: spherical octant/intersection, authalic conversion and axis order,
arc latitude extrema, dateline and pole fixtures pass (3 tests).

Task 3: exhaustive dense rank/text-ID round trips through level 4, selected
level-30 ranks, hierarchy, globe area closure, coordinate and scale selection
pass (3 tests). Dependencies are pinned serde_json 1.0.154 and sha2 0.10.9.

Task 4: regional floods match exhaustive low-level geometric queries for
both families; geometric hex subzones match exhaustive levels 0–3; exact
triangle random access at depth 30, shared-parent/noncontainment example,
compaction set round trips and explicit budget failures pass (5 tests).

Task 5: complete. Native `mbd` implements all twelve command workflows with
JSON output, file IO, custom mesh/surface/resource options, geographic export,
and scalar DGGS-JSON conversion. Usage and deliberate semantic/performance
differences are in NATIVE_API.md. No DGGAL runtime or driver was introduced.

## Independent review and corrections

One fresh read-only whole-change review found three Important issues:

- Single-feature/refined-vertex queries bypassed sample limits. Shared checks
  now enforce budgets, including actual exported closure/split samples.
- A multiply traversed polygon could double-count area. Repeated vertices are
  rejected before a checked convex polygon is constructed.
- Scalar encoding accepted structured data its decoder rejected, and shape
  validation accepted non-object JSON. Both directions now enforce the scalar
  and shape contracts.

Minor validation findings were also fixed: validate both arguments before
neighbor-predicate short circuits, and validate public surface parameters in
inverse geographic conversion. A measured high-resolution contact sliver was
traced to recomputing shared endpoints in polygon clipping. Exact shared
endpoints now retain zero side values and are reused at intersections;
level-30 triangle and level-20 hex shared-edge regression cases pass.

Independent Shapely/GeographicLib QA found a polar export self-intersection:
an arbitrary pole longitude created an extra wedge, while artificial meridian
cuts produced GIS-invalid adjacent MultiPolygon parts. Export now carries the
incoming/outgoing pole longitudes and cuts only at the antimeridian. The
dedicated polar regression passes.

The reviewer declined universal/global Voronoi guarantees for arbitrary custom
meshes, as these are explicitly conditional. The parent independently checked
GeoJSON topology/coverage. Sparse metric random checks now cover every level
0–30; the reviewer additionally sampled 1,000 site center round trips and 1,000
direction queries across levels 10/20/24/28/30 without failure. These are finite
tests, not a proof for every mesh or numerical boundary.

## Final verification

- `cargo fmt --check`: pass.
- `cargo clippy --all-targets -- -D warnings`: pass.
- Full restored debug suite: 62 passed; the separately marked stress test is
  excluded in debug defaults.
- `cargo test --release --all-targets -- --include-ignored`: 63 passed,
  zero failures, including the existing 65,612-cell metric stress test.
- `cargo test --doc`: 1 passed. Total distinct passing tests including stress
  and doctest: 64. Native additions account for 26 regular test functions.
- Nine selected native arithmetic/contract mutations: 9/9 detected by
  executed failing tests; source restored and full debug suite passed.
  The first mutation run exposed a missing compaction-hole fixture. Added a
  missing-member case; rerun detects the unsafe incomplete-cover replacement.
- Independent GIS QA: 2,108 exported features / 2,162 polygon parts across
  levels 0–3 for both families. All are Shapely-valid, closed, correctly
  oriented according to GeographicLib, and collectively cover the geographic
  world rectangle without material gaps/overlaps. Maximum spherical area
  closure error is 2.22e-16; geographic gap/overlap fractions stay below 2e-15.

Evidence: docs/validation/native_summary.json, native_debug.txt,
native_release.txt, native_doctests.txt, native_clippy.txt,
native_mutations.json, and native_geojson.json. Reproduce GIS QA with
scripts/validate_native_geojson.py (optional Shapely/GeographicLib dependency)
and native mutations with scripts/mutation_check_native.py (run alone).

The original PDF and report bundle remain an explicitly historical snapshot.
No new benchmark, formal optimality proof, OGC conformance, binary-driver
compatibility, or global Delaunay certificate for arbitrary meshes is claimed.
