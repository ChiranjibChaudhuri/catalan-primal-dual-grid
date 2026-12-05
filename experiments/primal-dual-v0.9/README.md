# Direct slice-and-dice primal/dual reference

This experiment checks the new native `slice-dice-primal-v1` metric with one
public refinement level. Its default aperture-four construction is
`T_L = M_s(R_4^L(P))`, `H_L = VoronoiDual(T_L)`, where `P` is the unrefined
spherical pentakis seed. There is no base refinement offset. Level zero has
32 dual cells: 12 pentagons and 20 hexagons. Complete level counts are
`N_L = 30 * aperture^L + 2`.

This is the project's direct primal/dual extension. The
[2024 Wecker–Hall–Samavati paper](https://doi.org/10.3390/ijgi13110373)
motivates the Catalan base and leaves hexagonal MBD as future work. The
vertex-oriented slice-and-dice construction comes from
[Hall et al. (2020), sections 3.3–3.4](https://doi.org/10.3390/ijgi9050315).
Neither source specifies this exact public hexagonal hierarchy or proves an
optimal dual-cell area CV. The existing higher-resolution paper-base recipes
and their archived evidence are separate, preserved configurations.

## Independent reference and numerical scope

`verify_reference.py` constructs an icosahedron from golden-ratio coordinates,
uses a convex hull to identify its faces, normalizes the twenty face centers,
and takes a second convex hull of the resulting 32 sites. It independently
identifies the unique degree-five vertex of every pentakis triangle as apex
`B`. It does not use exported native base vertices, native integer addresses,
native refined faces, or the Rust inverse map for this reference.

For barycentric weights `(1-s, s(1-m), sm)` in the apex-oriented triangle
`(B,A,C)`, the reference locates `D` on minor arc `AC` by 58-step bisection of
`area(B,A,D) / area(B,A,C) = m`. It then locates `Q` on minor arc `BD` using
`|Q-B|^2 / |D-B|^2 = s^2`. This solves the defining area conditions numerically
instead of copying the production closed-form inverse. Exact integer
barycentric seam keys deduplicate the independently mapped root triangles.
All duplicate seam placements are compared before deduplication.

At aperture four, native sets are compared in both directions against this
reference and against `paper_pentakis_base(L)`. The latter is an additional
reference with independent refined topology, but shares the production
`slice_dice_inverse` and therefore is not counted as an independent map oracle.
The pass tolerance is `2e-12` chord distance. This is a floating-point
agreement test, not a symbolic identity proof.

SciPy `SphericalVoronoi` separately computes the actual nearest-generator
Voronoi regions, cell areas, and region adjacency from every exported site.
The native polygons' full adjacency, degree counts, area closure, and every
cell area are compared with that construction. Native geometry errors are
retained explicitly in each raw export. Complete exports have a 10,000-cell
budget and stop at aperture-four level four and other-aperture level two.
There is no complete fine-globe construction.

## Measured results

The final exact measurements and source hashes are in
[`reference-results.json`](reference-results.json). Aperture-four results,
including all twelve pentagons in each population CV, are:

| Public level | Cells | Hexagons | Pentagons | Area CV |
|---:|---:|---:|---:|---:|
| 0 | 32 | 20 | 12 | 0.0290324199 |
| 1 | 122 | 110 | 12 | 0.0319302479 |
| 2 | 482 | 470 | 12 | 0.0179132055 |
| 3 | 1,922 | 1,910 | 12 | 0.00920061882 |
| 4 | 7,682 | 7,670 | 12 | 0.00463054385 |

Across aperture-four levels zero through four, the maximum bidirectional
chord discrepancy is `5.237e-16` against the independent numerical reference
and `5.088e-16` against the historical paper factory. The maximum independent
seam discrepancy is `3.552e-16`. All native neighbors agree with the
independent Voronoi adjacency. The maximum per-cell native/oracle area
discrepancy over those levels is `4.719e-15` steradians. Independent total-area
closure differs from `4*pi` by at most `4.566e-13` steradians; native closure
differs by at most `1.777e-15` steradians.

All fourteen complete exports, including apertures 3, 7, and 13 at levels zero
through two, have no native area errors, no independent adjacency mismatches,
twelve pentagons, and only hexagons otherwise. Site persistence between all
successive complete exports is bit-for-bit exact.

The sparse exporter also checks ten selected cell ranks per aperture at levels
4, 8, and 12, with a separate 4,096-site budget per query. All 120 center/area
queries succeed and evaluate at most thirteen sites each. The nominal largest
grid is aperture 13, level 12, with 698,942,553,674,432 cells; only the selected
queries are evaluated. Exact ranks, areas, errors, and resource use are in
[`raw/sparse-probes.json`](raw/sparse-probes.json).

These finite tests do not establish all-level Delaunay validity for any
aperture. The observed initial CV increase also rules out a blanket claim of
monotonically improving area CV. Voronoi cells are unequal in area and need
not be nested polygons; geometric hierarchy continues to use spherical cell
overlaps. Replacing mapped curves by great-circle primal edges does not
transfer continuous-map equal-area guarantees to dual polygons.

## Reproduce

From the repository root with the available Rust toolchain and Python with
NumPy and SciPy installed:

```powershell
python experiments/primal-dual-v0.9/capture.py
python experiments/primal-dual-v0.9/verify_reference.py
cargo fmt --manifest-path experiments/primal-dual-v0.9/Cargo.toml -- --check
cargo clippy --manifest-path experiments/primal-dual-v0.9/Cargo.toml --target-dir target/primal-reference-check --release -- -D warnings
```

The isolated target directory is `target/primal-reference-check`. Capture
checks hashes before and after the native run, rejects concurrent geometry
edits, and writes its provenance next to the raw exports. Verification rejects
sources changed after capture. The result records Python, NumPy, SciPy, Rust,
input hashes, and current source hashes. The observed environment is Python
3.13, NumPy 2.3.5, and SciPy 1.15.3. This experiment uses no GPU.
