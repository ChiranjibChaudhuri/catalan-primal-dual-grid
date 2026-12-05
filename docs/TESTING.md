# Validation record

Current capability release: **version 0.5.0, 2026-10-30**. Native and actual
CUDA verification passed 155 routine Rust tests, one doctest, one release
stress test and 22 Python tests, plus formatting and strict Clippy. See the
[GPU verification record](../experiments/gpu-convolution-v0.5/README.md) and
[work ledger](PROGRESS_0_5.md). Eight inference benchmarks and one larger
first-order gradient diagnostic include independent numerical checks.

Historical **version 0.4.0, 2026-10-29** comparison,
tests, captured CLI workflows and independent-review probes are documented in
the [DGGAL-context verification record](../experiments/dggal-parity-v0.4/README.md)
and [work ledger](PROGRESS_0_4.md). Version-0.3 numerical evidence remains in
the [historical capability record](../experiments/native-capabilities-v0.3/README.md).
The sections below preserve the earlier 2026-10-27 validation record.

Date: 2026-10-27. Tests run in this standalone crate on Windows x64.
Compiler/tool versions and command output are preserved in
[`validation/checks.txt`](validation/checks.txt). Machine-readable results:
[`checks.json`](validation/checks.json), [`mutations.json`](validation/mutations.json).

Final result: **38 unique tests passed** (36 routine, one stress, one doctest);
formatting and strict Clippy passed. **13/13 selected mutations were detected**,
followed by a passing suite on restored source. The stress test is omitted by
the default debug invocation and explicitly included in the release invocation.

## Verification layers

| Contract | Evidence |
| --- | --- |
| BIM geometry | 87,381 independently midpoint-refined triangles across levels 0–8; vertex sets, winding, uniqueness, exact valid-band counts |
| Boundary encoding | 44,466 lattice points across levels 0–8, including all base edges and corners; selected geometry must contain the input |
| Exact rational indexing | 31,000 dyadic comparisons across levels 0–30; generated u64 denominators checked by exact u128 containment inequalities |
| Triangle hierarchy | Integer parent/child reciprocity, unique children, independent midpoint geometry, spherical area additivity and positive tiny-cell areas through level 30 |
| Mesh validity | Tetrahedron, octahedron, icosahedron, malformed/open/inward/disconnected meshes, unused vertices, bad indices, nonunit/nonfinite directions |
| Projection | Barycentric and radial reconstruction; front-side horizon approach down to a 1e-12 normal component; invalid faces, extreme finite magnitudes and huge off-plane input rejection |
| Face hash | Compared with exhaustive membership over sphere samples, vertices, edge points, poles, longitude wrap, bucket boundaries, rotated and anisotropically deformed meshes; no fallback allowed by these tests |
| Small-face precision | An embedded 26-face mesh with a roughly 1e-7-radian tiny triangle, bucket-boundary ties, pole/seam rotations, and arbitrary rigid rotation |
| Triangle neighbors | 10,912 global cells across three polyhedra and levels 0–4; independent quantized shared-edge geometry plus reciprocal IDs |
| Rotation | 25,000 point encodings checked under a rigid rotation at five resolutions |
| Hex topology | All cells through level 6 checked for twelve pentagons, correct degrees, duplicate-free neighbors and shared hierarchy reciprocity |
| Hex edge frames | Independent edge-incidence map through level 5; generated integer edge-frame checks through level 30 |
| Hex geometry | Voronoi polygons through level 5: total area 4pi, shared sides twice, center round trips and exhaustive nearest-generator oracle |
| Hex ties | Polygon corners and edge midpoints compared to all-generator distance maxima with the documented fixed tolerance |
| Invalid hex metric | A deformed, embedded base independently shown to violate an empty-circumcircle test is rejected |
| Larger realization | 65,612 cells / 131,220 triangles: every center round trip, total area, 30,000 MBD encodings on the large base and checked high-resolution counts |
| User example | README code compiled and executed as a Rust doctest; release example executable run |

The three proptest properties each run 1,024 generated cases per suite run,
with shrinking and regression persistence enabled. Random seeds differ
between runs; failing seeds/cases are reported by proptest. Fixed deterministic
fixtures and samples remain reproducible independently of these generated cases.

## Mutation sensitivity

Thirteen deliberately selected faults are checked by `scripts/mutation_check.py`:
floor changed to ceiling; removed base row saturation; acceptance of row r;
reversed winding; wrong child offset; incorrect cross-face coordinate frame;
removed longitude wrap; wrong A3 reciprocal edge frame; disabled Delaunay guard;
unstable cap angle; unstable tiny-edge normal; disabled scaled plane guard;
and omission of the next-level domain check. All thirteen must cause a test
assertion failure. A compiler failure does not count.
Source restoration and a subsequent green suite are also required. This is
targeted sensitivity testing, not an exhaustive mutation-coverage percentage.

The first harness trial targeted the rational saturation while running a
float-only test, and targeted only canonical polyhedra for longitude wrapping.
Those two harness cases were corrected to exercise the mutated float path and
the existing rotated-mesh test. The final report records the corrected checks.

## Bugs exposed and corrected

- Boundary floors previously admitted row r, producing out-of-face geometry.
- Aligned triangle vertices originally had reversed winding.
- Large-base, high-resolution hex counts could wrap in release builds.
- Floating-point child construction was replaced by exact integer offsets.
- A small cap computed with acos(dot) could omit a required hash candidate.
- A rotated tiny edge's direct cross product could reject its own vertex.
- Huge finite off-plane inputs could bypass an overflowed tolerance check.
- Hex children could be returned for a next level whose global ID domain overflows.

## What the evidence establishes

Tests validate the specified finite-resolution operations, fixtures, error
handling and the distinction between exact topology and f64 geometry. They
do not prove universal optimality, exact real arithmetic, equal spherical
cell areas, ellipsoidal correctness, or novelty. The triangle paper's measured
performance is not transferred to this implementation by citation. Hex metric
realization is explicit and budgeted; its integer topology remains implicit.
See `MATHEMATICS.md` for algebraic derivations and numerical assumptions.

The independent review and its dispositions are recorded in `REVIEW.md` and
`PROGRESS.md`. The final suite comprises 36 regular integration/property test
functions, one larger stress test, and one executable documentation test.
