# Analytical base and multi-aperture grids

## Scope and construction

The standalone crate implements the paper's triangular MBD operations and
native dual hexagon/pentagon grids with aperture 3, 4, 7 or 13. Powers of one
of those factors are available by grouping identical refinement steps (for
example 9, 16, 49 and 169). Other factors, including 19 and mixed products,
are not currently implemented. The CLI rejects unsupported apertures.

The optional base `pentakis_base(n, max_faces)` starts with 60 triangles of a
spherical pentakis dodecahedron and subdivides each with a frequency-`n`
triangular lattice. It has `60 n^2` oriented triangular faces, `30 n^2 + 2`
vertices and twelve degree-five vertices. The remaining vertices have degree
six. Shared edges use the same integer keys on adjacent faces. For unit
parent vertices `v_i`, barycentric coordinates `lambda_i`, and
`q = sum(lambda_i v_i)`, the mapped point is

```text
w_i = lambda_i exp(0.03 lambda_i - 0.54 (v_i dot q - q dot q))
p = normalize(sum(w_i v_i)).
```

This symmetric closed-form warp agrees on face seams; the numerical
coefficients were tuned for the chosen quality measures. It is not an exact
equal-area map and no global optimum is claimed. The constructor checks the
resulting closed manifold and performs an f64 strict local-edge Delaunay
check. It does not reproduce the paper's slice-and-dice pipeline. The Catalan
pentakis starting solid is useful here because it provides 60 symmetry-related
triangular faces and the desired twelve five-valent vertices, allowing a
fine and highly symmetric base before recursive indexing.

## Topology, geometry and hierarchy

For a base with `F` faces the dual level `w` has `F a^w` primal triangles
and `F a^w / 2 + 2` dual cells for aperture `a`. Exactly twelve cells are
pentagons and the rest hexagons for the validated constructions. Aperture 3
uses face-center sites, aperture 4 uses edge midpoint sites, and apertures 7
and 13 use cyclic weighted face sites. Sites are normalized weighted sums of
the previous-level unit vectors. Boundaries are spherical Voronoi edges.

The hierarchy describes logical relationships, not polygon containment.
New aperture-3 sites have three incident parents; aperture-4 edge sites have
two. Apertures 7 and 13 assign one logical parent to each new site. An old
site is retained as its own child. A degree-six cell has at most respectively
7, 7, 7 or 13 children; a degree-five cell has 6, 6, 6 or 11. For grouped
steps the API reports conservative parent/child bounds. Geometric subzones
are instead defined through positive-area polygon intersection.

All integer counts and indices are checked. Exact indexing and deterministic
topology do not make the spherical coordinates exact: geometry is `f64`.
Sparse and materialized point lookup use the same squared-chord distance tie
band `24 eps sqrt(d2) + 64 eps d2 + 64 eps^2`, choosing the lowest ID among
connected tied sites. Near a boundary the outcome is a numerical convention,
not an exact-real predicate. Sparse local checks do not certify global
Delaunay validity on an arbitrary input or at every possible level. Full
`materialize` checks the requested finite level, subject to its resource cap.

## Measured results

These are exhaustive finite-level measurements on the frequency-16 base;
CV is population standard deviation divided by mean area. Pentagons are
included in the dual statistics. Areas are spherical, on a unit sphere.

| Grid | Level | Cells | Area CV | Minimum / mean | Maximum / mean |
|---|---:|---:|---:|---:|---:|
| Triangular | 0 | 15,360 | 0.59559% | 0.98097 | 1.01201 |
| Triangular | 1 | 61,440 | 0.59568% | 0.98086 | 1.01219 |
| Triangular | 2 | 245,760 | 0.59583% | 0.98063 | 1.01224 |
| Hex aperture 3 | 1 | 23,042 | 0.62066% | 0.81759 | 1.01255 |
| Hex aperture 4 | 1 | 30,722 | 0.48001% | 0.93664 | 1.00906 |
| Hex aperture 7 | 1 | 53,762 | 0.60900% | 0.83442 | 1.01342 |
| Hex aperture 13 | 1 | 99,842 | 0.56955% | 0.85395 | 1.01361 |

The low minimum values include the twelve exceptional pentagons; CV alone
does not guarantee equal cells. At base frequency 16, the normalized
triangular compactness has measured minimum above 0.9335 and mean above
0.9385. These values are measurements of this construction, not proofs of a
uniform bound for all frequencies or levels, nor an identical comparison to
the paper's different base-generation procedure and experiments.

Exhaustive automated tests cover manifold connectivity, reciprocal neighbors,
degree and hierarchy across multiple levels; sparse versus full geometry and
lookup; base seams and compactness; overflow, limits and native/CLI operations.
An independent Qhull comparison of actual aperture-13 triangles exactly
matched the 43,940 faces on the icosahedral level 3 and 199,680 faces on the
frequency-16 analytical level 1. Review also sampled high levels through the
maximum valid index and checked composite aperture 169. Those checks are
finite empirical evidence, not a proof at all resolutions.

## Usage

```text
cargo run --release --bin mbd -- --family hex --base analytic --frequency 16 --aperture 13 info
cargo run --release --bin mbd -- --family hex --base analytic --frequency 16 --aperture 7 zone 43.65,-79.38 4
cargo test --all-targets
cargo run --release --example aperture_quality
```

`NativeGrid::analytical(Family::Hexagon13, frequency, surface, limits,
max_faces)` provides the same base to Rust callers. For grouped refinements
use `Family::HexPower { aperture: Aperture::Thirteen, steps: 2 }`. Frequencies,
materializations, sparse queries and requested output are all resource
limited. The earlier PDF report is a historical snapshot; it predates this
base and these additional apertures.
