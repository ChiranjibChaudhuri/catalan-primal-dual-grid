# Standalone MBD and aperture-3 hex extension

## Intent

Implement the triangular Mesh-Based DGGS (MBD) described by Wecker, Hall, and
Samavati (2024) in an isolated Rust crate. Keep this work independent of the
existing `terracube-geode` tree so the paper-faithful indexing and its tests can
be reviewed without legacy IDs or APIs influencing the design.

## Scope

The triangular core accepts a validated, closed, outward-oriented triangular
mesh on the unit sphere. It implements piecewise gnomonic projection; point to
base-face lookup through a conservative latitude/longitude candidate grid;
the paper's symmetric three-coordinate BIM, including the vertex sum
correction; spherical cell geometry; parent/children; edge neighbors; and
cross-face traversal through integer connectivity transforms. Exact shared-edge
tie-breaking is deterministic. A slow exhaustive locator is retained as a
correctness fallback and is not represented as constant-time.

The hex mode uses implicit dual aperture-3 topology over spherical triangular
meshes of valence five/six. It supplies analytic integer face/vertex indexing
and adjacency and a budgeted, explicitly materialized circumcentric dual.
Each realized level must pass spherical embedding and Delaunay validation.
Its IDs and metric contract are distinct from triangular BIM. Shared parents
are incidence relationships; polygon containment is noncongruent. See
`docs/HEX_A3.md` for the full construction and its limits.

## Correctness contract

- BIM uses `r = 2^w` and `floor((1 - coordinate) * r)` for each component.
- Valid index sums are `2r - 2` or `2r - 1`; an out-of-band sum is corrected
  with the paper's deterministic third-axis/second-axis rule.
- Components satisfy `0 <= index < r`. Base-edge floor values saturate to
  `r-1` before sum correction, completing the paper's boundary convention.
- Planar refinement and cell vertices follow the paper's 1-to-4 triangle
  lattice and piecewise gnomonic projection.
- Face selection on boundaries is deterministic and tested with shared-edge,
  shared-vertex, antimeridian, and pole cases.
- Mesh validation checks finite unit vertices, valid indices, nondegenerate
  outward faces, closed 2-manifold edges, connectedness, and Euler
  characteristic 2.
- Numerical claims are limited to what the implementation and independent
  tests establish. The paper's measured constant-time performance is not a
  worst-case complexity guarantee.

## Approaches considered

1. Change GEODE's existing cell IDs to paper BIM. Rejected because that would
   break compatibility and mix the 2020 analytical DT grid with 2024 MBD.
2. Add a standalone Rust crate with a paper-faithful triangle core and a
   separate, cited aperture-3 hex extension. Chosen because it isolates
   contracts and makes the triangle/hex distinction reviewable.
3. Treat the dual of each refined triangle mesh as a nested hex DGGS. Rejected
   because dual polygons are mostly hexagons but are not a nested aperture-3
   partition by construction.

## Hex extension decision

Use aperture 3 as requested; do not use aperture 7. A standard icosahedral
aperture-3 system has established indexing and twelve pentagons, so implementing
it alone is not novel. The 2024 paper suggests that MBD's point lookup could
transfer to hex meshes while leaving other operations open. The chosen
extension uses established dual refinement topology with a project-defined
spherical centroid placement and validated Voronoi geometry. This is an
extension beyond the algorithms specified in the MBD paper. See
`docs/HEX_A3.md` and `docs/LITERATURE_REVIEW.md`.

## Out of scope

Equal-area projection, WGS84 ellipsoidal geometry, adaptive mixed-resolution
patches, raster IO, OGC bindings, GPU kernels, and claims of global optimality.

## Primary sources

- Wecker, Hall, Samavati (2024), “Constructing Efficient Mesh-Based Global
  Grid Systems with Reduced Distortions,” DOI: 10.3390/ijgi13110373.
- Vince (2006), “Indexing the aperture 3 hexagonal discrete global grid,” DOI:
  10.1016/j.jvcir.2006.04.003.
- Mahdavi-Amiri, Harrison, Samavati (2014), “Hexagonal connectivity maps for
  Digital Earth,” DOI: 10.1080/17538947.2014.927597.
