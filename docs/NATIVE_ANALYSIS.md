# Native analysis capabilities, version 0.3

Version 0.3 adds cell-quality measurements, topological neighborhoods/paths and
complete finite-level numerical audits. It changes neither grid geometry nor
configuration IDs. All work remains native Rust in `catalan-dggs`.

The source/data archive for the preceding research implementation remains
`output/catalan_hex_research_v0.2.0.zip` (historical release archive, not included in this repository). Its geometry-source hashes describe
that archived version, not the expanded current working tree. New verification
and fixtures are kept in `experiments/native-capabilities-v0.3`.

## Cell metrics and area centroid

`NativeGrid::cell_metrics(zone)` and cached `GridQuery::cell_metrics(zone)`
return `CellMetrics`: area, perimeter, edge lengths, spherical compactness,
area/ideal ratio, area centroid, generator-to-centroid offset and, for hexes,
the minimum local strict Delaunay margin. These scalar queries use sparse
geometry and do not materialize a globe.

Perimeter, edge lengths and offsets are meters on the configured reference
sphere. In WGS84-authalic mode, these are **authalic-sphere distances**, not
geodesic lengths on the WGS84 ellipsoid. Areas use the existing sphere/authalic
area convention. Unrepresentable physical scaling returns an error rather
than a false zero-area metric.

The area centroid is the direction of the unit-sphere surface first moment:

```text
M = integral_polygon x dA
area_centroid = M / |M|
M = 1/2 sum_edges [theta / sin(theta) * (a cross b)].
```

It is the radial projection of the surface center of mass, not a geodesic
Fréchet mean. It also differs from the existing representative `center()` and
logical `centroid_child()` definitions; those functions are unchanged. The
geographic interface maps this centroid direction through the selected CRS.
The edge-integral mean-vector identity appears in Ju, Schaefer and Warren,
[Mean Value Coordinates for Closed Triangular Meshes](https://people.engr.tamu.edu/schaefer/research/meanvalue.pdf).

For small polygons, summing edge normals directly loses the O(edge²) moment
through cancellation of O(edge) terms. The implementation uses local offsets
about the existing interior reference c, telescopes the leading differences,
and reconstructs radial offsets using `c·(a-c)=-|a-c|²/2`. It evaluates
`theta/sin(theta)-1` from a stable sinc series for small angles. For large
polygons, bounded edge-normal terms avoid amplification near antipodal edges.
Scaled normalization handles moments whose squared norm underflows.

`SphericalPolygon::first_moment()` and `area_centroid()` are fallible. They
reject highly slender polygons with `A/L² <= sqrt(f64::EPSILON)` and any
computed moment whose normalized direction is outside the polygon. The
aspect guard is scale independent, so regular tiny cells remain supported.
It prevents known cancellation failures; it is an engineering guard, not a
formal error bound. A valid custom polygon can therefore have usable area and
perimeter while its first moment and native `cell_metrics()` return an error.

Compactness is `sqrt(A*(4*pi-A))/L` on the unit sphere. This is the raw
isoperimetric ratio with circle reference one; it does not include the
paper report's additional triangle-normalization factor. Numerical tests and
an independent 320-digit oracle cover ordinary, fine-level, tiny asymmetric
and long-edge fixtures. No universal f64 error bound is asserted.

## Graph disks, rings and shortest paths

- `grid_disk(origin, radius)` returns `ZoneDistance` rows ordered by
  `(distance, dense zone rank)`.
- `grid_ring(origin, radius)` returns exactly that hop-distance shell, in
  dense-rank order. Radius zero contains the origin. On a fully explored small
  graph, sufficiently large rings are empty.
- `grid_distance(a,b)` returns the minimum number of shared-edge hops.
- `shortest_path(a,b)` includes both endpoints and minimizes hop count;
  rank-ordered breadth-first search breaks ties deterministically.

Queries require the same level. They are independent of metric policy and
use integer adjacency, including across pentagons and base seams. They are
not shortest geodesic routes and do not accept a physical radius in meters.

`max_visits` bounds discovered vertices, including the origin and destination;
`max_zones` bounds the returned collection. A scalar distance or ring's
interior traversal is not subject to the output collection cap. Search can
still need many more visited vertices than the final path. Limits cause errors,
not partial successful results. Memory/work scale with the explored graph;
this is not a constant-time distance formula.

## Complete numerical level audit

`NativeGrid::validate_level(level)` returns `LevelValidation` after checking
every zone at the requested level:

- Valid convex minor-arc cell polygons, positive area and representative-point
  containment.
- Cell degrees, unique same-level neighbors and reciprocal adjacency.
- Online population area statistics with ideal area `4*pi/N` and compensated
  total-area summation.
- Exactly twelve pentagons for a hexagonal family.
- For hexes, the existing strict local Delaunay comparison on every boundary;
  enumerating all cells visits every finite-level primal face and edge.
- Unit-sphere area closure within the reported tolerance `4*pi*1e-9`.

The audit returns an error on the first failed cell/check. It never omits
failed zones from statistics or marks a partial audit as complete. Triangle
audits do not claim Delaunay, because triangular cells are not Voronoi duals.
Grouped apertures are audited at their actual physical refinement depth.

This is a complete numerical check of **one specified level**, not a formal
real-arithmetic certificate or a theorem for untested levels. The report states
which checks ran and includes the measured minimum Delaunay margin where
applicable. Existing sparse local checks remain distinct from this operation.

Preflight reserves a conservative work budget of `N*(max_neighbors+1)` against
`max_visits`, and requires `N<=max_sites` for the hex site cache. `max_zones`
does not limit this scalar report. The audit caches needed sites but does not
construct a complete `HexLevel`, refined face array or refined lookup table.

## CLI and executable example

```text
cargo run --release --bin mbd -- --family hex --base paper --refinements 1 --hex-geometry intrinsic validate 2
cargo run --release --bin mbd -- --family hex --base paper --refinements 1 --hex-geometry intrinsic metrics ZONE
cargo run --release --bin mbd -- --family hex --base paper --refinements 1 --hex-geometry intrinsic disk ZONE 3
cargo run --release --bin mbd -- --family hex --base paper --refinements 1 --hex-geometry intrinsic ring ZONE 3
cargo run --release --bin mbd -- --family hex --base paper --refinements 1 --hex-geometry intrinsic distance ZONE1 ZONE2
cargo run --release --bin mbd -- --family hex --base paper --refinements 1 --hex-geometry intrinsic path ZONE1 ZONE2
cargo run --release --example capability_snapshot
```

Obtain compatible zone IDs with the existing `zone` or `list` commands.
`metrics` accepts `--crs`; topology operations and `validate` do not. Exact
large counts in validation JSON remain decimal strings. All commands compute
their output before writing it, so failures emit no partial successful JSON.

The executable snapshot supplies Rust usage, actual metrics, complete-level
audits and a path example. Its independent oracle and source hashes are
documented in [the capability verification record](../experiments/native-capabilities-v0.3/README.md).
