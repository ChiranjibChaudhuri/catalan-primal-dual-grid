# Native analytical MBD API and command line

This crate supplies native Rust operations for triangular MBD and the
aperture-3/4/7/13 hex/pentagon extensions and powers of each aperture. It has
no DGGAL dependency or runtime. The new analytical base, exact support scope,
hierarchy and measured quality are documented in
[ANALYTIC_MULTIPLE_APERTURES.md](ANALYTIC_MULTIPLE_APERTURES.md).
Only this standalone directory is changed. The comparison baseline is
[DGGAL_CAPABILITY_AUDIT.md](DGGAL_CAPABILITY_AUDIT.md); its original tables
describe the state before this addition.
The current [version-0.4 comparison](DGGAL_PARITY_0_4.md) maps all 58 reference
methods and documents numeric IDs, reciprocal neighbor slots, CRS extents,
tensor data slices and machine-readable capability discovery.

## Run

From `catalan-dggs`:

For the version-0.2 hexagonal research metric, add `--hex-geometry intrinsic`
or call `.with_hex_geometry(HexGeometry::Intrinsic)`. Explicit legacy bases
and custom meshes (`--base icosahedron|paper|analytic`, `--mesh`,
`NativeGrid::new`) keep `interpolating` as their default for reproducibility;
the default Catalan grid uses `slice-dice`. Metric policy is part of grid
identity.
See [intrinsic hex theory and validation](HEX_INTRINSIC.md).

```text
cargo run --release --bin mbd -- --help
cargo run --release --bin mbd -- info
cargo run --release --bin mbd -- --family hex zone 43.65,-79.38 8
cargo run --release --bin mbd -- --family hex --base analytic --frequency 16 --aperture 7 info
cargo run --release --bin mbd -- --base paper --refinements 4 info
cargo run --release --bin mbd -- --family hex --base paper --refinements 4 --aperture 3 info
cargo run --release --bin mbd -- --family hex grid 8 --bbox 43.5,-79.6,43.9,-79.1 -o toronto.geojson
cargo run --release --bin mbd -- list 0
cargo run --release --bin mbd -- level --pixels 1920,1080 --bbox 40,-85,50,-70
```

The original command set comprises `info`, `zone`, `level`, `grid`, `geom`, `list`,
`rel`, `sub`, `index`, `compact`, `decompact`, `togeo`, `metrics`, `disk`,
`ring`, `distance`, `path`, `validate`, `capabilities`, `numeric-id`, `neighbors`,
`extent`, `encode-data`, and `stencil`. The six version-0.3 additions are
specified in [native analysis](NATIVE_ANALYSIS.md). Use returned text
IDs as zone arguments. `sub --depth D --count` returns a count without
creating a triangle list. `sub ID INDEX --depth D` and `index PARENT CHILD`
are inverse operations. Counts and indices are decimal JSON strings so a
JavaScript consumer cannot silently round large exact integers.
Version 0.5 adds integer-only whole-level/patch `stencil` export for the
optional [tinygrad GPU convolution package](../gpu/README.md), with complete
one-hop halos and explicit pentagon degrees. See [GPU contracts](GPU_HEX_CONVOLUTION.md).

The development branch also exposes logical `hierarchy-stencil` and physical
`geometric-stencil` exports. Physical rows retain every resolved polygon
intersection, full cell areas and central/cyclic ordering; they are not
restricted to logical parents. See [geometric hierarchy](GEOMETRIC_HIERARCHY.md).

Options select family, ordered custom mesh JSON, surface, CRS, level/depth,
bbox, centroids, compaction, boundary segments, output path, display scale,
and resource limits. Invalid or inapplicable options fail. A custom mesh is
`{"vertices":[[x,y,z],...],"faces":[[i,j,k],...]}` and must satisfy the existing
unit-sphere mesh validator; hex bases additionally require valence five/six.
Computations finish before writing command output. Failures exit with code 2
and an error on stderr.

## Rust use

```rust
use catalan_dggs::{native::{NativeGrid, Family}, geographic::Crs};
let grid = NativeGrid::icosahedral(Family::Hexagon)?;
let zone = grid.zone_from_crs(12, Crs::Crs84, [-79.38, 43.65])?;
let polygon = grid.polygon(zone)?;
let area_square_meters = grid.area(zone)?;
let id = grid.text_id(zone)?;
assert_eq!(grid.parse_id(&id)?, zone);
let mut query = grid.query(); // Reuses sparse metric dependencies.
let center = query.center(zone)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`NativeGrid::new(mesh, family, surface, limits)` selects the same operations
for an explicit configuration. `Zone` is a checked triangle/hex enum. The
original `BimCell`, `Mbd`, `HexCell`, `HexA3`, and `HexLevel` APIs remain available.
`NativeGrid::paper` selects the paper-reference triangular grid and its
intersection-based hash; `NativeGrid::paper_with_family` supports the
separately developed hexagonal duals. See [paper reproduction](PAPER_REPRODUCTION.md).

## Regions, bulk queries, geodesics and module commands

These were added after the capability map below was frozen; the `capabilities`
document is unchanged.

### Region covering (`native::region`, hexagonal families)

| Call | Command | Result |
|---|---|---|
| `NativeGrid::cover_region(level, &SphericalRegion, CoverMode)` | `mbd cover FILE [L]` | cells of a polygon with holes, sorted by numeric ID |
| `NativeGrid::trace_arc` / `trace_path` | `mbd trace FILE [L]` | cells along a great-circle path, in path order |
| `NativeGrid::cover_cap(level, centre, radius_m, CoverMode)` | `mbd buffer c1,c2 RADIUS_M [L]` | cells of a disk of metric radius |

- **Modes.** `Center`: the cell centre is in the region. `Intersects`: the
  cell shares a point with the closed region. `Within`: the whole cell is
  inside. A cell that only touches the boundary at one point may fall either
  way.
- **Edges.** Ring and path edges are minor great-circle arcs.
  `EdgeKind::LonLat` (`--edges lonlat`) first densifies each edge along the
  straight line in longitude–latitude, using longitudes as given, so a
  difference above 180° goes the long way as in planar GIS.
- **Interior.** `RingOrientation::SmallerSide` (default) takes the side of
  the exterior ring with area at most 2π, whatever its winding.
  `RightHand` follows RFC 7946 and permits regions larger than a hemisphere.
  Self-intersecting rings are filled by the even–odd rule; they are not
  rejected.
- **Cost and limits.** Work is proportional to the boundary cells plus the
  result, not to the size of the level. A result larger than
  `Limits::max_zones` returns `ResourceLimit`. Triangle-family grids return a
  `Parameter` error.
- **Method.** Every cell is a convex spherical Voronoi cell, and two
  neighbours meet on the great circle equidistant from their centres. A path
  is traced exactly with point lookups at those crossing points; a polygon is
  its traced boundary plus a flood fill of the interior.

### Bulk queries (`native::bulk`)

`points_to_zones_bulk`, `centers_bulk`, `areas_bulk` and `polygons_bulk`
split a batch over threads (`std::thread::scope`, one query cache per
worker). Output order is input order and every value, and the error returned
for bad input, is bit-identical to a serial loop. `Threads::Auto` uses the
process default (`set_default_threads`, else `CATALAN_NUM_THREADS`, else the
number of cores), capped at one thread per 2,048 items. The C ABI bulk
exports use `Threads::Auto`; `catalan_set_num_threads` changes the default.

### Geodesics (`geodesic`)

`Ellipsoid::WGS84.inverse(lat1, lon1, lat2, lon2)` returns distance and both
azimuths; `direct(lat1, lon1, azimuth1, distance_m)` returns the end point.
Angles are degrees, latitudes geodetic, azimuths clockwise from north in
(−180, 180]. The method is Karney (2013) with series to order 6; against the
GeographicLib reference the largest distance error on the committed test
vectors is about 1e-8 m. `NativeGrid::geodesic_between(a, b)` applies it to
two cell centres and requires the WGS84 authalic surface. `mbd geodesic A B`
takes two zone IDs or two coordinates and also prints the authalic-sphere
distance for comparison.

### Commands for the data, physics and orbital modules

| Command | What it does |
|---|---|
| `codec-encode FILE -o OUT --level L --coarse-level C --tolerance T` | writes a conservative wavelet shard of a level field; prints statistics |
| `codec-decode FILE --level L --coarse-level C` | shard back to a JSON value array |
| `remap-latlon FILE [L] --nlon N --nlat M` | conservative remap of a latitude–longitude field to level L (`--second-order`, `--adjoint`) |
| `remap-weights [L] --nlon N --nlat M` | the `catalan-cross-dggs-remap-v1` weights document |
| `st-encode ZONE T`, `st-decode KEY` | 128-bit space–time keys |
| `dec-complex [L]` | the `catalan-dec-complex-v1` exterior-calculus document |
| `amr-mesh --coarse-level C --level F --cap ...` | the `catalan-amr-finite-volume-v1` adaptive mesh document |
| `swath [L] --sma-km --inc-deg --half-swath-deg --t1` | space–time key intervals swept by a satellite swath |

Field files are JSON arrays with one value per cell in numeric-ID order.
`remap-latlon --latitude geodetic` (the default) treats rows as equal steps of
geodetic latitude, as ordinary geographic grids are; `--latitude authalic`
selects equal steps of authalic latitude, which is what
`SphericalCellMesh::regular_lon_lat` and the older C exports use. The mesh,
key and swath commands support the default aperture-4 Catalan grid with
`slice-dice` or `smooth-catalan` geometry. `swath` measures Earth rotation
from `t = 0` for every orbit.

## Capability map

| Capability group from the comparison | Native operations |
|---|---|
| Counts, refinement and topology limits | `count_zones`, `max_level`, `refinement_ratio`, `max_parents`, `max_neighbors`, `max_children`, `edge_count`, `Zone::level` |
| Stable grid and zone identity | `configuration_id`, `dggrs_uri`, `text_id`, `parse_id`, `zone_rank`, `zone_at_rank` |
| Point lookup and centers | `query().point_to_zone`, `zone_from_crs`, `center`, `zone_center_crs` |
| Corners, refined boundaries and extents | `polygon`, `zone_vertices_crs`, `refined_vertices_crs`, `extent` |
| Physical areas | `area`, `reference_area` |
| Area centroid and quality | `cell_metrics`, polygon `area_centroid`, `perimeter`, `first_moment` |
| Graph neighborhoods and routes | `grid_disk`, `grid_ring`, `grid_distance`, `shortest_path` |
| Complete finite-level audit | `validate_level` |
| Neighbors and immediate hierarchy | `neighbors`, `parents`, `primary_parent`, `children`, `centroid_child`, `centroid_parent`, `is_centroid_child` |
| Ordered geometric subzones | `count_subzones`, `subzones`, `first_subzone`, `subzone_at_index`, `subzone_index`, `subzone_centers_crs` |
| Regional and whole-level listing | `list_zones` |
| Hierarchical relationships | `is_ancestor_of`, `is_descendant_of`, `are_siblings`, `is_immediate_parent_of`, `is_immediate_child_of` |
| Adjacency and geometric relationships | `are_neighbors`, `zone_has_subzone`, `zones_overlap`, `contains_zone`, `is_contained_in` |
| Set operations | `compact`, `decompact`, `CompactedSet` |
| Depth and display scale utilities | `depth_64k`, `max_collection_depth`, `max_index_depth`, `level_from_area`, `meters_from_level`, `level_from_meters`, `scale_from_level`, `level_from_scale`, `level_from_pixels` |
| Interchange | `geojson_feature`, `geojson_collection`, `encode_dggs_json`, `decode_dggs_json` |

CRS-specific entries in the reference map to a single native method accepting
`Crs`; approximate extent requests can use the same conservative `extent`.
Functional coverage does not imply identical identifiers, algorithms,
performance, embedding, or coordinate systems to DGGAL.

## Mathematical conventions

The default native surface is **WGS84 authalic**. Geodetic latitude maps to
authalic latitude before unit-sphere indexing. The inverse maps boundaries
and centers back to geographic coordinates. Area is the spherical steradian
area times the squared WGS84 authalic radius, 6371007.180918474 m. These pulled
back boundaries are curves on the ellipsoid, not ellipsoidal geodesics.
`Surface::Sphere { radius }` instead uses geographic latitude directly.
The older core APIs continue to operate on unit directions and steradians.

EPSG:4326 arrays are latitude, longitude; CRS84 arrays are longitude, latitude.
All angles are degrees at the geographic interface. Bounds are
`south,west,north,east`; west greater than east crosses the antimeridian.
Physical pixel size defaults to 0.28 mm. Reference area is total surface area
divided by the level count; reference meters are its square root. This is
neither an individual cell area nor a hexagon diameter. Level selection picks
the first level whose reference area is no greater than the requested area,
with floating-point round-trip tolerance, and saturates at the domain end.
Pixel selection uses latitude span and longitude span scaled by cosine of
the midpoint latitude on the configured reference sphere.

Centers are existing grid representative points: normalized planar triangle
centroids and persistent dual sites. They are not spherical area centroids.
Primary parent is the lowest canonical parent. A centroid child is the
central triangle or retained dual site. `centroid_parent` is defined exactly
by this relation; it differs from DGGAL I3H's specialized naming convention.

Triangle subzones are exact nested children, ordered by depth-first child
digits 0..3. Hex subzones are target-level polygons with **positive-area
intersection** with the coarse polygon, ordered by persistent vertex ID.
Shared-parent ancestry remains a separate integer graph relation. Strict
overlap/containment methods compare different levels; equality is separate.
Siblings are distinct same-level zones sharing an immediate parent.

## Accuracy, complexity and limits

Integer topology and rational BIM encoding retain their exact contracts.
Native dense ranks/counts use u128, preserving triangle levels through 30
without forcing them into u64. Text IDs have the form
`mbd1.<SHA256 configuration>.<t|h|h4|h7|h13|hp>.<level>.<dense rank>`. Identity includes
ordered mesh vertices/faces, family, surface mode/radius, and algorithm/format
version. Reordering the mesh intentionally changes the configuration ID.
Parsing is canonical and rejects a different configuration.

Sparse dual metrics evaluate only recursively needed sites. `HexQuery` reports
`evaluated_sites`; it does not allocate a requested full refinement level.
Stable tangent-frame circumcenters and squared-chord distance comparisons
avoid the old fixed dot-score tolerance at fine levels. Deterministic ties
use a fixed distance peak and floating-point-scaled band. Local stars are
checked for strict Delaunay convexity. **A global Voronoi interpretation and
nearest-site walk guarantee require the whole requested embedding to be
Delaunay.** Local checks are not a certificate for an arbitrary custom mesh.
The full `HexA3::materialize` reference remains available for exhaustive
level validation. Finite tests do not prove every possible level/mesh.

Spherical polygons and coordinate conversions use f64. Positive-area overlap
uses a relative floating-point threshold to exclude numerical boundary
slivers; infinitesimal contact classifications are not exact real predicates.
The original report's exactness statements apply to integer/rational parts,
not infinite-precision physical coordinates.

Triangle indexed subzone retrieval is O(depth) and counts are direct integer
powers. Hex count/index/retrieval enumerate the local geometric result, then
sort by persistent ID. Regional listing follows connected intersecting cells
using adjacency, starting inside the requested region. It avoids a whole-globe
scan but is proportional to the returned region and its frontier. Sparse
dependency evaluation and topology add their own resolution-dependent costs;
no constant-time or global optimality claim is made.

Default limits are 100,000 result zones, 1,000,000 visits/output samples, and
200,000 cached sparse sites. Full-level listing checks its count first.
Queries exceeding limits return errors, not partial successful collections.
Scalar retained-center relationships are calculated directly and do not
enumerate child collections. Lookup construction additionally caps the table
at four million buckets and sixteen million candidate references, including
its broad phase. `FaceLocator` exposes constructors with an explicit candidate
budget when a different preprocessing limit is required. Native base
constructors validate configuration and known lookup dimensions before
allocating the base.
`max_collection_depth` is a refinement-ratio estimate, not a guarantee that a
hex result fits: noncongruent boundary cells and other budgets can reduce it.
Geometry can reject invalid embeddings independently of integer index range.

## Compaction and data

`CompactedSet` records an expansion level. Compaction only substitutes a
coarser zone whose entire target-level subzone set is included in the input
expansion. Decompaction unions and deduplicates those sets. Expanding at the
recorded level preserves the original discrete set exactly. It does not
assert equal polygon unions across noncongruent hex levels. Candidate search
is deterministic and budgeted; there is no minimum-cardinality guarantee.

GeoJSON always follows CRS84 longitude/latitude and closes counterclockwise
exterior rings. Boundaries are sampled with a specified number of segments
per spherical edge. Geographic polylines are an approximation of curved
boundaries. Longitude clipping splits at the antimeridian, with explicit polar
closure and incoming/outgoing pole longitudes. Geographic bounds use actual
great-circle arc extrema rather than corners alone.

Cells enclosing a pole close along the antimeridian as one polygon, avoiding
artificial internal cuts. Edges passing through a pole retain that crossing
even with odd segment counts. Clipping reuses existing seam vertices exactly
to avoid rounding-induced boundary spikes.

Optional independent GIS regression audit (Shapely and GeographicLib required):

```sh
cargo build --release
python scripts/validate_native_geojson.py --matrix --max-level 2 --segments 1 3 16 31 --output docs/validation/native_geojson_matrix.json
```

This covers the default Catalan grid, triangles, legacy apertures 3/4/7/13
with both hex geometry policies, and sphere/authalic surfaces. It checks
individual validity, ring orientation, geodesic area closure, and global
planar gaps/overlaps. Coverage overlay alone uses a 1e-12-degree precision
grid to avoid GEOS floating-overlay artifacts; validity and geodesic areas
use the original exported coordinates. Shapely 2 or newer is required.
This is a bounded export audit, not an exhaustive
certification of all resolutions or custom base meshes.

DGGS-JSON supports scalar per-zone data for this grid's URI and ordering.
Encoding writes `dggrs`, `zoneId`, `depths`, `nativeOrder`, and per-property
`depth/shape/data` entries. Decoding validates configuration, selected depth,
shape, value counts, and ordering before constructing GeoJSON properties.
Scalar encoding and selected scalar decoding also bound the total number of
values across all properties by `max_visits`, independently of the geographic
sample budget. Unselected depth entries do not consume the selected-value budget.
Version 0.4 adds the explicit native tensor profile through
`encode_dggs_json_tensor` and `decode_dggs_json_slice`; `togeo --slice` requires
one named index for every dimension. The scalar decoder retains its old
contract and rejects dimensions. Quantized vector JSON-FG and UBJSON remain
unsupported and must not be inferred from the data workflow. There is no OGC
conformance or DGGAL binary/ID compatibility claim.

## Validation record

The native test modules are `hex_metric`, `geographic`, `native`,
`native_queries`, and `native_cli`. They supplement the original core suite.
The execution record and any independent review findings are in
[NATIVE_PROGRESS.md](NATIVE_PROGRESS.md). Earlier technical reports are not
included in this repository.
