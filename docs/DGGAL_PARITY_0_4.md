# DGGAL capabilities in the Catalan DGGS context

Comparison date: 2026-10-29. Implementation: `catalan-dggs` 0.4.0.

All **58 public DGGRS operations** in the pinned reference have corresponding
native operations for this grid. All **12 reference CLI workflows** have
native counterparts. The method map below records the differences; this is
functional coverage, not identical semantics, performance, identifiers,
projection choices, language bindings or OGC conformance.

## Reference and scope

The current DGGAL main revision was verified through the GitHub API as
[`be5f31415e938c3fb76f7f73bf5972ae79189b88`](https://github.com/ecere/dggal/tree/be5f31415e938c3fb76f7f73bf5972ae79189b88),
committed 2026-10-26. The inventory comes from
[`src/dggrs.ec`](https://github.com/ecere/dggal/blob/be5f31415e938c3fb76f7f73bf5972ae79189b88/src/dggrs.ec);
the optional private GeographicLib helper is excluded. The command baseline is
the pinned [README](https://github.com/ecere/dggal/blob/be5f31415e938c3fb76f7f73bf5972ae79189b88/README.md).
The method names were checked against the source independently of the old audit.

The implementation stays native Rust. It covers the paper-derived triangular
grid and its aperture-3/4/7/13 hexagonal extensions and supported powers. It
does not add DGGAL's other grids or substitute equal-area projection cells
for the analytical Catalan-derived geometry. Existing fingerprints, text IDs,
scalar data URIs, geometry policies and defaults are unchanged.

## Capability comparison

| Capability | DGGAL reference | Native implementation here |
|---|---|---|
| Lookup, geometry, hierarchy, relationships, subzones | Common DGGRS interface | Existing checked facade, now fully mapped below |
| Numeric global zone ID | Grid-specific uint64 zone representation | New configuration-scoped u128 ordinal and checked u64 conversion |
| Neighbor metadata | Grid-specific neighbor type output | New local topology slot and reciprocal slot |
| Geographic extents | WGS84/CRS, approximate variant | New CRS-axis wrapper and conservative approximate alias |
| Scale/depth/region/set utilities | Common utilities and CLI | Native reference-size conventions and budgeted collections |
| Data interchange | DGGS-JSON structures, including dimension metadata | Scalar profile plus new explicit native tensor encoding and slice decoding |
| Coordinate systems | Geographic plus grid-specific projected nets | EPSG:4326 and CRS84; foreign grid nets do not describe this mesh |
| Geometry/area properties | Different DGGRSs, including equal-area projections | Paper-derived analytical mesh and measured hex geometry; not exactly equal-area |
| Runtime/language ecosystem | DGGAL runtime and bindings | Native Rust library and CLI, no DGGAL runtime dependency |
| Analysis additions | Outside the 58-method comparison | Surface centroids, quality metrics, graph neighborhoods/routes, complete numerical level audits |

The reference's [DGGS-JSON data classes](https://github.com/ecere/dggal/blob/be5f31415e938c3fb76f7f73bf5972ae79189b88/src/dggsJSON/dggsJSON.ec)
include dimension/shape metadata. Its pinned
[`togeo` command](https://github.com/ecere/dggal/blob/be5f31415e938c3fb76f7f73bf5972ae79189b88/commands/togeo.ec)
uses the JSON reader and scalar array indexing. The README describes
JSON-FG/UBJSON conversion as eventual support; an advertised command label is
not evidence of a complete decoder. We explicitly report both formats as
unsupported here. The native tensor profile is an added checked workflow,
not a claim to decode every foreign multidimensional DGGS-JSON payload.

## New native interfaces

### Numeric IDs

`numeric_id(zone)` uses `level-prefix-dense-v1`:

```text
ordinal(zone) = sum(count_zones(k), k < zone.level) + zone_rank(zone).
```

Successive level populations form disjoint contiguous integer intervals, so
subtracting populations in `zone_from_numeric_id` gives a unique level and
rank. Checked arithmetic rejects overflow and out-of-domain values.
`numeric_id_u64` and `zone_from_numeric_id_u64` expose the representable subset;
`max_u64_level` reports the last **entire** level that fits. For an icosahedral
triangle grid that is level 29, although part of level 30 also fits. u128
retains the full existing typed domain. No integer value is a null sentinel.

An ordinal is meaningful only with its grid configuration, just as local
zone numbers cannot identify an arbitrary grid. CLI output includes that
configuration and serializes integers as decimal strings. These values are
not DGGAL's packed zone IDs. Existing text IDs remain canonical and unchanged.

### Reciprocal neighbor slots and extents

`neighbor_relations(zone)` returns `NeighborRelation {zone,slot,reverse_slot}`.
Each slot indexes the existing stable integer neighbor list; the reverse slot
indexes the reciprocal relation. No metric evaluation or level materialization
is needed, including at pentagons and supported maximum levels. Slots are
neither compass directions nor indices into a spherical polygon boundary.

`extent_crs(zone,crs)` returns `CrsExtent {crs,lower,upper,wraps_antimeridian}`.
Coordinates are degrees in the CRS's axis order. For wrapped bounds the
longitude in lower is greater than the longitude in upper; these are wrapped
interval endpoints, not componentwise minima and maxima. The existing bounds
include great-circle extrema and poles. `extent_approximate` uses those same
conservative bounds. No new approximation is introduced.

### Multidimensional data and slices

`DataDimension {name,coordinates}` and `encode_dggs_json_tensor` encode flat
scalar arrays. Every property uses every declared dimension. The document
contains standard-shaped `dimensions` and `shape` metadata, `nativeOrder` for
spatial order, and an explicit tensor layout marker:
`subzone-major-dimensions-last-fastest-v1`.

For axis sizes n0,...,nk and indices i0,...,ik:

```text
offset(z,i) = z * product(nj) + sum(ij * product(nh, h>j)).
```

Dimension order is the order of the dimensions array; alphabetic ordering of
JSON object keys has no effect. For dimensions time=2 and band=3, each subzone
stores `[t0b0,t0b1,t0b2,t1b0,t1b1,t1b2]`. Data can contain native scalar values
or nulls; arrays/objects as individual property values are rejected.

`decode_dggs_json_slice` requires an explicit index for every dimension,
including singleton axes. It validates layout, dimensions, shape, selected
depth and every selected property's complete input before generating GeoJSON.
It accepts explicit coordinates or regular-grid metadata with firstCoordinate
and resolution. Regular string coordinates/durations remain metadata; the
decoder does not invent date arithmetic. Output retains the selected indices
and dimension grids under `mbd.slice`.
Regular-grid metadata is checked for required structure and index sizes,
not for physical-coordinate validity. String resolutions remain opaque;
the decoder does not certify durations, units, spacing or axis monotonicity.

The decoder requires the native tensor-order marker for nonempty dimensions
and does not guess another producer's memory layout. The scalar decoder keeps
its previous behavior and rejects multidimensional input. Different per-property
axis subsets, vector JSON-FG and UBJSON are outside this data profile.

Products use checked arithmetic; at most 16 dimensions are accepted.
`max_zones` bounds the subzone set. The per-property logical element count
and total property input elements plus explicit dimension coordinates must
fit `max_visits`. Geographic output has its existing sample budget as well.
Limits return errors, never partial successful data. Parsing a caller-supplied
JSON value/file still requires memory for that input; this is not a streaming
decoder or a hard process-memory cap.

## Commands

The existing reference workflows remain: `info`, `zone`, `level`, `grid`,
`geom`, `list`, `rel`, `sub`, `index`, `compact`, `decompact`, `togeo`.
Scale, CRS, ordering, hierarchy and compaction qualifications remain in
[NATIVE_API.md](NATIVE_API.md). The six version-0.3 analysis commands also remain.
Version 0.4 adds five commands and a slicing option:

```text
mbd capabilities
mbd numeric-id ZONE_ID
mbd numeric-id 27
mbd neighbors ZONE_ID
mbd extent ZONE_ID --crs OGC:CRS84
mbd encode-data PARENT_ID input.json --depth 1 -o data.json
mbd togeo data.json --slice time=1,band=0 --centroids
mbd togeo data.json --slice '[["forecast,time",1],["lead=hours",0]]' --centroids
```

Use the same grid-selection flags for every operation on an ID. For example,
`--family hex --base paper --refinements 1 --hex-geometry intrinsic` selects
the intrinsic aperture-3 grid. Default CLI configuration remains icosahedral
triangle with WGS84 authalic mapping.

`encode-data` input has `{ "dimensions": [{"name":"time",
"coordinates":[0,1]}], "values": {"signal":[...]} }`. The values length is
the actual ordered subzone count times the dimension-size product. Omit
dimensions or use an empty array for scalar data. Commands compute their
output before writing it; an invalid slice cannot overwrite an output file.
The JSON pair-array slice form supports arbitrary dimension names and rejects
duplicate names just like the shorthand form.

`capabilities()`/`mbd capabilities` return the method map, configured limits,
supported CRSs/data profiles and explicit limitations. This supports client
discovery without relying on an informal claim of complete equivalence.

## Verification and provenance

`native_interop`, `native_tensor` and `parity_cli` contain the added tests.
Their missing-feature runs failed before implementation. An additional review
regression covers delimiter-containing axis names in the CLI.
They exercise ordinal boundary bijections/full-domain samples/u64 truncation
rejection, reciprocal slots through maximum levels, geographic seam/polar
bounds, tensor ordering and selections, malformed shapes, checked overflow,
aggregate budgets and actual CLI file round trips.

Fresh complete checks and independent review are recorded in
[PROGRESS_0_4.md](PROGRESS_0_4.md) and `docs/validation/native_0_4_*.txt`.
Current source/evidence packaging is in
[experiments/dggal-parity-v0.4](../experiments/dggal-parity-v0.4/README.md).
The earlier source/data archives are frozen separately; their source hashes
describe those archived versions, not this expanded working tree. No new
DGGAL performance or equal-area result is asserted.

## Complete method map

The machine-readable source for this table is
[dggal-method-map.json](dggal-method-map.json), also embedded in capability
discovery. Each row is a corresponding operation with native semantics.

| DGGAL method | Native counterpart | Qualification |
|---|---|---|
| `countZones` | `count_zones` | Mesh-dependent u128 populations. |
| `getMaxDGGRSZoneLevel` | `max_level; max_u64_level` | Full typed domain and highest complete numeric u64 level are separate. |
| `getRefinementRatio` | `refinement_ratio` | Includes logical grouped aperture powers. |
| `getMaxParents` | `max_parents` | Grid-specific shared-parent rules. |
| `getMaxNeighbors` | `max_neighbors` | Three triangle neighbors or up to six dual neighbors. |
| `getMaxChildren` | `max_children` | Includes grouped aperture powers. |
| `getZoneFromCRSCentroid` | `zone_from_crs` | EPSG:4326 and CRS84 only; sphere or authalic mapping. |
| `getZoneFromWGS84Centroid` | `zone_from_crs (Crs::Epsg4326)` | Geodetic-to-authalic mapping for the authalic surface. |
| `countSubZones` | `count_subzones` | Triangle exact hierarchy; hex positive-area intersection set and budgets. |
| `getZoneLevel` | `Zone::level; validate` | Typed accessor; grid validation rejects invalid/foreign zone kinds. |
| `countZoneEdges` | `edge_count` | Actual three/five/six cell degree. |
| `getZoneCRSCentroid` | `zone_center_crs` | Existing representative center; true surface centroid is cell_metrics. |
| `getZoneWGS84Centroid` | `zone_center_crs (Crs::Epsg4326)` | Representative center in latitude/longitude order. |
| `getZoneCRSExtent` | `extent_crs` | Conservative geographic arc bounds; explicit axis order and wrap flag. |
| `getZoneWGS84Extent` | `extent` | South/west/north/east with antimeridian wrapping. |
| `getZoneWGS84ExtentApproximate` | `extent_approximate` | Uses the same conservative bounds as extent. |
| `getZoneCRSVertices` | `zone_vertices_crs` | Geographic CRSs; no foreign polyhedron nets. |
| `getZoneWGS84Vertices` | `zone_vertices_crs (Crs::Epsg4326)` | Actual spherical polygon corners mapped to geographic coordinates. |
| `getZoneRefinedCRSVertices` | `refined_vertices_crs` | Explicit positive segments per spherical edge; CLI default 16, zero is invalid. |
| `getZoneRefinedWGS84Vertices` | `refined_vertices_crs (Crs::Epsg4326)` | Densify spherical arcs before geographic conversion. |
| `getZoneArea` | `area` | Configured spherical/authalic area in square meters; not equal-area cells. |
| `getZoneParents` | `parents` | Preserves shared hex logical parents. |
| `getZonePrimaryParent` | `primary_parent` | Lowest canonical logical parent; not geometric containment. |
| `getZoneNeighbors` | `neighbors; neighbor_relations` | Typed local topology slots and reverse slots; no compass bearing convention. |
| `getZoneChildren` | `children` | Logical shared children, distinct from geometric subzones. |
| `getZoneCentroidParent` | `centroid_parent` | Parent for which this zone is the retained/central child; differs from I3H naming. |
| `getZoneCentroidChild` | `centroid_child` | Central triangle or retained dual site. |
| `isZoneCentroidChild` | `is_centroid_child` | Defined by the native central-child relation. |
| `listZones` | `list_zones` | Whole-level or geographic bbox; bounded collections, deterministic order. |
| `getZoneTextID` | `text_id` | Configuration-scoped canonical native strings; not DGGAL IDs. |
| `getZoneFromTextID` | `parse_id` | Strict native parsing and configuration rejection. |
| `getFirstSubZone` | `first_subzone` | Consistent native order; hex queries are bounded enumeration. |
| `getSubZoneCRSCentroids` | `subzone_centers_crs` | Ordered representative centers in either geographic CRS. |
| `getSubZoneWGS84Centroids` | `subzone_centers_crs (Crs::Epsg4326)` | Same native subzone ordering. |
| `compactZones` | `compact; decompact` | Exact discrete expansion set round trip; noncongruent polygons do not nest. |
| `getSubZoneIndex` | `subzone_index` | Inverse of native ordering; triangle direct, hex enumerated with budgets. |
| `getSubZoneAtIndex` | `subzone_at_index` | Checked native indexed access with distinct index/collection limits. |
| `zoneHasSubZone` | `zone_has_subzone` | Strictly finer triangle descendant or positive-area-intersecting hex cell. |
| `getSubZones` | `subzones` | Triangle child DFS; hex persistent vertex rank order. |
| `get64KDepth` | `depth_64k` | Refinement-ratio-based reference depth. |
| `getMaxDepth` | `max_collection_depth` | Parent-specific budget estimate, not a universal geometry guarantee. |
| `getIndexMaxDepth` | `max_index_depth` | Typed remaining depth; hex geometry/enumeration can impose tighter limits. |
| `getLevelFromRefZoneArea` | `level_from_area` | First sufficiently small mean area, saturating at domain ends. |
| `getRefZoneArea` | `reference_area` | Total configured surface area divided by checked level population. |
| `getLevelFromScaleDenominator` | `level_from_scale` | Native reference-size/display-resolution convention. |
| `getScaleDenominatorFromLevel` | `scale_from_level` | Inverse native reference scale convention. |
| `getLevelFromMetersPerSubZone` | `level_from_meters` | Square root of reference area, not hex diameter. |
| `getMetersPerSubZoneFromLevel` | `meters_from_level` | Includes relative depth and configured surface radius. |
| `getLevelFromPixelsAndExtent` | `level_from_pixels` | Wrapped geographic bbox and native pixel-size estimate. |
| `isZoneAncestorOf` | `is_ancestor_of` | Strict logical ancestry with optional depth bound. |
| `areZonesSiblings` | `are_siblings` | Distinct same-level zones sharing an immediate parent. |
| `areZonesNeighbors` | `are_neighbors` | Distinct same-level zones sharing an edge. |
| `isZoneDescendantOf` | `is_descendant_of` | Reverse strict logical ancestry. |
| `isZoneImmediateParentOf` | `is_immediate_parent_of` | Immediate logical parent membership. |
| `isZoneImmediateChildOf` | `is_immediate_child_of` | Reverse immediate parent membership. |
| `doZonesOverlap` | `zones_overlap` | Strict cross-level positive-area overlap; equality is reported separately. |
| `doesZoneContain` | `contains_zone` | Strict cross-level containment; hex geometry independent of logical parents. |
| `isZoneContainedIn` | `is_contained_in` | Reverse strict geometric containment. |
