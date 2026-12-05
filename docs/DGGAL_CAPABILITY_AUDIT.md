# DGGAL capability comparison for standalone Catalan DGGS

Audit date: 2026-10-27. This is the **baseline comparison before native
implementation**. The subsequent implementation and its qualifications are
documented in [NATIVE_API.md](NATIVE_API.md). This document covers only
`catalan-dggs`, including triangular
MBD and its aperture-3 dual extension. It does not propose implementing the
other grid families distributed with DGGAL.

## Reference and meaning of equivalence

The reference is [Ecere DGGAL revision
be5f31415e938c3fb76f7f73bf5972ae79189b88](https://github.com/ecere/dggal/tree/be5f31415e938c3fb76f7f73bf5972ae79189b88),
using its [DGGRS interface](https://github.com/ecere/dggal/blob/be5f31415e938c3fb76f7f73bf5972ae79189b88/src/dggrs.ec),
[aperture-3 implementation](https://github.com/ecere/dggal/blob/be5f31415e938c3fb76f7f73bf5972ae79189b88/src/dggrs/RI3H.ec),
and [CLI documentation](https://github.com/ecere/dggal/blob/be5f31415e938c3fb76f7f73bf5972ae79189b88/README.md).
The public core interface has 58 methods, excluding the private optional
GeographicLib helper. The README advertises 12 command names.

Functional equivalence would mean supplying the corresponding operations for
this grid, with explicit geometric, ordering, coordinate, and resource
contracts. It would not mean producing ISEA3H cells, ISEA3H text identifiers,
or equal-area cells: the Samavati projection and this hex embedding differ.
A native Rust interface and command line do not, by themselves, make a grid
loadable into DGGAL. An actual DGGAL driver additionally requires its runtime
interface, registration, and integration tests.

The locally installed Python `dggal` package is version 0.0.4. It is not the
reference for the pinned current-source interface. Reference source downloads
are confined to ignored `target/dggal_reference/<revision>/`.

## What existed at the baseline

The crate already provides validated spherical meshes, exact integer BIM
hierarchy and adjacency, rational BIM encoding, triangular point lookup,
triangle corners/representative centers/steradian areas, and implicit A3
integer topology through checked resolution 30. Hex metric queries operate
on a budgeted, fully materialized level. Existing tests validate these core
contracts; they do not establish the missing interface capabilities below.

In the table, **core** means usable underlying logic exists, **partial** means
important additional logic is required, and **new** means the corresponding
public operation does not exist. These labels are not method completion
counts: there is currently no common DGGAL-style facade.

## Public operation inventory

| DGGAL operation | Triangular MBD | Aperture-3 dual | Work needed for a common interface |
|---|---|---|---|
| `countZones` | partial | core | Checked mesh-dependent counts; triangle count is F0 times 4^w. |
| `getMaxDGGRSZoneLevel` | partial | partial | Separate typed index, packed ID, numerical geometry, and output limits. |
| `getRefinementRatio` | core: 4 | core: 3 | Metadata. |
| `getMaxParents` | core: 1 | core: 3 | Metadata, including root behavior. |
| `getMaxNeighbors` | core: 3 | core: 6 | Metadata; pentagons have five. |
| `getMaxChildren` | core: 4 | core: 7 | Metadata; pentagons have six including retained center. |
| `getZoneFromCRSCentroid` | partial | partial | Coordinate conversion, axis order, boundary convention, on-demand hex lookup. |
| `getZoneFromWGS84Centroid` | new | new | Explicit geodetic-to-spherical mapping. |
| `countSubZones` | partial | new | Checked 4^depth for triangles; define and implement metric subzone set for hexes. |
| `getZoneLevel` | core | core | Common validated zone type. |
| `countZoneEdges` | core | core | Three versus five/six. |
| `getZoneCRSCentroid` | partial | partial | Explicit representative-point convention and CRS conversion. |
| `getZoneWGS84Centroid` | new | new | Same convention, geodetic output. |
| `getZoneCRSExtent` | new | new | Arc extrema, poles, seams, coordinate ordering. |
| `getZoneWGS84Extent` | new | new | Conservative geographic extent, including antimeridian crossings. |
| `getZoneWGS84ExtentApproximate` | new | new | Can initially use the conservative exact-bound routine. |
| `getZoneCRSVertices` | partial | partial | Convert existing spherical corners; remove global hex materialization requirement. |
| `getZoneWGS84Vertices` | new | new | Geodetic conversion. |
| `getZoneRefinedCRSVertices` | new | new | Densify the actual spherical arcs with documented refinement. |
| `getZoneRefinedWGS84Vertices` | new | new | Densify before geodetic conversion. |
| `getZoneArea` | partial | partial | Existing steradians; add explicit square-meter surface model. |
| `getZoneParents` | core | core | Preserve shared hex parents. |
| `getZonePrimaryParent` | partial | new | Deterministic grid-specific rule; distinguish from containment. |
| `getZoneNeighbors` | core | core | Stable neighbor order and neighbor-type contract. |
| `getZoneChildren` | core | core | Preserve shared children; checked end-of-domain behavior. |
| `getZoneCentroidParent` | new | new | Define against DGGAL's hierarchy concept; do not infer from method name alone. |
| `getZoneCentroidChild` | partial | partial | Central triangle and retained hex site supply candidates. |
| `isZoneCentroidChild` | partial | partial | Test the chosen hierarchy convention. |
| `listZones` | new | new | Whole-level and bounded regional queries, deterministic order, explicit output budget. |
| `getZoneTextID` | new | new | Stable format scoped to mesh, family, and geometric configuration. |
| `getZoneFromTextID` | new | new | Strict parsing, overflow and foreign-grid rejection. |
| `getFirstSubZone` | new | new | Consistent deterministic subzone ordering. |
| `getSubZoneCRSCentroids` | new | new | Ordered, bounded batch operation. |
| `getSubZoneWGS84Centroids` | new | new | Same ordering and coordinate conversion. |
| `compactZones` | new | new | Exact declared set semantics; account for noncongruent hex hierarchy. |
| `getSubZoneIndex` | new | new | Inverse of indexed retrieval; avoid enumerating all preceding zones. |
| `getSubZoneAtIndex` | new | new | Checked random access into the declared ordering. |
| `zoneHasSubZone` | partial | new | Triangle ancestry can implement this; hexes require geometric semantics. |
| `getSubZones` | new | new | Enumeration must agree with counts, ordering, and geometric inclusion rule. |
| `get64KDepth` | new | new | Reference depth based on each refinement ratio. |
| `getMaxDepth` | new | new | Explicit practical collection limit, separate from index depth. |
| `getIndexMaxDepth` | new | new | Checked arithmetic and supported ID domain. |
| `getLevelFromRefZoneArea` | new | new | Monotone selection from actual checked level counts. |
| `getRefZoneArea` | new | new | Total configured surface area divided by level count; not an individual cell's area. |
| `getLevelFromScaleDenominator` | new | new | Document pixel size and rounding/saturation. |
| `getScaleDenominatorFromLevel` | new | new | Inverse scale convention. |
| `getLevelFromMetersPerSubZone` | new | new | Reference area-based physical size. |
| `getMetersPerSubZoneFromLevel` | new | new | Reference size, not hex diameter or equal-area guarantee. |
| `getLevelFromPixelsAndExtent` | new | new | Validate pixels and handle wrapped geographic extents. |
| `isZoneAncestorOf` | partial | partial | Triangle path; deduplicated shared-parent hex graph; strict levels. |
| `areZonesSiblings` | partial | partial | Distinct same-level zones sharing an immediate parent. |
| `areZonesNeighbors` | partial | partial | Distinct same-level zones sharing an edge. |
| `isZoneDescendantOf` | partial | partial | Reverse ancestry query. |
| `isZoneImmediateParentOf` | partial | partial | Immediate parent membership. |
| `isZoneImmediateChildOf` | partial | partial | Reverse immediate parent query. |
| `doZonesOverlap` | partial | new | Explicit cross-level positive-area intersection convention. |
| `doesZoneContain` | partial | new | Geometric containment, independent of shared-parent graph. |
| `isZoneContainedIn` | partial | new | Reverse containment query. |

## Command-line comparison

At the baseline the crate had demonstration/data-export examples, not a general
command-line tool. All twelve command workflows therefore need an interface.

| Command | Required behavior for this grid | Pinned upstream qualification |
|---|---|---|
| `info` | Grid metadata or zone details. | Implemented workflow. |
| `zone` | Coordinate to zone at a specified or selected level. | EPSG:4326 input uses latitude, longitude. |
| `level` | Counts, reference area, size, and scale. | Implemented workflow. |
| `grid` | Budgeted whole-level or regional GeoJSON geometry. | Includes bbox and compaction options. |
| `geom` | Individual zone geometry. | Includes CRS selection. |
| `list` | Ordered JSON zone IDs, optionally bounded/compacted. | Implemented workflow. |
| `rel` | Distinct hierarchy, adjacency, overlap, and containment results. | Equality is reported separately. |
| `sub` | List or index a zone's subzones at relative depth. | Can output centroids. |
| `index` | Locate a subzone in its parent's ordering. | Must agree with `sub`. |
| `compact` | Reduce a zone set with a declared reversible expansion contract. | `commands/compact.ec` is a TODO stub at this revision; library compaction exists. |
| `decompact` | Expand a mixed-level zone set to a requested level. | `commands/decompact.ec` is a TODO stub at this revision. |
| `togeo` | Decode supported DGGS-JSON values into ordered GeoJSON features. | Source implements DGGS-JSON; README's example describes JSON-FG/UBJSON as future work. |

Common applicable options are output file, CRS, depth, bbox, centroids,
compaction, meters per pixel, scale denominator, pixel dimensions, and display
resolution. DGGAL's 5x6, ico, rhp, and hpx coordinates belong to its grid
projections; they are not Catalan DGGS coordinate systems.

## Semantic and mathematical work that wrappers cannot supply

1. **Individual hex geometry.** Current `HexLevel` stores the full globe.
   A scalable interface needs local metric evaluation and point lookup that
   do not allocate every cell at the requested level. Sparse recursive
   evaluation is a candidate, but its cost and numerical domain need proof
   and measurement before a performance claim.
2. **High-resolution numerical geometry.** Resolution 30 is an integer
   topology contract, not validation of every metric level. The current
   1e-14 dot-score tie band is much larger than fine-level site-distance
   differences. Circumcenters and Delaunay checks also need stable local
   formulations. Test geometry at every advertised metric level rather than
   reusing the integer maximum as a numerical guarantee.
3. **Noncongruent subzones.** Repeated incidence children are not generally
   the same set as fine polygons intersecting a coarse polygon. Counts,
   random access, enumeration, overlap, containment, and compaction must
   agree on one stated contract. DGGAL's I3H formulas cannot simply be copied
   onto this different spherical embedding.
4. **Surface model.** The existing grid is spherical. WGS84 input needs an
   explicit mapping (for example, an authalic-latitude mapping), with areas
   computed for that mapping. Multiplying by a radius does not by itself
   implement WGS84 geodetic coordinates or ellipsoidal geodesic boundaries.
5. **Identity and domain.** Typed BIM coordinates through resolution 30 do
   not all fit a single 64-bit global zone rank. For example, an icosahedral
   triangle level 30 has 20 times 4^30 cells, exceeding u64. A packed-ID
   interface must advertise a checked, mesh-dependent maximum, preserve the
   existing typed API, and reserve its null value. Upstream nullZone is
   u64::MAX, not zero. Zone IDs also need a grid configuration identity.
6. **Geographic output.** Polygon corners alone do not guarantee a correct
   latitude extent. Great-circle edges can reach interior extrema. GeoJSON
   also needs antimeridian splitting and polar handling after densification.
   Correct polygon geometry and a bounding box are separate outputs.
7. **Intentional compatibility choices.** The pinned base implementation
   treats ancestry as strict, excludes same-level overlap, and treats equal
   zones separately. Its generic geometric test uses samples rather than
   exact polygon clipping, and its pixel/extent utility has an explicit
   dateline TODO. A mathematically sound implementation should document
   those conventions while using a reliable geometric kernel and fixing
   wrapped-extent behavior, rather than reproduce source limitations.

## Acceptance evidence needed before claiming equivalence

- A method-by-method and command-by-command completion record, including
  coordinate systems, formats, domain limits, and intentional differences.
- ID parse/format and rank/unrank bijections, invalid/foreign ID rejection,
  checked counts, and index-to-subzone inverse tests at domain boundaries.
- Sparse hex geometry compared with independently materialized levels;
  fine-level center round trips, local Voronoi predicates, neighbor
  reciprocity, and a test that individual queries do not allocate a globe.
- Independent convex spherical polygon tests for containment/intersection,
  including cross-level hex counterexamples to ancestry-based shortcuts.
- Subzone enumeration and counts checked against exhaustive small-level
  geometry, plus high-depth indexed access and explicit resource failures.
- Compaction/decompaction set round trips at a specified expansion level,
  including shared children, pentagons, duplicates, and mixed resolutions.
- Coordinate round trips, area-unit checks, geographic arc extrema,
  dateline/pole cases, and independently parsed GeoJSON/DGGS-JSON fixtures.
- CLI integration tests for all advertised workflows and options. Commands
  and formats that only parse or return empty output do not count as done.
- Existing core validation, release stress tests, formatting, and strict
  linting must continue to pass. Update the report only with measured new
  results, preserving the existing report as a historical validation snapshot.

## Implementation route selected after the audit

The user selected a native Rust facade plus a command-line tool inside this
crate: “we dont want dggal implement native”. No Ecere/DGGAL driver or runtime
is included. The implementation covers this grid's native operations and
explicitly documents its differing geometry, ordering, resource limits and
formats. It does not add other grid families or change the parent workspace.
