# Full-paper conformance audit

**Historical audit:** this records the state before the slice-and-dice
reference and intersection lookup were added. See [paper reproduction](PAPER_REPRODUCTION.md)
for the current status and remaining limitations.

Date: 2026-10-27. Read all 29 pages of Wecker, Hall & Samavati (2024),
[Constructing Efficient Mesh-Based Global Grid Systems with Reduced Distortions](https://doi.org/10.3390/ijgi13110373).
The primary publisher PDF is cached in ignored `target/catalan_review/`;
its SHA-256 is recorded in `validation/paper_baseline_audit.json`.
The linked supplement could not be retrieved during this audit. This is a
main-paper audit, not a claim to have inspected the commercial reference code.

## Finding

The implemented triangular algorithms are a useful MBD core. The project has
not reproduced the paper's recommended low-distortion DGGS construction or
its lookup/performance evaluation. Adding the native capability interface
does not close those scientific implementation gaps. Existing passing tests
establish their own contracts, not complete reproduction of this paper.

## The missing construction stage

The paper separates three operations:

1. Select an initial spherical polyhedron P_i.
2. Construct a high-resolution base P_b = P_i R^k M_s: refine its planar
   triangles one-to-four, map the refined vertices to the sphere with the
   inverse of the cited slice-and-dice equal-area mapping, and connect the
   mapped vertices by great-circle arcs.
3. Freeze that base and run analytical planar BIM refinement with the fast
   piecewise gnomonic map during normal DGGS queries.

The expensive equal-area mapping belongs to base preprocessing, not the
per-query runtime path. Because straight/geodesic connections replace the
equal-area map's curved boundaries, the resulting grid is approximately
area-uniform, not exactly equal-area.

Our current base-density experiment instead uses repeated spherical centroid
insertion and edge flips: F_k = 20 * 3^k. That is the metric construction of
the A3 extension, not P R^k M_s. Its largest report mesh has 14,580 faces.
The paper's pentakis sequence is 60, 240, 960, 3,840, 15,360 faces. Offline
one-to-four base preparation does not conflict with an aperture-three hex
hierarchy after the base is selected. These are different refinement stages.

Implementation evidence: `src/polyhedra.rs` only exports the icosahedron;
`src/hex_a3.rs` inserts normalized face-direction sums; `examples/report_data.rs`
uses the resulting primal meshes for its base-density experiment. No
slice-and-dice base-vertex mapping exists in this standalone crate.

## Catalan properties and an important correction

The spherical pentakis dodecahedron P has 60 congruent equal-area triangles
with good compactness. Its 32 vertices have degrees five (12 vertices) and
six (20 vertices). This is relevant both to triangle shape quality and to a
pentagon/hexagon dual. More faces alone are insufficient: the 120-face
disdyakis alternative has less compact triangles. The paper recommends P as
a compromise between area uniformity, angular distortion, and compactness
(sections 4.2 and 4.7).

Our **first** A3 refinement already produces the paper's spherical pentakis
vertex directions and connectivity. It was inaccurate to imply that the
report contains no Catalan-related geometry at all. An independent
dodecahedron-face-center construction was compared with the actual crate:

- All 32 vertices and all 60 triangles match; maximum matched direction
  difference is 1.93e-16 in chord length.
- Face areas equal 4*pi/60 to relative error 2.23e-16.
- Normalized compactness is 0.9589797585, consistent with Table 6's printed
  pentakis value near 0.9589797.

The missing piece is what follows this starting mesh: the paper's planar
one-to-four refinement and slice-and-dice placement, rather than further A3
centroid refinements. Evidence: `validation/catalan_base_audit.json`.

## Lookup is conservative, but not the paper's tuned candidate construction

The paper inserts faces into buckets they intersect. Our `src/lookup.rs`
inserts every bucket in a face cap's latitude/longitude bounding rectangle.
This is a conservative broad phase that retains false candidates over a
positive-area region even as buckets become arbitrarily small. Therefore
the paper's asymptotic candidate-mean argument does not transfer to it.

For the actual 60-face mesh in our current orientation:

| Rows x columns | Mean candidates | Minimum | Maximum |
|---|---:|---:|---:|
| 16 x 32, current automatic sizing | 4.9375 | 3 | 8 |
| 69 x 137, paper P dimensions | 3.5733 | 2 | 7 |
| 278 x 555, finer diagnostic grid | 3.3394 | 2 | 6 |

Paper Table 9 reports mean about 1.25 and maximum six for P. The orientation
and implementation differ, so these are not identical benchmark conditions.
Nevertheless, the persistent broad-phase overcoverage is a structural
difference. Merely increasing bucket resolution cannot remove it.

For paper-like behavior, use conservative bounds to find possible buckets,
then test actual spherical-triangle/bucket intersection. Expose sizing from
minimum edge length and memory budget; the paper's reported choice is about
one tenth of the smallest base edge. Current `Mbd::new` uses a face-count
heuristic. The current four-million-bucket ceiling is an engineering limit.

The paper also precalculates face normals and edge vectors. Our face
containment, radial projection, and barycentric path recompute these values.
The paper's vectorized/timed performance has not been reproduced by this code.

## Distortion evaluation is not yet a reproduction

The current report's maximum cap radius, sec(rho)-1 anisotropy excess, and
sec(rho)^3-1 normalized areal scale are legitimate local bounds. They are not
the paper's angular metric and sampling experiment. Reproduction requires:

- Angular distortion d_theta = 2 asin((a-b)/(a+b)), where a=sec(theta)^2,
  b=sec(theta), sampled at internal level-six cell centers (sections 4.3).
- Global area ratio A_cell / (4*pi/N_level), distinguished from each
  base-face-relative projection contribution (section 4.4).
- Spherical compactness sqrt(4*pi*A - A^2/R^2)/perimeter and its stated
  normalization, distinguished between the base and descendant DGGS
  (section 4.5).
- Published aggregation depth, weighting, population RMSE and sample-standard-
  deviation conventions, with explicit handling of textual/table discrepancies.

The report's two-internal-level base comparison does not reproduce those
sampling depths. Compactness was not evaluated there. The measured base-face
CV at 14,580 faces is about 7.54%; the published P R^4 M_s base at 15,360 faces
has reported normalized-area standard deviation about 0.00663 (0.663%). These
are different constructions, not a matched benchmark, and show why small
local projection distortion must not be presented as uniform global areas.

## Independent baseline reproduction and paper ambiguity

Using the existing triangular core on I and the independently checked P:

| Initial mesh | Levels actually aggregated | Population RMSE about area ratio 1 | Sample standard deviation |
|---|---|---:|---:|
| I | 0 through 5 inclusive | 0.132636389680 | 0.132638818984 |
| P | 0 through 5 inclusive | 0.047204259393 | 0.047204547578 |

Both rows, including their minimum and maximum ratios, match Table 2's
printed values to its displayed precision. This supports the core radial
geometry and BIM construction on those baseline meshes.

However, section 4.4 says resolutions 0 through 6. Including level 6 instead
gives RMSE 0.133184079505 for I and 0.047404414654 for P; it also changes the
extrema. Record this discrepancy rather than changing correct geometry to
force a mismatched test. Evidence: `validation/paper_baseline_audit.json` and
`validation/paper_table2_audit.json`.

The level-six angular means, maxima and RMSE also match the I/P baseline
values to the paper's displayed precision. Its baseline standard deviations
agree with a 4,096-sample correction (one representative congruent face), not
the correction for all base-face samples combined. That suggests a sampling
or aggregation convention not fully specified by the prose; it is not grounds
for claiming the BIM core is incorrect.

## Hex extension and geographic interface

Section 6 presents hex support as future work. The A3 topology, shared-parent
semantics, Voronoi realization, sparse queries, and native authalic geographic
interface are extensions developed here. The paper supplies no hex algorithm
or global Delaunay theorem for these embeddings. Test each generated HRP for
the additional requirements before claiming a valid pure pentagon/hex dual.

Authalic WGS84 input/output is also separate from the paper's unit-sphere
experiments. Benchmark and reproduce its spherical results in sphere mode
before evaluating any ellipsoidal mapping or native-interface overhead.

## Correct next work

1. Specify and verify the cited slice-and-dice inverse and face conventions;
   do not substitute arbitrary equal-area sampling or iterative relaxation.
2. Provide the spherical P constructor explicitly, plus P R^k M_s and the
   P R^k M_g control family with correct one-time preprocessing semantics.
3. Add conformance fixtures for I/P baseline statistics, then validate the
   generated HRPs with all three paper metric families and honest table-depth
   conventions. Keep the existing independent correctness oracles.
4. Tighten bucket insertion and tune occupancy; cache static face data and
   benchmark the actual implementation, with/without coordinate conversion.
5. Apply the requested A3 extension to validated selected bases, then regenerate
   the technical report and plots. Base preparation, triangle DGGS levels,
   and hex DGGS levels must remain explicit separate parameters.

No production algorithm was modified during this audit. Its numerical probes
are under ignored `target/catalan_review/`; auditable results are in
`docs/validation/`. The current report remains a validation of its stated
experimental mesh family, not a reproduction of the preferred paper mesh.
