# Paper-based triangular MBD and hexagonal extension

This reference implements the pentakis construction proposed by Wecker, Hall
and Samavati, [Constructing Efficient Mesh-Based Global Grid Systems with
Reduced Distortions](https://doi.org/10.3390/ijgi13110373) (2024), and uses
the vertex-oriented slice-and-dice equations described in Hall et al.,
[Disdyakis Triacontahedron DGGS](https://doi.org/10.3390/ijgi9050315)
(2020), sections 3.3–3.4. The paper's source code is not available to compare
line-for-line, and finite numerical tests are not a formal proof.

## Method

`paper_pentakis_base(k, max_faces)` starts from the spherical pentakis
dodecahedron P, subdivides its **planar** faces k times one-to-four, then
applies the inverse vertex-oriented slice-and-dice map once to the resulting
vertices. It joins the spherical vertices by geodesics, yielding P R^k M_s
with `60 * 4^k` faces. In each P face, the unique original icosahedron vertex
is the slicing vertex B and the remaining vertices are A,C; this choice is
consistent across mesh seams. Adjacent faces' duplicate mapped points are
checked before deduplication. Unlike a grid with curvilinear mapped edges,
the resulting geodesic triangles are approximately, not exactly, equal area.

The inverse locates D on spherical AC such that area(BAD)/area(BAC) equals
the corresponding planar area fraction. For planar radial fraction s from B,
it then locates P on BD by `|P-B|² = s² |D-B|²`. Those two equal-area
conditions determine the inverse using closed-form trigonometry. All
geometry uses f64. The public inverse normalizes accepted near-unit vertices
and uses a consistent area determinant throughout inversion. It rejects
degenerate and near-antipodal triangles, slicing heights at most 1e-10
radians above the opposite edge's great circle, and computed slices outside
the minor edge arc. The paper's P faces lie well inside its accepted domain.

Triangular queries use the base mesh, piecewise gnomonic projection, BIM
indices and implicit refinement. `NativeGrid::paper` uses an intersecting
face/bucket candidate table: a conservative cap broad phase is filtered by
analytical triangle–latitude/longitude bucket intersection, followed by
face containment. Rows and columns for P through P R^3 M_s use the dimensions
published in Table 9; the R^4 dimensions are extrapolated. Floating-point
boundary tolerances and exhaustive fallback remain documented engineering
choices rather than guarantees of bit-for-bit identity with the authors' code.

## Reproduced results

The automated tests compare every base triangle for P R^1 M_s through
P R^4 M_s with the published Table 4 standard deviation, minimum and maximum
area ratios to 6e-8 absolute tolerance. They check equal-area inverse
conditions, finite-difference local area, reflection, seams and input limits.
For P R^1 M_s, aggregate area RMSE and extrema match Table 2 and the mean,
maximum and RMSE of level-six angular distortion match Table 1. For P R^4 M_s,
the compactness mean and extrema match Table 5 under the depth convention
described below. `cargo run --release --example paper_table_validation`
evaluates area, angular and compactness statistics for all five P-based
configurations, exploiting the 60-fold pentakis face symmetry.

For P R^4 M_s, the measured base mean-normalized area ratios have population
CV 0.006632476, minimum 0.932724344 and maximum 1.033641175. The paper's
Table 4 sample standard deviation is 0.00663269, minimum 0.9327243 and
maximum 1.03364117. For the descendant grid, aggregating internal levels
0–5 gives area RMSE 0.006635123, minimum 0.932137812 and maximum 1.033899882,
matching the printed Table 2 values. Level-six angular mean is 0.000081318
and RMS 0.000102772 radians; both differ from the printed Table 1 values by
less than 1e-7 radians.

Two reporting ambiguities should not be hidden:

1. Table 2 says resolutions 0–6, but the printed area figures for I, P and
   these P-derived grids match aggregation over **0–5**. Including level 6
   produces different results.
2. Section 4.5 says compactness is aggregated through resolution 8. The
   Table 5 means and extrema for all tested P R^k M_s rows instead match
   internal levels **0 through 6-k**, i.e. total depth six from P. This is an
   inference from reproducing the printed results, not a confirmed explanation
   from the authors. Both the stated and matching conventions are reported by
   `paper_table_validation`.

For the published P, PR, PR² and PR³ lookup dimensions, candidate mean counts
on this implementation were 1.2553, 1.2940, 1.2700 and 1.2545, respectively,
with minimum 1 and maximum 6, consistent with the paper's rounded Table 9.
The extrapolated PR⁴ table has mean 1.2488, maximum 6. An independent review
tested over 600,000 known-face membership cases and 800,000 point lookups
across P R^0–R^4 M_s, including bucket boundaries; it found no missing
candidates. This is strong empirical evidence, not a proof for every mesh.

`cargo run --release --example paper_benchmark` provides a local diagnostic;
its timings depend on the machine, runtime and input and are not a reproduction
of the paper's hardware-controlled benchmark. The paper's private source,
vectorization choices and reference binary are not available for comparison.

## Hex extension

The paper leaves hexagonal MBD as future work. `paper_with_family` and
`--family hex --base paper` are this project's **separate** Voronoi-dual
extension. The paper bases P R^0–R^4 pass the f64 local-edge Delaunay check.
For P R^4, full first-level realizations of apertures 3, 4, 7 and 13 pass
Delaunay, positive-area and twelve-pentagon checks; second levels also pass on
P R^2. Independent SciPy/Qhull comparisons on P R^4's first level match
every triangle for all four apertures (46,080, 61,440, 107,520 and 199,680
faces respectively), without missing, extra, or reported coplanar faces.
Full validation is budgeted, and sparse local checks do not prove
global Delaunay validity at every resolution.

At P R^4, exhaustive first-level dual-cell area CVs, including the twelve
pentagons, are 0.5817%, 0.4010%, 0.5215% and 0.5013% for apertures 3, 4, 7
and 13, respectively. Their minimum-to-mean ratios are 0.7774, 0.8906,
0.7934 and 0.8120. These are finite-level results; they neither reproduce a
published hex result nor guarantee deeper-level uniformity. Logical hierarchy
is not exact geometric nesting.

An additional deterministic sample of 10,000 cell IDs per aperture at level 6
gives CVs of approximately 1.025%, 0.617%, 0.614% and 0.654%, respectively.
Sampled minimum-to-ideal area ratios are 0.628, 0.933, 0.851 and 0.834.
These are sample statistics, not population CVs or worst-case bounds, and
sparse local validity checks do not prove global Delaunay validity. The
aperture-3 result demonstrates that reproducing the paper's triangular
base does not itself make the hexagonal extension uniformly equal-area.

## Usage

```text
cargo run --release --bin mbd -- --base paper --refinements 4 level 0
cargo run --release --bin mbd -- --family hex --base paper --refinements 4 --aperture 7 level 1
cargo test --all-targets
cargo run --release --example paper_table_validation
cargo run --release --example paper_lookup_stats
cargo run --release --example paper_hex_quality
cargo run --release --example paper_hex_area_sample
```

The selected base, surface and cell family form part of native grid identity.
Construction and lookup memory are budget-limited; the explicit `--base paper`
recipe defaults to P R^4 M_s. The overall CLI default is now the separate
[single-level Catalan primal/dual hierarchy](PRIMAL_DUAL_DEFAULT.md).
Apertures 3, 4, 7, 13 and powers of one of those refinements are
supported; other admissible apertures and mixed products remain unsupported.
