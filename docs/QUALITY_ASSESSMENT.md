# Quality relative to the published MBD method

Version 0.2 adds a separately identified [intrinsic hex metric](HEX_INTRINSIC.md)
that removes the demonstrated exponential pentagon-area contraction in the
historical interpolation. The quantitative hex results below describe that
historical comparator; current paired experiments and their limitations are
in the [research record](../experiments/hex-finalization/README.md). The
triangular reproduction is unchanged.

The triangular reference is a numerically validated reproduction of the
published method. Its measured geometric quality matches the paper's printed
statistics within the documented tolerances. This supports equivalence on
those measurements; it does not establish equivalence to the authors' private
software, its execution speed, or every possible input.

Reference: Wecker, Hall and Samavati (2024),
[Constructing Efficient Mesh-Based Global Grid Systems with Reduced Distortions](https://doi.org/10.3390/ijgi13110373).

| Aspect | Evidence and conclusion |
|---|---|
| Construction | Spherical pentakis P, planar one-to-four refinement, vertex-oriented slice-and-dice inverse, geodesic reconnection, gnomonic runtime map and BIM. This follows the selected paper construction. |
| Base area | All base triangles for k=1..4 are checked against Table 4. Standard deviation and extrema agree within 6e-8 absolute tolerance. At k=4, population area CV is 0.6632476%; the paper prints 0.00663248 as its dimensionless CV. |
| Descendant distortion | Area, level-six angular distortion and compactness reproduce printed table values. The paper's aggregation conventions have two unresolved discrepancies; both its stated conventions and the numerically matching interpretations are documented. |
| Lookup | Published bucket dimensions through k=3 produce mean candidate counts approximately 1.25–1.29 and maximum six. k=4 dimensions are extrapolated. Exhaustive-reference checks and boundary tests support lookup correctness on the tested inputs. |
| Numerical robustness | Regression tests cover inverse conditioning, accepted-input normalization, mesh seams, candidate storage limits, constructor preflight and sparse hierarchy queries. Integer topology is exact in its checked domain; geometry uses f64. |
| Performance | No equivalent-hardware or reference-binary comparison establishes matching throughput, memory consumption or preprocessing time. Lookup has an explicit exhaustive fallback. |
| Hexagonal extension | This project's separate extension has no matching hexagonal result in this MBD paper. Full first-level CVs on the k=4 base are 0.5817%, 0.4010%, 0.5215% and 0.5013% for apertures 3, 4, 7 and 13. These are measured finite-level results. |
| Remaining hex limits | At level six, the aperture-3 sample includes a cell with only about 62.8% of ideal area. Logical hierarchy is not exact geometric nesting. Global Delaunay validity and uniform area bounds are not proved at every level. |

The appropriate characterization is **a faithful triangular research reference
with tested native capabilities, plus a separately evaluated hexagonal
extension**. Calling the whole implementation fully equivalent, globally
optimal, exactly equal-area, or formally verified would exceed the evidence.

The detailed [reproduction record](PAPER_REPRODUCTION.md),
and [implementation review](REVIEW_2026-10-29.md) define the numerical
domains and limitations. The validation record separates complete populations,
symmetry-equivalent triangular evaluation and deterministic deeper samples.

## Technical project name

The project directory and Cargo package were renamed from `samavati-mbd` to
`catalan-dggs`; Rust imports now use `catalan_dggs`. Mathematical algorithms,
the `mbd` command name, attribution and existing v1 identity/wire namespaces
were retained. Historical validation logs keep the name used when recorded.

Post-rename verification is recorded in `docs/validation/rename_*.txt`.
Renaming required clearing package build artifacts because cached CLI tests
embedded the previous absolute executable path. Explorer's open report-folder
view was moved to the workspace parent to release its directory handles.
