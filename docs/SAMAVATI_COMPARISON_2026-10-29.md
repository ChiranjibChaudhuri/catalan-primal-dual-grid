# Comparison with Wecker, Hall and Samavati (2024)

This note supersedes the old implementation-state descriptions in
`PAPER_CONFORMANCE_AUDIT.md` where they refer to the base construction. The
paper is [Constructing Efficient Mesh-Based Global Grid Systems with Reduced
Distortions](https://doi.org/10.3390/ijgi13110373), especially sections 3–5.

The paper first builds a high-resolution pentakis-derived triangular base
using planar refinement and an equal-area slice-and-dice map, then joins
vertices using geodesic arcs. At query time it uses a gnomonic projection and
analytic triangular indexing. The approximation of the curved mapped edges
by geodesics means its resulting base is not exactly equal-area. The current
implementation instead uses `pentakis_base` with an empirically tuned,
symmetric exponential warp; its fast triangular runtime also uses gnomonic
projection and BIM. The paper reports angular distortion, area uniformity,
compactness and efficiency across levels; our current evaluations do not
reproduce its full experiments. Our bucket insertion is conservative but
broader than the paper's; its performance results have not been reproduced.

The paper describes hexagons as future work, not a specified hex construction.
The current hexagonal extension recursively constructs spherical generators
and their Voronoi duals. It does not inherit the triangular MBD distortion
metrics or guarantees automatically. Its logical parent-child relationships
are not geometric containment; its sparse Voronoi calculations check local
Delaunay predicates but do not prove global validity for every level.

At the 15,360-face base, our measured triangle area CV is 0.59559%, with area
ratios 0.98097–1.01201. The paper's Table 4 reports sample standard deviation
0.663269% and ratios 0.93272–1.03364 for its PR^4 Ms base. Those particular
base-level measurements are approximately comparable but concern different
maps, and sample versus population deviation is not identical. They do not
establish that one entire DGGS dominates the other. The paper's Table 2 uses
aggregated descendant levels, and its Table 5 concerns descendant compactness;
our report's base-only numbers must not be substituted for those results.

## Preliminary deeper hex-area check

Command: `cargo run --release --example hex_area_sample`. This samples 10,000
pseudorandom cell IDs with replacement at each listed level on the
frequency-16 analytical base. It uses a fixed xorshift seed (continuing the
same stream between rows), sparse `HexQuery::area`, and normalizes each area by
`4 pi / N`. Reported extrema are only sample extrema, not global extrema;
the CV is the sample's population-form standard deviation divided by its
sample mean. The sparse boundary checks succeeded for all sampled cells, but
do not constitute global Delaunay certification of those levels.

| Aperture | Level | Sample CV | Sample min/mean-ideal | Sample max/mean-ideal |
|---|---:|---:|---:|---:|
| 3 | 2 | 0.7856% | 0.90055 | 1.02674 |
| 3 | 4 | 1.1720% | 0.68590 | 1.12022 |
| 3 | 6 | 1.3646% | 0.66000 | 1.18272 |
| 4 | 2 | 0.5222% | 0.93661 | 1.01209 |
| 4 | 4 | 0.5715% | 0.98083 | 1.01224 |
| 4 | 6 | 0.5893% | 0.98083 | 1.01223 |
| 7 | 2 | 0.8205% | 0.74335 | 1.05784 |
| 7 | 4 | 0.9751% | 0.76071 | 1.10484 |
| 7 | 6 | 0.9998% | 0.81851 | 1.15736 |
| 13 | 2 | 0.6965% | 0.90045 | 1.04937 |
| 13 | 4 | 0.7876% | 0.90002 | 1.09596 |
| 13 | 6 | 0.8162% | 0.87746 | 1.13587 |

These samples show that first-level CV alone cannot establish quality at
greater depths, and that relatively rare cells can depart substantially from
the ideal even when CV remains modest. Samples are not matched between rows
and do not establish population CV, worst cases, or a monotonic trend. The
next evaluation should stratify by pentagon distance and cell type, compare
the same metric across levels, verify global Delaunay wherever full levels
fit, and separately quantify dual-cell compactness and neighboring-size ratios.
For triangular paper equivalence, implement or independently reproduce its
base mapping as a reference and compare angular, area and compactness metrics
and timing under matched conditions.
