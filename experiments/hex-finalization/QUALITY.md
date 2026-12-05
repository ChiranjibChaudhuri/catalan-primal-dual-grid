# Research reference quality record

The accepted geometry is `Intrinsic`; historical interpolation and the rejected
radius calibration are comparisons. The latter is behind an experimental
feature and has explicit expected-failure tests. No invalid case is counted
as a successful measurement. See `summary.json` for the declared domains.

## Independent review

A fresh computational-geometry reviewer checked the spherical pentagon-area
formula and stencil contraction derivation. A further exact-fraction check
confirmed all intrinsic masks are similarities and require at most one
adjacent-face crossing at each parent lift. The first root-only implementation
lost winding; intermediate folding and a depth-seven regression address that
specific defect.

A fresh final code reviewer examined chart transport, sparse/full integration,
resource checks, policy fingerprints, CLI selection and experiment denominators.
No actionable finding remained. The independently written release probe,
included in `review/`, passed 4,800 upper-domain center/area/lookup cases and
240 arbitrary-direction nearest-neighbor checks. It was rerun locally from
the preserved probe source. These AI reviews supplement tests; they are not
external peer review or mathematical formal verification.

## Artifact and figure checks

All complete raw CSV files were independently re-read. IDs, population sizes,
five/six degrees, twelve pentagons, positive areas, CVs and closure were
checked. Identical deep sampled IDs between comparison policies were verified.
All geometry-source hashes stayed unchanged through the final regeneration.

Four figure masters are vector PDF/SVG at 183 mm width, with 300 dpi PNG
previews. Every preview was opened. Drawn text bounds, actual PDF dimensions,
embedded fonts, minimum type size, absence of missing glyphs/raster panels and
PNG resolution were checked. Tail functions use every population value;
geographic cropping applies only to the explanatory geometry view. Seed-range
bars are descriptive ranges and are not labeled as confidence intervals.

The prescribed figure skill's literal baseline was retained. Its static
validator produces four known heuristic findings: whitespace matching of the
prescribed palette, recognition of external legend syntax, a bar/point warning
inapplicable to these curves, and inability to parse `183/25.4`. Runtime artifact
checks and manual visual review resolve these; the original findings remain
in `figure_style_qa.json` rather than being concealed.

`artifact_qa.json` records actual final checks and software test counts.
`measurement_provenance.json` binds geometry sources to the final run.
The ZIP manifest binds every delivered source, data and figure file.

## Claim boundary

This is an analytical, native, tested research implementation. Spherical cells
are approximately equal-area and do not geometrically nest across levels.
The conditional pentagon bound is asymptotic and assumes the indicated
Voronoi ring; it is not a universal hexagon-area bound. Global Delaunay validity
is established numerically only on the stated complete configurations.
Sparse upper-domain success is additional evidence, not a global certificate.
Novelty and matched external comparisons remain paper-development work.
