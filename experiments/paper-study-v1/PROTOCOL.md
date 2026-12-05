# Prospective computational protocol, paper study v1

Recorded 2026-10-30 before this study's measurement/application runs. This is
a local prospective protocol, not an external preregistration. Earlier frozen
measurements remain exploratory. User authorized the geometry/algorithm paper
and analytical proofs. No outcome-dependent changes to the settings below;
any deviation must be recorded with reason before its affected analysis.

## Geometry and proof checks

Primary paired endpoint: all twelve aperture-3 pentagon areas divided by
4*pi/N versus refinement depth, paper base refinement 4, legacy versus
intrinsic, through level 12 or the valid integer/metric domain. Retain every
failure; do not silently treat failed queries as absent samples. Secondary
defect runs use apertures 4/7/13 over the same requested depths.

Complete matched-count external comparison: paper base refinement 1 has
F0=240, so its aperture-7 level r has N=120*7^r+2, matching H3 resolution r.
Run r=1,2,3 for both native policies and H3. Native geometry and H3 official
cell geometry both use unit-sphere steradians. H3's cell boundaries differ
from nearest-generator spherical Voronoi cells: report official H3 polygon
areas separately from independently reconstructed site Voronoi areas for all
methods. No claim that these constructions have identical semantics.

Add an exact-count conventional-icosahedron comparison: Catalan paper base
refinement0 aperture3 levels3,4,5 versus unrefined icosahedron aperture3
levels4,5,6, both policies (F0 ratio3). These are native realizations of an
established comparator construction, not independent implementations. The
external independent H3 implementation and SciPy spherical Voronoi checks
remain separate. Direct GC equivalence is a mathematical/certificate question;
do not invent an independent direct-GC implementation or a measured difference.

For complete grids report N, area mean/CV/min/quantiles/max, every defect,
area closure, minimum nearest-neighbor separation, covering radius from
spherical Voronoi vertices, graph edge-length distribution, and independent
true-Voronoi/native-area agreement where the native dual is valid. Evaluate
base-dependent theoretical map constants from all base faces; floating
estimates of constants are not interval-certified bounds.

## Controlled public-data application

Task: recover a public ERA5 two-metre-temperature field from deliberately
masked observations, using a fixed graph network. This is reconstruction of
reanalysis fields with controlled missingness, not a weather-forecast skill
claim, actual sensor-outage dataset, or operational benchmark.

Source: WeatherBench2 public ERA5
1959-2023_01_10-6h-64x32_equiangular_conservative.zarr, variable 2m_temperature,
units K. Download verified Zarr-v2 metadata/chunks via public HTTPS and decode
their stated codec. Record URLs, retrieval time and SHA256 bytes. Retain raw
cache under ignored target/paper-study-cache; share reproducible download code
and hashes rather than silently creating synthetic temperature values.

Frames: 00 UTC every seventh day beginning January1 of each year. Train
2016/2017/2018; validation2019; test2020. These years/frames are fixed before
outcomes. Latitude/longitude coordinate arrays and time units are read from
metadata; no guessed array ordering. Input masks: half of source grid points
observed, PCG64 seeded by 1729 + integer days since1970 for each date. Same
physical masks for every grid/training seed.

Grids: 5,882 nodes each: native Catalan A7/base-refinement1/level2 intrinsic,
the paired legacy policy, and H3 resolution2. Include actual node positions,
native connectivity, independently computed Voronoi area weights, and neighbor
angular-distance distributions. Same graph-hop radius and achieved count do
not imply identical physical receptive fields; report their differences.

Inputs at nodes: source bilinear interpolation of observed normalized values
divided by bilinear observed fraction (zero when fraction is zero), observed
fraction, and node x/y/z. Longitudes periodic; clamp latitude beyond the outer
source centers. Targets are bilinear interpolation of the full source field.
Normalization uses training-year observed values in the allowed training
longitude region only. Label information from validation/test never enters
normalization or features.

Spatial regions, longitude degrees east modulo360: test[0,60),
validation[120,180), training remainder. Remove from training targets every
node within three graph hops of validation/test regions. Training loss uses
only remaining nodes with observed fraction<0.95, weighted by independent
Voronoi area and normalized by eligible weight. Inputs are available observed
temperatures; unknown labels are never supplied as features.

Architecture: three native isotropic HexConv layers, widths5->12->12->1,
ReLU after the first two, with residual output added to interpolated observed
temperature. FP32 CUDA and standard tinygrad SGD; same parameter count on all
grids. Training seeds11,29,47, six epochs, batch8, learning rate0.03, shuffled
frames from the seed. No outcome-driven hyperparameter search. Select epoch
with smallest validation-source RMSE, then evaluate test once.

Evaluation: map node predictions to the same 64x32 source centers by normalized
inverse-squared-chord-distance weights from their three nearest nodes (exact
coincidences select that node). Score only unobserved source points in the
designated longitude region, cosine-latitude weighted RMSE in K. Report each
seed, mean and spread; training seeds are optimizer repetitions, not independent
grid realizations or independent meteorological cases. Also report raw
interpolated-input baseline and a common nearest-observed-source baseline.
Retain all model/grid results regardless of which wins. An application can
demonstrate usable computation without proving grid-wide ML superiority.

## Artifacts and review

Each grid NPZ contains centers[N,3], areas[N] true Voronoi steradians,
indices[N,7] center first with padding at pentagons, degrees[N], and metadata.
Separate geometry JSON records official/native-cell and true-site metrics.
All proof hypotheses, codec/shape checks, interpolation/mask/split tests,
source hashes and failed results are archived. Scientific figures consume
these records and show individual runs plus uncertainty scope. No isolated
device timing is compared with end-to-end setup/training wall time.
