# Hexagonal research reference: version 0.2

The working tree now has additional version-0.3 capabilities. For an exact
version-0.2 reproduction, first extract `output/catalan_hex_research_v0.2.0.zip` (historical release archive, not included in this repository);
the commands below refer to that archived source. New capability verification
is separate in `experiments/native-capabilities-v0.3`. Frozen raw results and
the v0.2 archive have not been overwritten.

The selected implementation is **intrinsic equilateral chart refinement with
intermediate-level transport and a single normalized-affine spherical map**.
Use `--hex-geometry intrinsic`; the default historical method is retained as
the comparison and to reproduce previous reports. See
[theory and native usage](../../docs/HEX_INTRINSIC.md).

This is a frozen computational research reference, not a submitted paper,
an exact equal-area claim or an all-level global Delaunay certificate.
The user selected the research problem and analytical requirement; the
experiments and measurements were executed computationally. No observational
data, authorship, journal target or external preregistration is implied.

## Evidence

The [measured results](RESULTS.md), [machine-readable summary](summary.json)
and four [scientific figures](figures/manifest.json) distinguish complete
populations, fixed-seed samples and targeted defect lineages.
The [local timing table](BENCHMARK.md) records operation costs and evaluated
site counts under its stated single-workstation protocol.

- 174 complete configurations across five base refinements and four apertures:
  5,065,128 cell observations, including repeated level-zero grids. The selected
  intrinsic method contributes 78 complete configurations and 2,294,976 cells.
- 216,000 sample observations across three methods; the final intrinsic method
  has 72,000. Each aperture/level uses three fixed seeds with 2,000 cell IDs
  sampled with replacement. Policies receive identical IDs. These are not
  exhaustive populations or worst-case bounds.
- 140,712 targeted queries per method include all twelve pentagons, every
  preceding defect-ring generator and two graph rings around that lineage,
  through level eight. Final intrinsic failures: zero. Rejected local-radius
  correction failures: 1,440. Random sampling alone missed that failure mode.
- Independent SciPy/Qhull checks match every face in 36 exported meshes and
  compare 682,902 cell areas. Maximum relative area disagreement is about
  3.33e-11 on these fixtures. This is an independent numerical comparison,
  not a universal exact-arithmetic error bound.
- Native tests cover shared chart edges/corners through the valid index
  domain, rotation, retained sites, budgets, sparse/full geometry, nearest-site
  lookup, distinct geometry identities, CLI behavior and the rejected method's
  known failure.

Measurements are exploratory. Base refinements 1 and 3 were evaluated after
the selected algorithm was fixed; they were held out from development but
were not externally preregistered. No grid values are omitted from a measured
population. Per-cell failures, when present in a rejected candidate, are
explicit records and are not treated as successful samples.

## Data and provenance

- `measurements.json`: complete populations and samples for historical
  interpolation and the rejected radius correction.
- `measurements-intrinsic.json`: selected intrinsic method on refinements 0/2/4.
- `measurements-holdout.json`: selected method on additional refinements 1/3.
- `raw/*.csv`: every population cell ID, degree and area ratio; every sample ID,
  seed, result and error field. Sample seeds are independent fixed initial
  states, not experimental replication of a deterministic grid.
- `raw/*-mesh.json`: selected complete generator/face data used by independent
  Qhull/Voronoi checks and geometry visualization.
- `*-lineage-defects.json`: all targeted cells, birth levels, graph rings,
  area ratios or explicit errors. Some inherited generators share ring-zero
  selection labels; pentagons are identified by degree five, not that label.
- `benchmark.json`: three repeated local timing measurements for paired
  cold area and point queries. Base lookup preprocessing is excluded after
  warming the shared locator. These single-machine diagnostics are not an
  external-implementation benchmark or a throughput guarantee.
- `independent_geometry.json`: per-fixture comparison and geometry-file hashes.
- `summary.json`: raw CSV digests and independent re-computation of statistics.
- `figures/`: 183 mm vector PDF/SVG masters, 300 dpi PNG previews and captions.

Files containing `root-only` preserve summaries of a superseded chart
prototype that lost fivefold winding at depth seven. Their old `raw_csv` names
were reused by the corrected run, so those prototype summaries are historical
diagnostics and must not be joined to current raw files. They are excluded
from final analysis. `intrinsic-failure-probe.json` records the corrected local
regression fixture; `PROGRESS.md` records the original failure and its fix.

## Reproduce

From the crate root, with Rust and the Python versions pinned in `requirements.txt`:

```text
cargo run --locked --release --features experimental-pentagon-calibration --example hex_research_experiment -- experiments/hex-finalization
cargo run --locked --release --example hex_research_experiment -- experiments/hex-finalization intrinsic
cargo run --locked --release --example hex_research_experiment -- experiments/hex-finalization holdout
cargo run --locked --release --example hex_defect_experiment -- 4 experiments/hex-finalization/legacy-lineage-defects.json legacy
cargo run --locked --release --features experimental-pentagon-calibration --example hex_defect_experiment -- 4 experiments/hex-finalization/balanced-lineage-defects.json balanced
cargo run --locked --release --example hex_defect_experiment -- 4 experiments/hex-finalization/intrinsic-lineage-defects.json intrinsic
cargo run --locked --release --example hex_research_benchmark
python experiments/hex-finalization/validate_independent.py
python experiments/hex-finalization/analyze.py
python experiments/hex-finalization/make_figures.py
cargo test --locked --all-targets --all-features
cargo test --locked --doc
cargo test --locked --release --test stress -- --ignored
cargo fmt --check
cargo clippy --locked --all-targets --all-features -- -D warnings
python experiments/hex-finalization/check_artifacts.py
```

Reproduction overwrites generated final files. Keep an archive before rerunning
if the exact original timing measurements or intermediate summaries are needed.
The rejected feature is for negative-result replication and is not a supported
native CLI geometry option.

The intrinsic update is this research record and its figures.

## Scope

General hexagonal refinement, Goldberg–Coxeter constructions and equal-area
hexagonal DGGSs already exist. This reference alone does not establish a new
research contribution or superiority to IGEO7/H3/other recent systems.
