# Native capability verification, version 0.3.0

This is a historical record. When the current crate has advanced beyond
version 0.3.0, extract `output/catalan_native_capabilities_v0.3.0.zip` (historical release archive, not included in this repository) to run
the commands below against their matching source. The snapshot and package
runners now reject other package versions before overwriting versioned data.

This record covers native cell metrics, surface area centroids, graph queries
and complete numerical level audits. Grid geometry and configuration IDs are
unchanged from version 0.2. The preceding hexagonal research archive is frozen
separately at `output/catalan_hex_research_v0.2.0.zip` (historical release archive, not included in this repository), SHA-256
`06fb2dd0f1a3d5540fc879ac9821b1a113daf7b58abb45cfb55c5afc6c218f6f`.
Use that archive for its historical geometry experiments and paper figures.

## Evidence

- `snapshot.json`: 52 captured polygon fixtures, 15 complete-level audits,
  and a pentagon-centered graph disk/ring/path example. Fixtures cover the
  triangular family and intrinsic hexagonal apertures 3, 4, 7 and 13 on the
  paper-derived R=1 base, including each family's maximum supported level.
  Special polygons exercise tiny asymmetric cells, an axis-aligned cell of
  size 1e-90, and a nearly antipodal edge. The audits cover levels 0, 1 and 2.
- `check_moments.py` and `moment_oracle.json`: independent 320-decimal-digit
  surface-moment and perimeter integrals using mpmath. Captured binary f64
  vertices are converted exactly to high precision and normalized there.
  This uses the direct edge integral rather than Rust's local-offset formula.
  All 52 cases passed. Maximum centroid chord error: **2.640e-16**;
  maximum relative moment error: **2.850e-16**; maximum relative perimeter
  error: **5.134e-14**. These measured fixture errors are not universal bounds.
- `review-probe`: independent review source and captured output. It rejects
  24 slender polygons, accepts six regular tiny axis triangles through size
  1e-160, and checks 3,200 metric query attempts across triangle, apertures
  3/4/7/13, grouped powers, both geometry policies and levels through each
  family's maximum. All returned centroids are contained. Low-level ranks
  repeat, and triangle settings repeat in the geometry-policy loop; these
  are query attempts, not 3,200 distinct cells or complete level audits.
- `../../docs/validation/native_0_3_*.txt`: fresh Windows verification logs:
  **136 routine tests, one doctest and one release stress test passed**.
  Formatting and strict Clippy with all targets/features passed. Routine
  tests include independent Floyd–Warshall graph distances, deterministic
  path ties, materialized area-statistic comparisons, budget failures,
  invalid embeddings, unchanged identity fixtures and all six new CLI commands.

The full test suite includes existing geometry regressions. This version does
not rerun or replace the much larger frozen version-0.2 experiment matrix.

## Numerical contract

The surface centroid is the normalized extrinsic first moment, not the
representative generator or a geodesic Fréchet mean. Highly slender polygons
with `A/L² <= sqrt(f64::EPSILON)`, unnormalizable moments, or moments whose
directions fall outside the polygon return errors. This conditioning guard
prevents known cancellation failures but supplies no formal error bound.
Area/perimeter can remain valid when a moment is rejected. Physical metric
underflow is rejected. Authalic distances are on the authalic sphere.

Graph distances and paths minimize edge hops. Audits check every cell at one
specified level, stop on any failed geometry, and enforce explicit resource
limits. They are finite numerical checks, not all-level proofs. See
[the API contracts](../../docs/NATIVE_ANALYSIS.md) for formulas and limits.

## Reproduce

From the crate root, with Rust and Python available:

```text
cargo test --locked --all-targets --all-features
cargo test --locked --doc
cargo test --locked --release --test stress -- --ignored
cargo fmt --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo run --locked --release --example capability_snapshot
python -m pip install -r experiments/native-capabilities-v0.3/requirements.txt
python experiments/native-capabilities-v0.3/check_moments.py
cargo run --locked --quiet --manifest-path experiments/native-capabilities-v0.3/review-probe/Cargo.toml
python experiments/native-capabilities-v0.3/package_capabilities.py
```

`source_manifest.json` hashes the bundled source and evidence and records the
toolchain. The packaging script verifies the frozen version-0.2 archive digest,
the snapshot/oracle association, test counts and every new ZIP entry. The
source and capability bundle is `output/catalan_native_capabilities_v0.3.0.zip`
with a neighboring SHA-256 file. The bundle contains source, tests, examples,
docs, scripts and this capability record; historical report assets and the
89 MB version-0.2 archive remain separate artifacts.
