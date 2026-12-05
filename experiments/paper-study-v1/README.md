# Geometry and public-data study, 30 October 2026

This directory retains actual measured artifacts for the approved paper block.
The original [protocol](PROTOCOL.md) was locally hashed before current-study
runs. It is not an external preregistration. The
[direct class-I addendum](protocol-addendum-direct-gc.md) was recorded after
the original21-grid study had begun, before that supplementary comparison's
implementation/results. It added eight unique configurations; two comparisons
reuse original grids. Earlier repository experiments remain exploratory.

## Evidence

- `geometry-results.json`:21 original complete grids plus the direct-comparison
  records;29 unique complete configurations /191,398 site-area records in total.
- `grids/`:pickle-free NPZs, native/official exports and direct class-I sets.
  NPZ `areas` are independent nearest-generator Voronoi steradians; `native_areas`
  is the native or official boundary geometry, explicitly distinct for H3.
- `defect-results.json`:all104 requested aperture/policy/level populations,
  retaining all1,248 pentagons through level12 and any query errors (zero here).
- `geometry-source-manifest.json`:82 input/source/output hashes and environment.
- `base-catalan-k1-reference.json`:exact-byte base export for the optional k1
  interval certificate. The k4 certificate uses the complete base in the defect
  artifact. The certificates enclose exact-real normalization of stored dyadics,
  conditional on the stated global atlas/refinement hypotheses.
- `application-results.json`:nine completed six-epoch,457-parameter fits and
  three failed execution attempts; selected epochs, every seed and baselines.
- `application-provenance.json` and `application-source-manifest.json`:real
  WeatherBench2 ERA5 URLs/byte hashes, preprocessing, masks, splits and source
  identities. Raw/reprocessed data/checkpoints remain under ignored target.
- `application-diagnostics/`:artifact audit, captured CUDA memory-pressure PTX,
  successful fresh-context replay, and the original executed trainer.
  Canonical trainer housekeeping was added after the recorded fits; both source
  identities and that execution boundary are disclosed. No full nine-fit rerun
  with that later housekeeping is claimed.

The nearest-observed-source baseline(3.0065K) beats all neural fits. Mean test
RMSEs are5.3808/5.3890/5.4541K for intrinsic/legacy/H3. These descriptive optimizer
repetitions do not establish a learning advantage or a causal grid effect.
Intrinsic avoids the measured deep pentagon decay; legacy wins some aperture4
CV comparisons. Neither result is omitted.

## Reproduction

Use a fresh checkout or separate worktree to preserve the archived output
bytes. Global host analysis used Python3.13.5, NumPy2.3.5, SciPy1.15.3,
H3 Python4.4.2/C4.4.1 and numcodecs0.16.5. The isolated GPU environment pins
tinygrad0.14.0 and NumPy2.2.6. Exact versions and Rust compiler identity are in
the manifests. Commands below are the Windows execution paths used here.

```powershell
cargo build --release --example paper_grid_export --example paper_defect_export
python -m unittest discover -s experiments/paper-study-v1 -p test_geometry.py
python experiments/paper-study-v1/geometry.py
python experiments/proofs/check_intrinsic_masks.py
python experiments/proofs/certify_base_constants.py
python experiments/paper-study-v1/prepare_application.py
target/tinygrad-venv/Scripts/python experiments/paper-study-v1/train_application.py
python experiments/paper-study-v1/figures.py
```

`geometry.py` reuses existing native/H3 JSON exports if present, then
recomputes independent metrics; that cache behavior is part of its manifest.
To reproduce native generation rather than reuse cached exports, use a fresh
destination checkout without those generated cache files. Linux binary paths
need their normal no-`.exe` spelling in these study scripts. Also see the
documented native-v1 procedural-base fingerprint portability limitation.

The optional ordered consumer operators are evaluated in the separate
[model-equivalence study](../model-equivalence-v0.7/NOTES.md). This ERA5
application uses ordinary isotropic HexConv, not that private model or its
hierarchy. Kernel equivalence and application task accuracy are different
experiments.
