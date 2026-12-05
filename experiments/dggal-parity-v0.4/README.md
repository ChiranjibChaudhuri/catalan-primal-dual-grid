# Native DGGAL-context capability verification, version 0.4.0

Historical release: use `output/catalan_native_parity_v0.4.0.zip` (historical release archive, not included in this repository) to reproduce
these versioned workflows once the current crate has advanced. Its capture,
guard and package scripts reject other crate versions before writing records.

The [technical comparison](../../docs/DGGAL_PARITY_0_4.md) maps all 58 public
DGGRS methods and the 12 reference CLI workflows. This release adds native
numeric IDs, reciprocal neighbor slots, CRS extents, tensor encoding/slicing
and capability discovery, with geometry and text identities preserved.

`reference_inventory.json` records the pinned DGGAL revision/source hash and
the 58 method names independently extracted from `src/dggrs.ec`. The optional
private GeographicLib helper is excluded. The machine-readable native mappings
are `docs/dggal-method-map.json`, embedded in the library/CLI.
Independent review probes and output are retained in `review-probe`.

`capture.py` executes actual release CLI workflows on eight configurations:
paper-base R=0 triangle, intrinsic hex apertures 3/4/7/13 and grouped powers
9/49/169. Each capture checks capability discovery, numeric ID conversion,
reciprocal slots, both CRS axis orders, a complete time/band tensor encoding
and selected slice, plus a complete numerical audit of level 1. Raw inputs,
outputs and per-configuration summaries are retained under `fixtures` and
`summary.json`. Captured workflows complement tests; they are not performance
benchmarks or proofs about untested levels.

New tests are `native_interop`, `native_tensor` and `parity_cli`. Logs for the
full test suite, doctest, release stress, formatting and strict all-feature
Clippy are `docs/validation/native_0_4_*.txt`. The work/review record is
`docs/PROGRESS_0_4.md`. All tests verify native behavior; no DGGAL runtime is
installed or invoked by the implementation or verification scripts.

Final results: **150 routine tests, one doctest and one release stress test
passed**, plus formatting and strict Clippy. All eight captured configurations
passed, including complete level-1 audits over 7,874 cells. Review probes passed
182 maximum-level identity/topology samples and 1,504 sampled extents. The
reviewer's delimiter-name CLI finding was fixed with an observed failing and
then passing regression. One minor remains: the encoder can encounter a hex
geometry budget before reporting an obviously invalid scalar payload; it
remains bounded and returns no successful output.

Reproduce from the crate root using Rust and Python 3.11+ (stdlib only):

```text
cargo test --locked --all-targets --all-features
cargo test --locked --doc
cargo test --locked --release --test stress -- --ignored
cargo fmt --check
cargo clippy --locked --all-targets --all-features -- -D warnings
python experiments/dggal-parity-v0.4/capture.py
python experiments/dggal-parity-v0.4/verify_historical_guards.py
python experiments/dggal-parity-v0.4/package_release.py
```

`source_manifest.json` records toolchains and SHA-256 hashes for bundled source
and evidence. `output/catalan_native_parity_v0.4.0.zip` contains the source and
these records, excluding build products and historical report assets. A
neighboring SHA-256 file identifies the new bundle. Packaging verifies every
ZIP entry and, when present locally, the two frozen earlier archives:

- Version 0.2 research: `catalan_hex_research_v0.2.0.zip`,
  `06fb2dd0f1a3d5540fc879ac9821b1a113daf7b58abb45cfb55c5afc6c218f6f`.
- Version 0.3 capabilities: `catalan_native_capabilities_v0.3.0.zip`,
  `cf1b20d5096fe66c5837fba80a73c7103560fe3628daf023df3e814ffcd435b6`.

Historical versioned source manifests describe their corresponding frozen
archives, not the current working tree. The earlier snapshot/package runners
reject other crate versions before rewriting versioned records.
