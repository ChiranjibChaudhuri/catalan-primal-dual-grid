# Independent review probes

Preserved independent reviewer source, compiled and rerun against the final
version-0.4 library. Run from the crate root:

```text
cargo run --locked --quiet --manifest-path experiments/dggal-parity-v0.4/review-probe/Cargo.toml --target-dir target --bin geometry-probe
cargo run --locked --quiet --manifest-path experiments/dggal-parity-v0.4/review-probe/Cargo.toml --target-dir target --bin validation-order
```

The geometry probe checks 182 maximum-level ordinal/reciprocal-neighbor samples
across 26 accepted configurations and 1,504 sampled extents. These are samples,
not exhaustive audits across all levels. Its regular-grid lines demonstrate
opaque metadata acceptance; it does not certify physical coordinate validity.
It also reports the known nonblocking encoder preflight limitation.

The validation-order probe proves malformed late-selected property data and
aggregate payload-budget failures are rejected before geometry: valid data
reaches the deliberately constrained geometry cache and fails there instead.
Outputs are preserved in the adjacent text files.
