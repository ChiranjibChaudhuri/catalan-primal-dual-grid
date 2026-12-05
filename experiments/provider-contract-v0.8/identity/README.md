# Native identity portability evidence

The native configuration hash intentionally fingerprints exact ordered mesh
bits. A Rust Windows versus Rust `wasm32-unknown-unknown` probe demonstrates why
procedural floating-point construction is not a portable serialization format.
The initial investigation used the unchanged historical constructors and hash.
The committed reproduction also validates the exact-bit snapshot replay added
for exchanging IDs.

`comparison.json` records seven differing R0 coordinate components and 438
differing R2 components, with identical seeds, radii, face indices and order.
The R2 native ID is `9f7396e63e2b12650a6adc01a220bfd6def14a58a664da950081f20df0a1b75b`;
the independently compiled WASM construction produces
`d2f4a5b715564a4f65223361f9177383db5ece7189737b56e697670fdde1a1af`.
No float quantization, coordinate change or historical ID replacement was used.

The probe then replays the triangle R0, interpolating hex R2 and intrinsic hex
R0 fixtures. Node independently asserts their three literal historical IDs,
every saved vertex bit, and every face index/order. All agree with native Rust.
`native.json` and `wasm.json` preserve the full captures. `provenance.json`
records the source SHA-256 values, compiler, Node, host and repository head;
the working tree source hashes identify this uncommitted implementation.

Run from the repository root:

```text
python experiments/provider-contract-v0.8/identity/reproduce.py
```

Python, Cargo, Node and the installed `wasm32-unknown-unknown` Rust target are
required. Cargo dependencies must already be cached (`--offline`). The script
creates its build package below `target/research/` and writes fresh evidence to
`target/research/native-identity-replay/`. Pass `--output DIRECTORY` to select
another destination. Checked-in captures were generated with the explicit
output path for this directory. The script never builds or calls a GPU backend.

This run was Windows host versus WASM in Node. It is not Linux test execution,
nor a claim that all later geometry arithmetic is bit-identical. Replay
establishes the saved base, identity and integer topology contract. See
[the migration and API contract](../../../docs/STABLE_IDS.md).
