# Stable native configuration IDs

Persist a configuration snapshot beside native IDs, tensor documents and model
provider caches. Replay that snapshot when exchanging them between platforms.
The procedural `paper`, `analytical` and `icosahedral` constructors are recipes
evaluated by the current Rust target and math library; a matching recipe name
alone does not promise identical coordinate bits or configuration IDs. Existing
IDs and fingerprint domains have not changed. To migrate an existing cache,
export its original grid's snapshot before moving the cache, then import that
snapshot on the destination. An ID alone cannot recover its original mesh. The
three historical test fixtures cover only their recorded configurations.

```rust
use catalan_dggs::native::{Limits, NativeGrid};

// Given the original `grid`:
let snapshot = grid.configuration_snapshot()?;
std::fs::write("grid-configuration.json", serde_json::to_vec_pretty(&snapshot)?)?;

// On the destination:
let snapshot = serde_json::from_slice(&std::fs::read("grid-configuration.json")?)?;
let grid = NativeGrid::from_configuration_snapshot(&snapshot, Limits::default(), 960)?;
```

The strict `catalan-dggs/native-configuration` profile has version `1`. It records
the historical identity scheme, configuration hash, family and composite
aperture, surface kind and exact radius, hex geometry policy, ordered vertices
and ordered triangular faces. Every coordinate and radius is encoded as exactly
16 lowercase hexadecimal digits representing its IEEE 754 binary64 bits;
negative zero is preserved. Face indices remain unsigned integers. Object key
order and JSON whitespace do not affect the identity. Vertex and face order do.

Replay validates the profile version and structure, finite coordinates, valid
surface and family, geometry policy, unit sphere and closed oriented mesh. It
recomputes the existing SHA-256 identity from the reconstructed data and rejects
a mismatch. It does not accept a claimed hash as authority or round coordinates
to make distinct meshes share an ID. The snapshot's hex geometry version names
are `interpolating-v1`, `intrinsic-equilateral-gnomonic-v1`,
`slice-dice-primal-v1` (the default grid) and `smooth-catalan`; triangular grids
require `null`. The rejected calibration policy is available only under its
existing experimental feature.

The importing process chooses its own `Limits` and `max_faces`; the document
cannot raise them. Vertex count must fit `max_sites`; face count must fit
`max_faces`; three times the sum of vertex and face counts must fit `max_visits`.
These checks run before allocating the reconstructed mesh. Export applies the
same site and scalar budgets. A CLI or service parsing untrusted JSON should
also bound the input byte count before parsing: the Rust API accepts an already
parsed `serde_json::Value`. Lookup acceleration structures are rebuilt using
the existing bounded constructors and are not part of the snapshot identity.

The guarantee covers replayed base coordinate bits, face order, configuration
IDs and exact integer topology. Later spherical geometry calculations still use
the destination runtime's floating-point functions; snapshot replay does not
make every derived polygon or area bit-identical across targets. Different
versions of the geometry algorithms must introduce a new policy or identity
domain when their meaning changes.

The reproduced host/WASM probe found identical seed coordinates, face order and
authalic radius, followed by seven differing paper R0 coordinate components and
438 differing R2 components. This isolates the first divergence to the
slice-and-dice floating-point inversion, including transcendental calls. R2 also
differs at 261 vertices away from seed corners, so merely preserving exact
corners cannot provide portability. All three checked-in historical snapshots
replay their original IDs and coordinate bits in both Windows native Rust and
Rust WASM under Node. This is independent-runtime evidence; no Linux execution
is claimed. See the [reproduction and captured evidence](../experiments/provider-contract-v0.8/identity/README.md).
