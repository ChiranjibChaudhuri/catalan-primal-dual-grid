# Link from the frozen exact lattice reconstruction to Theory v2 sources

The frozen `experiments/proofs/check_intrinsic_masks.py` pins the exact
`src/hex_a3.rs` and `src/hex_geometry.rs` bytes at commit `430a13d`:

- `src/hex_a3.rs`: `728a56a7209bc8da7204574ffb78976375a216201b20044264ada215b41a1423`
- `src/hex_geometry.rs`: `f0d8bcd9cc5d4c945a52c11cb2afc4e8bf4973eaaad15f98e9fab97e94841e22`

The v1 companion (`experiments/default-theory-v1/MASK_SOURCE_REVIEW.md` and
`experiments/default-theory-v1/current-mask-certificate.json`) reviewed all
changes from commit `430a13d` through manuscript commit `d19c145`:

- `src/hex_a3.rs`: `360f15572a7924755e6f1328352ce0ef243c82a3382602b78a02dd831a2a8a57`
- `src/hex_geometry.rs`: `9215e9cc7f314916b9cbb12a5ced0b19699c94d4abeb3507821668673b4c1d9d`

Both the frozen proof artifact and the v1 companion remain unchanged.

## Reviewed v1 -> v2 source diff (`HEAD` `d19c145` to working tree)

The complete diff `git diff HEAD -- src/hex_a3.rs src/hex_geometry.rs` was
inspected, yielding the v2 pinned SHA-256 hashes:

- `src/hex_a3.rs`: `406faa5cc3f50122267cbab17f7f5b6df2f0e4fa185c87aa6e21ac0bf825f34f`
- `src/hex_geometry.rs`: `1c6ce661fc5d5c63c08cf3555046ee4d19ac9736e15e3a2d5f7e80b09d075536`

Changes in `src/hex_a3.rs` are confined to:

- Precomputing `face_counts: Arc<[u64; 31]>` on `HexA3` so `face_count` looks up
  checked powers directly without recomputing `checked_pow`.
- Replacing the heap-allocated `BTreeMap` `A4Cache` in Aperture-4 vertex and
  edge indexing (`vertices_four`, `edge_rank_four`, `edge_ends_four`,
  `edge_start_four`, `children`) with a zero-allocation bottom-up stack state
  machine (`advance_vertices_four`, `advance_four`, `face_state_four`, and
  iterative `vertices_four` / `edge_ends_four` / `edge_start_four`) implementing
  the identical Aperture-4 vertex, interior-edge, and boundary-edge recurrences.
- Updating `materialize` to compute spherical circumcenters via the
  cancellation-free tangent-frame `crate::hex_metric::circumcenter` helper and
  to enforce the strict empty-circumcircle Delaunay guard using scale-invariant
  relative squared-chord separation
  (`distance - radius <= 256.0 * f64::EPSILON * (distance + radius)`).

Changes in `src/hex_geometry.rs` are confined to:

- Dropping the removed `&mut A4Cache::default()` argument at the
  `edge_start_four` call site in `intrinsic_site`.
- Adding direct $O(w)$ planar barycentric warm-start descent
  (`intrinsic_warm_start`, `descend_non_nested`, and `invert_intrinsic`) for
  `SliceDice` and `Intrinsic` geometries across apertures `{3, 4, 7, 13}`, using
  the existing `intrinsic_columns` masks and `edge_unchecked` adjacency with
  fallback to coarse-to-fine descent if a point falls outside chart tolerance.

## Invariance of the exact rational lattice certificate

No child mask, elementary integer weight table (`A13_WEIGHTS`,
`intrinsic_columns`), oriented adjacency branch, address fold, birth/retained
corner rule, or one-crossing rule changed in either file. Every exact rational
assertion in `experiments/proofs/check_intrinsic_masks.py` (27 oriented
similarities, 243 oriented adjacency cases, and 243 birth-corner identities)
therefore holds unchanged against the v2 sources.

`check_masks_v2.py` imports the frozen reconstruction script without modifying
it, pins the two reviewed v2 SHA-256 hashes (rejecting any further source drift
before running), executes every original exact rational assertion, and writes
`current-mask-certificate-v2.json` together with the SHA-256 of this review.

## Addendum: `685477f` -> working tree (`SmoothCatalan` geometry wiring)

The complete diff `git diff 685477f -- src/hex_a3.rs src/hex_geometry.rs` was
inspected, yielding the updated pinned SHA-256 hashes:

- `src/hex_a3.rs`: `ba579b8663d3cf622ca208d9dcaf8f662071e7155de8676b0a56d9a2d6c22b1e`
- `src/hex_geometry.rs`: `759e13a104e2d5ac039839e5b57119134eb81de6a9bfdacc5bd1a0489b6daefd`

Changes are strictly confined to wiring the `HexGeometry::SmoothCatalan`
realization policy:

- `src/hex_a3.rs`: adds the `HexGeometry::SmoothCatalan` enum variant, the
  `smooth_frames: Option<Arc<[slice_dice::SmoothCatalanFace]>>` field on
  `HexA3` (initialized to `None`), and includes `HexGeometry::SmoothCatalan`
  in the `intrinsic_site` match arm inside `materialize`.
- `src/hex_geometry.rs`: dispatches `HexGeometry::SmoothCatalan` in
  `intrinsic_face_point` (`smooth_catalan_face_point`), `intrinsic_warm_start`
  (`smooth_catalan_face_bary`), and `with_geometry` (`smooth_catalan_frames`).

Zero child masks (`intrinsic_columns`, `A13_WEIGHTS`, `A13_CENTER`,
`A13_PERM`), oriented adjacencies (`edge_unchecked`, `fold_intrinsic`), or
birth-corner identities (`vertices_unchecked`, `vertices_four`) were altered.
All 27 masks, 243 oriented adjacency cases, and 243 birth-corner identities
therefore remain 100% invariant.

## Scope

This document is a source-diff review accompanying a finite exact rational
lattice certificate. It is not a formal Rust parser or a binary64 execution
proof; floating-point runtime behavior is verified separately by the Rust test
suite and mutation checks, while exact-real distortion bounds and the all-level
Aperture-4 global Delaunay proof are certified in `certify_delaunay.py`.
