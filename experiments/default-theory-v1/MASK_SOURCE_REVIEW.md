# Link from the frozen exact lattice reconstruction to current sources

2026-10-30. The frozen `experiments/proofs/check_intrinsic_masks.py`
pins the exact `src/hex_a3.rs` and `src/hex_geometry.rs` bytes at commit
`430a13d`. This was verified by hashing `git show` output; their hashes are
728a56a7209bc8da7204574ffb78976375a216201b20044264ada215b41a1423 and
f0d8bcd9cc5d4c945a52c11cb2afc4e8bf4973eaaad15f98e9fab97e94841e22.
The previous certificate is preserved unchanged with those original pins.

The complete diff from that commit to the current working sources was
inspected, including the preceding default change `e0e8bf5` and this block's
prepared-root frame cache. Changes in the two pinned files are confined to:

- The `hex_slice_dice` module declaration, `SliceDice` policy enum and its
  domain error variant.
- Optional root-map state: formerly no field, then `slice_apices`, now
  `slice_frames`, with initialization to None and the selected-policy setup.
- `materialize` selecting the existing `intrinsic_site` lattice lift for
  `SliceDice` as well as `Intrinsic`.
- `intrinsic_site` dispatching its final, already-folded root coordinates
  to the slice-and-dice map for that policy; the normalized-affine branch
  remains the historical branch.

No child mask, elementary integer table, adjacency branch, address fold,
birth/retained corner rule, or one-crossing rule changed in either file.
In particular all reconstructed arithmetic and the parsed A13 tables are
unchanged. The additional terminal spherical map does not change the exact
equilateral lattice proof. The original source pin mismatch is real and
must not be suppressed or described as a passing current-source execution.

`check_current_masks.py` therefore imports the exact frozen reconstruction,
supplies only the two explicitly reviewed current SHA256 pins, runs every
original assertion, and records both old/current identities and output in
`current-mask-certificate.json`. It rejects any further source drift before
checking the reconstruction. This provides a current companion without
editing the old proof artifact or old studies.

The independent CPU worker had already reviewed the narrow cache diff and
flagged the stale pins. The theory/report worker additionally reviewed the
complete pinned-commit-to-working-tree diff and created this companion.
These are AI code reviews and a finite rational certificate, not a Rust
parser, an interval run of native floating-point queries, or a global
spherical Delaunay theorem.
