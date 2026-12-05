# Re-certification for Paper A (2026-12-04)

Git HEAD is in `git_head.txt`. Dirty files under `src/` at run time are in `src_dirty.txt`.

| Check | Command | Result |
|---|---|---|
| v2 unit tests | `python -B experiments/default-theory-v2/certify_delaunay.py --test-only` | OK (4 tests; precision/subdivision nesting verified), 51 s |
| Exact rational masks (v2 sources) | `python -B experiments/default-theory-v2/check_masks_v2.py` | PASS: 27 masks, 243 oriented adjacency cases, 243 birth-corner identities; no floating point |
| v2 certificate (80 digits) | `certify_delaunay.py --output .../v2-delaunay-and-bounds.json` | Identical to the frozen `experiments/default-theory-v2/delaunay-and-bounds-certified.json` apart from timestamp/environment, 83 s |
| v1 certificate | `experiments/default-theory-v1/certify.py --output .../v1-map-constants.json` | OK, U* < 30.8572703504… (historical loose constants) |

## Constants Paper A may quote (outward-rounded)

- Area Jacobian J = 4π/(15√3) ≈ 0.483680 (enclosure width ~1e-79)
- j ≥ 0.615627, K ≤ 0.785671; κ_max ≤ 1.276212 (< √3)
  - Note (2026-12-05): the paper prints K ≤ 0.7856702 (`\Kval`), the certified upper bound
    `metric_upper_K.upper` = 0.78567018317… rounded up at 7 digits. With 6 digits (0.785671),
    64K²/24 = 1.6460771 exceeds U = 1.646074, so the printed numbers would not reproduce U;
    with 0.7856702, 64K²/24 = 1.6460738 ≤ 1.646074. The 6-digit value above is kept as the
    historical record of this run.
- Normalized true-cell area: L ≥ 0.705025, U ≤ 1.646074
- Linearized equilateral angle ≤ 72.7672°
- All-level A4 strict spherical Delaunay: certified (True); deep spherical angle ≤ 90.1385°
- Pentagon b_∞ ∈ [0.89042570, 0.89042571]; c_pent ≥ 0.0693008
- b_L at L4: 0.8906998 (it matches the observed minimum normalized area at A4 L4, 0.8906998)

## To scrutinize while drafting the proofs
1. Theorem 3's formula with (c₋, c₊) = (j, K): L = 15(1−cos(j/2)) = 0.7050 and U = 64K²/24 = 1.6461. The normalization of the intrinsic metric must be consistent with h_w.
2. The logic of the Delaunay certificate: outer zone k ≥ 5, inner cone h ∈ [0, 1/8], finite levels w = 0–2. Every regime boundary must be covered.
3. The pentagon CV floor uses Cauchy–Schwarz over the 12 pentagons. It needs b_L < 1 and the mean area fixed at 1.
