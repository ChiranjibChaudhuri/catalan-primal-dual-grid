# Theory v2 exact-real distortion, all-level Delaunay, and mask certificates

Companion evidence bundle extending `experiments/default-theory-v1/` without
modifying any frozen v1 or manuscript files under `paper/` or
`experiments/default-theory-v1/`.

## Reproduction

Run from the repository root with bytecode generation disabled (`-B`; both
scripts also set `sys.dont_write_bytecode = True`):

```text
python -B experiments/default-theory-v2/certify_delaunay.py --test-only
python -B experiments/default-theory-v2/certify_delaunay.py
python -B experiments/default-theory-v2/check_masks_v2.py
```

Outputs:

- `delaunay-and-bounds-certified.json`: 80-digit directed Decimal interval
  certificate over the full parameter rectangle `[0, 1] x [0, pi/5]` (default
  subdivision `--ns 32 --nu 96`, 3,072 boxes; symmetric in `u <-> -u`).
- `current-mask-certificate-v2.json`: exact rational lattice mask certificate
  re-running the frozen `experiments/proofs/check_intrinsic_masks.py`
  against the reviewed v2 Rust sources (`src/hex_a3.rs`, `src/hex_geometry.rs`).
- `MASK_SOURCE_REVIEW_V2.md`: source-diff review from manuscript commit
  `d19c145` to the v2 Rust sources, hashed in `current-mask-certificate-v2.json`.

## Key certified bounds (`--precision 80 --ns 32 --nu 96`)

All bounds below are outward-rounded exact-real enclosures (zero sampled point
maxima), verified with unit tests covering low-ambient-precision straddling
intervals and strict dyadic subdivision/precision nesting:

| Quantity | Certified bound | Notes |
|---|---|---|
| Bi-Lipschitz singular values | `j >= 0.615627`, `K <= 0.785671` | vs v1 `j >= 0.1422`, `K <= 3.4017` |
| Max anisotropy | `kappa_max <= 1.276212` | `<< sqrt(3) > 1.732050` |
| Worst-case linearized equilateral angle | `alpha_max <= 72.7672 deg` | `<< 90 deg`, all planar orientations (`a in {3, 4, 7, 13}`) |
| Normalized Voronoi area bounds | `L >= 0.705025`, `U <= 1.646074` | `U/L <= 2.3348` (~349x tighter than v1 `[0.0379, 30.86]`) |
| Scaled Hessian bound | `M_cone <= 0.670762` | outer cutoff `k0 = 5`, deep threshold `w0 = 3` |
| All-level Aperture-4 Delaunay (`w >= 0`) | Certified (`True`) | finite levels `w = 0, 1, 2` + 25 inner-cone triangles on `h in [0, 1/8]` + outer zone `k >= 5` |
| Deep orientation & spherical angle | `det > 0`, `alpha_sph <= 90.1385 deg < 120 deg` | rules out branch points (global degree-1 embedding) |
| Aperture-4 pentagon asymptotics | `b_inf in [0.89042570, 0.89042571]`, `c_pent >= 0.06930086` | `lim inf_{w -> inf} 2^w CV_w >= c_pent` |

### Exact finite-level Aperture-4 pentagon area ratios and CV floors

Computed from exact spherical pentagon excess `b_L` and the Cauchy-Schwarz
variance lower bound `CV_L >= sqrt(12 / (N_L - 12)) * (1 - b_L)` (rather than
substituting the asymptotic `b_inf` at finite `L`), with every printed bound
strictly outward-rounded:

| Level | `N_L = 30 * 4^L + 2` | Exact normalized pentagon area `b_L` | Exact `CV_L` lower bound |
|---|---:|---:|---:|
| `L0` | 32 | `[0.962519, 0.962520]` | `>= 0.029032` |
| `L1` | 122 | `[0.908078, 0.908079]` | `>= 0.030360` |
| `L2` | 482 | `[0.894817, 0.894818]` | `>= 0.016806` |
| `L4` | 7,682 | `[0.890699, 0.890700]` | `>= 0.004323` |
| `L8` | 1,966,082 | `[0.890426, 0.890427]` | `>= 0.0002707` |
| `L12` | 503,316,482 | `[0.890425, 0.890426]` | `>= 0.00001691` |

## Scope notes

- All inequalities in `certify_delaunay.py` concern exact-real arithmetic on
  the canonical 60-face pentakis seed with the slice-and-dice map `M_s`.
- Global degree-1 orientation-preserving strict spherical Delaunay is certified
  for Aperture 4 at every level `w >= 0`. For apertures `3, 7, 13`,
  `kappa_max < sqrt(3)` and `alpha_max < 73 deg` certify interior
  (non-root-edge-straddling) triangles at deep levels; root-edge straddling
  hinges are not yet interval-certified for `a in {3, 7, 13}`.
- `check_masks_v2.py` certifies all 27 oriented similarities, 243 oriented
  adjacency cases, and 243 birth-corner identities in exact rational arithmetic
  against the pinned v2 Rust sources.
- Binary64 runtime execution is verified separately by the Rust test suite and
  mutation checks, not by these exact-real/exact-rational scripts.
