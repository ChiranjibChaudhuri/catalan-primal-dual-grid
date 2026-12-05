# Theory v3: $I_h$-Symmetric $C^1$-Smoothed `SmoothCatalan` Certificate

Companion evidence bundle for the closed-form, $I_h$-symmetric,
$C^1$-seam-smoothed, area-optimized analytic spherical map `SmoothCatalan`
(`src/smooth_map.rs`), extending `experiments/default-theory-v2/` without
modifying any frozen v1 or manuscript artifacts.

## Mathematical Construction

On any Pentakis Dodecahedron root triangle $[B, A, C]$ ($B$ = degree-5
icosahedral apex with spherical angle $72^\circ$, $A, C$ = degree-6
dodecahedral vertices with spherical angles $60^\circ$), let $(u, v, w)$ be
barycentric coordinates ($u + v + w = 1$), with apex radial coordinate
$s = v + w = 1 - u \in [0, 1]$, reflection-antisymmetric coordinate
$t = (w - v)/s \in [-1, 1]$ for $s > 0$, and $\bar{q} = 1 - t^2 \in [0, 1]$.
With $E_{\text{sum}} = \frac{A + C}{2}$ and $E_{\text{diff}} = \frac{C - A}{2}$,

$$P_\theta(s, t) = (1 - s)\,\tilde{\alpha}(s, \bar{q})\,B + s\big(1 + \bar{q}\,\eta(s, \bar{q})\big)\,E_{\text{sum}} + s t\,E_{\text{diff}}, \qquad \Phi_\theta(s, t) = \frac{P_\theta(s, t)}{\|P_\theta(s, t)\|}$$

(and $\Phi_\theta(1, 0, 0) = B$ at $s = 0$). Equivalently, in the positive
vertex basis $(B, A, C)$,

$$P_\theta(u, v, w) = u\,\tilde{\alpha}(s, \bar{q})\,B + v\big(1 + (1 + t)\eta(s, \bar{q})\big)\,A + w\big(1 + (1 - t)\eta(s, \bar{q})\big)\,C.$$

- **Zero transcendental functions:** `SmoothCatalanFrame::inverse` evaluates
  only Horner polynomials in $(s, \bar{q})$ plus `Vec3::normalize()`.
- **Global bi-Lipschitz homeomorphism & $C^{1,1}_{\text{loc}}(P \setminus \mathcal{V}_{12})$ diffeomorphism:**
  All three barycentric weight factors are certified strictly positive across
  the entire domain ($\tilde{\alpha} \ge 0.922889$, $1 + (1 + t)\eta \ge 1.009947$,
  $1 + (1 - t)\eta \ge 1.000000$, $\|P_\theta\|^2 \ge 0.819008$, orientation
  determinant $\ge 0.463886$), mapping every Pentakis face bijectively onto its
  spherical triangle. Combined with exact $C^1$ seam orthogonality across all 90
  open Pentakis edges (`AC`, `BA`, `BC`) and exact conformality at all 20
  degree-6 dodecahedral vertices ($\kappa(A) = \kappa(C) = 1$, exact isotropic
  scale $\sigma_{\min} = \sigma_{\max} = \frac{87}{125} = 0.696$ to $< 10^{-77}$),
  $\Phi_\theta : P \to S^2$ is a global orientation-preserving bi-Lipschitz
  homeomorphism and a $C^{1,1}_{\text{loc}}$ diffeomorphism everywhere outside
  the 12 degree-5 icosahedral apices $\mathcal{V}_{12}$.
- **Apex cone geometry at $B$:** Because 5 flat equilateral $60^\circ$ wedges
  ($300^\circ$) map onto $360^\circ$ around each degree-5 apex $B$, any map
  that is $C^1$ up to the closed apex $B$ with invertible $d\Phi(B)$ faces a
  hard geometric obstruction ($\kappa(B) = \sqrt{3}\tan 36^\circ \approx 1.2584$
  and a mandatory $11.35^\circ$ seam kink on $BA$ and $BC$). Using the
  1-homogeneous conical $(s, t)$ representation eliminates all 90 open-seam
  kinks, breaks below $\kappa_{\max} \le 1.233900 < 1.2584$, and enables an
  **all-aperture ($a \in \{3, 4, 7, 13\}$) all-level ($w \ge 0$)** global
  Delaunay proof.
- **Exact rational parameters $\theta \in \mathbb{Q}^{17}$:** All 17 free
  shape parameters share exact denominator `1000` (verified programmatically
  against `SMOOTH_CATALAN_DENOMINATOR` and `SMOOTH_CATALAN_NUMERATORS` in
  `src/smooth_map.rs`):
  `[5, 141, -124, 3, -32, 30, 14, -16, 360, -49, 29, 47, 217, -44, -4, -192, -14] / 1000`.

## Reproduction

Run from the repository root with bytecode generation disabled (`-B`; the
script also sets `sys.dont_write_bytecode = True`):

```text
cargo test --test smooth_map
cargo clippy --test smooth_map --lib -- -D warnings
python -B experiments/default-theory-v3/certify_smooth_catalan.py --test-only
python -B experiments/default-theory-v3/certify_smooth_catalan.py
```

Outputs:

- `smooth-catalan-certified.json`: 80-digit directed Decimal interval
  certificate over an exact adaptive dyadic quadtree partition of the symmetry
  half-triangle $(s, t) \in [0, 1] \times [0, 1]$ (4,536 leaf boxes, base
  $12 \times 12$, finest effective resolution $192 \times 192$, exact rational
  area sum verified equal to `1`), plus global homeomorphism, 90-seam $C^1$,
  20-vertex degree-6 conformality, finite-level pentagon $b_L$ / CV floors, and
  the complete all-aperture ($a \in \{3, 4, 7, 13\}$) all-level ($w \ge 0$)
  global degree-1 strict spherical Delaunay proof.

## Head-to-Head Comparison: Theory v3 (`SmoothCatalan`) vs Theory v2 (`SliceDice`)

### 1. Certified 80-Digit Directed-Interval Exact-Real Bounds

All bounds below are strictly outward-rounded exact-real enclosures (zero
sampled point maxima), verified under low ambient precision
(`localcontext(prec=7)`), bit-for-bit `FastInterval` vs `iv.Interval` parity,
and strict dyadic subdivision/precision nesting (64-digit coarse enclosing
96-digit fine):

| Quantity | Theory v2 (`SliceDice`) | Theory v3 (`SmoothCatalan`) | Improvement |
|---|---|---|---|
| Global homeomorphism weight positivity | N/A (piecewise trig chart) | **`at >= 0.922889`, `1+(1+t)eta >= 1.009947`, `1+(1-t)eta >= 1.000000`** | Global bi-Lipschitz homeomorphism certified |
| 90-seam $C^1$ tangential normal derivative | $O(1)$ kink (~`4.37e-2` jump) | **`AC <= 1.49e-78`, `BA/BC <= 1.26e-77`** | Eliminates all 90 seam kinks |
| 20 degree-6 vertices $A, C$ conformality | Seam kink at $A, C$ | **`kappa - 1 <= 1.93e-77`, `\|s - 0.696\| <= 8.79e-78`** | Exact $C^{1,1}_{\text{loc}}(P \setminus \mathcal{V}_{12})$ |
| Metric lower singular value `j` | `>= 0.615627` | **`>= 0.626312`** | +1.74% tighter lower bound |
| Metric upper singular value `K` | `<= 0.785671` | **`<= 0.774232`** | -1.46% lower upper bound |
| Max anisotropy `kappa_max` | `<= 1.276212` | **`<= 1.233900`** | -3.32% (`<< sqrt(3) > 1.732050`) |
| Worst-case linearized equilateral angle `alpha_max` | `<= 72.7672 deg` | **`<= 70.9316 deg`** | -1.84 deg closer to `60 deg` |
| Normalized Voronoi area lower bound `L` | `>= 0.705025` | **`>= 0.729509`** | +3.47% tighter |
| Normalized Voronoi area upper bound `U` | `<= 1.646074` | **`<= 1.598491`** | -2.89% tighter |
| Certified Voronoi area spread `U / L` | `<= 2.3348` | **`<= 2.1912`** | -6.15% tighter (-10.8% excess over 1) |
| Normalized area Jacobian `J / J_0` | `1.000000` (exact) | `[0.958176, 1.027503]` (`J_max/J_min <= 1.072352`) | Nearly equal-area (RMS CV ~`0.0013`) |
| Aperture-4 pentagon asymptotic `b_inf`, `c_pent` | `b_inf in [0.890425, 0.890426]`, `c_pent >= 0.069300` | **`b_inf in [0.912985, 0.912986]`, `c_pent in [0.055032, 0.055033]`** | **-20.59% less pentagon area defect & CV floor** |
| Scaled Hessian / cone derivative bounds | `M_cone <= 0.670762` (`k0 = 5`) | `M_cone <= 2.336553`, `M_corot <= 2.084470`, `M_rad <= 1.037023` (`k0 = 14`, `K_cone = 17`) | Universal $C^{1,1}$ outer + rotated inner cone |
| Strict spherical Delaunay (`w >= 0`, degree-1) | **Aperture 4 only** (seam kinks block $a \in \{3, 7, 13\}$) | **ALL FOUR APERTURES `a in {3, 4, 7, 13}` (`True`)** | Complete universal multi-aperture proof |
| Deep max spherical angle (`h <= h_star`) | `<= 90.1385 deg < 120 deg` (A4) | **`<= 90.0215 deg < 120 deg`** (all $a \in \{3, 4, 7, 13\}$) | Global degree-1 embedding certified |

### 2. Exact 80-Digit Finite-Level Aperture-4 Pentagon Area Ratios $b_L$ & CV Floors

Computed from the exact cancellation-free half-angle
$\sin^2 \rho_L = \frac{\Phi_x^2 + \Phi_y^2}{2(1 + \Phi_z)}$ along edge $BC$ at
$s = 2^{-L}$ and the exact spherical regular-pentagon excess Cauchy-Schwarz
floor $\mathrm{CV}_L \ge \sqrt{\frac{12}{N_L - 12}}(1 - b_L)$ (all printed
bounds strictly outward-rounded):

| Level | $N_L = 30 \cdot 4^L + 2$ | `SliceDice` $b_L$ | **`SmoothCatalan` $b_L$** | `SliceDice` $\mathrm{CV}_L$ floor | **`SmoothCatalan` $\mathrm{CV}_L$ floor** | Floor reduction |
|---|---:|---:|---:|---:|---:|---:|
| `L0` | 32 | `[0.962519, 0.962520]` | `[0.962519, 0.962520]` | `>= 0.029032` | `>= 0.029032` | 0.00% (same seed) |
| `L1` | 122 | `[0.908078, 0.908079]` | **`[0.909354, 0.909355]`** | `>= 0.030360` | **`>= 0.029939`** | -1.39% |
| `L2` | 482 | `[0.894817, 0.894818]` | **`[0.909945, 0.909946]`** | `>= 0.016806` | **`>= 0.014389`** | -14.38% |
| `L4` | 7,682 | `[0.890699, 0.890700]` | **`[0.913166, 0.913167]`** | `>= 0.004323` | **`>= 0.003434`** | **-20.55%** |
| `L5` | 30,722 | — | **`[0.913218, 0.913219]`** | — | **`>= 0.001715`** | — |
| `L8` | 1,966,082 | `[0.890426, 0.890427]` | **`[0.913032, 0.913033]`** | `>= 0.0002707` | **`>= 0.0002148`** | **-20.63%** |
| `L12` | 503,316,482 | `[0.890425, 0.890426]` | **`[0.912988, 0.912989]`** | `>= 0.00001691` | **`>= 0.00001343`** | **-20.59%** |
| `L -> inf` | $30 \cdot 4^L + 2$ | `[0.890425, 0.890426]` | **`[0.912985, 0.912986]`** | `c_pent >= 0.069300` | **`c_pent in [0.055032, 0.055033]`** | **-20.59%** |

### 3. Complete All-Aperture ($a \in \{3, 4, 7, 13\}$) All-Level ($w \ge 0$) Global Degree-1 Strict Spherical Delaunay Proof

Because $\Phi_\theta \in C^{1,1}_{\text{loc}}(P \setminus \mathcal{V}_{12})$
has zero seam jumps across all 90 Pentakis edges and all 20 degree-6 vertices,
every level-$w$ triangle across **all four apertures** $a \in \{3, 4, 7, 13\}$
and **all levels** $w \ge 0$ is certified unconditionally by three exhaustive,
strictly overlapping regimes:

1. **Universal Outer Zone ($\min_{q \in T} r_{\mathcal{V}}(q) \ge k_0 h$, $k_0 = 14$):**
   Since $s_F(p) \ge r_{\mathcal{V}}(p)$ everywhere on $P$ and $d\Phi_\theta$ is
   continuous across all 90 seams and 20 degree-6 vertices, $\|s D^2\Phi_\theta\|_{\text{op}} \le M_{\text{cone}} \le 2.336553$
   certifies strict chord acuteness (`min_dot_margin >= 0.008712`) and positive
   3D orientation (`min_rescaled_det_margin >= 0.265179`) for every triangle of
   every aperture $a \in \{3, 4, 7, 13\}$ (including seam-straddling and
   degree-6-vertex-covering triangles).
2. **Universal Rotated Inner Apex Cone ($(\phi, h) \in [0, \pi/6] \times [0, 1/20]$):**
   With $K_{\text{cone}} = 17$ (certified $K_{\text{cone}}\frac{\sqrt{3}}{2} \ge k_0 = 14$)
   and $h_* = \frac{1}{20}$ (certified $K_{\text{cone}} h_* = \frac{17}{20} < \frac{\sqrt{3}}{2}$),
   all $K_{\text{cone}}^2 = 289$ triangles in the fundamental $60^\circ$ wedge
   are certified over the continuous 2D rectangle $[0, \pi/6] \times [0, 1/20]$
   (covering all lattice orientations $\phi \in \mathbb{R}$ by $D_5 \subset I_h$
   symmetry, including exact spoke crossings at $\theta = \pi/3$) in 266 adaptive
   boxes (51,204 triangle interval evaluations): strictly acute
   (`min_rescaled_dot >= 5.14e-7 > 0`), strictly positively oriented in 2D and
   3D (`min_rescaled_det >= 0.162994 > 0`), with deep spherical angle bound
   `<= 90.0215 deg < 120 deg` (`max_edge <= 0.038712 < sqrt(2)`).
3. **Exact Rational Finite Base Levels ($0 \le w < w_0(a)$, $a^{w_0(a)} h_*^2 \ge 1$):**
   Using the frozen exact rational masks and adjacency of
   `experiments/proofs/check_intrinsic_masks.py` on the exact 60-face
   Pentakis Dodecahedron seed (with all 60 root faces congruent under
   $I$-transitivity), every level-$w$ triangle descending from root face 0 is
   certified directly at 80-digit precision (every single finite-level spherical
   angle across all four apertures satisfies $\cos\alpha_{\text{sph}} \ge 0.309016 > \cos 72.01^\circ \gg -0.5$):

| Aperture $a$ | Deep threshold $w_0(a)$ | Finite levels certified | Max tris / root face (`60*a^w` global) | Deepest finite-level `min_chord_dot` | Deepest finite-level `max_chord^2` | Deepest finite-level `min_orient_det` | Min $\cos(\alpha_{\text{sph}})$ (all levels) |
|---:|---:|---|---:|---:|---:|---:|---:|
| `A3` | `6` ($3^6 = 729 \ge 400$) | `w = 0..5` | `243` (`14,580`) | `>= 0.000503` | `<= 0.002347` | `>= 0.001546` | `>= 0.309016` |
| `A4` | `5` ($4^5 = 1024 \ge 400$) | `w = 0..4` | `256` (`15,360`) | `>= 0.000508` | `<= 0.002273` | `>= 0.001563` | `>= 0.309016` |
| `A7` | `4` ($7^4 = 2401 \ge 400$) | `w = 0..3` | `343` (`20,580`) | `>= 0.000377` | `<= 0.001707` | `>= 0.001161` | `>= 0.309016` |
| `A13` | `3` ($13^3 = 2197 \ge 400$) | `w = 0..2` | `169` (`10,140`) | `>= 0.000724` | `<= 0.003367` | `>= 0.002224` | `>= 0.309016` |

### 4. Empirical Dual Voronoi Cell Area Uniformity (Aperture-4 Levels L1–L5)

Computed on the full 60-face spherical Pentakis dual Voronoi tessellation
($N_L = 30 \cdot 4^L + 2$ cells; L1–L4 also verified head-to-head in
`tests/smooth_map.rs` via `HexA3` + `HexQuery`):

| Level | Cells $N_L$ | `SliceDice` `max/min` | **`SmoothCatalan` `max/min`** | `SliceDice` CV | **`SmoothCatalan` CV** |
|---|---:|---:|---:|---:|---:|
| `L1` | 122 | `1.130994` | **`1.129012`** | `0.031930` | **`0.031490`** |
| `L2` | 482 | `1.128245` | **`1.109298`** | `0.017913` | **`0.015379`** |
| `L3` | 1,922 | `1.128113` | **`1.099573`** | `0.009201` | **`0.007359`** |
| `L4` | 7,682 | `1.128094` | **`1.097644`** | `0.004631` | **`0.003628`** |
| `L5` | 30,722 | `1.128090` | **`1.098630`** | `0.002319` | **`0.002033`** |

## Scope Notes

- All inequalities in `certify_smooth_catalan.py` concern exact-real arithmetic
  on the canonical 60-face Pentakis seed with the rational-parameter map
  `SmoothCatalan` whose exact constants and source files (`src/smooth_map.rs`,
  `src/hex_a3.rs`, `experiments/proofs/check_intrinsic_masks.py`) are
  parsed and SHA-256 hash-bound in `smooth-catalan-certified.json`.
- Global orientation-preserving bi-Lipschitz homeomorphism, exact $C^{1,1}_{\text{loc}}(P \setminus \mathcal{V}_{12})$
  smoothness across all 90 seams and 20 degree-6 vertices, and global degree-1
  orientation-preserving strict spherical Delaunay validity are certified
  unconditionally for **all four supported apertures** $a \in \{3, 4, 7, 13\}$
  at **every level** $w \ge 0$.
- Binary64 runtime execution, Newton-Raphson inversion (`forward`), 90-seam
  symmetry and $C^1$ continuity, and empirical Voronoi benchmarks are verified
  by `tests/smooth_map.rs` and `cargo clippy --test smooth_map --lib -- -D warnings`.
