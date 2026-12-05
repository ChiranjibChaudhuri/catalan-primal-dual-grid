//! $I_h$-symmetric $C^1$-smoothed, area-optimized analytic spherical map on
//! the Pentakis Dodecahedron (`SmoothCatalan`).
//!
//! # Mathematical Construction
//! On any Pentakis Dodecahedron triangle `[B, A, C]` (`B` = degree-5 icosahedral
//! apex with spherical angle $72^\circ$, `A, C` = degree-6 dodecahedral vertices
//! with spherical angles $60^\circ$), let `(u, v, w)` be barycentric coordinates
//! ($u + v + w = 1$), with apex radial coordinate $s = v + w = 1 - u \in [0, 1]$,
//! reflection-antisymmetric angular coordinate $t = (w - v)/s \in [-1, 1]$ for
//! $s > 0$, and $\bar{q} = 1 - t^2 \in [0, 1]$.
//!
//! Setting $E_{\text{sum}} = \frac{A + C}{2}$ and $E_{\text{diff}} = \frac{C - A}{2}$,
//! the unnormalized polynomial map is
//! $$P_\theta(s, t) = (1 - s)\tilde{\alpha}(s, \bar{q})\, B + s\big(1 + \bar{q}\,\eta(s, \bar{q})\big)\, E_{\text{sum}} + s t\, E_{\text{diff}},$$
//! and the spherical map is $\Phi_\theta(s, t) = P_\theta(s, t) / \|P_\theta(s, t)\|$
//! (with $\Phi_\theta(1, 0, 0) = B$ at $s = 0$).
//!
//! Because every one of the 90 Pentakis edges is an exact mirror plane of $I_h$,
//! $\Phi_\theta$ is $C^1$-smooth across an open edge iff the flat equilateral
//! inward normal derivative has zero tangential component along that edge.
//! Computing $\mu_A = (c_{AC} - c_{BA}^2)/(1 - c_{BA}^2)$ and
//! $\mu_B = c_{BA}(1 - c_{AC})/(1 - c_{BA}^2)$ directly from the triangle dot
//! products $c_{BA} = B \cdot A$ and $c_{AC} = A \cdot C$, the bivariate
//! polynomial $\tilde{\alpha}(s, \bar{q})$ is constructed in closed form from
//! $\eta(s, \bar{q})$, $\psi(s)$, and the interior blend $R(s, \bar{q})$ so
//! that:
//! 1. All 90 open Pentakis seams (`AC`, `BA`, `BC`) are **exact $C^1$-smooth**
//!    (zero tangential normal-derivative component to machine precision and to
//!    80-digit directed-interval arithmetic in `experiments/default-theory-v3/`).
//! 2. At corners `A` and `C`, the exact Pentakis identity
//!    $4 \lambda_{AC} \mu_B = 4 \cos^2(60^\circ) = 1$ makes the map conformally
//!    isotropic ($\kappa(A) = \kappa(C) = 1$).
//! 3. `inverse` requires zero transcendental functions — only Horner polynomial
//!    evaluation plus `Vec3::normalize()`.
use crate::{
    Vec3,
    analytic_base::{BaseError, pentakis_seed},
    hex_a3::HexA3,
    mesh::TriMesh,
    spherical::edge_normal,
};
use std::collections::BTreeMap;

/// Common exact rational denominator for the 17 free `SmoothCatalan` shape
/// parameters $\theta \in \mathbb{Q}^{17}$. Must match
/// `experiments/default-theory-v3/certify_smooth_catalan.py`.
pub const SMOOTH_CATALAN_DENOMINATOR: i64 = 1000;

/// Exact rational numerators (divided by [`SMOOTH_CATALAN_DENOMINATOR`]) for
/// the 17 free shape parameters of `SmoothCatalan`, ordered as:
/// `[e00, e10, e20, e01, e11, e21, e02, e12, p1, p2, p3, r00, r10, r20, r01, r11, r02]`.
///
/// Must match `experiments/default-theory-v3/certify_smooth_catalan.py`.
pub const SMOOTH_CATALAN_NUMERATORS: [i64; 17] = [
    5, 141, -124, 3, -32, 30, 14, -16, 360, -49, 29, 47, 217, -44, -4, -192, -14,
];

const HALF_SQRT_3: f64 = 0.866_025_403_784_438_6;
const TWO_OVER_SQRT_3: f64 = 1.154_700_538_379_251_5;

/// Precomputed triangle-dependent constants and exact $C^1$ bivariate
/// polynomial tables for a single Pentakis face `[B, A, C]`.
#[derive(Clone, Debug)]
pub struct SmoothCatalanFrame {
    b: Vec3,
    e_sum: Vec3,
    e_diff: Vec3,
    dual_b: Vec3,
    dual_a: Vec3,
    dual_c: Vec3,
    n_ac_in: Vec3,
    n_bc_in: Vec3,
    n_ba_in: Vec3,
    eta_c: [[f64; 3]; 3],
    at_c: [[f64; 5]; 7],
}

fn poly_mul<const N: usize, const M: usize, const K: usize>(
    a: &[f64; N],
    b: &[f64; M],
) -> [f64; K] {
    let mut out = [0.0; K];
    for (i, &ai) in a.iter().enumerate() {
        for (j, &bj) in b.iter().enumerate() {
            out[i + j] += ai * bj;
        }
    }
    out
}

impl SmoothCatalanFrame {
    /// Validate a canonical Pentakis spherical triangle `[B, A, C]` (where `B`
    /// is the degree-5 apex and `A, C` are the degree-6 base vertices) and
    /// precompute the exact $C^1$ seam-coupled polynomial coefficients.
    ///
    /// Accepted near-unit inputs (`|‖v‖ - 1| <= 1e-12`) are normalized.
    /// Degenerate, coplanar, non-finite, nearly antipodal, non-isosceles at
    /// `B`, or non-$60^\circ$-corner-compatible triangles (including misordered
    /// `[A, B, C]`) are rejected with [`BaseError::InvalidCoordinate`].
    pub fn new(vertices: [Vec3; 3]) -> Result<Self, BaseError> {
        if vertices
            .iter()
            .any(|v| !v.is_finite() || (v.length() - 1.0).abs() > 1e-12)
        {
            return Err(BaseError::InvalidCoordinate);
        }
        let [b, a, c] = vertices.map(Vec3::normalize);
        let ac_cross = edge_normal(a, c);
        let cb_cross = edge_normal(c, b);
        let ba_cross = edge_normal(b, a);
        let det = b.dot(ac_cross);
        if !det.is_finite()
            || det.abs() <= 1e-10
            || ac_cross.length() <= 1e-10
            || cb_cross.length() <= 1e-10
            || ba_cross.length() <= 1e-10
        {
            return Err(BaseError::InvalidCoordinate);
        }
        let dot_ba = b.dot(a);
        let dot_bc = b.dot(c);
        let c_ac = a.dot(c);
        if dot_ba <= -1.0 + 1e-8
            || dot_bc <= -1.0 + 1e-8
            || c_ac <= -1.0 + 1e-8
            || (dot_ba - dot_bc).abs() > 1e-11
        {
            return Err(BaseError::InvalidCoordinate);
        }
        let c_ba = 0.5 * (dot_ba + dot_bc);
        let denom = 1.0 - c_ba * c_ba;
        if denom <= 1e-10 || 1.0 + c_ac <= 1e-10 {
            return Err(BaseError::InvalidCoordinate);
        }
        let lam_ac = c_ba / (1.0 + c_ac);
        let mu_a = (c_ac - c_ba * c_ba) / denom;
        let mu_b = c_ba * (1.0 - c_ac) / denom;
        if !lam_ac.is_finite()
            || !mu_a.is_finite()
            || !mu_b.is_finite()
            || mu_b <= 1e-8
            || (4.0 * lam_ac * mu_b - 1.0).abs() > 1e-11
        {
            return Err(BaseError::InvalidCoordinate);
        }

        let inv_d = 1.0 / (SMOOTH_CATALAN_DENOMINATOR as f64);
        let th = SMOOTH_CATALAN_NUMERATORS.map(|n| (n as f64) * inv_d);
        let [
            e00,
            e10,
            e20,
            e01,
            e11,
            e21,
            e02,
            e12,
            p1,
            p2,
            p3,
            r00,
            r10,
            r20,
            r01,
            r11,
            r02,
        ] = th;

        let eta_c = [[e00, e01, e02], [e10, e11, e12], [e20, e21, 0.0]];

        // Exact corner compatibility at (s = 1, q = 1) (vertices A and C).
        let eta11 = e00 + e10 + e20;
        let eta_s11 = e10 + 2.0 * e20;
        let eta_q11 = -(e01 + e11 + e21);
        let alpha_q11_ac = 2.0 * mu_b * (eta11 + 4.0 * eta_q11 - eta_s11);
        let p0 = 2.0 * mu_b * eta_s11
            - mu_b * (1.0 + 2.0 * eta11) * (4.0 * (1.0 + mu_a) * eta11 - (1.0 - 2.0 * mu_a))
            - 4.0 * alpha_q11_ac;

        // Expand psi(s) = p0 + p1*(1-s) + p2*(1-s)^2 + p3*(1-s)^3 in powers of s.
        let psi_s = [
            p0 + p1 + p2 + p3,
            -p1 - 2.0 * p2 - 3.0 * p3,
            p2 + 3.0 * p3,
            -p3,
        ];
        let oms_psi: [f64; 5] = poly_mul(&[1.0, -1.0], &psi_s);
        let mut alpha_e = oms_psi;
        alpha_e[0] += 2.0 * mu_b * (1.0 + 2.0 * e00);
        alpha_e[1] += 4.0 * mu_b * e10;
        alpha_e[2] += 4.0 * mu_b * e20;

        let alpha_e_s = [
            alpha_e[1],
            2.0 * alpha_e[2],
            3.0 * alpha_e[3],
            4.0 * alpha_e[4],
        ];
        let mut term1 = [0.0; 5];
        for i in 0..4 {
            term1[i + 1] = alpha_e_s[i] - psi_s[i];
        }
        let bracket = [
            4.0 * (1.0 + mu_a) * e00 - (1.0 - 2.0 * mu_a),
            4.0 * (1.0 + mu_a) * e10,
            4.0 * (1.0 + mu_a) * e20,
        ];
        let term2: [f64; 7] = poly_mul(&alpha_e, &bracket);
        let mut alpha_q_ba = [0.0; 7];
        for i in 0..7 {
            let t1 = if i < 5 { term1[i] } else { 0.0 };
            alpha_q_ba[i] = (t1 - term2[i]) * 0.125;
        }

        // Edge AC polynomial in omq = 1 - t^2:
        // alpha_ac(omq) = 2*mu_b * [1 + (2 - omq)*eta1 + omq*(eta_s1 + 2*(1 - omq)*eta1_omq)]
        let eta1 = [eta11, e01 + e11 + e21, e02 + e12];
        let eta1_omq = [e01 + e11 + e21, 2.0 * (e02 + e12)];
        let eta_s1 = [e10 + 2.0 * e20, e11 + 2.0 * e21, e12];
        let p_a: [f64; 4] = poly_mul(&[2.0, -1.0], &eta1);
        let two_omq_deriv: [f64; 3] = poly_mul(&[2.0, -2.0], &eta1_omq);
        let mut alpha_ac = [0.0; 4];
        alpha_ac[0] = 2.0 * mu_b * (1.0 + p_a[0]);
        for j in 1..4 {
            alpha_ac[j] = 2.0 * mu_b * (p_a[j] + eta_s1[j - 1] + two_omq_deriv[j - 1]);
        }
        // delta_ac(omq) = alpha_ac(omq) - alpha_ac(0) + omq * alpha_q11_ac;
        // the omq^0 and omq^1 terms cancel algebraically by construction.
        let delta_ac = [0.0, 0.0, alpha_ac[2], alpha_ac[3]];

        // Assemble bivariate table at_c[i][j] for s^i * omq^j (0 <= i <= 6, 0 <= j <= 4).
        let mut at_c = [[0.0; 5]; 7];
        for i in 0..5 {
            at_c[i][0] += alpha_e[i];
        }
        for i in 0..7 {
            at_c[i][1] -= alpha_q_ba[i];
        }
        for (j, &c_val) in delta_ac.iter().enumerate() {
            at_c[1][j] += c_val;
        }
        let r0_prod: [f64; 4] = poly_mul(&[1.0, -1.0], &[r00, r10, r20]);
        for i in 0..4 {
            at_c[i][2] += r0_prod[i];
        }
        let r1_prod: [f64; 3] = poly_mul(&[1.0, -1.0], &[r01, r11]);
        for i in 0..3 {
            at_c[i][3] += r1_prod[i];
        }
        at_c[0][4] += r02;
        at_c[1][4] -= r02;

        let sign = if det > 0.0 { 1.0 } else { -1.0 };
        Ok(Self {
            b,
            e_sum: (a + c) * 0.5,
            e_diff: (c - a) * 0.5,
            dual_b: ac_cross / det,
            dual_a: cb_cross / det,
            dual_c: ba_cross / det,
            n_ac_in: (ac_cross * sign).normalize(),
            n_bc_in: (cb_cross * sign).normalize(),
            n_ba_in: (ba_cross * sign).normalize(),
            eta_c,
            at_c,
        })
    }

    #[inline]
    fn eval_eta_val(&self, s: f64, omq: f64) -> f64 {
        let mut acc = 0.0;
        for row in self.eta_c.iter().rev() {
            let v = (row[2] * omq + row[1]) * omq + row[0];
            acc = acc * s + v;
        }
        acc
    }

    #[inline]
    fn eval_at_val(&self, s: f64, omq: f64) -> f64 {
        let mut acc = 0.0;
        for row in self.at_c.iter().rev() {
            let v = (((row[4] * omq + row[3]) * omq + row[2]) * omq + row[1]) * omq + row[0];
            acc = acc * s + v;
        }
        acc
    }

    #[inline]
    fn eval_eta_and_derivs(&self, s: f64, omq: f64) -> (f64, f64, f64) {
        let (mut f, mut fs, mut fq) = (0.0, 0.0, 0.0);
        for row in self.eta_c.iter().rev() {
            let v = (row[2] * omq + row[1]) * omq + row[0];
            let v1 = 2.0 * row[2] * omq + row[1];
            fs = fs * s + f;
            f = f * s + v;
            fq = fq * s + v1;
        }
        (f, fs, fq)
    }

    #[inline]
    fn eval_at_and_derivs(&self, s: f64, omq: f64) -> (f64, f64, f64) {
        let (mut f, mut fs, mut fq) = (0.0, 0.0, 0.0);
        for row in self.at_c.iter().rev() {
            let v = (((row[4] * omq + row[3]) * omq + row[2]) * omq + row[1]) * omq + row[0];
            let v1 = ((4.0 * row[4] * omq + 3.0 * row[3]) * omq + 2.0 * row[2]) * omq + row[1];
            fs = fs * s + f;
            f = f * s + v;
            fq = fq * s + v1;
        }
        (f, fs, fq)
    }

    #[inline]
    fn eval_unit(&self, s: f64, t: f64) -> Result<Vec3, BaseError> {
        let omq = 1.0 - t * t;
        let eta = self.eval_eta_val(s, omq);
        let at = self.eval_at_val(s, omq);
        let alpha = (1.0 - s) * at;
        let sig = 1.0 + omq * eta;
        let p = self.b * alpha + (self.e_sum * sig + self.e_diff * t) * s;
        let n2 = p.length_squared();
        if !p.is_finite() || n2 <= 1e-24 {
            return Err(BaseError::InvalidCoordinate);
        }
        Ok(p / n2.sqrt())
    }

    #[inline]
    fn eval_point_and_jacobian(&self, s: f64, t: f64) -> Result<(Vec3, Vec3, Vec3), BaseError> {
        let omq = 1.0 - t * t;
        let oms = 1.0 - s;
        let (eta, eta_s, eta_omq) = self.eval_eta_and_derivs(s, omq);
        let (at, at_s, at_omq) = self.eval_at_and_derivs(s, omq);

        let alpha = oms * at;
        let alpha_s = -at + oms * at_s;
        let alpha_t = -2.0 * t * oms * at_omq;

        let sig = 1.0 + omq * eta;
        let sig_s = omq * eta_s;
        let sig_t = -2.0 * t * (eta + omq * eta_omq);

        let v = self.e_sum * sig + self.e_diff * t;
        let v_s = self.e_sum * sig_s;
        let v_t = self.e_sum * sig_t + self.e_diff;

        let p = self.b * alpha + v * s;
        let p_s = self.b * alpha_s + v + v_s * s;

        let r2 = p.length_squared();
        if !p.is_finite() || r2 <= 1e-24 {
            return Err(BaseError::InvalidCoordinate);
        }
        let r = r2.sqrt();
        let inv_r3 = 1.0 / (r2 * r);
        let phi = p / r;

        let bv = self.b.dot(v);
        let vv = v.length_squared();
        let m = self.b * (alpha * bv + s * vv) - v * (alpha + s * bv);

        let n1 = p_s * r2 - p * p.dot(p_s);
        let n2 = m * alpha_t + v_t * r2 - p * p.dot(v_t);

        let u1 = n1 * inv_r3;
        let u2 = n2 * inv_r3;

        let jx = (u1 - u2 * t) * TWO_OVER_SQRT_3;
        let jy = u2 * 2.0;
        if !jx.is_finite() || !jy.is_finite() {
            return Err(BaseError::InvalidCoordinate);
        }
        Ok((phi, jx, jy))
    }

    fn validate_bary(mut bary: [f64; 3]) -> Result<[f64; 3], BaseError> {
        if bary.iter().any(|x| !x.is_finite() || *x < 0.0 || *x > 1.0)
            || (bary.iter().sum::<f64>() - 1.0).abs() > 1e-12
        {
            return Err(BaseError::InvalidCoordinate);
        }
        let sum = bary.iter().sum::<f64>();
        for x in &mut bary {
            *x /= sum;
        }
        Ok(bary)
    }

    /// Map planar barycentric coordinates `[u, v, w]` (ordered `[B, A, C]`) to
    /// the unit sphere using pure polynomial evaluation and normalization
    /// (zero trigonometric calls).
    pub fn inverse(&self, bary: [f64; 3]) -> Result<Vec3, BaseError> {
        let bary = Self::validate_bary(bary)?;
        let s = bary[1] + bary[2];
        if s == 0.0 {
            return Ok(self.b);
        }
        let t = (bary[2] - bary[1]) / s;
        self.eval_unit(s, t)
    }

    /// Analytic Jacobian `[∂Φ/∂x, ∂Φ/∂y]` in orthonormal flat equilateral
    /// coordinates `(x, y)` of the unit-side reference triangle with
    /// $x = \frac{\sqrt{3}}{2}(v + w)$ and $y = \frac{1}{2}(w - v)$.
    ///
    /// Completely non-singular down to $s \to 0^+$. At the exact conical apex
    /// `[1, 0, 0]` (`s == 0`), returns the symmetric bisector limit ($t = 0$).
    pub fn jacobian(&self, bary: [f64; 3]) -> Result<[Vec3; 2], BaseError> {
        let bary = Self::validate_bary(bary)?;
        let s = bary[1] + bary[2];
        let t = if s == 0.0 {
            0.0
        } else {
            (bary[2] - bary[1]) / s
        };
        let (_, jx, jy) = self.eval_point_and_jacobian(s, t)?;
        Ok([jx, jy])
    }

    /// Invert [`Self::inverse`] via an exact gnomonic seed followed by damped
    /// 2D tangent-plane Newton-Raphson in barycentric coordinates `(v, w)`
    /// (typically converging to `< 1e-15` in 3–4 iterations).
    ///
    /// Rejects non-finite, non-unit, antipodal, or strictly outside-triangle
    /// points with [`BaseError::InvalidCoordinate`].
    pub fn forward(&self, point: Vec3) -> Result<[f64; 3], BaseError> {
        if !point.is_finite() || (point.length() - 1.0).abs() > 1e-12 {
            return Err(BaseError::InvalidCoordinate);
        }
        let p = point.normalize();
        let dp = p - self.b;
        const BOUNDARY_TOL: f64 = 1e-9;
        if p.dot(self.n_ac_in) < -BOUNDARY_TOL
            || dp.dot(self.n_bc_in) < -BOUNDARY_TOL
            || dp.dot(self.n_ba_in) < -BOUNDARY_TOL
        {
            return Err(BaseError::InvalidCoordinate);
        }
        if dp.length() <= 1e-15 {
            return Ok([1.0, 0.0, 0.0]);
        }

        // Exact gnomonic seed in barycentric coordinates.
        let c0 = p.dot(self.dual_b);
        let c1 = dp.dot(self.dual_a);
        let c2 = dp.dot(self.dual_c);
        let c_sum = c0 + c1 + c2;
        if !c_sum.is_finite() || c_sum <= 1e-12 {
            return Err(BaseError::InvalidCoordinate);
        }
        let mut v = (c1 / c_sum).clamp(0.0, 1.0);
        let mut w = (c2 / c_sum).clamp(0.0, 1.0);
        let vw = v + w;
        if vw > 1.0 {
            v /= vw;
            w /= vw;
        }

        // Damped 2D tangent-plane Newton-Raphson in (v, w).
        // If the seed is already at the apex (v + w <= 1e-15), skip the loop
        // so control always reaches the post-condition residual verification.
        if v + w > 1e-15 {
            for _ in 0..20 {
                let s = v + w;
                if s <= 1e-16 {
                    break;
                }
                let t = ((w - v) / s).clamp(-1.05, 1.05);
                let (phi, jx, jy) = self.eval_point_and_jacobian(s, t)?;
                let err = p - phi;
                let err2 = err.length_squared();
                if err2 <= 1e-30 {
                    break;
                }
                // ∂Φ/∂v = (√3/2) Jx - (1/2) Jy, ∂Φ/∂w = (√3/2) Jx + (1/2) Jy.
                let jv = jx * HALF_SQRT_3 - jy * 0.5;
                let jw = jx * HALF_SQRT_3 + jy * 0.5;
                let g00 = jv.length_squared();
                let g01 = jv.dot(jw);
                let g11 = jw.length_squared();
                let det = g00 * g11 - g01 * g01;
                let scale = g00 * g11;
                if !det.is_finite() || !scale.is_finite() || scale <= 0.0 || det <= 1e-20 * scale {
                    return Err(BaseError::InvalidCoordinate);
                }
                let r0 = jv.dot(err);
                let r1 = jw.dot(err);
                let dv = (g11 * r0 - g01 * r1) / det;
                let dw = (g00 * r1 - g01 * r0) / det;
                if !dv.is_finite() || !dw.is_finite() {
                    return Err(BaseError::InvalidCoordinate);
                }

                // Try damped interior and non-singular simplex boundary steps
                // before accepting any singular apex clamp (sc <= 1e-16).
                let mut accepted = false;
                let mut apex_fallback: Option<(f64, f64, f64)> = None;
                let mut step = 1.0;
                for _ in 0..10 {
                    let vn = v + step * dv;
                    let wn = w + step * dw;
                    let sn = vn + wn;
                    if sn > 1e-16 && vn >= -1e-6 && wn >= -1e-6 && sn <= 1.0 + 1e-6 {
                        let tn = (wn - vn) / sn;
                        if tn.abs() <= 1.05
                            && let Ok(phi_n) = self.eval_unit(sn, tn)
                            && (p - phi_n).length_squared() <= err2 + 1e-30
                        {
                            v = vn;
                            w = wn;
                            accepted = true;
                            break;
                        }
                    }
                    // Also try projected simplex candidate when stepping onto an
                    // edge or base corner; defer singular apex clamps until all
                    // damped steps fail.
                    let mut vc = vn.clamp(0.0, 1.0);
                    let mut wc = wn.clamp(0.0, 1.0);
                    let sc = vc + wc;
                    if sc > 1.0 {
                        vc /= sc;
                        wc /= sc;
                    }
                    let sc = vc + wc;
                    if sc <= 1e-16 {
                        let apex_err2 = (p - self.b).length_squared();
                        if apex_err2 < err2
                            && apex_fallback.is_none_or(|(_, _, best)| apex_err2 < best)
                        {
                            apex_fallback = Some((vc, wc, apex_err2));
                        }
                    } else if let Ok(phi_c) = self.eval_unit(sc, (wc - vc) / sc)
                        && (p - phi_c).length_squared() < err2
                    {
                        v = vc;
                        w = wc;
                        accepted = true;
                        break;
                    }
                    step *= 0.5;
                }
                if !accepted && let Some((vc, wc, _)) = apex_fallback {
                    v = vc;
                    w = wc;
                    accepted = true;
                }
                if !accepted || dv * dv + dw * dw <= 1e-30 {
                    break;
                }
            }
        }

        if v < -1e-8 || w < -1e-8 || v + w > 1.0 + 1e-8 {
            return Err(BaseError::InvalidCoordinate);
        }
        let mut vc = v.clamp(0.0, 1.0);
        let mut wc = w.clamp(0.0, 1.0);
        let sc = vc + wc;
        if sc > 1.0 {
            vc /= sc;
            wc /= sc;
        }
        let uc = (1.0 - vc - wc).max(0.0);
        let total = uc + vc + wc;
        let bary = [uc / total, vc / total, wc / total];
        let check = self.inverse(bary)?;
        if (check - p).length() > 1e-8 {
            return Err(BaseError::InvalidCoordinate);
        }
        Ok(bary)
    }
}

/// Evaluate the $I_h$-symmetric $C^1$-smoothed `SmoothCatalan` inverse map
/// (barycentric coordinates `[B, A, C]` $\to S^2$) on a Pentakis triangle.
pub fn smooth_catalan_inverse(vertices: [Vec3; 3], bary: [f64; 3]) -> Result<Vec3, BaseError> {
    SmoothCatalanFrame::new(vertices)?.inverse(bary)
}

/// Evaluate the forward `SmoothCatalan` map ($S^2 \to$ barycentric coordinates
/// `[B, A, C]`) on a Pentakis triangle.
pub fn smooth_catalan_forward(vertices: [Vec3; 3], point: Vec3) -> Result<[f64; 3], BaseError> {
    SmoothCatalanFrame::new(vertices)?.forward(point)
}

/// Construct the Aperture-4 refined Pentakis geodesic base mesh using the
/// $C^1$-smoothed `SmoothCatalan` map, validating both manifold topology
/// (`TriMesh::new`) and strict global spherical Delaunay validity
/// (`HexA3::validate_base_delaunay`).
pub fn smooth_pentakis_base(refinements: u8, max_faces: usize) -> Result<TriMesh, BaseError> {
    let frequency = 1u32
        .checked_shl(refinements.into())
        .ok_or(BaseError::ResourceLimit)?;
    let nf = 60u64
        .checked_mul(u64::from(frequency).pow(2))
        .ok_or(BaseError::ResourceLimit)?;
    if nf > max_faces as u64 || nf > u32::MAX as u64 || nf / 2 + 2 > u32::MAX as u64 {
        return Err(BaseError::ResourceLimit);
    }
    let seed = pentakis_seed()?;
    let mut vertices: Vec<Vec3> = Vec::with_capacity(nf as usize / 2 + 2);
    let mut faces = Vec::with_capacity(nf as usize);
    let mut index = BTreeMap::<Vec<(u32, u32)>, u32>::new();
    for &triangle in seed.faces() {
        let apex = triangle
            .iter()
            .position(|&v| v < 12)
            .ok_or(BaseError::InvalidCoordinate)?;
        let order = [
            triangle[apex],
            triangle[(apex + 1) % 3],
            triangle[(apex + 2) % 3],
        ];
        let points = order.map(|v| seed.vertices()[v as usize]);
        let frame = SmoothCatalanFrame::new(points)?;
        let mut vertex = |i: u32, j: u32| -> Result<u32, BaseError> {
            let nums = [frequency - i - j, i, j];
            let mut key: Vec<_> = order
                .into_iter()
                .zip(nums)
                .filter(|(_, w)| *w > 0)
                .collect();
            key.sort_unstable();
            let p = frame.inverse(nums.map(|x| f64::from(x) / f64::from(frequency)))?;
            if let Some(&id) = index.get(&key) {
                if (vertices[id as usize] - p).length() > 1e-12 {
                    return Err(BaseError::InvalidCoordinate);
                }
                return Ok(id);
            }
            let id = u32::try_from(vertices.len()).map_err(|_| BaseError::ResourceLimit)?;
            vertices.push(p);
            index.insert(key, id);
            Ok(id)
        };
        for i in 0..frequency {
            for j in 0..frequency - i {
                faces.push([vertex(i, j)?, vertex(i + 1, j)?, vertex(i, j + 1)?]);
                if i + j < frequency - 1 {
                    faces.push([vertex(i + 1, j)?, vertex(i + 1, j + 1)?, vertex(i, j + 1)?]);
                }
            }
        }
    }
    let mesh = TriMesh::new(vertices, faces)?;
    HexA3::new(mesh.clone())?.validate_base_delaunay()?;
    Ok(mesh)
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn constants_match_certified_rational_count() {
        assert_eq!(SMOOTH_CATALAN_DENOMINATOR, 1000);
        assert_eq!(SMOOTH_CATALAN_NUMERATORS.len(), 17);
        let seed = pentakis_seed().unwrap();
        let f = seed.faces()[0];
        let apex = f.iter().position(|&v| v < 12).unwrap();
        let pts = [
            seed.vertices()[f[apex] as usize],
            seed.vertices()[f[(apex + 1) % 3] as usize],
            seed.vertices()[f[(apex + 2) % 3] as usize],
        ];
        let frame = SmoothCatalanFrame::new(pts).unwrap();
        assert!((frame.inverse([1.0, 0.0, 0.0]).unwrap() - pts[0]).length() < 1e-15);
        assert!((frame.inverse([0.0, 1.0, 0.0]).unwrap() - pts[1]).length() < 1e-15);
        assert!((frame.inverse([0.0, 0.0, 1.0]).unwrap() - pts[2]).length() < 1e-15);
        // Verify sqrt(3) constants match stdlib f64::sqrt(3.0).
        assert!((HALF_SQRT_3 - 0.5 * 3.0_f64.sqrt()).abs() < 1e-15);
        assert!((TWO_OVER_SQRT_3 - 2.0 / 3.0_f64.sqrt()).abs() < 1e-15);
    }
}
