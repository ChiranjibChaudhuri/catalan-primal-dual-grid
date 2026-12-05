//! Integration tests for Mimetic DEC, Spherical HHD, and TRiSK Shallow-Water Core.

use catalan_dggs::{
    Vec3,
    amr::{AmrLimits, AmrRefinement},
    analytic_base::pentakis_seed,
    dec::{DEC_SCHEMA, DecError, DecMesh, TriskParams, TriskState},
    hex_a3::{Aperture, HexA3, HexGeometry},
    mesh::TriMesh,
};
use std::f64::consts::PI;

fn catalan_a4_dec(level: u8) -> DecMesh {
    let grid = HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Four)
        .unwrap()
        .with_geometry(HexGeometry::SliceDice)
        .unwrap();
    DecMesh::from_hex_a3(&grid, level, 50_000).unwrap()
}

fn catalan_a3_dec(level: u8) -> DecMesh {
    let grid = HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Three)
        .unwrap()
        .with_geometry(HexGeometry::Intrinsic)
        .unwrap();
    DecMesh::from_hex_a3(&grid, level, 50_000).unwrap()
}

fn deterministic_vec(len: usize, seed: u64) -> Vec<f64> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let val = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
        out.push(val);
    }
    out
}

fn rel_l2_err(a: &[f64], b: &[f64], weights: &[f64]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .zip(weights)
        .map(|((&x, &y), &w)| w * (x - y) * (x - y))
        .sum();
    let den: f64 = b.iter().zip(weights).map(|(&y, &w)| w * y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn assert_dec_identities(dec: &DecMesh) {
    let diag = dec.verify_complex();
    assert_eq!(diag.max_d1_d0, 0.0, "d1 * d0 must vanish identically");
    assert!(
        diag.max_div_skew_grad < 1e-14,
        "div(skew_grad) drift: {:.3e}",
        diag.max_div_skew_grad
    );
    assert!(
        diag.area_closure_primal < 1e-11,
        "primal area closure: {:.3e}",
        diag.area_closure_primal
    );
    assert!(
        diag.area_closure_dual < 1e-11,
        "dual area closure: {:.3e}",
        diag.area_closure_dual
    );
    assert!(
        diag.kite_closure_error < 1e-12,
        "kite closure error: {:.3e}",
        diag.kite_closure_error
    );
    assert!(diag.min_star1 > 0.0, "star1 must be strictly positive");
    assert!(
        diag.trisk_skew_error < 1e-14,
        "TRiSK skew-symmetry error: {:.3e}",
        diag.trisk_skew_error
    );
    assert!(diag.min_delaunay_margin > 0.0);

    let phi = deterministic_vec(dec.vertex_count(), 11);
    let alpha = deterministic_vec(dec.edge_count(), 23);
    let gamma = deterministic_vec(dec.face_count(), 37);
    let u = deterministic_vec(dec.edge_count(), 53);

    // 1. Exact de Rham cohomology compositions: d1(d0(phi)) == 0, curl(grad(phi)) == 0, div(skew_grad(psi)) == 0.
    let d1_d0 = dec.d1(&dec.d0(&phi).unwrap()).unwrap();
    assert!(
        max_abs(&d1_d0) < 1e-14,
        "d1(d0(phi))={:.3e}",
        max_abs(&d1_d0)
    );

    let curl_grad = dec.curl(&dec.grad(&phi).unwrap()).unwrap();
    assert!(
        max_abs(&curl_grad) < 1e-12,
        "curl(grad(phi))={:.3e}",
        max_abs(&curl_grad)
    );

    // Smooth streamfunction for div(skew_grad) to avoid 1/A_i amplification of high-freq ULP noise.
    let psi_smooth: Vec<f64> = dec
        .circumcenters()
        .iter()
        .map(|c| (1.7 * c.x - 0.9 * c.y + 1.1 * c.z).sin())
        .collect();
    let div_sg = dec.div(&dec.skew_grad(&psi_smooth).unwrap()).unwrap();
    assert!(
        max_abs(&div_sg) < 1e-14,
        "div(skew_grad(psi))={:.3e}",
        max_abs(&div_sg)
    );

    // 2. Exact algebraic transposes.
    let lhs0 = dot(&dec.d0(&phi).unwrap(), &alpha);
    let rhs0 = dot(&phi, &dec.d0_transpose(&alpha).unwrap());
    assert!((lhs0 - rhs0).abs() < 1e-12 * lhs0.abs().max(1.0));

    let lhs1 = dot(&dec.d1(&alpha).unwrap(), &gamma);
    let rhs1 = dot(&alpha, &dec.d1_transpose(&gamma).unwrap());
    assert!((lhs1 - rhs1).abs() < 1e-12 * lhs1.abs().max(1.0));

    // 3. Exact discrete Gauss divergence & Stokes adjointness.
    let grad_phi = dec.grad(&phi).unwrap();
    let div_u = dec.div(&u).unwrap();
    let ip_grad = dec.velocity_inner_product(&u, &grad_phi).unwrap();
    let ip_div: f64 = dec
        .star0()
        .iter()
        .zip(&phi)
        .zip(&div_u)
        .map(|((&a, &p), &d)| a * p * d)
        .sum();
    assert!(
        (ip_grad + ip_div).abs() < 1e-12 * ip_grad.abs().max(1.0),
        "Gauss divergence adjoint mismatch: {ip_grad} vs -{ip_div}"
    );

    let sg_gamma = dec.skew_grad(&gamma).unwrap();
    let curl_u = dec.curl(&u).unwrap();
    let ip_sg = dec.velocity_inner_product(&u, &sg_gamma).unwrap();
    let ip_curl: f64 = dec
        .tri_areas()
        .iter()
        .zip(&gamma)
        .zip(&curl_u)
        .map(|((&t, &g), &c)| t * g * c)
        .sum();
    assert!(
        (ip_sg + ip_curl).abs() < 1e-12 * ip_sg.abs().max(1.0),
        "Stokes curl/skew_grad adjoint mismatch: {ip_sg} vs -{ip_curl}"
    );

    // 4. div(grad(phi)) == -hodge_laplacian_0(phi), negative semi-definite.
    let div_grad = dec.div(&grad_phi).unwrap();
    let lap0 = dec.hodge_laplacian_0(&phi).unwrap();
    let lap0_diff = div_grad
        .iter()
        .zip(&lap0)
        .map(|(&a, &b)| (a + b).abs())
        .fold(0.0_f64, f64::max);
    assert!(lap0_diff < 1e-12 * max_abs(&lap0).max(1.0));

    let dirichlet: f64 = dec
        .star0()
        .iter()
        .zip(&phi)
        .zip(&div_grad)
        .map(|((&a, &p), &dg)| a * p * dg)
        .sum();
    assert!(
        dirichlet < 0.0,
        "div(grad(phi)) must be negative semi-definite"
    );

    // Constant kernel for Delta_0 and constant-density kernel (T_f) for Delta_2.
    let ones0 = vec![1.0; dec.vertex_count()];
    assert!(max_abs(&dec.hodge_laplacian_0(&ones0).unwrap()) < 1e-12);
    assert!(max_abs(&dec.hodge_laplacian_2(dec.tri_areas()).unwrap()) < 1e-12);

    // 5. Commuting de Rham Laplacians: Delta_1 d0 == d0 Delta_0 and d1 Delta_1 == Delta_2 d1.
    let lhs_c0 = dec.hodge_laplacian_1(&dec.d0(&phi).unwrap()).unwrap();
    let rhs_c0 = dec.d0(&lap0).unwrap();
    let err_c0 = lhs_c0
        .iter()
        .zip(&rhs_c0)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        err_c0 < 1e-11 * max_abs(&rhs_c0).max(1.0),
        "Delta_1 d0 != d0 Delta_0: err={err_c0:.3e}"
    );

    let lhs_c1 = dec.d1(&dec.hodge_laplacian_1(&alpha).unwrap()).unwrap();
    let rhs_c1 = dec.hodge_laplacian_2(&dec.d1(&alpha).unwrap()).unwrap();
    let err_c1 = lhs_c1
        .iter()
        .zip(&rhs_c1)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        err_c1 < 1e-11 * max_abs(&rhs_c1).max(1.0),
        "d1 Delta_1 != Delta_2 d1: err={err_c1:.3e}"
    );

    // 6. Strict positivity of 1-form Hodge Laplacian on S^2 (Betti number b_1(S^2) = 0).
    let lap1_a = dec.hodge_laplacian_1(&alpha).unwrap();
    let q1: f64 = dec
        .star1()
        .iter()
        .zip(&alpha)
        .zip(&lap1_a)
        .map(|((&s1, &a), &la)| s1 * a * la)
        .sum();
    assert!(
        q1 > 0.0,
        "Delta_1 must be strictly positive definite on S^2"
    );

    let vlap_u = dec.vector_laplacian(&u).unwrap();
    let qv = dec.velocity_inner_product(&u, &vlap_u).unwrap();
    assert!(
        qv > 0.0,
        "vector_laplacian must be strictly positive definite on S^2"
    );
}

#[test]
fn test_dec_complex_identities_uniform_and_apertures() {
    for level in 0..=2 {
        let dec = catalan_a4_dec(level);
        assert_dec_identities(&dec);
    }
    let dec_a3 = catalan_a3_dec(1);
    assert_dec_identities(&dec_a3);
}

#[test]
fn test_dec_from_amr_2_to_1_complex() {
    let center = Vec3::new(0.6, 0.5, 0.624_499_799_839_839_8).normalize();
    let amr = AmrRefinement::new(1, 2)
        .unwrap()
        .with_cap(center, 0.75, 2)
        .unwrap()
        .with_limits(AmrLimits::default())
        .build_catalan_default()
        .unwrap();
    let dec = DecMesh::from_amr(&amr).unwrap();
    assert_dec_identities(&dec);

    // Exact consistency between DEC div(grad(u)) and AmrMesh::laplacian(u).
    let u = deterministic_vec(dec.vertex_count(), 99);
    let lap_dec = dec.div(&dec.grad(&u).unwrap()).unwrap();
    let lap_amr = amr.laplacian(&u).unwrap();
    let diff = lap_dec
        .iter()
        .zip(&lap_amr)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        diff < 1e-12 * max_abs(&lap_amr).max(1.0),
        "DEC div(grad) disagreed with AmrMesh::laplacian: {diff:.3e}"
    );
}

#[test]
fn test_spherical_helmholtz_hodge_decomposition_and_projection() {
    let center = Vec3::new(0.4, -0.5, 0.768_114_574_786_860_8).normalize();
    let amr = AmrRefinement::new(1, 2)
        .unwrap()
        .with_cap(center, 0.7, 2)
        .unwrap()
        .build_catalan_default()
        .unwrap();

    for dec in [catalan_a4_dec(2), DecMesh::from_amr(&amr).unwrap()] {
        let phi_true: Vec<f64> = dec
            .sites()
            .iter()
            .map(|p| (2.0 * p.x - p.y).sin() + 0.4 * p.z * p.z)
            .collect();
        let psi_true: Vec<f64> = dec
            .circumcenters()
            .iter()
            .map(|c| (1.5 * c.y + 0.8 * c.z).cos() - 0.5 * c.x)
            .collect();
        let noise = deterministic_vec(dec.edge_count(), 777);
        let u_g = dec.grad(&phi_true).unwrap();
        let u_s = dec.skew_grad(&psi_true).unwrap();
        let u: Vec<f64> = (0..dec.edge_count())
            .map(|e| u_g[e] + u_s[e] + 0.35 * noise[e])
            .collect();

        let hhd = dec.helmholtz_hodge_decompose(&u, 1e-12, 3000).unwrap();
        assert!(
            hhd.orthogonality_error < 1e-11,
            "HHD orthogonality error too large: {:.3e}",
            hhd.orthogonality_error
        );
        assert!(
            hhd.harmonic_norm_ratio < 1e-10,
            "Harmonic component should vanish on S^2 (H^1=0): {:.3e}",
            hhd.harmonic_norm_ratio
        );
        assert!(hhd.potential_residual <= 1e-12);
        assert!(hhd.stream_residual <= 1e-12);

        // Divergence-free and curl-free verification of components.
        let div_curl = dec.div(&hhd.u_curl).unwrap();
        let curl_div = dec.curl(&hhd.u_div).unwrap();
        assert!(
            max_abs(&div_curl) < 1e-11,
            "div(u_curl)={:.3e}",
            max_abs(&div_curl)
        );
        assert!(
            max_abs(&curl_div) < 1e-11,
            "curl(u_div)={:.3e}",
            max_abs(&curl_div)
        );

        // Zero area-mean gauge check.
        let phi_mean: f64 = dec.star0().iter().zip(&hhd.phi).map(|(&a, &p)| a * p).sum();
        let psi_mean: f64 = dec
            .tri_areas()
            .iter()
            .zip(&hhd.psi)
            .map(|(&t, &p)| t * p)
            .sum();
        assert!(phi_mean.abs() < 1e-12);
        assert!(psi_mean.abs() < 1e-12);

        // Divergence-free projection matches u_curl and is idempotent.
        let u_proj = dec.project_divergence_free(&u, 1e-12, 3000).unwrap();
        let div_proj = dec.div(&u_proj).unwrap();
        assert!(
            max_abs(&div_proj) < 1e-10,
            "div(P u)={:.3e}",
            max_abs(&div_proj)
        );

        let proj_vs_curl = rel_l2_err(
            &u_proj,
            &hhd.u_curl,
            &dec.primal_lengths()
                .iter()
                .zip(dec.dual_lengths())
                .map(|(&d, &l)| d * l)
                .collect::<Vec<_>>(),
        );
        assert!(
            proj_vs_curl < 1e-10,
            "project_divergence_free != u_curl on S^2: {proj_vs_curl:.3e}"
        );

        let u_proj2 = dec.project_divergence_free(&u_proj, 1e-12, 3000).unwrap();
        let idem_err = u_proj
            .iter()
            .zip(&u_proj2)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            idem_err < 1e-10,
            "projection idempotence err={idem_err:.3e}"
        );
    }
}

#[test]
fn test_trisk_williamson2_geostrophic_balance_and_convergence() {
    let r = 6_371_220.0;
    let g = 9.80616;
    let u0 = 2.0 * PI * r / (12.0 * 86_400.0);
    let h0 = 2.94e4 / g;
    let t_total = 2.0 * 86_400.0; // 2 simulated days

    // 1. Convergence study across L1 -> L2 -> L3 at alpha = 0.
    let params0 = TriskParams::earth_williamson(0.0).unwrap();
    let mut h_errors = Vec::new();
    let mut u_errors = Vec::new();

    for (level, dt) in [(1u8, 1800.0_f64), (2u8, 900.0_f64), (3u8, 450.0_f64)] {
        let dec = catalan_a4_dec(level);
        let s0 = dec.williamson2_state(&params0, u0, h0, 0.0).unwrap();
        let d0 = dec.trisk_diagnostics(&s0, &params0).unwrap();

        // Exact zero Coriolis work normalized by KE*Omega scale.
        let work_scale = d0.total_energy * params0.omega;
        assert!(
            d0.coriolis_work.abs() / work_scale < 1e-14,
            "L{level} initial Coriolis work nonzero: {:.3e}",
            d0.coriolis_work.abs() / work_scale
        );

        let steps = (t_total / dt).round() as usize;
        let mut state = s0.clone();
        for _ in 0..steps {
            state = dec.trisk_step_rk4(&state, &params0, dt).unwrap();
        }
        let d1 = dec.trisk_diagnostics(&state, &params0).unwrap();

        let mass_drift = (d1.total_mass - d0.total_mass).abs() / d0.total_mass.abs();
        let energy_drift = (d1.total_energy - d0.total_energy).abs() / d0.total_energy.abs();
        let cor_work_rel = d1.coriolis_work.abs() / work_scale;
        let h_err = rel_l2_err(&state.h, &s0.h, dec.star0());
        let edge_w: Vec<f64> = dec
            .primal_lengths()
            .iter()
            .zip(dec.dual_lengths())
            .map(|(&d, &l)| d * l)
            .collect();
        let u_err = rel_l2_err(&state.u, &s0.u, &edge_w);

        assert!(mass_drift < 1e-14, "L{level} mass drift: {mass_drift:.3e}");
        assert!(
            energy_drift < 1e-7,
            "L{level} energy drift: {energy_drift:.3e}"
        );
        assert!(
            cor_work_rel < 1e-14,
            "L{level} Coriolis work: {cor_work_rel:.3e}"
        );
        assert!(d1.min_h > 0.0);

        h_errors.push(h_err);
        u_errors.push(u_err);
        println!(
            "[W2 alpha=0 L{level}] V={} E={} F={} h_L2={:.3e} u_L2={:.3e} mass_drift={:.3e} energy_drift={:.3e} cor_work={:.3e}",
            dec.vertex_count(),
            dec.edge_count(),
            dec.face_count(),
            h_err,
            u_err,
            mass_drift,
            energy_drift,
            cor_work_rel
        );
    }

    // Strict convergence across refinement levels L1 -> L2 -> L3.
    assert!(
        h_errors[1] < h_errors[0] && h_errors[2] < h_errors[1],
        "Williamson 2 height error did not converge across L1->L2->L3: {h_errors:?}"
    );
    assert!(
        u_errors[1] < u_errors[0] && u_errors[2] < u_errors[1],
        "Williamson 2 velocity error did not converge across L1->L2->L3: {u_errors:?}"
    );
    assert!(
        h_errors[2] < 5e-3,
        "Williamson 2 L3 height relative L2 error too large: {:.3e}",
        h_errors[2]
    );

    // 2. Tilted Williamson Test Case 2 at alpha = pi / 4 on L2.
    let alpha = PI / 4.0;
    let params_tilt = TriskParams::earth_williamson(alpha).unwrap();
    let dec2 = catalan_a4_dec(2);
    let st0 = dec2.williamson2_state(&params_tilt, u0, h0, alpha).unwrap();
    let dt0 = dec2.trisk_diagnostics(&st0, &params_tilt).unwrap();
    let work_scale = dt0.total_energy * params_tilt.omega;
    assert!(dt0.coriolis_work.abs() / work_scale < 1e-14);

    let dt = 900.0;
    let steps = (t_total / dt).round() as usize;
    let mut state = st0.clone();
    for _ in 0..steps {
        state = dec2.trisk_step_rk4(&state, &params_tilt, dt).unwrap();
    }
    let dt1 = dec2.trisk_diagnostics(&state, &params_tilt).unwrap();
    let mass_drift = (dt1.total_mass - dt0.total_mass).abs() / dt0.total_mass.abs();
    let energy_drift = (dt1.total_energy - dt0.total_energy).abs() / dt0.total_energy.abs();
    let h_err_tilt = rel_l2_err(&state.h, &st0.h, dec2.star0());

    assert!(mass_drift < 1e-14, "tilted mass drift: {mass_drift:.3e}");
    assert!(
        energy_drift < 1e-7,
        "tilted energy drift: {energy_drift:.3e}"
    );
    assert!(
        dt1.coriolis_work.abs() / work_scale < 1e-14,
        "tilted Coriolis work: {:.3e}",
        dt1.coriolis_work.abs() / work_scale
    );
    assert!(
        h_err_tilt < 2e-2,
        "tilted alpha=pi/4 height L2 error too large: {h_err_tilt:.3e}"
    );
    println!(
        "[W2 alpha=pi/4 L2] h_L2={:.3e} mass_drift={:.3e} energy_drift={:.3e} cor_work={:.3e}",
        h_err_tilt,
        mass_drift,
        energy_drift,
        dt1.coriolis_work.abs() / work_scale
    );
}

#[test]
fn test_trisk_williamson5_isolated_mountain() {
    let dec = catalan_a4_dec(2);
    let b = dec
        .williamson5_topography(2000.0, PI / 9.0, -PI / 2.0, PI / 6.0)
        .unwrap();
    assert!(b.iter().copied().fold(0.0_f64, f64::max) > 1000.0);

    let params = TriskParams::earth_williamson(0.0)
        .unwrap()
        .with_topography(b);
    let s0 = dec.williamson2_state(&params, 20.0, 5960.0, 0.0).unwrap();
    let d0 = dec.trisk_diagnostics(&s0, &params).unwrap();
    let work_scale = d0.total_energy * params.omega;

    let dt = 600.0;
    let steps = 288; // 2 simulated days
    let mut state = s0.clone();
    for _ in 0..steps {
        state = dec.trisk_step_rk4(&state, &params, dt).unwrap();
    }
    let d1 = dec.trisk_diagnostics(&state, &params).unwrap();

    let max_dh = state
        .h
        .iter()
        .zip(&s0.h)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let mass_drift = (d1.total_mass - d0.total_mass).abs() / d0.total_mass.abs();
    let energy_drift = (d1.total_energy - d0.total_energy).abs() / d0.total_energy.abs();
    let cor_work = d1.coriolis_work.abs() / work_scale;

    assert!(
        max_dh > 5.0,
        "Williamson 5 mountain should excite nontrivial gravity/Rossby waves (max_dh={max_dh})"
    );
    assert!(
        d1.min_h > 1000.0,
        "unexpected shallow layer min_h={}",
        d1.min_h
    );
    assert!(mass_drift < 1e-14, "W5 mass drift: {mass_drift:.3e}");
    assert!(energy_drift < 1e-7, "W5 energy drift: {energy_drift:.3e}");
    assert!(cor_work < 1e-14, "W5 Coriolis work: {cor_work:.3e}");
    assert!(d1.potential_enstrophy.is_finite() && d1.potential_enstrophy > 0.0);
    println!(
        "[W5 L2] max_dh={:.2}m min_h={:.2}m mass_drift={:.3e} energy_drift={:.3e} cor_work={:.3e}",
        max_dh, d1.min_h, mass_drift, energy_drift, cor_work
    );
}

#[test]
fn test_trisk_on_amr_2_to_1_mesh() {
    let center = Vec3::new(0.5, 0.6, 0.624_499_799_839_839_8).normalize();
    let amr = AmrRefinement::new(1, 2)
        .unwrap()
        .with_cap(center, 0.75, 2)
        .unwrap()
        .build_catalan_default()
        .unwrap();
    let dec = DecMesh::from_amr(&amr).unwrap();

    let params = TriskParams::earth_williamson(0.0).unwrap();
    let r = params.radius_meters;
    let u0 = 2.0 * PI * r / (12.0 * 86_400.0);
    let h0 = 2.94e4 / params.gravity;

    let s0 = dec.williamson2_state(&params, u0, h0, 0.0).unwrap();
    let d0 = dec.trisk_diagnostics(&s0, &params).unwrap();
    let work_scale = d0.total_energy * params.omega;

    let dt = 600.0;
    let steps = 144; // 1 simulated day across 2:1 AMR transition
    let mut state = s0.clone();
    for _ in 0..steps {
        state = dec.trisk_step_rk4(&state, &params, dt).unwrap();
    }
    let d1 = dec.trisk_diagnostics(&state, &params).unwrap();

    let mass_drift = (d1.total_mass - d0.total_mass).abs() / d0.total_mass.abs();
    let energy_drift = (d1.total_energy - d0.total_energy).abs() / d0.total_energy.abs();
    let cor_work = d1.coriolis_work.abs() / work_scale;
    let h_err = rel_l2_err(&state.h, &s0.h, dec.star0());

    assert!(mass_drift < 1e-14, "AMR TRiSK mass drift: {mass_drift:.3e}");
    assert!(
        energy_drift < 1e-7,
        "AMR TRiSK energy drift: {energy_drift:.3e}"
    );
    assert!(cor_work < 1e-14, "AMR TRiSK Coriolis work: {cor_work:.3e}");
    assert!(h_err < 3e-2, "AMR TRiSK Williamson 2 error: {h_err:.3e}");
    println!(
        "[TRiSK AMR 2:1] V={} E={} F={} h_L2={:.3e} mass_drift={:.3e} energy_drift={:.3e} cor_work={:.3e}",
        dec.vertex_count(),
        dec.edge_count(),
        dec.face_count(),
        h_err,
        mass_drift,
        energy_drift,
        cor_work
    );
}

#[test]
fn test_json_export_and_untrusted_error_paths() {
    let dec = catalan_a4_dec(1);
    let radius = 6_371_007.180_918_474;
    let doc = dec.to_json_document(radius).unwrap();
    assert_eq!(doc["schema"].as_str(), Some(DEC_SCHEMA));
    assert_eq!(doc["radiusMeters"].as_f64(), Some(radius));
    assert_eq!(doc["sites"].as_array().unwrap().len(), dec.vertex_count());
    assert_eq!(doc["faces"].as_array().unwrap().len(), dec.face_count());
    assert_eq!(doc["edges"].as_array().unwrap().len(), dec.edge_count());
    assert_eq!(doc["star0"].as_array().unwrap().len(), dec.vertex_count());
    assert_eq!(doc["star1"].as_array().unwrap().len(), dec.edge_count());
    assert_eq!(doc["star2"].as_array().unwrap().len(), dec.face_count());
    assert_eq!(
        doc["triskOffsets"].as_array().unwrap().len(),
        dec.edge_count() + 1
    );

    // Invalid radius_meters checks (zero, negative, NaN, Inf, square-overflow).
    for bad_r in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e200] {
        assert!(matches!(
            dec.to_json_document(bad_r),
            Err(DecError::InvalidParameter(_))
        ));
    }

    // Dimension mismatches and nonfinite values never panic.
    assert!(matches!(
        dec.d0(&[0.0; 3]),
        Err(DecError::DimensionMismatch)
    ));
    assert!(matches!(
        dec.d1(&[0.0; 3]),
        Err(DecError::DimensionMismatch)
    ));
    assert!(matches!(
        dec.div(&vec![f64::NAN; dec.edge_count()]),
        Err(DecError::InvalidParameter(_))
    ));
    assert!(matches!(
        dec.helmholtz_hodge_decompose(&vec![1.0; dec.edge_count()], 0.0, 100),
        Err(DecError::InvalidParameter(_))
    ));
    assert!(matches!(
        dec.helmholtz_hodge_decompose(&deterministic_vec(dec.edge_count(), 5), 1e-14, 1),
        Err(DecError::ConvergenceFailure)
    ));

    // Nonpositive thickness or negative dt rejected cleanly.
    let params = TriskParams::earth_williamson(0.0).unwrap();
    let bad_state = TriskState {
        h: vec![0.0; dec.vertex_count()],
        u: vec![0.0; dec.edge_count()],
    };
    assert!(matches!(
        dec.trisk_rhs(&bad_state, &params),
        Err(DecError::InvalidParameter(_))
    ));
    let good_state = dec.williamson2_state(&params, 20.0, 3000.0, 0.0).unwrap();
    assert!(matches!(
        dec.trisk_step_rk4(&good_state, &params, -10.0),
        Err(DecError::InvalidParameter(_))
    ));

    // Non-Delaunay spherical triangulations cleanly return Err(DecError::NotDelaunay):
    // (a) Triangulated cube (cocircular square faces -> zero empty-circumcap margin).
    let s = 1.0_f64 / 3.0_f64.sqrt();
    let v_cube = vec![
        Vec3::new(-s, -s, -s), // 0
        Vec3::new(s, -s, -s),  // 1
        Vec3::new(s, s, -s),   // 2
        Vec3::new(-s, s, -s),  // 3
        Vec3::new(-s, -s, s),  // 4
        Vec3::new(s, -s, s),   // 5
        Vec3::new(s, s, s),    // 6
        Vec3::new(-s, s, s),   // 7
    ];
    let f_cube = vec![
        [0, 3, 2],
        [0, 2, 1], // -z
        [4, 5, 6],
        [4, 6, 7], // +z
        [0, 1, 5],
        [0, 5, 4], // -y
        [2, 3, 7],
        [2, 7, 6], // +y
        [1, 2, 6],
        [1, 6, 5], // +x
        [3, 0, 4],
        [3, 4, 7], // -x
    ];
    let cube_mesh = TriMesh::new(v_cube, f_cube).unwrap();
    assert!(matches!(
        DecMesh::from_primal_delaunay(cube_mesh),
        Err(DecError::NotDelaunay)
    ));

    // (b) Strictly negative Delaunay margin by flipping one edge of pentakis_seed().
    let seed = pentakis_seed().unwrap();
    let verts = seed.vertices().to_vec();
    let mut faces = seed.faces().to_vec();
    let f0 = 0usize;
    let f1 = seed.neighbors()[f0][0].unwrap() as usize;
    let [a, b, c] = faces[f0]; // edge opposite local vertex 0 is (b, c)
    let d = *faces[f1].iter().find(|&&v| v != b && v != c).unwrap();
    faces[f0] = [a, b, d];
    faces[f1] = [a, d, c];
    let flipped = TriMesh::new(verts, faces).unwrap();
    assert!(matches!(
        DecMesh::from_primal_delaunay(flipped),
        Err(DecError::NotDelaunay)
    ));
}

#[test]
fn test_trisk_deep_review_regressions() {
    let dec = catalan_a4_dec(1);
    let params = TriskParams::earth_williamson(0.0).unwrap();
    let good_state = dec.williamson2_state(&params, 20.0, 3000.0, 0.0).unwrap();

    // 1. Huge 1e200 and tiny 1e-20 rotation axes rejected (never silently Vec3::ZERO).
    for bad_axis in [
        Vec3::new(1e200, 0.0, 0.0),
        Vec3::new(0.0, -1e200, 1e200),
        Vec3::new(1e-20, 0.0, 0.0),
        Vec3::ZERO,
        Vec3::NAN,
        Vec3::INFINITY,
    ] {
        assert!(matches!(
            TriskParams::new(6_371_220.0, 9.80616, 7.292e-5, bad_axis),
            Err(DecError::InvalidParameter(_))
        ));
    }
    let mut mutated_params = params.clone();
    mutated_params.rotation_axis = Vec3::new(1e200, 0.0, 0.0);
    assert!(matches!(
        dec.trisk_coriolis_f(&mutated_params),
        Err(DecError::InvalidParameter(_))
    ));
    assert!(matches!(
        dec.trisk_rhs(&good_state, &mutated_params),
        Err(DecError::InvalidParameter(_))
    ));
    assert!(matches!(
        dec.trisk_diagnostics(&good_state, &mutated_params),
        Err(DecError::InvalidParameter(_))
    ));
    assert!(matches!(
        dec.trisk_step_rk4(&good_state, &mutated_params, 0.0),
        Err(DecError::InvalidParameter(_))
    ));

    // 2. Tiny positive h = 1e-300 overflowing PV / tendencies / diagnostics rejected cleanly.
    let fast_params = TriskParams::new(1.0, 9.8, 1e10, Vec3::Z).unwrap();
    let tiny_h_zero_u = TriskState {
        h: vec![1e-300; dec.vertex_count()],
        u: vec![0.0; dec.edge_count()],
    };
    assert!(matches!(
        dec.trisk_rhs(&tiny_h_zero_u, &fast_params),
        Err(DecError::InvalidParameter(_))
    ));
    assert!(matches!(
        dec.trisk_diagnostics(&tiny_h_zero_u, &fast_params),
        Err(DecError::InvalidParameter(_))
    ));

    let tiny_h_earth_diag_overflow = TriskState {
        h: vec![1e-300; dec.vertex_count()],
        u: deterministic_vec(dec.edge_count(), 101)
            .into_iter()
            .map(|v| v * 1e5)
            .collect(),
    };
    assert!(matches!(
        dec.trisk_diagnostics(&tiny_h_earth_diag_overflow, &params),
        Err(DecError::InvalidParameter(_))
    ));

    let tiny_h_earth_rhs_overflow = TriskState {
        h: vec![1e-300; dec.vertex_count()],
        u: deterministic_vec(dec.edge_count(), 102)
            .into_iter()
            .map(|v| v * 1e18)
            .collect(),
    };
    assert!(matches!(
        dec.trisk_rhs(&tiny_h_earth_rhs_overflow, &params),
        Err(DecError::InvalidParameter(_))
    ));

    // 3. dt == 0.0 must still validate h > 0 and finiteness of h and u.
    for bad_h in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        let mut s = good_state.clone();
        s.h[0] = bad_h;
        assert!(matches!(
            dec.trisk_step_rk4(&s, &params, 0.0),
            Err(DecError::InvalidParameter(_))
        ));
    }
    for bad_u in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = good_state.clone();
        s.u[0] = bad_u;
        assert!(matches!(
            dec.trisk_step_rk4(&s, &params, 0.0),
            Err(DecError::InvalidParameter(_))
        ));
    }
    let unchanged = dec.trisk_step_rk4(&good_state, &params, 0.0).unwrap();
    assert_eq!(unchanged.h, good_state.h);
    assert_eq!(unchanged.u, good_state.u);
}
