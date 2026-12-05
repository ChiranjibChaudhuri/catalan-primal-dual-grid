//! Integration tests for conforming primal-Delaunay / dual-Voronoi spherical AMR.

use catalan_dggs::{
    Vec3,
    amr::{AMR_SCHEMA, AmrError, AmrLimits, AmrMesh, AmrRefinement, SphericalCap},
    analytic_base::pentakis_seed,
    hex_a3::{Aperture, HexA3},
    mesh::MeshError,
};

fn storm_center() -> Vec3 {
    let lat = 25.0_f64.to_radians();
    let lon = 40.0_f64.to_radians();
    Vec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()).normalize()
}

fn spherical_angle(a: Vec3, b: Vec3) -> f64 {
    2.0 * (b - a).length().atan2((b + a).length())
}

fn assert_operator_invariants(mesh: &AmrMesh) {
    let n = mesh.cell_count();
    let areas = mesh.areas();
    let offsets = mesh.offsets();
    let neighbors = mesh.neighbors();
    let conds = mesh.conductances();

    // 1. Area closure and strict positivity.
    let area_sum: f64 = areas.iter().sum();
    assert!(
        (area_sum - 4.0 * std::f64::consts::PI).abs() < 1e-11,
        "area closure failed: diff={:.3e}",
        (area_sum - 4.0 * std::f64::consts::PI).abs()
    );
    assert!(mesh.area_closure_error() < 1e-11);
    assert!(mesh.min_delaunay_margin() > 0.0);
    assert!(mesh.max_orthogonality_error() < 1e-12);
    assert!(conds.iter().all(|&c| c.is_finite() && c > 0.0));

    // 2. Reciprocal stiffness symmetry: S_ij == S_ji == -c_ij.
    for i in 0..n {
        let a0 = offsets[i] as usize;
        let a1 = offsets[i + 1] as usize;
        for k in a0..a1 {
            let j = neighbors[k] as usize;
            let b0 = offsets[j] as usize;
            let b1 = offsets[j + 1] as usize;
            let back = (b0..b1)
                .find(|&m| neighbors[m] as usize == i)
                .expect("missing reciprocal AMR edge");
            assert!(
                (conds[k] - conds[back]).abs() <= 1e-15 * conds[k].max(1.0),
                "asymmetric conductance on ({i}, {j})"
            );
        }
    }

    // 3. Constant kernel ||L 1||_inf < 1e-11.
    let ones = vec![1.0; n];
    let l_ones = mesh.laplacian(&ones).unwrap();
    let const_err = l_ones.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    assert!(const_err < 1e-11, "constant kernel error {const_err:.3e}");

    // 4. Global mass conservation & strictly negative semi-definite Dirichlet energy
    //    across deterministic pseudo-random fields.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..16 {
        let mut u = Vec::with_capacity(n);
        for _ in 0..n {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let val = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
            u.push(val);
        }
        let lu = mesh.laplacian(&u).unwrap();
        let mass_flux: f64 = areas.iter().zip(&lu).map(|(&a, &x)| a * x).sum();
        let flux_scale: f64 = areas.iter().zip(&lu).map(|(&a, &x)| a * x.abs()).sum();
        assert!(
            mass_flux.abs() / flux_scale.max(1e-30) < 1e-14,
            "mass conservation drift {:.3e}",
            mass_flux.abs() / flux_scale.max(1e-30)
        );

        let energy: f64 = areas
            .iter()
            .zip(&u)
            .zip(&lu)
            .map(|((&a, &ui), &lui)| a * ui * lui)
            .sum();
        assert!(
            energy < 0.0,
            "Dirichlet energy not strictly negative: {energy}"
        );

        // Exact identity: u^T M L u == -0.5 * sum_{i,j} c_ij (u_i - u_j)^2.
        let mut half_edge_energy = 0.0;
        for i in 0..n {
            let a0 = offsets[i] as usize;
            let a1 = offsets[i + 1] as usize;
            for k in a0..a1 {
                let d = u[i] - u[neighbors[k] as usize];
                half_edge_energy -= 0.5 * conds[k] * d * d;
            }
        }
        assert!(
            (energy - half_edge_energy).abs() / half_edge_energy.abs().max(1e-30) < 1e-13,
            "Dirichlet energy edge identity mismatch"
        );
    }
}

/// Evaluate exact zonal Legendre expansion of Gaussian diffusion on unit S^2.
fn exact_gaussian_diffusion(sigma: f64, kappa_t: f64, cos_thetas: &[f64]) -> Vec<f64> {
    let l_max = 100usize;
    let n_quad = 200usize;
    // Composite midpoint rule in theta in [0, pi] with sin(theta) Jacobian is spectral/smooth
    // for analytic integrands; 400 points gives >14 digits for sigma=0.11.
    let n_q = n_quad * 2;
    let dth = std::f64::consts::PI / (n_q as f64);
    let mut coeffs = vec![0.0; l_max + 1];
    for q in 0..n_q {
        let th = (q as f64 + 0.5) * dth;
        let mu = th.cos();
        let w = th.sin() * dth;
        let f_val = 1.0 + (-0.5 * (th / sigma).powi(2)).exp();
        let mut p_prev = 1.0;
        let mut p_curr = mu;
        coeffs[0] += 0.5 * w * f_val * p_prev;
        coeffs[1] += 1.5 * w * f_val * p_curr;
        for (l, c_slot) in coeffs.iter_mut().enumerate().skip(2) {
            let lf = l as f64;
            let p_next = ((2.0 * lf - 1.0) * mu * p_curr - (lf - 1.0) * p_prev) / lf;
            *c_slot += 0.5 * (2.0 * lf + 1.0) * w * f_val * p_next;
            p_prev = p_curr;
            p_curr = p_next;
        }
    }
    for (l, c_slot) in coeffs.iter_mut().enumerate() {
        let lf = l as f64;
        *c_slot *= (-lf * (lf + 1.0) * kappa_t).exp();
    }
    cos_thetas
        .iter()
        .map(|&mu| {
            let mu = mu.clamp(-1.0, 1.0);
            let mut p_prev = 1.0;
            let mut p_curr = mu;
            let mut sum = coeffs[0] + coeffs[1] * p_curr;
            for (l, &cl) in coeffs.iter().enumerate().skip(2) {
                let lf = l as f64;
                let p_next = ((2.0 * lf - 1.0) * mu * p_curr - (lf - 1.0) * p_prev) / lf;
                sum += cl * p_next;
                p_prev = p_curr;
                p_curr = p_next;
            }
            sum
        })
        .collect()
}

fn rk4_diffuse(mesh: &AmrMesh, u0: &[f64], t_end: f64, n_steps: usize) -> Vec<f64> {
    let dt = t_end / (n_steps as f64);
    let n = u0.len();
    let mut u = u0.to_vec();
    let mut tmp = vec![0.0; n];
    for _ in 0..n_steps {
        let k1 = mesh.laplacian(&u).unwrap();
        for i in 0..n {
            tmp[i] = u[i] + 0.5 * dt * k1[i];
        }
        let k2 = mesh.laplacian(&tmp).unwrap();
        for i in 0..n {
            tmp[i] = u[i] + 0.5 * dt * k2[i];
        }
        let k3 = mesh.laplacian(&tmp).unwrap();
        for i in 0..n {
            tmp[i] = u[i] + dt * k3[i];
        }
        let k4 = mesh.laplacian(&tmp).unwrap();
        for i in 0..n {
            u[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    u
}

#[test]
fn storm_amr_l2_l3_l4_structure_lawson_and_operators() {
    let center = storm_center();
    let amr = AmrRefinement::new(2, 4)
        .unwrap()
        .with_cap(center, 0.66, 3)
        .unwrap()
        .with_cap(center, 0.44, 4)
        .unwrap()
        .build_catalan_default()
        .unwrap();

    // >6x DOF savings compared to uniform L4 (7,682 cells).
    assert!(
        amr.cell_count() < 1200 && amr.cell_count() > 600,
        "unexpected AMR cell count {}",
        amr.cell_count()
    );
    // Red-green transition produces convex 5-, 6-, and 7+ sided polygons.
    assert!(amr.degrees().contains(&5));
    assert!(amr.degrees().contains(&6));
    assert!(amr.degrees().contains(&7));
    // Mandatory post-closure Lawson flips execute and restore strict Delaunay margin.
    assert!(
        amr.lawson_flip_count() > 0,
        "expected Lawson flips across adjacent green transitions"
    );
    assert!(amr.min_delaunay_margin() > 1e-4);
    assert_operator_invariants(&amr);
}

#[test]
fn pentagon_apex_amr_grading_and_closure() {
    let seed = pentakis_seed().unwrap();
    let pent_center = seed.vertices()[0];
    let amr = AmrRefinement::new(2, 4)
        .unwrap()
        .with_cap(pent_center, 0.66, 3)
        .unwrap()
        .with_cap(pent_center, 0.44, 4)
        .unwrap()
        .build_catalan_default()
        .unwrap();

    assert!(amr.cell_count() < 1200);
    assert!(amr.min_delaunay_margin() > 1e-3);
    assert_operator_invariants(&amr);
}

#[test]
fn mixed_aperture_a4_a3_amr_transition() {
    let grid = AmrRefinement::default_catalan_a4_grid().unwrap();
    let center = storm_center();
    let mixed =
        AmrRefinement::mixed_aperture_a4_a3(&grid, 2, center, 0.36, 0.62, AmrLimits::default())
            .unwrap();

    // Coarse L2 = 482; mixed A4->A3 adds fine A4 + A3 barycenter sites.
    assert!(mixed.cell_count() > 540 && mixed.cell_count() < 800);
    assert!(mixed.lawson_flip_count() > 0);
    assert!(mixed.min_delaunay_margin() > 1e-4);
    assert_operator_invariants(&mixed);
}

#[test]
fn conservative_lts_and_spherical_diffusion_accuracy_matches_uniform_l4() {
    let grid = AmrRefinement::default_catalan_a4_grid().unwrap();
    let center = storm_center();

    let uni_l2 = AmrRefinement::new(2, 2).unwrap().build(&grid).unwrap();
    let uni_l4 = AmrRefinement::new(4, 4).unwrap().build(&grid).unwrap();
    let amr = AmrRefinement::new(2, 4)
        .unwrap()
        .with_cap(center, 0.66, 3)
        .unwrap()
        .with_cap(center, 0.44, 4)
        .unwrap()
        .build(&grid)
        .unwrap();

    assert_eq!(uni_l2.cell_count(), 482);
    assert_eq!(uni_l4.cell_count(), 7682);
    assert!(uni_l4.cell_count() > 6 * amr.cell_count());

    let sigma = 0.11;
    let t_end = 0.008;
    let eval_radius = 0.28;

    let run_eval = |mesh: &AmrMesh| -> (f64, f64, f64) {
        let thetas: Vec<f64> = mesh
            .sites()
            .iter()
            .map(|&p| spherical_angle(p, center))
            .collect();
        let cos_th: Vec<f64> = thetas.iter().map(|&t| t.cos()).collect();
        let u0: Vec<f64> = thetas
            .iter()
            .map(|&t| 1.0 + (-0.5 * (t / sigma).powi(2)).exp())
            .collect();
        let u_exact = exact_gaussian_diffusion(sigma, t_end, &cos_th);
        let u_num = rk4_diffuse(mesh, &u0, t_end, 60);

        let m0: f64 = mesh.areas().iter().zip(&u0).map(|(&a, &v)| a * v).sum();
        let m1: f64 = mesh.areas().iter().zip(&u_num).map(|(&a, &v)| a * v).sum();
        let mass_drift = (m1 - m0).abs() / m0.abs();

        let (mut err_sq, mut patch_area, mut linf) = (0.0, 0.0, 0.0_f64);
        for i in 0..mesh.cell_count() {
            if thetas[i] < eval_radius {
                let e = (u_num[i] - u_exact[i]).abs();
                err_sq += mesh.areas()[i] * e * e;
                patch_area += mesh.areas()[i];
                linf = linf.max(e);
            }
        }
        ((err_sq / patch_area).sqrt(), linf, mass_drift)
    };

    let (l2_err_coarse, _, mass_l2) = run_eval(&uni_l2);
    let (l2_err_fine, linf_fine, mass_l4) = run_eval(&uni_l4);
    let (l2_err_amr, linf_amr, mass_amr) = run_eval(&amr);

    assert!(mass_l2 < 1e-14 && mass_l4 < 1e-14 && mass_amr < 1e-14);
    // AMR inside the storm patch closely matches Uniform L4 and beats Uniform L2 by >15x.
    assert!(
        l2_err_amr < l2_err_fine * 1.06,
        "AMR L2 {l2_err_amr:.4e} did not match L4 {l2_err_fine:.4e}"
    );
    assert!(
        (linf_amr - linf_fine).abs() / linf_fine < 0.05,
        "AMR Linf {linf_amr:.4e} diverged from L4 {linf_fine:.4e}"
    );
    assert!(
        l2_err_amr * 15.0 < l2_err_coarse,
        "AMR {l2_err_amr:.4e} not >15x better than L2 {l2_err_coarse:.4e}"
    );

    // Verify smoothed LTS tier invariant |tier[i] - tier[j]| <= 1 and exact mass conservation.
    let tiers = amr.lts_tiers();
    assert!(*tiers.iter().max().unwrap() >= 3);
    for i in 0..amr.cell_count() {
        let a0 = amr.offsets()[i] as usize;
        let a1 = amr.offsets()[i + 1] as usize;
        for &j in &amr.neighbors()[a0..a1] {
            assert!(tiers[i].abs_diff(tiers[j as usize]) <= 1);
        }
    }

    let u0_amr: Vec<f64> = amr
        .sites()
        .iter()
        .map(|&p| 1.0 + (-0.5 * (spherical_angle(p, center) / sigma).powi(2)).exp())
        .collect();
    let m0: f64 = amr.areas().iter().zip(&u0_amr).map(|(&a, &v)| a * v).sum();

    let u_step = amr
        .diffuse_step(&u0_amr, 0.5 * amr.max_stable_unit_step())
        .unwrap();
    let m_step: f64 = amr.areas().iter().zip(&u_step).map(|(&a, &v)| a * v).sum();
    assert!((m_step - m0).abs() / m0 < 1e-14);

    let u_lts = amr.lts_diffuse_step(&u0_amr, t_end, 0.7).unwrap();
    let m_lts: f64 = amr.areas().iter().zip(&u_lts).map(|(&a, &v)| a * v).sum();
    assert!(
        (m_lts - m0).abs() / m0 < 1e-14,
        "LTS mass drift {:.3e}",
        (m_lts - m0).abs() / m0
    );
    // LTS preserves discrete bounds of heat diffusion.
    let u0_min = u0_amr.iter().copied().fold(f64::INFINITY, f64::min);
    let u0_max = u0_amr.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        u_lts
            .iter()
            .all(|&v| v >= u0_min - 1e-12 && v <= u0_max + 1e-12)
    );

    // Reject CFL violation on diffuse_step.
    assert!(
        amr.diffuse_step(&u0_amr, 1.5 * amr.max_stable_unit_step())
            .is_err()
    );
}

#[test]
fn json_schema_export_and_error_handling() {
    let center = storm_center();
    let amr = AmrRefinement::new(2, 3)
        .unwrap()
        .with_cap(center, 0.45, 3)
        .unwrap()
        .build_catalan_default()
        .unwrap();

    let radius = 6_371_007.180_918_474;
    let doc = amr.to_json_document(radius).unwrap();
    let encoded = serde_json::to_string(&doc).unwrap();
    let decoded: serde_json::Value = serde_json::from_str(&encoded).unwrap();

    assert_eq!(decoded["schema"], AMR_SCHEMA);
    assert_eq!(decoded["sites"].as_array().unwrap().len(), amr.cell_count());
    assert_eq!(
        decoded["cellLevels"].as_array().unwrap().len(),
        amr.cell_count()
    );
    assert_eq!(decoded["areas"].as_array().unwrap().len(), amr.cell_count());
    assert_eq!(
        decoded["offsets"].as_array().unwrap().len(),
        amr.cell_count() + 1
    );
    assert_eq!(
        decoded["neighbors"].as_array().unwrap().len(),
        amr.neighbors().len()
    );
    assert_eq!(
        decoded["edgeDistances"].as_array().unwrap().len(),
        amr.edge_distances().len()
    );
    assert_eq!(
        decoded["dualLengths"].as_array().unwrap().len(),
        amr.dual_lengths().len()
    );
    assert_eq!(
        decoded["conductances"].as_array().unwrap().len(),
        amr.conductances().len()
    );
    assert_eq!(
        decoded["ltsTiers"].as_array().unwrap().len(),
        amr.cell_count()
    );
    assert_eq!(decoded["radiusMeters"].as_f64().unwrap(), radius);
    assert!(decoded["maxStableUnitStep"].as_f64().unwrap() > 0.0);
    assert!(decoded["minDelaunayMargin"].as_f64().unwrap() > 0.0);
    assert!(decoded["maxOrthogonalityError"].as_f64().unwrap() < 1e-12);
    assert!(decoded["lawsonFlips"].as_u64().is_some());

    // Error handling checks: non-A4 grid, bad level range, tight budget.
    let a3_grid = HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Three).unwrap();
    assert!(matches!(
        AmrRefinement::new(1, 2).unwrap().build(&a3_grid),
        Err(AmrError::NonA4Grid)
    ));
    assert!(matches!(
        AmrRefinement::new(3, 2),
        Err(AmrError::InvalidLevelRange { coarse: 3, fine: 2 })
    ));
    let tight = AmrLimits {
        max_faces: 100,
        max_sites: 100,
        max_lawson_flips: 100,
    };
    assert!(matches!(
        AmrRefinement::new(2, 3)
            .unwrap()
            .with_limits(tight)
            .build_catalan_default(),
        Err(AmrError::ResourceLimit)
    ));
}

#[test]
fn coarse_equal_fine_a3_barycenter_ring_and_refine_barycenter_faces() {
    let grid = AmrRefinement::default_catalan_a4_grid().unwrap();
    let center = storm_center();

    // coarse_level == fine_level with A3 barycenter ring must insert barycenter sites.
    let ring_mesh = AmrRefinement::new(2, 2)
        .unwrap()
        .with_a3_barycenter_ring(center, 0.0, 0.45)
        .unwrap()
        .build(&grid)
        .unwrap();
    assert!(
        ring_mesh.cell_count() > 482,
        "expected A3 barycenter sites when coarse_level == fine_level, got {}",
        ring_mesh.cell_count()
    );
    assert!(ring_mesh.cell_levels().contains(&3));
    assert_operator_invariants(&ring_mesh);

    // Direct post-construction barycenter refinement via refine_barycenter_faces.
    let uni_l2 = AmrRefinement::new(2, 2).unwrap().build(&grid).unwrap();
    let refined = uni_l2
        .refine_barycenter_faces(&[0, 1, 2, 10], 3, AmrLimits::default())
        .unwrap();
    assert_eq!(refined.cell_count(), uni_l2.cell_count() + 4);
    assert_operator_invariants(&refined);

    // Duplicate face indices are deduplicated; OOB index returns InvalidParameter.
    let dedup = uni_l2
        .refine_barycenter_faces(&[0, 0, 5], 3, AmrLimits::default())
        .unwrap();
    assert_eq!(dedup.cell_count(), uni_l2.cell_count() + 2);
    assert!(matches!(
        uni_l2.refine_barycenter_faces(
            &[uni_l2.primal_mesh().faces().len()],
            3,
            AmrLimits::default()
        ),
        Err(AmrError::InvalidParameter(_))
    ));
}

#[test]
fn from_primal_with_lawson_validation_and_regular_tetrahedron_degree3() {
    let s = 1.0 / 3.0_f64.sqrt();
    let tetra_sites = vec![
        Vec3::new(s, s, s),
        Vec3::new(s, -s, -s),
        Vec3::new(-s, s, -s),
        Vec3::new(-s, -s, s),
    ];
    // Include one intentionally inward-oriented face to verify orient_faces_outward.
    let tetra_faces = vec![[0, 1, 2], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    let mesh =
        AmrMesh::from_primal_with_lawson(tetra_sites.clone(), tetra_faces.clone(), vec![0; 4], 100)
            .unwrap();
    assert_eq!(mesh.cell_count(), 4);
    assert_eq!(mesh.degrees(), &[3, 3, 3, 3]);
    for &a in mesh.areas() {
        assert!((a - std::f64::consts::PI).abs() < 1e-12);
    }
    assert_operator_invariants(&mesh);
    let doc = mesh.to_json_document(6_371_007.0).unwrap();
    assert_eq!(doc["degrees"].as_array().unwrap().len(), 4);

    // Untrusted inputs must return typed errors with zero panics.
    assert!(matches!(
        AmrMesh::from_primal_with_lawson(tetra_sites.clone(), vec![], vec![0; 4], 10),
        Err(AmrError::Mesh(MeshError::Empty))
    ));
    assert!(matches!(
        AmrMesh::from_primal_with_lawson(
            tetra_sites[..3].to_vec(),
            vec![[0, 1, 2]],
            vec![0; 3],
            10
        ),
        Err(AmrError::Mesh(MeshError::NotSphere))
    ));
    assert!(matches!(
        AmrMesh::from_primal_with_lawson(tetra_sites.clone(), tetra_faces.clone(), vec![0; 3], 10),
        Err(AmrError::InvalidParameter(_))
    ));
    assert!(matches!(
        AmrMesh::from_primal_with_lawson(
            tetra_sites.clone(),
            vec![[0, 1, 99], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            vec![0; 4],
            10,
        ),
        Err(AmrError::Mesh(MeshError::BadVertexIndex))
    ));
    assert!(matches!(
        AmrMesh::from_primal_with_lawson(
            tetra_sites.clone(),
            vec![[0, 0, 2], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            vec![0; 4],
            10,
        ),
        Err(AmrError::Mesh(MeshError::Degenerate))
    ));
    let mut nan_sites = tetra_sites.clone();
    nan_sites[1] = Vec3::new(f64::NAN, 0.0, 0.0);
    assert!(matches!(
        AmrMesh::from_primal_with_lawson(nan_sites, tetra_faces.clone(), vec![0; 4], 10),
        Err(AmrError::Mesh(MeshError::NotUnitSphere))
    ));
    let mut non_unit = tetra_sites.clone();
    non_unit[2] = Vec3::new(2.0, 0.0, 0.0);
    assert!(matches!(
        AmrMesh::from_primal_with_lawson(non_unit, tetra_faces.clone(), vec![0; 4], 10),
        Err(AmrError::Mesh(MeshError::NotUnitSphere))
    ));
    let mut overflow_sites = tetra_sites;
    overflow_sites[0] = Vec3::new(1e200, 0.0, 0.0);
    assert!(matches!(
        AmrMesh::from_primal_with_lawson(overflow_sites, tetra_faces, vec![0; 4], 10),
        Err(AmrError::Mesh(MeshError::NotUnitSphere))
    ));
}

#[test]
fn vertex_grading_false_build_with_predicate_and_small_subface_cap() {
    let grid = AmrRefinement::default_catalan_a4_grid().unwrap();
    let center = storm_center();

    let edge_graded = AmrRefinement::new(2, 4)
        .unwrap()
        .with_vertex_grading(false)
        .build_with_predicate(&grid, |p| {
            let ang = spherical_angle(p, center);
            if ang < 0.35 {
                4
            } else if ang < 0.58 {
                3
            } else {
                2
            }
        })
        .unwrap();
    assert!(edge_graded.cell_count() > 550);
    assert_eq!(*edge_graded.cell_levels().iter().max().unwrap(), 4);
    assert_operator_invariants(&edge_graded);

    // Small sub-face cap well smaller than an L2 face must still be detected by build().
    let tiny_cap_mesh = AmrRefinement::new(2, 4)
        .unwrap()
        .with_cap(Vec3::new(0.23, -0.71, 0.66).normalize(), 0.005, 4)
        .unwrap()
        .build(&grid)
        .unwrap();
    assert_eq!(*tiny_cap_mesh.cell_levels().iter().max().unwrap(), 4);
    assert_operator_invariants(&tiny_cap_mesh);
}

#[test]
fn strict_max_faces_limit_and_deep_l2_to_l8_lawson_stability() {
    let grid = AmrRefinement::default_catalan_a4_grid().unwrap();
    let center = storm_center();

    // Strict max_faces enforcement at multi-level AMR (including finest level offset == span).
    let baseline = AmrRefinement::new(2, 4)
        .unwrap()
        .with_cap(center, 0.50, 3)
        .unwrap()
        .with_cap(center, 0.30, 4)
        .unwrap()
        .build(&grid)
        .unwrap();
    let exact_faces = baseline.primal_mesh().faces().len();
    assert!(exact_faces > 960);

    let limit_one_short = AmrLimits {
        max_faces: exact_faces - 1,
        max_sites: 200_000,
        max_lawson_flips: 1_000_000,
    };
    assert!(matches!(
        AmrRefinement::new(2, 4)
            .unwrap()
            .with_cap(center, 0.50, 3)
            .unwrap()
            .with_cap(center, 0.30, 4)
            .unwrap()
            .with_limits(limit_one_short)
            .build(&grid),
        Err(AmrError::ResourceLimit)
    ));

    // Deep L2 -> L8 nested AMR verifies cancellation-free tangent-frame Lawson stability.
    let deep = AmrRefinement::new(2, 8)
        .unwrap()
        .with_cap(center, 0.40, 3)
        .unwrap()
        .with_cap(center, 0.22, 4)
        .unwrap()
        .with_cap(center, 0.11, 5)
        .unwrap()
        .with_cap(center, 0.055, 6)
        .unwrap()
        .with_cap(center, 0.027, 7)
        .unwrap()
        .with_cap(center, 0.013, 8)
        .unwrap()
        .build(&grid)
        .unwrap();

    assert_eq!(*deep.cell_levels().iter().max().unwrap(), 8);
    assert!(deep.lawson_flip_count() > 0);
    assert!(deep.min_delaunay_margin() > 0.0);
    assert!(deep.area_closure_error() < 1e-11);
    assert!(deep.max_orthogonality_error() < 1e-11);
    assert_operator_invariants(&deep);
}

#[test]
fn lts_diffuse_step_numerical_accuracy_and_safety_guards() {
    let grid = AmrRefinement::default_catalan_a4_grid().unwrap();
    let center = storm_center();
    let amr = AmrRefinement::new(2, 4)
        .unwrap()
        .with_cap(center, 0.66, 3)
        .unwrap()
        .with_cap(center, 0.44, 4)
        .unwrap()
        .build(&grid)
        .unwrap();

    let sigma = 0.11;
    let t_end = 0.008;
    let eval_radius = 0.28;
    let thetas: Vec<f64> = amr
        .sites()
        .iter()
        .map(|&p| spherical_angle(p, center))
        .collect();
    let cos_th: Vec<f64> = thetas.iter().map(|&t| t.cos()).collect();
    let u0: Vec<f64> = thetas
        .iter()
        .map(|&t| 1.0 + (-0.5 * (t / sigma).powi(2)).exp())
        .collect();
    let u_exact = exact_gaussian_diffusion(sigma, t_end, &cos_th);
    let u_lts = amr.lts_diffuse_step(&u0, t_end, 0.5).unwrap();

    let m0: f64 = amr.areas().iter().zip(&u0).map(|(&a, &v)| a * v).sum();
    let m1: f64 = amr.areas().iter().zip(&u_lts).map(|(&a, &v)| a * v).sum();
    assert!((m1 - m0).abs() / m0 < 1e-14);

    let (mut err_sq, mut patch_area) = (0.0, 0.0);
    for i in 0..amr.cell_count() {
        if thetas[i] < eval_radius {
            let e = u_lts[i] - u_exact[i];
            err_sq += amr.areas()[i] * e * e;
            patch_area += amr.areas()[i];
        }
    }
    let l2_err_lts = (err_sq / patch_area).sqrt();
    assert!(
        l2_err_lts < 2e-2,
        "LTS diffusion L2 error too large: {l2_err_lts:.4e}"
    );

    // DoS / CFL substep cap guards on huge macro_dt and tiny cfl_safety.
    assert!(matches!(
        amr.lts_diffuse_step(&u0, 1e20, 0.5),
        Err(AmrError::ResourceLimit)
    ));
    assert!(matches!(
        amr.lts_diffuse_step(&u0, f64::MAX, 0.5),
        Err(AmrError::ResourceLimit)
    ));
    assert!(matches!(
        amr.lts_diffuse_step(&u0, 1.0, 1e-12),
        Err(AmrError::ResourceLimit)
    ));
    assert!(matches!(
        amr.lts_diffuse_step(&u0, 1.0, 1e-320),
        Err(AmrError::ResourceLimit)
    ));

    // Reject length mismatches and non-finite fields in laplacian, diffuse_step, and lts_diffuse_step.
    assert!(matches!(
        amr.laplacian(&u0[..10]),
        Err(AmrError::InvalidParameter(_))
    ));
    let mut u_nan = u0.clone();
    u_nan[0] = f64::NAN;
    assert!(matches!(
        amr.laplacian(&u_nan),
        Err(AmrError::InvalidParameter(_))
    ));
    assert!(matches!(
        amr.diffuse_step(&u_nan, 0.0),
        Err(AmrError::InvalidParameter(_))
    ));
    assert!(matches!(
        amr.lts_diffuse_step(&u_nan, 0.0, 0.5),
        Err(AmrError::InvalidParameter(_))
    ));
    let mut u_inf = u0;
    u_inf[1] = f64::INFINITY;
    assert!(matches!(
        amr.diffuse_step(&u_inf, 0.5 * amr.max_stable_unit_step()),
        Err(AmrError::InvalidParameter(_))
    ));
    assert!(matches!(
        amr.lts_diffuse_step(&u_inf, 1e-4, 0.5),
        Err(AmrError::InvalidParameter(_))
    ));
}

#[test]
fn invalid_radius_and_spherical_cap_overflow_guards() {
    let amr = AmrRefinement::new(2, 2)
        .unwrap()
        .build_catalan_default()
        .unwrap();

    for bad_radius in [
        0.0,
        -10.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e200,
    ] {
        assert!(
            matches!(
                amr.to_json_document(bad_radius),
                Err(AmrError::InvalidParameter(_))
            ),
            "expected error for radius {bad_radius}"
        );
    }

    // Overflow vectors whose squared length overflows to +inf must be rejected.
    assert!(matches!(
        SphericalCap::new(Vec3::new(1e200, 0.0, 0.0), 0.5, 3),
        Err(AmrError::InvalidParameter(_))
    ));
    assert!(matches!(
        SphericalCap::new(Vec3::new(1e200, 1e200, 1e200), 0.5, 3),
        Err(AmrError::InvalidParameter(_))
    ));
    assert!(matches!(
        AmrRefinement::new(2, 3).unwrap().with_a3_barycenter_ring(
            Vec3::new(1e200, 0.0, 0.0),
            0.1,
            0.5
        ),
        Err(AmrError::InvalidParameter(_))
    ));

    // Derived PartialEq / Eq traits work cleanly.
    assert_eq!(AmrLimits::default(), AmrLimits::default());
    let cap_a = SphericalCap::new(Vec3::new(1.0, 0.0, 0.0), 0.5, 3).unwrap();
    let cap_b = SphericalCap::new(Vec3::new(2.0, 0.0, 0.0), 0.5, 3).unwrap();
    assert_eq!(cap_a, cap_b);
}
