use catalan_dggs::{
    Vec3,
    amr::{AmrError, AmrLimits, AmrMesh, AmrRefinement},
    dec::DecMesh,
    geographic::Surface,
    native::{Family, Limits, NativeGrid},
    remap::{
        AREA_CLOSURE_TOLERANCE, ConservativeRemapper, OVERLAP_RELATIVE_THRESHOLD, RemapError,
        SPHERE_AREA, SphericalCellMesh,
    },
    spherical::SphericalPolygon,
};

fn smooth_harmonic(p: Vec3) -> f64 {
    // Smooth low-order spherical harmonic combination: Y_1^0 + Y_2^2 + Y_3^1-like polynomial on S^2.
    1.5 + 0.8 * p.z + 1.2 * (p.x * p.x - p.y * p.y) + 0.6 * p.x * p.y * p.z
}

fn discontinuous_field(p: Vec3) -> f64 {
    if p.z > 0.25 && p.x > -0.2 {
        10.0
    } else if p.y < -0.4 {
        -3.5
    } else {
        1.25
    }
}

fn weighted_inner_product(areas: &[f64], a: &[f64], b: &[f64]) -> f64 {
    areas
        .iter()
        .zip(a.iter())
        .zip(b.iter())
        .map(|((&w, &x), &y)| w * x * y)
        .sum()
}

fn weighted_mass(areas: &[f64], u: &[f64]) -> f64 {
    areas.iter().zip(u.iter()).map(|(&a, &v)| a * v).sum()
}

fn relative_l2_error(areas: &[f64], approx: &[f64], exact: &[f64]) -> f64 {
    let num: f64 = areas
        .iter()
        .zip(approx.iter())
        .zip(exact.iter())
        .map(|((&a, &u), &e)| a * (u - e).powi(2))
        .sum();
    let den: f64 = areas
        .iter()
        .zip(exact.iter())
        .map(|(&a, &e)| a * e * e)
        .sum();
    (num / den).sqrt()
}

fn verify_bvh_matches_brute_force(
    source: &SphericalCellMesh,
    target: &SphericalCellMesh,
    remapper: &ConservativeRemapper,
) {
    let mut brute_pairs = Vec::new();
    for (i, t_poly) in target.polygons.iter().enumerate() {
        let t_area = target.areas[i];
        for (j, s_poly) in source.polygons.iter().enumerate() {
            let s_area = source.areas[j];
            let ov = s_poly.intersection_area(t_poly);
            if ov > OVERLAP_RELATIVE_THRESHOLD * s_area.min(t_area) {
                brute_pairs.push((i, j, ov));
            }
        }
    }

    let mut bvh_pairs = Vec::with_capacity(remapper.nnz());
    for i in 0..target.len() {
        for e in remapper.r_offsets[i]..remapper.r_offsets[i + 1] {
            bvh_pairs.push((i, remapper.r_indices[e], remapper.r_overlaps[e]));
        }
    }

    assert_eq!(
        bvh_pairs.len(),
        brute_pairs.len(),
        "BVH pair count {} != brute-force pair count {} for {} -> {}",
        bvh_pairs.len(),
        brute_pairs.len(),
        source.name,
        target.name
    );
    for (bvh, brute) in bvh_pairs.iter().zip(brute_pairs.iter()) {
        assert_eq!(bvh.0, brute.0, "target index mismatch");
        assert_eq!(bvh.1, brute.1, "source index mismatch");
        assert!(
            (bvh.2 - brute.2).abs() <= 1e-15,
            "overlap mismatch at ({}, {}): {} vs {}",
            bvh.0,
            bvh.1,
            bvh.2,
            brute.2
        );
    }
}

fn verify_remapper_invariants(
    source: &SphericalCellMesh,
    target: &SphericalCellMesh,
    remapper: &ConservativeRemapper,
) {
    assert!(remapper.max_row_closure_error < AREA_CLOSURE_TOLERANCE);
    assert!(remapper.max_col_closure_error < AREA_CLOSURE_TOLERANCE);

    // 1. Constant field preservation (< 1e-14).
    let const_src = vec![3.75_f64; source.len()];
    let const_1 = remapper.remap_first_order(&const_src).unwrap();
    let const_2 = remapper.remap_second_order(&const_src).unwrap();
    let const_adj = remapper
        .remap_adjoint(&vec![3.75_f64; target.len()])
        .unwrap();
    for &v in &const_1 {
        assert!((v - 3.75).abs() < 1e-14, "1st-order constant error: {v}");
    }
    for &v in &const_2 {
        assert!((v - 3.75).abs() < 1e-14, "2nd-order constant error: {v}");
    }
    for &v in &const_adj {
        assert!((v - 3.75).abs() < 1e-14, "adjoint constant error: {v}");
    }

    // 2. Smooth harmonic field: mass conservation (< 1e-14), adjoint identity (< 1e-14),
    //    and 2nd-order accuracy strictly better than 1st-order!
    let u_s: Vec<f64> = source.centers.iter().map(|&c| smooth_harmonic(c)).collect();
    let u_t_exact: Vec<f64> = target.centers.iter().map(|&c| smooth_harmonic(c)).collect();
    let u_t1 = remapper.remap_first_order(&u_s).unwrap();
    let u_t2 = remapper.remap_second_order(&u_s).unwrap();

    let mass_s = weighted_mass(&source.areas, &u_s);
    let mass_t1 = weighted_mass(&target.areas, &u_t1);
    let mass_t2 = weighted_mass(&target.areas, &u_t2);
    assert!(
        (mass_t1 - mass_s).abs() / mass_s.abs().max(1.0) < 1e-14,
        "1st-order mass conservation failed for {} -> {}: {} vs {}",
        source.name,
        target.name,
        mass_t1,
        mass_s
    );
    assert!(
        (mass_t2 - mass_s).abs() / mass_s.abs().max(1.0) < 1e-14,
        "2nd-order mass conservation failed for {} -> {}: {} vs {}",
        source.name,
        target.name,
        mass_t2,
        mass_s
    );

    // Exact discrete L2 adjoint identity: <R u_s, u_t>_{M_t} == <u_s, P u_t>_{M_s}.
    let v_t: Vec<f64> = target
        .centers
        .iter()
        .map(|&c| 0.4 + 1.1 * c.x - 0.7 * c.y + 0.9 * c.z * c.z)
        .collect();
    let pv_s = remapper.remap_adjoint(&v_t).unwrap();
    let lhs = weighted_inner_product(&target.areas, &u_t1, &v_t);
    let rhs = weighted_inner_product(&source.areas, &u_s, &pv_s);
    assert!(
        (lhs - rhs).abs() / lhs.abs().max(1.0) < 1e-14,
        "adjoint identity failed for {} -> {}: lhs={lhs}, rhs={rhs}",
        source.name,
        target.name
    );

    // Adjoint mass conservation (< 1e-14).
    let mass_vt = weighted_mass(&target.areas, &v_t);
    let mass_pvs = weighted_mass(&source.areas, &pv_s);
    assert!(
        (mass_pvs - mass_vt).abs() / mass_vt.abs().max(1.0) < 1e-14,
        "adjoint mass conservation failed: {mass_pvs} vs {mass_vt}"
    );

    // 2nd-order L2 error strictly lower than 1st-order on smooth spherical harmonic!
    let l2_1 = relative_l2_error(&target.areas, &u_t1, &u_t_exact);
    let l2_2 = relative_l2_error(&target.areas, &u_t2, &u_t_exact);
    let rel_m1 = (mass_t1 - mass_s).abs() / mass_s.abs().max(1.0);
    let rel_m2 = (mass_t2 - mass_s).abs() / mass_s.abs().max(1.0);
    let rel_adj = (lhs - rhs).abs() / lhs.abs().max(1.0);
    println!(
        "[remap {} -> {}] nnz={}, row_cl={:.2e}, col_cl={:.2e}, mass1={:.2e}, mass2={:.2e}, adj={:.2e}, L2_1={:.4e}, L2_2={:.4e} ({:.2}x better)",
        source.name,
        target.name,
        remapper.nnz(),
        remapper.max_row_closure_error,
        remapper.max_col_closure_error,
        rel_m1,
        rel_m2,
        rel_adj,
        l2_1,
        l2_2,
        l2_1 / l2_2,
    );
    assert!(
        l2_2 < l2_1,
        "2nd-order L2 ({l2_2:.3e}) not lower than 1st-order L2 ({l2_1:.3e}) for {} -> {}",
        source.name,
        target.name
    );

    // 3. Discontinuous field: strict discrete maximum principle + exact mass conservation!
    let d_s: Vec<f64> = source
        .centers
        .iter()
        .map(|&c| discontinuous_field(c))
        .collect();
    let d_min = d_s.iter().copied().fold(f64::INFINITY, f64::min);
    let d_max = d_s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let d_t1 = remapper.remap_first_order(&d_s).unwrap();
    let d_t2 = remapper.remap_second_order(&d_s).unwrap();
    for &v in &d_t1 {
        assert!(
            v >= d_min - 1e-13 && v <= d_max + 1e-13,
            "1st-order DMP violated: {v} not in [{d_min}, {d_max}]"
        );
    }
    for &v in &d_t2 {
        assert!(
            v >= d_min - 1e-13 && v <= d_max + 1e-13,
            "2nd-order DMP violated: {v} not in [{d_min}, {d_max}]"
        );
    }
    let d_mass_s = weighted_mass(&source.areas, &d_s);
    let d_mass_t2 = weighted_mass(&target.areas, &d_t2);
    assert!(
        (d_mass_t2 - d_mass_s).abs() / d_mass_s.abs().max(1.0) < 1e-14,
        "discontinuous 2nd-order mass failed: {d_mass_t2} vs {d_mass_s}"
    );
}

#[test]
fn global_mesh_constructors_close_to_4pi() {
    let a4 = NativeGrid::default_grid().unwrap();
    let a3 = NativeGrid::primal_dual(Family::Hexagon, Surface::Wgs84Authalic, Limits::default())
        .unwrap();
    let a7 = NativeGrid::primal_dual(Family::Hexagon7, Surface::Wgs84Authalic, Limits::default())
        .unwrap();
    let tri = NativeGrid::icosahedral(Family::Triangle).unwrap();

    let meshes = [
        SphericalCellMesh::from_native_grid(&a4, 1).unwrap(),
        SphericalCellMesh::from_native_grid(&a4, 2).unwrap(),
        SphericalCellMesh::from_native_grid(&a3, 2).unwrap(),
        SphericalCellMesh::from_native_grid(&a7, 1).unwrap(),
        SphericalCellMesh::from_native_grid(&tri, 1).unwrap(),
        SphericalCellMesh::regular_lon_lat(3, 2).unwrap(),
        SphericalCellMesh::regular_lon_lat(24, 12).unwrap(),
        SphericalCellMesh::regular_lon_lat(36, 18).unwrap(),
        SphericalCellMesh::cubed_sphere_s2(1).unwrap(),
        SphericalCellMesh::cubed_sphere_s2(6).unwrap(),
        SphericalCellMesh::healpix_like(1).unwrap(),
        SphericalCellMesh::healpix_like(4).unwrap(),
    ];

    for mesh in &meshes {
        let residual = (mesh.total_area() - SPHERE_AREA).abs();
        assert!(
            residual < 1e-12,
            "mesh {} area closure residual {residual:.3e} >= 1e-12",
            mesh.name
        );
        assert!(mesh.areas.iter().all(|&a| a > 0.0));
        assert!(mesh.cap_cosines.iter().all(|&c| c > 0.0 && c <= 1.0));
    }

    // Round-trip via from_polygons.
    let custom = SphericalCellMesh::from_polygons(
        meshes[9].polygons.clone(),
        Some((1000..1000 + meshes[9].len() as u128).collect()),
    )
    .unwrap();
    assert_eq!(custom.len(), 6 * 36);
    assert!((custom.total_area() - SPHERE_AREA).abs() < 1e-12);
}

#[test]
fn latlon_and_catalan_a4_bidirectional_bvh_and_conservation() {
    let a4_grid = NativeGrid::default_grid().unwrap();
    let a4_l2 = SphericalCellMesh::from_native_grid(&a4_grid, 2).unwrap();
    let latlon = SphericalCellMesh::regular_lon_lat(36, 18).unwrap();

    let fwd = ConservativeRemapper::build(&latlon, &a4_l2, 200_000).unwrap();
    verify_bvh_matches_brute_force(&latlon, &a4_l2, &fwd);
    verify_remapper_invariants(&latlon, &a4_l2, &fwd);

    let rev = ConservativeRemapper::build(&a4_l2, &latlon, 200_000).unwrap();
    verify_bvh_matches_brute_force(&a4_l2, &latlon, &rev);
    verify_remapper_invariants(&a4_l2, &latlon, &rev);

    // Verify JSON export schema.
    let doc = fwd.to_json_document();
    assert_eq!(doc["schema"], "catalan-cross-dggs-remap-v1");
    assert_eq!(doc["sourceCount"], latlon.len());
    assert_eq!(doc["targetCount"], a4_l2.len());
    assert_eq!(doc["overlapCount"], fwd.nnz());
}

#[test]
fn cubed_sphere_s2_and_catalan_a4_bidirectional_bvh_and_conservation() {
    let a4_grid = NativeGrid::default_grid().unwrap();
    let a4_l2 = SphericalCellMesh::from_native_grid(&a4_grid, 2).unwrap();
    let s2 = SphericalCellMesh::cubed_sphere_s2(8).unwrap();

    let fwd = ConservativeRemapper::build(&s2, &a4_l2, 200_000).unwrap();
    verify_bvh_matches_brute_force(&s2, &a4_l2, &fwd);
    verify_remapper_invariants(&s2, &a4_l2, &fwd);

    let rev = ConservativeRemapper::build(&a4_l2, &s2, 200_000).unwrap();
    verify_bvh_matches_brute_force(&a4_l2, &s2, &rev);
    verify_remapper_invariants(&a4_l2, &s2, &rev);
}

#[test]
fn healpix_like_and_catalan_a4_bidirectional_bvh_and_conservation() {
    let a4_grid = NativeGrid::default_grid().unwrap();
    let a4_l2 = SphericalCellMesh::from_native_grid(&a4_grid, 2).unwrap();
    let hp = SphericalCellMesh::healpix_like(6).unwrap();

    let fwd = ConservativeRemapper::build(&hp, &a4_l2, 200_000).unwrap();
    verify_bvh_matches_brute_force(&hp, &a4_l2, &fwd);
    verify_remapper_invariants(&hp, &a4_l2, &fwd);

    let rev = ConservativeRemapper::build(&a4_l2, &hp, 200_000).unwrap();
    verify_bvh_matches_brute_force(&a4_l2, &hp, &rev);
    verify_remapper_invariants(&a4_l2, &hp, &rev);
}

#[test]
fn catalan_cross_aperture_a3_a4_a7_chain_conservation_and_accuracy() {
    let a3_grid =
        NativeGrid::primal_dual(Family::Hexagon, Surface::Wgs84Authalic, Limits::default())
            .unwrap();
    let a4_grid = NativeGrid::default_grid().unwrap();
    let a7_grid =
        NativeGrid::primal_dual(Family::Hexagon7, Surface::Wgs84Authalic, Limits::default())
            .unwrap();

    let a3 = SphericalCellMesh::from_native_grid(&a3_grid, 2).unwrap();
    let a4 = SphericalCellMesh::from_native_grid(&a4_grid, 2).unwrap();
    let a7 = SphericalCellMesh::from_native_grid(&a7_grid, 1).unwrap();

    let r_a3_a4 = ConservativeRemapper::build(&a3, &a4, 200_000).unwrap();
    verify_bvh_matches_brute_force(&a3, &a4, &r_a3_a4);
    verify_remapper_invariants(&a3, &a4, &r_a3_a4);

    let r_a4_a7 = ConservativeRemapper::build(&a4, &a7, 200_000).unwrap();
    verify_bvh_matches_brute_force(&a4, &a7, &r_a4_a7);
    verify_remapper_invariants(&a4, &a7, &r_a4_a7);

    let r_a7_a3 = ConservativeRemapper::build(&a7, &a3, 200_000).unwrap();
    verify_bvh_matches_brute_force(&a7, &a3, &r_a7_a3);
    verify_remapper_invariants(&a7, &a3, &r_a7_a3);

    // Full 3-aperture cycle A3 -> A4 -> A7 -> A3 conserves global mass to < 1e-14!
    let u0: Vec<f64> = a3.centers.iter().map(|&c| smooth_harmonic(c)).collect();
    let u1 = r_a3_a4.remap_second_order(&u0).unwrap();
    let u2 = r_a4_a7.remap_second_order(&u1).unwrap();
    let u3 = r_a7_a3.remap_second_order(&u2).unwrap();
    let m0 = weighted_mass(&a3.areas, &u0);
    let m3 = weighted_mass(&a3.areas, &u3);
    assert!((m3 - m0).abs() / m0.abs() < 1e-14);
}

#[test]
fn error_handling_and_resource_limits() {
    assert!(matches!(
        SphericalCellMesh::regular_lon_lat(2, 4),
        Err(RemapError::InvalidParameter(_))
    ));
    assert!(matches!(
        SphericalCellMesh::regular_lon_lat(4, 1),
        Err(RemapError::InvalidParameter(_))
    ));
    assert!(matches!(
        SphericalCellMesh::cubed_sphere_s2(0),
        Err(RemapError::InvalidParameter(_))
    ));
    assert!(matches!(
        SphericalCellMesh::healpix_like(0),
        Err(RemapError::InvalidParameter(_))
    ));
    assert!(matches!(
        SphericalCellMesh::from_polygons(Vec::new(), None),
        Err(RemapError::EmptyMesh)
    ));

    // Partial global mesh fails 4pi AreaClosure check.
    let s2 = SphericalCellMesh::cubed_sphere_s2(2).unwrap();
    assert!(matches!(
        SphericalCellMesh::from_polygons(s2.polygons[..3].to_vec(), None),
        Err(RemapError::AreaClosure)
    ));
    assert!(matches!(
        SphericalCellMesh::from_polygons(s2.polygons.clone(), Some(vec![0, 1])),
        Err(RemapError::DimensionMismatch)
    ));

    // Resource limit & field dimension/NaN validation.
    let ll = SphericalCellMesh::regular_lon_lat(12, 6).unwrap();
    assert!(matches!(
        ConservativeRemapper::build(&ll, &s2, 0),
        Err(RemapError::InvalidParameter(_))
    ));
    assert!(matches!(
        ConservativeRemapper::build(&ll, &s2, 5),
        Err(RemapError::ResourceLimit)
    ));

    let remapper = ConservativeRemapper::build(&ll, &s2, 10_000).unwrap();
    assert!(matches!(
        remapper.remap_first_order(&[1.0, 2.0]),
        Err(RemapError::DimensionMismatch)
    ));
    assert!(matches!(
        remapper.remap_second_order(&[1.0, 2.0]),
        Err(RemapError::DimensionMismatch)
    ));
    assert!(matches!(
        remapper.remap_adjoint(&[1.0, 2.0]),
        Err(RemapError::DimensionMismatch)
    ));

    let mut bad = vec![1.0; ll.len()];
    bad[0] = f64::NAN;
    assert!(matches!(
        remapper.remap_first_order(&bad),
        Err(RemapError::InvalidParameter(_))
    ));
    assert!(matches!(
        remapper.remap_second_order(&bad),
        Err(RemapError::InvalidParameter(_))
    ));
}

#[test]
fn second_order_small_amplitude_preserves_positivity_and_dmp() {
    let a4_grid = NativeGrid::default_grid().unwrap();
    let a4_l2 = SphericalCellMesh::from_native_grid(&a4_grid, 2).unwrap();
    let latlon = SphericalCellMesh::regular_lon_lat(36, 18).unwrap();

    let fwd = ConservativeRemapper::build(&latlon, &a4_l2, 200_000).unwrap();
    let rev = ConservativeRemapper::build(&a4_l2, &latlon, 200_000).unwrap();

    let amp = 1e-15_f64;

    // 1. Discontinuous tracer patch in [0.0, 1e-15] (tests scale-invariant Barth-Jespersen limiter).
    let step_ll: Vec<f64> = latlon
        .centers
        .iter()
        .map(|&c| if c.z > 0.1 && c.x > -0.2 { amp } else { 0.0 })
        .collect();
    let step_a4 = fwd.remap_second_order(&step_ll).unwrap();
    let min_v = step_a4.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = step_a4.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        min_v >= 0.0,
        "2nd-order small-amplitude step violated positivity: min={min_v:.6e}"
    );
    assert!(
        max_v <= amp * (1.0 + 1e-13),
        "2nd-order small-amplitude step violated DMP upper bound: max={max_v:.6e}"
    );
    let mass_s = weighted_mass(&latlon.areas, &step_ll);
    let mass_t = weighted_mass(&a4_l2.areas, &step_a4);
    assert!(
        (mass_t - mass_s).abs() / mass_s < 1e-14,
        "small-amplitude step mass conservation failed: {mass_t:.6e} vs {mass_s:.6e}"
    );

    // 2. Smooth non-negative ramp in [0.0, 1e-15] in both directions.
    let ramp_ll: Vec<f64> = latlon
        .centers
        .iter()
        .map(|&c| amp * (0.5 * (c.z + 1.0)).clamp(0.0, 1.0))
        .collect();
    let ramp_a4 = fwd.remap_second_order(&ramp_ll).unwrap();
    let ramp_min = ramp_a4.iter().copied().fold(f64::INFINITY, f64::min);
    let ramp_max = ramp_a4.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        ramp_min >= 0.0 && ramp_max <= amp,
        "2nd-order small-amplitude ramp violated [0, 1e-15]: [{ramp_min:.6e}, {ramp_max:.6e}]"
    );

    let step_a4_src: Vec<f64> = a4_l2
        .centers
        .iter()
        .map(|&c| if c.y > 0.0 && c.z > -0.1 { amp } else { 0.0 })
        .collect();
    let step_ll_out = rev.remap_second_order(&step_a4_src).unwrap();
    let rev_min = step_ll_out.iter().copied().fold(f64::INFINITY, f64::min);
    let rev_max = step_ll_out
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        rev_min >= 0.0,
        "reverse 2nd-order small-amplitude violated positivity: min={rev_min:.6e}"
    );
    assert!(
        rev_max <= amp * (1.0 + 1e-13),
        "reverse 2nd-order small-amplitude violated DMP upper bound: max={rev_max:.6e}"
    );
}

#[test]
fn tiny_regional_cells_bvh_and_cap_radius_cancellation_free() {
    // Center the regional patch at the North Pole so tangent offsets (u, v) retain
    // full 53-bit precision without O(1) + O(1e-7) coordinate rounding.
    let patch_pt = |u: f64, v: f64| -> Vec3 {
        let z = (1.0 - u * u - v * v).sqrt();
        Vec3::new(u, v, z)
    };

    let make_regional_grid = |half_width: f64, n: usize| -> SphericalCellMesh {
        let mut polys = Vec::with_capacity(n * n);
        for j in 0..n {
            let v0 = -half_width + 2.0 * half_width * (j as f64) / (n as f64);
            let v1 = -half_width + 2.0 * half_width * ((j + 1) as f64) / (n as f64);
            for i in 0..n {
                let u0 = -half_width + 2.0 * half_width * (i as f64) / (n as f64);
                let u1 = -half_width + 2.0 * half_width * ((i + 1) as f64) / (n as f64);
                let verts = vec![
                    patch_pt(u0, v0),
                    patch_pt(u1, v0),
                    patch_pt(u1, v1),
                    patch_pt(u0, v1),
                ];
                polys.push(SphericalPolygon::new(verts).unwrap());
            }
        }
        SphericalCellMesh::from_regional_polygons(polys, None).unwrap()
    };

    // Sub-meter regional patch: half_width = 2e-7 rad (~1.27 m on Earth), cells r ~ 7e-8..1e-7 rad.
    let src = make_regional_grid(2e-7, 4);
    let tgt = make_regional_grid(2e-7, 5);

    for i in 0..src.len() {
        let r = src.cap_radius(i);
        // Cell side = 1e-7 rad -> half-diagonal = sqrt(2)/2 * 1e-7 ~ 7.071e-8 rad.
        assert!(
            r > 6.5e-8 && r < 8.0e-8,
            "unexpected cap_radius at r~7e-8: {r:.6e}"
        );
    }

    let remapper = ConservativeRemapper::build(&src, &tgt, 10_000).unwrap();
    verify_bvh_matches_brute_force(&src, &tgt, &remapper);
    assert!(remapper.max_row_closure_error < AREA_CLOSURE_TOLERANCE);
    assert!(remapper.max_col_closure_error < AREA_CLOSURE_TOLERANCE);

    // Exact constant preservation & mass conservation on tiny regional patch.
    let u_s: Vec<f64> = (0..src.len()).map(|k| 1.0 + 0.25 * (k as f64)).collect();
    let u_t1 = remapper.remap_first_order(&u_s).unwrap();
    let u_t2 = remapper.remap_second_order(&u_s).unwrap();
    let m_s = weighted_mass(&src.areas, &u_s);
    let m_t1 = weighted_mass(&tgt.areas, &u_t1);
    let m_t2 = weighted_mass(&tgt.areas, &u_t2);
    assert!((m_t1 - m_s).abs() / m_s < 1e-13);
    assert!((m_t2 - m_s).abs() / m_s < 1e-13);

    // Centimeter-scale patch (r ~ 7e-9 rad) where cap_cosines rounds to exact 1.0 (acos == 0.0!):
    // cancellation-free cap_radii + metric_angle BVH still finds 100% of overlaps!
    let ultra_src = make_regional_grid(1e-8, 2);
    let ultra_tgt = make_regional_grid(1e-8, 3);
    for i in 0..ultra_src.len() {
        assert_eq!(ultra_src.cap_cosines[i], 1.0);
        let r = ultra_src.cap_radius(i);
        assert!(
            r > 6.5e-9 && r < 8.0e-9,
            "cap_radius suffered cancellation at r~7e-9: {r:.6e}"
        );
    }
    let ultra_remapper = ConservativeRemapper::build(&ultra_src, &ultra_tgt, 10_000).unwrap();
    verify_bvh_matches_brute_force(&ultra_src, &ultra_tgt, &ultra_remapper);
    assert!(ultra_remapper.max_row_closure_error < AREA_CLOSURE_TOLERANCE);
    assert!(ultra_remapper.max_col_closure_error < AREA_CLOSURE_TOLERANCE);
}

#[test]
fn amr_dec_and_smooth_catalan_conservative_remapping_and_json_fields() {
    // 1. Storm-refined AMR L2 -> L3 (SliceDice and SmoothCatalan grids) + level <= 30 guard.
    let storm = Vec3::new(0.6, 0.5, (1.0 - 0.36 - 0.25_f64).sqrt()).normalize();
    let amr = AmrRefinement::new(2, 3)
        .unwrap()
        .with_cap(storm, 0.55, 3)
        .unwrap()
        .build_catalan_default()
        .unwrap();
    let smooth_a4_hex = AmrRefinement::default_smooth_catalan_a4_grid().unwrap();
    let smooth_amr = AmrRefinement::new(1, 2)
        .unwrap()
        .with_cap(storm, 0.6, 2)
        .unwrap()
        .build(&smooth_a4_hex)
        .unwrap();
    assert!(smooth_amr.cell_count() > 122);

    // Schema max level 30 validation on AmrMesh constructors.
    let bad_levels = vec![31u8; amr.cell_count()];
    assert!(matches!(
        AmrMesh::from_primal_with_lawson(
            amr.primal_mesh().vertices().to_vec(),
            amr.primal_mesh().faces().to_vec(),
            bad_levels,
            10_000,
        ),
        Err(AmrError::InvalidParameter(
            "cell level exceeds schema maximum 30"
        ))
    ));
    assert!(matches!(
        amr.refine_barycenter_faces(&[0], 31, AmrLimits::default()),
        Err(AmrError::InvalidParameter(
            "cell level exceeds schema maximum 30"
        ))
    ));

    // 2. LatLon <-> AMR conservative remapping + JSON export verification.
    let amr_mesh = SphericalCellMesh::from_amr(&amr).unwrap();
    assert_eq!(amr_mesh.len(), amr.cell_count());
    assert!((amr_mesh.total_area() - SPHERE_AREA).abs() < 1e-11);

    let latlon = SphericalCellMesh::regular_lon_lat(36, 18).unwrap();
    let ll_to_amr = ConservativeRemapper::build(&latlon, &amr_mesh, 250_000).unwrap();
    verify_bvh_matches_brute_force(&latlon, &amr_mesh, &ll_to_amr);
    verify_remapper_invariants(&latlon, &amr_mesh, &ll_to_amr);

    let amr_to_ll = ConservativeRemapper::build(&amr_mesh, &latlon, 250_000).unwrap();
    verify_bvh_matches_brute_force(&amr_mesh, &latlon, &amr_to_ll);
    verify_remapper_invariants(&amr_mesh, &latlon, &amr_to_ll);

    // Verify new JSON keys: rBalancedOverlaps, sourceCenters, targetCenters.
    let doc = ll_to_amr.to_json_document();
    assert_eq!(doc["schema"], "catalan-cross-dggs-remap-v1");
    let src_centers = doc["sourceCenters"].as_array().unwrap();
    let tgt_centers = doc["targetCenters"].as_array().unwrap();
    let target_areas = doc["targetAreas"].as_array().unwrap();
    let r_offsets = doc["rOffsets"].as_array().unwrap();
    let r_bal = doc["rBalancedOverlaps"].as_array().unwrap();
    let r_weights = doc["rWeights"].as_array().unwrap();
    assert_eq!(src_centers.len(), latlon.len());
    assert_eq!(tgt_centers.len(), amr_mesh.len());
    assert_eq!(r_bal.len(), ll_to_amr.nnz());
    assert_eq!(r_weights.len(), ll_to_amr.nnz());
    for t in 0..amr_mesh.len() {
        let a_t = target_areas[t].as_f64().unwrap();
        let start = r_offsets[t].as_u64().unwrap() as usize;
        let end = r_offsets[t + 1].as_u64().unwrap() as usize;
        for k in start..end {
            let w = r_weights[k].as_f64().unwrap();
            let bal = r_bal[k].as_f64().unwrap();
            assert_eq!(
                w,
                bal / a_t,
                "rWeights[{k}] must equal rBalancedOverlaps[{k}] / targetAreas[{t}]"
            );
        }
    }

    // 3. LatLon <-> DEC (SmoothCatalan L2 and DEC-from-AMR) conservative remapping.
    let dec_smooth = DecMesh::from_smooth_catalan(2, 50_000).unwrap();
    let dec_mesh = SphericalCellMesh::from_dec(&dec_smooth).unwrap();
    assert_eq!(dec_mesh.len(), dec_smooth.vertex_count());
    assert!((dec_mesh.total_area() - SPHERE_AREA).abs() < 1e-11);

    let ll_to_dec = ConservativeRemapper::build(&latlon, &dec_mesh, 250_000).unwrap();
    verify_bvh_matches_brute_force(&latlon, &dec_mesh, &ll_to_dec);
    verify_remapper_invariants(&latlon, &dec_mesh, &ll_to_dec);

    let dec_to_ll = ConservativeRemapper::build(&dec_mesh, &latlon, 250_000).unwrap();
    verify_bvh_matches_brute_force(&dec_mesh, &latlon, &dec_to_ll);
    verify_remapper_invariants(&dec_mesh, &latlon, &dec_to_ll);

    let dec_from_amr = DecMesh::from_amr(&amr).unwrap();
    let dec_amr_mesh = SphericalCellMesh::from_dec(&dec_from_amr).unwrap();
    assert_eq!(dec_amr_mesh.len(), amr_mesh.len());
    assert!((dec_amr_mesh.total_area() - SPHERE_AREA).abs() < 1e-11);

    // 4. SmoothCatalan <-> SliceDice conservative remapping.
    let smooth_grid = NativeGrid::smooth_catalan_grid().unwrap();
    let slicedice_grid = NativeGrid::default_grid().unwrap();
    let smooth_l2 = SphericalCellMesh::from_native_grid(&smooth_grid, 2).unwrap();
    let slicedice_l2 = SphericalCellMesh::from_native_grid(&slicedice_grid, 2).unwrap();

    let sc_to_sd = ConservativeRemapper::build(&smooth_l2, &slicedice_l2, 250_000).unwrap();
    verify_bvh_matches_brute_force(&smooth_l2, &slicedice_l2, &sc_to_sd);
    verify_remapper_invariants(&smooth_l2, &slicedice_l2, &sc_to_sd);

    let sd_to_sc = ConservativeRemapper::build(&slicedice_l2, &smooth_l2, 250_000).unwrap();
    verify_bvh_matches_brute_force(&slicedice_l2, &smooth_l2, &sd_to_sc);
    verify_remapper_invariants(&slicedice_l2, &smooth_l2, &sd_to_sc);
}
