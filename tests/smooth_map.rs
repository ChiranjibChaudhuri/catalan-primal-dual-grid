use catalan_dggs::{
    Vec3,
    analytic_base::{BaseError, paper_pentakis_base, pentakis_seed, slice_dice_inverse},
    hex_a3::{HexA3, HexCell},
    hex_metric::HexQuery,
    mesh::TriMesh,
    smooth_map::{
        SmoothCatalanFrame, smooth_catalan_forward, smooth_catalan_inverse, smooth_pentakis_base,
    },
};

fn ordered_face(seed: &TriMesh, fi: usize) -> ([u32; 3], [Vec3; 3]) {
    let f = seed.faces()[fi];
    let apex = f.iter().position(|&v| v < 12).unwrap();
    let ids = [f[apex], f[(apex + 1) % 3], f[(apex + 2) % 3]];
    let pts = ids.map(|v| seed.vertices()[v as usize]);
    (ids, pts)
}

fn voronoi_area_metrics(mesh: TriMesh) -> (f64, f64, f64, f64) {
    let n = mesh.vertices().len();
    let grid = HexA3::new(mesh).unwrap();
    grid.validate_base_delaunay().unwrap();
    let mut query = HexQuery::new(&grid, n * 4 + 64);
    let mut areas = Vec::with_capacity(n);
    for v in 0..n as u64 {
        let a = query
            .area(HexCell {
                resolution: 0,
                vertex: v,
            })
            .unwrap();
        assert!(a > 0.0 && a.is_finite());
        areas.push(a);
    }
    let total: f64 = areas.iter().sum();
    assert!((total - 4.0 * std::f64::consts::PI).abs() < 1e-11);
    let mean = total / n as f64;
    let min_a = areas.iter().copied().fold(f64::INFINITY, f64::min);
    let max_a = areas.iter().copied().fold(0.0_f64, f64::max);
    let var = areas.iter().map(|a| (a / mean - 1.0).powi(2)).sum::<f64>() / n as f64;
    (max_a / min_a, var.sqrt(), min_a / mean, max_a / mean)
}

#[test]
fn ih_reflection_symmetry_and_all_90_seams_match_to_machine_precision() {
    let seed = pentakis_seed().unwrap();
    let mut seam_pairs_checked = 0usize;

    for fi in 0..seed.faces().len() {
        let (ids_f, pts_f) = ordered_face(&seed, fi);
        let frame_f = SmoothCatalanFrame::new(pts_f).unwrap();
        let frame_mirror = SmoothCatalanFrame::new([pts_f[0], pts_f[2], pts_f[1]]).unwrap();

        // Exact (v, w) <-> (w, v) reflection symmetry on every face.
        for &(u, v, w) in &[
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.3, 0.7),
            (0.4, 0.6, 0.0),
            (0.25, 0.15, 0.60),
            (0.7, 0.2, 0.1),
        ] {
            let p1 = frame_f.inverse([u, v, w]).unwrap();
            let p2 = frame_mirror.inverse([u, w, v]).unwrap();
            assert!(
                (p1 - p2).length() < 1e-15,
                "reflection mismatch on face {fi}: {}",
                (p1 - p2).length()
            );
        }

        // Exact great-circle seam matching across all 3 edges of every face.
        for slot in 0..3 {
            let gi = seed.neighbors()[fi][slot].unwrap() as usize;
            if gi < fi {
                continue;
            }
            seam_pairs_checked += 1;
            let (ids_g, pts_g) = ordered_face(&seed, gi);
            let frame_g = SmoothCatalanFrame::new(pts_g).unwrap();

            // Identify the 2 shared vertex IDs.
            let shared: Vec<u32> = ids_f
                .iter()
                .copied()
                .filter(|id| ids_g.contains(id))
                .collect();
            assert_eq!(shared.len(), 2);
            let pos_f0 = ids_f.iter().position(|&id| id == shared[0]).unwrap();
            let pos_f1 = ids_f.iter().position(|&id| id == shared[1]).unwrap();
            let pos_g0 = ids_g.iter().position(|&id| id == shared[0]).unwrap();
            let pos_g1 = ids_g.iter().position(|&id| id == shared[1]).unwrap();

            let edge_normal = pts_f[pos_f0].cross(pts_f[pos_f1]).normalize();
            for k in 0..=16 {
                let t = k as f64 / 16.0;
                let mut bf = [0.0; 3];
                bf[pos_f0] = 1.0 - t;
                bf[pos_f1] = t;
                let mut bg = [0.0; 3];
                bg[pos_g0] = 1.0 - t;
                bg[pos_g1] = t;
                let pf = frame_f.inverse(bf).unwrap();
                let pg = frame_g.inverse(bg).unwrap();
                assert!(
                    (pf - pg).length() < 1e-15,
                    "seam mismatch faces {fi}/{gi} at t={t}: {}",
                    (pf - pg).length()
                );
                // Must lie on the exact great circle of the shared Pentakis edge.
                assert!(
                    pf.dot(edge_normal).abs() < 1e-15,
                    "edge drift off great circle: {}",
                    pf.dot(edge_normal).abs()
                );
            }
        }
    }
    assert_eq!(seam_pairs_checked, 90);
}

#[test]
fn c1_seam_derivative_continuity_across_all_90_seams_vs_slice_dice_kink() {
    let seed = pentakis_seed().unwrap();
    let sqrt3_half = 0.5 * 3.0_f64.sqrt();
    let eps = 1e-4;
    let mut max_smooth_analytic_tangential = 0.0_f64;
    let mut max_smooth_analytic_two_sided_jump = 0.0_f64;
    let mut max_smooth_fd_two_sided_jump = 0.0_f64;
    let mut max_slice_dice_jump = 0.0_f64;
    let mut seams = 0usize;

    for fi in 0..seed.faces().len() {
        let (ids_f, pts_f) = ordered_face(&seed, fi);
        let frame_f = SmoothCatalanFrame::new(pts_f).unwrap();

        for slot in 0..3 {
            let gi = seed.neighbors()[fi][slot].unwrap() as usize;
            if gi < fi {
                continue;
            }
            seams += 1;
            let (ids_g, pts_g) = ordered_face(&seed, gi);
            let frame_g = SmoothCatalanFrame::new(pts_g).unwrap();

            // Shared edge endpoints.
            let shared: Vec<u32> = ids_f
                .iter()
                .copied()
                .filter(|id| ids_g.contains(id))
                .collect();
            assert_eq!(shared.len(), 2);
            let pf0 = ids_f.iter().position(|&id| id == shared[0]).unwrap();
            let pf1 = ids_f.iter().position(|&id| id == shared[1]).unwrap();
            let pf_opp = 3 - pf0 - pf1;
            let pg0 = ids_g.iter().position(|&id| id == shared[0]).unwrap();
            let pg1 = ids_g.iter().position(|&id| id == shared[1]).unwrap();
            let pg_opp = 3 - pg0 - pg1;

            let edge_normal = pts_f[pf0].cross(pts_f[pf1]).normalize();

            for &t in &[0.15, 0.35, 0.5, 0.65, 0.85] {
                let mut bf = [0.0; 3];
                bf[pf0] = 1.0 - t;
                bf[pf1] = t;
                let mut bg = [0.0; 3];
                bg[pg0] = 1.0 - t;
                bg[pg1] = t;

                // 1. Exact analytic normal derivative on BOTH adjacent faces fi and gi.
                let p0 = frame_f.inverse(bf).unwrap();
                let inward_from_jac = |frame: &SmoothCatalanFrame, bary: [f64; 3], opp: usize| {
                    let [jx, jy] = frame.jacobian(bary).unwrap();
                    match opp {
                        0 => -jx,                        // edge AC (u = 0)
                        2 => jx * 0.5 + jy * sqrt3_half, // edge BA (w = 0)
                        1 => jx * 0.5 - jy * sqrt3_half, // edge BC (v = 0)
                        _ => unreachable!(),
                    }
                };
                let d_inward_f = inward_from_jac(&frame_f, bf, pf_opp);
                let d_inward_g = inward_from_jac(&frame_g, bg, pg_opp);
                let t_edge = edge_normal.cross(p0).normalize();
                max_smooth_analytic_tangential =
                    max_smooth_analytic_tangential.max(d_inward_f.dot(t_edge).abs());
                // Moving inward into face g is the exact opposite flat direction to
                // moving inward into face f, so C1 continuity requires d_f + d_g == 0.
                max_smooth_analytic_two_sided_jump =
                    max_smooth_analytic_two_sided_jump.max((d_inward_f + d_inward_g).length());

                // 2. Independent 4th-order one-sided finite-difference check across
                //    the shared seam (O(eps^4) truncation, O(eps_mach / eps) roundoff).
                let step =
                    |b_edge: [f64; 3], opp: usize, e0: usize, e1: usize, h: f64| -> [f64; 3] {
                        let mut out = b_edge;
                        let s = h / 3.0_f64.sqrt();
                        out[opp] += 2.0 * s;
                        out[e0] -= s;
                        out[e1] -= s;
                        out
                    };
                let fd4 = |eval: &dyn Fn([f64; 3]) -> Vec3,
                           b_edge: [f64; 3],
                           opp: usize,
                           e0: usize,
                           e1: usize|
                 -> Vec3 {
                    let p_0 = eval(b_edge);
                    let p_1 = eval(step(b_edge, opp, e0, e1, eps));
                    let p_2 = eval(step(b_edge, opp, e0, e1, 2.0 * eps));
                    let p_3 = eval(step(b_edge, opp, e0, e1, 3.0 * eps));
                    let p_4 = eval(step(b_edge, opp, e0, e1, 4.0 * eps));
                    (-25.0 * p_0 + 48.0 * p_1 - 36.0 * p_2 + 16.0 * p_3 - 3.0 * p_4) / (12.0 * eps)
                };

                let df_smooth = fd4(&|b| frame_f.inverse(b).unwrap(), bf, pf_opp, pf0, pf1);
                let dg_smooth = fd4(&|b| frame_g.inverse(b).unwrap(), bg, pg_opp, pg0, pg1);
                max_smooth_fd_two_sided_jump =
                    max_smooth_fd_two_sided_jump.max((df_smooth + dg_smooth).length());

                let df_sd = fd4(
                    &|b| slice_dice_inverse(pts_f, b).unwrap(),
                    bf,
                    pf_opp,
                    pf0,
                    pf1,
                );
                let dg_sd = fd4(
                    &|b| slice_dice_inverse(pts_g, b).unwrap(),
                    bg,
                    pg_opp,
                    pg0,
                    pg1,
                );
                max_slice_dice_jump = max_slice_dice_jump.max((df_sd + dg_sd).length());
            }
        }
    }

    assert_eq!(seams, 90);
    assert!(
        max_smooth_analytic_tangential < 1e-14,
        "analytic C1 tangential normal derivative too large: {max_smooth_analytic_tangential:e}"
    );
    assert!(
        max_smooth_analytic_two_sided_jump < 1e-14,
        "analytic two-sided C1 seam jump too large: {max_smooth_analytic_two_sided_jump:e}"
    );
    assert!(
        max_smooth_fd_two_sided_jump < 1e-10,
        "4th-order FD two-sided C1 seam jump too large: {max_smooth_fd_two_sided_jump:e}"
    );
    // Contrast explicitly with SliceDice's O(1) seam kink (~4.37e-2 vs < 1e-14)!
    assert!(
        max_slice_dice_jump > 0.04,
        "expected SliceDice O(1) seam kink, observed {max_slice_dice_jump:e}"
    );
}

#[test]
fn forward_inverse_round_trip_and_domain_error_rejections() {
    let seed = pentakis_seed().unwrap();
    let rotation = glam::DQuat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 0.873);

    // Exhaustive round-trip over interior, edges, corners, near-apex, rotations,
    // and near-unit rescaled vertices.
    let samples: Vec<[f64; 3]> = vec![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.5, 0.5],
        [0.0, 0.17, 0.83],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [1.0 - 1e-12, 6e-13, 4e-13],
        [1.0 - 1e-9, 1e-9, 0.0],
        [1.0 - 1e-6, 3e-7, 7e-7],
        [1e-9, 0.28, 0.72 - 1e-9],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.12, 0.51, 0.37],
        [0.73, 0.08, 0.19],
    ];

    for fi in [0, 7, 23, 41, 59] {
        let (_, pts) = ordered_face(&seed, fi);
        for verts in [
            pts,
            pts.map(|v| rotation * v),
            pts.map(|v| v * (1.0 + 2e-13)),
            [pts[0], pts[2], pts[1]],
        ] {
            let frame = SmoothCatalanFrame::new(verts).unwrap();
            for &bary in &samples {
                let p = smooth_catalan_inverse(verts, bary).unwrap();
                assert!((p.length() - 1.0).abs() < 1e-14);
                let back = smooth_catalan_forward(verts, p).unwrap();
                let max_err = (0..3)
                    .map(|k| (bary[k] - back[k]).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err < 1e-13,
                    "round-trip err {max_err:e} for bary={bary:?} on face {fi}"
                );
                assert_eq!(frame.inverse(bary).unwrap(), p);
                assert_eq!(frame.forward(p).unwrap(), back);
            }
        }
    }

    // Domain error rejections for forward, inverse, jacobian, new, and base builder.
    let (_, pts) = ordered_face(&seed, 0);
    let frame = SmoothCatalanFrame::new(pts).unwrap();
    let center = (pts[0] + pts[1] + pts[2]).normalize();
    let outside_across_ac = (pts[1] + pts[2] - pts[0] * 0.25).normalize();
    let outside_across_ba = (pts[0] + pts[1] - pts[2] * 0.25).normalize();
    for bad_point in [
        -center,
        -pts[0],
        outside_across_ac,
        outside_across_ba,
        center * 1.01,
        Vec3::ZERO,
        Vec3::new(f64::NAN, 0.0, 1.0),
        Vec3::new(f64::INFINITY, 0.0, 0.0),
    ] {
        assert!(
            matches!(frame.forward(bad_point), Err(BaseError::InvalidCoordinate)),
            "expected InvalidCoordinate for point {bad_point:?}"
        );
    }

    for bad_bary in [
        [-0.01, 0.51, 0.50],
        [0.0, 0.0, 0.0],
        [0.4, 0.4, 0.4],
        [f64::NAN, 0.5, 0.5],
        [f64::INFINITY, 0.0, 0.0],
        [0.2, 0.3, 0.5 + 2e-12],
    ] {
        assert!(matches!(
            frame.inverse(bad_bary),
            Err(BaseError::InvalidCoordinate)
        ));
        assert!(matches!(
            frame.jacobian(bad_bary),
            Err(BaseError::InvalidCoordinate)
        ));
    }

    for bad_verts in [
        [Vec3::ZERO, pts[1], pts[2]],
        [pts[0], pts[1], -pts[1]],
        [pts[0], pts[0], pts[2]],
        [pts[0] * 1.01, pts[1], pts[2]],
        [pts[0], Vec3::new(f64::NAN, 0.0, 0.0), pts[2]],
    ] {
        assert!(matches!(
            SmoothCatalanFrame::new(bad_verts),
            Err(BaseError::InvalidCoordinate)
        ));
    }

    assert!(matches!(
        smooth_pentakis_base(3, 60 * 64 - 1),
        Err(BaseError::ResourceLimit)
    ));
    assert!(matches!(
        smooth_pentakis_base(31, usize::MAX),
        Err(BaseError::ResourceLimit)
    ));
}

#[test]
fn smooth_pentakis_base_is_strict_delaunay_for_a4_l0_through_l4() {
    for refinements in 0u8..=4 {
        let freq = 1usize << refinements;
        let expected_faces = 60 * freq * freq;
        let expected_verts = expected_faces / 2 + 2;
        let mesh = smooth_pentakis_base(refinements, expected_faces).unwrap();
        assert_eq!(mesh.faces().len(), expected_faces);
        assert_eq!(mesh.vertices().len(), expected_verts);
        assert!((mesh.area() - 4.0 * std::f64::consts::PI).abs() < 1e-11);

        let mut degree = vec![0usize; expected_verts];
        for f in mesh.faces() {
            for &v in f {
                degree[v as usize] += 1;
            }
        }
        assert_eq!(degree.iter().filter(|&&d| d == 5).count(), 12);
        assert_eq!(
            degree.iter().filter(|&&d| d == 6).count(),
            expected_verts - 12
        );
        HexA3::new(mesh).unwrap().validate_base_delaunay().unwrap();
    }
}

#[test]
fn head_to_head_smooth_catalan_beats_slice_dice_on_voronoi_and_distortion() {
    // 1. Empirical dual Voronoi area spread (max/min) and CV across A4 L1..L4.
    for level in 1u8..=4 {
        let budget = 60usize * (1usize << (2 * level));
        let smooth_mesh = smooth_pentakis_base(level, budget).unwrap();
        let sd_mesh = paper_pentakis_base(level, budget).unwrap();

        let (smooth_ratio, smooth_cv, smooth_min, smooth_max) = voronoi_area_metrics(smooth_mesh);
        let (sd_ratio, sd_cv, _, _) = voronoi_area_metrics(sd_mesh);

        assert!(
            smooth_ratio < sd_ratio,
            "L{level}: SmoothCatalan max/min ({smooth_ratio:.6}) did not beat SliceDice ({sd_ratio:.6})"
        );
        assert!(
            smooth_cv < sd_cv,
            "L{level}: SmoothCatalan CV ({smooth_cv:.6}) did not beat SliceDice ({sd_cv:.6})"
        );
        assert!(smooth_min > 0.90 && smooth_max < 1.03);
    }

    // 2. Jacobian distortion metrics (j, K, kappa_max, alpha_max, U/L) vs Theory v2 SliceDice.
    let seed = pentakis_seed().unwrap();
    let (_, pts) = ordered_face(&seed, 0);
    let frame = SmoothCatalanFrame::new(pts).unwrap();

    let mut min_smin = f64::INFINITY;
    let mut max_smax = 0.0_f64;
    let mut max_kappa = 0.0_f64;
    let n = 64;
    for i in 0..=n {
        let s = i as f64 / n as f64;
        for j in 0..=n {
            let m = 0.5 * (j as f64 / n as f64);
            let bary = [1.0 - s, s * (1.0 - m), s * m];
            let [jx, jy] = frame.jacobian(bary).unwrap();
            let g00 = jx.length_squared();
            let g01 = jx.dot(jy);
            let g11 = jy.length_squared();
            let det = g00 * g11 - g01 * g01;
            assert!(det > 0.0);
            let disc = ((g00 - g11).powi(2) + 4.0 * g01 * g01).sqrt();
            let smax = (0.5 * (g00 + g11 + disc)).sqrt();
            let smin = det.sqrt() / smax;
            min_smin = min_smin.min(smin);
            max_smax = max_smax.max(smax);
            max_kappa = max_kappa.max(smax / smin);
        }
    }
    let cos_alpha = (3.0 - max_kappa * max_kappa) / (3.0 + max_kappa * max_kappa);
    let alpha_max_deg = cos_alpha.acos().to_degrees();
    let l_bound = 15.0 * (1.0 - (min_smin * 0.5).cos());
    let u_bound = 64.0 * max_smax * max_smax / 24.0;
    let u_over_l = u_bound / l_bound;

    // Beat Theory v2 SliceDice certified bounds (j >= 0.6156, K <= 0.7857,
    // kappa_max <= 1.2763, alpha_max <= 72.77 deg, U/L <= 2.335) with wide margin!
    assert!(min_smin > 0.627, "j = {min_smin}");
    assert!(max_smax < 0.775, "K = {max_smax}");
    assert!(max_kappa < 1.233, "kappa_max = {max_kappa}");
    assert!(alpha_max_deg < 70.9, "alpha_max_deg = {alpha_max_deg}");
    assert!(u_over_l < 2.19, "U/L = {u_over_l}");
}

#[test]
fn rejects_misordered_and_non_pentakis_triangles() {
    let seed = pentakis_seed().unwrap();
    for fi in [0, 17, 59] {
        let (_, [b, a, c]) = ordered_face(&seed, fi);
        // Canonical [B, A, C] and reflected [B, C, A] are valid Pentakis frames.
        assert!(SmoothCatalanFrame::new([b, a, c]).is_ok());
        assert!(SmoothCatalanFrame::new([b, c, a]).is_ok());

        // Misordered permutations placing A or C in the apex slot must be rejected.
        for bad_order in [[a, b, c], [c, b, a], [a, c, b], [c, a, b]] {
            assert!(
                matches!(
                    SmoothCatalanFrame::new(bad_order),
                    Err(BaseError::InvalidCoordinate)
                ),
                "expected misordered Pentakis face {fi} to be rejected"
            );
        }
    }

    // Non-Pentakis spherical triangles (octant, non-isosceles, wrong corner angle).
    let (_, [b, a, c]) = ordered_face(&seed, 0);
    let c_skewed = (c + b * 1e-5).normalize();
    let isosceles_wrong_angle = [
        Vec3::Z,
        Vec3::new(0.5, -0.3, (1.0_f64 - 0.34).sqrt()).normalize(),
        Vec3::new(0.5, 0.3, (1.0_f64 - 0.34).sqrt()).normalize(),
    ];
    let ico = catalan_dggs::polyhedra::icosahedron();
    let ico_face = ico.faces()[0].map(|v| ico.vertices()[v as usize]);
    for non_pentakis in [
        [Vec3::X, Vec3::Y, Vec3::Z],
        [b, a, c_skewed],
        isosceles_wrong_angle,
        ico_face,
    ] {
        assert!(
            matches!(
                SmoothCatalanFrame::new(non_pentakis),
                Err(BaseError::InvalidCoordinate)
            ),
            "expected non-Pentakis triangle {non_pentakis:?} to be rejected"
        );
    }
}

#[test]
fn forward_rejects_points_behind_apex_and_round_trips_near_apex_to_1e_15() {
    let seed = pentakis_seed().unwrap();
    let rotation = glam::DQuat::from_axis_angle(Vec3::new(-2.0, 1.0, 3.0).normalize(), 1.234);

    for fi in [0, 29, 59] {
        let (_, pts) = ordered_face(&seed, fi);
        for verts in [pts, pts.map(|v| rotation * v), [pts[0], pts[2], pts[1]]] {
            let frame = SmoothCatalanFrame::new(verts).unwrap();
            let [b, a, c] = verts;

            // Out-of-triangle directions pointing behind apex B.
            let sum_ac = a + c;
            let out_bisector = (b * b.dot(sum_ac) - sum_ac).normalize();
            let back_ba = (b * b.dot(a) - a).normalize();
            let back_bc = (b * b.dot(c) - c).normalize();
            for dir in [out_bisector, back_ba, back_bc] {
                for &dist in &[1e-8, 1e-7, 1e-6, 1e-4, 1e-2, 0.25] {
                    let behind = (b + dir * dist).normalize();
                    assert!(
                        matches!(frame.forward(behind), Err(BaseError::InvalidCoordinate)),
                        "expected behind-apex point (dist={dist:e}) to be rejected, not silently mapped to [1,0,0]"
                    );
                }
            }

            // Valid near-apex points down to s = 1e-15 must round-trip accurately.
            for &s in &[1e-15, 2e-15, 5e-15, 1e-14, 1e-13, 1e-12, 1e-10, 1e-8] {
                for &m in &[0.0, 0.25, 0.5, 0.75, 1.0] {
                    let bary = [1.0 - s, s * (1.0 - m), s * m];
                    let p = frame.inverse(bary).unwrap();
                    let back = frame.forward(p).unwrap();
                    let max_bary_err = (0..3)
                        .map(|k| (bary[k] - back[k]).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(
                        max_bary_err < 1e-13,
                        "near-apex bary err {max_bary_err:e} for s={s:e}, m={m} on face {fi}"
                    );
                    let check = frame.inverse(back).unwrap();
                    assert!(
                        (check - p).length() < 1e-14,
                        "near-apex sphere residual {:e} for s={s:e}, m={m} on face {fi}",
                        (check - p).length()
                    );
                }
            }
        }
    }
}
