use catalan_dggs::{
    Vec3,
    analytic_base::{pentakis_seed, slice_dice_forward, slice_dice_inverse},
    geographic::{Crs, Surface},
    hex_a3::{Aperture, HexA3, HexCell, HexError, HexGeometry},
    hex_metric::HexQuery,
    mesh::TriMesh,
    native::{
        Family, HierarchyRelation, Limits, NativeError, NativeGrid, OVERLAP_CLOSURE_TOLERANCE, Zone,
    },
    polyhedra::icosahedron,
    spherical::SphericalPolygon,
};
use std::process::Command;

#[test]
fn b1_materialize_small_cap_mobius_mesh_matches_sparse_query() {
    // A conformal Mobius transformation on S^2 applied to a subdivided
    // icosahedron (keeping vertex 0 at +Z) preserves all circles and strict
    // spherical Delaunay convexity at level 0 while shrinking southern faces to
    // chord scale ~3e-7, where a fixed-epsilon `dot(a - opposite) <= 128 * EPSILON`
    // Delaunay guard falsely rejects.
    let refined = HexA3::with_aperture(icosahedron(), Aperture::Four)
        .unwrap()
        .materialize(5, 11_000)
        .unwrap();
    let base = refined.primal_mesh();
    let align = glam::DQuat::from_rotation_arc(base.vertices()[0], Vec3::Z);
    let scale = 8.0e-6_f64;
    let vertices: Vec<Vec3> = base
        .vertices()
        .iter()
        .map(|&v| {
            let p = align * v;
            if 1.0 - p.z < 1e-12 {
                return Vec3::Z;
            }
            let denom = 1.0 - p.z;
            let u = scale * p.x / denom;
            let w = scale * p.y / denom;
            let r2 = u * u + w * w;
            Vec3::new(
                2.0 * u / (1.0 + r2),
                2.0 * w / (1.0 + r2),
                (r2 - 1.0) / (1.0 + r2),
            )
            .normalize()
        })
        .collect();
    let mesh = TriMesh::new(vertices, base.faces().to_vec()).unwrap();
    // Confirm at least one face would have triggered the old fixed-epsilon
    // `dot(a - opposite) <= 128 * f64::EPSILON` rejection despite being strictly Delaunay.
    let mut min_raw_dot = f64::INFINITY;
    for (f, &[ia, ib, ic]) in mesh.faces().iter().enumerate() {
        let [a, b, c] = [ia, ib, ic].map(|i| mesh.vertices()[i as usize]);
        let raw_center = (b - a).cross(c - a).normalize();
        for axis in 0..3 {
            let g = mesh.neighbors()[f][axis].unwrap() as usize;
            let opp_idx = *mesh.faces()[g]
                .iter()
                .find(|&&v| v != ia && v != ib && v != ic)
                .unwrap();
            let opp = mesh.vertices()[opp_idx as usize];
            min_raw_dot = min_raw_dot.min(raw_center.dot(a - opp));
        }
    }
    assert!(
        min_raw_dot <= 128.0 * f64::EPSILON,
        "test mesh did not reach small-cap failure regime: min_raw_dot={min_raw_dot:e}"
    );
    let grid = HexA3::with_aperture(mesh, Aperture::Four).unwrap();
    let level = grid
        .materialize(0, 11_000)
        .expect("Mobius small-cap mesh is strictly Delaunay");
    let mut query = HexQuery::new(&grid, 11_000);
    // Spot-check southern-cap and northern vertices for exact circumcenter agreement.
    for v in (0..grid.cell_count(0).unwrap()).step_by(37) {
        let cell = HexCell {
            resolution: 0,
            vertex: v,
        };
        let b_mat = level.boundary(cell).unwrap();
        let b_sp = query.boundary(cell).unwrap();
        assert_eq!(b_mat.len(), b_sp.len());
        for (a, b) in b_mat.iter().zip(b_sp.iter()) {
            assert!(
                (*a - *b).length() < 1e-13,
                "circumcenter mismatch at vertex {v}: {}",
                (*a - *b).length()
            );
        }
    }
}

#[test]
fn b2_deep_level_geometric_hierarchy_stencil_preserves_area_closure() {
    let grid = NativeGrid::new(
        pentakis_seed().unwrap(),
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits::default(),
    )
    .unwrap()
    .with_hex_geometry(HexGeometry::SliceDice)
    .unwrap();
    for coarse_level in [20u8, 24, 26, 28] {
        let pentagon = Zone::Hexagon(HexCell {
            resolution: coarse_level,
            vertex: 0,
        });
        let ordinary = grid
            .zone_from_crs(coarse_level, Crs::Crs84, [-79.3832, 43.6532])
            .unwrap();
        for coarse_zone in [pentagon, ordinary] {
            let stencil = grid
                .geometric_hierarchy_stencil(
                    coarse_level,
                    HierarchyRelation::Children,
                    Some(&[coarse_zone]),
                )
                .unwrap_or_else(|e| panic!("failed at L{coarse_level} {coarse_zone:?}: {e}"));
            assert!(!stencil.overlap_areas.is_empty());
            let sum_overlap: f64 = stencil.overlap_areas.iter().sum();
            let rel_err = (sum_overlap - stencil.output_areas[0]).abs() / stencil.output_areas[0];
            assert!(
                rel_err < 1e-8,
                "L{coarse_level} {coarse_zone:?} rel_err={rel_err}"
            );
        }
    }
    for fine_level in [21u8, 25, 27, 29] {
        let pentagon = Zone::Hexagon(HexCell {
            resolution: fine_level,
            vertex: 0,
        });
        let straddling_neighbor = grid.neighbors(pentagon).unwrap()[0];
        let ordinary = grid
            .zone_from_crs(fine_level, Crs::Crs84, [-79.3832, 43.6532])
            .unwrap();
        for fine_zone in [pentagon, straddling_neighbor, ordinary] {
            let stencil = grid
                .geometric_hierarchy_stencil(
                    fine_level,
                    HierarchyRelation::Parents,
                    Some(&[fine_zone]),
                )
                .unwrap_or_else(|e| panic!("parents failed at L{fine_level} {fine_zone:?}: {e}"));
            assert!(!stencil.overlap_areas.is_empty());
            if fine_zone == straddling_neighbor {
                assert!(
                    stencil.overlap_areas.len() >= 2,
                    "expected non-centroid neighbor at L{fine_level} to overlap multiple parents"
                );
            }
            let sum_overlap: f64 = stencil.overlap_areas.iter().sum();
            let rel_err = (sum_overlap - stencil.output_areas[0]).abs() / stencil.output_areas[0];
            assert!(
                rel_err < 1e-8,
                "parents L{fine_level} {fine_zone:?} rel_err={rel_err}"
            );
        }
    }
}

#[test]
fn b2_spherical_polygon_intersection_area_symmetric_at_disparate_scales() {
    let grid = NativeGrid::new(
        pentakis_seed().unwrap(),
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits::default(),
    )
    .unwrap()
    .with_hex_geometry(HexGeometry::SliceDice)
    .unwrap();
    for coarse_vertex in [0u64, 12] {
        let coarse = Zone::Hexagon(HexCell {
            resolution: 0,
            vertex: coarse_vertex,
        });
        let coarse_poly = grid.polygon(coarse).unwrap();
        let neighbors = grid.neighbors(coarse).unwrap();
        let neighbor_polys: Vec<_> = neighbors
            .iter()
            .map(|&n| grid.polygon(n).unwrap())
            .collect();
        let v0 = coarse_poly.vertices()[0];
        let v1 = coarse_poly.vertices()[1];
        let edge_pt = (v0 * 0.37 + v1 * 0.63).normalize();
        for fine_level in [20u8, 25] {
            let fine = grid.query().point_to_zone(edge_pt, fine_level).unwrap();
            let fine_poly = grid.polygon(fine).unwrap();
            let fine_area = fine_poly.area();
            let a_cf = coarse_poly.intersection_area(&fine_poly);
            let a_fc = fine_poly.intersection_area(&coarse_poly);
            assert!(
                a_cf > 0.01 * fine_area && a_cf < 0.99 * fine_area,
                "L0 v{coarse_vertex} vs L{fine_level} did not straddle boundary: a_cf={a_cf:e}, fine_area={fine_area:e}"
            );
            let sym_rel_err = (a_cf - a_fc).abs() / fine_area;
            assert!(
                sym_rel_err < 1e-12,
                "asymmetric intersection_area at L0 v{coarse_vertex} vs L{fine_level}: cf={a_cf:e}, fc={a_fc:e}, rel_err={sym_rel_err:e}"
            );
            let total_cf: f64 = a_cf
                + neighbor_polys
                    .iter()
                    .map(|p| p.intersection_area(&fine_poly))
                    .sum::<f64>();
            let total_fc: f64 = a_fc
                + neighbor_polys
                    .iter()
                    .map(|p| fine_poly.intersection_area(p))
                    .sum::<f64>();
            let closure_cf = (total_cf - fine_area).abs() / fine_area;
            let closure_fc = (total_fc - fine_area).abs() / fine_area;
            assert!(
                closure_cf < OVERLAP_CLOSURE_TOLERANCE && closure_fc < OVERLAP_CLOSURE_TOLERANCE,
                "L0 v{coarse_vertex} vs L{fine_level} closure failed: cf={closure_cf:e}, fc={closure_fc:e}"
            );
        }
    }

    // Displaced tiny overlap between two equal-scale polygons verifies that
    // anchoring the Oosterom-Strackee fan at the 2D mean avoids O(eps * R^2)
    // cancellation even when the overlap lies far from both polygon centers.
    let gnomonic_rect = |x0: f64, x1: f64, y0: f64, y1: f64| {
        SphericalPolygon::new(vec![
            Vec3::new(x0, y0, 1.0).normalize(),
            Vec3::new(x1, y0, 1.0).normalize(),
            Vec3::new(x1, y1, 1.0).normalize(),
            Vec3::new(x0, y1, 1.0).normalize(),
        ])
        .unwrap()
    };
    let d = 1e-7_f64;
    let sq1 = gnomonic_rect(-0.2, 0.2, -0.2, 0.2);
    let sq2 = gnomonic_rect(0.2 - d, 0.6 - d, 0.2 - d, 0.6 - d);
    let exact = gnomonic_rect(0.2 - d, 0.2, 0.2 - d, 0.2);
    let exact_area = exact.area();
    let got_12 = sq1.intersection_area(&sq2);
    let got_21 = sq2.intersection_area(&sq1);
    let err_12 = (got_12 - exact_area).abs() / exact_area;
    let err_21 = (got_21 - exact_area).abs() / exact_area;
    assert!(
        err_12 < 1e-6 && err_21 < 1e-6,
        "displaced tiny overlap cancellation: exact={exact_area:e}, got_12={got_12:e} (err={err_12:e}), got_21={got_21:e} (err={err_21:e})"
    );
}

#[test]
fn b5_geojson_rejects_zero_segments_and_mbd_list_rejects_grid_flags() {
    let grid = NativeGrid::icosahedral(Family::Triangle).unwrap();
    assert!(grid.geojson_collection(&[], 0, false).is_err());
    assert!(grid.geojson_collection(&[], 0, true).is_ok());

    let bin = env!("CARGO_BIN_EXE_mbd");
    for bad_arg in ["--segments", "--centroids"] {
        let mut cmd = Command::new(bin);
        cmd.arg("list").arg("0");
        if bad_arg == "--segments" {
            cmd.arg("--segments").arg("16");
        } else {
            cmd.arg("--centroids");
        }
        let out = cmd.output().expect("run mbd binary");
        assert!(
            !out.status.success(),
            "mbd list unexpectedly accepted {bad_arg}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("not applicable"),
            "expected 'not applicable' in stderr for {bad_arg}, got: {stderr}"
        );
    }
}

#[test]
fn innovation1_slice_dice_forward_inverts_inverse_across_all_faces() {
    let seed = pentakis_seed().unwrap();
    let mut test_barys = vec![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.999_999, 5e-7, 5e-7],
        [1e-6, 0.73, 0.27 - 1e-6],
        [0.123456, 0.654321, 1.0 - 0.123456 - 0.654321],
    ];
    for s in [1e-8_f64, 1e-10, 1e-12, 1e-14] {
        test_barys.push([1.0 - s, s, 0.0]);
        test_barys.push([1.0 - s, 0.0, s]);
    }
    for face in seed.faces() {
        let apex = face.iter().position(|&v| v < 12).unwrap();
        let verts = std::array::from_fn(|i| seed.vertices()[face[(apex + i) % 3] as usize]);
        let reversed = [verts[0], verts[2], verts[1]];
        for tri in [verts, reversed] {
            for &bary in &test_barys {
                let p = slice_dice_inverse(tri, bary).unwrap();
                let recovered = slice_dice_forward(tri, p).unwrap_or_else(|e| {
                    panic!("slice_dice_forward rejected valid {bary:?} on {tri:?}: {e}")
                });
                let err = (0..3)
                    .map(|i| (recovered[i] - bary[i]).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    err < 1e-13,
                    "slice_dice_forward round-trip error {err} for {bary:?} -> {recovered:?}"
                );
            }
        }
    }

    // Verify outside, antipodal, non-finite, and non-unit points are rejected
    // for both standard and reversed triangle orientations.
    let f0 = seed.faces()[0];
    let apex0 = f0.iter().position(|&v| v < 12).unwrap();
    let [b, a, c] = std::array::from_fn(|i| seed.vertices()[f0[(apex0 + i) % 3] as usize]);
    let center = (a + b + c).normalize();
    let mid_ba = (b + a).normalize();
    let mid_bc = (b + c).normalize();
    let mid_ac = (a + c).normalize();
    let out_ba = (mid_ba - c).normalize();
    let out_bc = (mid_bc - a).normalize();
    let out_ac = (mid_ac - b).normalize();
    let behind_b = (b - center).normalize();
    let invalid_points = [
        -b,
        -a,
        -c,
        -center,
        (-b + a * 1e-10).normalize(),
        (-b + c * 1e-10).normalize(),
        (-b - center * 1e-10).normalize(),
        (mid_ba + out_ba * 1e-4).normalize(),
        (mid_ba + out_ba * 1e-7).normalize(),
        (mid_bc + out_bc * 1e-4).normalize(),
        (mid_bc + out_bc * 1e-7).normalize(),
        (mid_ac + out_ac * 1e-4).normalize(),
        (mid_ac + out_ac * 1e-7).normalize(),
        (b + behind_b * 1e-5).normalize(),
        Vec3::new(f64::NAN, 0.0, 1.0),
        Vec3::new(f64::INFINITY, 0.0, 0.0),
        Vec3::ZERO,
        b * 1.0001,
        center * (1.0 + 1e-6),
        center * (1.0 - 1e-6),
    ];
    for tri in [[b, a, c], [b, c, a]] {
        for &pt in &invalid_points {
            assert!(
                slice_dice_forward(tri, pt).is_err(),
                "slice_dice_forward unexpectedly accepted invalid point {pt:?} for {tri:?}"
            );
        }
    }
}

#[test]
fn innovation1_warm_start_matches_materialized_voronoi_all_apertures() {
    let seed = pentakis_seed().unwrap();
    // Deterministic adversarial points: vertices, mid-edges, face centroids,
    // exact poles, dateline, near-seam perturbations, and pseudo-random directions.
    let mut points = vec![
        Vec3::Z,
        -Vec3::Z,
        -Vec3::X,
        (Vec3::Z + Vec3::X * 1e-12).normalize(),
        (-Vec3::Z - Vec3::Y * 1e-12).normalize(),
        (-Vec3::X + Vec3::Y * 1e-12).normalize(),
        (-Vec3::X - Vec3::Y * 1e-12).normalize(),
    ];
    for &v in seed.vertices() {
        points.push(v);
        points.push((v + Vec3::new(1e-12, -2e-12, 3e-12)).normalize());
    }
    for f in seed.faces().iter().take(12) {
        let [a, b, c] = f.map(|v| seed.vertices()[v as usize]);
        points.push(((a + b) * 0.5).normalize());
        points.push(((a + b) * 0.5 + (c - a) * 1e-11).normalize());
        points.push(((a + b + c) / 3.0).normalize());
    }
    let mut s = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_f = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        (s.wrapping_mul(0x2545_f491_4f6c_dd1d) as f64) / (u64::MAX as f64) * 2.0 - 1.0
    };
    for _ in 0..120 {
        let v = Vec3::new(next_f(), next_f(), next_f());
        if v.length_squared() > 1e-6 {
            points.push(v.normalize());
        }
    }

    for geometry in [HexGeometry::SliceDice, HexGeometry::Intrinsic] {
        for (aperture, levels) in [
            (Aperture::Three, &[0u8, 1, 2, 3][..]),
            (Aperture::Four, &[0u8, 1, 2, 3][..]),
            (Aperture::Seven, &[0u8, 1, 2][..]),
            (Aperture::Thirteen, &[0u8, 1, 2][..]),
        ] {
            let grid = HexA3::with_aperture(seed.clone(), aperture)
                .unwrap()
                .with_geometry(geometry)
                .unwrap();
            for &w in levels {
                let full = grid.materialize(w, 50_000).unwrap();
                let count = grid.cell_count(w).unwrap();
                let stride = (count / 12).max(1);
                let mut corners = Vec::new();
                for v in (0..count).step_by(stride as usize) {
                    let cell = HexCell {
                        resolution: w,
                        vertex: v,
                    };
                    for corner in full.boundary(cell).unwrap() {
                        corners.push(corner);
                    }
                }
                for &p in points.iter().chain(corners.iter()) {
                    let expected = full.point_to_cell(p).unwrap();
                    let mut q = HexQuery::new(&grid, 256);
                    let got = q.point_to_cell(p, w).unwrap();
                    assert_eq!(
                        got, expected,
                        "mismatch {geometry:?} {aperture:?} L{w} point={p:?}"
                    );
                    assert!(
                        q.evaluated_sites() <= 48,
                        "warm-start used too many sites ({}) for {geometry:?} {aperture:?} L{w}",
                        q.evaluated_sites()
                    );
                }
            }
        }
    }
}

#[test]
fn innovation1_deep_lookup_uses_constant_sites_all_apertures() {
    let seed = pentakis_seed().unwrap();
    let f0 = seed.faces()[0];
    let apex0 = f0.iter().position(|&v| v < 12).unwrap();
    let verts = std::array::from_fn(|i| seed.vertices()[f0[(apex0 + i) % 3] as usize]);
    let mut probes = vec![Vec3::new(0.41, -0.77, 0.49).normalize()];
    for s in [1e-8_f64, 1e-10, 1e-12, 1e-14] {
        probes.push(slice_dice_inverse(verts, [1.0 - s, s, 0.0]).unwrap());
        probes.push(slice_dice_inverse(verts, [1.0 - s, 0.0, s]).unwrap());
    }
    for (aperture, deep_level) in [
        (Aperture::Three, 30u8),
        (Aperture::Four, 29u8),
        (Aperture::Seven, 20u8),
        (Aperture::Thirteen, 15u8),
    ] {
        let grid = HexA3::with_aperture(seed.clone(), aperture)
            .unwrap()
            .with_geometry(HexGeometry::SliceDice)
            .unwrap();
        for &probe in &probes {
            let mut q = HexQuery::new(&grid, 128);
            let cell = q.point_to_cell(probe, deep_level).unwrap();
            assert!(
                q.evaluated_sites() <= 48,
                "{aperture:?} L{deep_level} evaluated {} sites for {probe:?}",
                q.evaluated_sites()
            );
            let center = q.center(cell).unwrap();
            let mut q2 = HexQuery::new(&grid, 128);
            assert_eq!(q2.point_to_cell(center, deep_level).unwrap(), cell);
        }
    }
}

#[test]
fn compact_small_site_budget_does_not_poison_subsequent_candidates() {
    let full_grid = NativeGrid::new(
        pentakis_seed().unwrap(),
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits::default(),
    )
    .unwrap()
    .with_hex_geometry(HexGeometry::SliceDice)
    .unwrap();
    let level = 2u8;
    let p1 = Zone::Hexagon(HexCell {
        resolution: 1,
        vertex: 0,
    });
    let p2 = Zone::Hexagon(HexCell {
        resolution: 1,
        vertex: 1,
    });
    let expanded = full_grid.decompact(&[p1, p2], level).unwrap();
    let l0_v0 = Zone::Hexagon(HexCell {
        resolution: 0,
        vertex: 0,
    });

    // Find a small `max_sites` budget where the coarser L0 candidate saturates
    // `HexError::ResourceLimit` while each L1 candidate still fits on a fresh query.
    let mut chosen_budget = None;
    for budget in 16usize..=120 {
        let limits = Limits {
            max_zones: 1000,
            max_visits: 10_000,
            max_sites: budget,
        };
        let probe_grid = NativeGrid::new(
            pentakis_seed().unwrap(),
            Family::Hexagon4,
            Surface::Wgs84Authalic,
            limits,
        )
        .unwrap()
        .with_hex_geometry(HexGeometry::SliceDice)
        .unwrap();
        let l0_saturates = matches!(
            probe_grid.subzones(l0_v0, level),
            Err(NativeError::Hex(HexError::ResourceLimit))
        );
        let p1_fits = probe_grid.subzones(p1, 1).is_ok();
        let p2_fits = probe_grid.subzones(p2, 1).is_ok();
        if l0_saturates && p1_fits && p2_fits {
            chosen_budget = Some(budget);
            break;
        }
    }
    let max_sites =
        chosen_budget.expect("expected a max_sites budget separating L0 saturation from L1 fit");
    let small_grid = NativeGrid::new(
        pentakis_seed().unwrap(),
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits {
            max_zones: 1000,
            max_visits: 10_000,
            max_sites,
        },
    )
    .unwrap()
    .with_hex_geometry(HexGeometry::SliceDice)
    .unwrap();
    assert!(matches!(
        small_grid.subzones(l0_v0, level),
        Err(NativeError::Hex(HexError::ResourceLimit))
    ));
    let compacted = small_grid.compact(&expanded, Some(level)).unwrap();
    assert_eq!(compacted.expansion_level, level);
    assert!(
        compacted.zones.len() < expanded.len(),
        "saturated earlier candidate poisoned compaction: got {} zones vs {} expanded (max_sites={max_sites})",
        compacted.zones.len(),
        expanded.len()
    );
    assert!(compacted.zones.contains(&p1) && compacted.zones.contains(&p2));
    assert_eq!(
        full_grid.decompact(&compacted.zones, level).unwrap(),
        expanded
    );
}

#[test]
fn tangent_transport_stencil_binary_seal_detects_per_field_tampering() {
    let grid = NativeGrid::new(
        pentakis_seed().unwrap(),
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits::default(),
    )
    .unwrap()
    .with_hex_geometry(HexGeometry::SliceDice)
    .unwrap();
    let pentagon = Zone::Hexagon(HexCell {
        resolution: 1,
        vertex: 0,
    });
    let hex_neighbor = grid.neighbors(pentagon).unwrap()[0];
    let transport = grid
        .tangent_transport_stencil(1, Some(&[pentagon, hex_neighbor]))
        .unwrap();
    assert!(transport.to_document(&grid).is_ok());

    let other_grid = NativeGrid::new(
        pentakis_seed().unwrap(),
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits::default(),
    )
    .unwrap()
    .with_hex_geometry(HexGeometry::Intrinsic)
    .unwrap();
    assert!(transport.to_document(&other_grid).is_err());

    let flip_f64 = |x: f64| f64::from_bits(x.to_bits() ^ 1);
    let assert_rejected = |label: &str, tampered: catalan_dggs::native::TangentTransportStencil| {
        let err = tampered
            .to_document(&grid)
            .expect_err(&format!("expected binary_seal to reject tampered {label}"));
        assert!(
            err.to_string().contains("transport geometry changed"),
            "unexpected error for tampered {label}: {err}"
        );
    };

    let mut t = transport.clone();
    t.stencil.level += 1;
    assert_rejected("stencil.level", t);

    let mut t = transport.clone();
    t.stencil.input_ranks[0] ^= 1;
    assert_rejected("stencil.input_ranks", t);

    let mut t = transport.clone();
    t.stencil.output_ranks[0] ^= 1;
    assert_rejected("stencil.output_ranks", t);

    let mut t = transport.clone();
    t.stencil.indices[0][0] ^= 1;
    assert_rejected("stencil.indices", t);

    let mut t = transport.clone();
    t.stencil.degrees[0] ^= 1;
    assert_rejected("stencil.degrees", t);

    let mut t = transport.clone();
    t.input_centers[0].x = flip_f64(t.input_centers[0].x);
    assert_rejected("input_centers", t);

    let mut t = transport.clone();
    t.input_frames[0][0].y = flip_f64(t.input_frames[0][0].y);
    assert_rejected("input_frames[0][0]", t);

    let mut t = transport.clone();
    t.input_frames[0][1].z = flip_f64(t.input_frames[0][1].z);
    assert_rejected("input_frames[0][1]", t);

    let mut t = transport.clone();
    t.rotations[0][0][0][0] = flip_f64(t.rotations[0][0][0][0]);
    assert_rejected("rotations active slot", t);

    // Pentagon row has degree 5, so slot 5 is padded with +0.0; verify -0.0 bit sensitivity.
    let pent_row = transport
        .stencil
        .degrees
        .iter()
        .position(|&d| d == 5)
        .expect("pentagon row present");
    let mut t = transport.clone();
    t.rotations[pent_row][5][0][0] = -0.0;
    assert_rejected("rotations padded slot sign bit", t);
}
