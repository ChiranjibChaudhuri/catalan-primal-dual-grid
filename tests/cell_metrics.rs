use catalan_dggs::{Vec3, spherical::SphericalPolygon};

#[test]
fn octant_polygon_has_analytic_perimeter_and_surface_moment() {
    let polygon = SphericalPolygon::new(vec![Vec3::X, Vec3::Y, Vec3::Z]).unwrap();
    assert!((polygon.perimeter() - 1.5 * std::f64::consts::PI).abs() < 1e-14);
    for edge in polygon.edge_lengths() {
        assert!((edge - std::f64::consts::FRAC_PI_2).abs() < 1e-14);
    }
    let moment = polygon.first_moment().unwrap();
    assert!((moment - Vec3::splat(std::f64::consts::FRAC_PI_4)).length() < 2e-14);
    assert!((polygon.area_centroid().unwrap() - Vec3::ONE.normalize()).length() < 2e-15);
}

#[test]
fn tiny_asymmetric_polygon_moments_do_not_cancel() {
    let p = Vec3::new(1.0, 2.0, 3.0).normalize();
    let u = p.cross(Vec3::X).normalize();
    let v = p.cross(u);
    for h in [1e-4, 1e-6, 1e-9] {
        let points = vec![p, (p + 3.0 * h * u).normalize(), (p + h * v).normalize()];
        let polygon = SphericalPolygon::new(points.clone()).unwrap();
        let expected = (p + h * u + h * v / 3.0).normalize();
        let centroid = polygon.area_centroid().unwrap();
        assert!(
            (centroid - expected).length() / h < 2e-6,
            "h={h} centroid={centroid:?}"
        );
        assert!(polygon.contains(centroid));
        let ratio = polygon.first_moment().unwrap().length() / polygon.area();
        assert!((ratio - 1.0).abs() < 2e-6);
        let reversed = SphericalPolygon::new(points.into_iter().rev().collect()).unwrap();
        assert!((centroid - reversed.area_centroid().unwrap()).length() < 5e-15);
    }
}

#[test]
fn very_small_surface_moment_uses_scaled_normalization() {
    let h = 1e-90;
    let polygon = SphericalPolygon::new(vec![
        Vec3::X,
        Vec3::new(1.0, h, 0.0),
        Vec3::new(1.0, 0.0, h),
    ])
    .unwrap();
    let centroid = polygon.area_centroid().unwrap();
    assert!((centroid.y / h - 1.0 / 3.0).abs() < 1e-12);
    assert!((centroid.z / h - 1.0 / 3.0).abs() < 1e-12);
}

#[test]
fn surface_centroid_agrees_with_high_precision_intermediate_angle_fixture() {
    // Independent high-precision edge integral on captured unit directions.
    let p = Vec3::new(1.0, 2.0, 3.0).normalize();
    let u = p.cross(Vec3::X).normalize();
    let v = p.cross(u);
    let h = 0.01;
    let polygon = SphericalPolygon::new(vec![
        p,
        (p + 3.0 * h * u).normalize(),
        (p + h * v).normalize(),
    ])
    .unwrap();
    let expected = Vec3::new(0.26403419947853213, 0.5433051429716188, 0.7969350432289445);
    assert!((polygon.area_centroid().unwrap() - expected).length() < 5e-15);
}

#[test]
fn a_long_nearly_antipodal_edge_does_not_amplify_the_moment_sum() {
    let e = 1e-6_f64;
    let polygon =
        SphericalPolygon::new(vec![Vec3::X, Vec3::new(-e.cos(), e.sin(), 0.0), Vec3::Z]).unwrap();
    let expected = Vec3::new(
        std::f64::consts::FRAC_PI_4 * e.sin(),
        std::f64::consts::FRAC_PI_4 * (1.0 + e.cos()),
        (std::f64::consts::PI - e) / 2.0,
    );
    assert!(
        (polygon.first_moment().unwrap() - expected).length() < 2e-13,
        "{:?} {:?}",
        polygon.first_moment(),
        expected
    );
}

#[test]
fn native_metrics_scale_correctly_and_cover_every_cell_family() {
    use catalan_dggs::{
        analytic_base::paper_pentakis_base,
        geographic::Surface,
        hex_a3::HexGeometry,
        native::{Family, Limits, NativeGrid},
    };
    let base = paper_pentakis_base(1, 240).unwrap();
    for family in [
        Family::Triangle,
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
    ] {
        let make = |radius| {
            let grid = NativeGrid::new(
                base.clone(),
                family,
                Surface::Sphere { radius },
                Limits::default(),
            )
            .unwrap();
            if family == Family::Triangle {
                grid
            } else {
                grid.with_hex_geometry(HexGeometry::Intrinsic).unwrap()
            }
        };
        let unit = make(1.0);
        let scaled = make(3.0);
        for rank in [0, 13, unit.count_zones(2).unwrap() - 1] {
            let zone = unit.zone_at_rank(2, rank).unwrap();
            let m = unit.cell_metrics(zone).unwrap();
            let s = scaled.cell_metrics(zone).unwrap();
            assert!(m.area_steradians > 0.0 && m.perimeter_m > 0.0);
            assert!(m.compactness > 0.0 && m.compactness <= 1.0 + 1e-12);
            assert_eq!(m.edge_count, unit.edge_count(zone).unwrap());
            assert!((m.area_m2 - unit.area(zone).unwrap()).abs() < 1e-14);
            assert!((s.area_m2 / m.area_m2 - 9.0).abs() < 1e-12);
            assert!((s.perimeter_m / m.perimeter_m - 3.0).abs() < 1e-12);
            assert!((s.compactness - m.compactness).abs() < 1e-14);
            assert!(unit.polygon(zone).unwrap().contains(m.area_centroid));
            assert!((m.area_ratio - m.area_m2 / unit.reference_area(2).unwrap()).abs() < 1e-12);
            assert_eq!(
                m.local_delaunay_margin.is_some(),
                family != Family::Triangle
            );
        }
    }
}

#[test]
fn native_metrics_remain_stable_for_tiny_intrinsic_cells() {
    use catalan_dggs::{
        hex_a3::HexGeometry,
        native::{Family, NativeGrid},
    };
    let grid = NativeGrid::icosahedral(Family::Hexagon)
        .unwrap()
        .with_hex_geometry(HexGeometry::Intrinsic)
        .unwrap();
    let zone = grid
        .zone_at_rank(30, grid.count_zones(30).unwrap() / 3)
        .unwrap();
    let m = grid.cell_metrics(zone).unwrap();
    assert!(grid.polygon(zone).unwrap().contains(m.area_centroid));
    assert!(m.centroid_offset_m < m.perimeter_m);
    assert!(m.compactness > 0.8 && m.compactness <= 1.0);
}

#[test]
fn physical_metrics_reject_underflow_instead_of_reporting_zero_area() {
    use catalan_dggs::{
        geographic::Surface,
        native::{Family, Limits, NativeGrid},
        polyhedra::icosahedron,
    };
    let grid = NativeGrid::new(
        icosahedron(),
        Family::Triangle,
        Surface::Sphere { radius: 1e-160 },
        Limits::default(),
    )
    .unwrap();
    assert!(
        grid.cell_metrics(grid.zone_at_rank(30, 0).unwrap())
            .is_err()
    );
}

#[test]
fn unresolved_slender_polygon_centroids_return_errors() {
    for (t, angle, h) in [
        (0.311_f64, -0.29545_f64, 1e-12),
        (0.311, -0.29545, 1e-18),
        (0.1, -0.08, 1e-12),
    ] {
        let polygon = SphericalPolygon::new(vec![
            Vec3::new(t.cos(), -t.sin(), 0.0),
            Vec3::new(t.cos(), t.sin(), 0.0),
            Vec3::new(angle.cos(), angle.sin(), h),
        ])
        .unwrap();
        assert!(polygon.first_moment().is_err(), "t={t} h={h}");
        assert!(polygon.area_centroid().is_err(), "t={t} h={h}");
    }
}

#[test]
fn unresolved_custom_grid_centroids_are_not_reported_as_valid_metrics() {
    use catalan_dggs::{
        geographic::Surface,
        mesh::TriMesh,
        native::{Family, Limits, NativeGrid},
        polyhedra::icosahedron,
    };
    for h in [1e-9, 1e-12] {
        let base = icosahedron();
        let mut vertices = base.vertices().to_vec();
        vertices[0] =
            (h * vertices[0] + 0.5 * (1.0 - h) * vertices[1] + 0.5 * (1.0 - h) * vertices[5])
                .normalize();
        let mesh = TriMesh::new(vertices, base.faces().to_vec()).unwrap();
        let grid = NativeGrid::new(
            mesh,
            Family::Triangle,
            Surface::Sphere { radius: 1.0 },
            Limits::default(),
        )
        .unwrap();
        assert!(grid.cell_metrics(grid.zone_at_rank(0, 1).unwrap()).is_err());
    }
}
