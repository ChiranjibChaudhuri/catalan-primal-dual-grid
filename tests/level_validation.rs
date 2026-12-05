use catalan_dggs::{
    analytic_base::paper_pentakis_base,
    geographic::Surface,
    hex_a3::{Aperture, HexA3, HexCell, HexGeometry},
    native::{Family, Limits, NativeError, NativeGrid},
    polyhedra::icosahedron,
};

#[test]
fn complete_hex_audits_match_independent_materialized_statistics() {
    let base = paper_pentakis_base(0, 60).unwrap();
    for (aperture, family) in [
        (Aperture::Three, Family::Hexagon),
        (Aperture::Four, Family::Hexagon4),
        (Aperture::Seven, Family::Hexagon7),
        (Aperture::Thirteen, Family::Hexagon13),
    ] {
        for geometry in [HexGeometry::Interpolating, HexGeometry::Intrinsic] {
            let grid = NativeGrid::new(
                base.clone(),
                family,
                Surface::Sphere { radius: 1.0 },
                Limits::default(),
            )
            .unwrap()
            .with_hex_geometry(geometry)
            .unwrap();
            let reference = HexA3::with_aperture(base.clone(), aperture)
                .unwrap()
                .with_geometry(geometry)
                .unwrap()
                .materialize(2, 6000)
                .unwrap();
            let report = grid.validate_level(2).unwrap();
            let n = reference.cell_count();
            let ratios: Vec<_> = (0..n)
                .map(|vertex| {
                    reference
                        .area(HexCell {
                            resolution: 2,
                            vertex,
                        })
                        .unwrap()
                        * n as f64
                        / (4.0 * std::f64::consts::PI)
                })
                .collect();
            let mean = ratios.iter().sum::<f64>() / n as f64;
            let std = (ratios.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
            assert_eq!(report.checked_zones, n as u128);
            assert_eq!(report.pentagons, 12);
            assert_eq!(report.hexagons, n as u128 - 12);
            assert_eq!(report.triangles, 0);
            assert_eq!(report.neighbor_links, 6 * n as u128 - 12);
            assert!((report.area.mean_ratio - mean).abs() < 1e-12);
            assert!((report.area.cv - std / mean).abs() < 1e-11);
            assert!(
                (report.area.min_ratio - ratios.iter().copied().fold(f64::INFINITY, f64::min))
                    .abs()
                    < 1e-10
            );
            assert!(report.min_delaunay_margin.unwrap() > 256.0 * f64::EPSILON);
            assert!(report.area_closure_residual.abs() < 1e-11);
        }
    }
}

#[test]
fn scalar_triangle_audit_ignores_collection_limit_and_matches_paper_fixture() {
    let grid = NativeGrid::new(
        paper_pentakis_base(4, 16000).unwrap(),
        Family::Triangle,
        Surface::Sphere { radius: 1.0 },
        Limits {
            max_zones: 1,
            max_visits: 100000,
            max_sites: 1,
        },
    )
    .unwrap();
    let report = grid.validate_level(0).unwrap();
    assert_eq!(report.checked_zones, 15360);
    assert_eq!(report.triangles, 15360);
    assert_eq!(report.neighbor_links, 46080);
    assert!((report.area.cv - 0.00663247569971).abs() < 1e-11);
    assert!(report.min_delaunay_margin.is_none());
    assert!(report.area_closure_residual.abs() < 1e-12);
}

#[test]
fn audit_preflights_visits_and_site_cache_and_handles_grouped_levels() {
    let make = |family, limits| {
        NativeGrid::new(
            icosahedron(),
            family,
            Surface::Sphere { radius: 1.0 },
            limits,
        )
        .unwrap()
    };
    let small = make(
        Family::Hexagon,
        Limits {
            max_zones: 1,
            max_visits: 100,
            max_sites: 1,
        },
    );
    assert!(matches!(
        small.validate_level(0),
        Err(NativeError::ResourceLimit)
    ));
    let visits = make(
        Family::Hexagon,
        Limits {
            max_zones: 1,
            max_visits: 10,
            max_sites: 100,
        },
    );
    assert!(matches!(
        visits.validate_level(0),
        Err(NativeError::ResourceLimit)
    ));
    assert!(matches!(
        visits.validate_level(30),
        Err(NativeError::ResourceLimit)
    ));
    let grid = make(
        Family::HexPower {
            aperture: Aperture::Three,
            steps: 2,
        },
        Limits::default(),
    )
    .with_hex_geometry(HexGeometry::Intrinsic)
    .unwrap();
    let report = grid.validate_level(1).unwrap();
    assert_eq!(report.checked_zones, 92);
    assert_eq!(report.level, 1);
}

#[test]
fn invalid_embedding_fails_the_complete_audit_instead_of_skipping_cells() {
    let base = icosahedron();
    let mut vertices = base.vertices().to_vec();
    vertices[0] = (vertices[0] * 0.01 + vertices[1] * 0.495 + vertices[5] * 0.495).normalize();
    let bad = catalan_dggs::mesh::TriMesh::new(vertices, base.faces().to_vec()).unwrap();
    let grid = NativeGrid::new(
        bad,
        Family::Hexagon,
        Surface::Sphere { radius: 1.0 },
        Limits::default(),
    )
    .unwrap();
    assert!(grid.validate_level(0).is_err());
}
