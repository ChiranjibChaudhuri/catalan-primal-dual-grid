use catalan_dggs::{
    geographic::{Crs, Surface},
    native::{Family, Limits, NativeGrid},
    polyhedra::icosahedron,
};

#[test]
fn dense_identity_is_a_bijection_and_rejects_foreign_configs() {
    for family in [Family::Triangle, Family::Hexagon] {
        let grid = NativeGrid::new(
            icosahedron(),
            family,
            Surface::Wgs84Authalic,
            Limits::default(),
        )
        .unwrap();
        for level in 0..=4 {
            let n = grid.count_zones(level).unwrap();
            for rank in 0..n {
                let cell = grid.zone_at_rank(level, rank).unwrap();
                assert_eq!(grid.zone_rank(cell).unwrap(), rank);
                let id = grid.text_id(cell).unwrap();
                assert_eq!(grid.parse_id(&id).unwrap(), cell);
                assert!(grid.parse_id(&(id.clone() + ":0")).is_err());
                let other = NativeGrid::new(
                    icosahedron(),
                    family,
                    Surface::Sphere { radius: 1. },
                    Limits::default(),
                )
                .unwrap();
                assert!(other.parse_id(&id).is_err());
            }
            assert!(grid.zone_at_rank(level, n).is_err());
        }
        let n = grid.count_zones(30).unwrap();
        for rank in [0, n / 2, n - 1] {
            let cell = grid.zone_at_rank(30, rank).unwrap();
            assert_eq!(grid.zone_rank(cell).unwrap(), rank);
        }
    }
}

#[test]
fn native_geometry_and_hierarchy_preserve_underlying_contracts() {
    for family in [Family::Triangle, Family::Hexagon] {
        let grid = NativeGrid::icosahedral(family).unwrap();
        for level in 0..=3 {
            let mut total = 0.;
            let mut q = grid.query();
            for rank in 0..grid.count_zones(level).unwrap() {
                let z = grid.zone_at_rank(level, rank).unwrap();
                let p = q.center(z).unwrap();
                assert_eq!(q.point_to_zone(p, level).unwrap(), z);
                let area = q.area(z).unwrap();
                assert!(area > 0.);
                total += area;
                for n in grid.neighbors(z).unwrap() {
                    assert!(grid.are_neighbors(z, n).unwrap())
                }
                for c in grid.children(z).unwrap() {
                    assert!(grid.parents(c).unwrap().contains(&z))
                }
                let central = grid.centroid_child(z).unwrap();
                assert_eq!(grid.centroid_parent(central).unwrap(), Some(z));
            }
            let earth = 4. * std::f64::consts::PI * grid.surface().radius().powi(2);
            assert!((total / earth - 1.).abs() < 5e-13);
        }
        let z = grid.zone_from_crs(8, Crs::Crs84, [179.9, 45.]).unwrap();
        let coordinates = grid.zone_center_crs(z, Crs::Epsg4326).unwrap();
        assert!(coordinates[0].abs() <= 90. && coordinates[1].abs() <= 180.);
        assert_eq!(grid.max_level(), 30);
    }
}

#[test]
fn reference_scale_selection_is_checked_and_monotone() {
    let grid = NativeGrid::icosahedral(Family::Triangle).unwrap();
    assert_eq!(grid.count_zones(30).unwrap(), 20u128 * 4u128.pow(30));
    assert!(grid.count_zones(31).is_err());
    for l in 0..=30 {
        let area = grid.reference_area(l).unwrap();
        assert_eq!(grid.level_from_area(area).unwrap(), l);
        let scale = grid.scale_from_level(l, 0, 0.28).unwrap();
        assert_eq!(grid.level_from_scale(scale, 0, 0.28).unwrap(), l);
        assert_eq!(
            grid.level_from_meters(grid.meters_from_level(l, 0).unwrap(), 0)
                .unwrap(),
            l
        );
    }
    assert!(grid.level_from_area(0.).is_err());
    assert!(grid.level_from_scale(f64::NAN, 0, 0.28).is_err());
    assert!(grid.scale_from_level(0, 0, 0.).is_err());
}

#[test]
fn invalid_queries_are_rejected_even_when_a_predicate_can_short_circuit() {
    use catalan_dggs::{hex_a3::HexCell, native::Zone};
    let g = NativeGrid::icosahedral(Family::Triangle).unwrap();
    let root = g.zone_at_rank(0, 0).unwrap();
    assert!(
        g.are_neighbors(
            Zone::Hexagon(HexCell {
                resolution: 2,
                vertex: 0
            }),
            root
        )
        .is_err()
    );
    assert!(
        Surface::Sphere { radius: f64::NAN }
            .geographic(catalan_dggs::Vec3::X)
            .is_err()
    );
    let limited = NativeGrid::new(
        icosahedron(),
        Family::Triangle,
        Surface::Wgs84Authalic,
        Limits {
            max_zones: 1,
            max_visits: 1,
            max_sites: 100,
        },
    )
    .unwrap();
    assert!(limited.refined_vertices_crs(root, Crs::Crs84, 16).is_err());
}
