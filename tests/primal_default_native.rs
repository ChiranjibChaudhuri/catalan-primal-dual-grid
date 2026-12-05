use catalan_dggs::{
    geographic::Surface,
    hex_a3::HexGeometry,
    native::{Family, Limits, NativeError, NativeGrid},
};

#[test]
fn default_native_factory_selects_unshifted_catalan_hex4() {
    let grid = NativeGrid::default_grid().unwrap();
    assert_eq!(grid.family(), Family::Hexagon4);
    assert_eq!(grid.hex_geometry(), Some(HexGeometry::SliceDice));
    assert!(matches!(grid.surface(), Surface::Wgs84Authalic));
    assert_eq!(grid.mesh().vertices().len(), 32);
    assert_eq!(grid.mesh().faces().len(), 60);
    assert_eq!(grid.count_zones(0).unwrap(), 32);
    assert_eq!(grid.count_zones(1).unwrap(), 122);
    let mut pentagons = 0;
    let mut hexagons = 0;
    for rank in 0..32 {
        match grid
            .edge_count(grid.zone_at_rank(0, rank).unwrap())
            .unwrap()
        {
            5 => pentagons += 1,
            6 => hexagons += 1,
            degree => panic!("unexpected degree {degree}"),
        }
    }
    assert_eq!((pentagons, hexagons), (12, 20));
}

#[test]
fn primal_dual_factory_preserves_explicit_family_surface_and_budgets() {
    let grid = NativeGrid::primal_dual(
        Family::Hexagon7,
        Surface::Sphere { radius: 2. },
        Limits {
            max_zones: 2,
            max_visits: 8,
            max_sites: 10,
        },
    )
    .unwrap();
    assert_eq!(grid.refinement_ratio(), 7);
    assert_eq!(grid.count_zones(1).unwrap(), 212);
    assert_eq!(grid.surface().radius(), 2.);
    assert_eq!(grid.limits().max_sites, 10);
    assert!(matches!(
        grid.list_zones(0, None),
        Err(NativeError::ResourceLimit)
    ));
}

#[test]
fn primal_dual_factory_rejects_triangle_and_invalid_configuration() {
    assert!(
        NativeGrid::primal_dual(Family::Triangle, Surface::Wgs84Authalic, Limits::default())
            .is_err()
    );
    assert!(
        NativeGrid::primal_dual(
            Family::Hexagon4,
            Surface::Sphere { radius: -1. },
            Limits::default()
        )
        .is_err()
    );
    assert!(
        NativeGrid::primal_dual(
            Family::Hexagon4,
            Surface::Wgs84Authalic,
            Limits {
                max_zones: 0,
                ..Limits::default()
            }
        )
        .is_err()
    );
}
