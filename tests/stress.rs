mod common;
use catalan_dggs::{
    bim::BimCell,
    dggs::Mbd,
    hex_a3::{HexA3, HexCell},
};

#[test]
#[ignore = "larger release-mode validation, run explicitly"]
fn large_base_mesh_and_hex_geometry_stress() {
    let grid = HexA3::new(common::icosahedron()).unwrap();
    let level = grid.materialize(8, 70000).unwrap();
    assert_eq!(level.cell_count(), 65612);
    let mut area = 0.;
    for vertex in 0..level.cell_count() {
        let cell = HexCell {
            resolution: 8,
            vertex,
        };
        area += level.area(cell).unwrap();
        assert_eq!(
            level.point_to_cell(level.center(cell).unwrap()).unwrap(),
            cell
        );
    }
    assert!((area - 4. * std::f64::consts::PI).abs() < 1e-9);
    let base = level.primal_mesh().clone();
    let higher = HexA3::new(base.clone()).unwrap();
    // This base has enough faces that its level-30 counts exceed u64.
    // It must return an error, never wrap or panic.
    assert!(higher.cell_count(30).is_err());
    assert!(
        higher
            .children(HexCell {
                resolution: 29,
                vertex: 0
            })
            .is_err()
    );
    let triangles = Mbd::new(base).unwrap();
    for p in common::samples(30000) {
        let hit = triangles.locator().locate(p).unwrap();
        assert!(!hit.used_fallback);
        let cell = triangles.point_to_cell(p, 10).unwrap();
        assert!(cell.is_valid());
        assert!(triangles.area(cell).unwrap() > 0.);
    }
    for face in [0, 1000, 131219] {
        let c = BimCell::from_rational(face, 20, [1, 1, 1], 3).unwrap();
        assert_eq!(
            triangles
                .point_to_cell(triangles.center(c).unwrap(), 20)
                .unwrap(),
            c
        );
    }
}
