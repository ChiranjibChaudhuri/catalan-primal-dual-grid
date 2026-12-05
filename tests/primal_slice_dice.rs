use catalan_dggs::{
    Vec3,
    analytic_base::{paper_pentakis_base, pentakis_seed},
    hex_a3::{Aperture, HexA3, HexCell, HexError, HexGeometry},
    hex_metric::HexQuery,
    mesh::TriMesh,
};

fn grid(aperture: Aperture) -> HexA3 {
    HexA3::with_aperture(pentakis_seed().unwrap(), aperture)
        .unwrap()
        .with_geometry(HexGeometry::SliceDice)
        .unwrap()
}

#[test]
fn aperture_four_direct_primal_levels_match_paper_mapped_meshes() {
    let grid = grid(Aperture::Four);
    for level in 0..=3 {
        let actual = grid.materialize(level, 2000).unwrap();
        let expected = paper_pentakis_base(level, 4000).unwrap();
        assert_eq!(actual.cell_count() as usize, expected.vertices().len());
        let mut matched = std::collections::BTreeSet::new();
        let mut query = HexQuery::new(&grid, 2500);
        let mut area = 0.0;
        let mut pentagons = 0;
        for (rank, &point) in actual.primal_mesh().vertices().iter().enumerate() {
            let (other, distance) = expected
                .vertices()
                .iter()
                .enumerate()
                .map(|(i, &p)| (i, (point - p).length_squared()))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            assert!(
                distance < 1e-26,
                "level={level} rank={rank} distance={distance}"
            );
            assert!(matched.insert(other));
            let cell = HexCell {
                resolution: level,
                vertex: rank as u64,
            };
            assert_eq!(query.center(cell).unwrap().to_array(), point.to_array());
            let sparse_area = query.area(cell).unwrap();
            assert!((sparse_area / actual.area(cell).unwrap() - 1.0).abs() < 3e-11);
            area += sparse_area;
            pentagons += usize::from(grid.neighbors(cell).unwrap().len() == 5);
        }
        assert_eq!(pentagons, 12);
        assert!((area - 4.0 * std::f64::consts::PI).abs() < 3e-12);
    }
}

#[test]
fn primal_slice_dice_retains_sites_and_evaluates_fine_cells_with_small_budgets() {
    let grid = grid(Aperture::Four);
    let mut query = HexQuery::new(&grid, 512);
    for level in [1, 3, 8, 12, 15] {
        let count = grid.cell_count(level).unwrap();
        for rank in [0, 12, 31, count / 3, count - 1] {
            let cell = HexCell {
                resolution: level,
                vertex: rank,
            };
            let p = query.center(cell).unwrap();
            assert_eq!(
                p.to_array(),
                query
                    .center(HexCell {
                        resolution: level + 1,
                        vertex: rank
                    })
                    .unwrap()
                    .to_array()
            );
            assert!(query.area(cell).unwrap() > 0.0);
        }
    }
    assert!(query.evaluated_sites() < 512);
    let mut too_small = HexQuery::new(&grid, 1);
    assert!(matches!(
        too_small.area(HexCell {
            resolution: 12,
            vertex: 0
        }),
        Err(HexError::ResourceLimit)
    ));
}

#[test]
fn projection_domain_accepts_rigid_reindexings_and_rejects_incompatible_bases() {
    let base = pentakis_seed().unwrap();
    let rotation = glam::DQuat::from_axis_angle(Vec3::new(1., 2., 3.).normalize(), 0.713);
    let n = base.vertices().len();
    let permute = |i: usize| n - 1 - i;
    let rotated = TriMesh::new(
        base.vertices()
            .iter()
            .rev()
            .map(|&p| rotation * p)
            .collect(),
        base.faces()
            .iter()
            .map(|v| v.map(|i| permute(i as usize) as u32))
            .collect(),
    )
    .unwrap();
    let original = grid(Aperture::Four);
    let other = HexA3::with_aperture(rotated, Aperture::Four)
        .unwrap()
        .with_geometry(HexGeometry::SliceDice)
        .unwrap();
    let full = original.materialize(2, 500).unwrap();
    let transformed = other.materialize(2, 500).unwrap();
    for &point in full.primal_mesh().vertices() {
        assert!(
            transformed
                .primal_mesh()
                .vertices()
                .iter()
                .any(|&q| (rotation * point - q).length() < 2e-13)
        );
    }
    for wrong in [
        catalan_dggs::polyhedra::icosahedron(),
        paper_pentakis_base(1, 240).unwrap(),
    ] {
        assert!(
            HexA3::with_aperture(wrong, Aperture::Four)
                .unwrap()
                .with_geometry(HexGeometry::SliceDice)
                .is_err()
        );
    }
    let mut moved = base.vertices().to_vec();
    moved[0] = (moved[0] + Vec3::new(1e-5, -2e-5, 3e-5)).normalize();
    let moved = TriMesh::new(moved, base.faces().to_vec()).unwrap();
    assert!(
        HexA3::with_aperture(moved, Aperture::Four)
            .unwrap()
            .with_geometry(HexGeometry::SliceDice)
            .is_err()
    );
}

#[test]
fn primal_point_lookup_matches_an_exhaustive_nearest_site_reference() {
    let grid = grid(Aperture::Four);
    let level = grid.materialize(3, 2000).unwrap();
    let sites = level.primal_mesh().vertices();
    let mut query = HexQuery::new(&grid, 2500);
    for i in 0..80 {
        let p = Vec3::new((i as f64 * 1.7123).sin(), (i as f64 * 2.3113).cos(), 0.317).normalize();
        let expected = sites
            .iter()
            .enumerate()
            .min_by(|(i, a), (j, b)| {
                (p - **a)
                    .length_squared()
                    .total_cmp(&(p - **b).length_squared())
                    .then(i.cmp(j))
            })
            .unwrap()
            .0;
        assert_eq!(query.point_to_cell(p, 3).unwrap().vertex, expected as u64);
    }
}
