use catalan_dggs::{Vec3, analytic_base::paper_pentakis_base, dggs::Mbd, lookup::FaceLocator};

#[test]
fn intersected_buckets_are_small_and_keep_points_and_edges() {
    let mesh = paper_pentakis_base(0, 60).unwrap();
    let locator = FaceLocator::new_intersections(mesh.clone(), 69, 137).unwrap();
    let mut sum = 0usize;
    for row in 0..69 {
        for col in 0..137 {
            let lat =
                -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * (row as f64 + 0.5) / 69.;
            let lon = -std::f64::consts::PI + std::f64::consts::TAU * (col as f64 + 0.5) / 137.;
            let p = Vec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
            sum += locator.candidates(p).unwrap().len();
            let hit = locator.locate(p).unwrap();
            assert!(!hit.used_fallback);
            assert_eq!(hit.face, locator.locate_exhaustive(p).unwrap());
        }
    }
    let mean = sum as f64 / (69. * 137.);
    assert!((1.0..1.45).contains(&mean), "mean candidates {mean}");
    for f in mesh.faces() {
        for i in 0..3 {
            let a = mesh.vertices()[f[i] as usize];
            let b = mesh.vertices()[f[(i + 1) % 3] as usize];
            for t in [0., 0.1, 0.5, 0.9, 1.] {
                let p = ((1. - t) * a + t * b).normalize();
                let hit = locator.locate(p).unwrap();
                assert!(!hit.used_fallback);
                assert_eq!(hit.face, locator.locate_exhaustive(p).unwrap());
            }
        }
    }
    for p in [Vec3::Z, -Vec3::Z, Vec3::X, -Vec3::X] {
        let hit = locator.locate(p).unwrap();
        assert!(!hit.used_fallback);
        assert_eq!(hit.face, locator.locate_exhaustive(p).unwrap());
    }
}

#[test]
fn mbd_can_use_intersection_buckets() {
    let mesh = paper_pentakis_base(0, 60).unwrap();
    let grid = Mbd::with_intersection_lookup(mesh, 69, 137).unwrap();
    let p = Vec3::new(1., 2., 3.).normalize();
    let hit = grid.locator().locate(p).unwrap();
    assert!(!hit.used_fallback);
    let cell = grid.point_to_cell(p, 8).unwrap();
    assert_eq!(
        grid.point_to_cell(grid.center(cell).unwrap(), 8).unwrap(),
        cell
    );
}

#[test]
fn intersection_lookup_matches_exhaustive_on_rotated_refined_base() {
    use catalan_dggs::mesh::TriMesh;
    let source = paper_pentakis_base(2, 960).unwrap();
    let axis = Vec3::new(1., 2., 3.).normalize();
    let rotation = glam::DQuat::from_axis_angle(axis, 0.673);
    let mesh = TriMesh::new(
        source.vertices().iter().map(|&p| rotation * p).collect(),
        source.faces().to_vec(),
    )
    .unwrap();
    for (rows, cols) in [(2, 1), (17, 37), (64, 128)] {
        let loc = FaceLocator::new_intersections(mesh.clone(), rows, cols).unwrap();
        let mut state = 0x318f_7c26_475a_912bu64;
        for _ in 0..3000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let z = 2. * ((state >> 11) as f64 / ((1u64 << 53) as f64)) - 1.;
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let lon = std::f64::consts::TAU * ((state >> 11) as f64 / ((1u64 << 53) as f64));
            let r = (1. - z * z).sqrt();
            let p = Vec3::new(r * lon.cos(), r * lon.sin(), z);
            let hit = loc.locate(p).unwrap();
            assert!(!hit.used_fallback, "rows={rows} cols={cols} p={p:?}");
            assert_eq!(hit.face, loc.locate_exhaustive(p).unwrap());
        }
    }
}
