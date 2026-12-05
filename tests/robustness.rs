mod common;
use catalan_dggs::{
    Vec3,
    bim::BimCell,
    dggs::Mbd,
    hex_a3::{HexA3, HexCell, HexError},
    lookup::FaceLocator,
    mesh::TriMesh,
};
use glam::DQuat;

#[test]
fn rotated_and_deformed_meshes_preserve_lookup_completeness() {
    let ico = common::icosahedron();
    for stretch in [Vec3::ONE, Vec3::new(0.03, 0.4, 1.), Vec3::new(1., 1., 0.03)] {
        for angle in [0., 0.731, std::f64::consts::FRAC_PI_2, std::f64::consts::PI] {
            let rotation = DQuat::from_axis_angle(Vec3::new(1., 2., 3.).normalize(), angle);
            let mesh = TriMesh::new(
                ico.vertices()
                    .iter()
                    .map(|&p| rotation * (p * stretch).normalize())
                    .collect(),
                ico.faces().to_vec(),
            )
            .unwrap();
            let locator = FaceLocator::new(mesh.clone(), 25, 50).unwrap();
            let mut points: Vec<_> = common::samples(1500).collect();
            points.extend(mesh.vertices());
            for lat in 0..=25 {
                for lon in 0..=50 {
                    let theta =
                        -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * lat as f64 / 25.;
                    let phi = -std::f64::consts::PI + std::f64::consts::TAU * lon as f64 / 50.;
                    points.push(Vec3::new(
                        theta.cos() * phi.cos(),
                        theta.cos() * phi.sin(),
                        theta.sin(),
                    ));
                }
            }
            for f in mesh.faces() {
                for i in 0..3 {
                    let a = mesh.vertices()[f[i] as usize];
                    let b = mesh.vertices()[f[(i + 1) % 3] as usize];
                    let p = (a + b).normalize();
                    let n = a.cross(b).normalize();
                    points.extend([p, (p + n * 1e-13).normalize(), (p - n * 1e-13).normalize()]);
                }
            }
            for p in points {
                let want = locator.locate_exhaustive(p).unwrap();
                let hit = locator.locate(p).unwrap();
                assert_eq!(hit.face, want);
                assert!(!hit.used_fallback);
                assert!(locator.candidates(p).unwrap().contains(&want));
            }
        }
    }
}

#[test]
fn triangle_area_is_positive_and_additive_at_multiple_scales() {
    for mesh in [common::tetrahedron(), common::icosahedron()] {
        let grid = Mbd::new(mesh.clone()).unwrap();
        let mut cells: Vec<_> = (0..mesh.faces().len() as u32)
            .map(|face| BimCell {
                face,
                resolution: 0,
                a: 0,
                b: 0,
                c: 0,
            })
            .collect();
        for _ in 0..5 {
            let mut next = Vec::new();
            for cell in cells {
                let area = grid.area(cell).unwrap();
                assert!(area > 0.);
                let kids = cell.children().unwrap();
                let sum: f64 = kids.iter().map(|&c| grid.area(c).unwrap()).sum();
                assert!((area - sum).abs() < area * 1e-11 + 1e-15);
                next.extend(kids);
            }
            cells = next;
        }
        let total: f64 = cells.into_iter().map(|c| grid.area(c).unwrap()).sum();
        assert!((total - 4. * std::f64::consts::PI).abs() < 1e-10);
        for w in [10, 20, 30] {
            for bary in [[1., 0., 0.], [0.1, 0.4, 0.5], [0., 0., 1.]] {
                let c = BimCell::from_barycentric(0, w, bary).unwrap();
                let a = grid.area(c).unwrap();
                assert!(a.is_finite() && a > 0., "w={w}, area={a}");
            }
        }
    }
}

#[test]
fn spherical_encoding_is_rotation_equivariant_for_cell_interiors() {
    let mesh = common::icosahedron();
    let rotation = DQuat::from_axis_angle(Vec3::new(3., -1., 2.).normalize(), 1.123);
    let rotated = TriMesh::new(
        mesh.vertices().iter().map(|&p| rotation * p).collect(),
        mesh.faces().to_vec(),
    )
    .unwrap();
    let original = Mbd::new(mesh).unwrap();
    let rotated = Mbd::new(rotated).unwrap();
    for p in common::samples(5000) {
        for w in [0, 1, 5, 15, 25] {
            assert_eq!(
                original.point_to_cell(p, w).unwrap(),
                rotated.point_to_cell(rotation * p, w).unwrap()
            );
        }
    }
}

#[test]
fn high_resolution_implicit_hex_queries_do_not_materialize_the_globe() {
    let g = HexA3::new(common::icosahedron()).unwrap();
    for w in [10, 20, 30] {
        let count = g.cell_count(w).unwrap();
        for vertex in [0, 11, 12, count / 3, count - 1] {
            let cell = HexCell {
                resolution: w,
                vertex,
            };
            assert_eq!(
                g.neighbors(cell).unwrap().len(),
                if vertex < 12 { 5 } else { 6 }
            );
            for p in g.parents(cell).unwrap() {
                assert!(g.children(p).unwrap().contains(&cell));
            }
            for n in g.neighbors(cell).unwrap() {
                assert!(g.neighbors(n).unwrap().contains(&cell));
            }
        }
    }
}

#[test]
fn invalid_hex_realizations_are_rejected_instead_of_returning_overlapping_polygons() {
    let mesh = common::icosahedron();
    let mut v = mesh.vertices().to_vec();
    v[0] = (v[0] * 0.01 + v[1] * 0.495 + v[5] * 0.495).normalize();
    let bad = TriMesh::new(v, mesh.faces().to_vec()).unwrap();
    // Independent empty-circumcircle test confirms this fixture violates
    // spherical Delaunay: some nonincident site lies above a face plane.
    assert!(bad.faces().iter().any(|f| {
        let [a, b, c] = f.map(|i| bad.vertices()[i as usize]);
        let n = (b - a).cross(c - a).normalize();
        bad.vertices()
            .iter()
            .enumerate()
            .any(|(i, p)| !f.contains(&(i as u32)) && n.dot(*p - a) > 1e-10)
    }));
    let grid = HexA3::new(bad).unwrap();
    assert!(matches!(
        grid.materialize(0, 100),
        Err(HexError::NotDelaunay)
    ));
}

#[test]
fn higher_resolution_hex_base_meshes_are_supported() {
    let first = HexA3::new(common::icosahedron()).unwrap();
    let level = first.materialize(2, 100).unwrap();
    let second = HexA3::new(level.primal_mesh().clone()).unwrap();
    for w in 0..=3 {
        let a = first.materialize(w + 2, 3000).unwrap();
        let b = second.materialize(w, 3000).unwrap();
        assert_eq!(a.primal_mesh().faces(), b.primal_mesh().faces());
        assert_eq!(a.primal_mesh().vertices(), b.primal_mesh().vertices());
    }
}
