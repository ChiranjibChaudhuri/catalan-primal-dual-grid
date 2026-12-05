mod common;
use catalan_dggs::{Vec3, bim::BimCell, dggs::Mbd, lookup::FaceLocator};

#[test]
fn hash_lookup_matches_exhaustive_with_no_fallbacks_on_sphere_and_seams() {
    for mesh in [
        common::tetrahedron(),
        common::octahedron(),
        common::icosahedron(),
    ] {
        let locator = FaceLocator::new(mesh.clone(), 32, 64).unwrap();
        let mut points: Vec<_> = common::samples(10000).collect();
        points.extend(mesh.vertices());
        points.extend([
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ]);
        for f in mesh.faces() {
            for j in 0..3 {
                let a = mesh.vertices()[f[j] as usize];
                let b = mesh.vertices()[f[(j + 1) % 3] as usize];
                for t in [0.125, 0.5, 0.875] {
                    points.push((a * (1. - t) + b * t).normalize());
                }
            }
        }
        for p in points {
            let exact = locator.locate_exhaustive(p).unwrap();
            let hit = locator.locate(p).unwrap();
            assert_eq!(hit.face, exact);
            assert!(!hit.used_fallback);
            assert!(locator.candidates(p).unwrap().contains(&exact));
        }
    }
}
#[test]
fn point_encoding_handles_both_poles_and_face_vertex_ties() {
    let mesh = common::octahedron();
    let dggs = Mbd::new(mesh.clone()).unwrap();
    for w in [0, 1, 2, 10, 20, 30] {
        for (v, p) in mesh.vertices().iter().enumerate() {
            let want = mesh
                .faces()
                .iter()
                .position(|f| f.contains(&(v as u32)))
                .unwrap();
            let cell = dggs.point_to_cell(*p, w).unwrap();
            assert_eq!(cell.face, want as u32);
            assert!(cell.is_valid());
            assert!(
                dggs.vertices(cell)
                    .unwrap()
                    .iter()
                    .any(|q| q.distance(*p) < 1e-14)
            );
        }
    }
    assert!(dggs.point_to_cell(Vec3::ZERO, 0).is_err());
    assert!(dggs.point_to_cell(Vec3::X, 31).is_err());
    assert!(
        dggs.vertices(BimCell {
            face: 999,
            resolution: 0,
            a: 0,
            b: 0,
            c: 0
        })
        .is_err()
    );
}
#[test]
fn cell_centers_roundtrip_at_every_supported_resolution() {
    let dggs = Mbd::new(common::icosahedron()).unwrap();
    for face in 0..20 {
        for w in 0..=30 {
            for bary in [[0.2, 0.3, 0.5], [0.01, 0.97, 0.02], [0.8, 0.1, 0.1]] {
                let cell = BimCell::from_barycentric(face, w, bary).unwrap();
                let center = dggs.center(cell).unwrap();
                assert_eq!(dggs.point_to_cell(center, w).unwrap(), cell);
            }
        }
    }
}

#[test]
fn tiny_face_at_a_bucket_boundary_is_not_lost_to_angular_roundoff() {
    let base = common::icosahedron();
    let tri = base.face_vertices(0).unwrap();
    let s = (tri[0] + tri[1] + tri[2]).normalize();
    let delta = 1.5e-7 * 1.005f64.powi(7);
    let inner = tri.map(|p| (s + delta * (p - s)).normalize());
    let center = (inner[0] + inner[1] + inner[2]).normalize();
    let up = (inner[0] - center * center.dot(inner[0])).normalize();
    let side = up.cross(center);
    let radius = inner[0].dot(up).atan2(inner[0].dot(center));
    let transform = |p: Vec3| {
        let x = p.dot(center);
        let z = p.dot(up);
        Vec3::new(
            x * radius.cos() + z * radius.sin(),
            p.dot(side),
            -x * radius.sin() + z * radius.cos(),
        )
        .normalize()
    };
    let mut vertices: Vec<_> = base.vertices().iter().copied().map(transform).collect();
    vertices.extend(inner.map(transform));
    let [a, b, c] = base.faces()[0];
    let mut faces = vec![
        [12, 13, 14],
        [a, b, 13],
        [a, 13, 12],
        [b, c, 14],
        [b, 14, 13],
        [c, a, 12],
        [c, 12, 14],
    ];
    faces.extend_from_slice(&base.faces()[1..]);
    let mesh = catalan_dggs::mesh::TriMesh::new(vertices, faces).unwrap();
    let p = mesh.vertices()[12];
    let locator = FaceLocator::new(mesh, 2, 1).unwrap();
    assert_eq!(locator.locate_exhaustive(p).unwrap(), 0);
    assert!(locator.candidates(p).unwrap().contains(&0));
    assert_eq!(locator.locate(p).unwrap().face, 0);
    for lat in [
        0.,
        std::f64::consts::FRAC_PI_2 - 1e-9,
        std::f64::consts::FRAC_PI_2,
        -std::f64::consts::FRAC_PI_2 + 1e-9,
    ] {
        for lon in [
            0.,
            std::f64::consts::PI - 1e-9,
            std::f64::consts::PI,
            -std::f64::consts::PI + 1e-9,
        ] {
            let q = glam::DQuat::from_rotation_z(lon) * glam::DQuat::from_rotation_y(lat);
            let mesh = locator.mesh();
            let rotated = catalan_dggs::mesh::TriMesh::new(
                mesh.vertices().iter().map(|&v| q * v).collect(),
                mesh.faces().to_vec(),
            )
            .unwrap();
            let p = rotated.vertices()[12];
            for (rows, cols) in [(2, 1), (17, 37), (64, 128)] {
                let loc = FaceLocator::new(rotated.clone(), rows, cols).unwrap();
                assert_eq!(loc.locate_exhaustive(p).unwrap(), 0, "lat={lat},lon={lon}");
                assert!(loc.candidates(p).unwrap().contains(&0));
                assert_eq!(loc.locate(p).unwrap().face, 0);
            }
        }
    }
    let q = glam::DQuat::from_axis_angle(Vec3::new(1., 2., 3.).normalize(), 0.71);
    let mesh = locator.mesh();
    let rotated = catalan_dggs::mesh::TriMesh::new(
        mesh.vertices().iter().map(|&v| q * v).collect(),
        mesh.faces().to_vec(),
    )
    .unwrap();
    let loc = FaceLocator::new(rotated.clone(), 32, 64).unwrap();
    for &p in &rotated.vertices()[12..] {
        assert_eq!(loc.locate_exhaustive(p).unwrap(), 0);
        assert_eq!(loc.locate(p).unwrap().face, 0);
    }
}
