mod common;
use catalan_dggs::{
    Vec3,
    mesh::{MeshError, TriMesh},
    projection::*,
};

#[test]
fn closed_meshes_have_reciprocal_edges_and_spherical_area() {
    for mesh in [
        common::tetrahedron(),
        common::octahedron(),
        common::icosahedron(),
    ] {
        assert!((mesh.area() - 4. * std::f64::consts::PI).abs() < 1e-12);
        for (i, ns) in mesh.neighbors().iter().enumerate() {
            for n in ns {
                assert!(mesh.neighbors()[n.unwrap() as usize].contains(&Some(i as u32)));
            }
        }
    }
}
#[test]
fn mesh_validation_rejects_unused_vertices_and_malformed_surfaces() {
    let m = common::tetrahedron();
    let mut v = m.vertices().to_vec();
    v.push(Vec3::X);
    assert!(matches!(
        TriMesh::new(v, m.faces().to_vec()),
        Err(MeshError::NotSphere)
    ));
    assert!(TriMesh::new(m.vertices().to_vec(), m.faces()[1..].to_vec()).is_err());
    let mut f = m.faces().to_vec();
    f[0].swap(0, 1);
    assert!(TriMesh::new(m.vertices().to_vec(), f).is_err());
    let mut f = m.faces().to_vec();
    f.push(f[0]);
    assert!(TriMesh::new(m.vertices().to_vec(), f).is_err());
    assert!(TriMesh::new(vec![Vec3::ZERO], vec![[0, 0, 0]]).is_err());
    assert!(TriMesh::new(vec![Vec3::splat(f64::NAN)], vec![[0, 0, 0]]).is_err());
    assert!(TriMesh::new(m.vertices().to_vec(), vec![[0, 1, 99]]).is_err());
}
#[test]
fn projection_reconstructs_barycentrics_and_spherical_directions() {
    for mesh in [
        common::tetrahedron(),
        common::octahedron(),
        common::icosahedron(),
    ] {
        for face in 0..mesh.faces().len() as u32 {
            let base = mesh.face_vertices(face).unwrap();
            for bary in [
                [1., 0., 0.],
                [0., 1., 0.],
                [0., 0., 1.],
                [0.2, 0.3, 0.5],
                [0., 0.4, 0.6],
            ] {
                let planar = base[0] * bary[0] + base[1] * bary[1] + base[2] * bary[2];
                let p = planar.normalize();
                let q = project_to_face(&mesh, face, p).unwrap();
                assert!(q.distance(planar) < 1e-13);
                let w = barycentric(&mesh, face, q).unwrap();
                assert!(w.into_iter().zip(bary).all(|(x, y)| (x - y).abs() < 1e-13));
                assert!(inverse_project(q).unwrap().distance(p) < 1e-14);
            }
        }
    }
    assert!(inverse_project(Vec3::ZERO).is_err());
    assert!(inverse_project(Vec3::splat(f64::INFINITY)).is_err());
}
#[test]
fn projection_rejects_invalid_direction_face_and_horizon() {
    let m = common::octahedron();
    assert!(project_to_face(&m, 99, Vec3::X).is_err());
    assert!(project_to_face(&m, 0, Vec3::ZERO).is_err());
    assert!(project_to_face(&m, 0, Vec3::NEG_X).is_err());
    assert!(project_to_face(&m, 0, Vec3::splat(f64::NAN)).is_err());
}

#[test]
fn public_icosahedron_has_twenty_regular_faces_and_twelve_vertices() {
    let mesh = catalan_dggs::polyhedra::icosahedron();
    assert_eq!(mesh.faces().len(), 20);
    assert_eq!(mesh.vertices().len(), 12);
    for f in mesh.faces() {
        for i in 0..3 {
            let a = mesh.vertices()[f[i] as usize];
            let b = mesh.vertices()[f[(i + 1) % 3] as usize];
            assert!((a.dot(b) - 1. / 5f64.sqrt()).abs() < 1e-14);
        }
    }
}

#[test]
fn disconnected_meshes_and_extreme_vectors_are_handled() {
    let m = common::tetrahedron();
    let mut vertices = m.vertices().to_vec();
    vertices.extend(m.vertices());
    let mut faces = m.faces().to_vec();
    faces.extend(m.faces().iter().map(|f| f.map(|i| i + 4)));
    assert!(TriMesh::new(vertices, faces).is_err());
    for scale in [1e308, 1e-300, f64::from_bits(1)] {
        let p = inverse_project(Vec3::splat(scale)).unwrap();
        assert!(p.is_finite());
        assert!((p.length() - 1.).abs() < 1e-14);
    }
    assert!(barycentric(&m, 0, Vec3::ZERO).is_err());
    let root = catalan_dggs::bim::BimCell {
        face: 0,
        resolution: 0,
        a: 0,
        b: 0,
        c: 0,
    };
    assert!(root.spherical_vertices([Vec3::ZERO; 3]).is_err());
    assert!(root.spherical_vertices([Vec3::splat(f64::NAN); 3]).is_err());
}

#[test]
fn finite_huge_off_plane_inputs_cannot_bypass_barycentric_validation() {
    let mesh = common::icosahedron();
    for p in [Vec3::splat(1e200), Vec3::splat(1e308), Vec3::X * 1e308] {
        assert!(
            barycentric(&mesh, 0, p).is_err(),
            "accepted off-plane input {p:?}"
        );
    }
}

#[test]
fn front_side_projection_remains_finite_as_the_horizon_is_approached() {
    let mesh = common::icosahedron();
    for face in 0..20 {
        let [a, b, c] = mesh.face_vertices(face).unwrap();
        let n = (b - a).cross(c - a).normalize();
        let axis = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        let tangent = (axis - n * axis.dot(n)).normalize();
        for epsilon in [1e-3, 1e-6, 1e-9, 1e-12] {
            let p = (tangent + n * epsilon).normalize();
            let q = project_to_face(&mesh, face, p).unwrap();
            assert!(q.is_finite());
            assert!(inverse_project(q).unwrap().distance(p) < 1e-14);
            let w = barycentric(&mesh, face, q).unwrap();
            let rebuilt = a * w[0] + b * w[1] + c * w[2];
            assert!(rebuilt.distance(q) / q.length() < 1e-10);
        }
    }
}
