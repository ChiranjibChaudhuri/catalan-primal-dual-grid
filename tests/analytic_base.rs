use catalan_dggs::{
    Vec3,
    analytic_base::{BaseError, pentakis_base, warp_triangle},
    dggs::Mbd,
    hex_a3::HexA3,
    mesh::signed_triangle_area,
    polyhedra::icosahedron,
};
use std::collections::BTreeSet;

#[test]
fn pentakis_refinement_has_low_area_variation_and_compact_faces() {
    for frequency in [1, 2, 3, 4, 7, 8, 16] {
        let mesh = pentakis_base(frequency, 20_000).unwrap();
        assert_eq!(
            mesh.faces().len(),
            60 * frequency as usize * frequency as usize
        );
        assert_eq!(mesh.vertices().len(), mesh.faces().len() / 2 + 2);
        assert!((mesh.area() - 4.0 * std::f64::consts::PI).abs() < 1e-12);
        let mut degree = vec![0usize; mesh.vertices().len()];
        let mut area = Vec::new();
        let mut compact = Vec::new();
        for f in mesh.faces() {
            for &v in f {
                degree[v as usize] += 1
            }
            let [a, b, c] = f.map(|i| mesh.vertices()[i as usize]);
            let ar = signed_triangle_area([a, b, c]);
            let perimeter = [(a, b), (b, c), (c, a)]
                .into_iter()
                .map(|(p, q)| p.cross(q).length().atan2(p.dot(q)))
                .sum::<f64>();
            area.push(ar);
            compact
                .push((4.0 * std::f64::consts::PI * ar - ar * ar).sqrt() / perimeter / 0.8245737);
        }
        assert_eq!(degree.iter().filter(|&&d| d == 5).count(), 12);
        assert_eq!(
            degree.iter().filter(|&&d| d == 6).count(),
            degree.len() - 12
        );
        if frequency == 16 {
            let mean = area.iter().sum::<f64>() / area.len() as f64;
            let cv = (area.iter().map(|x| (x / mean - 1.0).powi(2)).sum::<f64>()
                / area.len() as f64)
                .sqrt();
            assert!(cv < 0.0061, "area CV {cv}");
            assert!(compact.iter().all(|&c| c > 0.9335));
            assert!(compact.iter().sum::<f64>() / compact.len() as f64 > 0.9385);
        }
        let grid = HexA3::new(mesh.clone()).unwrap();
        grid.validate_base_delaunay().unwrap();
        let validated = grid.materialize(0, mesh.vertices().len() as u64).unwrap();
        assert_eq!(validated.cell_count(), mesh.vertices().len() as u64);
        let mbd = Mbd::new(mesh).unwrap();
        for point in [
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            -Vec3::X,
            Vec3::new(1., 2., 3.).normalize(),
        ] {
            let cell = mbd.point_to_cell(point, 9).unwrap();
            assert!(mbd.area(cell).unwrap() > 0.);
        }
    }
}

#[test]
fn global_certificate_rejects_a_non_delaunay_embedding() {
    let mesh = icosahedron();
    let mut vertices = mesh.vertices().to_vec();
    vertices[0] = (vertices[0] * 0.01 + vertices[1] * 0.495 + vertices[5] * 0.495).normalize();
    let distorted = catalan_dggs::mesh::TriMesh::new(vertices, mesh.faces().to_vec()).unwrap();
    let grid = HexA3::new(distorted).unwrap();
    assert!(matches!(
        grid.validate_base_delaunay(),
        Err(catalan_dggs::hex_a3::HexError::NotDelaunay)
    ));
}

#[test]
fn analytical_face_map_is_permutation_equivariant_and_seam_consistent() {
    let ico = icosahedron();
    let [a, b, c] = ico.face_vertices(0).unwrap();
    let adjacent = ico.neighbors()[0][2].unwrap();
    let d = ico
        .face_vertices(adjacent)
        .unwrap()
        .into_iter()
        .find(|&v| v != a && v != b)
        .unwrap();
    let p = warp_triangle([a, b, c], [0.2, 0.3, 0.5]).unwrap();
    let q = warp_triangle([c, a, b], [0.5, 0.2, 0.3]).unwrap();
    assert!((p - q).length() < 1e-15);
    let p = warp_triangle([a, b, c], [0.35, 0.65, 0.]).unwrap();
    let q = warp_triangle([b, a, d], [0.65, 0.35, 0.]).unwrap();
    assert!((p - q).length() < 1e-15);
    assert_eq!(warp_triangle([a, b, c], [1., 0., 0.]).unwrap(), a);
    assert!(warp_triangle([a, b, c], [0.2, 0.3, 0.7]).is_err());
    assert!(warp_triangle([a, b, c], [-0.1, 0.6, 0.5]).is_err());
}

#[test]
fn base_creation_checks_frequency_overflow_and_budget() {
    assert!(matches!(
        pentakis_base(0, 20_000),
        Err(BaseError::InvalidFrequency)
    ));
    assert!(matches!(
        pentakis_base(16, 15_359),
        Err(BaseError::ResourceLimit)
    ));
    assert!(pentakis_base(u32::MAX, usize::MAX).is_err());
    let mesh = pentakis_base(1, 60).unwrap();
    let faces = mesh
        .faces()
        .iter()
        .map(|f| {
            let mut a = *f;
            a.sort();
            a
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(faces.len(), 60);
}
