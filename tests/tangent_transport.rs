use catalan_dggs::{
    Vec3,
    geographic::Surface,
    native::{Family, Limits, NativeGrid},
};

fn matmul(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j]))
}
#[test]
fn native_transport_covers_pentagons_hexagons_and_exact_reciprocals() {
    let g = NativeGrid::default_grid().unwrap();
    for level in [0, 1] {
        let s = g.tangent_transport_stencil(level, None).unwrap();
        assert_eq!(
            s.stencil.input_ranks.len(),
            g.count_zones(level).unwrap() as usize
        );
        assert_eq!(s.stencil.degrees.iter().filter(|&&d| d == 5).count(), 12);
        assert!(s.stencil.degrees.contains(&6));
        for (i, row) in s.stencil.indices.iter().enumerate() {
            let target = row[0] as usize;
            for slot in 0..6 {
                let t = s.rotations[i][slot];
                if slot >= s.stencil.degrees[i] as usize {
                    assert_eq!(t, [[0.; 2]; 2]);
                    continue;
                }
                let source = row[slot + 1] as usize;
                let p = s.input_centers[source];
                let q = s.input_centers[target];
                for k in 0..2 {
                    let v = s.input_frames[source][k];
                    let transported = v - (p + q) * (v.dot(q) / (1. + p.dot(q)));
                    for (j, line) in t.iter().enumerate() {
                        assert!(
                            (line[k] - s.input_frames[target][j].dot(transported)).abs() < 2e-13
                        );
                    }
                }
                let back = s.stencil.indices[source]
                    .iter()
                    .position(|&x| x == target as u32)
                    .unwrap()
                    - 1;
                for (a, line) in t.iter().enumerate() {
                    for (b, value) in line.iter().enumerate() {
                        assert_eq!(value.to_bits(), s.rotations[source][back][b][a].to_bits());
                    }
                }
                let det = t[0][0] * t[1][1] - t[0][1] * t[1][0];
                assert!((det - 1.).abs() < 2e-13);
            }
        }
        assert_eq!(
            s.to_document(&g).unwrap()["schema"],
            "catalan-tangent-transport-v1"
        );
    }
}
#[test]
fn transport_triangle_holonomy_records_spherical_curvature() {
    let g = NativeGrid::default_grid().unwrap();
    let s = g.tangent_transport_stencil(0, None).unwrap();
    let [a, b, c] = g.mesh().faces()[0].map(|v| v as usize);
    let edge = |i: usize, j: usize| {
        let k = s.stencil.indices[i]
            .iter()
            .position(|&x| x == j as u32)
            .unwrap()
            - 1;
        s.rotations[i][k]
    };
    let loop_rotation = matmul(edge(a, c), matmul(edge(c, b), edge(b, a)));
    let angle = loop_rotation[1][0].atan2(loop_rotation[0][0]).abs();
    let area = catalan_dggs::mesh::signed_triangle_area([
        s.input_centers[a],
        s.input_centers[b],
        s.input_centers[c],
    ])
    .abs();
    assert!((angle - area).abs() < 3e-13);
    assert!(angle > 0.1);
}
#[test]
fn transport_has_resolved_frames_at_poles_and_seals_public_geometry() {
    let mesh = catalan_dggs::analytic_base::pentakis_seed().unwrap();
    let r = glam::DQuat::from_rotation_arc(mesh.vertices()[0], Vec3::Z);
    let rotated = catalan_dggs::mesh::TriMesh::new(
        mesh.vertices().iter().map(|&v| r * v).collect(),
        mesh.faces().to_vec(),
    )
    .unwrap();
    let g = NativeGrid::new(
        rotated,
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits::default(),
    )
    .unwrap();
    let s = g.tangent_transport_stencil(0, None).unwrap();
    for (p, e) in s.input_centers.iter().zip(&s.input_frames) {
        assert!(p.dot(e[0]).abs() < 2e-14);
        assert!(p.dot(e[1]).abs() < 2e-14);
        assert!((e[0].cross(e[1]) - *p).length() < 2e-14);
    }
    let mut changed = s.clone();
    changed.input_centers[0].x += 1e-8;
    assert!(changed.to_document(&g).is_err());
    let mut changed = s.clone();
    changed.rotations[0][0][0][0] += 1e-8;
    assert!(changed.to_document(&g).is_err());
    let mut changed = s.clone();
    changed.stencil.indices[0][1] = changed.stencil.indices[0][0];
    assert!(changed.to_document(&g).is_err());
    let foreign = NativeGrid::default_grid().unwrap();
    assert!(s.to_document(&foreign).is_err());
}
#[test]
fn transport_preserves_bounded_halos_and_resource_rejection() {
    let g = NativeGrid::default_grid().unwrap();
    let z = g.zone_at_rank(12, 0).unwrap();
    let s = g.tangent_transport_stencil(12, Some(&[z])).unwrap();
    assert_eq!(s.stencil.output_ranks.len(), 1);
    assert!(s.stencil.input_ranks.len() <= 7);
    let limited = NativeGrid::primal_dual(
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits {
            max_sites: 1,
            ..Limits::default()
        },
    )
    .unwrap();
    assert!(limited.tangent_transport_stencil(0, None).is_err());
}
