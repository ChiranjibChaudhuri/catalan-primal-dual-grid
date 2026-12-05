//! Deterministic, outward-oriented regular base mesh.
use crate::{Vec3, mesh::TriMesh};

pub fn icosahedron() -> TriMesh {
    let t = (1.0 + 5f64.sqrt()) / 2.0;
    let vertices = vec![
        Vec3::new(-1., t, 0.),
        Vec3::new(1., t, 0.),
        Vec3::new(-1., -t, 0.),
        Vec3::new(1., -t, 0.),
        Vec3::new(0., -1., t),
        Vec3::new(0., 1., t),
        Vec3::new(0., -1., -t),
        Vec3::new(0., 1., -t),
        Vec3::new(t, 0., -1.),
        Vec3::new(t, 0., 1.),
        Vec3::new(-t, 0., -1.),
        Vec3::new(-t, 0., 1.),
    ]
    .into_iter()
    .map(Vec3::normalize)
    .collect();
    let faces = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    TriMesh::new(vertices, faces).expect("regular icosahedron is a valid spherical mesh")
}
