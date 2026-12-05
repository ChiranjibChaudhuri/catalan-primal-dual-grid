#![allow(dead_code)]
use catalan_dggs::{Vec3, mesh::TriMesh};

pub fn tetrahedron() -> TriMesh {
    let v = vec![
        Vec3::new(1., 1., 1.),
        Vec3::new(-1., -1., 1.),
        Vec3::new(-1., 1., -1.),
        Vec3::new(1., -1., -1.),
    ];
    oriented(v, vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
}
pub fn octahedron() -> TriMesh {
    oriented(
        vec![
            Vec3::X,
            Vec3::Y,
            Vec3::NEG_X,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ],
        vec![
            [4, 0, 1],
            [4, 1, 2],
            [4, 2, 3],
            [4, 3, 0],
            [5, 1, 0],
            [5, 2, 1],
            [5, 3, 2],
            [5, 0, 3],
        ],
    )
}
pub fn icosahedron() -> TriMesh {
    let t = (1. + 5f64.sqrt()) / 2.;
    let v = vec![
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
    ];
    oriented(
        v,
        vec![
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
        ],
    )
}
fn oriented(v: Vec<Vec3>, mut f: Vec<[u32; 3]>) -> TriMesh {
    let v: Vec<_> = v.into_iter().map(Vec3::normalize).collect();
    for face in &mut f {
        let [a, b, c] = face.map(|i| v[i as usize]);
        if a.dot(b.cross(c)) < 0. {
            face.swap(1, 2);
        }
    }
    TriMesh::new(v, f).unwrap()
}
pub fn samples(n: usize) -> impl Iterator<Item = Vec3> {
    (0..n).map(move |i| {
        let z = 1. - 2. * (i as f64 + 0.5) / n as f64;
        let theta = i as f64 * std::f64::consts::PI * (3. - 5f64.sqrt());
        Vec3::new(
            (1. - z * z).sqrt() * theta.cos(),
            (1. - z * z).sqrt() * theta.sin(),
            z,
        )
    })
}
