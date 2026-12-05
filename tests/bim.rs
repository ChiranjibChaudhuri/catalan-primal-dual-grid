use catalan_dggs::bim::{BimCell, BimError};
use std::collections::BTreeSet;

fn reference(level: u8) -> Vec<[[u32; 3]; 3]> {
    let mut triangles = vec![[[1, 0, 0], [0, 1, 0], [0, 0, 1]]];
    for _ in 0..level {
        triangles = triangles
            .into_iter()
            .flat_map(|[a, b, c]| {
                let ab = std::array::from_fn(|i| a[i] + b[i]);
                let bc = std::array::from_fn(|i| b[i] + c[i]);
                let ca = std::array::from_fn(|i| c[i] + a[i]);
                [
                    [a.map(|x| x * 2), ab, ca],
                    [ab, b.map(|x| x * 2), bc],
                    [ca, bc, c.map(|x| x * 2)],
                    [ab, bc, ca],
                ]
            })
            .collect();
    }
    triangles
}

#[test]
fn exhaustive_geometry_matches_independent_midpoint_refinement() {
    for w in 0..=8 {
        let r = (1u32 << w) as f64;
        let mut ids = BTreeSet::new();
        for tri in reference(w) {
            let bary =
                std::array::from_fn(|i| tri.iter().map(|v| v[i] as f64).sum::<f64>() / (3.0 * r));
            let cell = BimCell::from_barycentric(0, w, bary).unwrap();
            assert!(ids.insert(cell), "duplicate {cell:?}");
            let vertices = cell.planar_vertices().unwrap();
            let got: BTreeSet<_> = vertices
                .map(|v| v.map(|x| (x * r).round() as u32))
                .into_iter()
                .collect();
            assert_eq!(got, tri.into_iter().collect());
            let det = (vertices[1][1] - vertices[0][1]) * (vertices[2][2] - vertices[0][2])
                - (vertices[1][2] - vertices[0][2]) * (vertices[2][1] - vertices[0][1]);
            assert!(det > 0.0, "wrong winding {cell:?}");
            if w < 7 {
                let kids = cell.children().unwrap();
                assert_eq!(kids.into_iter().collect::<BTreeSet<_>>().len(), 4);
                for kid in kids {
                    assert_eq!(kid.parent(), Some(cell));
                }
            }
        }
        assert_eq!(ids.len(), 4usize.pow(w as u32));
    }
}

#[test]
fn all_lattice_boundary_points_encode_to_a_containing_in_face_cell() {
    for w in 0..=8 {
        let r = 1u32 << w;
        for a in 0..=r {
            for b in 0..=r - a {
                let bary = [
                    a as f64 / r as f64,
                    b as f64 / r as f64,
                    (r - a - b) as f64 / r as f64,
                ];
                let cell = BimCell::from_barycentric(0, w, bary).unwrap();
                let vertices = cell.planar_vertices().unwrap();
                assert!(
                    vertices.iter().flatten().all(|x| *x >= 0.0 && *x <= 1.0),
                    "{bary:?} -> {cell:?}"
                );
                for i in 0..3 {
                    let min = vertices.iter().map(|v| v[i]).fold(f64::INFINITY, f64::min);
                    let max = vertices
                        .iter()
                        .map(|v| v[i])
                        .fold(f64::NEG_INFINITY, f64::max);
                    assert!(bary[i] >= min && bary[i] <= max);
                }
            }
        }
    }
}

#[test]
fn all_valid_index_bands_have_exactly_four_to_the_w_cells() {
    for w in 0..=8 {
        let r = 1u32 << w;
        let mut count = 0usize;
        for a in 0..r {
            for b in 0..r {
                for sum in [2 * r - 2, 2 * r - 1] {
                    let Some(c) = sum.checked_sub(a + b) else {
                        continue;
                    };
                    if c >= r {
                        continue;
                    }
                    let cell = BimCell {
                        face: 0,
                        resolution: w,
                        a,
                        b,
                        c,
                    };
                    assert!(cell.is_valid());
                    let v = cell.planar_vertices().unwrap();
                    let center = std::array::from_fn(|i| v.iter().map(|p| p[i]).sum::<f64>() / 3.);
                    assert_eq!(BimCell::from_barycentric(0, w, center).unwrap(), cell);
                    count += 1;
                }
            }
        }
        assert_eq!(count, 4usize.pow(w as u32));
    }
}

#[test]
fn rejects_indices_whose_geometry_leaves_the_face() {
    assert!(
        !BimCell {
            face: 0,
            resolution: 1,
            a: 2,
            b: 0,
            c: 0
        }
        .is_valid()
    );
}

#[test]
fn rational_encoding_is_exact_and_float_encoding_matches_on_dyadic_inputs() {
    let mut seed = 0x1234_5678_9abc_def0u64;
    for w in 0..=30 {
        for _ in 0..1000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let den = 1u64 << 24;
            let a = seed % (den + 1);
            seed = seed.rotate_left(23).wrapping_mul(0x9e3779b97f4a7c15);
            let b = seed % (den - a + 1);
            let n = [a, b, den - a - b];
            let exact = BimCell::from_rational(17, w, n, den).unwrap();
            let float = BimCell::from_barycentric(17, w, n.map(|x| x as f64 / den as f64)).unwrap();
            assert_eq!(float, exact, "w={w}, n={n:?}");
            let lattice = exact.lattice_vertices().unwrap();
            let r = 1u128 << w;
            for i in 0..3 {
                let min = lattice.iter().map(|v| v[i]).min().unwrap() as u128;
                let max = lattice.iter().map(|v| v[i]).max().unwrap() as u128;
                assert!((n[i] as u128) * r >= min * (den as u128));
                assert!((n[i] as u128) * r <= max * (den as u128));
            }
        }
    }
    assert_eq!(
        BimCell::from_rational(0, 2, [1, 2, 1], 4).unwrap(),
        BimCell {
            face: 0,
            resolution: 2,
            a: 3,
            b: 1,
            c: 3
        }
    );
    assert!(BimCell::from_rational(0, 0, [0, 0, 0], 0).is_err());
    assert!(BimCell::from_rational(0, 2, [u64::MAX; 3], u64::MAX).is_err());
    assert!(BimCell::from_rational(0, 31, [1, 1, 1], 3).is_err());
}

#[test]
fn maximum_resolution_children_and_malformed_inputs_do_not_overflow() {
    for bary in [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0.3, 0.3, 0.4]] {
        let parent = BimCell::from_barycentric(0, 29, bary).unwrap();
        for child in parent.children().unwrap() {
            assert_eq!(child.parent(), Some(parent));
            assert!(child.children().is_err());
            assert!(
                child
                    .planar_vertices()
                    .unwrap()
                    .iter()
                    .flatten()
                    .all(|x| x.is_finite())
            );
        }
    }
    for bary in [
        [f64::NAN, 0., 1.],
        [f64::INFINITY, 0., 0.],
        [0., 0., 0.],
        [0.5, 0.5, 0.5],
    ] {
        assert!(BimCell::from_barycentric(0, 0, bary).is_err());
    }
    let bad = BimCell {
        face: 0,
        resolution: 255,
        a: u32::MAX,
        b: u32::MAX,
        c: u32::MAX,
    };
    assert!(!bad.is_valid());
    assert_eq!(bad.parent(), None);
    assert!(bad.children().is_err());
}

#[test]
fn uses_paper_floor_rule_and_vertex_correction() {
    let interior = BimCell::from_barycentric(7, 2, [0.4, 0.35, 0.25]).unwrap();
    assert_eq!([interior.a, interior.b, interior.c], [2, 2, 3]);
    let vertex = BimCell::from_barycentric(7, 2, [0.25, 0.5, 0.25]).unwrap();
    assert_eq!([vertex.a, vertex.b, vertex.c], [3, 1, 3]);
    assert!(vertex.is_valid());
}

#[test]
fn rejects_out_of_domain_barycentric_coordinates() {
    assert_eq!(
        BimCell::from_barycentric(0, 2, [1.1, -0.1, 0.0]),
        Err(BimError::InvalidBarycentric)
    );
}

#[test]
fn paper_lattice_geometry_and_hierarchy_are_consistent() {
    for resolution in 0..=5 {
        let root = BimCell::from_barycentric(11, resolution, [1.0 / 3.0; 3]).unwrap();
        assert!(root.is_valid());
        let vertices = root.planar_vertices().unwrap();
        for v in vertices {
            assert!(v.iter().all(|x| *x >= -1e-12 && *x <= 1.0 + 1e-12));
            assert!((v.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        if resolution < 5 {
            let children = root.children().unwrap();
            assert_eq!(children.len(), 4);
            for child in children {
                assert_eq!(child.parent(), Some(root));
            }
        }
    }
}
