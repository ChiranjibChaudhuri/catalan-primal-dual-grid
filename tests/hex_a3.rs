mod common;
use catalan_dggs::{
    Vec3,
    hex_a3::{HexA3, HexCell},
};
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn implicit_a3_counts_and_shared_hierarchy_are_exact() {
    let grid = HexA3::new(common::icosahedron()).unwrap();
    for (w, &count) in [12, 32, 92, 272, 812, 2432, 7292].iter().enumerate() {
        let w = w as u8;
        assert_eq!(grid.cell_count(w).unwrap(), count);
        let mut pentagons = 0;
        for vertex in 0..count {
            let cell = HexCell {
                resolution: w,
                vertex,
            };
            let ns = grid.neighbors(cell).unwrap();
            if ns.len() == 5 {
                pentagons += 1;
            } else {
                assert_eq!(ns.len(), 6);
            }
            assert_eq!(ns.iter().copied().collect::<BTreeSet<_>>().len(), ns.len());
            assert!(!ns.contains(&cell));
            for n in ns {
                assert!(grid.neighbors(n).unwrap().contains(&cell));
            }
            if w > 0 {
                let parents = grid.parents(cell).unwrap();
                assert_eq!(
                    parents.len(),
                    if vertex < grid.cell_count(w - 1).unwrap() {
                        1
                    } else {
                        3
                    }
                );
                for p in parents {
                    assert!(grid.children(p).unwrap().contains(&cell));
                }
            }
            if w < 6 {
                for child in grid.children(cell).unwrap() {
                    assert!(grid.parents(child).unwrap().contains(&cell));
                }
            }
        }
        assert_eq!(pentagons, 12);
    }
}

#[test]
fn analytical_faces_and_edge_frames_form_a_closed_sphere() {
    let grid = HexA3::new(common::icosahedron()).unwrap();
    for w in 0..=5 {
        let mut edges: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for f in 0..grid.face_count(w).unwrap() {
            let v = grid.face_vertices(w, f).unwrap();
            for axis in 0..3 {
                let mut edge = [v[(axis + 1) % 3], v[(axis + 2) % 3]];
                edge.sort();
                edges.entry(edge).or_default().push((f, axis));
                let (g, j) = grid.face_neighbor(w, f, axis).unwrap();
                assert_eq!(grid.face_neighbor(w, g, j).unwrap(), (f, axis));
            }
        }
        for e in edges.values() {
            assert_eq!(e.len(), 2);
            assert_eq!(grid.face_neighbor(w, e[0].0, e[0].1).unwrap(), e[1]);
        }
    }
}

#[test]
fn validated_hex_geometry_tiles_sphere_and_matches_nearest_site_oracle() {
    let grid = HexA3::new(common::icosahedron()).unwrap();
    for w in 0..=5 {
        let level = grid.materialize(w, 10000).unwrap();
        let count = grid.cell_count(w).unwrap();
        let mut total = 0.;
        let mut edges: BTreeMap<_, usize> = BTreeMap::new();
        for vertex in 0..count {
            let cell = HexCell {
                resolution: w,
                vertex,
            };
            let boundary = level.boundary(cell).unwrap();
            assert_eq!(boundary.len(), if vertex < 12 { 5 } else { 6 });
            total += level.area(cell).unwrap();
            let center = level.center(cell).unwrap();
            assert_eq!(level.point_to_cell(center).unwrap(), cell);
            let q: Vec<_> = boundary
                .iter()
                .map(|p| p.to_array().map(|x| (x * 1e11).round() as i64))
                .collect();
            for i in 0..q.len() {
                let mut e = [q[i], q[(i + 1) % q.len()]];
                e.sort();
                *edges.entry(e).or_default() += 1;
            }
        }
        assert!(
            (total - 4. * std::f64::consts::PI).abs() < 1e-10,
            "level {w}: {total}"
        );
        assert!(edges.values().all(|&n| n == 2));
        for p in common::samples(1500).chain([Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z]) {
            let mut want = 0;
            let mut best = f64::NEG_INFINITY;
            for vertex in 0..count {
                let score = p.dot(
                    level
                        .center(HexCell {
                            resolution: w,
                            vertex,
                        })
                        .unwrap(),
                );
                if score > best + 1e-14 {
                    best = score;
                    want = vertex;
                }
            }
            assert_eq!(level.point_to_cell(p).unwrap().vertex, want);
        }
    }
}

#[test]
fn hex_input_and_resource_limits_fail_cleanly() {
    assert!(HexA3::new(common::tetrahedron()).is_err());
    let grid = HexA3::new(common::icosahedron()).unwrap();
    assert!(grid.materialize(10, 1000).is_err());
    assert!(grid.cell_count(31).is_err());
    assert!(
        grid.neighbors(HexCell {
            resolution: 0,
            vertex: 12
        })
        .is_err()
    );
    assert!(grid.face_neighbor(0, 0, 3).is_err());
    assert!(
        grid.parents(HexCell {
            resolution: 0,
            vertex: 0
        })
        .unwrap()
        .is_empty()
    );
}

#[test]
fn polygon_vertices_and_edge_ties_choose_the_smallest_closest_site() {
    let grid = HexA3::new(common::icosahedron()).unwrap();
    for w in 0..=3 {
        let level = grid.materialize(w, 1000).unwrap();
        for vertex in 0..level.cell_count() {
            let cell = HexCell {
                resolution: w,
                vertex,
            };
            let boundary = level.boundary(cell).unwrap();
            for i in 0..boundary.len() {
                for p in [
                    boundary[i],
                    (boundary[i] + boundary[(i + 1) % boundary.len()]).normalize(),
                ] {
                    let peak = (0..level.cell_count())
                        .map(|v| {
                            p.dot(
                                level
                                    .center(HexCell {
                                        resolution: w,
                                        vertex: v,
                                    })
                                    .unwrap(),
                            )
                        })
                        .fold(f64::NEG_INFINITY, f64::max);
                    let want = (0..level.cell_count())
                        .find(|&v| {
                            p.dot(
                                level
                                    .center(HexCell {
                                        resolution: w,
                                        vertex: v,
                                    })
                                    .unwrap(),
                            ) >= peak - 1e-14
                        })
                        .unwrap();
                    let got = level.point_to_cell(p).unwrap().vertex;
                    let dw = (p - level
                        .center(HexCell {
                            resolution: w,
                            vertex: want,
                        })
                        .unwrap())
                    .length_squared();
                    let dg = (p - level
                        .center(HexCell {
                            resolution: w,
                            vertex: got,
                        })
                        .unwrap())
                    .length_squared();
                    assert_eq!(
                        got,
                        want,
                        "w={w} cell={vertex} p={p:?} dw={dw:?} dg={dg:?} diff={:?}",
                        dw - dg
                    );
                }
            }
        }
        assert!(level.point_to_cell(Vec3::ZERO).is_err());
        assert!(level.point_to_cell(Vec3::splat(f64::NAN)).is_err());
        assert!(
            level
                .center(HexCell {
                    resolution: w + 1,
                    vertex: 0
                })
                .is_err()
        );
        assert!(
            level
                .boundary(HexCell {
                    resolution: w,
                    vertex: level.cell_count()
                })
                .is_err()
        );
    }
}
