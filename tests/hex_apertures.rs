use catalan_dggs::{
    Vec3,
    analytic_base::pentakis_base,
    hex_a3::{Aperture, HexA3, HexCell},
    hex_metric::HexQuery,
    polyhedra::icosahedron,
};
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn aperture_thirteen_preserves_manifold_and_hierarchy() {
    let grid = HexA3::with_aperture(icosahedron(), Aperture::Thirteen).unwrap();
    for level in 0..=3 {
        let mut edges = BTreeMap::<(u64, u64), Vec<(u64, usize)>>::new();
        for face in 0..grid.face_count(level).unwrap() {
            let v = grid.face_vertices(level, face).unwrap();
            for axis in 0..3 {
                let (a, b) = (v[(axis + 1) % 3], v[(axis + 2) % 3]);
                edges
                    .entry((a.min(b), a.max(b)))
                    .or_default()
                    .push((face, axis));
            }
        }
        assert_eq!(
            grid.face_count(level).unwrap(),
            20 * 13u64.pow(level.into())
        );
        assert!(edges.values().all(|e| e.len() == 2 && grid.face_neighbor(level, e[0].0, e[0].1).unwrap() == e[1]));
        let mut pentagons = 0;
        for vertex in 0..grid.cell_count(level).unwrap() {
            let c = HexCell {
                resolution: level,
                vertex,
            };
            let degree = grid.neighbors(c).unwrap().len();
            assert!(degree == 5 || degree == 6);
            pentagons += usize::from(degree == 5);
            if level > 0 {
                let p = grid.parents(c).unwrap();
                assert_eq!(p.len(), 1);
                assert!(grid.children(p[0]).unwrap().contains(&c));
            }
        }
        assert_eq!(pentagons, 12);
        let full = grid.materialize(level, 25_000).unwrap();
        let mut sparse = HexQuery::new(&grid, 30_000);
        for vertex in (0..grid.cell_count(level).unwrap()).step_by(31) {
            let c = HexCell {
                resolution: level,
                vertex,
            };
            let p = sparse.center(c).unwrap();
            assert!((p - full.center(c).unwrap()).length() < 2e-15);
            assert_eq!(sparse.point_to_cell(p, level).unwrap(), c);
            assert!((sparse.area(c).unwrap() - full.area(c).unwrap()).abs() < 2e-14);
        }
    }
}

#[test]
fn implicit_faces_are_manifold_and_have_exact_aperture_counts() {
    for (aperture, ratio) in [
        (Aperture::Three, 3u64),
        (Aperture::Four, 4),
        (Aperture::Seven, 7),
    ] {
        let grid = HexA3::with_aperture(icosahedron(), aperture).unwrap();
        for level in 0..=4 {
            let face_count = 20 * ratio.pow(level as u32);
            assert_eq!(grid.face_count(level).unwrap(), face_count);
            assert_eq!(grid.cell_count(level).unwrap(), face_count / 2 + 2);
            let mut edges = BTreeMap::<(u64, u64), Vec<(u64, usize)>>::new();
            for face in 0..face_count {
                let vertices = grid.face_vertices(level, face).unwrap();
                for axis in 0..3 {
                    let (x, y) = (vertices[(axis + 1) % 3], vertices[(axis + 2) % 3]);
                    edges
                        .entry((x.min(y), x.max(y)))
                        .or_default()
                        .push((face, axis));
                    let (neighbor, back) = grid.face_neighbor(level, face, axis).unwrap();
                    assert_eq!(
                        grid.face_neighbor(level, neighbor, back).unwrap(),
                        (face, axis)
                    );
                }
            }
            assert!(edges.values().all(|e| e.len() == 2));
            for e in edges.values() {
                assert_eq!(grid.face_neighbor(level, e[0].0, e[0].1).unwrap(), e[1]);
            }
            let mut pentagons = 0;
            for vertex in 0..grid.cell_count(level).unwrap() {
                let cell = HexCell {
                    resolution: level,
                    vertex,
                };
                let neighbors = grid.neighbors(cell).unwrap();
                match neighbors.len() {
                    5 => pentagons += 1,
                    6 => {}
                    n => panic!("{aperture:?} level {level} vertex {vertex} degree {n}"),
                }
                assert_eq!(
                    neighbors.iter().copied().collect::<BTreeSet<_>>().len(),
                    neighbors.len()
                );
                if level > 0 {
                    let parents = grid.parents(cell).unwrap();
                    for p in parents {
                        assert!(grid.children(p).unwrap().contains(&cell));
                    }
                }
            }
            assert_eq!(pentagons, 12);
        }
    }
}

#[test]
fn sparse_metric_geometry_matches_globally_validated_levels() {
    for aperture in [Aperture::Four, Aperture::Seven] {
        let grid = HexA3::with_aperture(icosahedron(), aperture).unwrap();
        for level in 0..=3 {
            let full = grid.materialize(level, 10_000).unwrap();
            let mut sparse = HexQuery::new(&grid, 20_000);
            for vertex in (0..grid.cell_count(level).unwrap()).step_by(11) {
                let cell = HexCell {
                    resolution: level,
                    vertex,
                };
                let center = sparse.center(cell).unwrap();
                assert!((center - full.center(cell).unwrap()).length() < 2e-15);
                assert_eq!(sparse.point_to_cell(center, level).unwrap(), cell);
                let boundary = sparse.boundary(cell).unwrap();
                let expected = full.boundary(cell).unwrap();
                assert_eq!(boundary.len(), expected.len());
                for p in boundary {
                    assert!(expected.iter().any(|q| (p - *q).length() < 1e-12));
                }
                assert!((sparse.area(cell).unwrap() - full.area(cell).unwrap()).abs() < 2e-14);
            }
        }
        for level in [10, 15, 20] {
            let n = grid.cell_count(level).unwrap();
            for vertex in [0, n / 2, n - 1] {
                let cell = HexCell {
                    resolution: level,
                    vertex,
                };
                let mut q = HexQuery::new(&grid, 50_000);
                let center = q.center(cell).unwrap();
                assert_eq!(q.point_to_cell(center, level).unwrap(), cell);
                assert!(q.area(cell).unwrap() > 0.);
            }
        }
    }
}

#[test]
fn optimized_base_supports_each_aperture_and_locates_centers() {
    let base = pentakis_base(4, 1000).unwrap();
    for aperture in [Aperture::Three, Aperture::Four, Aperture::Seven] {
        let grid = HexA3::with_aperture(base.clone(), aperture).unwrap();
        let level = grid.materialize(1, 5000).unwrap();
        let area = (0..grid.cell_count(1).unwrap())
            .map(|vertex| {
                level
                    .area(HexCell {
                        resolution: 1,
                        vertex,
                    })
                    .unwrap()
            })
            .sum::<f64>();
        assert!((area - 4.0 * std::f64::consts::PI).abs() < 1e-12);
        let mut sparse = HexQuery::new(&grid, 10_000);
        let p = Vec3::new(1., 2., 3.).normalize();
        let z = sparse.point_to_cell(p, 1).unwrap();
        let center = sparse.center(z).unwrap();
        assert_eq!(sparse.point_to_cell(center, 1).unwrap(), z);
    }
}

#[test]
fn aperture_seven_has_unique_logical_parent_and_seven_or_six_children() {
    let grid = HexA3::with_aperture(icosahedron(), Aperture::Seven).unwrap();
    for level in 0..=3 {
        for vertex in 0..grid.cell_count(level).unwrap() {
            let cell = HexCell {
                resolution: level,
                vertex,
            };
            let degree = grid.neighbors(cell).unwrap().len();
            assert_eq!(grid.children(cell).unwrap().len(), degree + 1);
            if level > 0 {
                assert_eq!(grid.parents(cell).unwrap().len(), 1);
            }
        }
    }
}

#[test]
fn materialized_and_sparse_lookup_agree_on_either_side_of_an_edge() {
    for aperture in [Aperture::Three, Aperture::Four, Aperture::Seven] {
        let grid = HexA3::with_aperture(icosahedron(), aperture).unwrap();
        let full = grid.materialize(2, 10000).unwrap();
        let c = HexCell {
            resolution: 2,
            vertex: grid.cell_count(2).unwrap() - 1,
        };
        let n = grid
            .neighbors(c)
            .unwrap()
            .into_iter()
            .find(|n| n.vertex < c.vertex)
            .unwrap();
        let (a, b) = (full.center(c).unwrap(), full.center(n).unwrap());
        for (weight, expected) in [(0.50000000000001, c), (0.49999999999999, n)] {
            let p = (weight * a + (1.0 - weight) * b).normalize();
            let mut sparse = HexQuery::new(&grid, 20_000);
            assert_eq!(sparse.point_to_cell(p, 2).unwrap(), expected);
            assert_eq!(full.point_to_cell(p).unwrap(), expected);
        }
    }
}

#[test]
fn fine_level_shared_midpoint_has_deterministic_lowest_id() {
    let grid = HexA3::with_aperture(icosahedron(), Aperture::Four).unwrap();
    let high = HexCell {
        resolution: 20,
        vertex: 9223259745662,
    };
    let low = HexCell {
        resolution: 20,
        vertex: 9223259745654,
    };
    assert!(grid.neighbors(high).unwrap().contains(&low));
    let mut query = HexQuery::new(&grid, 100_000);
    let a = query.center(high).unwrap();
    let b = query.center(low).unwrap();
    let midpoint = (a + b).normalize();
    assert_eq!(query.point_to_cell(midpoint, 20).unwrap(), low);
}
