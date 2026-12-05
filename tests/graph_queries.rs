use catalan_dggs::{
    geographic::Surface,
    hex_a3::Aperture,
    native::{Family, Limits, NativeError, NativeGrid},
    polyhedra::icosahedron,
};

#[test]
fn graph_queries_match_independent_all_pairs_shortest_paths() {
    for family in [
        Family::Triangle,
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
        Family::HexPower {
            aperture: Aperture::Three,
            steps: 2,
        },
    ] {
        let grid = NativeGrid::icosahedral(family).unwrap();
        let n = grid.count_zones(1).unwrap() as usize;
        let zones: Vec<_> = (0..n)
            .map(|r| grid.zone_at_rank(1, r as u128).unwrap())
            .collect();
        let mut d = vec![vec![10000u32; n]; n];
        for i in 0..n {
            d[i][i] = 0;
            for other in grid.neighbors(zones[i]).unwrap() {
                d[i][grid.zone_rank(other).unwrap() as usize] = 1;
            }
        }
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    d[i][j] = d[i][j].min(d[i][k] + d[k][j]);
                }
            }
        }
        for start in [0, n / 2, n - 1] {
            for radius in 0..=3 {
                let disk = grid.grid_disk(zones[start], radius).unwrap();
                let mut expected: Vec<_> = (0..n).filter(|&i| d[start][i] <= radius).collect();
                expected.sort_by_key(|&i| (d[start][i], i));
                assert_eq!(
                    disk.iter()
                        .map(|x| (grid.zone_rank(x.zone).unwrap() as usize, x.distance))
                        .collect::<Vec<_>>(),
                    expected
                        .iter()
                        .map(|&i| (i, d[start][i]))
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    grid.grid_ring(zones[start], radius).unwrap(),
                    (0..n)
                        .filter(|&i| d[start][i] == radius)
                        .map(|i| zones[i])
                        .collect::<Vec<_>>()
                );
            }
            for end in [0, n / 2, n - 1] {
                assert_eq!(
                    grid.grid_distance(zones[start], zones[end]).unwrap(),
                    d[start][end]
                );
                let path = grid.shortest_path(zones[start], zones[end]).unwrap();
                let mut expected = vec![zones[start]];
                let mut at = start;
                while at != end {
                    at = grid
                        .neighbors(zones[at])
                        .unwrap()
                        .into_iter()
                        .map(|z| grid.zone_rank(z).unwrap() as usize)
                        .filter(|&i| d[i][end] + 1 == d[at][end])
                        .min()
                        .unwrap();
                    expected.push(zones[at]);
                }
                assert_eq!(path, expected);
            }
        }
    }
}

#[test]
fn graph_scalar_and_ring_traversal_use_visit_not_collection_budget() {
    let grid = NativeGrid::new(
        icosahedron(),
        Family::Hexagon,
        Surface::Sphere { radius: 1.0 },
        Limits {
            max_zones: 1,
            max_visits: 12,
            max_sites: 1,
        },
    )
    .unwrap();
    let origin = grid.zone_at_rank(0, 0).unwrap();
    let neighbor = grid.neighbors(origin).unwrap()[0];
    assert_eq!(grid.grid_distance(origin, neighbor).unwrap(), 1);
    assert_eq!(grid.grid_ring(origin, 3).unwrap().len(), 1);
    assert!(grid.grid_ring(origin, u32::MAX).unwrap().is_empty());
    assert_eq!(grid.grid_disk(origin, 0).unwrap()[0].zone, origin);
    assert!(matches!(
        grid.grid_disk(origin, 1),
        Err(NativeError::ResourceLimit)
    ));
    assert!(matches!(
        grid.shortest_path(origin, neighbor),
        Err(NativeError::ResourceLimit)
    ));
    let small = NativeGrid::new(
        icosahedron(),
        Family::Hexagon,
        Surface::Sphere { radius: 1.0 },
        Limits {
            max_zones: 1,
            max_visits: 1,
            max_sites: 1,
        },
    )
    .unwrap();
    assert_eq!(small.grid_distance(origin, origin).unwrap(), 0);
    assert!(matches!(
        small.grid_distance(origin, neighbor),
        Err(NativeError::ResourceLimit)
    ));
    assert!(
        grid.grid_distance(origin, grid.zone_at_rank(1, 0).unwrap())
            .is_err()
    );
}
