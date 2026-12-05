use catalan_dggs::{
    geographic::{Crs, Surface},
    hex_a3::Aperture,
    native::{Family, Limits, NativeGrid},
    polyhedra::icosahedron,
};

fn families() -> [Family; 6] {
    [
        Family::Triangle,
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
        Family::HexPower {
            aperture: Aperture::Three,
            steps: 2,
        },
    ]
}

#[test]
fn ordinals_are_bijective_across_level_boundaries_and_full_native_domain() {
    for family in families() {
        let grid = NativeGrid::icosahedral(family).unwrap();
        let mut offset = 0;
        for level in 0..=grid.max_level() {
            let count = grid.count_zones(level).unwrap();
            let ranks: Vec<_> = if level <= 2 {
                (0..count).collect()
            } else {
                vec![0, count / 3, count - 1]
            };
            for rank in ranks {
                let z = grid.zone_at_rank(level, rank).unwrap();
                assert_eq!(grid.numeric_id(z).unwrap(), offset + rank);
                assert_eq!(grid.zone_from_numeric_id(offset + rank).unwrap(), z);
                if offset + rank <= u64::MAX as u128 {
                    assert_eq!(grid.numeric_id_u64(z).unwrap() as u128, offset + rank);
                    assert_eq!(
                        grid.zone_from_numeric_id_u64((offset + rank) as u64)
                            .unwrap(),
                        z
                    );
                } else {
                    assert!(grid.numeric_id_u64(z).is_err());
                }
            }
            offset += count;
        }
        assert!(grid.zone_from_numeric_id(offset).is_err());
        assert!(grid.zone_from_numeric_id(u128::MAX).is_err());
        let maximum = (0..=grid.max_level())
            .filter(|&l| {
                let n: u128 = (0..=l).map(|k| grid.count_zones(k).unwrap()).sum();
                n - 1 <= u64::MAX as u128
            })
            .max();
        assert_eq!(grid.max_u64_level(), maximum);
    }
    let g = NativeGrid::icosahedral(Family::Triangle).unwrap();
    assert_eq!(g.max_u64_level(), Some(29));
    assert!(g.numeric_id_u64(g.zone_at_rank(30, 0).unwrap()).is_ok());
    assert_eq!(g.zone_from_numeric_id_u64(u64::MAX).unwrap().level(), 30);
    let other = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    assert!(g.numeric_id(other.zone_at_rank(0, 0).unwrap()).is_err());
}

#[test]
fn typed_neighbors_are_reciprocal_and_geometry_free() {
    for family in families() {
        let g = NativeGrid::new(
            icosahedron(),
            family,
            Surface::Sphere { radius: 1.0 },
            Limits {
                max_zones: 1,
                max_visits: 1,
                max_sites: 1,
            },
        )
        .unwrap();
        for level in [0, 1, g.max_level()] {
            let n = g.count_zones(level).unwrap();
            let ranks: Vec<_> = if level <= 1 {
                (0..n).collect()
            } else {
                vec![0, n / 3, n - 1]
            };
            for rank in ranks {
                let z = g.zone_at_rank(level, rank).unwrap();
                let ns = g.neighbors(z).unwrap();
                let relations = g.neighbor_relations(z).unwrap();
                assert_eq!(relations.len(), ns.len());
                for (slot, r) in relations.iter().enumerate() {
                    assert_eq!(r.zone, ns[slot]);
                    assert_eq!(r.slot, slot);
                    let back = g.neighbor_relations(r.zone).unwrap()[r.reverse_slot];
                    assert_eq!(back.zone, z);
                    assert_eq!(back.reverse_slot, slot);
                }
            }
        }
    }
}

#[test]
fn crs_extents_preserve_axis_order_wrapping_and_boundary_coverage() {
    let mut wrapped = 0;
    for family in [Family::Triangle, Family::Hexagon] {
        let g = NativeGrid::icosahedral(family).unwrap();
        for rank in 0..g.count_zones(1).unwrap() {
            let z = g.zone_at_rank(1, rank).unwrap();
            let e = g.extent(z).unwrap();
            assert_eq!(g.extent_approximate(z).unwrap(), e);
            let xy = g.extent_crs(z, Crs::Crs84).unwrap();
            let yx = g.extent_crs(z, Crs::Epsg4326).unwrap();
            assert_eq!(xy.crs, Crs::Crs84);
            assert_eq!(xy.lower, [e.west, e.south]);
            assert_eq!(xy.upper, [e.east, e.north]);
            assert_eq!(yx.lower, [e.south, e.west]);
            assert_eq!(yx.upper, [e.north, e.east]);
            assert_eq!(xy.wraps_antimeridian, e.west > e.east);
            assert_eq!(xy.wraps_antimeridian, yx.wraps_antimeridian);
            wrapped += usize::from(xy.wraps_antimeridian);
            for p in g.refined_vertices_crs(z, Crs::Epsg4326, 24).unwrap() {
                assert!(e.contains(p), "{p:?} {e:?}");
            }
        }
    }
    assert!(wrapped > 0);
}
