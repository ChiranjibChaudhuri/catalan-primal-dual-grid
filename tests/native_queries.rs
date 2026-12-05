use catalan_dggs::{
    geographic::{GeoExtent, Surface},
    hex_a3::HexCell,
    native::{Family, Limits, NativeGrid, Zone},
    polyhedra::icosahedron,
};
use std::collections::BTreeSet;

#[test]
fn regional_flood_matches_exhaustive_polygon_tests() {
    for family in [Family::Triangle, Family::Hexagon] {
        let grid = NativeGrid::icosahedral(family).unwrap();
        for level in 0..=2 {
            for bbox in [
                GeoExtent::new(-15., -20., 25., 30.).unwrap(),
                GeoExtent::new(-10., 175., 20., -175.).unwrap(),
                GeoExtent::new(85., -180., 90., 180.).unwrap(),
                GeoExtent::new(-70., -160., 70., 160.).unwrap(),
            ] {
                let expected = (0..grid.count_zones(level).unwrap())
                    .map(|i| grid.zone_at_rank(level, i).unwrap())
                    .filter(|&z| {
                        bbox.intersects_polygon(&grid.polygon(z).unwrap(), grid.surface())
                            .unwrap()
                    })
                    .collect::<BTreeSet<_>>();
                assert_eq!(
                    grid.list_zones(level, Some(bbox))
                        .unwrap()
                        .into_iter()
                        .collect::<BTreeSet<_>>(),
                    expected,
                    "{family:?} {level} {bbox:?}"
                );
            }
        }
    }
}

#[test]
fn geometric_hex_subzones_are_not_graph_containment() {
    let grid = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    let junction = Zone::Hexagon(HexCell {
        resolution: 1,
        vertex: 12,
    });
    for p in grid.parents(junction).unwrap() {
        assert!(grid.is_ancestor_of(p, junction, None).unwrap());
        assert!(grid.zones_overlap(p, junction).unwrap());
        assert!(!grid.contains_zone(p, junction).unwrap());
    }
    for rank in 0..12 {
        let parent = grid.zone_at_rank(0, rank).unwrap();
        let polygon = grid.polygon(parent).unwrap();
        for depth in 0..=3 {
            let expected = if depth == 0 {
                vec![parent]
            } else {
                (0..grid.count_zones(depth).unwrap())
                    .map(|i| grid.zone_at_rank(depth, i).unwrap())
                    .filter(|&z| polygon.overlaps(&grid.polygon(z).unwrap()))
                    .collect::<Vec<_>>()
            };
            let got = grid.subzones(parent, depth).unwrap();
            assert_eq!(got, expected, "rank={rank},depth={depth}");
            assert_eq!(
                grid.count_subzones(parent, depth).unwrap(),
                got.len() as u128
            );
            for (i, &z) in got.iter().enumerate().step_by(7) {
                assert_eq!(grid.subzone_at_index(parent, depth, i as u128).unwrap(), z);
                assert_eq!(grid.subzone_index(parent, z).unwrap(), Some(i as u128));
            }
        }
    }
}

#[test]
fn triangular_subzone_random_access_is_exact_at_depth_thirty() {
    let grid = NativeGrid::icosahedral(Family::Triangle).unwrap();
    let parent = grid.zone_at_rank(0, 0).unwrap();
    let count = grid.count_subzones(parent, 30).unwrap();
    assert_eq!(count, 1u128 << 60);
    for index in [0, 1, 123456789, count / 2, count - 1] {
        let z = grid.subzone_at_index(parent, 30, index).unwrap();
        assert_eq!(grid.subzone_index(parent, z).unwrap(), Some(index));
        assert!(grid.is_ancestor_of(parent, z, None).unwrap());
        assert!(!grid.is_ancestor_of(parent, z, Some(29)).unwrap());
    }
    assert!(grid.subzones(parent, 30).is_err());
    assert!(grid.subzone_at_index(parent, 30, count).is_err());
}

#[test]
fn compaction_preserves_declared_expansion_set_for_both_families() {
    for family in [Family::Triangle, Family::Hexagon] {
        let grid = NativeGrid::icosahedral(family).unwrap();
        let root = grid.zone_at_rank(0, 0).unwrap();
        let mut original = grid.subzones(root, 3).unwrap();
        original.push(original[0]);
        let compact = grid.compact(&original, Some(3)).unwrap();
        let expected = original.into_iter().collect::<BTreeSet<_>>();
        assert!(compact.zones.len() < expected.len());
        assert_eq!(
            grid.decompact(&compact.zones, compact.expansion_level)
                .unwrap()
                .into_iter()
                .collect::<BTreeSet<_>>(),
            expected
        );
        let again = grid.compact(&compact.zones, Some(3)).unwrap();
        assert_eq!(again.zones, compact.zones);
        // A missing interior member must prevent replacement by a coarse
        // zone that would silently reintroduce it during expansion.
        let mut with_hole = expected.iter().copied().collect::<Vec<_>>();
        with_hole.remove(with_hole.len() / 2);
        let partial = grid.compact(&with_hole, Some(3)).unwrap();
        assert_eq!(
            grid.decompact(&partial.zones, 3)
                .unwrap()
                .into_iter()
                .collect::<BTreeSet<_>>(),
            with_hole.into_iter().collect::<BTreeSet<_>>()
        );
    }
}

#[test]
fn query_limits_reject_large_results_without_partial_success() {
    let grid = NativeGrid::new(
        icosahedron(),
        Family::Hexagon,
        Surface::Wgs84Authalic,
        Limits {
            max_zones: 2,
            max_visits: 20,
            max_sites: 1000,
        },
    )
    .unwrap();
    assert!(grid.list_zones(0, None).is_err());
    assert!(grid.subzones(grid.zone_at_rank(0, 0).unwrap(), 2).is_err());
}
