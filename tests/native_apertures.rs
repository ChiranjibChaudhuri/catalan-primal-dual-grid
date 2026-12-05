use catalan_dggs::{
    Vec3,
    analytic_base::pentakis_base,
    geographic::{GeoExtent, Surface},
    hex_a3::{Aperture, HexA3},
    hex_metric::HexQuery,
    native::{Family, Limits, NativeGrid},
};
use std::{collections::BTreeSet, process::Command};

#[test]
fn native_apertures_expose_complete_grid_operations_and_distinct_identity() {
    for (family, ratio, max_parents, max_children) in [
        (Family::Hexagon, 3, 3, 7),
        (Family::Hexagon4, 4, 2, 7),
        (Family::Hexagon7, 7, 1, 7),
        (Family::Hexagon13, 13, 1, 13),
    ] {
        let grid =
            NativeGrid::analytical(family, 2, Surface::Wgs84Authalic, Limits::default(), 1000)
                .unwrap();
        assert_eq!(grid.refinement_ratio(), ratio);
        assert_eq!(grid.max_parents(), max_parents);
        assert_eq!(grid.max_children(), max_children);
        for level in 0..=2 {
            assert_eq!(
                grid.count_zones(level).unwrap(),
                120 * (ratio as u128).pow(level as u32) + 2
            );
            for rank in [
                0,
                grid.count_zones(level).unwrap() / 2,
                grid.count_zones(level).unwrap() - 1,
            ] {
                let zone = grid.zone_at_rank(level, rank).unwrap();
                assert_eq!(grid.zone_rank(zone).unwrap(), rank);
                let id = grid.text_id(zone).unwrap();
                assert_eq!(grid.parse_id(&id).unwrap(), zone);
                assert_eq!(
                    grid.query()
                        .point_to_zone(grid.center(zone).unwrap(), level)
                        .unwrap(),
                    zone
                );
                for p in grid.parents(zone).unwrap() {
                    assert!(grid.children(p).unwrap().contains(&zone));
                }
            }
        }
        let root = grid.zone_at_rank(0, 0).unwrap();
        let subs = grid.subzones(root, 1).unwrap();
        for (i, &z) in subs.iter().enumerate() {
            assert_eq!(grid.subzone_index(root, z).unwrap(), Some(i as u128));
        }
        let compact = grid.compact(&subs, Some(1)).unwrap();
        assert_eq!(
            grid.decompact(&compact.zones, 1)
                .unwrap()
                .into_iter()
                .collect::<BTreeSet<_>>(),
            subs.into_iter().collect()
        );
        assert!(
            !grid
                .list_zones(1, Some(GeoExtent::new(-3., -3., 3., 3.).unwrap()))
                .unwrap()
                .is_empty()
        );
        for other in [
            Family::Hexagon,
            Family::Hexagon4,
            Family::Hexagon7,
            Family::Hexagon13,
        ] {
            let other =
                NativeGrid::analytical(other, 2, Surface::Wgs84Authalic, Limits::default(), 1000)
                    .unwrap();
            assert_eq!(
                other.parse_id(&grid.text_id(root).unwrap()).is_ok(),
                other.family() == family
            );
        }
    }
}

#[test]
fn large_base_hex_lookup_does_not_cache_every_base_site() {
    let mesh = pentakis_base(16, 16_000).unwrap();
    assert!(mesh.vertices().len() > 7000);
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let grid = HexA3::with_aperture(mesh.clone(), aperture).unwrap();
        let mut q = HexQuery::new(&grid, 100);
        let z = q
            .point_to_cell(Vec3::new(1., 2., 3.).normalize(), 0)
            .unwrap();
        assert!(q.evaluated_sites() < 100);
        assert!(q.boundary(z).unwrap().len() >= 5);
    }
}

#[test]
fn cli_can_select_analytical_base_and_aperture() {
    for ratio in [3, 4, 7, 13] {
        let out = Command::new(env!("CARGO_BIN_EXE_mbd"))
            .args([
                "--family",
                "hex",
                "--base",
                "analytic",
                "--frequency",
                "2",
                "--aperture",
                &ratio.to_string(),
                "info",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let info: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(info["refinementRatio"], ratio);
        let out = Command::new(env!("CARGO_BIN_EXE_mbd"))
            .args([
                "--family",
                "hex",
                "--base",
                "analytic",
                "--frequency",
                "2",
                "--aperture",
                &ratio.to_string(),
                "level",
                "1",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let info: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(info["count"], (120 * ratio + 2).to_string());
    }
}
