use catalan_dggs::{
    hex_a3::{Aperture, HexA3, HexCell},
    native::{Family, NativeGrid},
    polyhedra::icosahedron,
};
use std::process::Command;

#[test]
fn composed_apertures_preserve_geometry_and_hierarchy() {
    for (base, ratio) in [
        (Aperture::Three, 9u64),
        (Aperture::Four, 16),
        (Aperture::Seven, 49),
        (Aperture::Thirteen, 169),
    ] {
        let family = Family::HexPower {
            aperture: base,
            steps: 2,
        };
        let grid = NativeGrid::icosahedral(family).unwrap();
        let reference = HexA3::with_aperture(icosahedron(), base).unwrap();
        assert_eq!(grid.refinement_ratio(), ratio);
        assert_eq!(grid.count_zones(1).unwrap(), 10 * ratio as u128 + 2);
        for rank in 0..grid.count_zones(1).unwrap() {
            let zone = grid.zone_at_rank(1, rank).unwrap();
            let old = HexCell {
                resolution: 2,
                vertex: rank as u64,
            };
            let reference_neighbors = reference
                .neighbors(old)
                .unwrap()
                .into_iter()
                .map(|v| v.vertex)
                .collect::<Vec<_>>();
            let actual_neighbors = grid
                .neighbors(zone)
                .unwrap()
                .into_iter()
                .map(|z| grid.zone_rank(z).unwrap() as u64)
                .collect::<Vec<_>>();
            assert_eq!(actual_neighbors, reference_neighbors);
            assert_eq!(grid.parse_id(&grid.text_id(zone).unwrap()).unwrap(), zone);
            for parent in grid.parents(zone).unwrap() {
                assert!(grid.children(parent).unwrap().contains(&zone));
            }
            if rank % 13 == 0 {
                let center = grid.center(zone).unwrap();
                assert_eq!(grid.query().point_to_zone(center, 1).unwrap(), zone);
            }
        }
        let root = grid.zone_at_rank(0, 0).unwrap();
        let subs = grid.subzones(root, 1).unwrap();
        for (i, &z) in subs.iter().enumerate().step_by(5) {
            assert_eq!(grid.subzone_index(root, z).unwrap(), Some(i as u128));
        }
    }
}

#[test]
fn cli_recognizes_composite_apertures_and_rejects_unimplemented_values() {
    for (aperture, count) in [(9, 92), (16, 162), (49, 492), (169, 1692)] {
        let out = Command::new(env!("CARGO_BIN_EXE_mbd"))
            .args([
                "--family",
                "hex",
                "--base",
                "icosahedron",
                "--hex-geometry",
                "interpolating",
                "--aperture",
                &aperture.to_string(),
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
        let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(doc["count"], count.to_string());
    }
    let out = Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args(["--family", "hex", "--aperture", "19", "info"])
        .output()
        .unwrap();
    assert!(!out.status.success());
}
