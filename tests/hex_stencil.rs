use catalan_dggs::{
    geographic::Surface,
    hex_a3::Aperture,
    native::{Family, Limits, NativeError, NativeGrid},
    polyhedra::icosahedron,
};
use serde_json::Value;
use std::{collections::BTreeSet, fs, process::Command};
fn families() -> Vec<Family> {
    let mut result = vec![
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
    ];
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        result.push(Family::HexPower { aperture, steps: 2 });
    }
    result
}

#[test]
fn whole_level_stencils_match_integer_neighbor_order_and_twelve_pentagons() {
    for family in families() {
        let g = NativeGrid::icosahedral(family).unwrap();
        for level in 0..=1 {
            let s = g.hex_stencil(level, None).unwrap();
            let n = g.count_zones(level).unwrap() as usize;
            assert_eq!(s.level, level);
            assert_eq!(s.input_ranks, (0..n as u128).collect::<Vec<_>>());
            assert_eq!(s.output_ranks, s.input_ranks);
            assert_eq!(s.indices.len(), n);
            assert_eq!(s.degrees.iter().filter(|&&d| d == 5).count(), 12);
            for (i, row) in s.indices.iter().enumerate() {
                let z = g.zone_at_rank(level, i as u128).unwrap();
                let neighbors = g.neighbors(z).unwrap();
                assert_eq!(row[0] as usize, i);
                assert_eq!(s.degrees[i] as usize, neighbors.len());
                for (slot, neighbor) in neighbors.iter().enumerate() {
                    assert_eq!(
                        s.input_ranks[row[slot + 1] as usize],
                        g.zone_rank(*neighbor).unwrap()
                    );
                }
                if neighbors.len() == 5 {
                    assert_eq!(row[6], row[0]);
                }
            }
        }
    }
}

#[test]
fn patches_have_exact_halos_and_agree_with_whole_level_rows() {
    for family in families() {
        let g = NativeGrid::icosahedral(family).unwrap();
        let full = g.hex_stencil(1, None).unwrap();
        let n = g.count_zones(1).unwrap();
        let selected = [
            g.zone_at_rank(1, n - 1).unwrap(),
            g.zone_at_rank(1, 0).unwrap(),
        ];
        let patch = g.hex_stencil(1, Some(&selected)).unwrap();
        let mut halo = BTreeSet::new();
        for z in selected {
            halo.insert(g.zone_rank(z).unwrap());
            for nb in g.neighbors(z).unwrap() {
                halo.insert(g.zone_rank(nb).unwrap());
            }
        }
        assert_eq!(patch.input_ranks, halo.into_iter().collect::<Vec<_>>());
        assert_eq!(patch.output_ranks, vec![0, n - 1]);
        for (i, &rank) in patch.output_ranks.iter().enumerate() {
            assert_eq!(patch.degrees[i], full.degrees[rank as usize]);
            for k in 0..7 {
                assert_eq!(
                    patch.input_ranks[patch.indices[i][k] as usize],
                    full.input_ranks[full.indices[rank as usize][k] as usize]
                );
            }
        }
    }
}

#[test]
fn max_level_patches_need_no_geometry_or_whole_globe() {
    for family in families() {
        let g = NativeGrid::new(
            icosahedron(),
            family,
            Surface::Sphere { radius: 1.0 },
            Limits {
                max_zones: 14,
                max_visits: 14,
                max_sites: 1,
            },
        )
        .unwrap();
        let level = g.max_level();
        let n = g.count_zones(level).unwrap();
        let outputs = [
            g.zone_at_rank(level, 0).unwrap(),
            g.zone_at_rank(level, n - 1).unwrap(),
        ];
        let s = g.hex_stencil(level, Some(&outputs)).unwrap();
        assert_eq!(s.output_ranks, vec![0, n - 1]);
        assert!(s.input_ranks.len() <= 14);
        assert!(g.hex_stencil(level, None).is_err());
    }
}

#[test]
fn stencil_rejects_invalid_families_selection_and_preflights_budgets() {
    let triangle = NativeGrid::icosahedral(Family::Triangle).unwrap();
    assert!(triangle.hex_stencil(0, None).is_err());
    let g = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    let z = g.zone_at_rank(0, 0).unwrap();
    assert!(g.hex_stencil(0, Some(&[])).is_err());
    assert!(g.hex_stencil(0, Some(&[z, z])).is_err());
    assert!(g.hex_stencil(1, Some(&[z])).is_err());
    assert!(g.hex_stencil(31, None).is_err());
    for limits in [
        Limits {
            max_zones: 5,
            max_visits: 100,
            max_sites: 1,
        },
        Limits {
            max_zones: 6,
            max_visits: 6,
            max_sites: 1,
        },
    ] {
        let limited = NativeGrid::new(
            icosahedron(),
            Family::Hexagon,
            Surface::Wgs84Authalic,
            limits,
        )
        .unwrap();
        assert!(matches!(
            limited.hex_stencil(0, Some(&[z])),
            Err(NativeError::ResourceLimit)
        ));
    }
    let wide = NativeGrid::new(
        icosahedron(),
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits {
            max_zones: usize::MAX,
            max_visits: usize::MAX,
            max_sites: 1,
        },
    )
    .unwrap();
    assert!(matches!(
        wide.hex_stencil(wide.max_level(), None),
        Err(NativeError::ResourceLimit)
    ));
}

#[test]
fn cli_exports_checked_stencils_and_preserves_output_on_error() {
    let call = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_mbd"))
            .args([
                "--family",
                "hex",
                "--aperture",
                "3",
                "--base",
                "icosahedron",
                "--hex-geometry",
                "interpolating",
            ])
            .args(args)
            .output()
            .unwrap()
    };
    let r = call(&["stencil", "1"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let doc: Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(doc["schema"], "catalan-hex-stencil-v1");
    assert_eq!(doc["indices"].as_array().unwrap().len(), 32);
    assert!(doc["inputRanks"][0].is_string());
    let dir = std::env::temp_dir().join(format!(
        "catalan-stencil-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let selection = dir.join("zones.json");
    let output = dir.join("output.json");
    let g = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    let id = g.text_id(g.zone_at_rank(1, 0).unwrap()).unwrap();
    fs::write(&selection, serde_json::to_vec(&vec![id]).unwrap()).unwrap();
    let r = call(&[
        "stencil",
        "1",
        "--zones",
        selection.to_str().unwrap(),
        "-o",
        output.to_str().unwrap(),
    ]);
    assert!(r.status.success());
    let before = fs::read(&output).unwrap();
    let patch: Value = serde_json::from_slice(&before).unwrap();
    assert_eq!(patch["indices"].as_array().unwrap().len(), 1);
    let r = call(&[
        "stencil",
        "0",
        "--zones",
        selection.to_str().unwrap(),
        "-o",
        output.to_str().unwrap(),
    ]);
    assert!(!r.status.success());
    assert!(r.stdout.is_empty());
    assert_eq!(fs::read(&output).unwrap(), before);
    fs::remove_dir_all(dir).unwrap();
}
