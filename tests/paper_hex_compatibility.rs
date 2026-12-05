use catalan_dggs::{
    analytic_base::paper_pentakis_base,
    hex_a3::{Aperture, HexA3},
};

#[test]
fn paper_base_supports_validated_voronoi_dual() {
    for k in 0..=4 {
        let mesh = paper_pentakis_base(k, 16_000).unwrap();
        let grid = HexA3::with_aperture(mesh, Aperture::Three).unwrap();
        grid.validate_base_delaunay()
            .unwrap_or_else(|e| panic!("base k={k}: {e}"));
    }
}

#[test]
fn paper_base_hex_first_refinements_are_delaunay_and_have_twelve_pentagons() {
    let base = paper_pentakis_base(4, 16_000).unwrap();
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let grid = HexA3::with_aperture(base.clone(), aperture).unwrap();
        let level = grid
            .materialize(1, 100_000)
            .unwrap_or_else(|e| panic!("{aperture:?}: {e}"));
        let mut pentagons = 0;
        for vertex in 0..grid.cell_count(1).unwrap() {
            let c = catalan_dggs::hex_a3::HexCell {
                resolution: 1,
                vertex,
            };
            match grid.neighbors(c).unwrap().len() {
                5 => pentagons += 1,
                6 => {}
                n => panic!("degree {n}"),
            };
            assert!(level.area(c).unwrap() > 0.);
        }
        assert_eq!(pentagons, 12);
    }
}

#[test]
fn paper_refined_base_hex_second_levels_tile_sphere() {
    let base = paper_pentakis_base(2, 1000).unwrap();
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let grid = HexA3::with_aperture(base.clone(), aperture).unwrap();
        let full = grid.materialize(2, 100_000).unwrap();
        let mut sum = 0.;
        let mut pentagons = 0;
        for vertex in 0..grid.cell_count(2).unwrap() {
            let cell = catalan_dggs::hex_a3::HexCell {
                resolution: 2,
                vertex,
            };
            sum += full.area(cell).unwrap();
            let degree = grid.neighbors(cell).unwrap().len();
            assert!(degree == 5 || degree == 6);
            pentagons += usize::from(degree == 5);
        }
        assert_eq!(pentagons, 12);
        assert!((sum - 4. * std::f64::consts::PI).abs() < 1e-10);
    }
}

#[test]
fn native_and_cli_expose_paper_based_hex_extension() {
    use catalan_dggs::{
        geographic::Surface,
        native::{Family, Limits, NativeGrid},
    };
    use std::process::Command;
    for (family, ratio) in [
        (Family::Hexagon, 3),
        (Family::Hexagon4, 4),
        (Family::Hexagon7, 7),
        (Family::Hexagon13, 13),
    ] {
        let g = NativeGrid::paper_with_family(
            family,
            2,
            Surface::Wgs84Authalic,
            Limits::default(),
            1000,
        )
        .unwrap();
        assert_eq!(g.count_zones(1).unwrap(), 480 * ratio + 2);
        let z = g.zone_at_rank(1, 13).unwrap();
        assert_eq!(g.query().point_to_zone(g.center(z).unwrap(), 1).unwrap(), z);
        assert!(g.area(z).unwrap() > 0.);
        for p in g.parents(z).unwrap() {
            assert!(g.children(p).unwrap().contains(&z));
        }
        let out = Command::new(env!("CARGO_BIN_EXE_mbd"))
            .args([
                "--family",
                "hex",
                "--aperture",
                &ratio.to_string(),
                "--base",
                "paper",
                "--refinements",
                "2",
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
        assert_eq!(doc["count"], (480 * ratio + 2).to_string());
    }
}
