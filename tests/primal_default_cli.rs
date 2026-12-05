use serde_json::Value;
use std::process::{Command, Output};

fn call(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args(args)
        .output()
        .unwrap()
}

fn output(args: &[&str]) -> Value {
    let result = call(args);
    assert!(
        result.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).unwrap()
}

#[test]
fn default_cli_uses_the_unshifted_catalan_primal_dual_levels() {
    let info = output(&["info"]);
    assert_eq!(info["family"], "Hexagon4");
    assert_eq!(info["hexGeometry"], "SliceDice");
    for (level, count) in [("0", "32"), ("1", "122"), ("2", "482"), ("3", "1922")] {
        assert_eq!(output(&["level", level])["count"], count);
    }
    let snapshot = output(&["configuration-snapshot"]);
    assert_eq!(snapshot["hexGeometry"], "slice-dice-primal-v1");
    assert_eq!(snapshot["mesh"]["vertices"].as_array().unwrap().len(), 32);
    assert_eq!(snapshot["mesh"]["faces"].as_array().unwrap().len(), 60);
}

#[test]
fn explicit_catalan_recipe_and_generic_hex_selector_match_default() {
    let default = output(&["configuration-snapshot"]);
    assert_eq!(
        output(&["--family", "hex", "configuration-snapshot"]),
        default
    );
    assert_eq!(
        output(&[
            "--family",
            "hex4",
            "--base",
            "catalan",
            "--hex-geometry",
            "slice-dice",
            "configuration-snapshot",
        ]),
        default
    );
    for (aperture, count) in [
        ("3", "92"),
        ("4", "122"),
        ("7", "212"),
        ("13", "392"),
        ("16", "482"),
    ] {
        assert_eq!(
            output(&["--family", "hex", "--aperture", aperture, "level", "1"])["count"],
            count
        );
        assert_eq!(
            output(&["--aperture", aperture, "level", "1"])["count"],
            count
        );
    }
}

#[test]
fn catalan_base_rejects_hidden_refinement_offsets_and_triangle_mode() {
    for args in [
        vec!["--base", "catalan", "--refinements", "0", "info"],
        vec!["--base", "catalan", "--frequency", "1", "info"],
        vec!["--refinements", "0", "info"],
        vec!["--frequency", "1", "info"],
        vec!["--base", "catalan", "--max-base-faces", "59", "info"],
        vec!["--family", "triangle", "--base", "catalan", "info"],
        vec!["--family", "hex4", "--aperture", "3", "info"],
        vec!["--family", "hex7", "--aperture", "4", "info"],
        vec!["--family", "hex13", "--aperture", "7", "info"],
    ] {
        let result = call(&args);
        assert!(!result.status.success(), "{args:?}");
        assert!(result.stdout.is_empty(), "{args:?}");
        assert!(!result.stderr.is_empty(), "{args:?}");
    }
}

#[test]
fn explicit_triangle_and_legacy_hex_recipes_keep_historical_identity() {
    use catalan_dggs::native::{Family, NativeGrid};
    let triangle = NativeGrid::icosahedral(Family::Triangle).unwrap();
    assert_eq!(
        output(&["--family", "triangle", "level", "0"])["count"],
        "20"
    );
    assert_eq!(
        output(&["--family", "triangle", "configuration-snapshot"])["configurationId"],
        triangle.configuration_id()
    );
    assert_eq!(
        output(&["--base", "icosahedron", "configuration-snapshot"])["configurationId"],
        triangle.configuration_id()
    );
    let legacy_hex = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    assert_eq!(
        output(&[
            "--family",
            "hex",
            "--aperture",
            "3",
            "--base",
            "icosahedron",
            "configuration-snapshot"
        ])["configurationId"],
        legacy_hex.configuration_id()
    );
    assert_eq!(
        output(&[
            "--family",
            "hex",
            "--base",
            "icosahedron",
            "configuration-snapshot"
        ])["configurationId"],
        legacy_hex.configuration_id()
    );
    assert_eq!(
        output(&[
            "--family",
            "hex",
            "--base",
            "paper",
            "--refinements",
            "0",
            "info"
        ])["hexGeometry"],
        "Interpolating"
    );
}

#[test]
fn default_snapshot_replays_its_geometry_and_allows_resource_overrides() {
    let snapshot = output(&["configuration-snapshot"]);
    let path =
        std::env::temp_dir().join(format!("catalan-default-cli-{}.json", std::process::id()));
    std::fs::write(&path, serde_json::to_vec(&snapshot).unwrap()).unwrap();
    let name = path.to_str().unwrap();
    assert_eq!(
        output(&["--snapshot", name, "configuration-snapshot"]),
        snapshot
    );
    assert_eq!(
        output(&["--snapshot", name, "--max-zones", "122", "level", "1"])["count"],
        "122"
    );
    assert_eq!(
        output(&["--snapshot", name, "info"])["hexGeometry"],
        "SliceDice"
    );
    for recipe in ["--family", "--base", "--hex-geometry"] {
        let result = call(&["--snapshot", name, recipe, "hex", "info"]);
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
    }
    std::fs::remove_file(path).unwrap();
}
