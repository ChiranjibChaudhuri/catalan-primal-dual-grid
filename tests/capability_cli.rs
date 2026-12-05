use catalan_dggs::{
    geographic::Surface,
    hex_a3::HexGeometry,
    native::{Family, Limits, NativeGrid},
};
use serde_json::Value;
use std::process::Command;
fn call(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args([
            "--family",
            "hex",
            "--base",
            "paper",
            "--refinements",
            "0",
            "--hex-geometry",
            "intrinsic",
        ])
        .args(args)
        .output()
        .unwrap()
}
fn json(args: &[&str]) -> Value {
    let out = call(args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}
#[test]
fn new_native_commands_have_consistent_metrics_graphs_and_validation() {
    let grid = NativeGrid::paper_with_family(
        Family::Hexagon,
        0,
        Surface::Wgs84Authalic,
        Limits::default(),
        60,
    )
    .unwrap()
    .with_hex_geometry(HexGeometry::Intrinsic)
    .unwrap();
    let origin = grid.zone_at_rank(1, 0).unwrap();
    let neighbor = grid.neighbors(origin).unwrap()[0];
    let a = grid.text_id(origin).unwrap();
    let b = grid.text_id(neighbor).unwrap();
    let metrics = json(&["metrics", &a, "--crs", "OGC:CRS84"]);
    assert!(metrics["perimeter_m"].as_f64().unwrap() > 0.0);
    assert_eq!(metrics["edgeCount"], 5);
    assert_eq!(json(&["distance", &a, &b])["distance"], 1);
    let path = json(&["path", &a, &b]);
    assert_eq!(path["zones"], serde_json::json!([a, b]));
    assert_eq!(json(&["disk", &a, "0"])[0]["zoneId"], a);
    assert_eq!(json(&["ring", &a, "1"]).as_array().unwrap().len(), 5);
    let audit = json(&["validate", "1"]);
    assert_eq!(audit["complete"], true);
    assert_eq!(
        audit["checkedZones"],
        grid.count_zones(1).unwrap().to_string()
    );
    assert_eq!(audit["pentagons"], "12");
    assert_eq!(audit["delaunayChecked"], true);
}
#[test]
fn invalid_and_over_budget_commands_fail_without_successful_json() {
    for args in [
        vec!["validate", "30"],
        vec!["validate"],
        vec!["disk", "bad", "-1"],
        vec!["metrics", "bad"],
        vec!["distance", "bad", "bad"],
        vec!["validate", "0", "--crs", "OGC:CRS84"],
    ] {
        let out = call(&args);
        assert!(!out.status.success(), "{args:?}");
        assert!(out.stdout.is_empty());
        assert!(!out.stderr.is_empty());
    }
}
