use catalan_dggs::{
    geographic::Crs,
    native::{DataDimension, Family, NativeGrid},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    process::Command,
};
fn call(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args(["--family", "triangle", "--base", "icosahedron"])
        .args(args)
        .output()
        .unwrap()
}
fn output(args: &[&str]) -> Value {
    let r = call(args);
    assert!(
        r.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    serde_json::from_slice(&r.stdout).unwrap()
}

#[test]
fn discovery_maps_all_58_reference_methods_with_explicit_limits() {
    let g = NativeGrid::icosahedral(Family::Triangle).unwrap();
    let cap = g.capabilities();
    assert_eq!(cap["dggalMethods"].as_array().unwrap().len(), 58);
    let methods = cap["dggalMethods"].as_array().unwrap();
    assert_eq!(
        methods
            .iter()
            .map(|m| m["dggal"].as_str().unwrap())
            .collect::<BTreeSet<_>>()
            .len(),
        58
    );
    assert!(
        methods
            .iter()
            .all(|m| !m["native"].as_str().unwrap().is_empty()
                && m["status"] == "mapped with native semantics")
    );
    assert_eq!(output(&["capabilities"]), cap);
    assert_eq!(cap["formats"]["ubjson"], false);
    assert_eq!(cap["numericIDs"]["maxCompleteU64Level"], 29);
    assert_eq!(cap["ogcConformanceClaimed"], false);
}

#[test]
fn numeric_neighbor_and_extent_commands_match_native_contracts() {
    let g = NativeGrid::icosahedral(Family::Triangle).unwrap();
    let z = g.zone_at_rank(1, 7).unwrap();
    let id = g.text_id(z).unwrap();
    let encoded = output(&["numeric-id", &id]);
    assert_eq!(encoded["ordinal128"], g.numeric_id(z).unwrap().to_string());
    assert_eq!(
        output(&["numeric-id", encoded["ordinal128"].as_str().unwrap()]),
        encoded
    );
    let ns = output(&["neighbors", &id]);
    for (row, r) in ns
        .as_array()
        .unwrap()
        .iter()
        .zip(g.neighbor_relations(z).unwrap())
    {
        assert_eq!(row["zoneId"], g.text_id(r.zone).unwrap());
        assert_eq!(row["slot"], r.slot);
        assert_eq!(row["reverseSlot"], r.reverse_slot);
    }
    let e = output(&["extent", &id, "--crs", "OGC:CRS84"]);
    let expected = g.extent_crs(z, Crs::Crs84).unwrap();
    assert_eq!(e["lower"], json!(expected.lower));
    assert_eq!(e["wrapsAntimeridian"], expected.wraps_antimeridian);
}

#[test]
fn encode_data_and_slice_cli_round_trip_and_reject_ambiguous_slices() {
    let g = NativeGrid::icosahedral(Family::Triangle).unwrap();
    let p = g.zone_at_rank(0, 0).unwrap();
    let id = g.text_id(p).unwrap();
    let unique = format!(
        "catalan-tensor-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let dir = std::env::temp_dir().join(unique);
    fs::create_dir(&dir).unwrap();
    let input = dir.join("input.json");
    let encoded = dir.join("data.json");
    fs::write(&input,serde_json::to_vec(&json!({"dimensions":[{"name":"time","coordinates":[10,20]},{"name":"band","coordinates":[1,2,3]}],"values":{"x":(0..24).collect::<Vec<_>>()}})).unwrap()).unwrap();
    let r = call(&[
        "encode-data",
        &id,
        input.to_str().unwrap(),
        "--depth",
        "1",
        "-o",
        encoded.to_str().unwrap(),
    ]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(r.stdout.is_empty());
    let geo = output(&[
        "togeo",
        encoded.to_str().unwrap(),
        "--slice",
        "band=2,time=1",
        "--centroids",
    ]);
    for i in 0..4 {
        assert_eq!(geo["features"][i]["properties"]["x"], i * 6 + 5);
    }
    let before = fs::read(&encoded).unwrap();
    for bad in [
        "time=0,time=1,band=0",
        "time=0",
        "time=2,band=0",
        "foo=0,time=0,band=0",
        "time=-1,band=0",
        "time:1,band=0",
    ] {
        let r = call(&[
            "togeo",
            encoded.to_str().unwrap(),
            "--slice",
            bad,
            "-o",
            encoded.to_str().unwrap(),
        ]);
        assert!(!r.status.success(), "{bad}");
        assert!(r.stdout.is_empty());
        assert_eq!(fs::read(&encoded).unwrap(), before);
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn new_commands_reject_inapplicable_options_and_invalid_ids() {
    for args in [
        vec!["numeric-id", "01"],
        vec!["numeric-id", &u128::MAX.to_string()],
        vec!["neighbors", "bad"],
        vec!["extent", "bad"],
        vec!["capabilities", "--crs", "EPSG:4326"],
        vec!["encode-data", "bad"],
        vec!["numeric-id", "0", "--depth", "1"],
    ] {
        let r = call(&args);
        assert!(!r.status.success(), "{args:?}");
        assert!(r.stdout.is_empty());
    }
}

#[test]
fn tensor_native_api_is_available_without_cli_or_dggal_runtime() {
    let g = NativeGrid::icosahedral(Family::Triangle).unwrap();
    let p = g.zone_at_rank(0, 0).unwrap();
    let doc = g
        .encode_dggs_json_tensor(
            p,
            0,
            &[DataDimension {
                name: "t".into(),
                coordinates: vec![json!(0)],
            }],
            &BTreeMap::from([("x".into(), vec![json!(7)])]),
        )
        .unwrap();
    assert_eq!(
        g.decode_dggs_json_slice(&doc, None, &BTreeMap::from([("t".into(), 0)]), 1, true)
            .unwrap()["features"][0]["properties"]["x"],
        7
    );
}

#[test]
fn delimiter_dimension_names_round_trip_with_structured_slice_pairs() {
    let g = NativeGrid::icosahedral(Family::Triangle).unwrap();
    let p = g.zone_at_rank(0, 0).unwrap();
    let id = g.text_id(p).unwrap();
    let unique = format!(
        "catalan-axis-names-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let dir = std::env::temp_dir().join(unique);
    fs::create_dir(&dir).unwrap();
    let input = dir.join("input.json");
    let encoded = dir.join("encoded.json");
    fs::write(&input,serde_json::to_vec(&json!({"dimensions":[{"name":"forecast,time","coordinates":[0,1]},{"name":"lead=hours","coordinates":[1,2]}],"values":{"x":[0,1,2,3]}})).unwrap()).unwrap();
    let r = call(&[
        "encode-data",
        &id,
        input.to_str().unwrap(),
        "--depth",
        "0",
        "-o",
        encoded.to_str().unwrap(),
    ]);
    assert!(r.status.success());
    let out = output(&[
        "togeo",
        encoded.to_str().unwrap(),
        "--slice",
        r#"[["forecast,time",1],["lead=hours",1]]"#,
        "--centroids",
    ]);
    assert_eq!(out["features"][0]["properties"]["x"], 3);
    for bad in [
        r#"[["forecast,time",0],["forecast,time",1],["lead=hours",0]]"#,
        r#"[["forecast,time",-1],["lead=hours",0]]"#,
    ] {
        let r = call(&["togeo", encoded.to_str().unwrap(), "--slice", bad]);
        assert!(!r.status.success());
        assert!(r.stdout.is_empty());
    }
    fs::remove_dir_all(dir).unwrap();
}
