use catalan_dggs::{
    geographic::Crs,
    native::{Family, NativeGrid},
};
use serde_json::{Value, json};
use std::{fs, process::Command};
fn run(args: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args(["--base", "icosahedron"])
        .args(if args.windows(2).any(|a| a == ["--family", "hex"]) {
            &["--aperture", "3", "--hex-geometry", "interpolating"][..]
        } else {
            &[][..]
        })
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}
#[test]
fn cli_workflows_use_native_ids_and_parseable_json() {
    for (name, family) in [("triangle", Family::Triangle), ("hex", Family::Hexagon)] {
        let g = NativeGrid::icosahedral(family).unwrap();
        let root = g.zone_at_rank(0, 0).unwrap();
        let id = g.text_id(root).unwrap();
        let child = g.subzone_at_index(root, 1, 0).unwrap();
        let cid = g.text_id(child).unwrap();
        assert_eq!(run(&["--family", name, "info"])["maxLevel"], 30);
        assert_eq!(run(&["--family", name, "info", &id])["zoneId"], id);
        let z = run(&["--family", name, "zone", "45,10", "4"]);
        assert_eq!(
            z["zoneId"],
            g.text_id(g.zone_from_crs(4, Crs::Epsg4326, [45., 10.]).unwrap())
                .unwrap()
        );
        assert_eq!(
            run(&["--family", name, "level", "2"])["count"],
            g.count_zones(2).unwrap().to_string()
        );
        assert_eq!(
            run(&["--family", name, "list", "0"])
                .as_array()
                .unwrap()
                .len(),
            g.count_zones(0).unwrap() as usize
        );
        assert_eq!(
            run(&["--family", name, "grid", "0"])["features"]
                .as_array()
                .unwrap()
                .len(),
            g.count_zones(0).unwrap() as usize
        );
        assert_eq!(run(&["--family", name, "geom", &id])["type"], "Feature");
        assert_eq!(run(&["--family", name, "rel", &id, &cid])["ancestor"], true);
        assert_eq!(
            run(&["--family", name, "sub", &id, "0", "--depth", "1"]),
            cid
        );
        assert_eq!(run(&["--family", name, "index", &id, &cid])["index"], "0");
        assert!(run(&["--family", name, "sub", &id, "--depth", "1", "--centroids"]).is_array());
    }
}
#[test]
fn geojson_closes_and_splits_seam_and_polar_rings() {
    for family in [Family::Triangle, Family::Hexagon] {
        let g = NativeGrid::icosahedral(family).unwrap();
        for level in 0..=1 {
            let zones = g.list_zones(level, None).unwrap();
            let out = g.geojson_collection(&zones, 16, false).unwrap();
            for feature in out["features"].as_array().unwrap() {
                let geometry = &feature["geometry"];
                let polygons = if geometry["type"] == "Polygon" {
                    vec![geometry["coordinates"].clone()]
                } else {
                    geometry["coordinates"].as_array().unwrap().clone()
                };
                assert!(!polygons.is_empty());
                for polygon in polygons {
                    for ring in polygon.as_array().unwrap() {
                        let points = ring.as_array().unwrap();
                        assert!(points.len() >= 4);
                        assert_eq!(points.first(), points.last());
                        for pair in points.windows(2) {
                            let x = pair[0][0].as_f64().unwrap();
                            let y = pair[0][1].as_f64().unwrap();
                            assert!((-180. - 1e-10..=180. + 1e-10).contains(&x));
                            assert!((-90. - 1e-10..=90. + 1e-10).contains(&y));
                            assert!(
                                (x - pair[1][0].as_f64().unwrap()).abs() <= 180. + 1e-10
                                    || (y.abs() == 90.0 && y == pair[1][1].as_f64().unwrap())
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn polar_caps_have_no_artificial_internal_meridian() {
    use catalan_dggs::geographic::Surface;
    use catalan_dggs::native::Limits;
    for surface in [Surface::Sphere { radius: 1.0 }, Surface::Wgs84Authalic] {
        let g = NativeGrid::primal_dual(Family::Hexagon4, surface, Limits::default()).unwrap();
        for rank in [104, 109] {
            let zone = g.zone_at_rank(2, rank).unwrap();
            for segments in [1, 3, 16, 31] {
                let feature = g.geojson_feature(zone, segments, false).unwrap();
                // A cap must span the CRS84 strip as one polygon. Splitting at
                // an arbitrary starting vertex creates a shared internal edge.
                assert_eq!(feature["geometry"]["type"], "Polygon");
                let ring = feature["geometry"]["coordinates"][0].as_array().unwrap();
                assert_eq!(ring.first(), ring.last());
                for longitude in [-180.0, 180.0] {
                    assert!(ring.iter().any(|p| p[0].as_f64() == Some(longitude)
                        && p[1].as_f64().unwrap().abs() == 90.0));
                }
            }
        }
    }
}

#[test]
fn polar_boundary_does_not_create_an_extra_longitude_wedge() {
    use catalan_dggs::{geographic::Surface, native::Limits, polyhedra::icosahedron};
    let g = NativeGrid::new(
        icosahedron(),
        Family::Triangle,
        Surface::Sphere { radius: 1. },
        Limits::default(),
    )
    .unwrap();
    let z = g.zone_at_rank(0, 6).unwrap();
    for segments in [1, 3, 16] {
        let feature = g.geojson_feature(z, segments, false).unwrap();
        assert_eq!(feature["geometry"]["type"], "MultiPolygon");
        assert_eq!(
            feature["geometry"]["coordinates"].as_array().unwrap().len(),
            2
        );
        for polygon in feature["geometry"]["coordinates"].as_array().unwrap() {
            assert!(
                polygon[0]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|point| point[1].as_f64().unwrap().abs() == 90.0),
                "missing pole at {segments} segments"
            );
            for point in polygon[0].as_array().unwrap() {
                assert!(point[0].as_f64().unwrap().abs() >= 90.0 - 1e-10);
            }
        }
    }
}
#[test]
fn file_compaction_and_dggs_data_round_trip() {
    let g = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    let root = g.zone_at_rank(0, 0).unwrap();
    let children = g.subzones(root, 2).unwrap();
    let name = format!(
        "mbd-native-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let dir = std::env::temp_dir().join(name);
    fs::create_dir(&dir).unwrap();
    let input = dir.join("zones.json");
    let compacted = dir.join("compact.json");
    let data = dir.join("data.json");
    let ids = children
        .iter()
        .map(|&z| g.text_id(z).unwrap())
        .collect::<Vec<_>>();
    fs::write(&input, serde_json::to_vec(&ids).unwrap()).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args([
            "--family",
            "hex",
            "--aperture",
            "3",
            "--base",
            "icosahedron",
            "--hex-geometry",
            "interpolating",
            "compact",
            input.to_str().unwrap(),
            "--level",
            "2",
            "-o",
            compacted.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stdout.is_empty());
    assert_eq!(
        run(&["--family", "hex", "decompact", compacted.to_str().unwrap()]),
        json!(ids)
    );
    let values = (0..children.len())
        .map(|i| json!(i * 7))
        .collect::<Vec<_>>();
    let doc = g
        .encode_dggs_json(
            root,
            2,
            &std::collections::BTreeMap::from([("signal".into(), values)]),
        )
        .unwrap();
    fs::write(&data, serde_json::to_vec(&doc).unwrap()).unwrap();
    let out = run(&[
        "--family",
        "hex",
        "togeo",
        data.to_str().unwrap(),
        "--depth",
        "2",
        "--centroids",
    ]);
    for (i, feature) in out["features"].as_array().unwrap().iter().enumerate() {
        assert_eq!(feature["properties"]["signal"], i * 7);
        assert_eq!(feature["id"], ids[i]);
    }
    let mut bad = doc;
    bad["values"]["signal"][0]["data"] = json!([]);
    assert!(g.decode_dggs_json(&bad, Some(2), 8, false).is_err());
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn cli_rejects_invalid_or_over_budget_requests() {
    for args in [
        vec!["--bogus", "info"],
        vec!["zone", "NaN,0", "3"],
        vec!["list", "30"],
        vec!["--max-zones", "1", "list", "0"],
        vec!["--crs", "nope", "zone", "0,0"],
        vec!["sub", "foreign"],
        vec!["info", "--bbox", "0,0,1,1"],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_mbd"))
            .args(&args)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{args:?}");
        assert!(out.stdout.is_empty());
        assert!(!out.stderr.is_empty());
    }
}

#[test]
fn scalar_data_and_single_feature_limits_are_validated() {
    let g = NativeGrid::icosahedral(Family::Triangle).unwrap();
    let root = g.zone_at_rank(0, 0).unwrap();
    let values = std::collections::BTreeMap::from([("v".into(), vec![json!({"x":1})])]);
    assert!(g.encode_dggs_json(root, 0, &values).is_err());
    let values = std::collections::BTreeMap::from([("v".into(), vec![json!(1)])]);
    let mut doc = g.encode_dggs_json(root, 0, &values).unwrap();
    for shape in [json!("garbage"), json!([1, 2]), json!(null)] {
        doc["values"]["v"][0]["shape"] = shape;
        assert!(g.decode_dggs_json(&doc, Some(0), 8, false).is_err());
    }
    let id = g.text_id(root).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args([
            "--max-zones",
            "1",
            "--family",
            "triangle",
            "--base",
            "icosahedron",
            "--max-visits",
            "1",
            "geom",
            &id,
            "--segments",
            "16",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
}
