use catalan_dggs::{
    geographic::Surface,
    native::{DataDimension, Family, Limits, NativeGrid},
    polyhedra::icosahedron,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn axes() -> Vec<DataDimension> {
    vec![
        DataDimension {
            name: "time".into(),
            coordinates: vec![json!(10), json!(20)],
        },
        DataDimension {
            name: "band".into(),
            coordinates: vec![json!("r"), json!("g"), json!("b")],
        },
    ]
}
fn values(n: usize) -> BTreeMap<String, Vec<Value>> {
    BTreeMap::from([(
        "signal".into(),
        (0..n)
            .flat_map(|z| {
                (0..2).flat_map(move |t| (0..3).map(move |b| json!(100 * z + 10 * t + b)))
            })
            .collect(),
    )])
}
fn selection() -> BTreeMap<String, usize> {
    BTreeMap::from([("time".into(), 1), ("band".into(), 2)])
}
fn fixture() -> (NativeGrid, Value) {
    let g = NativeGrid::icosahedral(Family::Triangle).unwrap();
    let z = g.zone_at_rank(0, 0).unwrap();
    let d = g
        .encode_dggs_json_tensor(z, 1, &axes(), &values(4))
        .unwrap();
    (g, d)
}

#[test]
fn tensor_round_trip_uses_declared_axis_order_and_last_axis_fastest() {
    for family in [
        Family::Triangle,
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
    ] {
        let g = NativeGrid::icosahedral(family).unwrap();
        let parent = g.zone_at_rank(0, 0).unwrap();
        let zones = g.subzones(parent, 1).unwrap();
        let doc = g
            .encode_dggs_json_tensor(parent, 1, &axes(), &values(zones.len()))
            .unwrap();
        assert_eq!(
            doc["values"]["signal"][0]["shape"]["count"],
            zones.len() * 6
        );
        assert!(g.decode_dggs_json(&doc, Some(1), 1, true).is_err());
        for t in 0..2 {
            for b in 0..3 {
                let selected = BTreeMap::from([("time".into(), t), ("band".into(), b)]);
                let geo = g
                    .decode_dggs_json_slice(&doc, None, &selected, 1, true)
                    .unwrap();
                assert_eq!(geo["mbd"]["slice"]["time"]["index"], t);
                for (i, feature) in geo["features"].as_array().unwrap().iter().enumerate() {
                    assert_eq!(feature["id"], g.text_id(zones[i]).unwrap());
                    assert_eq!(feature["properties"]["signal"], 100 * i + 10 * t + b);
                }
            }
        }
    }
}

#[test]
fn null_singleton_and_regular_dimension_metadata_are_preserved() {
    let (g, mut doc) = fixture();
    doc["values"]["signal"][0]["data"][23] = Value::Null;
    let grid = doc["dimensions"][0]["grid"].as_object_mut().unwrap();
    grid.remove("coordinates");
    grid.insert("firstCoordinate".into(), json!("2026-01-01"));
    grid.insert("resolution".into(), json!("P1D"));
    let out = g
        .decode_dggs_json_slice(&doc, Some(1), &selection(), 1, true)
        .unwrap();
    assert_eq!(out["features"][3]["properties"]["signal"], Value::Null);
    assert_eq!(out["mbd"]["slice"]["time"]["grid"]["resolution"], "P1D");
    let p = g.zone_at_rank(0, 0).unwrap();
    let singleton = [DataDimension {
        name: "height".into(),
        coordinates: vec![json!(5)],
    }];
    let d = g
        .encode_dggs_json_tensor(
            p,
            0,
            &singleton,
            &BTreeMap::from([("x".into(), vec![Value::Null])]),
        )
        .unwrap();
    assert!(
        g.decode_dggs_json_slice(&d, None, &BTreeMap::new(), 1, true)
            .is_err()
    );
    assert!(
        g.decode_dggs_json_slice(&d, None, &BTreeMap::from([("height".into(), 0)]), 1, true)
            .is_ok()
    );
    let scalar = g
        .encode_dggs_json(p, 0, &BTreeMap::from([("s".into(), vec![json!(42)])]))
        .unwrap();
    assert_eq!(
        g.decode_dggs_json_slice(&scalar, None, &BTreeMap::new(), 1, true)
            .unwrap()["features"][0]["properties"]["s"],
        42
    );
}

#[test]
fn tensor_shapes_layout_and_axis_selections_are_strictly_validated() {
    let (g, doc) = fixture();
    let mut invalid = Vec::new();
    let mut d = doc.clone();
    d.as_object_mut().unwrap().remove("nativeTensorOrder");
    invalid.push(d);
    for (path, bad) in [
        ("count", json!(23)),
        ("subZones", json!(3)),
        ("dimensions", json!({"band":4,"time":2})),
    ] {
        let mut d = doc.clone();
        d["values"]["signal"][0]["shape"][path] = bad;
        invalid.push(d);
    }
    let mut d = doc.clone();
    d["dimensions"][1]["name"] = json!("time");
    invalid.push(d);
    let mut d = doc.clone();
    d["dimensions"][1]["grid"]["coordinates"] = json!(["r"]);
    invalid.push(d);
    let mut d = doc.clone();
    d["dimensions"][1]["grid"]["cellsCount"] = json!(0);
    invalid.push(d);
    let mut d = doc.clone();
    d["dimensions"][1]["grid"]["resolution"] = json!(1);
    d["dimensions"][1]["grid"]["firstCoordinate"] = json!(0);
    invalid.push(d);
    let mut d = doc.clone();
    d["values"]["signal"][0]["data"][0] = json!([1, 2]);
    invalid.push(d);
    let mut d = doc.clone();
    d["values"]["signal"][0]["data"]
        .as_array_mut()
        .unwrap()
        .pop();
    invalid.push(d);
    for d in invalid {
        assert!(
            g.decode_dggs_json_slice(&d, Some(1), &selection(), 1, true)
                .is_err(),
            "{d}"
        );
    }
    for s in [
        BTreeMap::new(),
        BTreeMap::from([("time".into(), 1)]),
        BTreeMap::from([("time".into(), 2), ("band".into(), 0)]),
        BTreeMap::from([("time".into(), 0), ("band".into(), 0), ("other".into(), 0)]),
    ] {
        assert!(g.decode_dggs_json_slice(&doc, None, &s, 1, true).is_err());
    }
    assert!(
        g.decode_dggs_json_slice(&doc, Some(2), &selection(), 1, true)
            .is_err()
    );
}

#[test]
fn tensor_encoder_rejects_invalid_axes_and_non_scalar_values() {
    let (g, _) = fixture();
    let p = g.zone_at_rank(0, 0).unwrap();
    for ds in [
        vec![DataDimension {
            name: "".into(),
            coordinates: vec![json!(1)],
        }],
        vec![DataDimension {
            name: "x".into(),
            coordinates: vec![],
        }],
        vec![DataDimension {
            name: "x".into(),
            coordinates: vec![json!(true)],
        }],
        vec![axes()[0].clone(), axes()[0].clone()],
    ] {
        assert!(g.encode_dggs_json_tensor(p, 1, &ds, &values(4)).is_err());
    }
    let mut nested = values(4);
    nested.get_mut("signal").unwrap()[0] = json!({"x":1});
    assert!(g.encode_dggs_json_tensor(p, 1, &axes(), &nested).is_err());
}

#[test]
fn tensor_budgets_cover_all_fields_coordinates_and_checked_products() {
    let (g, doc) = fixture();
    let p = g.zone_at_rank(0, 0).unwrap();
    let limited = |visits| {
        NativeGrid::new(
            icosahedron(),
            Family::Triangle,
            Surface::Wgs84Authalic,
            Limits {
                max_zones: 4,
                max_visits: visits,
                max_sites: 1,
            },
        )
        .unwrap()
    };
    assert!(
        limited(28)
            .encode_dggs_json_tensor(p, 1, &axes(), &values(4))
            .is_err()
    );
    assert!(
        limited(29)
            .encode_dggs_json_tensor(p, 1, &axes(), &values(4))
            .is_ok()
    );
    assert!(
        limited(28)
            .decode_dggs_json_slice(&doc, None, &selection(), 1, true)
            .is_err()
    );
    assert!(
        limited(29)
            .decode_dggs_json_slice(&doc, None, &selection(), 1, true)
            .is_ok()
    );
    let mut two = values(4);
    two.insert("other".into(), two["signal"].clone());
    assert!(
        limited(40)
            .encode_dggs_json_tensor(p, 1, &axes(), &two)
            .is_err()
    );
    let mut d = doc.clone();
    d["values"]["other"] = d["values"]["signal"].clone();
    assert!(
        limited(40)
            .decode_dggs_json_slice(&d, None, &selection(), 1, true)
            .is_err()
    );
    let huge = (0..16)
        .map(|i| DataDimension {
            name: format!("x{i}"),
            coordinates: vec![json!(1); 100],
        })
        .collect::<Vec<_>>();
    assert!(
        g.encode_dggs_json_tensor(p, 1, &huge, &BTreeMap::new())
            .is_err()
    );
    let mut hostile = doc;
    hostile["dimensions"][0]["grid"] =
        json!({"cellsCount":u64::MAX,"firstCoordinate":0,"resolution":1});
    assert!(
        g.decode_dggs_json_slice(&hostile, None, &selection(), 1, true)
            .is_err()
    );
}
