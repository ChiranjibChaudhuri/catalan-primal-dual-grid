use catalan_dggs::{
    geographic::Surface,
    native::{Family, Limits, NativeError, NativeGrid},
    polyhedra::icosahedron,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn grid(max_visits: usize) -> NativeGrid {
    NativeGrid::new(
        icosahedron(),
        Family::Triangle,
        Surface::Wgs84Authalic,
        Limits {
            max_zones: 4,
            max_visits,
            max_sites: 100,
        },
    )
    .unwrap()
}

fn values(properties: usize) -> BTreeMap<String, Vec<Value>> {
    (0..properties)
        .map(|i| (format!("field{i}"), vec![json!(i); 4]))
        .collect()
}

#[test]
fn scalar_encoder_budgets_all_property_values() {
    let g = grid(8);
    let parent = g.zone_at_rank(0, 0).unwrap();
    assert!(g.encode_dggs_json(parent, 1, &values(2)).is_ok());
    assert!(matches!(
        g.encode_dggs_json(parent, 1, &values(3)),
        Err(NativeError::ResourceLimit)
    ));
}

#[test]
fn scalar_decoder_budgets_all_selected_property_values() {
    let source = grid(12);
    let parent = source.zone_at_rank(0, 0).unwrap();
    let document = source.encode_dggs_json(parent, 1, &values(3)).unwrap();
    let bounded = grid(8);
    assert!(matches!(
        bounded.decode_dggs_json(&document, None, 1, true),
        Err(NativeError::ResourceLimit)
    ));
    assert!(matches!(
        bounded.decode_dggs_json_slice(&document, None, &BTreeMap::new(), 1, true),
        Err(NativeError::ResourceLimit)
    ));
}

#[test]
fn scalar_decoder_preserves_values_at_the_budget_boundary() {
    let g = grid(8);
    let parent = g.zone_at_rank(0, 0).unwrap();
    let mut document = g.encode_dggs_json(parent, 1, &values(2)).unwrap();
    // Unselected depths do not contribute to the selected payload's budget.
    document["depths"] = json!([0, 1]);
    document["values"]["field0"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "depth": 0, "shape": {"count": 1, "subZones": 1}, "data": [42]
        }));
    let output = g.decode_dggs_json(&document, Some(1), 1, true).unwrap();
    let features = output["features"].as_array().unwrap();
    assert_eq!(features.len(), 4);
    for feature in features {
        assert_eq!(feature["properties"], json!({"field0": 0, "field1": 1}));
    }
}
