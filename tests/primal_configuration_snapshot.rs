use catalan_dggs::{
    geographic::Surface,
    hex_a3::HexA3,
    native::{Family, Limits, NativeError, NativeGrid},
    polyhedra::icosahedron,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn snapshots() -> (NativeGrid, Value) {
    // Original pentakis seed, before the paper recipe reorders and remaps it.
    let seed = HexA3::new(icosahedron())
        .unwrap()
        .materialize(1, 32)
        .unwrap()
        .primal_mesh()
        .clone();
    let legacy = NativeGrid::new(
        seed,
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits::default(),
    )
    .unwrap();
    let mut snapshot = legacy.configuration_snapshot().unwrap();
    // Independently wrap the public legacy identifier, rather than invoking
    // the metric fingerprint helper under test.
    let mut hash = Sha256::new();
    hash.update(b"catalan-dggs/slice-dice-primal/1");
    hash.update(legacy.configuration_id().as_bytes());
    snapshot["configurationId"] = json!(format!("{:x}", hash.finalize()));
    snapshot["hexGeometry"] = json!("slice-dice-primal-v1");
    (legacy, snapshot)
}

#[test]
fn primal_snapshot_replays_exact_bits_and_metric_scoped_ids() {
    let (legacy, snapshot) = snapshots();
    let replay = NativeGrid::from_configuration_snapshot(&snapshot, Limits::default(), 60).unwrap();
    assert_eq!(replay.configuration_snapshot().unwrap(), snapshot);
    assert_eq!(replay.mesh().vertices().len(), 32);
    assert_eq!(replay.mesh().faces().len(), 60);
    assert_ne!(legacy.configuration_id(), replay.configuration_id());
    for rank in [0, 12, 31, 121] {
        let zone = replay.zone_at_rank(1, rank).unwrap();
        let text = replay.text_id(zone).unwrap();
        assert_eq!(replay.parse_id(&text).unwrap(), zone);
        assert!(matches!(
            legacy.parse_id(&text),
            Err(NativeError::InvalidId)
        ));
    }
}

#[test]
fn primal_snapshot_rejects_metric_substitution_and_identity_tampering() {
    let (_, snapshot) = snapshots();
    // Establish the valid policy is accepted before checking rejected changes.
    NativeGrid::from_configuration_snapshot(&snapshot, Limits::default(), 60).unwrap();
    for (field, value) in [
        ("hexGeometry", json!("interpolating-v1")),
        ("hexGeometry", json!("intrinsic-equilateral-gnomonic-v1")),
        ("configurationId", json!("0".repeat(64))),
    ] {
        let mut changed = snapshot.clone();
        changed[field] = value;
        assert!(matches!(
            NativeGrid::from_configuration_snapshot(&changed, Limits::default(), 60),
            Err(NativeError::InvalidId)
        ));
    }
}
