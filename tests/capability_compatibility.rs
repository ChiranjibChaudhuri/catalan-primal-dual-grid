use catalan_dggs::native::{Limits, NativeGrid};

#[test]
fn exact_configuration_snapshots_preserve_recorded_grid_fingerprints() {
    // Procedural floating-point recipes can vary across platform math libraries.
    // Replay the ordered historical base bits when consuming recorded IDs.
    let triangle = NativeGrid::from_configuration_snapshot(
        &serde_json::from_str(include_str!("fixtures/configuration-triangle-k0.json")).unwrap(),
        Limits::default(),
        60,
    )
    .unwrap();
    assert_eq!(
        triangle.configuration_id(),
        "41bbf5f2884e871dcd7e483282d22c9aba500292706a0aae848d927260c4bb56"
    );
    let legacy = NativeGrid::from_configuration_snapshot(
        &serde_json::from_str(include_str!("fixtures/configuration-hexagon-k2.json")).unwrap(),
        Limits::default(),
        960,
    )
    .unwrap();
    assert_eq!(
        legacy.configuration_id(),
        "9f7396e63e2b12650a6adc01a220bfd6def14a58a664da950081f20df0a1b75b"
    );
    let intrinsic = NativeGrid::from_configuration_snapshot(
        &serde_json::from_str(include_str!("fixtures/configuration-intrinsic-k0.json")).unwrap(),
        Limits::default(),
        60,
    )
    .unwrap();
    assert_eq!(
        intrinsic.configuration_id(),
        "8ffdaab2d9e0dc1a56e63f39ced906570ea42b60744af448f615f7b2d07cc811"
    );
}
