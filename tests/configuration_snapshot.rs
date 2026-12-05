use catalan_dggs::{
    geographic::Surface,
    hex_a3::{Aperture, HexGeometry},
    native::{Family, Limits, NativeError, NativeGrid},
    polyhedra::icosahedron,
};
use serde_json::{Value, json};

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/configuration-triangle-k0.json")).unwrap()
}

#[test]
fn recorded_snapshot_replays_exact_bits_and_foreign_ids() {
    let snapshot = fixture();
    let grid = NativeGrid::from_configuration_snapshot(&snapshot, Limits::default(), 60).unwrap();
    assert_eq!(
        grid.configuration_id(),
        "41bbf5f2884e871dcd7e483282d22c9aba500292706a0aae848d927260c4bb56"
    );
    assert_eq!(grid.mesh().vertices()[9].y.to_bits(), 0x3fede4bd6e524e20);
    assert_eq!(grid.mesh().faces()[0], [0, 1, 2]);
    assert_eq!(grid.configuration_snapshot().unwrap(), snapshot);
    let text = "mbd1.41bbf5f2884e871dcd7e483282d22c9aba500292706a0aae848d927260c4bb56.t.2.7";
    assert_eq!(grid.text_id(grid.parse_id(text).unwrap()).unwrap(), text);
}

#[test]
fn procedural_grids_round_trip_within_the_current_runtime() {
    for family in [
        Family::Triangle,
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
        Family::HexPower {
            aperture: Aperture::Three,
            steps: 2,
        },
    ] {
        for surface in [
            Surface::Wgs84Authalic,
            Surface::Sphere {
                radius: f64::from_bits(0x3ff0000000000001),
            },
        ] {
            let grid = NativeGrid::new(icosahedron(), family, surface, Limits::default()).unwrap();
            let grid = if family == Family::Triangle {
                grid
            } else {
                grid.with_hex_geometry(HexGeometry::Intrinsic).unwrap()
            };
            let snapshot = grid.configuration_snapshot().unwrap();
            let replay =
                NativeGrid::from_configuration_snapshot(&snapshot, Limits::default(), 20).unwrap();
            assert_eq!(grid.configuration_id(), replay.configuration_id());
            assert_eq!(grid.family(), replay.family());
            assert_eq!(grid.surface(), replay.surface());
            assert_eq!(grid.hex_geometry(), replay.hex_geometry());
            assert_eq!(grid.mesh().faces(), replay.mesh().faces());
            assert_eq!(
                grid.mesh()
                    .vertices()
                    .iter()
                    .map(|v| v.to_array().map(f64::to_bits))
                    .collect::<Vec<_>>(),
                replay
                    .mesh()
                    .vertices()
                    .iter()
                    .map(|v| v.to_array().map(f64::to_bits))
                    .collect::<Vec<_>>()
            );
            for rank in [0, 1, 7] {
                let zone = grid.zone_at_rank(2, rank).unwrap();
                assert_eq!(replay.parse_id(&grid.text_id(zone).unwrap()).unwrap(), zone);
                assert_eq!(
                    grid.neighbors(zone).unwrap(),
                    replay.neighbors(zone).unwrap()
                );
            }
        }
    }
    for k in [0, 2] {
        let grid =
            NativeGrid::paper(k, Surface::Wgs84Authalic, Limits::default(), 60 << (2 * k)).unwrap();
        let snapshot = grid.configuration_snapshot().unwrap();
        assert_eq!(
            NativeGrid::from_configuration_snapshot(&snapshot, Limits::default(), 960)
                .unwrap()
                .configuration_snapshot()
                .unwrap(),
            snapshot
        );
    }
}

#[test]
fn replay_rejects_versions_domains_geometry_and_noncanonical_bits() {
    for (path, value) in [
        ("/profile", json!("another-grid")),
        ("/version", json!(2)),
        ("/identityScheme", json!("samavati-mbd/native-id/2")),
        ("/configurationId", json!("0".repeat(64))),
        ("/hexGeometry", json!("interpolating-v1")),
        ("/mesh/coordinateEncoding", json!("decimal")),
        ("/mesh/vertices/0/0", json!("NaN")),
        ("/mesh/vertices/0/0", json!("7ff8000000000000")),
        ("/mesh/vertices/0/0", json!("7ff0000000000000")),
        ("/mesh/vertices/0/0", json!("BFE0D2CA0DA1530D")),
        ("/mesh/vertices/0/0", json!("0000000000000000")),
        ("/surface/radiusBits", json!("0000000000000000")),
        ("/mesh/faces/0/0", json!(u64::MAX)),
        ("/mesh/faces/0/0", json!(1.5)),
    ] {
        let mut snapshot = fixture();
        *snapshot.pointer_mut(path).unwrap() = value;
        assert!(
            NativeGrid::from_configuration_snapshot(&snapshot, Limits::default(), 60).is_err(),
            "accepted changed {path}"
        );
    }
    let mut snapshot = fixture();
    snapshot["unexpected"] = json!(true);
    assert!(NativeGrid::from_configuration_snapshot(&snapshot, Limits::default(), 60).is_err());
    let mut snapshot = fixture();
    snapshot["mesh"]["vertices"][0]
        .as_array_mut()
        .unwrap()
        .push(json!("0000000000000000"));
    assert!(NativeGrid::from_configuration_snapshot(&snapshot, Limits::default(), 60).is_err());
    let mut snapshot = fixture();
    snapshot["mesh"]["faces"].as_array_mut().unwrap().swap(0, 1);
    assert!(NativeGrid::from_configuration_snapshot(&snapshot, Limits::default(), 60).is_err());
}

#[test]
fn replay_rejects_hex_geometry_substitution_and_impossible_families() {
    let snapshot: Value =
        serde_json::from_str(include_str!("fixtures/configuration-intrinsic-k0.json")).unwrap();
    for (path, value) in [
        ("/hexGeometry", json!("interpolating-v1")),
        ("/hexGeometry", json!(null)),
        ("/hexGeometry", json!("future-geometry")),
        ("/family/kind", json!("hexagon4")),
    ] {
        let mut changed = snapshot.clone();
        *changed.pointer_mut(path).unwrap() = value;
        assert!(NativeGrid::from_configuration_snapshot(&changed, Limits::default(), 60).is_err());
    }
    for steps in [0, 1, 31] {
        let mut changed = snapshot.clone();
        changed["family"] = json!({"kind":"hex-power","aperture":3,"steps":steps});
        assert!(NativeGrid::from_configuration_snapshot(&changed, Limits::default(), 60).is_err());
    }
}

#[test]
fn snapshot_budgets_are_checked_before_mesh_materialization() {
    let snapshot = fixture();
    for (limits, max_faces) in [
        (Limits::default(), 59),
        (
            Limits {
                max_sites: 31,
                ..Limits::default()
            },
            60,
        ),
        (
            Limits {
                max_zones: 1,
                max_visits: 275,
                ..Limits::default()
            },
            60,
        ),
    ] {
        assert!(matches!(
            NativeGrid::from_configuration_snapshot(&snapshot, limits, max_faces),
            Err(NativeError::ResourceLimit)
        ));
    }
    let limits = Limits {
        max_zones: 1,
        max_visits: 276,
        max_sites: 32,
    };
    let grid = NativeGrid::from_configuration_snapshot(&snapshot, limits, 60).unwrap();
    assert_eq!(grid.configuration_snapshot().unwrap(), snapshot);
    let too_small = NativeGrid::new(
        icosahedron(),
        Family::Hexagon,
        Surface::Wgs84Authalic,
        Limits {
            max_sites: 11,
            ..Limits::default()
        },
    )
    .unwrap();
    assert!(matches!(
        too_small.configuration_snapshot(),
        Err(NativeError::ResourceLimit)
    ));
}
