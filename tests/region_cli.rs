//! `mbd cover`, `mbd trace` and `mbd buffer` against the library calls.
use catalan_dggs::{
    geographic::{Crs, Surface},
    native::{
        NativeGrid, Zone,
        region::{CoverMode, EdgeKind, RingOrientation, SphericalRegion, path_from_crs},
    },
};
use serde_json::{Value, json};
use std::{collections::BTreeSet, path::PathBuf, process::Command};

fn output(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args(args)
        .output()
        .unwrap()
}

fn run(args: &[&str]) -> Value {
    let out = output(args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn fails(args: &[&str], message: &str) {
    let out = output(args);
    assert_eq!(out.status.code(), Some(2), "{args:?} should exit 2");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.starts_with("mbd: ") && stderr.contains(message),
        "{args:?}: {stderr}"
    );
}

/// Writes `doc` to a fresh file and returns its path.
fn file(name: &str, doc: &Value) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mbd-region-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, serde_json::to_vec(doc).unwrap()).unwrap();
    path
}

fn ids(g: &NativeGrid, zones: &[Zone]) -> Value {
    json!(
        zones
            .iter()
            .map(|&z| g.text_id(z).unwrap())
            .collect::<Vec<_>>()
    )
}

const SQUARE: [[f64; 2]; 5] = [
    [10.0, 0.0],
    [30.0, 0.0],
    [30.0, 20.0],
    [10.0, 20.0],
    [10.0, 0.0],
];
const HOLE: [[f64; 2]; 4] = [[15.0, 5.0], [15.0, 10.0], [20.0, 10.0], [15.0, 5.0]];
const OTHER: [[f64; 2]; 4] = [[-60.0, -10.0], [-50.0, -10.0], [-55.0, 0.0], [-60.0, -10.0]];

/// An exterior ring with its holes.
type Polygon<'a> = (&'a [[f64; 2]], Vec<Vec<[f64; 2]>>);

fn library_cover(
    g: &NativeGrid,
    level: u8,
    polygons: &[Polygon],
    mode: CoverMode,
    edges: EdgeKind,
    orientation: RingOrientation,
) -> Vec<Zone> {
    let mut all = BTreeSet::new();
    for (exterior, holes) in polygons {
        let region = SphericalRegion::from_crs(
            Surface::Wgs84Authalic,
            Crs::Crs84,
            exterior,
            holes,
            edges,
            orientation,
            g.limits().max_visits,
        )
        .unwrap();
        all.extend(g.cover_region(level, &region, mode).unwrap());
    }
    all.into_iter().collect()
}

#[test]
fn cover_command_matches_library() {
    let g = NativeGrid::default_grid().unwrap();
    let polygon = json!({"type": "Polygon", "coordinates": [SQUARE, HOLE]});
    let path = file("polygon.json", &polygon);
    let p = path.to_str().unwrap();
    let holes = vec![HOLE.to_vec()];
    for (mode_name, mode) in [
        ("center", CoverMode::Center),
        ("intersects", CoverMode::Intersects),
        ("within", CoverMode::Within),
    ] {
        for (edge_name, edges) in [
            ("great-circle", EdgeKind::GreatCircle),
            ("lonlat", EdgeKind::LonLat),
        ] {
            for (orientation_name, orientation) in [
                ("smaller", RingOrientation::SmallerSide),
                ("right-hand", RingOrientation::RightHand),
            ] {
                let expected =
                    library_cover(&g, 3, &[(&SQUARE, holes.clone())], mode, edges, orientation);
                assert!(!expected.is_empty() || mode == CoverMode::Within);
                assert_eq!(
                    run(&[
                        "cover",
                        p,
                        "3",
                        "--mode",
                        mode_name,
                        "--edges",
                        edge_name,
                        "--orientation",
                        orientation_name
                    ]),
                    ids(&g, &expected),
                    "{mode_name} {edge_name} {orientation_name}"
                );
            }
        }
    }
    // Defaults: center, great-circle, smaller; `--level` selects the level.
    let expected = library_cover(
        &g,
        4,
        &[(&SQUARE, holes.clone())],
        CoverMode::Center,
        EdgeKind::GreatCircle,
        RingOrientation::SmallerSide,
    );
    assert_eq!(run(&["cover", p, "--level", "4"]), ids(&g, &expected));
    // `--compact` gives the same document as `list --compact`.
    let compact = g.compact(&expected, Some(4)).unwrap().zones;
    assert_eq!(
        run(&["cover", p, "4", "--compact"]),
        json!({"dggrs": g.dggrs_uri(), "expansionLevel": 4, "zones": ids(&g, &compact)})
    );
    // `-o` writes the document to a file.
    let out_path = path.with_file_name("cover-out.json");
    let out = output(&["cover", p, "4", "-o", out_path.to_str().unwrap()]);
    assert!(out.status.success() && out.stdout.is_empty());
    let written: Value = serde_json::from_slice(&std::fs::read(&out_path).unwrap()).unwrap();
    assert_eq!(written, ids(&g, &expected));
}

#[test]
fn cover_command_accepts_every_polygon_container() {
    let g = NativeGrid::default_grid().unwrap();
    let both = library_cover(
        &g,
        3,
        &[(&SQUARE, vec![HOLE.to_vec()]), (&OTHER, vec![])],
        CoverMode::Intersects,
        EdgeKind::GreatCircle,
        RingOrientation::SmallerSide,
    );
    let one = library_cover(
        &g,
        3,
        &[(&SQUARE, vec![HOLE.to_vec()])],
        CoverMode::Intersects,
        EdgeKind::GreatCircle,
        RingOrientation::SmallerSide,
    );
    let polygon = json!({"type": "Polygon", "coordinates": [SQUARE, HOLE]});
    let other = json!({"type": "Polygon", "coordinates": [OTHER]});
    let cases = [
        (
            "multi.json",
            json!({"type": "MultiPolygon", "coordinates": [[SQUARE, HOLE], [OTHER]]}),
            &both,
        ),
        (
            "feature.json",
            json!({"type": "Feature", "properties": {}, "geometry": polygon}),
            &one,
        ),
        (
            "collection.json",
            json!({"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": null, "geometry": polygon},
                {"type": "Feature", "properties": null, "geometry": other},
            ]}),
            &both,
        ),
    ];
    for (name, doc, expected) in cases {
        let path = file(name, &doc);
        assert_eq!(
            run(&["cover", path.to_str().unwrap(), "3", "--mode", "intersects"]),
            ids(&g, expected),
            "{name}"
        );
    }
}

#[test]
fn trace_command_matches_library() {
    let g = NativeGrid::default_grid().unwrap();
    let line = [[0.0, 0.0], [20.0, 10.0], [25.0, 40.0]];
    let second = [[-30.0, 5.0], [-10.0, 5.0]];
    let path_of = |points: &[[f64; 2]], edges| {
        path_from_crs(
            Surface::Wgs84Authalic,
            Crs::Crs84,
            points,
            edges,
            g.limits().max_visits,
        )
        .unwrap()
    };
    let single = file(
        "line.json",
        &json!({"type": "LineString", "coordinates": line}),
    );
    for (name, edges) in [
        ("great-circle", EdgeKind::GreatCircle),
        ("lonlat", EdgeKind::LonLat),
    ] {
        let expected = g.trace_path(4, &path_of(&line, edges)).unwrap();
        assert_eq!(
            run(&["trace", single.to_str().unwrap(), "4", "--edges", name]),
            ids(&g, &expected),
            "{name}"
        );
    }
    // MultiLineString: the lines' traces in order.
    let multi = file(
        "multiline.json",
        &json!({"type": "MultiLineString", "coordinates": [line, second]}),
    );
    let mut expected = g
        .trace_path(3, &path_of(&line, EdgeKind::GreatCircle))
        .unwrap();
    for z in g
        .trace_path(3, &path_of(&second, EdgeKind::GreatCircle))
        .unwrap()
    {
        if expected.last() != Some(&z) {
            expected.push(z);
        }
    }
    assert_eq!(
        run(&["trace", multi.to_str().unwrap(), "3"]),
        ids(&g, &expected)
    );
}

#[test]
fn buffer_command_matches_library() {
    let g = NativeGrid::default_grid().unwrap();
    let surface = Surface::Wgs84Authalic;
    for (mode_name, mode) in [
        ("center", CoverMode::Center),
        ("intersects", CoverMode::Intersects),
        ("within", CoverMode::Within),
    ] {
        let c = surface.direction(45.0, 10.0).unwrap();
        let expected = g.cover_cap(4, c, 500_000.0, mode).unwrap();
        assert_eq!(
            run(&["buffer", "45,10", "500000", "4", "--mode", mode_name]),
            ids(&g, &expected),
            "{mode_name}"
        );
        assert_eq!(
            run(&[
                "buffer",
                "10,45",
                "500000",
                "--level",
                "4",
                "--crs",
                "OGC:CRS84",
                "--mode",
                mode_name
            ]),
            ids(&g, &expected)
        );
    }
}

#[test]
fn region_commands_reject_bad_input_with_status_2() {
    let polygon = file(
        "bad-polygon.json",
        &json!({"type": "Polygon", "coordinates": [SQUARE]}),
    );
    let line = file(
        "bad-line.json",
        &json!({"type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 1.0]]}),
    );
    let dir = polygon.parent().unwrap();
    let malformed = dir.join("malformed.json");
    std::fs::write(&malformed, b"{\"type\": \"Polygon\", \"coordinates\": [[").unwrap();
    let no_coordinates = file("no-coordinates.json", &json!({"type": "Polygon"}));
    let short_ring = file(
        "short-ring.json",
        &json!({"type": "Polygon", "coordinates": [[[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]]]}),
    );
    let (p, l) = (polygon.to_str().unwrap(), line.to_str().unwrap());
    fails(&["cover", malformed.to_str().unwrap(), "2"], "");
    fails(
        &["cover", no_coordinates.to_str().unwrap(), "2"],
        "coordinates",
    );
    fails(
        &["cover", short_ring.to_str().unwrap(), "2"],
        "three distinct",
    );
    fails(&["cover", p, "2", "--mode", "nearby"], "mode");
    fails(&["cover", p, "2", "--edges", "rhumb"], "edges");
    fails(&["cover", p, "2", "--orientation", "left"], "orientation");
    fails(&["cover", "missing-file.json", "2"], "");
    fails(&["cover", l, "2"], "Polygon");
    fails(&["trace", p, "2"], "LineString");
    fails(&["trace", l, "2", "--mode", "center"], "not applicable");
    fails(&["buffer", "45,10", "-5", "2"], "radius");
    fails(&["buffer", "45,10", "abc", "2"], "");
    fails(&["buffer", "95,10", "1000", "2"], "");
    fails(&["cover", p, "2", "--family", "triangle"], "hexagonal");
}
