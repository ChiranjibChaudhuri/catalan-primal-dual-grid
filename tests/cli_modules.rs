//! Command-line tests for the commands over the newer library modules
//! (`codec-*`, `remap-*`, `st-*`, `dec-complex`, `amr-mesh`, `swath`).
//!
//! Every test runs the `mbd` binary and checks its output against an
//! independent computation: exact input values, cell areas from `NativeGrid`,
//! or the library function the command wraps, called directly.

use catalan_dggs::{
    amr::AmrRefinement,
    analytic_base::pentakis_seed,
    dec::DecMesh,
    geographic::Surface,
    hex_a3::{Aperture, HexA3, HexGeometry},
    native::{Family, Limits, NativeGrid, Zone},
    orbital::{KeplerianOrbit, SwathCoverOptions, cover_swath_4d},
    spatiotemporal::{SpacetimeConfig, SpacetimeCurve, SpacetimeKey, SpacetimeRegime},
};
use serde_json::Value;
use std::{
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

fn mbd(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args(args)
        .output()
        .unwrap()
}

/// Runs a command that must succeed and returns its JSON standard output.
fn ok(args: &[&str]) -> Value {
    let out = mbd(args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

/// Runs a command that must fail with status 2 and a message; returns the message.
fn fails(args: &[&str]) -> String {
    let out = mbd(args);
    assert_eq!(out.status.code(), Some(2), "{args:?} should exit 2");
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(err.starts_with("mbd: ") && err.len() > 6, "{args:?}: {err}");
    assert!(out.stdout.is_empty(), "{args:?} printed to stdout");
    err
}

/// A fresh path in the system temporary directory.
fn temp_path(tag: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    std::env::temp_dir().join(format!(
        "mbd-cli-modules-{}-{}-{tag}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

fn write_json(tag: &str, value: &Value) -> PathBuf {
    let path = temp_path(tag);
    std::fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
    path
}

/// Structural JSON equality with floating-point numbers equal to a few ulps.
///
/// `serde_json` (without its `float_roundtrip` feature, as in this crate)
/// may parse a printed float one ulp away from the value that was printed,
/// so a document read back from the command line can differ from the
/// in-memory document in the last bit.
fn assert_json_close(got: &Value, want: &Value, path: &str) {
    match (got, want) {
        (Value::Number(a), Value::Number(b)) if a.is_f64() || b.is_f64() => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!(
                (a - b).abs() <= 4.0 * f64::EPSILON * a.abs().max(b.abs()),
                "{path}: {a} vs {b}"
            );
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: length");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_json_close(x, y, &format!("{path}[{i}]"));
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(
                a.keys().collect::<Vec<_>>(),
                b.keys().collect::<Vec<_>>(),
                "{path}: keys"
            );
            for (k, x) in a {
                assert_json_close(x, &b[k], &format!("{path}.{k}"));
            }
        }
        _ => assert_eq!(got, want, "{path}"),
    }
}

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn default_grid() -> NativeGrid {
    NativeGrid::primal_dual(Family::Hexagon4, Surface::Wgs84Authalic, Limits::default()).unwrap()
}

/// Cell areas at `level` in numeric-ID (rank) order.
fn areas(g: &NativeGrid, level: u8) -> Vec<f64> {
    let n = g.count_zones(level).unwrap();
    (0..n)
        .map(|r| g.area(g.zone_at_rank(level, r).unwrap()).unwrap())
        .collect()
}

fn weighted_total(areas: &[f64], values: &[f64]) -> f64 {
    areas.iter().zip(values).map(|(a, v)| a * v).sum()
}

/// A rough deterministic field: a smooth trend plus pseudo-random noise.
fn test_field(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            10.0 + (i as f64 * 0.013).sin() * 3.0 + noise
        })
        .collect()
}

// ---------------------------------------------------------------------------
// M1: codec-encode, codec-decode
// ---------------------------------------------------------------------------

#[test]
fn codec_round_trip_stays_within_tolerance_and_preserves_the_total() {
    let g = default_grid();
    let (coarse, fine) = (1u8, 3u8);
    let a = areas(&g, fine);
    let field = test_field(a.len(), 7);
    let input = write_json("codec-in.json", &serde_json::json!(field));
    let shard = temp_path("codec.shard");
    let (input_s, shard_s) = (input.to_str().unwrap(), shard.to_str().unwrap());
    let tol = 1e-3;
    let stats = ok(&[
        "codec-encode",
        input_s,
        "-o",
        shard_s,
        "--level",
        "3",
        "--coarse-level",
        "1",
        "--tolerance",
        "1e-3",
    ]);
    let bytes = std::fs::read(&shard).unwrap();
    assert_eq!(&bytes[..8], b"CATWSHD1");
    assert_eq!(
        stats["compressedBytes"].as_u64().unwrap(),
        bytes.len() as u64
    );
    assert_eq!(stats["rawBytes"].as_u64().unwrap(), 8 * a.len() as u64);
    assert_eq!(stats["mode"], "error-bounded");
    assert_eq!(stats["level"], fine);
    assert_eq!(stats["coarseLevel"], coarse);
    assert!(stats["maxAbsError"].as_f64().unwrap() <= tol);

    let decoded = floats(&ok(&[
        "codec-decode",
        shard_s,
        "--level",
        "3",
        "--coarse-level",
        "1",
    ]));
    assert_eq!(decoded.len(), field.len());
    for (d, v) in decoded.iter().zip(&field) {
        assert!((d - v).abs() <= tol, "{d} vs {v}");
    }
    let (before, after) = (weighted_total(&a, &field), weighted_total(&a, &decoded));
    assert!(
        ((after - before) / before).abs() <= 1e-12,
        "{before} vs {after}"
    );
    // Decoding with other levels than the shard was written for is refused.
    fails(&[
        "codec-decode",
        shard_s,
        "--level",
        "3",
        "--coarse-level",
        "2",
    ]);
    let _ = std::fs::remove_file(input);
    let _ = std::fs::remove_file(shard);
}

#[test]
fn codec_tolerance_zero_is_lossless_up_to_rounding() {
    let g = default_grid();
    let n = g.count_zones(2).unwrap() as usize;
    let field = test_field(n, 11);
    let input = write_json("lossless-in.json", &serde_json::json!(field));
    let shard = temp_path("lossless.shard");
    let (input_s, shard_s) = (input.to_str().unwrap(), shard.to_str().unwrap());
    let stats = ok(&[
        "codec-encode",
        input_s,
        "-o",
        shard_s,
        "--level",
        "2",
        "--coarse-level",
        "0",
        "--tolerance",
        "0",
        "--block-size",
        "32",
    ]);
    assert_eq!(stats["mode"], "lossless");
    assert_eq!(stats["blockSize"], 32);
    let decoded = floats(&ok(&[
        "codec-decode",
        shard_s,
        "--level",
        "2",
        "--coarse-level",
        "0",
    ]));
    // "Lossless" stores the coarse band and details in FP64; reconstruction
    // adds them back, so it is exact up to rounding (the library's own tests
    // bound it by 1e-13), not bit for bit.
    assert_eq!(decoded.len(), field.len());
    for (d, v) in decoded.iter().zip(&field) {
        assert!((d - v).abs() <= 1e-12, "{d} vs {v}");
    }
    let _ = std::fs::remove_file(input);
    let _ = std::fs::remove_file(shard);
}

#[test]
fn codec_bad_arguments_exit_2() {
    let g = default_grid();
    let n = g.count_zones(2).unwrap() as usize;
    let short = write_json("short.json", &serde_json::json!(test_field(n - 1, 3)));
    let good = write_json("good.json", &serde_json::json!(test_field(n, 3)));
    let text = write_json("text.json", &serde_json::json!(["a", "b"]));
    let shard = temp_path("bad.shard");
    let shard_s = shard.to_str().unwrap();
    let encode = |input: &PathBuf, extra: &[&str]| {
        let mut args = vec!["codec-encode", input.to_str().unwrap(), "-o", shard_s];
        args.extend_from_slice(extra);
        fails(&args)
    };
    let levels = ["--level", "2", "--coarse-level", "0", "--tolerance", "1e-3"];
    // Wrong number of values, non-numeric values.
    assert!(encode(&short, &levels).contains("values"));
    encode(&text, &levels);
    // Coarse level not below the level, missing options, negative tolerance.
    encode(
        &good,
        &["--level", "2", "--coarse-level", "2", "--tolerance", "0"],
    );
    encode(&good, &["--level", "2", "--tolerance", "0"]);
    encode(&good, &["--coarse-level", "0", "--tolerance", "0"]);
    encode(&good, &["--level", "2", "--coarse-level", "0"]);
    encode(
        &good,
        &["--level", "2", "--coarse-level", "0", "--tolerance", "-1"],
    );
    encode(
        &good,
        &[
            "--level",
            "2",
            "--coarse-level",
            "0",
            "--tolerance",
            "0",
            "--block-size",
            "0",
        ],
    );
    // A level whose cell count exceeds --max-zones is refused before any work.
    let err = encode(
        &good,
        &["--level", "12", "--coarse-level", "0", "--tolerance", "0"],
    );
    assert!(err.contains("max-zones"), "{err}");
    // Missing output path, unreadable input, unreadable shard.
    fails(&[
        "codec-encode",
        good.to_str().unwrap(),
        "--level",
        "2",
        "--coarse-level",
        "0",
        "--tolerance",
        "0",
    ]);
    let missing = temp_path("missing.json");
    encode(&missing, &levels);
    fails(&[
        "codec-decode",
        missing.to_str().unwrap(),
        "--level",
        "2",
        "--coarse-level",
        "0",
    ]);
    fails(&[
        "codec-decode",
        good.to_str().unwrap(),
        "--level",
        "2",
        "--coarse-level",
        "0",
    ]);
    assert!(!shard.exists(), "a failed encode must not write the shard");
    for p in [short, good, text] {
        let _ = std::fs::remove_file(p);
    }
}

// ---------------------------------------------------------------------------
// M2: remap-latlon, remap-weights
// ---------------------------------------------------------------------------

/// Solid angle of the spherical triangle `a, b, c` (Van Oosterom-Strackee).
fn triangle_solid_angle(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let cross = [
        b[1] * c[2] - b[2] * c[1],
        b[2] * c[0] - b[0] * c[2],
        b[0] * c[1] - b[1] * c[0],
    ];
    let num = dot(a, cross).abs();
    let den = 1.0 + dot(a, b) + dot(b, c) + dot(c, a);
    2.0 * num.atan2(den)
}

/// Unit-sphere areas of the longitude-latitude cells in row-major order,
/// computed from the cell corners: row edges at unit-sphere latitudes, pole
/// rows as triangles, other rows as quads with great-circle edges.
fn latlon_cell_areas(n_lon: usize, n_lat: usize, geodetic: bool) -> Vec<f64> {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    let edge = |j: usize| -> (f64, f64) {
        if j == 0 {
            (0.0, -1.0)
        } else if j == n_lat {
            (0.0, 1.0)
        } else if geodetic {
            let p = Surface::Wgs84Authalic
                .direction(-90.0 + 180.0 * j as f64 / n_lat as f64, 0.0)
                .unwrap();
            (p.x, p.z)
        } else {
            let lat = -FRAC_PI_2 + PI * j as f64 / n_lat as f64;
            (lat.cos(), lat.sin())
        }
    };
    let pt = |i: usize, j: usize| {
        let lon = -PI + TAU * (i % n_lon) as f64 / n_lon as f64;
        let (c, s) = edge(j);
        [c * lon.cos(), c * lon.sin(), s]
    };
    let mut out = Vec::with_capacity(n_lon * n_lat);
    for j in 0..n_lat {
        for i in 0..n_lon {
            let area = if j == 0 {
                triangle_solid_angle([0.0, 0.0, -1.0], pt(i + 1, 1), pt(i, 1))
            } else if j + 1 == n_lat {
                triangle_solid_angle(pt(i, j), pt(i + 1, j), [0.0, 0.0, 1.0])
            } else {
                let (a, b, c, d) = (pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1));
                triangle_solid_angle(a, b, c) + triangle_solid_angle(a, c, d)
            };
            out.push(area);
        }
    }
    out
}

fn relative(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn remap_keeps_constants_and_conserves_the_integral() {
    let g = default_grid();
    let (n_lon, n_lat, level) = (24usize, 12usize, 2u8);
    let r2 = g.surface().radius().powi(2);
    let target: Vec<f64> = areas(&g, level).iter().map(|a| a / r2).collect();
    let constant = write_json("const.json", &serde_json::json!(vec![3.25; n_lon * n_lat]));
    let field = test_field(n_lon * n_lat, 5);
    let varying = write_json("varying.json", &serde_json::json!(field));
    let back_field = test_field(target.len(), 9);
    let back = write_json("back.json", &serde_json::json!(back_field));
    let (nlon, nlat) = (n_lon.to_string(), n_lat.to_string());
    let run = |file: &PathBuf, extra: &[&str]| {
        let mut args = vec![
            "remap-latlon",
            file.to_str().unwrap(),
            "2",
            "--nlon",
            &nlon,
            "--nlat",
            &nlat,
        ];
        args.extend_from_slice(extra);
        floats(&ok(&args))
    };
    for latitude in ["geodetic", "authalic"] {
        let source = latlon_cell_areas(n_lon, n_lat, latitude == "geodetic");
        assert!(relative(source.iter().sum(), 4.0 * std::f64::consts::PI) < 1e-12);
        for order in [&[][..], &["--second-order"][..]] {
            let mut extra = vec!["--latitude", latitude];
            extra.extend_from_slice(order);
            let out = run(&constant, &extra);
            assert_eq!(out.len(), target.len());
            assert!(out.iter().all(|v| (v - 3.25).abs() < 1e-12), "{extra:?}");
            let out = run(&varying, &extra);
            let (before, after) = (
                weighted_total(&source, &field),
                weighted_total(&target, &out),
            );
            assert!(
                relative(after, before) < 1e-10,
                "{extra:?}: {before} {after}"
            );
        }
        // The adjoint maps level-L values back to the grid, conserving the integral.
        let out = run(&back, &["--latitude", latitude, "--adjoint"]);
        assert_eq!(out.len(), n_lon * n_lat);
        let (before, after) = (
            weighted_total(&target, &back_field),
            weighted_total(&source, &out),
        );
        assert!(relative(after, before) < 1e-10, "{before} {after}");
    }
    // Geodetic is the default, and it differs from authalic rows.
    assert_eq!(
        run(&varying, &[]),
        run(&varying, &["--latitude", "geodetic"])
    );
    assert_ne!(
        run(&varying, &[]),
        run(&varying, &["--latitude", "authalic"])
    );
    for p in [constant, varying, back] {
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn remap_weights_document_has_the_schema_and_counts() {
    let g = default_grid();
    let doc = ok(&["remap-weights", "1", "--nlon", "8", "--nlat", "4"]);
    assert_eq!(doc["schema"], "catalan-cross-dggs-remap-v1");
    assert_eq!(doc["sourceCount"], 32);
    assert_eq!(doc["targetCount"], g.count_zones(1).unwrap() as u64);
    assert_eq!(doc["sourceName"], "regular-lon-lat-geodetic-8x4");
    let authalic = ok(&[
        "remap-weights",
        "--level",
        "1",
        "--nlon",
        "8",
        "--nlat",
        "4",
        "--latitude",
        "authalic",
    ]);
    assert_eq!(authalic["sourceName"], "regular-lon-lat-8x4");
    let source = latlon_cell_areas(8, 4, true);
    for (got, want) in floats(&doc["sourceAreas"]).iter().zip(&source) {
        assert!(relative(*got, *want) < 1e-12);
    }
}

#[test]
fn remap_bad_arguments_exit_2() {
    let field = write_json("remap-bad.json", &serde_json::json!(vec![1.0; 32]));
    let f = field.to_str().unwrap();
    fails(&["remap-latlon", f, "1", "--nlon", "2", "--nlat", "16"]);
    fails(&["remap-latlon", f, "1", "--nlat", "4"]);
    fails(&["remap-latlon", f, "1", "--nlon", "8"]);
    fails(&[
        "remap-latlon",
        f,
        "1",
        "--nlon",
        "8",
        "--nlat",
        "4",
        "--latitude",
        "x",
    ]);
    let err = fails(&["remap-latlon", f, "1", "--nlon", "8", "--nlat", "5"]);
    assert!(err.contains("values"), "{err}");
    fails(&[
        "remap-latlon",
        f,
        "1",
        "--nlon",
        "8",
        "--nlat",
        "4",
        "--adjoint",
        "--second-order",
    ]);
    // The adjoint expects one value per level-1 cell.
    fails(&[
        "remap-latlon",
        f,
        "1",
        "--nlon",
        "8",
        "--nlat",
        "4",
        "--adjoint",
    ]);
    let err = fails(&["remap-weights", "1", "--nlon", "1000", "--nlat", "500"]);
    assert!(err.contains("max-zones"), "{err}");
    let err = fails(&["remap-weights", "9", "--nlon", "8", "--nlat", "4"]);
    assert!(err.contains("max-zones"), "{err}");
    fails(&[
        "remap-latlon",
        "no-such-file.json",
        "1",
        "--nlon",
        "8",
        "--nlat",
        "4",
    ]);
    let _ = std::fs::remove_file(field);
}

// ---------------------------------------------------------------------------
// M3: st-encode, st-decode
// ---------------------------------------------------------------------------

fn pentakis_a4(geometry: HexGeometry) -> HexA3 {
    HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Four)
        .unwrap()
        .with_geometry(geometry)
        .unwrap()
}

#[test]
fn spacetime_keys_round_trip_for_every_regime_and_curve() {
    let g = default_grid();
    let hex = pentakis_a4(HexGeometry::SliceDice);
    let regimes = [
        ("hyperbolic-2d", SpacetimeRegime::Hyperbolic2D1D, 0u8),
        ("diffusive-2d", SpacetimeRegime::Diffusive2D1D, 0),
        ("hyperbolic-3d", SpacetimeRegime::Hyperbolic3D1D, 2),
        ("diffusive-3d", SpacetimeRegime::Diffusive3D1D, 2),
    ];
    let curves = [
        ("hilbert", SpacetimeCurve::Hilbert),
        ("morton", SpacetimeCurve::Morton),
    ];
    let mut checked = 0;
    for (regime_name, regime, z_onset) in regimes {
        for (curve_name, curve) in curves {
            let cfg = SpacetimeConfig::new(regime, curve, -3, z_onset).unwrap();
            for level in [0u8, 3, 8] {
                let n = g.count_zones(level).unwrap();
                let z = if cfg.vertical_bits(level) > 0 {
                    1u32
                } else {
                    0
                };
                for (rank, t) in [(0u128, 0u64), (n / 2, 5), (n - 1, 1_000)] {
                    let zone = g.zone_at_rank(level, rank).unwrap();
                    let Zone::Hexagon(cell) = zone else {
                        unreachable!()
                    };
                    let id = g.text_id(zone).unwrap();
                    let (t_s, z_s) = (t.to_string(), z.to_string());
                    let args = [
                        "st-encode",
                        &id,
                        &t_s,
                        "--altitude-step",
                        &z_s,
                        "--regime",
                        regime_name,
                        "--curve",
                        curve_name,
                        "--gamma",
                        "-3",
                        "--z-onset",
                        &z_onset.to_string(),
                    ];
                    let expected = SpacetimeKey::encode_hex_cell(&hex, cfg, cell, t, z)
                        .unwrap()
                        .raw();
                    let encoded = ok(&args);
                    let key = encoded["key"].as_str().unwrap().to_string();
                    assert_eq!(key, format!("0x{expected:032x}"), "{args:?}");
                    let decoded = ok(&["st-decode", &key]);
                    assert_eq!(decoded, encoded, "{args:?}");
                    assert_eq!(decoded["zoneId"], id);
                    assert_eq!(decoded["level"], level);
                    assert_eq!(decoded["timeStep"], t_s);
                    assert_eq!(decoded["altitudeStep"], z);
                    assert_eq!(decoded["configuration"]["regime"], regime_name);
                    assert_eq!(decoded["configuration"]["curve"], curve_name);
                    assert_eq!(decoded["configuration"]["gamma"], -3);
                    assert_eq!(decoded["configuration"]["zOnset"], z_onset);
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 4 * 2 * 3 * 3);
    // Smooth-catalan geometry shares the cell numbering.
    let s = NativeGrid::smooth_catalan_with_family(
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits::default(),
    )
    .unwrap();
    let smooth_id = s.text_id(s.zone_at_rank(3, 100).unwrap()).unwrap();
    let id = g.text_id(g.zone_at_rank(3, 100).unwrap()).unwrap();
    let smooth = ok(&[
        "--hex-geometry",
        "smooth-catalan",
        "st-encode",
        &smooth_id,
        "9",
    ]);
    assert_eq!(smooth["key"], ok(&["st-encode", &id, "9"])["key"]);
    assert_eq!(smooth["zoneId"], smooth_id);
}

#[test]
fn spacetime_bad_keys_and_arguments_exit_2() {
    // The reviewer's non-canonical alias of a level-3 cell decodes in
    // lattice form but is not the cell's canonical key.
    let alias = "0x1f54aaba52fc54000000000000000003";
    let hex = pentakis_a4(HexGeometry::SliceDice);
    let raw = u128::from_str_radix(&alias[2..], 16).unwrap();
    assert!(SpacetimeKey(raw).decode_lattice().is_ok());
    assert!(SpacetimeKey(raw).decode_hex_cell(&hex).is_err());
    fails(&["st-decode", alias]);
    for bad in [
        "",
        "0x",
        "1f54aaba52fc54000000000000000003",
        "0x1f54aaba52fc540000000000000000030",
        "0xzz",
        "0x0",
    ] {
        fails(&["st-decode", bad]);
    }
    let g = default_grid();
    let id = g.text_id(g.zone_at_rank(2, 7).unwrap()).unwrap();
    fails(&["st-encode", &id, "-1"]);
    fails(&["st-encode", &id, "x"]);
    fails(&["st-encode", &id, "1", "--regime", "elliptic"]);
    fails(&["st-encode", &id, "1", "--curve", "peano"]);
    fails(&["st-encode", &id, "1", "--gamma", "16"]);
    fails(&["st-encode", &id, "1", "--z-onset", "1"]);
    fails(&["st-encode", &id, "1", "--altitude-step", "1"]);
    fails(&["st-encode", "not-a-zone", "1"]);
    // Other grids are refused with a message naming what is supported.
    for grid in [
        &["--aperture", "3"][..],
        &["--hex-geometry", "interpolating"][..],
        &["--family", "triangle"][..],
    ] {
        let mut args = grid.to_vec();
        args.extend(["st-decode", "0x1f54aaba52fc54000000000000000003"]);
        let err = fails(&args);
        assert!(
            err.contains("default Catalan aperture-4"),
            "{grid:?}: {err}"
        );
    }
}

// ---------------------------------------------------------------------------
// M4: dec-complex, amr-mesh
// ---------------------------------------------------------------------------

#[test]
fn dec_complex_documents_have_the_schema_and_euler_counts() {
    let radius = Surface::Wgs84Authalic.radius();
    for (geometry, args) in [
        (HexGeometry::SliceDice, vec!["dec-complex", "2"]),
        (
            HexGeometry::SmoothCatalan,
            vec![
                "--hex-geometry",
                "smooth-catalan",
                "dec-complex",
                "--level",
                "2",
            ],
        ),
    ] {
        let doc = ok(&args);
        assert_eq!(doc["schema"], "catalan-dec-complex-v1");
        let sites = 30 * 16 + 2;
        // A closed triangulation of the sphere: F = 2V - 4, E = 3V - 6.
        assert_eq!(doc["sites"].as_array().unwrap().len(), sites);
        assert_eq!(doc["faces"].as_array().unwrap().len(), 2 * sites - 4);
        assert_eq!(doc["edges"].as_array().unwrap().len(), 3 * sites - 6);
        assert_eq!(doc["radiusMeters"].as_f64().unwrap(), radius);
        let star0 = floats(&doc["star0"]);
        assert!(relative(star0.iter().sum(), 4.0 * std::f64::consts::PI) < 1e-12);
        let expected = DecMesh::from_hex_a3(&pentakis_a4(geometry), 2, 1_000)
            .unwrap()
            .to_json_document(radius)
            .unwrap();
        assert_json_close(&doc, &expected, &format!("{geometry:?}"));
    }
    assert_eq!(ok(&["dec-complex"])["sites"].as_array().unwrap().len(), 32);
}

#[test]
fn dec_complex_budget_overruns_exit_2_before_building() {
    let start = std::time::Instant::now();
    let err = fails(&["dec-complex", "12"]);
    assert!(err.contains("max-zones"), "{err}");
    let err = fails(&["--max-zones", "1000000", "dec-complex", "7"]);
    assert!(err.contains("max-sites"), "{err}");
    let err = fails(&[
        "--max-zones",
        "1000000",
        "--max-sites",
        "1000000",
        "dec-complex",
        "7",
    ]);
    assert!(err.contains("max-visits"), "{err}");
    assert!(start.elapsed().as_secs() < 20, "refusals must not build");
    for grid in [
        &["--aperture", "7"][..],
        &["--hex-geometry", "intrinsic"][..],
    ] {
        let mut args = grid.to_vec();
        args.extend(["dec-complex", "1"]);
        assert!(fails(&args).contains("default Catalan aperture-4"));
    }
    fails(&["dec-complex", "1", "--level", "1"]);
}

#[test]
fn amr_mesh_documents_refine_inside_the_caps() {
    let g = default_grid();
    let radius = g.surface().radius();
    let doc = ok(&[
        "amr-mesh",
        "--coarse-level",
        "1",
        "--level",
        "3",
        "--cap",
        "45,10,800000",
    ]);
    assert_eq!(doc["schema"], "catalan-amr-finite-volume-v1");
    let cells = doc["sites"].as_array().unwrap().len();
    let levels = doc["cellLevels"].as_array().unwrap();
    assert_eq!(levels.len(), cells);
    assert!(cells > g.count_zones(1).unwrap() as usize);
    assert!(cells < g.count_zones(3).unwrap() as usize);
    assert!(levels.iter().any(|l| l == 3) && levels.iter().any(|l| l == 1));
    let area: f64 = floats(&doc["areas"]).iter().sum();
    assert!(relative(area, 4.0 * std::f64::consts::PI) < 1e-12);
    // The command builds what the library builds for the same cap.
    let center = Surface::Wgs84Authalic.direction(45.0, 10.0).unwrap();
    let expected = AmrRefinement::new(1, 3)
        .unwrap()
        .with_cap(center, 800_000.0 / radius, 3)
        .unwrap()
        .build(&pentakis_a4(HexGeometry::SliceDice))
        .unwrap()
        .to_json_document(radius)
        .unwrap();
    assert_json_close(&doc, &expected, "amr");
    // Coordinate order follows --crs; a cap level and several caps.
    let crs84 = ok(&[
        "amr-mesh",
        "--coarse-level",
        "1",
        "--level",
        "3",
        "--crs",
        "OGC:CRS84",
        "--cap",
        "10,45,800000",
    ]);
    assert_eq!(crs84, doc);
    let two = ok(&[
        "amr-mesh",
        "--coarse-level",
        "0",
        "--level",
        "3",
        "--cap",
        "45,10,800000,2;-30,100,300000",
    ]);
    let levels = two["cellLevels"].as_array().unwrap();
    assert!(levels.iter().any(|l| l == 2) && levels.iter().any(|l| l == 3));
    // Without caps the mesh is the uniform coarse level.
    let uniform = ok(&["amr-mesh", "--coarse-level", "2", "--level", "4"]);
    assert_eq!(
        uniform["sites"].as_array().unwrap().len(),
        g.count_zones(2).unwrap() as usize
    );
}

#[test]
fn amr_mesh_bad_arguments_and_budget_overruns_exit_2() {
    let amr = |extra: &[&str]| {
        let mut args = vec!["amr-mesh"];
        args.extend_from_slice(extra);
        fails(&args)
    };
    amr(&["--level", "3"]);
    amr(&["--coarse-level", "1"]);
    amr(&["--coarse-level", "3", "--level", "1"]);
    amr(&["--coarse-level", "1", "--level", "13"]);
    for cap in [
        "45,10",
        "45,10,1,2,3",
        "45,x,100",
        "45,10,-1",
        "45,10,inf",
        "95,10,1000",
        "45,10,1000,4",
        "45,10,1000,0",
        ";",
    ] {
        amr(&["--coarse-level", "1", "--level", "3", "--cap", cap]);
    }
    let err = amr(&["--coarse-level", "9", "--level", "9"]);
    assert!(err.contains("max-zones"), "{err}");
    // Refinement that would exceed the cell budget stops with a message.
    let err = amr(&[
        "--max-zones",
        "2000",
        "--coarse-level",
        "1",
        "--level",
        "5",
        "--cap",
        "0,0,20000000",
    ]);
    assert!(err.contains("max-zones"), "{err}");
    let mut args = vec!["--aperture", "3"];
    args.extend(["amr-mesh", "--coarse-level", "1", "--level", "2"]);
    assert!(fails(&args).contains("default Catalan aperture-4"));
}

// ---------------------------------------------------------------------------
// M5: swath
// ---------------------------------------------------------------------------

fn parse_key_text(text: &Value) -> u128 {
    let s = text.as_str().unwrap();
    assert!(s.starts_with("0x") && s.len() == 34, "{s}");
    u128::from_str_radix(&s[2..], 16).unwrap()
}

#[test]
fn swath_covers_polar_and_inclined_orbits_from_t0() {
    let hex = pentakis_a4(HexGeometry::SliceDice);
    let level = 4u8;
    let (t0, t1) = (2_000.0, 4_000.0);
    for (inc, curve_name, curve) in [
        (90.0f64, "hilbert", SpacetimeCurve::Hilbert),
        (53.0, "morton", SpacetimeCurve::Morton),
    ] {
        let inc_s = inc.to_string();
        let doc = ok(&[
            "swath",
            "4",
            "--sma-km",
            "7078",
            "--inc-deg",
            &inc_s,
            "--raan-deg",
            "30",
            "--ma-deg",
            "10",
            "--half-swath-deg",
            "30",
            "--t0",
            "2000",
            "--t1",
            "4000",
            "--curve",
            curve_name,
        ]);
        assert_eq!(doc["schema"], "catalan-swath-cover-v1");
        let intervals = doc["intervals"].as_array().unwrap();
        assert!(!intervals.is_empty(), "{inc}");
        assert_eq!(doc["count"], intervals.len());
        let cfg = SpacetimeConfig::new(SpacetimeRegime::Hyperbolic2D1D, curve, 13, 0).unwrap();
        let dt = cfg.dt_seconds(level);
        assert_eq!(doc["timeStepSeconds"].as_f64().unwrap(), dt);
        // No interval starts before the time step that holds t0: the epoch
        // field (bits 92..112) of every start key is at least t0's epoch.
        let first_epoch = ((t0 / dt).floor() as u64) >> cfg.time_bits(level);
        assert!(first_epoch > 0);
        let mut previous = None;
        for pair in intervals {
            let (start, end) = (parse_key_text(&pair[0]), parse_key_text(&pair[1]));
            assert!(start <= end);
            assert!(previous.is_none_or(|p| p < start), "sorted and disjoint");
            previous = Some(end);
            assert!(((start >> 92) & 0xF_FFFF) as u64 >= first_epoch);
        }
        // The same cover as the library function for these elements.
        let orbit = KeplerianOrbit::new(
            7_078_000.0,
            0.0,
            inc.to_radians(),
            30f64.to_radians(),
            0.0,
            10f64.to_radians(),
            0.0,
            30f64.to_radians(),
        )
        .unwrap();
        let opts = SwathCoverOptions {
            level,
            ..SwathCoverOptions::default()
        };
        let expected = cover_swath_4d(&hex, cfg, &orbit, t0, t1, opts).unwrap();
        assert_eq!(expected.len(), intervals.len());
        for (iv, pair) in expected.iter().zip(intervals) {
            assert_eq!(iv.start.raw(), parse_key_text(&pair[0]));
            assert_eq!(iv.end.raw(), parse_key_text(&pair[1]));
        }
    }
}

#[test]
fn swath_invalid_elements_exit_2() {
    let base = [
        "--sma-km",
        "7078",
        "--inc-deg",
        "98",
        "--half-swath-deg",
        "30",
        "--t1",
        "600",
    ];
    let swath = |changes: &[(&str, &str)], extra: &[&str]| {
        let mut args: Vec<String> = vec!["swath".into(), "4".into()];
        for pair in base.chunks(2) {
            let value = changes
                .iter()
                .find(|(k, _)| *k == pair[0])
                .map_or(pair[1], |(_, v)| *v);
            if value != "-" {
                args.extend([pair[0].to_string(), value.to_string()]);
            }
        }
        args.extend(extra.iter().map(|s| s.to_string()));
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        fails(&refs)
    };
    ok(&[
        "swath",
        "4",
        "--sma-km",
        "7078",
        "--inc-deg",
        "98",
        "--half-swath-deg",
        "30",
        "--t1",
        "600",
    ]);
    swath(&[("--sma-km", "6000")], &[]);
    swath(&[("--sma-km", "nan")], &[]);
    swath(&[("--sma-km", "-")], &[]);
    swath(&[("--inc-deg", "200")], &[]);
    swath(&[("--half-swath-deg", "95")], &[]);
    swath(&[("--t1", "-5")], &[]);
    swath(&[], &["--ecc", "1.2"]);
    swath(&[], &["--t0", "700"]);
    swath(&[], &["--gamma", "40"]);
    swath(&[], &["--regime", "orbital"]);
    let err = swath(&[], &["--max-cells-per-step", "200000"]);
    assert!(err.contains("max-zones"), "{err}");
    // 1.25 million 32-second steps: refused before covering.
    let err = swath(&[("--t1", "40000000")], &[]);
    assert!(err.contains("max-visits"), "{err}");
    // Within --max-visits, the library's own step budget still applies.
    swath(&[("--t1", "30000000")], &[]);
    let mut args = vec!["--aperture", "7", "swath"];
    args.extend(base);
    assert!(fails(&args).contains("default Catalan aperture-4"));
}
