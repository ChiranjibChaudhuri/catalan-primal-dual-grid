//! Regression tests for the December 2026 core review findings
//! (DEC-01, DEC-02, NCL-01, GEO-03, CR-01).

use catalan_dggs::{
    Vec3,
    amr::{AmrLimits, AmrMesh, AmrRefinement},
    analytic_base::pentakis_seed,
    codec::{CodecError, ConservationCodec, QuantizationMode, WaveletHierarchy},
    dec::{DecError, DecMesh, TriskParams, TriskState},
    hex_a3::{Aperture, HexA3, HexGeometry},
    mesh::signed_triangle_area,
    native::NativeGrid,
    spherical::SphericalPolygon,
};

// ---------------------------------------------------------------------------
// DEC-01: `DecMesh::from_amr` must accept certified level-12 AMR meshes.
// ---------------------------------------------------------------------------

/// Nested caps from level 2 to level 12 around `center`, as in the reviewer's
/// `dec_deep_why` / `dec_deep_tol` reproducers.
fn deep_amr(geometry: HexGeometry, center: Vec3, k: f64) -> AmrMesh {
    let grid = HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Four)
        .unwrap()
        .with_geometry(geometry)
        .unwrap();
    let (coarse, fine) = (2u8, 12u8);
    let mut builder = AmrRefinement::new(coarse, fine)
        .unwrap()
        .with_limits(AmrLimits {
            max_faces: 4_000_000,
            max_sites: 2_000_000,
            max_lawson_flips: 20_000_000,
        });
    for level in (coarse + 1)..=fine {
        let radius = (k * 0.65 / f64::from(1u32 << level)).min(3.0);
        builder = builder.with_cap(center, radius, level).unwrap();
    }
    builder
        .build(&grid)
        .expect("AMR builder certifies the mesh")
}

#[test]
fn dec01_from_amr_accepts_certified_level12_meshes() {
    let c0 = Vec3::new(0.6, 0.5, 0.62).normalize();
    let c1 = Vec3::new(-0.3, 0.8, -0.5).normalize();
    let cases = [
        (HexGeometry::SliceDice, c0, 16.0),
        (HexGeometry::SmoothCatalan, c0, 16.0),
        (HexGeometry::SmoothCatalan, c0, 40.0),
        (HexGeometry::SmoothCatalan, c1, 40.0),
    ];
    let mut failures = Vec::new();
    for (geometry, center, k) in cases {
        let amr = deep_amr(geometry, center, k);
        match DecMesh::from_amr(&amr) {
            Ok(dec) => {
                // Measured skew is about 0.8 eps / h_min at level 12; the
                // constructor allows 64 eps / h_min.
                let h_min = dec
                    .primal_lengths()
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                let skew = dec.verify_complex().trisk_skew_error;
                assert!(
                    skew.is_finite() && skew <= 4.0 * f64::EPSILON / h_min,
                    "skew {skew:e} h_min {h_min:e}"
                );
            }
            Err(e) => failures.push(format!("{geometry:?} K={k} {center:?}: {e:?}")),
        }
    }
    assert!(failures.is_empty(), "rejected: {failures:#?}");
}

// ---------------------------------------------------------------------------
// NCL-01: cells with an edge on the antimeridian (to within rounding) must not
// export a hair-width extra GeoJSON part.
// ---------------------------------------------------------------------------

/// Icosahedron rotated so vertex 0 is the north pole and a neighbouring vertex
/// lies on longitude 180 (the reviewer's `pole_at_vertex_antimeridian_through_neighbor`).
const ANTIMERIDIAN_MESH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/icosahedron-pole-vertex-antimeridian-neighbor.json"
);

fn rotated_grid_geojson(family: &[&str], level: u8, segments: usize) -> serde_json::Value {
    let level = level.to_string();
    let segments = segments.to_string();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args(["--mesh", ANTIMERIDIAN_MESH])
        .args(family)
        .args(["--surface", "sphere", "--radius", "1", "grid", &level])
        .args(["--segments", &segments, "--max-visits", "20000000"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn ncl01_antimeridian_cells_export_single_closed_polygons() {
    let triangle: &[&str] = &["--family", "triangle"];
    let hex_a4: &[&str] = &["--family", "hex", "--aperture", "4"];
    // (family, level, segments, rank of the cell whose edge lies on the seam)
    let cases = [
        (triangle, 0u8, 16usize, 4usize),
        (triangle, 2, 3, 73),
        (hex_a4, 3, 1, 578),
    ];
    for (family, level, segments, rank) in cases {
        let collection = rotated_grid_geojson(family, level, segments);
        let features = collection["features"].as_array().unwrap();
        let label = format!("{family:?} L{level} s{segments}");
        // The cell whose edge lies on the antimeridian is one Polygon.
        let geometry = &features[rank]["geometry"];
        assert_eq!(
            geometry["type"], "Polygon",
            "{label} rank {rank}: {geometry}"
        );
        // Cells that genuinely cross the seam stay split there, but no cell
        // may carry a hair-width extra part; every ring is closed.
        for (index, feature) in features.iter().enumerate() {
            let geometry = &feature["geometry"];
            let polygons: Vec<&serde_json::Value> = match geometry["type"].as_str().unwrap() {
                "Polygon" => vec![&geometry["coordinates"]],
                "MultiPolygon" => geometry["coordinates"].as_array().unwrap().iter().collect(),
                other => panic!("{label} feature {index}: unexpected {other}"),
            };
            for polygon in polygons {
                let rings = polygon.as_array().unwrap();
                assert_eq!(rings.len(), 1);
                let ring = rings[0].as_array().unwrap();
                assert!(ring.len() >= 4);
                assert_eq!(
                    ring.first(),
                    ring.last(),
                    "{label} feature {index}: open ring"
                );
                let lons: Vec<f64> = ring.iter().map(|p| p[0].as_f64().unwrap()).collect();
                assert!(lons.iter().all(|lon| (-180.0..=180.0).contains(lon)));
                let width = lons.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    - lons.iter().copied().fold(f64::INFINITY, f64::min);
                assert!(
                    width > 1e-6,
                    "{label} feature {index}: part {width:e} deg wide"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// GEO-03: large convex polygons inside an open hemisphere must be accepted.
// ---------------------------------------------------------------------------

/// The reviewer's eleven rejected polygons: unevenly spaced vertices on caps of
/// radius 1.4 and 1.55 rad, so each polygon lies inside an open hemisphere.
const LARGE_CONVEX_POLYGONS: &str = include_str!("fixtures/geo03-large-convex-polygons.jsonl");

fn large_convex_polygons() -> Vec<(String, Vec<Vec3>)> {
    LARGE_CONVEX_POLYGONS
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let case: serde_json::Value = serde_json::from_str(line).unwrap();
            let vertices = case["v"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| {
                    let c: Vec<f64> = p
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_f64().unwrap())
                        .collect();
                    Vec3::new(c[0], c[1], c[2])
                })
                .collect();
            (case["tag"].as_str().unwrap().to_string(), vertices)
        })
        .collect()
}

#[test]
fn geo03_large_convex_polygons_in_a_hemisphere_are_accepted() {
    let cases = large_convex_polygons();
    assert_eq!(cases.len(), 11);
    let rejected: Vec<&str> = cases
        .iter()
        .filter(|(_, v)| SphericalPolygon::new(v.clone()).is_err())
        .map(|(tag, _)| tag.as_str())
        .collect();
    assert!(rejected.is_empty(), "rejected: {rejected:?}");
    for (tag, vertices) in &cases {
        let polygon = SphericalPolygon::new(vertices.clone()).unwrap();
        let center = polygon.center();
        assert!(
            vertices.iter().all(|v| v.normalize().dot(center) > 0.0),
            "{tag}"
        );
        // The same polygon in reverse order is the same polygon.
        let mut reversed = vertices.clone();
        reversed.reverse();
        let back = SphericalPolygon::new(reversed).unwrap();
        assert!(
            (back.area() - polygon.area()).abs() <= 1e-12 * polygon.area(),
            "{tag}"
        );
        let area = polygon.area();
        assert!(area > 0.0 && area < 2.0 * std::f64::consts::PI, "{tag}");
        // Independent area: fan of spherical triangles from the first vertex.
        let v = polygon.vertices();
        let fan: f64 = (1..v.len() - 1)
            .map(|i| signed_triangle_area([v[0], v[i], v[i + 1]]))
            .sum();
        assert!((fan - area).abs() <= 1e-12 * area, "{tag}: {fan} vs {area}");
    }
}

#[test]
fn geo03_fallback_still_rejects_invalid_polygons() {
    let deg = |lat: f64, lon: f64| {
        let (lat, lon) = (lat.to_radians(), lon.to_radians());
        Vec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin())
    };
    // Not inside any open hemisphere: three points on the equator 120 degrees apart.
    assert!(SphericalPolygon::new(vec![deg(0.0, 0.0), deg(0.0, 120.0), deg(0.0, 240.0)]).is_err());
    // Three of the vertices sum to zero, so no open hemisphere holds them all,
    // but the vertex sum is nonzero and fails the first hemisphere test.
    let spread = vec![
        deg(0.0, 0.0),
        deg(10.0, 60.0),
        deg(0.0, 120.0),
        deg(0.0, 240.0),
    ];
    assert!(SphericalPolygon::new(spread).is_err());
    // Nonconvex (a dart) inside a small cap.
    let dart = vec![
        deg(0.0, 0.0),
        deg(10.0, 20.0),
        deg(2.0, 0.0),
        deg(10.0, -20.0),
    ];
    assert!(SphericalPolygon::new(dart).is_err());
}

// ---------------------------------------------------------------------------
// CR-01: an `abs_tol` whose quantization step overflows is rejected by name.
// ---------------------------------------------------------------------------

fn smooth_field(grid: &NativeGrid, level: u8) -> Vec<f64> {
    let n = grid.count_zones(level).unwrap() as usize;
    let mut query = grid.query();
    (0..n)
        .map(|r| {
            let c = query
                .center(grid.zone_at_rank(level, r as u128).unwrap())
                .unwrap();
            1.0 + 0.65 * (1.0 - c.z * c.z) + 0.25 * c.x * c.y
        })
        .collect()
}

#[test]
fn cr01_overflowing_abs_tol_is_rejected_by_name() {
    let grid = NativeGrid::default_grid().unwrap();
    let codec = ConservationCodec::new(WaveletHierarchy::from_native_grid(&grid, 1, 3).unwrap());
    let smooth = smooth_field(&grid, 3);
    let zero = vec![0.0; smooth.len()];
    for field in [&smooth, &zero] {
        for abs_tol in [1.5e308, f64::MAX] {
            match codec.encode_shard(field, QuantizationMode::ErrorBounded { abs_tol }, 64) {
                Err(CodecError::InvalidParameter(message)) => {
                    assert!(message.contains("abs_tol"), "{message}")
                }
                other => panic!("abs_tol={abs_tol:e}: expected InvalidParameter, got {other:?}"),
            }
        }
        // The largest tolerances that work today keep working.
        let shard = codec
            .encode_shard(
                field,
                QuantizationMode::ErrorBounded { abs_tol: 1.2e308 },
                64,
            )
            .unwrap();
        let decoded = codec.decode_shard(&shard.bytes).unwrap();
        assert!(
            decoded
                .iter()
                .zip(field)
                .all(|(a, b)| (a - b).abs() <= 1.2e308)
        );
    }
}

// ---------------------------------------------------------------------------
// DEC-02: step-size guidance for `trisk_step_rk4`.
// ---------------------------------------------------------------------------

#[test]
fn dec02_trisk_stable_dt_estimates_the_gravity_wave_limit() {
    let grid = HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Four)
        .unwrap()
        .with_geometry(HexGeometry::SliceDice)
        .unwrap();
    let dec = DecMesh::from_hex_a3(&grid, 3, 2_000_000).unwrap();
    let params = TriskParams::earth_williamson(0.0).unwrap();
    let u0 = 2.0 * std::f64::consts::PI * params.radius_meters / (12.0 * 86_400.0);
    let state = dec
        .williamson2_state(&params, u0, 2.94e4 / params.gravity, 0.0)
        .unwrap();
    let estimate = dec.trisk_stable_dt(&state, &params).unwrap();
    // Reviewer's measurement on this case: dt = 3000 s runs 200 steps cleanly,
    // dt = 4000 s fails at step 11, so the limit lies in [3000, 4000) s.
    assert!(
        (4000.0 / 3.0..=3.0 * 3000.0).contains(&estimate),
        "estimate {estimate} s"
    );
    let mut s = state.clone();
    for _ in 0..50 {
        s = dec.trisk_step_rk4(&s, &params, 0.5 * estimate).unwrap();
    }
    assert!(s.h.iter().all(|h| h.is_finite() && *h > 0.0));

    // Invalid states are rejected, not estimated.
    let mut bad = state.clone();
    bad.h[0] = 0.0;
    assert!(matches!(
        dec.trisk_stable_dt(&bad, &params),
        Err(DecError::InvalidParameter(_))
    ));
    let short = TriskState {
        h: state.h[1..].to_vec(),
        u: state.u.clone(),
    };
    assert!(dec.trisk_stable_dt(&short, &params).is_err());
}
