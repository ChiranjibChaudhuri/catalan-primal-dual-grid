//! WGS84 geodesics against reference vectors generated once from the
//! `geographiclib` Python package (`scripts/make_geodesic_vectors.py`).
use catalan_dggs::{
    geodesic::{Ellipsoid, GeodesicError},
    geographic::{Crs, Surface},
    native::{Family, Limits, NativeError, NativeGrid},
};
use serde_json::Value;

const A: f64 = 6378137.0;
const F: f64 = 1.0 / 298.257223563;

struct InverseCase {
    category: String,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    s12: f64,
    azi1: f64,
    azi2: f64,
}

struct DirectCase {
    lat1: f64,
    lon1: f64,
    azi1: f64,
    s12: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
}

fn fixture() -> Value {
    let text = include_str!("fixtures/geodesic-wgs84-vectors.json");
    serde_json::from_str(text).expect("fixture parses")
}

/// Numbers are stored as decimal strings so that `f64::from_str` recovers the
/// exact value the reference was evaluated on.
fn numbers(row: &Value, skip: usize) -> Vec<f64> {
    row.as_array().unwrap()[skip..]
        .iter()
        .map(|v| v.as_str().unwrap().parse::<f64>().unwrap())
        .collect()
}

fn inverse_cases() -> Vec<InverseCase> {
    let f = fixture();
    assert_eq!(f["a"].as_str().unwrap().parse::<f64>().unwrap(), A);
    assert_eq!(f["f"].as_str().unwrap().parse::<f64>().unwrap(), F);
    f["inverse"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let x = numbers(row, 1);
            InverseCase {
                category: row[0].as_str().unwrap().to_string(),
                lat1: x[0],
                lon1: x[1],
                lat2: x[2],
                lon2: x[3],
                s12: x[4],
                azi1: x[5],
                azi2: x[6],
            }
        })
        .collect()
}

fn direct_cases() -> Vec<DirectCase> {
    fixture()["direct"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let x = numbers(row, 0);
            DirectCase {
                lat1: x[0],
                lon1: x[1],
                azi1: x[2],
                s12: x[3],
                lat2: x[4],
                lon2: x[5],
                azi2: x[6],
            }
        })
        .collect()
}

/// Signed difference of two angles in degrees, reduced to [-180, 180].
fn angle_diff(a: f64, b: f64) -> f64 {
    (a - b)
        .rem_euclid(360.0)
        .min(360.0 - (a - b).rem_euclid(360.0))
}

/// Separation of two nearby points in metres from the local metric of the
/// ellipsoid: meridional radius times the latitude difference and
/// prime-vertical radius times cos(latitude) times the longitude difference.
fn local_offset_m(lat_a: f64, lon_a: f64, lat_b: f64, lon_b: f64) -> f64 {
    let e2 = F * (2.0 - F);
    let phi = (0.5 * (lat_a + lat_b)).to_radians();
    let w = (1.0 - e2 * phi.sin().powi(2)).sqrt();
    let meridional = A * (1.0 - e2) / (w * w * w);
    let prime_vertical = A / w;
    let dlat = (lat_a - lat_b).to_radians();
    let dlon = angle_diff(lon_a, lon_b).to_radians();
    (meridional * dlat).hypot(prime_vertical * phi.cos() * dlon)
}

/// Meridian arc length from the equator to `lat` by composite Simpson
/// quadrature of the meridional radius (independent of the series).
fn meridian_arc(lat: f64) -> f64 {
    let e2 = F * (2.0 - F);
    let n = 20_000;
    let h = lat.to_radians() / n as f64;
    let m = |phi: f64| A * (1.0 - e2) / (1.0 - e2 * phi.sin().powi(2)).powf(1.5);
    let mut sum = m(0.0) + m(lat.to_radians());
    for i in 1..n {
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * m(i as f64 * h);
    }
    sum * h / 3.0
}

#[test]
fn wgs84_matches_the_constants_of_the_authalic_mapping() {
    let g = Ellipsoid::WGS84;
    assert_eq!(g.semi_major_m(), A);
    assert_eq!(g.flattening(), F);
    // `src/geographic.rs` uses e^2 = 0.0066943799901413165 and the authalic
    // radius of the same ellipsoid.
    assert!((F * (2.0 - F) - 0.0066943799901413165).abs() < 1e-18);
    assert_eq!(Ellipsoid::new(A, F).unwrap(), g);
}

#[test]
fn direct_lands_on_point_two_for_every_inverse_record() {
    let g = Ellipsoid::WGS84;
    let mut worst = (0.0_f64, String::new());
    let mut worst_azi = 0.0_f64;
    for c in inverse_cases() {
        let d = g.direct(c.lat1, c.lon1, c.azi1, c.s12).unwrap();
        let err = local_offset_m(d.latitude_deg, d.longitude_deg, c.lat2, c.lon2);
        // At a pole the arrival azimuth depends on the arrival longitude.
        if c.lat2.abs() != 90.0 {
            let azi = angle_diff(d.azimuth2_deg, c.azi2);
            worst_azi = worst_azi.max(azi);
            assert!(azi <= 1e-9, "{}: azimuth2 off by {azi} deg", c.category);
        }
        if err > worst.0 {
            worst = (
                err,
                format!("{} {:?}", c.category, (c.lat1, c.lon1, c.lat2, c.lon2)),
            );
        }
        assert!(
            err <= 1e-7,
            "{}: direct({}, {}, {}, {}) misses point 2 by {err} m",
            c.category,
            c.lat1,
            c.lon1,
            c.azi1,
            c.s12
        );
    }
    println!(
        "largest direct miss over inverse records: {:e} m ({}); azimuth2 {worst_azi:e} deg",
        worst.0, worst.1
    );
}

#[test]
fn direct_matches_reference_direct_solutions() {
    let g = Ellipsoid::WGS84;
    let (mut worst_pos, mut worst_azi) = (0.0_f64, 0.0_f64);
    for c in direct_cases() {
        let d = g.direct(c.lat1, c.lon1, c.azi1, c.s12).unwrap();
        let err = local_offset_m(d.latitude_deg, d.longitude_deg, c.lat2, c.lon2);
        let azi = angle_diff(d.azimuth2_deg, c.azi2);
        worst_pos = worst_pos.max(err);
        worst_azi = worst_azi.max(azi);
        assert!(
            err <= 1e-7,
            "direct {:?} misses by {err} m",
            (c.lat1, c.lon1, c.azi1, c.s12)
        );
        assert!(
            azi <= 1e-9,
            "direct {:?} azimuth off by {azi} deg",
            (c.lat1, c.lon1, c.azi1, c.s12)
        );
        assert!(d.azimuth2_deg > -180.0 && d.azimuth2_deg <= 180.0);
        assert!(d.longitude_deg > -180.0 && d.longitude_deg <= 180.0);
    }
    println!(
        "direct records: largest miss {worst_pos:e} m, largest azimuth error {worst_azi:e} deg"
    );
}

#[test]
fn direct_with_zero_distance_returns_the_start() {
    let g = Ellipsoid::WGS84;
    for (lat, lon, azi) in [
        (12.5, -45.25, 33.0),
        (-90.0, 10.0, 0.0),
        (0.0, 180.0, -90.0),
        (89.0, 0.0, 180.0),
    ] {
        let d = g.direct(lat, lon, azi, 0.0).unwrap();
        assert_eq!(d.latitude_deg, lat);
        assert_eq!(angle_diff(d.longitude_deg, lon), 0.0);
        assert_eq!(angle_diff(d.azimuth2_deg, azi), 0.0);
    }
}

#[test]
fn meridional_line_over_a_pole_flips_longitude() {
    let g = Ellipsoid::WGS84;
    let to_pole = meridian_arc(90.0) - meridian_arc(80.0);
    for (lon, flipped) in [(10.0, -170.0), (-100.0, 80.0), (180.0, 0.0)] {
        let d = g.direct(80.0, lon, 0.0, to_pole + 1_000_000.0).unwrap();
        assert!(
            angle_diff(d.longitude_deg, flipped) < 1e-12,
            "{lon} -> {}",
            d.longitude_deg
        );
        assert!(angle_diff(d.azimuth2_deg, 180.0) < 1e-12);
        // 1,000 km past the pole along the opposite meridian.
        let past = meridian_arc(90.0) - meridian_arc(d.latitude_deg);
        assert!((past - 1_000_000.0).abs() < 1e-6, "{past}");
        // The same line southwards over the south pole.
        let d = g.direct(-80.0, lon, 180.0, to_pole + 1_000_000.0).unwrap();
        assert!(angle_diff(d.longitude_deg, flipped) < 1e-12);
        assert!(angle_diff(d.azimuth2_deg, 0.0) < 1e-12);
        assert!((meridian_arc(90.0) + meridian_arc(d.latitude_deg) - 1_000_000.0).abs() < 1e-6);
    }
}

#[test]
fn direct_rejects_invalid_input() {
    let g = Ellipsoid::WGS84;
    for (lat, lon, azi, s) in [
        (90.5, 0.0, 0.0, 1.0),
        (-91.0, 0.0, 0.0, 1.0),
        (f64::NAN, 0.0, 0.0, 1.0),
        (0.0, f64::INFINITY, 0.0, 1.0),
        (0.0, f64::NAN, 0.0, 1.0),
        (0.0, 0.0, f64::NAN, 1.0),
        (0.0, 0.0, f64::NEG_INFINITY, 1.0),
        (0.0, 0.0, 0.0, f64::INFINITY),
        (0.0, 0.0, 0.0, f64::NAN),
    ] {
        assert!(
            g.direct(lat, lon, azi, s).is_err(),
            "{:?}",
            (lat, lon, azi, s)
        );
    }
    // A negative distance travels backwards along the same geodesic.
    let back = g.direct(10.0, 20.0, 30.0, -5_000.0).unwrap();
    let fwd = g
        .direct(
            back.latitude_deg,
            back.longitude_deg,
            back.azimuth2_deg,
            5_000.0,
        )
        .unwrap();
    assert!(local_offset_m(fwd.latitude_deg, fwd.longitude_deg, 10.0, 20.0) < 1e-8);
}

#[test]
fn ellipsoid_new_validates_its_parameters() {
    for (a, f) in [
        (0.0, F),
        (-1.0, F),
        (f64::INFINITY, F),
        (f64::NAN, F),
        (A, -1e-9),
        (A, 0.0201),
        (A, f64::NAN),
        (A, f64::INFINITY),
    ] {
        assert!(
            matches!(Ellipsoid::new(a, f), Err(GeodesicError::Ellipsoid)),
            "{a} {f}"
        );
    }
    assert!(Ellipsoid::new(1.0, 0.0).is_ok());
    assert!(Ellipsoid::new(A, 0.02).is_ok());
    // On a sphere the direct problem follows the great circle.
    let sphere = Ellipsoid::new(1.0, 0.0).unwrap();
    let d = sphere
        .direct(0.0, 0.0, 90.0, std::f64::consts::FRAC_PI_2)
        .unwrap();
    assert!(d.latitude_deg.abs() < 1e-14 && (d.longitude_deg - 90.0).abs() < 1e-12);
}

/// Angle in degrees between the directions of two geodetic positions, used
/// only to classify a pair as near-coincident or near-antipodal.
fn separation_deg(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let v = |lat: f64, lon: f64| {
        let (p, l) = (lat.to_radians(), lon.to_radians());
        [p.cos() * l.cos(), p.cos() * l.sin(), p.sin()]
    };
    let (a, b) = (v(lat1, lon1), v(lat2, lon2));
    let cross = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    (cross[0].hypot(cross[1]).hypot(cross[2]))
        .atan2(dot)
        .to_degrees()
}

/// Azimuths are ill-conditioned within 1e-6 degrees of coincident or
/// antipodal; there the test checks that `direct` reaches point 2 instead.
fn azimuth_ill_conditioned(c: &InverseCase) -> bool {
    let s = separation_deg(c.lat1, c.lon1, c.lat2, c.lon2);
    s <= 1e-6 || s >= 180.0 - 1e-6
}

#[test]
fn inverse_matches_the_reference_on_every_record() {
    let g = Ellipsoid::WGS84;
    let (mut worst_s, mut worst_azi, mut worst_land) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut most_iterations = 0;
    let mut ill = 0;
    let (mut resolution_limited, mut worst_lateral) = (0, 0.0_f64);
    let (mut longest_limited, mut worst_long) = (0.0_f64, 0.0_f64);
    for c in inverse_cases() {
        let (r, iterations) = g
            .inverse_with_iterations(c.lat1, c.lon1, c.lat2, c.lon2)
            .unwrap();
        let label = format!("{} {:?}", c.category, (c.lat1, c.lon1, c.lat2, c.lon2));
        assert!(
            iterations < Ellipsoid::INVERSE_ITERATION_CAP,
            "{label}: iteration cap reached"
        );
        most_iterations = most_iterations.max(iterations);
        let ds = (r.distance_m - c.s12).abs();
        worst_s = worst_s.max(ds);
        assert!(
            ds <= 1e-7,
            "{label}: distance {} vs {} ({ds} m)",
            r.distance_m,
            c.s12
        );
        for azi in [r.azimuth1_deg, r.azimuth2_deg] {
            assert!(azi > -180.0 && azi <= 180.0, "{label}: azimuth {azi}");
        }
        if azimuth_ill_conditioned(&c) {
            ill += 1;
            let d = g
                .direct(c.lat1, c.lon1, r.azimuth1_deg, r.distance_m)
                .unwrap();
            let miss = local_offset_m(d.latitude_deg, d.longitude_deg, c.lat2, c.lon2);
            worst_land = worst_land.max(miss);
            assert!(
                miss <= 1e-7,
                "{label}: direct from azimuth1 misses by {miss} m"
            );
        } else {
            let e1 = angle_diff(r.azimuth1_deg, c.azi1);
            let e2 = angle_diff(r.azimuth2_deg, c.azi2);
            let e = e1.max(e2);
            worst_azi = worst_azi.max(e);
            // On lines shorter than about 100 m, 1e-9 deg is below what
            // double precision resolves: one rounding of an input coordinate
            // (about a nanometre on the Earth) turns the azimuth by more, in
            // the reference as well as here (checked against a 40-digit
            // integration of the geodesic equations for sub-metre pairs).
            // There the azimuth difference is bounded instead by the sideways
            // displacement it causes at point 2: at most 1e-8 m.
            let lateral = e.to_radians() * c.s12;
            if e > 1e-9 {
                resolution_limited += 1;
                worst_lateral = worst_lateral.max(lateral);
                longest_limited = longest_limited.max(c.s12);
            }
            if c.s12 >= 1000.0 {
                worst_long = worst_long.max(e);
            }
            assert!(
                e <= 1e-9 || lateral <= 1e-8,
                "{label}: azimuths ({}, {}) vs ({}, {})",
                r.azimuth1_deg,
                r.azimuth2_deg,
                c.azi1,
                c.azi2
            );
        }
    }
    println!(
        "inverse: largest distance error {worst_s:e} m; largest azimuth error {worst_azi:e} deg"
    );
    println!(
        "  {resolution_limited} pairs (all shorter than {longest_limited:.1} m) exceed 1e-9 deg, \
         at most {worst_lateral:e} m sideways; lines of 1 km or more agree within {worst_long:e} deg"
    );
    println!(
        "  {ill} ill-conditioned pairs land within {worst_land:e} m; \
         at most {most_iterations} evaluations of the longitude equation"
    );
}

#[test]
fn inverse_is_symmetric_and_zero_on_identical_points() {
    let g = Ellipsoid::WGS84;
    for c in inverse_cases() {
        let ab = g.inverse(c.lat1, c.lon1, c.lat2, c.lon2).unwrap();
        let ba = g.inverse(c.lat2, c.lon2, c.lat1, c.lon1).unwrap();
        assert!(
            (ab.distance_m - ba.distance_m).abs() <= 1e-9,
            "{} {:?}: {} vs {}",
            c.category,
            (c.lat1, c.lon1, c.lat2, c.lon2),
            ab.distance_m,
            ba.distance_m
        );
        let same = g.inverse(c.lat1, c.lon1, c.lat1, c.lon1).unwrap();
        assert_eq!(same.distance_m, 0.0);
    }
    // Longitudes 360 degrees apart name the same point.
    assert_eq!(
        g.inverse(10.0, -170.0, 10.0, 190.0).unwrap().distance_m,
        0.0
    );
    // Coincident points: both azimuths point along the meridian, 0 (north)
    // south of the equator and 180 (south) on or north of it.
    for (lat, azi) in [
        (-30.0, 0.0),
        (0.0, 180.0),
        (45.0, 180.0),
        (90.0, 180.0),
        (-90.0, 0.0),
    ] {
        let r = g.inverse(lat, 5.0, lat, 5.0).unwrap();
        assert_eq!((r.azimuth1_deg, r.azimuth2_deg), (azi, azi), "{lat}");
    }
}

#[test]
fn inverse_conventions_at_poles_and_equatorial_antipodes() {
    let g = Ellipsoid::WGS84;
    let half_meridian = 2.0 * meridian_arc(90.0);
    // Antipodes on the equator: two shortest paths; the one over the north
    // pole is returned.
    for (lon1, lon2) in [(0.0, 180.0), (0.0, -180.0), (-30.0, 150.0), (100.0, -80.0)] {
        let r = g.inverse(0.0, lon1, 0.0, lon2).unwrap();
        assert!((r.distance_m - half_meridian).abs() < 1e-6);
        assert_eq!(
            (r.azimuth1_deg, r.azimuth2_deg),
            (0.0, 180.0),
            "{lon1} {lon2}"
        );
    }
    // A pole is the limit along the given meridian: from the north pole at
    // longitude 0, azimuth 180 runs down meridian 0 and 90 down meridian 90.
    let r = g.inverse(90.0, 0.0, 0.0, 0.0).unwrap();
    assert_eq!(r.azimuth1_deg, 180.0);
    assert!((r.distance_m - half_meridian / 2.0).abs() < 1e-6);
    assert!(angle_diff(g.inverse(90.0, 0.0, 0.0, 90.0).unwrap().azimuth1_deg, 90.0) < 1e-12);
    // From the south pole azimuth 0 runs up the given meridian.
    assert_eq!(
        g.inverse(-90.0, 40.0, 10.0, 40.0).unwrap().azimuth1_deg,
        0.0
    );
    assert!(
        angle_diff(
            g.inverse(-90.0, 40.0, 10.0, 130.0).unwrap().azimuth1_deg,
            90.0
        ) < 1e-12
    );
    // The longitude difference across the antimeridian is formed exactly.
    let x = 180.0 - 2f64.powi(-40);
    let r = g.inverse(0.0, x, 0.0, -x).unwrap();
    assert_eq!(r.distance_m, A * 2f64.powi(-39).to_radians());
    assert_eq!((r.azimuth1_deg, r.azimuth2_deg), (90.0, 90.0));
}

/// Dense scan of nearly antipodal pairs, where Vincenty's method fails to
/// converge, on WGS84 and on the flattest ellipsoid allowed: the iteration
/// stays well inside its cap and `direct` from the result reaches point 2.
#[test]
fn near_antipodal_scan_terminates_and_lands() {
    for g in [Ellipsoid::WGS84, Ellipsoid::new(A, 0.02).unwrap()] {
        let mut most = 0;
        for i in 0..=40 {
            let lat1 = -90.0 + 4.5 * i as f64;
            for dlat in [-0.5, -1e-3, -1e-7, 0.0, 1e-7, 1e-3, 0.5] {
                for dlon in [0.0, 1e-9, 1e-5, 0.01, 0.1, 0.3, 0.7, 1.0, 2.0] {
                    let (lat2, lon2) = ((-lat1 + dlat).clamp(-90.0, 90.0), 180.0 - dlon);
                    let (r, n) = g.inverse_with_iterations(lat1, 0.0, lat2, lon2).unwrap();
                    most = most.max(n);
                    let d = g.direct(lat1, 0.0, r.azimuth1_deg, r.distance_m).unwrap();
                    let phi = d.latitude_deg.to_radians();
                    let miss = (d.latitude_deg - lat2)
                        .to_radians()
                        .hypot(angle_diff(d.longitude_deg, lon2).to_radians() * phi.cos())
                        * A;
                    // The order-6 series are exact to rounding for WGS84 only.
                    let tolerance = if g.flattening() > 0.01 { 1e-3 } else { 1e-7 };
                    assert!(miss < tolerance, "{lat1} {lat2} {lon2}: {miss} m");
                }
            }
        }
        assert!(most < 40, "{} evaluations", most);
        println!(
            "near-antipodal scan, f = {}: at most {most} evaluations",
            g.flattening()
        );
    }
}

#[test]
fn inverse_rejects_invalid_input() {
    let g = Ellipsoid::WGS84;
    for (lat1, lon1, lat2, lon2) in [
        (90.000001, 0.0, 0.0, 0.0),
        (0.0, 0.0, -90.5, 0.0),
        (f64::NAN, 0.0, 0.0, 0.0),
        (0.0, f64::NAN, 0.0, 0.0),
        (0.0, 0.0, f64::INFINITY, 0.0),
        (0.0, 0.0, 0.0, f64::NEG_INFINITY),
    ] {
        assert!(
            g.inverse(lat1, lon1, lat2, lon2).is_err(),
            "{lat1} {lon1} {lat2} {lon2}"
        );
    }
}

#[test]
fn direct_and_inverse_round_trip() {
    let g = Ellipsoid::WGS84;
    for c in direct_cases() {
        let d = g.direct(c.lat1, c.lon1, c.azi1, c.s12).unwrap();
        let r = g
            .inverse(c.lat1, c.lon1, d.latitude_deg, d.longitude_deg)
            .unwrap();
        // Up to about half a meridian the geodesic is the shortest path, so
        // the inverse recovers its distance and azimuth; beyond, it finds a
        // shorter one.
        if c.s12 < 1.9e7 {
            assert!(
                (r.distance_m - c.s12).abs() <= 1e-7,
                "{} vs {}",
                r.distance_m,
                c.s12
            );
            assert!(angle_diff(r.azimuth1_deg, c.azi1) <= 1e-9);
        } else {
            assert!(r.distance_m <= c.s12 + 1e-7);
        }
        let back = g
            .direct(c.lat1, c.lon1, r.azimuth1_deg, r.distance_m)
            .unwrap();
        let miss = local_offset_m(
            back.latitude_deg,
            back.longitude_deg,
            d.latitude_deg,
            d.longitude_deg,
        );
        assert!(miss <= 1e-7, "{miss}");
    }
}

#[test]
fn inverse_timing() {
    let g = Ellipsoid::WGS84;
    let cases = inverse_cases();
    let rounds = 20;
    let start = std::time::Instant::now();
    let mut total = 0.0_f64;
    for _ in 0..rounds {
        for c in &cases {
            total += g
                .inverse(c.lat1, c.lon1, c.lat2, c.lon2)
                .unwrap()
                .distance_m;
        }
    }
    let per_call = start.elapsed().as_secs_f64() / (rounds * cases.len()) as f64;
    assert!(total.is_finite());
    println!(
        "inverse: {:.3} us per call over the fixture",
        per_call * 1e6
    );
}

fn wgs84_grid() -> NativeGrid {
    NativeGrid::primal_dual(Family::Hexagon4, Surface::Wgs84Authalic, Limits::default()).unwrap()
}

#[test]
fn geodesic_between_uses_the_geodetic_centres() {
    let g = wgs84_grid();
    let e = Ellipsoid::WGS84;
    let points = [
        [51.5, -0.1],
        [-33.9, 18.4],
        [35.7, 139.7],
        [-89.0, 0.0],
        [0.0, 179.9],
    ];
    for level in [0, 3, 7] {
        for p in points {
            for q in points {
                let (a, b) = (
                    g.zone_from_crs(level, Crs::Epsg4326, p).unwrap(),
                    g.zone_from_crs(level, Crs::Epsg4326, q).unwrap(),
                );
                let [lat1, lon1] = g.zone_center_crs(a, Crs::Epsg4326).unwrap();
                let [lat2, lon2] = g.zone_center_crs(b, Crs::Epsg4326).unwrap();
                assert_eq!(
                    g.geodesic_between(a, b).unwrap(),
                    e.inverse(lat1, lon1, lat2, lon2).unwrap()
                );
            }
        }
    }
    let sphere = NativeGrid::primal_dual(
        Family::Hexagon4,
        Surface::Sphere {
            radius: 6371007.180918474,
        },
        Limits::default(),
    )
    .unwrap();
    let z = sphere
        .zone_from_crs(2, Crs::Epsg4326, [10.0, 10.0])
        .unwrap();
    assert!(matches!(
        sphere.geodesic_between(z, z),
        Err(NativeError::Parameter(_))
    ));
}

fn mbd(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args(args)
        .output()
        .unwrap()
}

fn mbd_json(args: &[&str]) -> Value {
    let out = mbd(args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn cli_geodesic_between_coordinates_and_zones() {
    let e = Ellipsoid::WGS84;
    // Coordinates, in the order of --crs.
    let v = mbd_json(&["geodesic", "51.5,-0.1", "-33.9,18.4"]);
    let r = e.inverse(51.5, -0.1, -33.9, 18.4).unwrap();
    // JSON parsing here may round the last bit, hence the tolerances.
    assert!((v["distanceMeters"].as_f64().unwrap() - r.distance_m).abs() < 1e-8);
    assert!((v["azimuth1"].as_f64().unwrap() - r.azimuth1_deg).abs() < 1e-12);
    assert!((v["azimuth2"].as_f64().unwrap() - r.azimuth2_deg).abs() < 1e-12);
    let crs84 = mbd_json(&["--crs", "OGC:CRS84", "geodesic", "-0.1,51.5", "18.4,-33.9"]);
    assert_eq!(crs84, v);
    // The authalic-sphere great circle, for comparison: within 0.34 percent.
    let sphere = v["authalicSphereDistanceMeters"].as_f64().unwrap();
    let (p, q) = (
        Surface::Wgs84Authalic.direction(51.5, -0.1).unwrap(),
        Surface::Wgs84Authalic.direction(-33.9, 18.4).unwrap(),
    );
    let expected = p.cross(q).length().atan2(p.dot(q)) * Surface::Wgs84Authalic.radius();
    assert!((sphere - expected).abs() < 1e-6, "{sphere} {expected}");
    assert!((sphere / r.distance_m - 1.0).abs() < 0.0034);

    // Zone IDs: the same as the coordinates of their centres.
    let a = mbd_json(&["zone", "51.5,-0.1", "5"])["zoneId"]
        .as_str()
        .unwrap()
        .to_string();
    let b = mbd_json(&["zone", "-33.9,18.4", "5"])["zoneId"]
        .as_str()
        .unwrap()
        .to_string();
    let z = mbd_json(&["geodesic", &a, &b]);
    let centre = |id: &str| {
        let c = &mbd_json(&["info", id])["center"];
        format!("{},{}", c[0].as_f64().unwrap(), c[1].as_f64().unwrap())
    };
    let c = mbd_json(&["geodesic", &centre(&a), &centre(&b)]);
    for key in ["distanceMeters", "authalicSphereDistanceMeters"] {
        assert!((z[key].as_f64().unwrap() - c[key].as_f64().unwrap()).abs() < 1e-6);
    }
    for key in ["azimuth1", "azimuth2"] {
        assert!(angle_diff(z[key].as_f64().unwrap(), c[key].as_f64().unwrap()) < 1e-9);
    }

    // Errors: mixed operands, a plain sphere, bad coordinates, wrong count.
    for args in [
        &["geodesic", &a, "10,20"][..],
        &["--surface", "sphere", "geodesic", "1,2", "3,4"],
        &["--surface", "sphere", "geodesic", &a, &b],
        &["geodesic", "91,0", "0,0"],
        &["geodesic", "1,2,3", "0,0"],
        &["geodesic", "1,2"],
        &["geodesic", "1,2", "3,4", "--level", "3"],
    ] {
        let out = mbd(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(String::from_utf8_lossy(&out.stderr).starts_with("mbd: "));
    }
    let help = String::from_utf8(mbd(&["--help"]).stdout).unwrap();
    assert!(help.lines().any(|l| l.starts_with("geodesic A B ")));
}
