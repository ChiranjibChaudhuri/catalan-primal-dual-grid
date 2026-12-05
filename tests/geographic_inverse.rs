use catalan_dggs::{
    Vec3,
    geographic::{Crs, Surface},
};

// Historical 60-step solver retained independently as a numerical regression
// oracle. Production is free to use a different inverse algorithm.
fn historical_geographic(p: Vec3) -> [f64; 2] {
    const E2: f64 = 0.0066943799901413165;
    fn q(s: f64) -> f64 {
        (1.0 - E2) * (s / (1.0 - E2 * s * s) + (E2.sqrt() * s).atanh() / E2.sqrt())
    }
    fn forward(phi: f64) -> f64 {
        let s = phi.sin().abs();
        let d = phi.cos().powi(2) / (1.0 + s);
        let difference = d * (1.0 + E2 * s) / (1.0 - E2 * s * s)
            + (1.0 - E2) * (E2.sqrt() * d / (1.0 - E2 * s)).atanh() / E2.sqrt();
        let qp = q(1.0);
        (qp - difference)
            .atan2((difference * (2.0 * qp - difference)).sqrt())
            .copysign(phi)
    }
    let p = p.normalize();
    let beta = p.z.atan2(p.x.hypot(p.y));
    let (mut lo, mut hi) = (-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if forward(mid) < beta {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    [((lo + hi) / 2.0).to_degrees(), p.y.atan2(p.x).to_degrees()]
}

#[test]
fn dense_geodetic_round_trips_preserve_latitude_and_dateline_axes() {
    let surface = Surface::Wgs84Authalic;
    for i in 0..=3600 {
        let latitude = -90.0 + f64::from(i) / 20.0;
        for longitude in [-180.0, -179.999999, -79.38, 0.0, 179.999999, 180.0] {
            let direction = surface.direction(latitude, longitude).unwrap();
            let result = surface.to_crs(Crs::Epsg4326, direction).unwrap();
            assert!(
                (result[0] - latitude).abs() < 2e-12,
                "{latitude},{longitude} -> {result:?}"
            );
            if latitude.abs() < 90.0 {
                assert!((result[1] - longitude).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn inverse_agrees_with_historical_bisection_across_hemispheres_and_poles() {
    let surface = Surface::Wgs84Authalic;
    let mut latitudes = (-1800..=1800)
        .map(|i| f64::from(i) / 20.0)
        .collect::<Vec<_>>();
    for sign in [-1.0, 1.0] {
        for gap in [1e-3, 1e-6, 1e-9, 1e-12, 1e-14] {
            latitudes.push(sign * (90.0 - gap));
        }
    }
    for latitude in latitudes {
        // Spherical directions supply beta directly rather than passing the
        // production geodetic forward transform to both sides of the oracle.
        let direction = Surface::Sphere { radius: 1.0 }
            .direction(latitude, 179.9999)
            .unwrap();
        let expected = historical_geographic(direction);
        let actual = surface.geographic(direction).unwrap();
        assert!(
            (actual[0] - expected[0]).abs() < 1e-12,
            "beta={latitude}: {actual:?} vs {expected:?}"
        );
        assert_eq!(actual[1].to_bits(), expected[1].to_bits());
    }
}

#[test]
fn extreme_unit_vectors_remain_finite_and_preserve_polar_accuracy() {
    for sign in [-1.0, 1.0] {
        for x in [0.0, 1e-300, 1e-100, 1e-16, 1e-12, 1e-8, 1e-4] {
            for direction in [
                Vec3::new(x, 0.0, sign).normalize(),
                Vec3::new(0.0, -x, sign).normalize(),
            ] {
                let actual = Surface::Wgs84Authalic.geographic(direction).unwrap();
                let expected = historical_geographic(direction);
                assert!(actual.iter().all(|v| v.is_finite()));
                assert!(
                    (actual[0] - expected[0]).abs() < 1e-12,
                    "{direction:?}: {actual:?} vs {expected:?}"
                );
                assert_eq!(actual[1].to_bits(), expected[1].to_bits());
            }
        }
    }
    for invalid in [Vec3::ZERO, Vec3::NAN, Vec3::new(f64::INFINITY, 0.0, 1.0)] {
        assert!(Surface::Wgs84Authalic.geographic(invalid).is_err());
    }
}
