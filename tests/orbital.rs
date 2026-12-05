use catalan_dggs::Vec3;
use catalan_dggs::analytic_base::pentakis_seed;
use catalan_dggs::geographic::Surface;
use catalan_dggs::hex_a3::{Aperture, HexA3, HexGeometry};
use catalan_dggs::orbital::{
    AltitudeShell, CorridorConflict, EARTH_EQ_RADIUS_M, EARTH_J2, EARTH_MU_M3_S2,
    EARTH_OMEGA_RAD_S, EARTH_RADIUS_M, KeplerianOrbit, KeyInterval, OrbitalError, RevisitHit,
    SUN_SYNC_RAAN_RATE_RAD_S, SwathCoverOptions, UavCorridor, UavWaypoint, WalkerConstellation,
    cover_swath_4d, cover_target_cap_4d, cover_uav_corridor_4d, detect_corridor_conflicts,
    handover_schedule, intersect_intervals, interval_set_intersects, normalize_intervals,
    payload_stride, revisit_windows, solve_kepler, try_detect_corridor_conflicts, union_intervals,
};
use catalan_dggs::polyhedra::icosahedron;
use catalan_dggs::spatiotemporal::{
    CellKind, SFC_TO_FACE, SpacetimeConfig, SpacetimeCurve, SpacetimeKey, SpacetimeRegime,
};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

fn pentakis_a4() -> HexA3 {
    HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Four)
        .unwrap()
        .with_geometry(HexGeometry::SliceDice)
        .unwrap()
}

/// Deterministic SplitMix64 PRNG (zero external dev dependencies).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn gen_range(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            0
        } else {
            self.next_u64() % bound
        }
    }
}

/// Independent brute-force geometric visibility oracle stepping uniformly at `dt_oracle`.
fn direct_visibility_oracle(
    orbits: &[KeplerianOrbit],
    target_center: Vec3,
    target_radius_rad: f64,
    t_start_s: f64,
    t_end_s: f64,
    dt_oracle: f64,
) -> Vec<(usize, f64, f64, f64)> {
    let center = target_center.normalize();
    let n_steps = ((t_end_s - t_start_s) / dt_oracle).ceil() as usize;
    let mut passes = Vec::new();

    for (sat_id, orbit) in orbits.iter().enumerate() {
        let mut in_pass = false;
        let mut start_s = 0.0;
        let mut min_off = f64::INFINITY;
        let mut last_vis_t = 0.0;

        for k in 0..=n_steps {
            let t = (t_start_s + (k as f64) * dt_oracle).min(t_end_s);
            let st = orbit.propagate_ecef(t).unwrap();
            let theta = st
                .subsatellite_unit
                .cross(center)
                .length()
                .atan2(st.subsatellite_unit.dot(center));
            let visible = theta <= st.earth_central_swath_rad + target_radius_rad;
            if visible {
                let theta_eff = (theta - target_radius_rad).max(0.0);
                let r = st.position_m.length();
                let off_nadir =
                    (EARTH_RADIUS_M * theta_eff.sin()).atan2(r - EARTH_RADIUS_M * theta_eff.cos());
                if !in_pass {
                    in_pass = true;
                    start_s = t;
                    min_off = off_nadir;
                } else {
                    min_off = min_off.min(off_nadir);
                }
                last_vis_t = t;
            } else if in_pass {
                passes.push((sat_id, start_s, last_vis_t, min_off));
                in_pass = false;
            }
        }
        if in_pass {
            passes.push((sat_id, start_s, last_vis_t, min_off));
        }
    }

    passes.sort_by(|a, b| {
        a.1.total_cmp(&b.1)
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    passes
}

// =============================================================================
// 1. Keplerian + J2 Physics Accuracy Tests
// =============================================================================

#[test]
fn keplerian_iss_period_and_swath_geometry() {
    let iss = KeplerianOrbit::circular_leo(408_000.0, 51.64, 0.0, 0.0, 35.0).unwrap();
    assert!((iss.semi_major_axis_m - (EARTH_EQ_RADIUS_M + 408_000.0)).abs() < 1e-9);
    let period_min = iss.orbital_period_s() / 60.0;
    assert!(
        (period_min - 92.724).abs() < 0.05,
        "ISS period at 408 km expected ~92.72 min, got {period_min:.4} min"
    );

    let st0 = iss.propagate_ecef(0.0).unwrap();
    assert!((st0.altitude_m - 408_000.0).abs() < 1e-6);
    assert!((st0.subsatellite_unit.length() - 1.0).abs() < 1e-14);

    // Exact spherical Earth-central half-swath angle: lambda = asin((r/R_E)*sin(eta)) - eta.
    let r = st0.position_m.length();
    let eta = 35.0_f64.to_radians();
    let expected_lambda = ((r / EARTH_RADIUS_M) * eta.sin()).asin() - eta;
    assert!((st0.earth_central_swath_rad - expected_lambda).abs() < 1e-15);

    // Verify off-nadir / elevation identity right at the swath edge.
    let edge_dir = Vec3::new(
        st0.earth_central_swath_rad.cos(),
        st0.earth_central_swath_rad.sin(),
        0.0,
    );
    // st0 is at (+X, 0, 0) since raan = 0, argp = 0, phase = 0, t = 0.
    assert!((st0.subsatellite_unit - Vec3::X).length() < 1e-14);
    let edge_off_nadir = st0.off_nadir_angle_rad(edge_dir);
    assert!((edge_off_nadir - eta).abs() < 1e-13);
    let edge_elev = st0.elevation_angle_rad(edge_dir);
    assert!(edge_elev > 0.0 && edge_elev < FRAC_PI_2);

    // Wide cone exceeding Earth's limb clamps cleanly to horizon angle acos(R_E / r).
    let wide = KeplerianOrbit::circular_leo(700_000.0, 53.0, 0.0, 0.0, 80.0).unwrap();
    let st_wide = wide.propagate_ecef(0.0).unwrap();
    let horizon = (EARTH_RADIUS_M / st_wide.position_m.length()).acos();
    assert!((st_wide.earth_central_swath_rad - horizon).abs() < 1e-15);
}

#[test]
fn sun_synchronous_700km_inclination_and_j2_precession_exact() {
    let sso = KeplerianOrbit::sun_synchronous(700_000.0, 10.5, 0.0, 30.0).unwrap();
    let inc_deg = sso.inclination_rad.to_degrees();
    assert!(
        (inc_deg - 98.188).abs() < 0.02,
        "700 km SSO inclination expected ~98.19 deg, got {inc_deg:.5} deg"
    );

    let (raan_dot, _argp_dot, _m_dot) = sso.j2_rates();
    let raan_deg_per_day = raan_dot.to_degrees() * 86_400.0;
    let target_deg_per_day = SUN_SYNC_RAAN_RATE_RAD_S.to_degrees() * 86_400.0;
    assert!(
        (raan_deg_per_day - 0.985647).abs() < 1e-4,
        "SSO nodal precession expected +0.9856 deg/day, got {raan_deg_per_day:.6} deg/day"
    );
    assert!(
        (raan_deg_per_day - target_deg_per_day).abs() < 1e-12,
        "analytical J2 rate must match target sun-sync rate to machine precision"
    );

    // Molniya critical inclination (~63.4349488 deg): apsidal drift omega_dot == 0.
    let crit_inc = (1.0_f64 / 5.0).sqrt().acos();
    let molniya = KeplerianOrbit::new(
        26_560_000.0,
        0.74,
        crit_inc,
        0.0,
        270.0_f64.to_radians(),
        0.0,
        0.0,
        15.0_f64.to_radians(),
    )
    .unwrap();
    let (_, omega_dot, _) = molniya.j2_rates();
    assert!(omega_dot.abs() < 1e-18, "omega_dot={omega_dot}");
}

#[test]
fn eccentric_kepler_equation_residual_and_ecef_rotation() {
    for &ecc in &[0.0, 0.01, 0.25, 0.5, 0.74, 0.9, 0.985] {
        for k in -40..=40 {
            let m_in = (k as f64) * 0.43;
            let e_anom = solve_kepler(m_in, ecc).unwrap();
            let m_reduced = (m_in + PI).rem_euclid(TAU) - PI;
            let residual = (e_anom - ecc * e_anom.sin() - m_reduced).abs();
            assert!(
                residual < 1e-14,
                "Kepler residual {residual:.3e} exceeded 1e-14 at e={ecc}, M={m_in}"
            );
        }
    }

    // Propagate a Molniya-like eccentric orbit and verify radial bounds r_p <= r <= r_a.
    let a = 26_560_000.0;
    let e = 0.72;
    let orb = KeplerianOrbit::new(a, e, 1.1, 0.5, 4.7, 0.2, 0.0, 0.2).unwrap();
    let r_p = a * (1.0 - e);
    let r_a = a * (1.0 + e);
    for step in 0..200 {
        let t = (step as f64) * 200.0;
        let st = orb.propagate_ecef(t).unwrap();
        let r = st.position_m.length();
        assert!(
            r >= r_p - 1e-6 && r <= r_a + 1e-6,
            "r={r} outside [{r_p}, {r_a}] at t={t}"
        );
    }

    // Verify ECI -> ECEF Earth rotation on a zero-inclination GEO orbit:
    // stationary longitude (neglecting tiny J2 at GEO) matches expected Earth rotation direction.
    let geo_a = (EARTH_MU_M3_S2 / (EARTH_OMEGA_RAD_S * EARTH_OMEGA_RAD_S)).cbrt();
    let geo = KeplerianOrbit::new(geo_a, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1).unwrap();
    let st_0 = geo.propagate_ecef(0.0).unwrap();
    let st_6h = geo.propagate_ecef(21_600.0).unwrap();
    // Over 6 hours, J2 equatorial mean motion drift is tiny (<0.01 deg), so GEO stays near +X.
    let drift_deg = st_0
        .subsatellite_unit
        .cross(st_6h.subsatellite_unit)
        .length()
        .atan2(st_0.subsatellite_unit.dot(st_6h.subsatellite_unit))
        .to_degrees();
    assert!(
        drift_deg < 0.05,
        "GEO ECEF drift over 6h expected <0.05 deg (small J2), got {drift_deg:.5} deg"
    );
    let (_, _, geo_m_dot) = geo.j2_rates();
    let expected_geo_m_dot =
        1.5 * geo.mean_motion_rad_s() * EARTH_J2 * (EARTH_EQ_RADIUS_M / geo_a).powi(2);
    assert!((geo_m_dot - expected_geo_m_dot).abs() < 1e-18);
}

#[test]
fn invalid_orbits_and_walker_parameters_rejected() {
    assert!(matches!(
        KeplerianOrbit::new(7_000_000.0, -0.01, 0.5, 0.0, 0.0, 0.0, 0.0, 0.3),
        Err(OrbitalError::InvalidOrbit(_))
    ));
    assert!(matches!(
        KeplerianOrbit::new(7_000_000.0, 0.99, 0.5, 0.0, 0.0, 0.0, 0.0, 0.3),
        Err(OrbitalError::InvalidOrbit(_))
    ));
    // Perigee dips below Earth equatorial radius: a = 7_000 km, e = 0.2 -> r_p = 5_600 km < R_eq.
    assert!(matches!(
        KeplerianOrbit::new(7_000_000.0, 0.2, 0.5, 0.0, 0.0, 0.0, 0.0, 0.3),
        Err(OrbitalError::InvalidOrbit(_))
    ));
    assert!(matches!(
        KeplerianOrbit::circular_leo(0.0, 53.0, 0.0, 0.0, 30.0),
        Err(OrbitalError::InvalidOrbit(_))
    ));
    assert!(matches!(
        KeplerianOrbit::circular_leo(500_000.0, 181.0, 0.0, 0.0, 30.0),
        Err(OrbitalError::InvalidOrbit(_))
    ));
    assert!(matches!(
        KeplerianOrbit::circular_leo(500_000.0, 53.0, 0.0, 0.0, 90.0),
        Err(OrbitalError::InvalidOrbit(_))
    ));
    assert!(matches!(
        KeplerianOrbit::circular_leo(f64::NAN, 53.0, 0.0, 0.0, 30.0),
        Err(OrbitalError::InvalidOrbit(_))
    ));
    // Sun-synchronous impossible above ~5974 km (|cos i| > 1).
    assert!(matches!(
        KeplerianOrbit::sun_synchronous(7_000_000.0, 10.5, 0.0, 30.0),
        Err(OrbitalError::InvalidOrbit(_))
    ));
    assert!(matches!(
        KeplerianOrbit::sun_synchronous(700_000.0, 25.0, 0.0, 30.0),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        WalkerConstellation::walker_delta(0, 3, 1, 550_000.0, 53.0, 30.0),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        WalkerConstellation::walker_delta(10, 3, 1, 550_000.0, 53.0, 30.0),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        WalkerConstellation::walker_delta(12, 3, 3, 550_000.0, 53.0, 30.0),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        solve_kepler(f64::INFINITY, 0.1),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        solve_kepler(0.5, 0.995),
        Err(OrbitalError::InvalidOrbit(_))
    ));
}

// =============================================================================
// 2. KeyInterval Algebra & u128::MAX Overflow Safety Tests
// =============================================================================

#[test]
fn key_interval_normalization_and_u128_max_overflow_safety() {
    assert!(matches!(
        KeyInterval::new(SpacetimeKey(10), SpacetimeKey(9)),
        Err(OrbitalError::InvalidParameter(_))
    ));

    // Overlapping, adjacent, out-of-order, and malformed inverted intervals.
    let raw = vec![
        KeyInterval {
            start: SpacetimeKey(20),
            end: SpacetimeKey(15), // inverted -> ignored safely
        },
        KeyInterval::new(SpacetimeKey(11), SpacetimeKey(15)).unwrap(),
        KeyInterval::new(SpacetimeKey(5), SpacetimeKey(10)).unwrap(),
        KeyInterval::new(SpacetimeKey(18), SpacetimeKey(20)).unwrap(),
        KeyInterval::new(SpacetimeKey(7), SpacetimeKey(9)).unwrap(),
    ];
    let norm0 = normalize_intervals(raw.clone(), 0);
    assert_eq!(
        norm0,
        vec![
            KeyInterval::new(SpacetimeKey(5), SpacetimeKey(15)).unwrap(),
            KeyInterval::new(SpacetimeKey(18), SpacetimeKey(20)).unwrap(),
        ]
    );
    // Gap between 15 and 18 is 2 missing keys (16, 17).
    assert_eq!(normalize_intervals(raw.clone(), 1).len(), 2);
    assert_eq!(
        normalize_intervals(raw, 2),
        vec![KeyInterval::new(SpacetimeKey(5), SpacetimeKey(20)).unwrap()]
    );

    // Extreme u128::MAX and 0 boundary overflow checks.
    let extreme_adj = vec![
        KeyInterval::new(SpacetimeKey(u128::MAX), SpacetimeKey(u128::MAX)).unwrap(),
        KeyInterval::new(SpacetimeKey(0), SpacetimeKey(u128::MAX - 1)).unwrap(),
    ];
    assert_eq!(
        normalize_intervals(extreme_adj, 0),
        vec![KeyInterval::new(SpacetimeKey(0), SpacetimeKey(u128::MAX)).unwrap()]
    );

    let extreme_full = vec![
        KeyInterval::new(SpacetimeKey(0), SpacetimeKey(u128::MAX)).unwrap(),
        KeyInterval::new(SpacetimeKey(u128::MAX), SpacetimeKey(u128::MAX)).unwrap(),
    ];
    assert_eq!(
        normalize_intervals(extreme_full, u128::MAX),
        vec![KeyInterval::new(SpacetimeKey(0), SpacetimeKey(u128::MAX)).unwrap()]
    );

    let endpoints = vec![
        KeyInterval::point(SpacetimeKey(0)),
        KeyInterval::point(SpacetimeKey(u128::MAX)),
    ];
    assert_eq!(
        normalize_intervals(endpoints.clone(), u128::MAX - 2).len(),
        2
    );
    assert_eq!(
        normalize_intervals(endpoints, u128::MAX - 1),
        vec![KeyInterval::new(SpacetimeKey(0), SpacetimeKey(u128::MAX)).unwrap()]
    );
}

#[test]
fn key_interval_intersect_and_union_match_bruteforce_oracle() {
    let mut rng = Rng(0xC0DE_CAFE_4D12_3456);
    for _ in 0..300 {
        let gen_set = |rng: &mut Rng| -> (Vec<KeyInterval>, [bool; 256]) {
            let n = rng.gen_range(12) as usize;
            let mut ivs = Vec::with_capacity(n);
            let mut bits = [false; 256];
            for _ in 0..n {
                let a = rng.gen_range(256) as usize;
                let b = (a + rng.gen_range(24) as usize).min(255);
                ivs.push(
                    KeyInterval::new(SpacetimeKey(a as u128), SpacetimeKey(b as u128)).unwrap(),
                );
                for bit in &mut bits[a..=b] {
                    *bit = true;
                }
            }
            (ivs, bits)
        };
        let (a_raw, a_bits) = gen_set(&mut rng);
        let (b_raw, b_bits) = gen_set(&mut rng);
        let a_norm = normalize_intervals(a_raw.clone(), 0);
        let b_norm = normalize_intervals(b_raw.clone(), 0);

        let inter_norm = intersect_intervals(&a_norm, &b_norm);
        let inter_raw = intersect_intervals(&a_raw, &b_raw);
        assert_eq!(inter_norm, inter_raw);

        let uni_norm = union_intervals(&a_norm, &b_norm);
        let uni_raw = union_intervals(&a_raw, &b_raw);
        assert_eq!(uni_norm, uni_raw);

        let mut expected_any = false;
        for x in 0..256usize {
            let key = SpacetimeKey(x as u128);
            let in_inter = inter_norm.iter().any(|iv| iv.contains(key));
            let in_uni = uni_norm.iter().any(|iv| iv.contains(key));
            assert_eq!(in_inter, a_bits[x] && b_bits[x]);
            assert_eq!(in_uni, a_bits[x] || b_bits[x]);
            expected_any |= a_bits[x] && b_bits[x];
        }
        assert_eq!(interval_set_intersects(&a_norm, &b_norm), expected_any);
    }
}

// =============================================================================
// 3. 4D LEO Swath Covering, Constellation Revisit Oracle & Handover Scheduling
// =============================================================================

#[test]
fn leo_walker_delta_4d_swath_revisit_matches_direct_oracle_and_compresses() {
    let grid = pentakis_a4();
    // LEO ground speed ~7000 m/s -> CFL-matched gamma = 13, dt(L=4) = 32 s, dt(L=5) = 16 s.
    let cfg = SpacetimeConfig::for_wave_speed(7_000.0, SpacetimeCurve::Hilbert, None).unwrap();
    let level = 4u8;
    let dt = cfg.dt_seconds(level);
    assert!((dt - 32.0).abs() < 1e-12);

    // Walker-Delta 24/3/1 LEO shell at 600 km, 53 deg inclination, 45 deg nadir half-swath.
    let walker = WalkerConstellation::walker_delta(24, 3, 1, 600_000.0, 53.0, 45.0).unwrap();
    assert_eq!(walker.len(), 24);
    assert!(!walker.is_empty());

    // 3-hour exact multiple of dt (338 * 32 = 10_816 s ~ 3.004 h).
    let t_start = 0.0;
    let t_end = 338.0 * dt;
    let opts = SwathCoverOptions {
        level,
        max_cells_per_step: 4_096,
        max_intervals: 65_536,
        coalesce_gap: 0,
    };

    let mut sat_covers = Vec::with_capacity(walker.len());
    let mut total_intervals = 0usize;
    for orbit in walker.orbits() {
        let cover = cover_swath_4d(&grid, cfg, orbit, t_start, t_end, opts).unwrap();
        assert!(!cover.is_empty());
        total_intervals += cover.len();
        sat_covers.push(cover);
    }

    // Verify coalescing compression on satellite 0 by comparing raw level-4 cells to coalesced intervals.
    let stride = payload_stride(cfg, level).unwrap();
    let sat0_raw_cells: u128 = sat_covers[0]
        .iter()
        .map(|iv| (iv.end.0 - iv.start.0 + 1) / stride)
        .sum();
    let compression_ratio = (sat0_raw_cells as f64) / (sat_covers[0].len() as f64);
    assert!(
        compression_ratio > 2.0,
        "expected coalescing compression > 2x, got {compression_ratio:.2}x ({sat0_raw_cells} cells -> {} intervals)",
        sat_covers[0].len()
    );

    // Ground target: San Francisco (point target, radius = 0) and a 150 km regional cap.
    let sf = Surface::Wgs84Authalic
        .direction(37.7749, -122.4194)
        .unwrap();
    for target_radius_rad in [0.0, 150_000.0 / EARTH_RADIUS_M] {
        let target_cover = cover_target_cap_4d(
            &grid,
            cfg,
            sf,
            target_radius_rad,
            t_start,
            t_end,
            level,
            512,
        )
        .unwrap();
        assert!(!target_cover.is_empty());

        let hits = revisit_windows(
            walker.orbits(),
            &sat_covers,
            &target_cover,
            sf,
            target_radius_rad,
        )
        .unwrap();
        let oracle =
            direct_visibility_oracle(walker.orbits(), sf, target_radius_rad, t_start, t_end, 1.0);

        assert!(
            !oracle.is_empty(),
            "24-sat Walker-Delta over 3h at 37.8N must have multiple visible passes"
        );
        // Zero missed passes: every oracle pass must match an extracted RevisitHit.
        for &(o_sat, o_start, o_end, o_min_off) in &oracle {
            let matched = hits.iter().find(|h| {
                h.sat_id == o_sat
                    && (h.t_start_s - o_start).abs() <= 2.5
                    && (h.t_end_s - o_end).abs() <= 2.5
            });
            assert!(
                matched.is_some(),
                "MISSED oracle pass! sat={o_sat}, [{o_start:.1}, {o_end:.1}] (radius={target_radius_rad:.4}). Hits for sat: {:?}",
                hits.iter()
                    .filter(|h| h.sat_id == o_sat)
                    .collect::<Vec<_>>()
            );
            let h = matched.unwrap();
            assert!(h.matched_keys >= 1);
            assert!(
                (h.min_off_nadir_rad - o_min_off).abs() < 2e-3,
                "min_off_nadir mismatch: got {}, oracle {}",
                h.min_off_nadir_rad,
                o_min_off
            );
        }
        // Zero spurious passes: no revisit hit outside the oracle passes (within [t_start, t_end]).
        for h in &hits {
            if h.t_start_s > t_end {
                continue;
            }
            let found = oracle.iter().any(|&(o_sat, o_start, o_end, _)| {
                o_sat == h.sat_id
                    && (h.t_start_s - o_start).abs() <= 2.5
                    && (h.t_end_s.min(t_end) - o_end).abs() <= 2.5
            });
            assert!(found, "spurious revisit hit {h:?} not in oracle");
        }

        // Verify handover_schedule on the real Walker-Delta revisit hits.
        let schedule = handover_schedule(&hits, walker.orbits(), sf, target_radius_rad).unwrap();
        assert!(!schedule.is_empty());
        assert!(schedule.len() <= hits.len());
        for w in schedule.windows(2) {
            assert!(w[0].t_end_s <= w[1].t_start_s + 1e-9);
        }
        for seg in &schedule {
            assert!(seg.t_end_s >= seg.t_start_s);
            assert!(seg.max_elevation_rad > 0.0 && seg.max_elevation_rad <= FRAC_PI_2 + 1e-9);
            // Verify assigned satellite is actually visible throughout the midpoint of the segment.
            let t_mid = 0.5 * (seg.t_start_s + seg.t_end_s);
            let st = walker.orbits()[seg.sat_id].propagate_ecef(t_mid).unwrap();
            let theta = st
                .subsatellite_unit
                .cross(sf)
                .length()
                .atan2(st.subsatellite_unit.dot(sf));
            assert!(theta <= st.earth_central_swath_rad + target_radius_rad + 1e-6);
        }
        println!(
            "[LEO 24/3/1 radius={:.1}km] oracle_passes={} revisit_hits={} handover_segments={} sat0_raw_cells={} sat0_intervals={} compression={:.2}x total_24sat_intervals={}",
            target_radius_rad * EARTH_RADIUS_M / 1_000.0,
            oracle.len(),
            hits.len(),
            schedule.len(),
            sat0_raw_cells,
            sat_covers[0].len(),
            compression_ratio,
            total_intervals
        );
    }

    assert!(total_intervals > 0);
}

#[test]
fn handover_schedule_achieves_provably_minimum_switchover_count() {
    // 4 dummy valid LEO orbits to test exact greedy-longest-pass optimality on overlapping intervals.
    let orbits: Vec<KeplerianOrbit> = (0..4)
        .map(|i| {
            KeplerianOrbit::circular_leo(600_000.0, 53.0, (i as f64) * 90.0, 0.0, 45.0).unwrap()
        })
        .collect();
    let target = Vec3::X;

    // Connected window [0, 100]:
    //   sat 0: [0, 40]
    //   sat 1: [10, 80]   <-- optimal second pick (extends to 80)
    //   sat 2: [20, 50]   <-- suboptimal trap (dominated by sat 1)
    //   sat 3: [70, 100]  <-- optimal third pick (finishes at 100)
    // Disjoint second window [200, 260]:
    //   sat 0: [200, 260]
    //   sat 2: [210, 240] <-- completely contained in sat 0 -> must NOT cause a switch!
    let hits = vec![
        RevisitHit {
            sat_id: 2,
            t_start_s: 20.0,
            t_end_s: 50.0,
            min_off_nadir_rad: 0.1,
            matched_keys: 5,
        },
        RevisitHit {
            sat_id: 0,
            t_start_s: 0.0,
            t_end_s: 40.0,
            min_off_nadir_rad: 0.2,
            matched_keys: 5,
        },
        RevisitHit {
            sat_id: 1,
            t_start_s: 10.0,
            t_end_s: 80.0,
            min_off_nadir_rad: 0.15,
            matched_keys: 5,
        },
        RevisitHit {
            sat_id: 3,
            t_start_s: 70.0,
            t_end_s: 100.0,
            min_off_nadir_rad: 0.12,
            matched_keys: 5,
        },
        RevisitHit {
            sat_id: 0,
            t_start_s: 200.0,
            t_end_s: 260.0,
            min_off_nadir_rad: 0.1,
            matched_keys: 5,
        },
        RevisitHit {
            sat_id: 2,
            t_start_s: 210.0,
            t_end_s: 240.0,
            min_off_nadir_rad: 0.05,
            matched_keys: 5,
        },
    ];

    let sched = handover_schedule(&hits, &orbits, target, 0.0).unwrap();
    // Minimum possible segments: 3 for [0, 100] (sat 0 -> sat 1 -> sat 3) + 1 for [200, 260] (sat 0) = 4.
    assert_eq!(sched.len(), 4, "expected optimal 4 segments, got {sched:?}");
    assert_eq!(sched[0].sat_id, 0);
    assert!((sched[0].t_start_s - 0.0).abs() < 1e-9 && (sched[0].t_end_s - 40.0).abs() < 1e-9);
    assert_eq!(sched[1].sat_id, 1);
    assert!((sched[1].t_start_s - 40.0).abs() < 1e-9 && (sched[1].t_end_s - 80.0).abs() < 1e-9);
    assert_eq!(sched[2].sat_id, 3);
    assert!((sched[2].t_start_s - 80.0).abs() < 1e-9 && (sched[2].t_end_s - 100.0).abs() < 1e-9);
    assert_eq!(sched[3].sat_id, 0);
    assert!((sched[3].t_start_s - 200.0).abs() < 1e-9 && (sched[3].t_end_s - 260.0).abs() < 1e-9);
}

// =============================================================================
// 4. 3D+1D UAV Swarm Corridor Indexing & Conflict Detection Tests
// =============================================================================

#[test]
fn uav_3d1d_corridor_conflict_detection_separates_space_altitude_and_time() {
    let grid = pentakis_a4();
    // UAV speed ~25 m/s -> Hyperbolic3D1D with z_onset = 10, level = 15 (5 z-bits = 32 layers).
    // dx(15) ~ 125.8 m, dt(15, gamma=5) = 2^(22 - 15 - 5) = 4.0 s.
    let cfg = SpacetimeConfig::for_wave_speed(25.0, SpacetimeCurve::Hilbert, Some(10)).unwrap();
    assert_eq!(cfg.regime, SpacetimeRegime::Hyperbolic3D1D);
    let level = 15u8;
    assert_eq!(cfg.vertical_bits(level), 5);
    assert!((cfg.dt_seconds(level) - 4.0).abs() < 1e-12);

    // Thin-shell altitude grid: 0 m to 640 m in 20 m layers (32 layers).
    let shell = AltitudeShell::new(0.0, 20.0).unwrap();
    let opts = SwathCoverOptions {
        level,
        max_cells_per_step: 1_024,
        max_intervals: 32_768,
        coalesce_gap: 0,
    };

    // Crossing center: (37.50 deg N, -122.00 deg E) at t = 60 s.
    // ~0.015 deg ~ 1.67 km half-span -> speed ~ 27.8 m/s across [0 s, 120 s].
    let uav1_east = UavCorridor {
        uav_id: 1,
        waypoints: vec![
            UavWaypoint::from_lat_lon(37.50, -122.015, 120.0, 0.0).unwrap(),
            UavWaypoint::from_lat_lon(37.50, -121.985, 120.0, 120.0).unwrap(),
        ],
        horiz_sep_m: 150.0,
        vert_sep_m: 40.0, // reserves [100, 140] -> z in {5, 6, 7}
    };

    // UAV 2 crosses UAV 1 perpendicularly at the EXACT SAME altitude (120 m) and time (t = 60 s).
    let uav2_north = UavCorridor {
        uav_id: 2,
        waypoints: vec![
            UavWaypoint::from_lat_lon(37.485, -122.00, 120.0, 0.0).unwrap(),
            UavWaypoint::from_lat_lon(37.515, -122.00, 120.0, 120.0).unwrap(),
        ],
        horiz_sep_m: 150.0,
        vert_sep_m: 40.0, // reserves [100, 140] -> z in {5, 6, 7}
    };

    // UAV 3 flies the EXACT SAME horizontal track & timing as UAV 1, but 140 m higher (260 m).
    let uav3_alt_separated = UavCorridor {
        uav_id: 3,
        waypoints: vec![
            UavWaypoint::from_lat_lon(37.50, -122.015, 260.0, 0.0).unwrap(),
            UavWaypoint::from_lat_lon(37.50, -121.985, 260.0, 120.0).unwrap(),
        ],
        horiz_sep_m: 150.0,
        vert_sep_m: 40.0, // reserves [240, 280] -> z in {12, 13, 14}
    };

    // UAV 4 flies the EXACT SAME horizontal track & altitude (120 m) as UAV 1, but 60 s later ([180, 300]).
    let uav4_time_separated = UavCorridor {
        uav_id: 4,
        waypoints: vec![
            UavWaypoint::from_lat_lon(37.50, -122.015, 120.0, 180.0).unwrap(),
            UavWaypoint::from_lat_lon(37.50, -121.985, 120.0, 300.0).unwrap(),
        ],
        horiz_sep_m: 150.0,
        vert_sep_m: 40.0,
    };

    let c1 = cover_uav_corridor_4d(&grid, cfg, shell, &uav1_east, opts).unwrap();
    let c2 = cover_uav_corridor_4d(&grid, cfg, shell, &uav2_north, opts).unwrap();
    let c3 = cover_uav_corridor_4d(&grid, cfg, shell, &uav3_alt_separated, opts).unwrap();
    let c4 = cover_uav_corridor_4d(&grid, cfg, shell, &uav4_time_separated, opts).unwrap();

    assert!(!c1.is_empty() && !c2.is_empty() && !c3.is_empty() && !c4.is_empty());

    let swarm = vec![
        (1, c1.clone()),
        (2, c2.clone()),
        (3, c3.clone()),
        (4, c4.clone()),
    ];
    let conflicts: Vec<CorridorConflict> = detect_corridor_conflicts(&swarm);

    // ONLY (1, 2) must conflict! Zero false positives from altitude-separated (3) or time-separated (4)!
    assert_eq!(
        conflicts.len(),
        1,
        "expected exactly 1 conflict (1 vs 2), got: {conflicts:?}"
    );
    let hit = &conflicts[0];
    assert_eq!((hit.uav_a, hit.uav_b), (1, 2));
    assert!(!hit.overlap_intervals.is_empty());
    // Crossing occurs at t = 60 s; with horiz_sep = 150 m + ~126 m cell pad at ~28 m/s,
    // tubes first intersect ~10-16 s before exact center crossing (i.e. t in [36 s, 60 s]).
    assert!(
        (36.0..=60.0).contains(&hit.first_conflict_time_s),
        "first_conflict_time_s expected near crossing (~44-56 s), got {:.2} s",
        hit.first_conflict_time_s
    );

    // Explicitly verify zero-allocation predicate confirms strict separation for (1,3), (2,3), (1,4).
    assert!(!interval_set_intersects(&c1, &c3));
    assert!(!interval_set_intersects(&c2, &c3));
    assert!(!interval_set_intersects(&c1, &c4));
    assert!(!interval_set_intersects(&c2, &c4));

    // Scenario D: a climbing UAV 5 that climbs from 60 m to 300 m along the North track
    // crossing 260 m near t = 60 s -> intersects UAV 3 (at 260 m), NOT UAV 4 (at t >= 180 s).
    let uav5_climbing = UavCorridor {
        uav_id: 5,
        waypoints: vec![
            UavWaypoint::from_lat_lon(37.485, -122.00, 200.0, 0.0).unwrap(),
            UavWaypoint::from_lat_lon(37.50, -122.00, 260.0, 60.0).unwrap(),
            UavWaypoint::from_lat_lon(37.515, -122.00, 320.0, 120.0).unwrap(),
        ],
        horiz_sep_m: 150.0,
        vert_sep_m: 40.0,
    };
    let c5 = cover_uav_corridor_4d(&grid, cfg, shell, &uav5_climbing, opts).unwrap();
    let conflicts_with_5 = detect_corridor_conflicts(&[(3, c3), (4, c4), (5, c5)]);
    assert_eq!(conflicts_with_5.len(), 1);
    assert_eq!(
        (conflicts_with_5[0].uav_a, conflicts_with_5[0].uav_b),
        (3, 5)
    );
    assert!((36.0..=60.0).contains(&conflicts_with_5[0].first_conflict_time_s));
    println!(
        "[UAV 3D+1D] crossing=(1,2) t_first={:.1}s overlap_ivs={} | alt_sep_1_3=0 time_sep_1_4=0 | climbing=(3,5) t_first={:.1}s overlap_ivs={}",
        hit.first_conflict_time_s,
        hit.overlap_intervals.len(),
        conflicts_with_5[0].first_conflict_time_s,
        conflicts_with_5[0].overlap_intervals.len()
    );
}

#[test]
fn sun_synchronous_revisit_and_morton_hilbert_agreement() {
    let grid = pentakis_a4();
    // 700 km sun-synchronous satellite (LTDN = 10:30, i ~ 98.19 deg).
    let sso = KeplerianOrbit::sun_synchronous(700_000.0, 10.5, 25.0, 45.0).unwrap();
    // Place ground target near the SSO ground track at t = 3200 s (+2 deg longitude offset)
    // to verify near-nadir and adjacent-orbit passes over 6 hours.
    let sub_at_3200 = sso.propagate_ecef(3_200.0).unwrap().subsatellite_unit;
    let [lat_deg, lon_deg] = Surface::Wgs84Authalic.geographic(sub_at_3200).unwrap();
    let target = Surface::Wgs84Authalic
        .direction(lat_deg, ((lon_deg + 2.0 + 180.0).rem_euclid(360.0)) - 180.0)
        .unwrap();
    let level = 4u8;
    let opts = SwathCoverOptions {
        level,
        max_cells_per_step: 4_096,
        max_intervals: 65_536,
        coalesce_gap: 0,
    };

    let cfg_hilbert =
        SpacetimeConfig::for_wave_speed(7_000.0, SpacetimeCurve::Hilbert, None).unwrap();
    let cfg_morton =
        SpacetimeConfig::for_wave_speed(7_000.0, SpacetimeCurve::Morton, None).unwrap();
    let dt = cfg_hilbert.dt_seconds(level);
    let t_end = 675.0 * dt; // 6 hours

    let sat_h = cover_swath_4d(&grid, cfg_hilbert, &sso, 0.0, t_end, opts).unwrap();
    let tgt_h =
        cover_target_cap_4d(&grid, cfg_hilbert, target, 0.0, 0.0, t_end, level, 128).unwrap();
    let hits_h =
        revisit_windows(&[sso], std::slice::from_ref(&sat_h), &tgt_h, target, 0.0).unwrap();

    let sat_m = cover_swath_4d(&grid, cfg_morton, &sso, 0.0, t_end, opts).unwrap();
    let tgt_m =
        cover_target_cap_4d(&grid, cfg_morton, target, 0.0, 0.0, t_end, level, 128).unwrap();
    let hits_m =
        revisit_windows(&[sso], std::slice::from_ref(&sat_m), &tgt_m, target, 0.0).unwrap();

    let oracle = direct_visibility_oracle(&[sso], target, 0.0, 0.0, t_end, 1.0);
    assert!(!oracle.is_empty());
    assert_eq!(hits_h.len(), oracle.len());
    assert_eq!(hits_h.len(), hits_m.len());
    for (hh, hm) in hits_h.iter().zip(&hits_m) {
        assert!((hh.t_start_s - hm.t_start_s).abs() < 1e-4);
        assert!((hh.t_end_s - hm.t_end_s).abs() < 1e-4);
        assert!((hh.min_off_nadir_rad - hm.min_off_nadir_rad).abs() < 1e-9);
    }
    for &(_, o_start, o_end, _) in &oracle {
        assert!(
            hits_h.iter().any(|h| {
                (h.t_start_s - o_start).abs() <= 2.5 && (h.t_end_s - o_end).abs() <= 2.5
            })
        );
    }
    println!(
        "[SSO 700km 6h] oracle={} hilbert_hits={} morton_hits={} hilbert_ivs={} morton_ivs={}",
        oracle.len(),
        hits_h.len(),
        hits_m.len(),
        sat_h.len(),
        sat_m.len()
    );
}

#[test]
fn zero_width_nadir_swath_and_hovering_uav_edge_cases() {
    let grid = pentakis_a4();
    let cfg_2d = SpacetimeConfig::for_wave_speed(7_000.0, SpacetimeCurve::Hilbert, None).unwrap();
    let nadir_altimeter = KeplerianOrbit::circular_leo(500_000.0, 66.0, 0.0, 0.0, 0.0).unwrap();
    let st = nadir_altimeter.propagate_ecef(0.0).unwrap();
    assert_eq!(st.earth_central_swath_rad, 0.0);
    let cover = cover_swath_4d(
        &grid,
        cfg_2d,
        &nadir_altimeter,
        0.0,
        320.0,
        SwathCoverOptions {
            level: 4,
            max_cells_per_step: 256,
            max_intervals: 4_096,
            coalesce_gap: 0,
        },
    )
    .unwrap();
    assert!(!cover.is_empty());

    let cfg_3d = SpacetimeConfig::for_wave_speed(25.0, SpacetimeCurve::Hilbert, Some(10)).unwrap();
    let shell = AltitudeShell::new(0.0, 20.0).unwrap();
    let hover = UavCorridor {
        uav_id: 77,
        waypoints: vec![UavWaypoint::from_lat_lon(37.5, -122.0, 100.0, 20.0).unwrap()],
        horiz_sep_m: 0.0,
        vert_sep_m: 0.0,
    };
    let hover_cover = cover_uav_corridor_4d(
        &grid,
        cfg_3d,
        shell,
        &hover,
        SwathCoverOptions {
            level: 14,
            max_cells_per_step: 256,
            max_intervals: 1_024,
            coalesce_gap: 0,
        },
    )
    .unwrap();
    assert!(!hover_cover.is_empty());
    let self_conflicts = detect_corridor_conflicts(&[(77, hover_cover.clone()), (78, hover_cover)]);
    assert_eq!(self_conflicts.len(), 1);
    assert!((self_conflicts[0].first_conflict_time_s - 16.0).abs() <= 8.0);
}

// =============================================================================
// 5. Input, Budget & Error Hardening Tests
// =============================================================================

#[test]
fn input_budget_and_error_hardening() {
    let grid = pentakis_a4();
    let cfg_2d = SpacetimeConfig::for_wave_speed(7_000.0, SpacetimeCurve::Hilbert, None).unwrap();
    let cfg_3d = SpacetimeConfig::for_wave_speed(25.0, SpacetimeCurve::Hilbert, Some(10)).unwrap();
    let orbit = KeplerianOrbit::circular_leo(550_000.0, 53.0, 0.0, 0.0, 35.0).unwrap();
    let opts = SwathCoverOptions {
        level: 4,
        max_cells_per_step: 1_024,
        max_intervals: 8_192,
        coalesce_gap: 0,
    };

    // Time ordering, negative time, NaN, Inf.
    assert!(matches!(
        cover_swath_4d(&grid, cfg_2d, &orbit, 100.0, 50.0, opts),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        cover_swath_4d(&grid, cfg_2d, &orbit, -10.0, 50.0, opts),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        cover_swath_4d(&grid, cfg_2d, &orbit, f64::NAN, 50.0, opts),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        cover_swath_4d(&grid, cfg_2d, &orbit, 0.0, f64::INFINITY, opts),
        Err(OrbitalError::InvalidParameter(_))
    ));

    // Tight cell-per-step and interval budgets trigger ResourceLimit cleanly.
    assert!(matches!(
        cover_swath_4d(
            &grid,
            cfg_2d,
            &orbit,
            0.0,
            64.0,
            SwathCoverOptions {
                level: 5,
                max_cells_per_step: 1,
                max_intervals: 10_000,
                coalesce_gap: 0,
            }
        ),
        Err(OrbitalError::ResourceLimit)
    ));
    assert!(matches!(
        cover_swath_4d(
            &grid,
            cfg_2d,
            &orbit,
            0.0,
            2_000.0,
            SwathCoverOptions {
                level: 4,
                max_cells_per_step: 4_096,
                max_intervals: 1,
                coalesce_gap: 0,
            }
        ),
        Err(OrbitalError::ResourceLimit)
    ));

    // Target cap hardening: zero/NaN center, negative/NaN/too-large radius, tiny max_cells.
    assert!(matches!(
        cover_target_cap_4d(&grid, cfg_2d, Vec3::ZERO, 0.05, 0.0, 100.0, 4, 100),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        cover_target_cap_4d(
            &grid,
            cfg_2d,
            Vec3::new(f64::NAN, 0.0, 1.0),
            0.05,
            0.0,
            100.0,
            4,
            100
        ),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        cover_target_cap_4d(&grid, cfg_2d, Vec3::X, -0.01, 0.0, 100.0, 4, 100),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        cover_target_cap_4d(&grid, cfg_2d, Vec3::X, 4.0, 0.0, 100.0, 4, 100),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        cover_target_cap_4d(&grid, cfg_2d, Vec3::X, 0.5, 0.0, 100.0, 4, 1),
        Err(OrbitalError::ResourceLimit)
    ));

    // Unsupported HexA3 aperture or base mesh rejected cleanly.
    let a3_grid = HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Three).unwrap();
    assert!(matches!(
        cover_swath_4d(&a3_grid, cfg_2d, &orbit, 0.0, 64.0, opts),
        Err(OrbitalError::Spacetime(_))
    ));
    let ico_grid = HexA3::with_aperture(icosahedron(), Aperture::Four).unwrap();
    assert!(matches!(
        cover_swath_4d(&ico_grid, cfg_2d, &orbit, 0.0, 64.0, opts),
        Err(OrbitalError::Spacetime(_))
    ));

    // UAV corridor hardening: wrong regime, level <= z_onset, out-of-shell altitude, non-increasing time, antipodal waypoints.
    let shell = AltitudeShell::new(0.0, 20.0).unwrap();
    let valid_uav = UavCorridor {
        uav_id: 9,
        waypoints: vec![
            UavWaypoint::from_lat_lon(0.0, 0.0, 100.0, 0.0).unwrap(),
            UavWaypoint::from_lat_lon(0.0, 0.01, 100.0, 60.0).unwrap(),
        ],
        horiz_sep_m: 100.0,
        vert_sep_m: 20.0,
    };
    let uav_opts = SwathCoverOptions {
        level: 14,
        max_cells_per_step: 512,
        max_intervals: 4_096,
        coalesce_gap: 0,
    };
    assert!(matches!(
        cover_uav_corridor_4d(&grid, cfg_2d, shell, &valid_uav, uav_opts),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        cover_uav_corridor_4d(
            &grid,
            cfg_3d,
            shell,
            &valid_uav,
            SwathCoverOptions {
                level: 10, // == z_onset -> 0 vertical bits
                ..uav_opts
            }
        ),
        Err(OrbitalError::InvalidParameter(_))
    ));
    let high_alt_uav = UavCorridor {
        uav_id: 10,
        waypoints: vec![
            UavWaypoint::from_lat_lon(0.0, 0.0, 5_000.0, 0.0).unwrap(),
            UavWaypoint::from_lat_lon(0.0, 0.01, 5_000.0, 60.0).unwrap(),
        ],
        horiz_sep_m: 100.0,
        vert_sep_m: 20.0,
    };
    assert!(matches!(
        cover_uav_corridor_4d(&grid, cfg_3d, shell, &high_alt_uav, uav_opts),
        Err(OrbitalError::InvalidParameter(_))
    ));
    let bad_time_uav = UavCorridor {
        uav_id: 11,
        waypoints: vec![
            UavWaypoint::from_lat_lon(0.0, 0.0, 100.0, 60.0).unwrap(),
            UavWaypoint::from_lat_lon(0.0, 0.01, 100.0, 60.0).unwrap(),
        ],
        horiz_sep_m: 100.0,
        vert_sep_m: 20.0,
    };
    assert!(matches!(
        cover_uav_corridor_4d(&grid, cfg_3d, shell, &bad_time_uav, uav_opts),
        Err(OrbitalError::InvalidParameter(_))
    ));
    let antipodal_uav = UavCorridor {
        uav_id: 12,
        waypoints: vec![
            UavWaypoint::new(Vec3::X, 100.0, 0.0).unwrap(),
            UavWaypoint::new(-Vec3::X, 100.0, 60.0).unwrap(),
        ],
        horiz_sep_m: 100.0,
        vert_sep_m: 20.0,
    };
    assert!(matches!(
        cover_uav_corridor_4d(&grid, cfg_3d, shell, &antipodal_uav, uav_opts),
        Err(OrbitalError::InvalidParameter(_))
    ));

    // Revisit & handover input validation.
    assert!(matches!(
        revisit_windows(&[orbit], &[], &[], Vec3::X, 0.0),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        handover_schedule(
            &[RevisitHit {
                sat_id: 5,
                t_start_s: 0.0,
                t_end_s: 10.0,
                min_off_nadir_rad: 0.1,
                matched_keys: 1,
            }],
            &[orbit],
            Vec3::X,
            0.0,
        ),
        Err(OrbitalError::InvalidParameter(_))
    ));
    assert!(matches!(
        handover_schedule(
            &[RevisitHit {
                sat_id: 0,
                t_start_s: 20.0,
                t_end_s: 10.0,
                min_off_nadir_rad: 0.1,
                matched_keys: 1,
            }],
            &[orbit],
            Vec3::X,
            0.0,
        ),
        Err(OrbitalError::InvalidParameter(_))
    ));
}

// =============================================================================
// 6. Deep-Review Regression Tests
// =============================================================================

#[test]
fn handover_schedule_grazing_sub_nanosecond_pass_terminates()
-> Result<(), Box<dyn std::error::Error>> {
    let orbits = vec![
        KeplerianOrbit::circular_leo(600_000.0, 53.0, 0.0, 0.0, 45.0)?,
        KeplerianOrbit::circular_leo(600_000.0, 53.0, 90.0, 15.0, 45.0)?,
    ];
    let target = Vec3::X;

    // Single grazing pass with 0 < duration <= 1e-9 must terminate immediately and emit 1 segment.
    let single_grazing = vec![RevisitHit {
        sat_id: 0,
        t_start_s: 10.0,
        t_end_s: 10.0 + 5e-10,
        min_off_nadir_rad: 0.3,
        matched_keys: 1,
    }];
    let sched_single = handover_schedule(&single_grazing, &orbits, target, 0.0)?;
    assert_eq!(sched_single.len(), 1);
    assert_eq!(sched_single[0].sat_id, 0);
    assert_eq!(sched_single[0].t_start_s, 10.0);
    assert_eq!(sched_single[0].t_end_s, 10.0 + 5e-10);
    assert!(sched_single[0].max_elevation_rad.is_finite());

    // Multiple disjoint grazing, point, and normal passes terminate cleanly in order.
    let mixed = vec![
        RevisitHit {
            sat_id: 0,
            t_start_s: 10.0,
            t_end_s: 10.0 + 5e-10,
            min_off_nadir_rad: 0.3,
            matched_keys: 1,
        },
        RevisitHit {
            sat_id: 1,
            t_start_s: 100.0,
            t_end_s: 160.0,
            min_off_nadir_rad: 0.1,
            matched_keys: 4,
        },
        RevisitHit {
            sat_id: 0,
            t_start_s: 200.0,
            t_end_s: 200.0 + 1e-9,
            min_off_nadir_rad: 0.25,
            matched_keys: 1,
        },
        RevisitHit {
            sat_id: 1,
            t_start_s: 300.0,
            t_end_s: 300.0,
            min_off_nadir_rad: 0.2,
            matched_keys: 1,
        },
    ];
    let sched_mixed = handover_schedule(&mixed, &orbits, target, 0.0)?;
    assert_eq!(sched_mixed.len(), 4);
    for seg in &sched_mixed {
        assert!(seg.t_end_s >= seg.t_start_s);
        assert!(seg.max_elevation_rad.is_finite());
    }
    for w in sched_mixed.windows(2) {
        assert!(w[0].t_end_s <= w[1].t_start_s + 1e-9);
    }

    // Grazing pass immediately overlapped by a longer pass selects the longer pass optimally.
    let overlapped = vec![
        RevisitHit {
            sat_id: 0,
            t_start_s: 10.0,
            t_end_s: 10.0 + 5e-10,
            min_off_nadir_rad: 0.3,
            matched_keys: 1,
        },
        RevisitHit {
            sat_id: 1,
            t_start_s: 10.0 + 2e-10,
            t_end_s: 50.0,
            min_off_nadir_rad: 0.1,
            matched_keys: 3,
        },
    ];
    let sched_over = handover_schedule(&overlapped, &orbits, target, 0.0)?;
    assert_eq!(sched_over.len(), 1);
    assert_eq!(sched_over[0].sat_id, 1);
    assert!((sched_over[0].t_start_s - 10.0).abs() < 1e-9);
    assert!((sched_over[0].t_end_s - 50.0).abs() < 1e-9);
    Ok(())
}

#[test]
fn cover_swath_4d_coarse_dt_long_arc_and_near_antipodal_polar_step()
-> Result<(), Box<dyn std::error::Error>> {
    let grid = HexA3::with_aperture(pentakis_seed()?, Aperture::Four)?
        .with_geometry(HexGeometry::SliceDice)?;

    // Polar circular LEO at 550 km starting at exact North Pole (+Z):
    // at t = T/2, subsatellite_unit reaches exact South Pole (-Z) -> antipodal polar step!
    let polar = KeplerianOrbit::circular_leo(550_000.0, 90.0, 0.0, 90.0, 35.0)?;
    let half_period = 0.5 * polar.orbital_period_s();
    let st0 = polar.propagate_ecef(0.0)?;
    let st_half = polar.propagate_ecef(half_period)?;
    assert!(st0.subsatellite_unit.dot(Vec3::Z) > 1.0 - 1e-12);
    assert!(st_half.subsatellite_unit.dot(-Vec3::Z) > 0.9999);

    // Coarse dt at level 4 with gamma = 6 gives dt = 2^(22 - 4 - 6) = 4096 s (~0.71 orbits > 1/3 orbit).
    let cfg = SpacetimeConfig::new(
        SpacetimeRegime::Hyperbolic2D1D,
        SpacetimeCurve::Hilbert,
        6,
        0,
    )?;
    let level = 4u8;
    let dt = cfg.dt_seconds(level);
    assert!(dt > polar.orbital_period_s() / 3.0);

    let opts = SwathCoverOptions {
        level,
        max_cells_per_step: 4_096,
        max_intervals: 65_536,
        coalesce_gap: 0,
    };

    // Single coarse step spanning exact antipodal North-to-South polar transition [0, T/2].
    let antipodal_cover = cover_swath_4d(&grid, cfg, &polar, 0.0, half_period, opts)?;
    assert!(!antipodal_cover.is_empty());

    // Full >2-orbit window with coarse dt > 2/3 orbit per step: verify zero NaNs & exact oracle match.
    let t_end = 3.0 * dt;
    let sat_cover = cover_swath_4d(&grid, cfg, &polar, 0.0, t_end, opts)?;
    assert!(!sat_cover.is_empty());

    // Check ground targets at the equatorial midpoint of the first polar step, an off-nadir
    // mid-latitude point on orbit 2, and both poles (+Z and antipodal -Z).
    let eq_mid = polar
        .propagate_ecef(0.25 * polar.orbital_period_s())?
        .subsatellite_unit;
    let sub_orb2 = polar
        .propagate_ecef(1.35 * polar.orbital_period_s())?
        .subsatellite_unit;
    let [lat2, lon2] = Surface::Wgs84Authalic.geographic(sub_orb2)?;
    let mid_lat =
        Surface::Wgs84Authalic.direction(lat2, ((lon2 + 1.5 + 180.0).rem_euclid(360.0)) - 180.0)?;
    for target in [eq_mid, mid_lat, Vec3::Z, -Vec3::Z] {
        let target_cover = cover_target_cap_4d(&grid, cfg, target, 0.0, 0.0, t_end, level, 128)?;
        let hits = revisit_windows(
            &[polar],
            std::slice::from_ref(&sat_cover),
            &target_cover,
            target,
            0.0,
        )?;
        // Fine 0.1 s oracle resolves the sharp off-nadir cusp on direct overhead nadir passes.
        let oracle = direct_visibility_oracle(&[polar], target, 0.0, 0.0, t_end, 0.1);
        assert!(!oracle.is_empty());
        for hit in &hits {
            assert!(hit.t_start_s.is_finite());
            assert!(hit.t_end_s.is_finite());
            assert!(hit.min_off_nadir_rad.is_finite());
        }
        for &(_, o_start, o_end, o_min_off) in &oracle {
            let matched = hits.iter().find(|h| {
                (h.t_start_s - o_start).abs() <= 2.5 && (h.t_end_s.min(t_end) - o_end).abs() <= 2.5
            });
            assert!(
                matched.is_some(),
                "coarse-dt adaptive sub-arc cover missed oracle pass [{o_start:.1}, {o_end:.1}]"
            );
            if let Some(h) = matched {
                assert!(
                    (h.min_off_nadir_rad - o_min_off).abs() < 2e-3,
                    "min_off_nadir mismatch: got {}, oracle {}",
                    h.min_off_nadir_rad,
                    o_min_off
                );
            }
        }
    }

    // Absurdly coarse single step spanning hundreds of orbits must trigger ResourceLimit cleanly.
    let absurd_cfg = SpacetimeConfig::new(
        SpacetimeRegime::Hyperbolic2D1D,
        SpacetimeCurve::Hilbert,
        -10,
        0,
    )?;
    let absurd_dt = absurd_cfg.dt_seconds(0);
    assert!(matches!(
        cover_swath_4d(
            &grid,
            absurd_cfg,
            &polar,
            0.0,
            absurd_dt.min(20_000_000.0),
            SwathCoverOptions {
                level: 0,
                max_cells_per_step: 64,
                max_intervals: 1_024,
                coalesce_gap: 0,
            }
        ),
        Err(OrbitalError::ResourceLimit)
    ));
    Ok(())
}

#[test]
fn uav_altitude_shell_closed_envelope_boundary_collision() -> Result<(), Box<dyn std::error::Error>>
{
    let grid = HexA3::with_aperture(pentakis_seed()?, Aperture::Four)?
        .with_geometry(HexGeometry::SliceDice)?;
    let cfg = SpacetimeConfig::for_wave_speed(25.0, SpacetimeCurve::Hilbert, Some(10))?;
    let level = 15u8;
    let z_bits = cfg.vertical_bits(level);
    let shell = AltitudeShell::new(0.0, 20.0)?;

    // Verify closed-envelope inclusion monotonicity and sub-ULP non-underflow behavior directly.
    assert_eq!(shell.altitude_range_to_layers(0.0, 20.0, z_bits)?, (0, 1));
    assert_eq!(shell.altitude_range_to_layers(20.0, 20.0, z_bits)?, (1, 1));
    assert_eq!(shell.altitude_range_to_layers(0.0, 1e-320, z_bits)?, (0, 0));

    let opts = SwathCoverOptions {
        level,
        max_cells_per_step: 1_024,
        max_intervals: 32_768,
        coalesce_gap: 0,
    };

    // UAV 1 climbs 0 -> 20 -> 0 m with vert_sep = 0, touching exact layer boundary 20.0 m at t = 60 s.
    let uav_climbing = UavCorridor {
        uav_id: 1,
        waypoints: vec![
            UavWaypoint::from_lat_lon(37.50, -122.01, 0.0, 0.0)?,
            UavWaypoint::from_lat_lon(37.50, -122.00, 20.0, 60.0)?,
            UavWaypoint::from_lat_lon(37.50, -121.99, 0.0, 120.0)?,
        ],
        horiz_sep_m: 150.0,
        vert_sep_m: 0.0,
    };

    // UAV 2 cruises at constant 20.0 m with vert_sep = 0, crossing UAV 1 at (37.50, -122.00, 20 m, 60 s).
    let uav_cruising = UavCorridor {
        uav_id: 2,
        waypoints: vec![
            UavWaypoint::from_lat_lon(37.49, -122.00, 20.0, 0.0)?,
            UavWaypoint::from_lat_lon(37.51, -122.00, 20.0, 120.0)?,
        ],
        horiz_sep_m: 150.0,
        vert_sep_m: 0.0,
    };

    let c_climb = cover_uav_corridor_4d(&grid, cfg, shell, &uav_climbing, opts)?;
    let c_cruise = cover_uav_corridor_4d(&grid, cfg, shell, &uav_cruising, opts)?;
    assert!(interval_set_intersects(&c_climb, &c_cruise));

    let conflicts = detect_corridor_conflicts(&[(1, c_climb), (2, c_cruise)]);
    assert_eq!(conflicts.len(), 1);
    assert_eq!((conflicts[0].uav_a, conflicts[0].uav_b), (1, 2));
    assert!((48.0..=64.0).contains(&conflicts[0].first_conflict_time_s));
    Ok(())
}

#[test]
fn intersect_intervals_merges_adjacent_unmerged_inputs() -> Result<(), Box<dyn std::error::Error>> {
    let a = vec![
        KeyInterval::new(SpacetimeKey(0), SpacetimeKey(5))?,
        KeyInterval::new(SpacetimeKey(6), SpacetimeKey(10))?,
    ];
    let b = vec![KeyInterval::new(SpacetimeKey(0), SpacetimeKey(10))?];
    let expected = vec![KeyInterval::new(SpacetimeKey(0), SpacetimeKey(10))?];

    assert_eq!(intersect_intervals(&a, &b), expected);
    assert_eq!(intersect_intervals(&b, &a), expected);

    // Adjacent boundary at u128::MAX must also normalize cleanly without overflow.
    let hi_a = vec![
        KeyInterval::new(SpacetimeKey(0), SpacetimeKey(u128::MAX - 1))?,
        KeyInterval::new(SpacetimeKey(u128::MAX), SpacetimeKey(u128::MAX))?,
    ];
    let hi_b = vec![KeyInterval::new(SpacetimeKey(0), SpacetimeKey(u128::MAX))?];
    assert_eq!(intersect_intervals(&hi_a, &hi_b), hi_b);
    Ok(())
}

#[test]
fn refine_visibility_passes_multi_day_grazing_pass_not_missed()
-> Result<(), Box<dyn std::error::Error>> {
    // Narrow 5-deg swath LEO satellite where a cross-track grazing pass lasts only a few seconds.
    let orbit = KeplerianOrbit::circular_leo(600_000.0, 53.0, 0.0, 0.0, 5.0)?;

    // Single level-0 AMR block at gamma = 2 spans dt = 2^20 = 1_048_576 s (~12.14 days).
    let cfg = SpacetimeConfig::new(
        SpacetimeRegime::Hyperbolic2D1D,
        SpacetimeCurve::Hilbert,
        2,
        0,
    )?;
    let key = SpacetimeKey::encode_lattice(cfg, 0, 0, 0, 0, 0, 0, 0, CellKind::HexStandard)?;
    let multi_day_cover = vec![KeyInterval::from_amr_key(key)?];

    // Place a ground target barely inside the swath edge (2e-4 rad margin) perpendicular
    // to the instantaneous ground-track velocity at t_graze = 500_000.0 s.
    let t_graze = 500_000.0;
    let st_p = orbit.propagate_ecef(t_graze)?;
    let st_next = orbit.propagate_ecef(t_graze + 1.0)?;
    let p = st_p.subsatellite_unit;
    let v_tangent = (st_next.subsatellite_unit - p * st_next.subsatellite_unit.dot(p)).normalize();
    let cross_track = p.cross(v_tangent).normalize();
    let offset = (st_p.earth_central_swath_rad - 2e-4).max(0.0);
    let target = (p * offset.cos() + cross_track * offset.sin()).normalize();

    let hits = revisit_windows(
        &[orbit],
        std::slice::from_ref(&multi_day_cover),
        &multi_day_cover,
        target,
        0.0,
    )?;

    let found_grazing = hits
        .iter()
        .any(|h| h.t_start_s <= t_graze + 1.0 && h.t_end_s >= t_graze - 1.0);
    assert!(
        found_grazing,
        "brief multi-day grazing pass near t={t_graze} s was missed; hits={hits:?}"
    );
    Ok(())
}

#[test]
fn earth_radius_matches_wgs84_authalic_exact_bits() {
    assert_eq!(
        EARTH_RADIUS_M.to_bits(),
        Surface::Wgs84Authalic.radius().to_bits()
    );
}

#[test]
fn cross_epoch_decompose_budget_cap_and_try_detect_corridor_conflicts()
-> Result<(), Box<dyn std::error::Error>> {
    let orbit = KeplerianOrbit::circular_leo(600_000.0, 53.0, 0.0, 0.0, 35.0)?;
    let cfg = SpacetimeConfig::new(
        SpacetimeRegime::Hyperbolic2D1D,
        SpacetimeCurve::Hilbert,
        0,
        0,
    )?;

    // Construct a single AMR-aligned interval spanning 10,001 epochs x 60 faces = 600,060
    // level-0 blocks (> MAX_DECOMPOSED_BLOCKS = 262,144).
    let k_start =
        SpacetimeKey::encode_lattice(cfg, 0, SFC_TO_FACE[0], 0, 0, 0, 0, 0, CellKind::HexStandard)?;
    let k_end = SpacetimeKey::encode_lattice(
        cfg,
        10_000,
        SFC_TO_FACE[59],
        0,
        0,
        0,
        0,
        0,
        CellKind::HexStandard,
    )?;
    let iv_start = KeyInterval::from_amr_key(k_start)?;
    let iv_end = KeyInterval::from_amr_key(k_end)?;
    let cross_epoch = vec![KeyInterval::new(iv_start.start, iv_end.end)?];

    // Must fail fast with ResourceLimit rather than looping 600k..62.9M times / OOMing.
    assert!(matches!(
        revisit_windows(
            &[orbit],
            std::slice::from_ref(&cross_epoch),
            &cross_epoch,
            Vec3::X,
            0.0,
        ),
        Err(OrbitalError::ResourceLimit)
    ));
    assert!(matches!(
        try_detect_corridor_conflicts(&[(1, cross_epoch.clone()), (2, cross_epoch.clone())]),
        Err(OrbitalError::ResourceLimit)
    ));

    // Non-breaking detect_corridor_conflicts falls back cleanly to exact valid start time (0.0 s).
    let fallback_conflicts =
        detect_corridor_conflicts(&[(1, cross_epoch.clone()), (2, cross_epoch)]);
    assert_eq!(fallback_conflicts.len(), 1);
    assert_eq!(fallback_conflicts[0].first_conflict_time_s, 0.0);

    // Corrupt keys with invalid version nibble fail explicitly in try_detect_corridor_conflicts
    // and never silently report 0.0 in detect_corridor_conflicts.
    let corrupt = vec![KeyInterval::point(SpacetimeKey(42))];
    assert!(matches!(
        try_detect_corridor_conflicts(&[(10, corrupt.clone()), (20, corrupt.clone())]),
        Err(OrbitalError::Spacetime(_))
    ));
    let corrupt_conflicts = detect_corridor_conflicts(&[(10, corrupt.clone()), (20, corrupt)]);
    assert_eq!(corrupt_conflicts.len(), 1);
    assert!(corrupt_conflicts[0].first_conflict_time_s.is_nan());

    // Valid corridor overlap agrees identically between try_detect_corridor_conflicts and detect_corridor_conflicts.
    let valid_iv = vec![KeyInterval::from_amr_key(k_end)?];
    let exact = try_detect_corridor_conflicts(&[(3, valid_iv.clone()), (4, valid_iv.clone())])?;
    let legacy = detect_corridor_conflicts(&[(3, valid_iv.clone()), (4, valid_iv)]);
    assert_eq!(exact, legacy);
    assert_eq!(exact.len(), 1);
    assert!(exact[0].first_conflict_time_s > 0.0);
    Ok(())
}
