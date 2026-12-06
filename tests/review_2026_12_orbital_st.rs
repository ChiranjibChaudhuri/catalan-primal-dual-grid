//! Regression tests for the December 2026 review findings ORB-01, FFI-02 and ST-01.

use catalan_dggs::analytic_base::pentakis_seed;
use catalan_dggs::hex_a3::{Aperture, HexA3, HexCell, HexGeometry};
use catalan_dggs::orbital::KeplerianOrbit;
use catalan_dggs::spatiotemporal::{
    CellKind, DecodedSpacetime, KEY_VERSION, SpacetimeConfig, SpacetimeCurve, SpacetimeError,
    SpacetimeKey, SpacetimeRegime,
};

fn pentakis_a4() -> HexA3 {
    HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Four)
        .unwrap()
        .with_geometry(HexGeometry::SliceDice)
        .unwrap()
}

// =============================================================================
// ORB-01: Earth rotation measured from one common time origin
// =============================================================================

fn pin_orbits() -> Vec<KeplerianOrbit> {
    vec![
        KeplerianOrbit::new(7_078_137.0, 0.01, 0.9, 0.5, 1.0, 0.3, 0.0, 0.2).unwrap(),
        KeplerianOrbit::circular_leo(550_000.0, 53.0, 120.0, 37.0, 30.0).unwrap(),
        KeplerianOrbit::sun_synchronous(700_000.0, 10.5, 12.0, 20.0).unwrap(),
    ]
}

const PIN_TIMES: [f64; 5] = [0.0, 100.0, 5_000.0, 86_400.0, -3_600.0];

/// ECEF positions (x, y, z bit patterns) recorded with the code before the ORB-01 fix,
/// for `pin_orbits()` x `PIN_TIMES`. Orbits with `epoch_s == 0` must not move (up to
/// platform libm rounding, see the test).
const PINNED_BITS: [[u64; 3]; 15] = [
    [0xc118ca766f7f5c34, 0x41516f9e4ce2d739, 0x415437ec4afd7e02],
    [0xc1305be9221f360b, 0x415072a7555cd165, 0x4154b3262728ff7d],
    [0x4158a4b45aec5376, 0x4140b610b4ca1ff0, 0x4139863a021f9d55],
    [0x414a853cba8a5619, 0xc147f7cd753678a0, 0xc1547d49855c09a8],
    [0xc141f20a3770aca2, 0xc15674d9c8ff4156, 0xc14921a2d7d36722],
    [0xc152d7d2d16bf69c, 0x414afc7d2bff08fc, 0x414967aa2e3a605d],
    [0xc152fae4fe700512, 0x4146b4665cab40b6, 0x414cf046a4dc1399],
    [0xc1182f64851fbe60, 0x415a2ba964faf210, 0xc12ae3300d6233d6],
    [0xc152032367394a0a, 0x413906dc711cad80, 0x41524cce3ddc386c],
    [0x4150c9b24d22fcd8, 0xc1542530bfab5a10, 0x412a4eab33452663],
    [0xc15818339d2c47b2, 0x4145b0fdb66913fc, 0x413639f1d8f5c6aa],
    [0xc1572ddf29c3ae3a, 0x41463024bee47cf9, 0x414093b538f95a71],
    [0xc14fa824d01acde1, 0x41466fd86d8a8006, 0xc152c77b469ea490],
    [0x4153d8f49aa19298, 0xc1451a1ebb809761, 0xc14deb93287c757d],
    [0x4158329b23497576, 0xc1175c0b469f8631, 0x4147c81c29355aa8],
];

#[test]
fn orb01_epoch_zero_positions_are_bit_identical_to_pre_fix_code() {
    let mut k = 0;
    for orbit in pin_orbits() {
        assert_eq!(orbit.epoch_s, 0.0);
        for t in PIN_TIMES {
            let p = orbit.propagate_ecef(t).unwrap().position_m;
            // The pins were recorded on Windows. Libm sin/cos can differ in the last
            // bits on other platforms, so allow a few units in the last place; any
            // change of the propagation itself moves the result by far more.
            for (value, bits) in [p.x, p.y, p.z].into_iter().zip(PINNED_BITS[k]) {
                let ulps = value.to_bits().abs_diff(bits);
                assert!(
                    ulps <= 16,
                    "orbit/time pair {k} (t = {t} s) moved by {ulps} ulp"
                );
            }
            k += 1;
        }
    }
}

/// The same physical orbit described at epochs 0, 60 s, 3,600 s and 43,200 s
/// (elements advanced with the propagator's own secular rates) must land at the
/// same Earth-fixed position at every common time.
#[test]
fn orb01_same_orbit_at_different_epochs_gives_same_ecef_position() {
    let (a, e, inc, raan0, argp0, m0, eta) = (7_078_137.0, 0.01, 0.9, 0.5, 1.0, 0.3, 0.2);
    let base = KeplerianOrbit::new(a, e, inc, raan0, argp0, m0, 0.0, eta).unwrap();
    let (raan_dot, argp_dot, m_dot_j2) = base.j2_rates();
    let n = base.mean_motion_rad_s();
    for delta in [0.0, 60.0, 3_600.0, 43_200.0] {
        let shifted = KeplerianOrbit::new(
            a,
            e,
            inc,
            raan0 + raan_dot * delta,
            argp0 + argp_dot * delta,
            m0 + (n + m_dot_j2) * delta,
            delta,
            eta,
        )
        .unwrap();
        for t in [0.0, 100.0, 5_000.0, 43_200.0, 86_400.0] {
            let pa = base.propagate_ecef(t).unwrap().position_m;
            let pb = shifted.propagate_ecef(t).unwrap().position_m;
            let diff = (pa - pb).length();
            assert!(
                diff <= 1e-3,
                "epoch {delta} s, t = {t} s: ECEF positions differ by {diff} m"
            );
        }
    }
}

// =============================================================================
// FFI-02: decode rejects non-canonical alias keys
// =============================================================================

/// Configurations exercised by the alias checks, with a non-trivial epoch,
/// local time step and vertical layer for each level.
fn alias_configs() -> Vec<SpacetimeConfig> {
    vec![
        SpacetimeConfig::new(
            SpacetimeRegime::Hyperbolic2D1D,
            SpacetimeCurve::Hilbert,
            0,
            0,
        )
        .unwrap(),
        SpacetimeConfig::new(
            SpacetimeRegime::Hyperbolic2D1D,
            SpacetimeCurve::Morton,
            3,
            0,
        )
        .unwrap(),
        SpacetimeConfig::new(
            SpacetimeRegime::Diffusive3D1D,
            SpacetimeCurve::Hilbert,
            -2,
            1,
        )
        .unwrap(),
    ]
}

fn time_and_z(cfg: SpacetimeConfig, level: u8) -> (u32, u64, u32) {
    let tb = cfg.time_bits(level);
    let bz = cfg.vertical_bits(level);
    (7, (1u64 << tb) - 1, (1u32 << bz) - 1)
}

/// Every well-formed hex key `(base_face, i, j, kind)` at levels 0 to 4 that decodes
/// must re-encode to itself, and exactly one address per cell may decode.
#[test]
fn ffi02_every_decodable_hex_key_reencodes_to_itself() {
    let grid = pentakis_a4();
    for cfg in alias_configs() {
        for level in 0..=4u8 {
            let (epoch, t_local, z) = time_and_z(cfg, level);
            let n = 1u32 << level;
            let mut decoded = 0u64;
            let mut aliases = Vec::new();
            for base_face in 0..60u8 {
                for i in 0..n {
                    for j in 0..n {
                        for kind in [
                            CellKind::HexStandard,
                            CellKind::HexCornerA,
                            CellKind::HexCornerC,
                        ] {
                            let key = SpacetimeKey::encode_lattice(
                                cfg,
                                epoch,
                                base_face,
                                u64::from(i),
                                j,
                                z,
                                t_local,
                                level,
                                kind,
                            )
                            .unwrap();
                            let Ok((cell, t_step, z_out)) = key.decode_hex_cell(&grid) else {
                                continue;
                            };
                            decoded += 1;
                            let again =
                                SpacetimeKey::encode_hex_cell(&grid, cfg, cell, t_step, z_out)
                                    .unwrap();
                            if again != key {
                                aliases.push((base_face, i, j, kind, key.raw(), again.raw()));
                            }
                        }
                    }
                }
            }
            assert!(
                aliases.is_empty(),
                "{cfg:?} level {level}: {} alias keys decode, first {:x?}",
                aliases.len(),
                aliases.first()
            );
            assert_eq!(decoded, grid.cell_count(level).unwrap(), "level {level}");
        }
    }
}

/// The alias key reported by the reviewer (level 3, rank 349) must be rejected.
#[test]
fn ffi02_reviewer_alias_key_is_rejected() {
    let grid = pentakis_a4();
    let alias = SpacetimeKey(0x1f54_aaba_52fc_5400_0000_0000_0000_0003);
    let canonical = SpacetimeKey(0x1f54_aaba_529d_3400_0000_0000_0000_0003);
    let (cell, t_step, z) = canonical.decode_hex_cell(&grid).unwrap();
    assert_eq!((cell.resolution, cell.vertex), (3, 349));
    let cfg = canonical.config().unwrap();
    assert_eq!(
        SpacetimeKey::encode_hex_cell(&grid, cfg, cell, t_step, z).unwrap(),
        canonical
    );
    assert!(alias.decode_hex_cell(&grid).is_err());
}

/// Every well-formed primal key at levels 0 to 4 (triangle `(i, j, up/down)` and raw
/// A4 digits) that decodes must re-encode to itself.
#[test]
fn ffi02_every_decodable_primal_key_reencodes_to_itself() {
    let grid = pentakis_a4();
    for cfg in alias_configs() {
        for level in 0..=4u8 {
            let (epoch, t_local, z) = time_and_z(cfg, level);
            let n = 1u32 << level;
            let mut decoded = 0u64;
            for base_face in 0..60u8 {
                for i in 0..n {
                    for j in 0..n {
                        for kind in [CellKind::PrimalTriUp, CellKind::PrimalTriDown] {
                            let key = SpacetimeKey::encode_lattice(
                                cfg,
                                epoch,
                                base_face,
                                u64::from(i),
                                j,
                                z,
                                t_local,
                                level,
                                kind,
                            )
                            .unwrap();
                            let Ok((lvl, face, t_step, z_out)) = key.decode_primal_face(&grid)
                            else {
                                continue;
                            };
                            decoded += 1;
                            let again = SpacetimeKey::encode_primal_face(
                                &grid, cfg, lvl, face, t_step, z_out,
                            )
                            .unwrap();
                            assert_eq!(again, key, "level {level} ({base_face},{i},{j},{kind:?})");
                        }
                    }
                }
                if cfg.curve == SpacetimeCurve::Morton {
                    for digits in 0..(1u64 << (2 * u32::from(level))) {
                        let key = SpacetimeKey::encode_lattice(
                            cfg,
                            epoch,
                            base_face,
                            digits,
                            0,
                            z,
                            t_local,
                            level,
                            CellKind::PrimalA4Digits,
                        )
                        .unwrap();
                        let (lvl, face, t_step, z_out) = key.decode_primal_face(&grid).unwrap();
                        let again = SpacetimeKey::encode_primal_a4_digits(
                            &grid, cfg, lvl, face, t_step, z_out,
                        )
                        .unwrap();
                        assert_eq!(again, key, "level {level} A4 digits {base_face}/{digits}");
                    }
                }
            }
            assert_eq!(decoded, grid.face_count(level).unwrap(), "level {level}");
        }
    }
}

/// Exhaustive encoder round trip at levels 0 to 3: every hex cell and every primal
/// face encodes, decodes to itself, and re-encodes to the same key.
#[test]
fn ffi02_encoder_keys_round_trip_exhaustively_levels_0_to_3() {
    let grid = pentakis_a4();
    for cfg in alias_configs() {
        for level in 0..=3u8 {
            let (epoch, t_local, z) = time_and_z(cfg, level);
            let time_step = (u64::from(epoch) << cfg.time_bits(level)) | t_local;
            for vertex in 0..grid.cell_count(level).unwrap() {
                let cell = HexCell {
                    resolution: level,
                    vertex,
                };
                let key = SpacetimeKey::encode_hex_cell(&grid, cfg, cell, time_step, z).unwrap();
                assert_eq!(key.decode_hex_cell(&grid).unwrap(), (cell, time_step, z));
            }
            for face in 0..grid.face_count(level).unwrap() {
                let key = SpacetimeKey::encode_primal_face(&grid, cfg, level, face, time_step, z)
                    .unwrap();
                assert_eq!(
                    key.decode_primal_face(&grid).unwrap(),
                    (level, face, time_step, z)
                );
                if cfg.curve == SpacetimeCurve::Morton {
                    let key = SpacetimeKey::encode_primal_a4_digits(
                        &grid, cfg, level, face, time_step, z,
                    )
                    .unwrap();
                    assert_eq!(
                        key.decode_primal_face(&grid).unwrap(),
                        (level, face, time_step, z)
                    );
                }
            }
        }
    }
}

// =============================================================================
// ST-01: `DecodedSpacetime::time_step` never panics
// =============================================================================

fn hand_built(regime: SpacetimeRegime, level: u8) -> DecodedSpacetime {
    DecodedSpacetime {
        version: KEY_VERSION,
        config: SpacetimeConfig::new(regime, SpacetimeCurve::Hilbert, 0, 0).unwrap(),
        epoch: 5,
        base_face: 0,
        i: 0,
        j: 0,
        z: 0,
        t_local: 1,
        kind: CellKind::HexStandard,
        level,
    }
}

#[test]
fn st01_time_step_saturates_for_out_of_range_level() {
    for (regime, level) in [
        (SpacetimeRegime::Diffusive2D1D, 20),
        (SpacetimeRegime::Diffusive2D1D, 32),
        (SpacetimeRegime::Diffusive2D1D, 40),
        (SpacetimeRegime::Diffusive3D1D, 255),
        (SpacetimeRegime::Hyperbolic2D1D, 27),
        (SpacetimeRegime::Hyperbolic2D1D, 64),
        (SpacetimeRegime::Hyperbolic3D1D, 200),
    ] {
        let d = hand_built(regime, level);
        assert_eq!(d.time_step(), u64::MAX, "{regime:?} level {level}");
        assert!(
            matches!(
                d.try_time_step(),
                Err(SpacetimeError::LevelOutOfRange { level: l, .. }) if l == level
            ),
            "{regime:?} level {level}"
        );
    }
}

#[test]
fn st01_time_step_unchanged_for_valid_levels() {
    for regime in [
        SpacetimeRegime::Hyperbolic2D1D,
        SpacetimeRegime::Diffusive2D1D,
        SpacetimeRegime::Hyperbolic3D1D,
        SpacetimeRegime::Diffusive3D1D,
    ] {
        let cfg = SpacetimeConfig::new(regime, SpacetimeCurve::Hilbert, 0, 0).unwrap();
        for level in 0..=cfg.max_level() {
            let d = hand_built(regime, level);
            let expected = (5u64 << cfg.time_bits(level)) | 1;
            assert_eq!(d.time_step(), expected, "{regime:?} level {level}");
            assert_eq!(d.try_time_step().unwrap(), expected);
        }
        // Values produced by the decoder agree with both accessors.
        let level = cfg.max_level();
        let t_local = (1u64 << cfg.time_bits(level)) - 1;
        let key = SpacetimeKey::encode_lattice(
            cfg,
            (1 << 20) - 1,
            59,
            0,
            0,
            0,
            t_local,
            level,
            CellKind::HexStandard,
        )
        .unwrap();
        let dec = key.decode_lattice().unwrap();
        let expected = (((1u64 << 20) - 1) << cfg.time_bits(level)) | t_local;
        assert_eq!(dec.time_step(), expected);
        assert_eq!(dec.try_time_step().unwrap(), expected);
    }
}
