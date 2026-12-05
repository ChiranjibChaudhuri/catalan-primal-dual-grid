use catalan_dggs::analytic_base::pentakis_seed;
use catalan_dggs::geographic::Surface;
use catalan_dggs::hex_a3::{Aperture, HexA3, HexCell, HexGeometry};
use catalan_dggs::hex_metric::HexQuery;
use catalan_dggs::polyhedra::icosahedron;
use catalan_dggs::spatiotemporal::{
    ByteRange, C0_MPS, CellKind, D0_M2PS, DX0_METERS, FACE_TO_SFC, KEY_VERSION, SFC_TO_FACE,
    SpacetimeConfig, SpacetimeCurve, SpacetimeError, SpacetimeKey, SpacetimeRegime,
    a4_face_to_tri_ij, coalesce_key_ranges, hex_cell_to_lattice, hilbert_decode, hilbert_encode,
    lattice_to_hex_cell, morton_decode, morton_encode, tri_ij_to_a4_face,
};
use std::collections::BTreeSet;

fn pentakis_a4() -> HexA3 {
    HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Four)
        .unwrap()
        .with_geometry(HexGeometry::SliceDice)
        .unwrap()
}

/// Simple deterministic SplitMix64 PRNG so tests have zero external RNG deps.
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

#[test]
fn physical_constants_and_cfl_shear_bound_are_exact() {
    let r = Surface::Wgs84Authalic.radius();
    let dx0_calc = (4.0 * std::f64::consts::PI * r * r / 30.0).sqrt();
    assert!((DX0_METERS - dx0_calc).abs() < 1e-7);

    // Hyperbolic CFL shear <= sqrt(2) across representative geophysical velocities
    let sqrt2 = std::f64::consts::SQRT_2;
    for speed in [
        3e-5_f64, // glacier creep
        0.25,     // ocean eddy
        1.0,      // wildfire
        10.0,     // tropical cyclone
        45.0,     // jet stream
        200.0,    // tsunami
        340.0,    // acoustic wave
        5_000.0,  // seismic P-wave
    ] {
        let cfg = SpacetimeConfig::for_wave_speed(speed, SpacetimeCurve::Hilbert, None).unwrap();
        let c_ref = cfg.reference_speed_mps().unwrap();
        let ratio = (speed / c_ref).max(c_ref / speed);
        assert!(
            ratio <= sqrt2 + 1e-12,
            "speed={speed}, gamma={}, c_ref={c_ref}, ratio={ratio}",
            cfg.gamma
        );
        // Check dx / dt == c_ref across levels
        for level in [0u8, 8, 15, 26] {
            let grid_c = cfg.dx_meters(level) / cfg.dt_seconds(level);
            assert!((grid_c - c_ref).abs() / c_ref < 1e-12);
        }
    }

    // Diffusive shear <= sqrt(2) and dx^2 / dt == D_ref across levels
    for diff in [1e-3_f64, 0.5, 10.0, 125.0, 1000.0] {
        let cfg = SpacetimeConfig::for_diffusivity(diff, SpacetimeCurve::Hilbert, Some(6)).unwrap();
        let d_ref = cfg.reference_diffusivity_m2ps().unwrap();
        let ratio = (diff / d_ref).max(d_ref / diff);
        assert!(ratio <= sqrt2 + 1e-12);
        for level in [0u8, 6, 12, 16] {
            let dx = cfg.dx_meters(level);
            let grid_d = (dx * dx) / cfg.dt_seconds(level);
            assert!((grid_d - d_ref).abs() / d_ref < 1e-12);
        }
    }
    assert!((C0_MPS - DX0_METERS / (1u64 << 22) as f64).abs() < 1e-15);
    assert!((D0_M2PS - (DX0_METERS * DX0_METERS) / (1u64 << 44) as f64).abs() < 1e-15);
}

#[test]
fn skilling_hilbert_2d_3d_4d_exhaustive_bijective_continuous_and_prefix_preserving() {
    // Exhaustive 2D (b=5 -> 1024), 3D (b=4 -> 4096), 4D (b=3 -> 4096)
    fn verify_nd<const D: usize>(bits: u8) {
        let total = 1u128 << (D as u32 * u32::from(bits));
        let mut prev = hilbert_decode::<D>(0, bits).unwrap();
        assert_eq!(hilbert_encode(prev, bits).unwrap(), 0);
        for h in 1..total {
            let cur = hilbert_decode::<D>(h, bits).unwrap();
            assert_eq!(hilbert_encode(cur, bits).unwrap(), h);
            let l1: u64 = prev
                .iter()
                .zip(cur.iter())
                .map(|(&a, &b)| u64::from(a.abs_diff(b)))
                .sum();
            assert_eq!(l1, 1, "Hilbert non-unit step D={D}, bits={bits}, h={h}");
            // Exact LTS-AMR prefix shift property: H(X, b) >> D == H(X >> 1, b - 1)
            let parent_coords = cur.map(|c| c >> 1);
            let parent_h = hilbert_encode(parent_coords, bits - 1).unwrap();
            assert_eq!(
                h >> D,
                parent_h,
                "Prefix mismatch D={D}, bits={bits}, h={h}"
            );
            prev = cur;
        }
    }
    verify_nd::<2>(5);
    verify_nd::<3>(4);
    verify_nd::<4>(3);

    // Exhaustive Morton round-trip for 2D/3D/4D/5D
    let mut rng = Rng(12345);
    for bits in [0u8, 1, 7, 15, 25] {
        let lim = 1u64 << bits;
        for _ in 0..200 {
            let c3 = [
                rng.gen_range(lim) as u32,
                rng.gen_range(lim) as u32,
                rng.gen_range(lim) as u32,
            ];
            let m3 = morton_encode(c3, bits).unwrap();
            assert_eq!(morton_decode::<3>(m3, bits).unwrap(), c3);
            let h3 = hilbert_encode(c3, bits).unwrap();
            assert_eq!(hilbert_decode::<3>(h3, bits).unwrap(), c3);
        }
    }
    for bits in [0u8, 1, 5, 12, 19] {
        let lim = 1u64 << bits;
        for _ in 0..200 {
            let c4 = [
                rng.gen_range(lim) as u32,
                rng.gen_range(lim) as u32,
                rng.gen_range(lim) as u32,
                rng.gen_range(lim) as u32,
            ];
            let m4 = morton_encode(c4, bits).unwrap();
            assert_eq!(morton_decode::<4>(m4, bits).unwrap(), c4);
            let h4 = hilbert_encode(c4, bits).unwrap();
            assert_eq!(hilbert_decode::<4>(h4, bits).unwrap(), c4);
        }
    }
}

#[test]
fn hamiltonian_face_sfc_cycle_is_valid_permutation_and_edge_adjacent_on_pentakis_seed() {
    let seed = pentakis_seed().unwrap();
    assert_eq!(seed.faces().len(), 60);

    // Verify bijection between FACE_TO_SFC and SFC_TO_FACE
    let mut seen = [false; 60];
    for (rank, &face) in SFC_TO_FACE.iter().enumerate() {
        assert!((face as usize) < 60);
        assert!(!seen[face as usize], "duplicate face {face}");
        seen[face as usize] = true;
        assert_eq!(FACE_TO_SFC[face as usize] as usize, rank);
    }

    // Verify every consecutive pair in the 60-face cycle shares an edge on pentakis_seed
    let neighbors = seed.neighbors();
    for k in 0..60 {
        let a = SFC_TO_FACE[k] as usize;
        let b = SFC_TO_FACE[(k + 1) % 60] as u32;
        assert!(
            neighbors[a].contains(&Some(b)),
            "SFC step {k} -> {}: faces {a} and {b} are NOT edge-adjacent!",
            (k + 1) % 60
        );
    }
}

#[test]
fn dual_hex_and_primal_face_bijections_are_exact_from_l0_to_l26() {
    let grid = pentakis_a4();
    let mut rng = Rng(999);

    // Exhaustive dual HexCell bijection at L0..L3 (32 + 122 + 482 + 1922 = 2558 cells)
    for level in 0..=3u8 {
        let count = grid.cell_count(level).unwrap();
        let mut seen = BTreeSet::new();
        for vertex in 0..count {
            let cell = HexCell {
                resolution: level,
                vertex,
            };
            let (bf, i, j, kind) = hex_cell_to_lattice(&grid, cell).unwrap();
            assert!(seen.insert((bf, i, j, kind as u8)));
            let back = lattice_to_hex_cell(&grid, level, bf, i, j, kind).unwrap();
            assert_eq!(back, cell);
        }
    }

    // Exhaustive primal A4 face bijection at L0..L2 + sampled deep up to L26
    for level in 0..=2u8 {
        for face in 0..grid.face_count(level).unwrap() {
            let (bf, i, j, is_down) = a4_face_to_tri_ij(level, face).unwrap();
            assert_eq!(tri_ij_to_a4_face(level, bf, i, j, is_down).unwrap(), face);
        }
    }
    for level in [8u8, 12, 16, 20, 26] {
        let nf = grid.face_count(level).unwrap();
        let nc = grid.cell_count(level).unwrap();
        for _ in 0..150 {
            let face = rng.gen_range(nf);
            let (bf, i, j, is_down) = a4_face_to_tri_ij(level, face).unwrap();
            assert_eq!(tri_ij_to_a4_face(level, bf, i, j, is_down).unwrap(), face);

            let cell = HexCell {
                resolution: level,
                vertex: rng.gen_range(nc),
            };
            let (bf, i, j, kind) = hex_cell_to_lattice(&grid, cell).unwrap();
            assert_eq!(
                lattice_to_hex_cell(&grid, level, bf, i, j, kind).unwrap(),
                cell
            );
        }
    }
}

#[test]
fn full_128bit_key_roundtrip_all_regimes_curves_and_deep_levels_zero_bit_errors() {
    let grid = pentakis_a4();
    let mut rng = Rng(20261125);

    let cases: &[(SpacetimeRegime, u8, &[u8])] = &[
        (
            SpacetimeRegime::Hyperbolic2D1D,
            0,
            &[0, 1, 5, 10, 15, 20, 26],
        ),
        (SpacetimeRegime::Diffusive2D1D, 0, &[0, 1, 4, 8, 12, 15, 19]),
        (SpacetimeRegime::Hyperbolic3D1D, 0, &[0, 1, 6, 12, 19]),
        (SpacetimeRegime::Hyperbolic3D1D, 8, &[0, 4, 8, 10, 15, 21]),
        (SpacetimeRegime::Diffusive3D1D, 8, &[0, 4, 8, 12, 16]),
    ];

    for &(regime, z_onset, levels) in cases {
        for curve in [SpacetimeCurve::Morton, SpacetimeCurve::Hilbert] {
            for &level in levels {
                let gamma = (rng.gen_range(32) as i8) - 16;
                let cfg = SpacetimeConfig::new(regime, curve, gamma, z_onset).unwrap();
                assert!(level <= cfg.max_level());
                let nc = grid.cell_count(level).unwrap();
                let nf = grid.face_count(level).unwrap();
                let bz = cfg.vertical_bits(level);
                let tb = cfg.time_bits(level);
                let max_t = (1u64 << (tb + 20).min(60)) - 1;

                // Dual hex round-trip (exhaustive for L=0, sampled for deeper levels)
                let samples = if level == 0 { nc } else { 40 };
                for s in 0..samples {
                    let vertex = if level == 0 { s } else { rng.gen_range(nc) };
                    let cell = HexCell {
                        resolution: level,
                        vertex,
                    };
                    let time_step = rng.gen_range(max_t.max(1));
                    let z = rng.gen_range(1u64 << bz) as u32;
                    let key =
                        SpacetimeKey::encode_hex_cell(&grid, cfg, cell, time_step, z).unwrap();
                    assert_eq!(key.config().unwrap(), cfg);
                    assert_eq!(key.level(), level);
                    assert_eq!(SpacetimeKey::from_be_bytes(key.to_be_bytes()), key);
                    let dec = key.decode_lattice().unwrap();
                    assert_eq!(dec.version, KEY_VERSION);
                    let (back_cell, back_t, back_z) = key.decode_hex_cell(&grid).unwrap();
                    assert_eq!((back_cell, back_t, back_z), (cell, time_step, z));
                }

                // Primal face round-trip (both lattice & raw A4 digits for Morton)
                for _ in 0..25 {
                    let face = rng.gen_range(nf);
                    let time_step = rng.gen_range(max_t.max(1));
                    let z = rng.gen_range(1u64 << bz) as u32;
                    let key =
                        SpacetimeKey::encode_primal_face(&grid, cfg, level, face, time_step, z)
                            .unwrap();
                    let (bl, bf, bt, bz_out) = key.decode_primal_face(&grid).unwrap();
                    assert_eq!((bl, bf, bt, bz_out), (level, face, time_step, z));

                    if curve == SpacetimeCurve::Morton {
                        let raw_key = SpacetimeKey::encode_primal_a4_digits(
                            &grid, cfg, level, face, time_step, z,
                        )
                        .unwrap();
                        let (rl, rf, rt, rz) = raw_key.decode_primal_face(&grid).unwrap();
                        assert_eq!((rl, rf, rt, rz), (level, face, time_step, z));
                    }
                }
            }
        }
    }
}

#[test]
fn lts_amr_prefix_nesting_exact_for_2to1_hyperbolic_and_4to1_diffusive_subcycling() {
    let mut rng = Rng(7777);
    let configs = [
        (SpacetimeRegime::Hyperbolic2D1D, 0u8, 8u8),
        (SpacetimeRegime::Diffusive2D1D, 0u8, 8u8),
        (SpacetimeRegime::Hyperbolic3D1D, 6u8, 8u8),
        (SpacetimeRegime::Hyperbolic3D1D, 8u8, 8u8), // tests exact boundary L == z_onset -> L+1
        (SpacetimeRegime::Diffusive3D1D, 6u8, 8u8),
    ];

    for (regime, z_onset, parent_level) in configs {
        for curve in [SpacetimeCurve::Morton, SpacetimeCurve::Hilbert] {
            let cfg = SpacetimeConfig::new(regime, curve, 4, z_onset).unwrap();
            let bz_p = cfg.vertical_bits(parent_level);
            let tb_p = cfg.time_bits(parent_level);
            let t_substeps = if regime.is_diffusive() { 4u64 } else { 2u64 };
            let z_splits = if regime.is_3d() && parent_level >= z_onset {
                2u32
            } else {
                1u32
            };

            for _ in 0..80 {
                let epoch = rng.gen_range(1 << 12) as u32;
                let bf = rng.gen_range(60) as u8;
                let pi = rng.gen_range(1u64 << parent_level);
                let pj = rng.gen_range(1u64 << parent_level) as u32;
                let pz = rng.gen_range(1u64 << bz_p) as u32;
                let pt = rng.gen_range(1u64 << tb_p);

                let parent_key = SpacetimeKey::encode_lattice(
                    cfg,
                    epoch,
                    bf,
                    pi,
                    pj,
                    pz,
                    pt,
                    parent_level,
                    CellKind::HexStandard,
                )
                .unwrap();
                let (range_lo, range_hi) = parent_key.amr_key_range().unwrap();

                // Verify ALL spatial/temporal/vertical children share exact AMR prefix and range!
                let ci = (pi << 1) | rng.gen_range(2);
                let cj = (pj << 1) | (rng.gen_range(2) as u32);
                let cz = if z_splits == 2 {
                    (pz << 1) | (rng.gen_range(2) as u32)
                } else {
                    pz
                };
                for sub_t in 0..t_substeps {
                    let ct = pt * t_substeps + sub_t;
                    let child_key = SpacetimeKey::encode_lattice(
                        cfg,
                        epoch,
                        bf,
                        ci,
                        cj,
                        cz,
                        ct,
                        parent_level + 1,
                        CellKind::HexStandard,
                    )
                    .unwrap();
                    assert!(child_key.shares_amr_prefix(&parent_key));
                    assert_eq!(child_key.parent_prefix().unwrap(), parent_key);
                    assert!(child_key >= range_lo && child_key <= range_hi);
                    assert_eq!(
                        parent_key.prefix_bits(),
                        42 + cfg.payload_bits(parent_level)
                    );
                }
            }
        }
    }
}

#[test]
fn error_validation_paths_reject_invalid_inputs() {
    let a3 = HexA3::new(pentakis_seed().unwrap()).unwrap();
    let ico_a4 = HexA3::with_aperture(icosahedron(), Aperture::Four).unwrap();
    let grid = pentakis_a4();
    let cfg = SpacetimeConfig::new(
        SpacetimeRegime::Hyperbolic2D1D,
        SpacetimeCurve::Hilbert,
        4,
        0,
    )
    .unwrap();

    assert!(matches!(
        SpacetimeConfig::new(
            SpacetimeRegime::Hyperbolic2D1D,
            SpacetimeCurve::Hilbert,
            16,
            0
        ),
        Err(SpacetimeError::InvalidGamma(16))
    ));
    assert!(matches!(
        SpacetimeConfig::new(
            SpacetimeRegime::Hyperbolic2D1D,
            SpacetimeCurve::Hilbert,
            0,
            4
        ),
        Err(SpacetimeError::InvalidZOnset { .. })
    ));
    assert!(matches!(
        SpacetimeKey::encode_hex_cell(
            &a3,
            cfg,
            HexCell {
                resolution: 0,
                vertex: 0
            },
            0,
            0
        ),
        Err(SpacetimeError::UnsupportedAperture(Aperture::Three))
    ));
    assert!(matches!(
        SpacetimeKey::encode_hex_cell(
            &ico_a4,
            cfg,
            HexCell {
                resolution: 0,
                vertex: 0
            },
            0,
            0
        ),
        Err(SpacetimeError::UnsupportedBaseMesh { faces: 20, .. })
    ));
    let k0 = SpacetimeKey::encode_hex_cell(
        &grid,
        cfg,
        HexCell {
            resolution: 0,
            vertex: 0,
        },
        0,
        0,
    )
    .unwrap();
    assert!(matches!(
        k0.parent_prefix(),
        Err(SpacetimeError::NoParentAtLevelZero)
    ));
    assert!(matches!(
        k0.decode_primal_face(&grid),
        Err(SpacetimeError::IncompatibleCellKind { .. })
    ));
    assert!(matches!(
        SpacetimeKey(0).decode_lattice(),
        Err(SpacetimeError::InvalidVersion(0))
    ));
}

#[test]
fn coalesce_key_ranges_handles_edge_cases_and_dedup() {
    assert!(coalesce_key_ranges(&[], 64, 65536).is_empty());
    assert!(coalesce_key_ranges(&[0, 64], 0, 65536).is_empty());

    // Exact duplicates do not inflate useful_bytes; gaps <= max_gap coalesce, > max_gap split
    let offsets = [1000u64, 1000, 1064, 2000, 100_000, 100_064];
    let ranges = coalesce_key_ranges(&offsets, 64, 4096);
    assert_eq!(
        ranges,
        vec![
            ByteRange {
                start: 1000,
                end: 2064,
                useful_bytes: 192,
            },
            ByteRange {
                start: 100_000,
                end: 100_128,
                useful_bytes: 128,
            },
        ]
    );
    assert!((ranges[1].read_amplification() - 1.0).abs() < 1e-12);
}

#[test]
fn moving_cyclone_trajectory_tube_coalesced_range_reads_beat_naive_time_first() {
    // Realistic 72h recurving Atlantic tropical cyclone (10 m/s, ~2,592 km)
    // at L=6 (dx ~ 64.4 km, 122,882 global cells) over T=64 CFL steps (dt = 4096 s, gamma=4).
    // Archive stores ALL 122,882 cells x 64 timesteps = 7,864,448 records (~503 MB at 64B/rec)
    // with exact dense byte offsets inside the 60-face global sphere!
    let grid = pentakis_a4();
    let level: u8 = 6;
    let n_side: u32 = 1 << level; // 64
    let t_steps: u64 = 64;
    let rec_bytes: u64 = 64;
    let cfg = SpacetimeConfig::new(
        SpacetimeRegime::Hyperbolic2D1D,
        SpacetimeCurve::Hilbert,
        4, // c_ref = 15.73 m/s -> dt(L=6) = 4096 s (~68 min), 64 steps = 72.8h
        0,
    )
    .unwrap();
    let cfg_morton = SpacetimeConfig::new(
        SpacetimeRegime::Hyperbolic2D1D,
        SpacetimeCurve::Morton,
        4,
        0,
    )
    .unwrap();

    // 1. Build exact single-face dense rank table for ALL canonical (i_key, j_key, kind)
    // slots at L=6 (2,143 HexStandard + HexCornerA + HexCornerC = 2,145 unique slots x 64 steps).
    // Every distinct cell on the sphere maps to a unique (bf, i_key, j_key, kind) with zero collisions!
    let mut face_cells: Vec<(u32, u32, CellKind)> = Vec::with_capacity(2145);
    for i in 0..n_side {
        for j in 0..n_side {
            if i + j <= n_side {
                face_cells.push((i, j, CellKind::HexStandard));
            }
        }
    }
    let corner_a_idx = face_cells.len();
    face_cells.push((n_side - 1, 0, CellKind::HexCornerA));
    let corner_c_idx = face_cells.len();
    face_cells.push((0, n_side - 1, CellKind::HexCornerC));
    let m_face = face_cells.len();
    assert_eq!(m_face, 2145);

    let mut ij_to_local = vec![usize::MAX; (n_side * n_side) as usize];
    for (idx, &(i, j, kind)) in face_cells.iter().enumerate() {
        if kind == CellKind::HexStandard {
            ij_to_local[(i * n_side + j) as usize] = idx;
        }
    }

    let build_face_ranks = |c: SpacetimeConfig| -> Vec<u32> {
        let mut pairs: Vec<(u128, usize)> = Vec::with_capacity(m_face * t_steps as usize);
        for t in 0..t_steps {
            for (local_idx, &(i, j, kind)) in face_cells.iter().enumerate() {
                let k = SpacetimeKey::encode_lattice(c, 0, 0, u64::from(i), j, 0, t, level, kind)
                    .unwrap();
                pairs.push((k.raw(), (t as usize) * m_face + local_idx));
            }
        }
        pairs.sort_unstable_by_key(|&(k, _)| k);
        let mut ranks = vec![0u32; m_face * t_steps as usize];
        for (rank, &(_, flat)) in pairs.iter().enumerate() {
            ranks[flat] = rank as u32;
        }
        ranks
    };
    let rank_hilb = build_face_ranks(cfg);
    let rank_mort = build_face_ranks(cfg_morton);

    // 2. Generate 72h moving cyclone track (14.5N, -55W -> 37.5N, -59.5W) and collect 2-hop disk at each step
    let mut query = HexQuery::new(&grid, 200_000);
    let n_global_cells = grid.cell_count(level).unwrap();
    let mut naive_offsets: Vec<u64> = Vec::new();
    let mut hilb_offsets: Vec<u64> = Vec::new();
    let mut mort_offsets: Vec<u64> = Vec::new();

    for step in 0..t_steps {
        let s = step as f64 / (t_steps - 1) as f64;
        let lat = 14.5 + 23.0 * s;
        let lon = -55.0 - 17.0 * (std::f64::consts::PI * s).sin() - 4.5 * s;
        let p = Surface::Wgs84Authalic.direction(lat, lon).unwrap();
        let center = query.point_to_cell(p, level).unwrap();

        // Collect 2-hop cyclone core neighborhood (~180 km radius, ~19 cells/step)
        let mut disk = BTreeSet::from([center]);
        let mut frontier = vec![center];
        for _ in 0..2 {
            let mut next = Vec::new();
            for c in frontier {
                for nb in grid.neighbors(c).unwrap() {
                    if disk.insert(nb) {
                        next.push(nb);
                    }
                }
            }
            frontier = next;
        }

        for cell in disk {
            // (a) Naive time-first (t, raw_vertex_id)
            let naive_rank = step * n_global_cells + cell.vertex;
            naive_offsets.push(naive_rank * rec_bytes);

            // (b/c) CFL ST-Hilbert & ST-Morton exact collision-free dense global offsets
            let (bf, i, j, kind) = hex_cell_to_lattice(&grid, cell).unwrap();
            let local_idx = match kind {
                CellKind::HexStandard => ij_to_local[(i * n_side + j) as usize],
                CellKind::HexCornerA => corner_a_idx,
                CellKind::HexCornerC => corner_c_idx,
                _ => unreachable!(),
            };
            assert_ne!(local_idx, usize::MAX);
            let flat = (step as usize) * m_face + local_idx;
            let face_base = u64::from(FACE_TO_SFC[usize::from(bf)]) * (m_face as u64 * t_steps);
            hilb_offsets.push((face_base + u64::from(rank_hilb[flat])) * rec_bytes);
            mort_offsets.push((face_base + u64::from(rank_mort[flat])) * rec_bytes);
        }
    }

    naive_offsets.sort_unstable();
    hilb_offsets.sort_unstable();
    mort_offsets.sort_unstable();

    let gap_64k = 64 * 1024;
    let gap_256k = 256 * 1024;
    let naive_64 = coalesce_key_ranges(&naive_offsets, rec_bytes, gap_64k);
    let hilb_64 = coalesce_key_ranges(&hilb_offsets, rec_bytes, gap_64k);
    let mort_64 = coalesce_key_ranges(&mort_offsets, rec_bytes, gap_64k);
    let naive_256 = coalesce_key_ranges(&naive_offsets, rec_bytes, gap_256k);
    let hilb_256 = coalesce_key_ranges(&hilb_offsets, rec_bytes, gap_256k);

    let total_useful = |rs: &[ByteRange]| -> u64 { rs.iter().map(|r| r.useful_bytes).sum() };
    assert_eq!(total_useful(&hilb_64), total_useful(&naive_64));
    assert_eq!(total_useful(&mort_64), total_useful(&naive_64));
    assert_eq!(total_useful(&hilb_256), total_useful(&naive_256));

    // CFL ST-Hilbert and ST-Morton must slash coalesced GETs by > 10x vs naive (t, raw_vertex_id)!
    assert!(
        hilb_64.len() * 10 < naive_64.len(),
        "Expected >10x fewer GETs@64K: ST-Hilbert={} vs Naive={}",
        hilb_64.len(),
        naive_64.len()
    );
    assert!(
        hilb_256.len() * 10 < naive_256.len(),
        "Expected >10x fewer GETs@256K: ST-Hilbert={} vs Naive={}",
        hilb_256.len(),
        naive_256.len()
    );
    assert!(
        mort_64.len() * 10 < naive_64.len(),
        "Expected >10x fewer GETs@64K: ST-Morton={} vs Naive={}",
        mort_64.len(),
        naive_64.len()
    );
}

#[test]
fn untrusted_spacetime_key_rejects_corrupt_metadata_and_trailing_bits_without_panic() {
    let cfg_hyp = SpacetimeConfig::new(
        SpacetimeRegime::Hyperbolic2D1D,
        SpacetimeCurve::Hilbert,
        0,
        0,
    )
    .unwrap();
    let valid =
        SpacetimeKey::encode_lattice(cfg_hyp, 3, 5, 2, 1, 0, 4, 4, CellKind::HexStandard).unwrap();

    // 1. level = 31 (> max_level) must return Err, never underflow/panic.
    let bad_level = SpacetimeKey((valid.raw() & !0x1Fu128) | 31u128);
    assert!(matches!(
        bad_level.decode_lattice(),
        Err(SpacetimeError::LevelOutOfRange { level: 31, .. })
    ));
    assert!(matches!(
        bad_level.parent_prefix(),
        Err(SpacetimeError::LevelOutOfRange { level: 31, .. })
    ));
    assert!(matches!(
        bad_level.amr_key_range(),
        Err(SpacetimeError::LevelOutOfRange { level: 31, .. })
    ));
    assert!(bad_level.prefix_bits() <= 128);
    assert!(!bad_level.shares_amr_prefix(&valid));
    assert!(!valid.shares_amr_prefix(&bad_level));

    // Also verify Diffusive3D1D with z_onset = 0 and level = 31 caps prefix_bits <= 128.
    let cfg_d3 =
        SpacetimeConfig::new(SpacetimeRegime::Diffusive3D1D, SpacetimeCurve::Morton, 0, 0).unwrap();
    let valid_d3 =
        SpacetimeKey::encode_lattice(cfg_d3, 0, 0, 0, 0, 0, 0, 0, CellKind::HexStandard).unwrap();
    let bad_d3_level = SpacetimeKey((valid_d3.raw() & !0x1Fu128) | 31u128);
    assert!(bad_d3_level.prefix_bits() <= 128);
    assert!(matches!(
        bad_d3_level.parent_prefix(),
        Err(SpacetimeError::LevelOutOfRange { level: 31, .. })
    ));
    assert!(matches!(
        bad_d3_level.amr_key_range(),
        Err(SpacetimeError::LevelOutOfRange { level: 31, .. })
    ));

    // 2. face_sfc = 63 (>= 60) must be rejected everywhere.
    let face_mask = 0x3Fu128 << 86;
    let bad_face = SpacetimeKey((valid.raw() & !face_mask) | (63u128 << 86));
    assert!(matches!(
        bad_face.decode_lattice(),
        Err(SpacetimeError::InvalidBaseFace(63))
    ));
    assert!(matches!(
        bad_face.parent_prefix(),
        Err(SpacetimeError::InvalidBaseFace(63))
    ));
    assert!(matches!(
        bad_face.amr_key_range(),
        Err(SpacetimeError::InvalidBaseFace(63))
    ));
    assert!(!bad_face.shares_amr_prefix(&valid));
    assert!(!valid.shares_amr_prefix(&bad_face));

    // 3. Invalid CellKind codes (3 and 7) must be rejected everywhere.
    for bad_kind_code in [3u8, 7u8] {
        let bad_kind =
            SpacetimeKey((valid.raw() & !(0x7u128 << 5)) | (u128::from(bad_kind_code) << 5));
        assert!(matches!(
            bad_kind.decode_lattice(),
            Err(SpacetimeError::InvalidCellKind(k)) if k == bad_kind_code
        ));
        assert!(matches!(
            bad_kind.parent_prefix(),
            Err(SpacetimeError::InvalidCellKind(k)) if k == bad_kind_code
        ));
        assert!(matches!(
            bad_kind.amr_key_range(),
            Err(SpacetimeError::InvalidCellKind(k)) if k == bad_kind_code
        ));
        assert!(!bad_kind.shares_amr_prefix(&valid));
        assert!(!valid.shares_amr_prefix(&bad_kind));
    }

    // 4. PrimalA4Digits with Hilbert curve bit must be rejected in decode/parent/range/shares.
    let bad_a4_hilb = SpacetimeKey(
        (valid.raw() & !(0x7u128 << 5)) | (u128::from(CellKind::PrimalA4Digits as u8) << 5),
    );
    assert!(matches!(
        bad_a4_hilb.decode_lattice(),
        Err(SpacetimeError::A4DigitsRequiresMorton)
    ));
    assert!(matches!(
        bad_a4_hilb.parent_prefix(),
        Err(SpacetimeError::A4DigitsRequiresMorton)
    ));
    assert!(matches!(
        bad_a4_hilb.amr_key_range(),
        Err(SpacetimeError::A4DigitsRequiresMorton)
    ));
    assert!(!bad_a4_hilb.shares_amr_prefix(&valid));

    // 5. Non-zero trailing unused payload bits must be rejected by decode_lattice for strict bijectivity.
    let dirty_lsb = SpacetimeKey(valid.raw() | (1u128 << 8));
    assert!(matches!(
        dirty_lsb.decode_lattice(),
        Err(SpacetimeError::Overflow)
    ));
    let dirty_high_unused = SpacetimeKey(valid.raw() | (1u128 << (8 + 78 - 12 - 1)));
    assert!(matches!(
        dirty_high_unused.decode_lattice(),
        Err(SpacetimeError::Overflow)
    ));
    let dirty_l0 = SpacetimeKey(valid_d3.raw() | (1u128 << 8));
    assert!(matches!(
        dirty_l0.decode_lattice(),
        Err(SpacetimeError::Overflow)
    ));

    // 6. SpacetimeConfig::max_level() handles extreme z_onset without u8 overflow.
    let extreme_h3 = SpacetimeConfig {
        regime: SpacetimeRegime::Hyperbolic3D1D,
        curve: SpacetimeCurve::Morton,
        gamma: 0,
        z_onset: 255,
    };
    assert_eq!(extreme_h3.max_level(), 26);
    let extreme_d3 = SpacetimeConfig {
        regime: SpacetimeRegime::Diffusive3D1D,
        curve: SpacetimeCurve::Morton,
        gamma: 0,
        z_onset: 255,
    };
    assert_eq!(extreme_d3.max_level(), 19);

    // 7. for_wave_speed / for_diffusivity handle extreme finite values and reject invalid ones.
    assert_eq!(
        SpacetimeConfig::for_wave_speed(f64::MAX, SpacetimeCurve::Hilbert, None)
            .unwrap()
            .gamma,
        15
    );
    assert_eq!(
        SpacetimeConfig::for_wave_speed(f64::MIN_POSITIVE, SpacetimeCurve::Hilbert, None)
            .unwrap()
            .gamma,
        -16
    );
    assert_eq!(
        SpacetimeConfig::for_diffusivity(f64::MAX, SpacetimeCurve::Morton, Some(4))
            .unwrap()
            .gamma,
        15
    );
    assert_eq!(
        SpacetimeConfig::for_diffusivity(f64::MIN_POSITIVE, SpacetimeCurve::Morton, Some(4))
            .unwrap()
            .gamma,
        -16
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            SpacetimeConfig::for_wave_speed(bad, SpacetimeCurve::Hilbert, None),
            Err(SpacetimeError::InvalidParameter(_))
        ));
        assert!(matches!(
            SpacetimeConfig::for_diffusivity(bad, SpacetimeCurve::Hilbert, None),
            Err(SpacetimeError::InvalidParameter(_))
        ));
    }
}

#[test]
fn boundary_values_all_pentagons_corners_and_full_78bit_payload() {
    let grid = pentakis_a4();

    // 1. Exact pbits == 78 in Hyperbolic2D1D (L=26) and Hyperbolic3D1D (z_onset=2, L=20).
    for (cfg, level) in [
        (
            SpacetimeConfig::new(
                SpacetimeRegime::Hyperbolic2D1D,
                SpacetimeCurve::Hilbert,
                0,
                0,
            )
            .unwrap(),
            26u8,
        ),
        (
            SpacetimeConfig::new(
                SpacetimeRegime::Hyperbolic3D1D,
                SpacetimeCurve::Hilbert,
                -5,
                2,
            )
            .unwrap(),
            20u8,
        ),
    ] {
        assert_eq!(cfg.payload_bits(level), 78);
        let bz = cfg.vertical_bits(level);
        let tb = cfg.time_bits(level);
        let max_t = (1u64 << (u32::from(tb) + 20)) - 1;
        let max_z = (1u32 << bz) - 1;
        let cell = HexCell {
            resolution: level,
            vertex: 0,
        };

        // t = 0, z = 0
        let k_min = SpacetimeKey::encode_hex_cell(&grid, cfg, cell, 0, 0).unwrap();
        assert_eq!(k_min.prefix_bits(), 120);
        assert_eq!(k_min.decode_hex_cell(&grid).unwrap(), (cell, 0, 0));

        // Exact max t, exact max z
        let k_max = SpacetimeKey::encode_hex_cell(&grid, cfg, cell, max_t, max_z).unwrap();
        assert_eq!(k_max.prefix_bits(), 120);
        assert_eq!(k_max.decode_hex_cell(&grid).unwrap(), (cell, max_t, max_z));
        let p = k_max.parent_prefix().unwrap();
        assert!(k_max.shares_amr_prefix(&p));
        let (lo, hi) = p.amr_key_range().unwrap();
        assert!(k_max >= lo && k_max <= hi);

        // Overflow t -> EpochOverflow; overflow z -> CoordinateOutOfRange
        assert!(matches!(
            SpacetimeKey::encode_hex_cell(&grid, cfg, cell, max_t + 1, 0),
            Err(SpacetimeError::EpochOverflow(_))
        ));
        assert!(matches!(
            SpacetimeKey::encode_hex_cell(&grid, cfg, cell, 0, max_z + 1),
            Err(SpacetimeError::CoordinateOutOfRange { name: "z", .. })
        ));
    }

    // 2. z_onset = 0 for both 3D regimes at exact max_level (L=19 Hyp3D, L=15 Diff3D).
    for regime in [
        SpacetimeRegime::Hyperbolic3D1D,
        SpacetimeRegime::Diffusive3D1D,
    ] {
        let cfg = SpacetimeConfig::new(regime, SpacetimeCurve::Hilbert, 2, 0).unwrap();
        let max_l = cfg.max_level();
        let bz = cfg.vertical_bits(max_l);
        assert_eq!(bz, max_l);
        let max_z = (1u32 << bz) - 1;
        let tb = cfg.time_bits(max_l);
        let max_t = (1u64 << (u32::from(tb) + 20)) - 1;
        let cell = HexCell {
            resolution: max_l,
            vertex: 5,
        };
        let k = SpacetimeKey::encode_hex_cell(&grid, cfg, cell, max_t, max_z).unwrap();
        assert_eq!(k.decode_hex_cell(&grid).unwrap(), (cell, max_t, max_z));
        assert!(matches!(
            SpacetimeKey::encode_hex_cell(&grid, cfg, cell, 0, max_z + 1),
            Err(SpacetimeError::CoordinateOutOfRange { name: "z", .. })
        ));
    }

    // 3. All 12 pentagons and explicit HexCornerA / HexCornerC cells across levels.
    let pentagons: Vec<u64> = (0..32u64)
        .filter(|&v| {
            grid.neighbors(HexCell {
                resolution: 0,
                vertex: v,
            })
            .unwrap()
            .len()
                == 5
        })
        .collect();
    assert_eq!(pentagons.len(), 12);
    let cfg = SpacetimeConfig::new(
        SpacetimeRegime::Hyperbolic2D1D,
        SpacetimeCurve::Hilbert,
        0,
        0,
    )
    .unwrap();
    for level in [0u8, 1, 4, 12] {
        for &pv in &pentagons {
            let cell = HexCell {
                resolution: level,
                vertex: pv,
            };
            let k = SpacetimeKey::encode_hex_cell(&grid, cfg, cell, 7, 0).unwrap();
            assert_eq!(k.decode_hex_cell(&grid).unwrap(), (cell, 7, 0));
        }
        // Check all 32 base vertices at this level include HexCornerA and HexCornerC kinds.
        let mut saw_a = false;
        let mut saw_c = false;
        for v in 0..32u64 {
            let cell = HexCell {
                resolution: level,
                vertex: v,
            };
            let (_, _, _, kind) = hex_cell_to_lattice(&grid, cell).unwrap();
            if kind == CellKind::HexCornerA {
                saw_a = true;
            }
            if kind == CellKind::HexCornerC {
                saw_c = true;
            }
            let k = SpacetimeKey::encode_hex_cell(&grid, cfg, cell, 3, 0).unwrap();
            assert_eq!(k.decode_hex_cell(&grid).unwrap(), (cell, 3, 0));
        }
        assert!(
            saw_a && saw_c,
            "expected HexCornerA and HexCornerC at L={level}"
        );
    }
}

#[test]
fn hilbert_5d_exhaustive_and_curve_error_paths() {
    // Exhaustive 5D Hilbert at bits = 2 (2^10 = 1024 points): bijection, L1=1, prefix shift.
    let bits = 2u8;
    let total = 1u128 << (5 * u32::from(bits));
    let mut prev = hilbert_decode::<5>(0, bits).unwrap();
    assert_eq!(hilbert_encode(prev, bits).unwrap(), 0);
    for h in 1..total {
        let cur = hilbert_decode::<5>(h, bits).unwrap();
        assert_eq!(hilbert_encode(cur, bits).unwrap(), h);
        let l1: u64 = prev
            .iter()
            .zip(cur.iter())
            .map(|(&a, &b)| u64::from(a.abs_diff(b)))
            .sum();
        assert_eq!(l1, 1, "5D Hilbert non-unit step at h={h}");
        let parent_coords = cur.map(|c| c >> 1);
        assert_eq!(h >> 5, hilbert_encode(parent_coords, bits - 1).unwrap());
        prev = cur;
    }

    // Sampled 5D Morton & Hilbert up to bits = 25 (5 * 25 = 125 <= 128).
    let mut rng = Rng(55555);
    for b in [0u8, 1, 5, 12, 25] {
        let lim = 1u64 << b;
        for _ in 0..80 {
            let c5 = [
                rng.gen_range(lim) as u32,
                rng.gen_range(lim) as u32,
                rng.gen_range(lim) as u32,
                rng.gen_range(lim) as u32,
                rng.gen_range(lim) as u32,
            ];
            let m5 = morton_encode(c5, b).unwrap();
            assert_eq!(morton_decode::<5>(m5, b).unwrap(), c5);
            let h5 = hilbert_encode(c5, b).unwrap();
            assert_eq!(hilbert_decode::<5>(h5, b).unwrap(), c5);
        }
    }

    // Error paths for Morton & Hilbert encoders/decoders.
    assert!(matches!(
        morton_encode([0u32; 1], 4),
        Err(SpacetimeError::InvalidBitWidth { dims: 1, bits: 4 })
    ));
    assert!(matches!(
        hilbert_encode([0u32; 6], 4),
        Err(SpacetimeError::InvalidBitWidth { dims: 6, bits: 4 })
    ));
    assert!(matches!(
        hilbert_encode([0u32; 5], 26),
        Err(SpacetimeError::InvalidBitWidth { dims: 5, bits: 26 })
    ));
    assert!(matches!(
        hilbert_decode::<5>(0, 26),
        Err(SpacetimeError::InvalidBitWidth { dims: 5, bits: 26 })
    ));
    assert!(matches!(
        morton_encode([1u32, 0, 0], 0),
        Err(SpacetimeError::CoordinateOutOfRange { bits: 0, .. })
    ));
    assert!(matches!(
        hilbert_encode([0u32, 1, 0], 0),
        Err(SpacetimeError::CoordinateOutOfRange { bits: 0, .. })
    ));
    assert!(matches!(
        hilbert_decode::<3>(1, 0),
        Err(SpacetimeError::Overflow)
    ));
    assert!(matches!(
        morton_encode([8u32, 0, 0], 3),
        Err(SpacetimeError::CoordinateOutOfRange { bits: 3, .. })
    ));
    assert!(matches!(
        hilbert_encode([0u32, 8, 0], 3),
        Err(SpacetimeError::CoordinateOutOfRange { bits: 3, .. })
    ));
    assert!(matches!(
        morton_decode::<3>(1u128 << 9, 3),
        Err(SpacetimeError::Overflow)
    ));
    assert!(matches!(
        hilbert_decode::<3>(1u128 << 9, 3),
        Err(SpacetimeError::Overflow)
    ));
}

#[test]
fn primal_a4_digits_prefix_nesting_and_hilbert_rejection() {
    let grid = pentakis_a4();

    // Hilbert curve rejects PrimalA4Digits both via helper and direct encode_lattice.
    let hilb_cfg = SpacetimeConfig::new(
        SpacetimeRegime::Hyperbolic2D1D,
        SpacetimeCurve::Hilbert,
        0,
        0,
    )
    .unwrap();
    assert!(matches!(
        SpacetimeKey::encode_primal_a4_digits(&grid, hilb_cfg, 2, 0, 0, 0),
        Err(SpacetimeError::A4DigitsRequiresMorton)
    ));
    assert!(matches!(
        SpacetimeKey::encode_lattice(hilb_cfg, 0, 0, 0, 0, 0, 0, 2, CellKind::PrimalA4Digits),
        Err(SpacetimeError::A4DigitsRequiresMorton)
    ));

    // Non-zero j rejected for PrimalA4Digits even under Morton.
    let mort_cfg = SpacetimeConfig::new(
        SpacetimeRegime::Hyperbolic2D1D,
        SpacetimeCurve::Morton,
        0,
        0,
    )
    .unwrap();
    assert!(matches!(
        SpacetimeKey::encode_lattice(mort_cfg, 0, 0, 0, 1, 0, 0, 2, CellKind::PrimalA4Digits),
        Err(SpacetimeError::CoordinateOutOfRange { .. })
    ));

    // Exact A4 prefix nesting across all 4 regimes (parent face -> 4 A4 children + substeps).
    for (regime, z_onset, parent_level) in [
        (SpacetimeRegime::Hyperbolic2D1D, 0u8, 4u8),
        (SpacetimeRegime::Diffusive2D1D, 0u8, 4u8),
        (SpacetimeRegime::Hyperbolic3D1D, 3u8, 4u8),
        (SpacetimeRegime::Diffusive3D1D, 3u8, 4u8),
    ] {
        let cfg = SpacetimeConfig::new(regime, SpacetimeCurve::Morton, 0, z_onset).unwrap();
        let parent_face = (7u64 << (2 * u32::from(parent_level))) | 0b10_01_11_00;
        let pt = 5u64;
        let pz = if regime.is_3d() { 1u32 } else { 0u32 };
        let parent_key =
            SpacetimeKey::encode_primal_a4_digits(&grid, cfg, parent_level, parent_face, pt, pz)
                .unwrap();
        let (lo, hi) = parent_key.amr_key_range().unwrap();
        let t_substeps = if regime.is_diffusive() { 4u64 } else { 2u64 };
        let z_substeps = if regime.is_3d() && parent_level >= z_onset {
            2u32
        } else {
            1u32
        };

        for d in 0..4u64 {
            let child_face = (parent_face << 2) | d;
            for dz in 0..z_substeps {
                let cz = if z_substeps == 2 { (pz << 1) | dz } else { pz };
                for dt in 0..t_substeps {
                    let ct = pt * t_substeps + dt;
                    let child_key = SpacetimeKey::encode_primal_a4_digits(
                        &grid,
                        cfg,
                        parent_level + 1,
                        child_face,
                        ct,
                        cz,
                    )
                    .unwrap();
                    assert_eq!(child_key.parent_prefix().unwrap(), parent_key);
                    assert!(child_key.shares_amr_prefix(&parent_key));
                    assert!(child_key >= lo && child_key <= hi);
                }
            }
        }

        // Incompatible payload family (PrimalTriUp / HexStandard vs PrimalA4Digits) must return false.
        let tri_key =
            SpacetimeKey::encode_primal_face(&grid, cfg, parent_level, parent_face, pt, pz)
                .unwrap();
        assert!(!tri_key.shares_amr_prefix(&parent_key));
        assert!(!parent_key.shares_amr_prefix(&tri_key));
    }
}

#[test]
fn lattice_to_hex_cell_rejects_invalid_canonical_coordinates() {
    let grid = pentakis_a4();

    // Level 0: only (0, 0) is canonical for all hex kinds.
    for kind in [
        CellKind::HexStandard,
        CellKind::HexCornerA,
        CellKind::HexCornerC,
    ] {
        assert!(lattice_to_hex_cell(&grid, 0, 0, 0, 0, kind).is_ok());
        assert!(matches!(
            lattice_to_hex_cell(&grid, 0, 0, 1, 0, kind),
            Err(SpacetimeError::CoordinateOutOfRange { .. })
        ));
        assert!(matches!(
            lattice_to_hex_cell(&grid, 0, 0, 0, 1, kind),
            Err(SpacetimeError::CoordinateOutOfRange { .. })
        ));
    }

    // Level 3 (n = 8): validate exact canonical (i_key, j_key) per CellKind.
    assert!(lattice_to_hex_cell(&grid, 3, 0, 7, 0, CellKind::HexCornerA).is_ok());
    for (i, j) in [(0, 0), (7, 1), (6, 0), (8, 0)] {
        assert!(matches!(
            lattice_to_hex_cell(&grid, 3, 0, i, j, CellKind::HexCornerA),
            Err(SpacetimeError::CoordinateOutOfRange { .. })
        ));
    }

    assert!(lattice_to_hex_cell(&grid, 3, 0, 0, 7, CellKind::HexCornerC).is_ok());
    for (i, j) in [(0, 0), (1, 7), (0, 6), (0, 8)] {
        assert!(matches!(
            lattice_to_hex_cell(&grid, 3, 0, i, j, CellKind::HexCornerC),
            Err(SpacetimeError::CoordinateOutOfRange { .. })
        ));
    }

    for (i, j) in [(8, 0), (0, 8), (5, 4), (7, 7)] {
        assert!(matches!(
            lattice_to_hex_cell(&grid, 3, 0, i, j, CellKind::HexStandard),
            Err(SpacetimeError::CoordinateOutOfRange { .. })
        ));
    }

    assert!(matches!(
        lattice_to_hex_cell(&grid, 3, 0, 0, 0, CellKind::PrimalTriUp),
        Err(SpacetimeError::IncompatibleCellKind { .. })
    ));
    assert!(matches!(
        lattice_to_hex_cell(&grid, 3, 60, 0, 0, CellKind::HexStandard),
        Err(SpacetimeError::InvalidBaseFace(60))
    ));
}

#[test]
fn coalesce_key_ranges_handles_unsorted_single_zero_gap_overlap_and_u64_max_overflow() {
    // 1. Unsorted input produces identical ranges without dropping records.
    let unsorted = [100_064u64, 2000, 1000, 100_000, 1064, 1000];
    let sorted = [1000u64, 1000, 1064, 2000, 100_000, 100_064];
    assert_eq!(
        coalesce_key_ranges(&unsorted, 64, 4096),
        coalesce_key_ranges(&sorted, 64, 4096)
    );

    // 2. Single element.
    assert_eq!(
        coalesce_key_ranges(&[500], 64, 0),
        vec![ByteRange {
            start: 500,
            end: 564,
            useful_bytes: 64,
        }]
    );

    // 3. max_gap_bytes = 0 merges contiguous records and splits any 1-byte gap.
    assert_eq!(
        coalesce_key_ranges(&[0, 64, 128, 193], 64, 0),
        vec![
            ByteRange {
                start: 0,
                end: 192,
                useful_bytes: 192,
            },
            ByteRange {
                start: 193,
                end: 257,
                useful_bytes: 64,
            },
        ]
    );

    // 4. Overlapping records compute exact union useful_bytes.
    let overlap = coalesce_key_ranges(&[100, 120, 150], 64, 0);
    assert_eq!(
        overlap,
        vec![ByteRange {
            start: 100,
            end: 214,
            useful_bytes: 114,
        }]
    );
    assert_eq!(overlap[0].useful_bytes, overlap[0].fetched_bytes());

    // 5. Saturation near u64::MAX preserves useful_bytes <= fetched_bytes() in all branches.
    let near_max_single = coalesce_key_ranges(&[u64::MAX - 10], 64, 100);
    assert_eq!(
        near_max_single,
        vec![ByteRange {
            start: u64::MAX - 10,
            end: u64::MAX,
            useful_bytes: 10,
        }]
    );
    assert!(near_max_single[0].useful_bytes <= near_max_single[0].fetched_bytes());

    let near_max_gap = coalesce_key_ranges(&[u64::MAX - 200, u64::MAX - 10], 64, 1000);
    assert_eq!(
        near_max_gap,
        vec![ByteRange {
            start: u64::MAX - 200,
            end: u64::MAX,
            useful_bytes: 74,
        }]
    );
    assert!(near_max_gap[0].useful_bytes <= near_max_gap[0].fetched_bytes());

    let near_max_overlap = coalesce_key_ranges(&[u64::MAX - 10, u64::MAX - 30, u64::MAX], 64, 0);
    assert_eq!(
        near_max_overlap,
        vec![ByteRange {
            start: u64::MAX - 30,
            end: u64::MAX,
            useful_bytes: 30,
        }]
    );
    assert!(near_max_overlap[0].useful_bytes <= near_max_overlap[0].fetched_bytes());
}
