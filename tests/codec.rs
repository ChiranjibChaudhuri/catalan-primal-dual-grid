//! Integration tests for conservation-guaranteed spherical wavelet codec & Zarr-V3 shard store.

use catalan_dggs::{
    codec::{
        CodecError, ConservationCodec, CsrOverlapLevel, QuantizationMode, SHARD_MAGIC,
        SHARD_SCHEMA, WaveletHierarchy, ZARR_CODEC_NAME,
    },
    native::{Family, HierarchyRelation, NativeGrid},
};
use sha2::{Digest, Sha256};

/// Realistic normalized global climate anomaly field (smooth synoptic planetary wave +
/// intense localized tropical storm anomaly).
fn build_climate_storm_field(grid: &NativeGrid, level: u8) -> (Vec<f64>, Vec<[f64; 3]>) {
    let n = grid.count_zones(level).unwrap() as usize;
    let mut query = grid.query();
    let storm_center = [0.6_f64, 0.5_f64, (1.0 - 0.36 - 0.25_f64).sqrt()];
    let mut values = Vec::with_capacity(n);
    let mut centers = Vec::with_capacity(n);
    for r in 0..n {
        let z = grid.zone_at_rank(level, r as u128).unwrap();
        let c = query.center(z).unwrap();
        centers.push([c.x, c.y, c.z]);
        let smooth = 1.0 + 0.65 * (1.0 - c.z * c.z) + 0.25 * c.x * c.y
            - 0.18 * c.z * (c.x * c.x - c.y * c.y);
        let dot = (c.x * storm_center[0] + c.y * storm_center[1] + c.z * storm_center[2])
            .clamp(-1.0, 1.0);
        let dist2 = 2.0 * (1.0 - dot);
        let storm = -2.4 * (-dist2 / (0.14 * 0.14)).exp();
        values.push(smooth + storm);
    }
    (values, centers)
}

fn deterministic_noise(len: usize, seed: u64) -> Vec<f64> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
        out.push(u);
    }
    out
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn global_mass(areas: &[f64], values: &[f64]) -> f64 {
    areas.iter().zip(values).map(|(&a, &v)| a * v).sum()
}

fn resign_sha256(buf: &mut [u8]) {
    let split = buf.len() - 32;
    let digest = Sha256::digest(&buf[..split]);
    buf[split..].copy_from_slice(&digest);
}

#[test]
fn wavelet_orthogonality_and_lossless_roundtrip_multilevel() {
    let grid = NativeGrid::default_grid().unwrap();
    for (coarse_lvl, fine_lvl) in [(1u8, 3u8), (0u8, 3u8)] {
        let hier = WaveletHierarchy::from_native_grid(&grid, coarse_lvl, fine_lvl).unwrap();
        let (field, _) = build_climate_storm_field(&grid, fine_lvl);

        // 1. Exact multi-level wavelet decomposition & per-level area orthogonality R_m d_m == 0.
        let coeffs = hier.decompose(&field).unwrap();
        assert_eq!(coeffs.coarse.len(), hier.coarse_count());
        assert_eq!(coeffs.details.len(), usize::from(fine_lvl - coarse_lvl));
        for (m, lvl) in hier.levels().iter().enumerate() {
            let rd = lvl.restrict(&coeffs.details[m]).unwrap();
            let max_rd = rd.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            assert!(
                max_rd < 1e-13,
                "level {m} orthogonality violation R_m d_m = {max_rd:.3e}"
            );
        }

        // 2. Exact round-trip reconstruction (< 1e-13).
        let recon = hier.reconstruct(&coeffs).unwrap();
        let rt_err = max_abs_diff(&field, &recon);
        assert!(
            rt_err < 1e-13,
            "multilevel L{coarse_lvl}->L{fine_lvl} round-trip error {rt_err:.3e}"
        );

        // 3. Lossless shard encode/decode round-trip & exact conservation.
        let codec = ConservationCodec::new(hier);
        let shard = codec
            .encode_shard(&field, QuantizationMode::Lossless, 64)
            .unwrap();
        assert_eq!(&shard.bytes[0..8], SHARD_MAGIC);
        let decoded = codec.decode_shard(&shard.bytes).unwrap();
        let dec_err = max_abs_diff(&field, &decoded);
        assert!(dec_err < 1e-13, "lossless shard decode error {dec_err:.3e}");
        let cons_err = max_abs_diff(
            &codec.hierarchy().restrict_total(&decoded).unwrap(),
            &coeffs.coarse,
        );
        assert!(
            cons_err < 1e-13,
            "lossless coarse conservation error {cons_err:.3e}"
        );
    }
}

#[test]
fn error_bounded_compression_conservation_and_hard_linf_a4_l1_l2_l3() {
    let grid = NativeGrid::default_grid().unwrap();
    let hier = WaveletHierarchy::from_native_grid(&grid, 1, 3).unwrap();
    assert_eq!(hier.coarse_count(), 122);
    assert_eq!(hier.fine_count(), 1922);

    let (field, _) = build_climate_storm_field(&grid, 3);
    let c0_exact = hier.restrict_total(&field).unwrap();
    let mass_exact = global_mass(hier.fine_areas(), &field);
    let codec = ConservationCodec::new(hier);

    for (abs_tol, min_ratio) in [(1e-2, 8.0), (1e-3, 5.0), (1e-4, 4.0)] {
        let shard = codec
            .encode_shard(&field, QuantizationMode::ErrorBounded { abs_tol }, 64)
            .unwrap();
        let decoded = codec.decode_shard(&shard.bytes).unwrap();

        let linf = max_abs_diff(&field, &decoded);
        let c0_hat = codec.hierarchy().restrict_total(&decoded).unwrap();
        let coarse_err = max_abs_diff(&c0_hat, &c0_exact);
        let mass_err = (global_mass(codec.hierarchy().fine_areas(), &decoded) - mass_exact).abs();
        let rel_mass_err = mass_err / mass_exact.abs();

        println!(
            "[Rust A4 L1->L2->L3 tol={abs_tol:.0e}] ratio={:.2}x ({} -> {} B) linf={linf:.3e} coarse_err={coarse_err:.3e} mass_err={mass_err:.3e} rel_mass={rel_mass_err:.3e} exc={}",
            shard.stats.compression_ratio,
            shard.stats.raw_bytes,
            shard.stats.compressed_bytes,
            shard.stats.exception_count,
        );

        assert!(
            shard.stats.compression_ratio >= min_ratio,
            "tol={abs_tol:.0e}: expected ratio >= {min_ratio}x, got {:.2}x ({} bytes)",
            shard.stats.compression_ratio,
            shard.stats.compressed_bytes
        );
        assert!(
            linf <= abs_tol,
            "tol={abs_tol:.0e}: hard L_inf violated: {linf:.3e} > {abs_tol:.3e}"
        );
        assert!(
            coarse_err < 1e-13,
            "tol={abs_tol:.0e}: coarse conservation error {coarse_err:.3e}"
        );
        assert!(
            rel_mass_err < 1e-14,
            "tol={abs_tol:.0e}: relative global mass error {rel_mass_err:.3e}"
        );
    }

    // Also verify L0->L1->L2->L3 (32 -> 122 -> 482 -> 1922) achieves > 14x at abs_tol = 1e-2!
    let hier03 = WaveletHierarchy::from_native_grid(&grid, 0, 3).unwrap();
    let codec03 = ConservationCodec::new(hier03);
    let shard03 = codec03
        .encode_shard(
            &field,
            QuantizationMode::ErrorBounded { abs_tol: 1e-2 },
            128,
        )
        .unwrap();
    let dec03 = codec03.decode_shard(&shard03.bytes).unwrap();
    let linf03 = max_abs_diff(&field, &dec03);
    let c0_03_exact = codec03.hierarchy().restrict_total(&field).unwrap();
    let cons03 = max_abs_diff(
        &codec03.hierarchy().restrict_total(&dec03).unwrap(),
        &c0_03_exact,
    );
    let mass03 = (global_mass(codec03.hierarchy().fine_areas(), &dec03) - mass_exact).abs();
    let rel_mass03 = mass03 / mass_exact.abs();
    println!(
        "[Rust A4 L0->L3 tol=1e-2 blk=128] ratio={:.2}x ({} -> {} B) linf={linf03:.3e} coarse_err={cons03:.3e} rel_mass={rel_mass03:.3e}",
        shard03.stats.compression_ratio, shard03.stats.raw_bytes, shard03.stats.compressed_bytes,
    );
    assert!(shard03.stats.compression_ratio > 14.0);
    assert!(linf03 <= 1e-2);
    assert!(cons03 < 1e-13);
    assert!(rel_mass03 < 1e-14);
}

#[test]
fn iper_guarantees_hard_linf_and_conservation_on_rough_and_constant_fields() {
    let grid = NativeGrid::default_grid().unwrap();
    let hier = WaveletHierarchy::from_native_grid(&grid, 1, 3).unwrap();
    let codec = ConservationCodec::new(hier);

    // 1. Rough white-noise + step discontinuity (triggers IPER exception refinement).
    let mut rough = deterministic_noise(codec.hierarchy().fine_count(), 42);
    for (i, v) in rough.iter_mut().enumerate() {
        if i % 37 == 0 {
            *v += 7.5;
        }
    }
    let abs_tol = 1e-2;
    let shard = codec
        .encode_shard(&rough, QuantizationMode::ErrorBounded { abs_tol }, 64)
        .unwrap();
    let decoded = codec.decode_shard(&shard.bytes).unwrap();
    let linf = max_abs_diff(&rough, &decoded);
    let c0_exact = codec.hierarchy().restrict_total(&rough).unwrap();
    let cons_err = max_abs_diff(
        &codec.hierarchy().restrict_total(&decoded).unwrap(),
        &c0_exact,
    );
    let mass_err = (global_mass(codec.hierarchy().fine_areas(), &decoded)
        - global_mass(codec.hierarchy().fine_areas(), &rough))
    .abs();
    assert!(linf <= abs_tol, "rough field L_inf {linf:.3e} > {abs_tol}");
    assert!(cons_err < 1e-13, "rough field coarse cons {cons_err:.3e}");
    assert!(mass_err < 1e-14, "rough field mass err {mass_err:.3e}");

    // 2. Constant Kelvin field (288.15 K) -> zero exceptions, all detail blocks empty.
    let constant = vec![288.15; codec.hierarchy().fine_count()];
    let c_shard = codec
        .encode_shard(
            &constant,
            QuantizationMode::ErrorBounded { abs_tol: 1e-4 },
            64,
        )
        .unwrap();
    assert_eq!(c_shard.stats.exception_count, 0);
    assert_eq!(c_shard.stats.detail_bytes, 0);
    let c_dec = codec.decode_shard(&c_shard.bytes).unwrap();
    assert!(max_abs_diff(&constant, &c_dec) < 1e-12);

    // 3. Zero field -> zero exceptions, exact zeros.
    let zeros = vec![0.0; codec.hierarchy().fine_count()];
    let z_shard = codec
        .encode_shard(&zeros, QuantizationMode::ErrorBounded { abs_tol: 1e-6 }, 64)
        .unwrap();
    assert_eq!(z_shard.stats.exception_count, 0);
    assert_eq!(z_shard.stats.detail_bytes, 0);
    let z_dec = codec.decode_shard(&z_shard.bytes).unwrap();
    assert_eq!(max_abs_diff(&zeros, &z_dec), 0.0);
}

#[test]
fn progressive_coarse_preview_and_partial_region_streaming() {
    let grid = NativeGrid::default_grid().unwrap();
    let hier = WaveletHierarchy::from_native_grid(&grid, 1, 3).unwrap();
    let (field, centers) = build_climate_storm_field(&grid, 3);
    let c0_exact = hier.restrict_total(&field).unwrap();
    let mass_exact = global_mass(hier.fine_areas(), &field);
    let abs_tol = 1e-3;
    let block_size = 64;

    let codec = ConservationCodec::new(hier);
    let shard = codec
        .encode_shard(
            &field,
            QuantizationMode::ErrorBounded { abs_tol },
            block_size,
        )
        .unwrap();

    // 1. Progressive coarse preview from ONLY the tiny coarse prefix byte slice!
    let prefix_slice = &shard.bytes[..shard.coarse_prefix_len()];
    assert!(prefix_slice.len() < shard.bytes.len());
    assert!(prefix_slice.len() < 1100, "coarse prefix should be ~1 KiB");
    let preview = codec.decode_coarse_preview(prefix_slice).unwrap();
    assert_eq!(preview.len(), codec.hierarchy().coarse_count());
    assert!(max_abs_diff(&preview, &c0_exact) < 1e-15);
    let preview_mass = global_mass(codec.hierarchy().coarse_areas(), &preview);
    assert!((preview_mass - mass_exact).abs() / mass_exact.abs() < 1e-14);

    // 2. Progressive partial region streaming for the localized storm!
    let storm_center = [0.6_f64, 0.5_f64, (1.0 - 0.36 - 0.25_f64).sqrt()];
    let storm_halo_cells: Vec<usize> = centers
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let dot = c[0] * storm_center[0] + c[1] * storm_center[1] + c[2] * storm_center[2];
            (dot > 0.88).then_some(i) // ~28 deg radius around storm
        })
        .collect();
    let storm_core_cells: Vec<usize> = centers
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let dot = c[0] * storm_center[0] + c[1] * storm_center[1] + c[2] * storm_center[2];
            (dot > 0.975).then_some(i) // ~12.8 deg storm core
        })
        .collect();
    assert!(!storm_core_cells.is_empty());

    let selected_blocks = codec
        .hierarchy()
        .fine_blocks_for_cells(&storm_halo_cells, block_size)
        .unwrap();
    let total_fine_blocks = codec.hierarchy().fine_count().div_ceil(block_size);
    assert!(
        selected_blocks.len() < total_fine_blocks / 2,
        "Hilbert ordering should localize storm to a small block subset ({} / {})",
        selected_blocks.len(),
        total_fine_blocks
    );

    let partial = codec
        .decode_region_blocks(&shard.bytes, &selected_blocks)
        .unwrap();
    let coarse_only = codec.decode_region_blocks(&shard.bytes, &[]).unwrap();

    // Storm core must be reconstructed sharply (much better than coarse-only, sharp to abs_tol).
    let core_err_partial = storm_core_cells
        .iter()
        .map(|&i| (partial[i] - field[i]).abs())
        .fold(0.0_f64, f64::max);
    let core_err_coarse = storm_core_cells
        .iter()
        .map(|&i| (coarse_only[i] - field[i]).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        core_err_partial <= abs_tol,
        "partial storm core error {core_err_partial:.3e} exceeds abs_tol={abs_tol:.3e}"
    );
    assert!(
        core_err_partial < core_err_coarse * 0.05,
        "partial decode ({core_err_partial:.3e}) must dramatically sharpen storm over coarse ({core_err_coarse:.3e})"
    );

    // CRITICAL: Even with partial block streaming, EVERY coarse cell AND global mass stay conserved!
    for (label, u_vec) in [("partial", &partial), ("coarse_only", &coarse_only)] {
        let c_hat = codec.hierarchy().restrict_total(u_vec).unwrap();
        let cons = max_abs_diff(&c_hat, &c0_exact);
        let rel_mass_err = (global_mass(codec.hierarchy().fine_areas(), u_vec) - mass_exact).abs()
            / mass_exact.abs();
        assert!(cons < 1e-13, "{label} coarse conservation error {cons:.3e}");
        assert!(
            rel_mass_err < 1e-14,
            "{label} relative global mass conservation error {rel_mass_err:.3e}"
        );
    }

    // Selecting all fine blocks must match full decode_shard bit-for-bit.
    let all_blocks: Vec<usize> = (0..total_fine_blocks).collect();
    let all_decoded = codec
        .decode_region_blocks(&shard.bytes, &all_blocks)
        .unwrap();
    let full_decoded = codec.decode_shard(&shard.bytes).unwrap();
    assert_eq!(max_abs_diff(&all_decoded, &full_decoded), 0.0);
}

#[test]
fn csr_hierarchy_non_a4_grid_and_zarr_v3_metadata() {
    // 1. Custom 2-level non-nested overlap CSR hierarchy (2 -> 4 -> 8 cells).
    let lvl0 = CsrOverlapLevel {
        coarse_count: 2,
        fine_count: 4,
        coarse_areas: vec![2.0, 2.0],
        fine_areas: vec![1.0, 1.0, 1.0, 1.0],
        r_offsets: vec![0, 3, 6],
        r_indices: vec![0, 1, 2, 1, 2, 3],
        overlap_areas: vec![1.0, 0.5, 0.5, 0.5, 0.5, 1.0],
        fine_order: Some(vec![3, 2, 1, 0]),
    };
    let lvl1 = CsrOverlapLevel {
        coarse_count: 4,
        fine_count: 8,
        coarse_areas: vec![1.0, 1.0, 1.0, 1.0],
        fine_areas: vec![0.5; 8],
        r_offsets: vec![0, 2, 4, 6, 8],
        r_indices: vec![0, 1, 2, 3, 4, 5, 6, 7],
        overlap_areas: vec![0.5; 8],
        fine_order: None,
    };
    let hier = WaveletHierarchy::from_csr(&[lvl0, lvl1]).unwrap();
    let codec = ConservationCodec::new(hier);
    let sig = vec![10.0, 12.5, 9.2, 11.1, -3.4, -2.8, 4.0, 6.2];
    let shard = codec
        .encode_shard(&sig, QuantizationMode::ErrorBounded { abs_tol: 1e-2 }, 4)
        .unwrap();
    let dec = codec.decode_shard(&shard.bytes).unwrap();
    assert!(max_abs_diff(&sig, &dec) <= 1e-2);
    let c_exact = codec.hierarchy().restrict_total(&sig).unwrap();
    let c_hat = codec.hierarchy().restrict_total(&dec).unwrap();
    assert!(max_abs_diff(&c_exact, &c_hat) < 1e-13);

    // 2. Zarr V3 metadata & shard index inspection.
    let meta_enc = shard.zarr_v3_metadata();
    let meta_dec = codec.zarr_v3_shard_metadata(&shard.bytes).unwrap();
    assert_eq!(meta_enc["zarr_format"], 3);
    assert_eq!(meta_enc["node_type"], "array");
    assert_eq!(meta_enc["codecs"][0]["name"], "sharding_indexed");
    assert_eq!(
        meta_enc["codecs"][0]["configuration"]["codecs"][0]["name"],
        ZARR_CODEC_NAME
    );
    assert_eq!(
        meta_enc["attributes"]["catalan_shard"]["schema"],
        SHARD_SCHEMA
    );
    assert_eq!(
        meta_enc["attributes"]["catalan_shard"]["sha256"],
        meta_dec["attributes"]["catalan_shard"]["sha256"]
    );
    let idx = codec.inspect_shard_index(&shard.bytes).unwrap();
    assert_eq!(idx.len(), 2);
    assert_eq!(idx[0].len(), 1);
    assert_eq!(idx[1].len(), 2);

    // 3. Non-A4 icosahedral Aperture-3 grid (verifies octahedral Hilbert fallback).
    let ico_a3 = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    let hier_a3 = WaveletHierarchy::from_native_grid(&ico_a3, 0, 2).unwrap();
    let codec_a3 = ConservationCodec::new(hier_a3);
    let field_a3 = deterministic_noise(codec_a3.hierarchy().fine_count(), 99);
    let shard_a3 = codec_a3
        .encode_shard(
            &field_a3,
            QuantizationMode::ErrorBounded { abs_tol: 5e-3 },
            16,
        )
        .unwrap();
    let dec_a3 = codec_a3.decode_shard(&shard_a3.bytes).unwrap();
    assert!(max_abs_diff(&field_a3, &dec_a3) <= 5e-3);
    let c_a3 = codec_a3.hierarchy().restrict_total(&field_a3).unwrap();
    let c_a3_hat = codec_a3.hierarchy().restrict_total(&dec_a3).unwrap();
    assert!(max_abs_diff(&c_a3, &c_a3_hat) < 1e-13);
}

#[test]
fn adversarial_corrupt_truncated_and_bitflipped_shards_never_panic() {
    let grid = NativeGrid::default_grid().unwrap();
    let hier = WaveletHierarchy::from_native_grid(&grid, 1, 2).unwrap();
    let (field, _) = build_climate_storm_field(&grid, 2);
    let codec = ConservationCodec::new(hier);
    let shard = codec
        .encode_shard(&field, QuantizationMode::ErrorBounded { abs_tol: 1e-3 }, 64)
        .unwrap();

    // 1. Every truncated prefix must fail cleanly on decode_shard and decode_region_blocks.
    for len in 0..shard.bytes.len() {
        assert!(codec.decode_shard(&shard.bytes[..len]).is_err());
        assert!(
            codec
                .decode_region_blocks(&shard.bytes[..len], &[0])
                .is_err()
        );
    }
    // Truncated coarse prefix shorter than coarse_prefix_len must fail cleanly.
    for len in 0..shard.coarse_prefix_len() {
        assert!(codec.decode_coarse_preview(&shard.bytes[..len]).is_err());
    }

    // 2. Single-bit flips across every region must fail SHA-256 verification.
    let probe_offsets = [
        0,
        7,
        8,
        9,
        12,
        24,
        36,
        44,
        shard.coarse_prefix_len() - 1,
        shard.coarse_prefix_len(),
        shard.bytes.len() / 2,
        shard.bytes.len() - 48,
        shard.bytes.len() - 33,
        shard.bytes.len() - 1,
    ];
    for &pos in &probe_offsets {
        let mut bad = shard.bytes.clone();
        bad[pos] ^= 0x01;
        let err = codec.decode_shard(&bad).unwrap_err();
        assert!(
            matches!(
                err,
                CodecError::ChecksumMismatch | CodecError::CorruptShard(_)
            ),
            "unexpected error at byte {pos}: {err:?}"
        );
    }

    // 3. Bit flip inside header or coarse band is caught even by decode_coarse_preview!
    for pos in [0usize, 10, 44, shard.coarse_prefix_len() - 1] {
        let mut bad_prefix = shard.bytes[..shard.coarse_prefix_len()].to_vec();
        bad_prefix[pos] ^= 0x80;
        assert!(codec.decode_coarse_preview(&bad_prefix).is_err());
    }

    // 4. Forged valid-SHA256 corrupt shards (bad magic, bad version, bad footer offsets).
    let mut bad_magic = shard.bytes.clone();
    bad_magic[0] = b'X';
    resign_sha256(&mut bad_magic);
    assert!(matches!(
        codec.decode_shard(&bad_magic),
        Err(CodecError::CorruptShard(_))
    ));

    let mut bad_ver = shard.bytes.clone();
    bad_ver[8] = 99;
    resign_sha256(&mut bad_ver);
    assert!(matches!(
        codec.decode_shard(&bad_ver),
        Err(CodecError::CorruptShard(_))
    ));

    let mut bad_footer = shard.bytes.clone();
    let fstart = bad_footer.len() - 48;
    bad_footer[fstart..fstart + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    resign_sha256(&mut bad_footer);
    assert!(matches!(
        codec.decode_shard(&bad_footer),
        Err(CodecError::CorruptShard(_))
    ));

    // Out-of-range block selection returns InvalidParameter cleanly.
    assert!(matches!(
        codec.decode_region_blocks(&shard.bytes, &[999_999]),
        Err(CodecError::InvalidParameter(_))
    ));

    // Invalid encoding parameters return clean errors.
    assert!(matches!(
        codec.encode_shard(&field, QuantizationMode::ErrorBounded { abs_tol: 0.0 }, 64),
        Err(CodecError::InvalidParameter(_))
    ));
    assert!(matches!(
        codec.encode_shard(
            &field,
            QuantizationMode::ErrorBounded { abs_tol: f64::NAN },
            64
        ),
        Err(CodecError::InvalidParameter(_))
    ));
    assert!(matches!(
        codec.encode_shard(&field, QuantizationMode::ErrorBounded { abs_tol: 1e-3 }, 0),
        Err(CodecError::InvalidParameter(_))
    ));
    let mut nan_field = field.clone();
    nan_field[5] = f64::NAN;
    assert!(matches!(
        codec.encode_shard(
            &nan_field,
            QuantizationMode::ErrorBounded { abs_tol: 1e-3 },
            64
        ),
        Err(CodecError::InvalidParameter(_))
    ));
}

#[test]
fn forged_nan_inf_overflow_and_wire_magic_isolation() {
    // 1. Verify Rust compact binary wire identifiers remain distinct from Python's CATWSHZ1.
    assert_eq!(SHARD_MAGIC, b"CATWSHD1");
    assert_eq!(SHARD_SCHEMA, "catalan-wavelet-shard-v1");
    assert_eq!(ZARR_CODEC_NAME, "catalan-conservative-wavelet-v1");

    let grid = NativeGrid::default_grid().unwrap();
    let hier = WaveletHierarchy::from_native_grid(&grid, 1, 2).unwrap();
    let (field, _) = build_climate_storm_field(&grid, 2);
    let block_size = 64;
    let codec = ConservationCodec::new(hier);
    let shard = codec
        .encode_shard(
            &field,
            QuantizationMode::ErrorBounded { abs_tol: 1e-3 },
            block_size,
        )
        .unwrap();
    assert!(shard.stats.detail_bytes > 0);
    let total_blocks = codec.hierarchy().fine_count().div_ceil(block_size);
    let all_blocks: Vec<usize> = (0..total_blocks).collect();

    // 2. Forged valid-SHA256 shard with quant_step = 1e308 overflows dequantization to Inf.
    let mut forged_qstep = shard.bytes.clone();
    let qstep_off = shard.coarse_prefix_len() + 8;
    forged_qstep[qstep_off..qstep_off + 8].copy_from_slice(&1e308_f64.to_le_bytes());
    resign_sha256(&mut forged_qstep);
    assert!(matches!(
        codec.decode_shard(&forged_qstep),
        Err(CodecError::CorruptShard(_))
    ));
    assert!(matches!(
        codec.decode_region_blocks(&forged_qstep, &all_blocks),
        Err(CodecError::CorruptShard(_))
    ));

    // 3. Forged valid-SHA256 shard with c0 = 1.5e308 and exc[0] = 1.5e308 overflows u_hat to Inf.
    let zeros = vec![0.0; codec.hierarchy().fine_count()];
    let z_shard = codec
        .encode_shard(
            &zeros,
            QuantizationMode::ErrorBounded { abs_tol: 1e-3 },
            block_size,
        )
        .unwrap();
    let prefix_len = z_shard.coarse_prefix_len();
    let z_footer_start = z_shard.bytes.len() - 48;
    let exc_off = u64::from_le_bytes(
        z_shard.bytes[z_footer_start..z_footer_start + 8]
            .try_into()
            .unwrap(),
    ) as usize;
    let idx_off = u64::from_le_bytes(
        z_shard.bytes[z_footer_start + 8..z_footer_start + 16]
            .try_into()
            .unwrap(),
    ) as usize;

    let mut forged_ovf = z_shard.bytes[..exc_off].to_vec();
    for i in 0..codec.hierarchy().coarse_count() {
        let off = 44 + i * 8;
        forged_ovf[off..off + 8].copy_from_slice(&1.5e308_f64.to_le_bytes());
    }
    let mut coarse_hasher = Sha256::new();
    coarse_hasher.update(&forged_ovf[0..36]);
    coarse_hasher.update(&forged_ovf[44..prefix_len]);
    forged_ovf[36..44].copy_from_slice(&coarse_hasher.finalize()[..8]);

    // Write 1-entry exception table: count=1, delta=0 (cell 0), val=1.5e308.
    let new_exc_off = forged_ovf.len() as u64;
    forged_ovf.extend_from_slice(&1u32.to_le_bytes());
    forged_ovf.push(0u8);
    forged_ovf.extend_from_slice(&1.5e308_f64.to_le_bytes());

    let new_idx_off = forged_ovf.len() as u64;
    forged_ovf.extend_from_slice(&z_shard.bytes[idx_off..z_footer_start]);
    forged_ovf.extend_from_slice(&new_exc_off.to_le_bytes());
    forged_ovf.extend_from_slice(&new_idx_off.to_le_bytes());
    let digest = Sha256::digest(&forged_ovf);
    forged_ovf.extend_from_slice(&digest);

    let blk0 = codec
        .hierarchy()
        .fine_block_for_cell(0, block_size)
        .unwrap();
    assert!(matches!(
        codec.decode_shard(&forged_ovf),
        Err(CodecError::CorruptShard(_))
    ));
    assert!(matches!(
        codec.decode_region_blocks(&forged_ovf, &[blk0]),
        Err(CodecError::CorruptShard(_))
    ));

    // 4. Non-finite RHS rejected immediately by Gram CG solver.
    let nan_rhs = vec![f64::NAN; codec.hierarchy().coarse_count()];
    let inf_rhs = vec![f64::INFINITY; codec.hierarchy().coarse_count()];
    assert!(matches!(
        codec.hierarchy().levels()[0].solve_gram(&nan_rhs, 1e-15, 250),
        Err(CodecError::InvalidParameter(_))
    ));
    assert!(matches!(
        codec.hierarchy().solve_total_gram(&inf_rhs),
        Err(CodecError::InvalidParameter(_))
    ));

    // 5. Python CATWSHZ1 wire magic is cleanly rejected by Rust CATWSHD1 parser.
    let mut py_magic = shard.bytes.clone();
    py_magic[0..8].copy_from_slice(b"CATWSHZ1");
    let mut ch = Sha256::new();
    ch.update(&py_magic[0..36]);
    ch.update(&py_magic[44..shard.coarse_prefix_len()]);
    py_magic[36..44].copy_from_slice(&ch.finalize()[..8]);
    resign_sha256(&mut py_magic);
    assert!(matches!(
        codec.decode_shard(&py_magic),
        Err(CodecError::CorruptShard(_))
    ));
    assert!(matches!(
        codec.decode_coarse_preview(&py_magic),
        Err(CodecError::CorruptShard(_))
    ));
}

#[test]
fn ordering_digest_rejects_mismatched_hierarchy_ordering_and_keeps_legacy_compat() {
    let grid = NativeGrid::default_grid().unwrap();
    let hier_hilbert = WaveletHierarchy::from_native_grid(&grid, 1, 3).unwrap();

    // Build an identically structured hierarchy with identity rank ordering (`fine_order: None`)
    // instead of Hilbert ordering.
    let mut csr_levels = Vec::new();
    for lvl in 1u8..3u8 {
        let stencil = grid
            .geometric_hierarchy_stencil(lvl, HierarchyRelation::Children, None)
            .unwrap();
        csr_levels.push(CsrOverlapLevel {
            coarse_count: stencil.output_ranks.len(),
            fine_count: stencil.input_ranks.len(),
            coarse_areas: stencil.output_areas,
            fine_areas: stencil.input_areas,
            r_offsets: stencil.offsets.iter().map(|&v| v as usize).collect(),
            r_indices: stencil.indices.iter().map(|&v| v as usize).collect(),
            overlap_areas: stencil.overlap_areas,
            fine_order: None,
        });
    }
    let hier_identity = WaveletHierarchy::from_csr(&csr_levels).unwrap();
    assert_ne!(
        hier_hilbert.ordering_digest(),
        hier_identity.ordering_digest(),
        "Hilbert and identity hierarchies must produce distinct ordering digests"
    );

    let (field, _) = build_climate_storm_field(&grid, 3);
    let codec_hilbert = ConservationCodec::new(hier_hilbert);
    let codec_identity = ConservationCodec::new(hier_identity);

    for mode in [
        QuantizationMode::ErrorBounded { abs_tol: 1e-3 },
        QuantizationMode::Lossless,
    ] {
        let shard = codec_hilbert.encode_shard(&field, mode, 64).unwrap();
        assert_ne!(
            shard.bytes[11] & 0x02,
            0,
            "encode_shard must set FLAG_ORDERING_DIGEST (0x02)"
        );

        // Decoding with the differently ordered hierarchy must fail cleanly instead of silently scrambling!
        match codec_identity.decode_shard(&shard.bytes) {
            Err(CodecError::CorruptShard(msg)) => {
                assert_eq!(msg, "cell ordering digest mismatch");
            }
            other => {
                panic!("expected cell ordering digest mismatch on decode_shard, got {other:?}")
            }
        }
        match codec_identity.decode_region_blocks(&shard.bytes, &[0]) {
            Err(CodecError::CorruptShard(msg)) => {
                assert_eq!(msg, "cell ordering digest mismatch");
            }
            other => panic!(
                "expected cell ordering digest mismatch on decode_region_blocks, got {other:?}"
            ),
        }

        // Same-order decoder succeeds.
        let decoded = codec_hilbert.decode_shard(&shard.bytes).unwrap();
        let expected_tol = match mode {
            QuantizationMode::Lossless => 1e-13,
            QuantizationMode::ErrorBounded { abs_tol } => abs_tol,
        };
        assert!(max_abs_diff(&field, &decoded) <= expected_tol);
    }

    // Verify backward compatibility with legacy v1 shards lacking FLAG_ORDERING_DIGEST.
    let shard = codec_hilbert
        .encode_shard(&field, QuantizationMode::ErrorBounded { abs_tol: 1e-3 }, 64)
        .unwrap();
    let expected_decoded = codec_hilbert.decode_shard(&shard.bytes).unwrap();
    let k = codec_hilbert.hierarchy().num_levels();
    let prefix_len = shard.coarse_prefix_len();
    let meta_end = prefix_len + k * 16;
    let footer_start = shard.bytes.len() - 48;
    let exc_off = u64::from_le_bytes(
        shard.bytes[footer_start..footer_start + 8]
            .try_into()
            .unwrap(),
    ) as usize;
    let idx_off = u64::from_le_bytes(
        shard.bytes[footer_start + 8..footer_start + 16]
            .try_into()
            .unwrap(),
    ) as usize;
    assert_eq!(shard.bytes[11] & 0x01, 0, "small shard uses u32 index");

    let mut legacy = Vec::with_capacity(shard.bytes.len() - 8);
    legacy.extend_from_slice(&shard.bytes[..meta_end]);
    // Strip the 8-byte ordering digest and copy detail payloads + exceptions.
    legacy.extend_from_slice(&shard.bytes[meta_end + 8..idx_off]);
    // Adjust non-empty u32 index offsets by -8.
    let mut cur = idx_off;
    while cur < footer_start {
        let off = u32::from_le_bytes(shard.bytes[cur..cur + 4].try_into().unwrap());
        let len = u32::from_le_bytes(shard.bytes[cur + 4..cur + 8].try_into().unwrap());
        if off == u32::MAX && len == u32::MAX {
            legacy.extend_from_slice(&u32::MAX.to_le_bytes());
            legacy.extend_from_slice(&u32::MAX.to_le_bytes());
        } else {
            legacy.extend_from_slice(&(off - 8).to_le_bytes());
            legacy.extend_from_slice(&len.to_le_bytes());
        }
        cur += 8;
    }
    legacy.extend_from_slice(&((exc_off - 8) as u64).to_le_bytes());
    legacy.extend_from_slice(&((idx_off - 8) as u64).to_le_bytes());
    legacy.extend_from_slice(&[0u8; 32]);
    // Clear FLAG_ORDERING_DIGEST, recompute coarse_digest_8 and full-shard SHA-256.
    legacy[11] &= !0x02;
    let mut ch = Sha256::new();
    ch.update(&legacy[0..36]);
    ch.update(&legacy[44..prefix_len]);
    legacy[36..44].copy_from_slice(&ch.finalize()[..8]);
    resign_sha256(&mut legacy);

    let legacy_decoded = codec_hilbert.decode_shard(&legacy).unwrap();
    assert_eq!(max_abs_diff(&legacy_decoded, &expected_decoded), 0.0);
}
