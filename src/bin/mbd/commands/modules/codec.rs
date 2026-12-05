//! `codec-encode` and `codec-decode`: conservative wavelet shards of one
//! level's field, over `WaveletHierarchy::from_native_grid`.

use super::support::{level_cells, number, read_values, required_number};
use crate::{Args, Result, read_bounded_file};
use catalan_dggs::{
    codec::{ConservationCodec, QuantizationMode, WaveletHierarchy},
    native::NativeGrid,
};
use serde_json::{Value, json};

/// Block size used when `--block-size` is absent (the Python bridge default).
const DEFAULT_BLOCK_SIZE: usize = 64;

/// `(--coarse-level, --level, cells at --level)`, the cell count checked
/// against `--max-zones`.
fn levels(g: &NativeGrid, a: &Args) -> Result<(u8, u8, usize)> {
    let fine: u8 = required_number(a, "level")?;
    let coarse: u8 = required_number(a, "coarse-level")?;
    if coarse >= fine {
        return Err("--coarse-level must be below --level".into());
    }
    Ok((coarse, fine, level_cells(g, fine)?))
}

/// The codec for the two levels on the configured grid.
fn codec(g: &NativeGrid, coarse: u8, fine: u8, cells: usize) -> Result<ConservationCodec> {
    let hierarchy = WaveletHierarchy::from_native_grid(g, coarse, fine)?;
    if hierarchy.fine_count() != cells {
        return Err("wavelet hierarchy does not match the level's cell count".into());
    }
    Ok(ConservationCodec::new(hierarchy))
}

/// Writes the shard to `-o` and returns the compression statistics.
pub(super) fn encode(g: &NativeGrid, a: &Args) -> Result<Value> {
    let out = a
        .option("o")
        .ok_or("codec-encode requires -o FILE for the shard")?;
    let tolerance: f64 = required_number(a, "tolerance")?;
    let mode = if tolerance == 0.0 {
        QuantizationMode::Lossless
    } else if tolerance.is_finite() && tolerance > 0.0 {
        QuantizationMode::ErrorBounded { abs_tol: tolerance }
    } else {
        return Err("--tolerance must be zero (lossless) or finite and positive".into());
    };
    let block_size: usize = number(a, "block-size", DEFAULT_BLOCK_SIZE)?;
    if block_size == 0 || block_size > u32::MAX as usize {
        return Err("--block-size must be in 1..=4294967295".into());
    }
    let (coarse, fine, cells) = levels(g, a)?;
    let values = read_values(&a.operands()[0], cells, "codec input")?;
    let shard = codec(g, coarse, fine, cells)?.encode_shard(&values, mode, block_size)?;
    std::fs::write(out, &shard.bytes)?;
    let s = &shard.stats;
    Ok(json!({
        "output": out,
        "level": fine,
        "coarseLevel": coarse,
        "cellCount": cells,
        "mode": if tolerance == 0.0 { "lossless" } else { "error-bounded" },
        "tolerance": tolerance,
        "blockSize": block_size,
        "rawBytes": s.raw_bytes,
        "compressedBytes": s.compressed_bytes,
        "compressionRatio": s.compression_ratio,
        "coarseBytes": s.coarse_bytes,
        "detailBytes": s.detail_bytes,
        "exceptionCount": s.exception_count,
        "maxAbsError": s.max_abs_error,
        "maxCoarseConservationError": s.max_coarse_conservation_error,
        "globalMassError": s.global_mass_error,
        "zeroDetailFraction": s.zero_detail_fraction,
        "blocksPerLevel": s.blocks_per_level,
    }))
}

/// Decodes a shard back to one value per cell in numeric-ID order.
pub(super) fn decode(g: &NativeGrid, a: &Args) -> Result<Value> {
    let (coarse, fine, cells) = levels(g, a)?;
    // A lossless shard holds one f64 per cell plus headers and the index.
    let cap = cells
        .saturating_mul(24)
        .saturating_add(1 << 20)
        .min(usize::MAX / 2);
    let bytes = read_bounded_file(&a.operands()[0], cap, "codec shard")?;
    let values = codec(g, coarse, fine, cells)?.decode_shard(&bytes)?;
    if values.len() != cells {
        return Err("decoded shard does not match the level's cell count".into());
    }
    Ok(json!(values))
}
