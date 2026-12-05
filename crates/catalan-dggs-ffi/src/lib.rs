//! Panic-safe, zero-external-dependency C-ABI FFI bridge for `catalan-dggs`.
//!
//! Exposes vectorized bulk NumPy-compatible operations directly into caller-owned
//! buffers with zero subprocess startup and zero JSON serialization overhead.
//!
//! Status codes returned by all fallible `extern "C"` functions:
//! - `0`: success
//! - `-1`: null pointer passed for a required buffer or out-parameter
//! - `-2`: invalid argument (out-of-range parameter, non-finite coordinate, misaligned/overlapping pointer, etc.)
//! - `-3`: native grid, remapping, codec, or spatiotemporal error
//! - `-4`: unexpected Rust panic caught at the FFI boundary
//! - `-5`: caller output buffer is null or smaller than required (`*out_len` updated with required size)

use catalan_dggs::{
    Vec3,
    analytic_base::pentakis_seed,
    codec::{CodecError, ConservationCodec, QuantizationMode, WaveletHierarchy},
    geographic::Surface,
    hex_a3::{Aperture, HexA3, HexCell, HexGeometry},
    native::{Family, Limits, NativeGrid, bulk::Threads},
    remap::{ConservativeRemapper, SphericalCellMesh},
    spatiotemporal::{SpacetimeConfig, SpacetimeCurve, SpacetimeKey, SpacetimeRegime},
};
use std::{
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind},
    slice,
    sync::OnceLock,
};

// Feature modules. Each holds its own `extern "C"` exports and uses the
// `pub(crate)` helpers below (status codes, buffer validators, `ffi_guard`,
// `grid_for`, `write_variable`), so adding an export never edits this file.
mod documents;
mod geodesic;
mod region;
mod threads;

pub const CATALAN_FFI_VERSION: u32 = 2;

pub const CATALAN_FFI_OK: i32 = 0;
pub const CATALAN_FFI_ERR_NULL_POINTER: i32 = -1;
pub const CATALAN_FFI_ERR_INVALID_ARGUMENT: i32 = -2;
pub const CATALAN_FFI_ERR_NATIVE: i32 = -3;
pub const CATALAN_FFI_ERR_PANIC: i32 = -4;
pub const CATALAN_FFI_ERR_BUFFER_TOO_SMALL: i32 = -5;

const MAX_REMAP_CELLS: usize = 2_000_000;
const MAX_REMAP_TARGET_LEVEL: u8 = 8;
const MAX_CODEC_FINE_LEVEL: u8 = 6;
const REMAPPER_HANDLE_MAGIC: u64 = 0x4341_5441_524D_5031;

struct FfiRemapper {
    magic: u64,
    remapper: ConservativeRemapper,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct BufferRange {
    start: usize,
    end: usize,
    writable: bool,
}

#[inline]
pub(crate) fn validate_const_buf<T>(ptr: *const T, len: usize) -> Result<BufferRange, i32> {
    if ptr.is_null() {
        return Err(CATALAN_FFI_ERR_NULL_POINTER);
    }
    if !ptr.is_aligned() {
        return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
    }
    let byte_len = len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
    if byte_len > isize::MAX as usize {
        return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
    }
    let start = ptr.addr();
    let end = start
        .checked_add(byte_len)
        .ok_or(CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
    Ok(BufferRange {
        start,
        end,
        writable: false,
    })
}

#[inline]
pub(crate) fn validate_mut_buf<T>(ptr: *mut T, len: usize) -> Result<BufferRange, i32> {
    let mut range = validate_const_buf(ptr.cast_const(), len)?;
    range.writable = true;
    Ok(range)
}

#[inline]
pub(crate) fn check_non_overlapping(buffers: &[BufferRange]) -> Result<(), i32> {
    for i in 0..buffers.len() {
        let a = buffers[i];
        if a.start == a.end {
            continue;
        }
        for b in &buffers[i + 1..] {
            if b.start == b.end {
                continue;
            }
            if (a.writable || b.writable) && a.start < b.end && b.start < a.end {
                return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
            }
        }
    }
    Ok(())
}

pub(crate) fn default_limits() -> Limits {
    Limits {
        max_zones: 2_000_000,
        max_visits: 10_000_000,
        max_sites: 2_000_000,
    }
}

pub(crate) fn default_a4_grid() -> Result<&'static NativeGrid, i32> {
    static GRID: OnceLock<Result<NativeGrid, String>> = OnceLock::new();
    let res = GRID.get_or_init(|| {
        NativeGrid::primal_dual(Family::Hexagon4, Surface::Wgs84Authalic, default_limits())
            .map_err(|e| e.to_string())
    });
    res.as_ref().map_err(|_| CATALAN_FFI_ERR_NATIVE)
}

pub(crate) fn default_smooth_a4_grid() -> Result<&'static NativeGrid, i32> {
    static GRID: OnceLock<Result<NativeGrid, String>> = OnceLock::new();
    let res = GRID.get_or_init(|| {
        NativeGrid::smooth_catalan_with_family(
            Family::Hexagon4,
            Surface::Wgs84Authalic,
            default_limits(),
        )
        .map_err(|e| e.to_string())
    });
    res.as_ref().map_err(|_| CATALAN_FFI_ERR_NATIVE)
}

fn default_a4_hex() -> Result<&'static HexA3, i32> {
    static HEX: OnceLock<Result<HexA3, String>> = OnceLock::new();
    let res = HEX.get_or_init(|| {
        let base = pentakis_seed().map_err(|e| e.to_string())?;
        HexA3::with_aperture(base, Aperture::Four)
            .and_then(|h| h.with_geometry(HexGeometry::SliceDice))
            .map_err(|e| e.to_string())
    });
    res.as_ref().map_err(|_| CATALAN_FFI_ERR_NATIVE)
}

fn default_a4_codec(coarse_level: u8, fine_level: u8) -> Result<&'static ConservationCodec, i32> {
    if coarse_level >= fine_level || fine_level > MAX_CODEC_FINE_LEVEL {
        return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
    }
    static CACHE: [[OnceLock<Result<ConservationCodec, String>>; 7]; 7] =
        [const { [const { OnceLock::new() }; 7] }; 7];
    let slot = &CACHE[usize::from(coarse_level)][usize::from(fine_level)];
    let res = slot.get_or_init(|| {
        let grid = default_a4_grid().map_err(|_| "default A4 grid init failed".to_string())?;
        let hier = WaveletHierarchy::from_native_grid(grid, coarse_level, fine_level)
            .map_err(|e| e.to_string())?;
        Ok(ConservationCodec::new(hier))
    });
    res.as_ref().map_err(|_| CATALAN_FFI_ERR_NATIVE)
}

/// The default aperture-4 grid for a `geometry: u8` argument:
/// `0` SliceDice, `1` SmoothCatalan; anything else is
/// `CATALAN_FFI_ERR_INVALID_ARGUMENT`.
#[allow(dead_code)] // Used by the feature modules.
pub(crate) fn grid_for(geometry: u8) -> Result<&'static NativeGrid, i32> {
    match geometry {
        0 => default_a4_grid(),
        1 => default_smooth_a4_grid(),
        _ => Err(CATALAN_FFI_ERR_INVALID_ARGUMENT),
    }
}

/// Writes a variable-length result in the convention of
/// `catalan_codec_a4_encode`.
///
/// - A null `out_len` returns `CATALAN_FFI_ERR_NULL_POINTER`; a misaligned
///   `out_len` or `out`, an `out_cap` whose byte size overflows, or overlap
///   between `out`, `out_len` and `items` returns
///   `CATALAN_FFI_ERR_INVALID_ARGUMENT`. Nothing is written in these cases.
/// - Otherwise `items.len()` is always written to `*out_len`. If `out` is null
///   (a size query, even when `items` is empty) or `out_cap < items.len()`,
///   nothing else is written and `CATALAN_FFI_ERR_BUFFER_TOO_SMALL` is
///   returned; else `items` is copied to `out[..items.len()]`, the rest of
///   `out` is left untouched, and `CATALAN_FFI_OK` is returned.
///
/// # Safety
/// `out_len` must be null or point to a writable `usize`; if `out` is
/// non-null it must point to `out_cap` writable `T` values.
#[allow(dead_code)] // Used by the feature modules.
pub(crate) unsafe fn write_variable<T: Copy>(
    items: &[T],
    out: *mut T,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if out_len.is_null() {
        return CATALAN_FFI_ERR_NULL_POINTER;
    }
    let validated = (|| {
        let items_range = validate_const_buf(items.as_ptr(), items.len())?;
        let len_range = validate_mut_buf(out_len, 1)?;
        if out.is_null() {
            check_non_overlapping(&[items_range, len_range])
        } else {
            let out_range = validate_mut_buf(out, out_cap)?;
            check_non_overlapping(&[items_range, len_range, out_range])
        }
    })();
    if let Err(code) = validated {
        return code;
    }
    // SAFETY: `out_len` is non-null, aligned, writable by the caller's
    // contract, and disjoint from `out` and `items`.
    unsafe {
        *out_len = items.len();
    }
    if out.is_null() || out_cap < items.len() {
        return CATALAN_FFI_ERR_BUFFER_TOO_SMALL;
    }
    // SAFETY: `out` is non-null, aligned, writable for `out_cap >= items.len()`
    // values, and disjoint from `items` and `out_len`.
    let dst = unsafe { slice::from_raw_parts_mut(out, items.len()) };
    dst.copy_from_slice(items);
    CATALAN_FFI_OK
}

#[inline]
pub(crate) fn ffi_guard(f: impl FnOnce() -> i32) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(_) => CATALAN_FFI_ERR_PANIC,
    }
}

unsafe fn points_to_zones_impl(
    grid: &NativeGrid,
    level: u8,
    n: usize,
    xyz_in: *const f64,
    ranks_lo_out: *mut u64,
    ranks_hi_out: *mut u64,
) -> i32 {
    if grid.count_zones(level).is_err() {
        return CATALAN_FFI_ERR_INVALID_ARGUMENT;
    }
    if n == 0 {
        return CATALAN_FFI_OK;
    }
    if xyz_in.is_null() || ranks_lo_out.is_null() || ranks_hi_out.is_null() {
        return CATALAN_FFI_ERR_NULL_POINTER;
    }
    let Some(xyz_len) = n.checked_mul(3) else {
        return CATALAN_FFI_ERR_INVALID_ARGUMENT;
    };
    let xyz_buf = match validate_const_buf(xyz_in, xyz_len) {
        Ok(b) => b,
        Err(code) => return code,
    };
    let lo_buf = match validate_mut_buf(ranks_lo_out, n) {
        Ok(b) => b,
        Err(code) => return code,
    };
    let hi_buf = match validate_mut_buf(ranks_hi_out, n) {
        Ok(b) => b,
        Err(code) => return code,
    };
    if let Err(code) = check_non_overlapping(&[xyz_buf, lo_buf, hi_buf]) {
        return code;
    }
    // SAFETY: All pointers are validated non-null, aligned, within `isize::MAX` bytes
    // without address wrap, and writable outputs are pairwise non-overlapping with all buffers.
    let xyz = unsafe { slice::from_raw_parts(xyz_in, xyz_len) };
    let ranks_lo = unsafe { slice::from_raw_parts_mut(ranks_lo_out, n) };
    let ranks_hi = unsafe { slice::from_raw_parts_mut(ranks_hi_out, n) };

    // Items fail in input order, as in a serial loop: the first invalid
    // point bounds the batch, and a native failure before it wins.
    let mut points = Vec::with_capacity(n);
    for i in 0..n {
        let p = Vec3::new(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]);
        let len_sq = p.length_squared();
        if !p.is_finite() || !len_sq.is_finite() || len_sq == 0.0 {
            break;
        }
        points.push(p);
    }
    let Ok(zones) = grid.points_to_zones_bulk(level, &points, Threads::Auto) else {
        return CATALAN_FFI_ERR_NATIVE;
    };
    for (i, zone) in zones.into_iter().enumerate() {
        let Ok(rank) = grid.zone_rank(zone) else {
            return CATALAN_FFI_ERR_NATIVE;
        };
        ranks_lo[i] = rank as u64;
        ranks_hi[i] = (rank >> 64) as u64;
    }
    if points.len() < n {
        return CATALAN_FFI_ERR_INVALID_ARGUMENT;
    }
    CATALAN_FFI_OK
}

unsafe fn lonlat_to_zones_impl(
    grid: &NativeGrid,
    level: u8,
    n: usize,
    lon_deg: *const f64,
    lat_deg: *const f64,
    ranks_lo_out: *mut u64,
    ranks_hi_out: *mut u64,
) -> i32 {
    if grid.count_zones(level).is_err() {
        return CATALAN_FFI_ERR_INVALID_ARGUMENT;
    }
    if n == 0 {
        return CATALAN_FFI_OK;
    }
    if lon_deg.is_null() || lat_deg.is_null() || ranks_lo_out.is_null() || ranks_hi_out.is_null() {
        return CATALAN_FFI_ERR_NULL_POINTER;
    }
    let lon_buf = match validate_const_buf(lon_deg, n) {
        Ok(b) => b,
        Err(code) => return code,
    };
    let lat_buf = match validate_const_buf(lat_deg, n) {
        Ok(b) => b,
        Err(code) => return code,
    };
    let lo_buf = match validate_mut_buf(ranks_lo_out, n) {
        Ok(b) => b,
        Err(code) => return code,
    };
    let hi_buf = match validate_mut_buf(ranks_hi_out, n) {
        Ok(b) => b,
        Err(code) => return code,
    };
    if let Err(code) = check_non_overlapping(&[lon_buf, lat_buf, lo_buf, hi_buf]) {
        return code;
    }
    // SAFETY: All pointers are validated non-null, aligned, within `isize::MAX` bytes
    // without address wrap, and writable outputs are pairwise non-overlapping with all buffers.
    let lons = unsafe { slice::from_raw_parts(lon_deg, n) };
    let lats = unsafe { slice::from_raw_parts(lat_deg, n) };
    let ranks_lo = unsafe { slice::from_raw_parts_mut(ranks_lo_out, n) };
    let ranks_hi = unsafe { slice::from_raw_parts_mut(ranks_hi_out, n) };

    // Items fail in input order, as in a serial loop: the first invalid
    // coordinate bounds the batch, and a native failure before it wins.
    let surface = grid.surface();
    let mut points = Vec::with_capacity(n);
    for i in 0..n {
        let Ok(p) = surface.direction(lats[i], lons[i]) else {
            break;
        };
        points.push(p);
    }
    let Ok(zones) = grid.points_to_zones_bulk(level, &points, Threads::Auto) else {
        return CATALAN_FFI_ERR_NATIVE;
    };
    for (i, zone) in zones.into_iter().enumerate() {
        let Ok(rank) = grid.zone_rank(zone) else {
            return CATALAN_FFI_ERR_NATIVE;
        };
        ranks_lo[i] = rank as u64;
        ranks_hi[i] = (rank >> 64) as u64;
    }
    if points.len() < n {
        return CATALAN_FFI_ERR_INVALID_ARGUMENT;
    }
    CATALAN_FFI_OK
}

unsafe fn zones_to_centers_impl(
    grid: &NativeGrid,
    level: u8,
    n: usize,
    ranks_lo: *const u64,
    ranks_hi: *const u64,
    xyz_out: *mut f64,
) -> i32 {
    if grid.count_zones(level).is_err() {
        return CATALAN_FFI_ERR_INVALID_ARGUMENT;
    }
    if n == 0 {
        return CATALAN_FFI_OK;
    }
    if ranks_lo.is_null() || ranks_hi.is_null() || xyz_out.is_null() {
        return CATALAN_FFI_ERR_NULL_POINTER;
    }
    let Some(xyz_len) = n.checked_mul(3) else {
        return CATALAN_FFI_ERR_INVALID_ARGUMENT;
    };
    let lo_buf = match validate_const_buf(ranks_lo, n) {
        Ok(b) => b,
        Err(code) => return code,
    };
    let hi_buf = match validate_const_buf(ranks_hi, n) {
        Ok(b) => b,
        Err(code) => return code,
    };
    let out_buf = match validate_mut_buf(xyz_out, xyz_len) {
        Ok(b) => b,
        Err(code) => return code,
    };
    if let Err(code) = check_non_overlapping(&[lo_buf, hi_buf, out_buf]) {
        return code;
    }
    // SAFETY: All pointers are validated non-null, aligned, within `isize::MAX` bytes
    // without address wrap, and writable outputs are pairwise non-overlapping with all buffers.
    let lo = unsafe { slice::from_raw_parts(ranks_lo, n) };
    let hi = unsafe { slice::from_raw_parts(ranks_hi, n) };
    let out = unsafe { slice::from_raw_parts_mut(xyz_out, xyz_len) };

    // Items fail in input order, as in a serial loop: the first invalid rank
    // bounds the batch, and a native failure before it wins.
    let zones: Vec<_> = (0..n)
        .map_while(|i| {
            let rank = u128::from(lo[i]) | (u128::from(hi[i]) << 64);
            grid.zone_at_rank(level, rank).ok()
        })
        .collect();
    let Ok(centers) = grid.centers_bulk(&zones, Threads::Auto) else {
        return CATALAN_FFI_ERR_NATIVE;
    };
    for (i, c) in centers.into_iter().enumerate() {
        out[3 * i] = c.x;
        out[3 * i + 1] = c.y;
        out[3 * i + 2] = c.z;
    }
    if zones.len() < n {
        return CATALAN_FFI_ERR_INVALID_ARGUMENT;
    }
    CATALAN_FFI_OK
}

unsafe fn zone_areas_impl(
    grid: &NativeGrid,
    level: u8,
    n: usize,
    ranks_lo: *const u64,
    ranks_hi: *const u64,
    areas_out: *mut f64,
) -> i32 {
    if grid.count_zones(level).is_err() {
        return CATALAN_FFI_ERR_INVALID_ARGUMENT;
    }
    if n == 0 {
        return CATALAN_FFI_OK;
    }
    if ranks_lo.is_null() || ranks_hi.is_null() || areas_out.is_null() {
        return CATALAN_FFI_ERR_NULL_POINTER;
    }
    let lo_buf = match validate_const_buf(ranks_lo, n) {
        Ok(b) => b,
        Err(code) => return code,
    };
    let hi_buf = match validate_const_buf(ranks_hi, n) {
        Ok(b) => b,
        Err(code) => return code,
    };
    let out_buf = match validate_mut_buf(areas_out, n) {
        Ok(b) => b,
        Err(code) => return code,
    };
    if let Err(code) = check_non_overlapping(&[lo_buf, hi_buf, out_buf]) {
        return code;
    }
    // SAFETY: All pointers are validated non-null, aligned, within `isize::MAX` bytes
    // without address wrap, and writable outputs are pairwise non-overlapping with all buffers.
    let lo = unsafe { slice::from_raw_parts(ranks_lo, n) };
    let hi = unsafe { slice::from_raw_parts(ranks_hi, n) };
    let out = unsafe { slice::from_raw_parts_mut(areas_out, n) };

    // Items fail in input order, as in a serial loop: the first invalid rank
    // bounds the batch, and a native failure before it wins.
    let zones: Vec<_> = (0..n)
        .map_while(|i| {
            let rank = u128::from(lo[i]) | (u128::from(hi[i]) << 64);
            grid.zone_at_rank(level, rank).ok()
        })
        .collect();
    let Ok(areas) = grid.areas_bulk(&zones, Threads::Auto) else {
        return CATALAN_FFI_ERR_NATIVE;
    };
    out[..areas.len()].copy_from_slice(&areas);
    if zones.len() < n {
        return CATALAN_FFI_ERR_INVALID_ARGUMENT;
    }
    CATALAN_FFI_OK
}

fn build_latlon_to_a4_remapper(
    n_lon: usize,
    n_lat: usize,
    target_level: u8,
) -> Result<(ConservativeRemapper, usize, usize), i32> {
    if n_lon < 3 || n_lat < 2 || target_level > MAX_REMAP_TARGET_LEVEL {
        return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
    }
    let src_len = n_lon
        .checked_mul(n_lat)
        .ok_or(CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
    if src_len == 0 || src_len > MAX_REMAP_CELLS {
        return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
    }
    let grid = default_a4_grid()?;
    let dst_len_u128 = grid
        .count_zones(target_level)
        .map_err(|_| CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
    let dst_len = usize::try_from(dst_len_u128).map_err(|_| CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
    if dst_len == 0 || dst_len > MAX_REMAP_CELLS {
        return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
    }
    let source = SphericalCellMesh::regular_lon_lat(n_lon, n_lat)
        .map_err(|_| CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
    let target = SphericalCellMesh::from_native_grid(grid, target_level)
        .map_err(|_| CATALAN_FFI_ERR_NATIVE)?;
    if source.len() != src_len || target.len() != dst_len {
        return Err(CATALAN_FFI_ERR_NATIVE);
    }
    let max_pairs = src_len
        .saturating_add(dst_len)
        .saturating_mul(64)
        .max(1_000_000);
    let remapper = ConservativeRemapper::build(&source, &target, max_pairs)
        .map_err(|_| CATALAN_FFI_ERR_NATIVE)?;
    Ok((remapper, src_len, dst_len))
}

/// Return the binary ABI version of `catalan-dggs-ffi`.
#[unsafe(no_mangle)]
pub extern "C" fn catalan_ffi_version() -> u32 {
    CATALAN_FFI_VERSION
}

/// Bulk unit-sphere Cartesian `(x, y, z)` to Catalan A4 SliceDice zone ranks.
///
/// # Safety
/// For `n > 0`, `xyz_in` must point to `3 * n` readable `f64` values, and
/// `ranks_lo_out`, `ranks_hi_out` must point to `n` writable `u64` values
/// (non-overlapping with `xyz_in` and with each other).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_a4_points_to_zones(
    level: u8,
    n: usize,
    xyz_in: *const f64,
    ranks_lo_out: *mut u64,
    ranks_hi_out: *mut u64,
) -> i32 {
    ffi_guard(|| {
        let grid = match default_a4_grid() {
            Ok(g) => g,
            Err(code) => return code,
        };
        // SAFETY: Validation of all pointers, alignment, lengths, and non-overlap happens inside `points_to_zones_impl`.
        unsafe { points_to_zones_impl(grid, level, n, xyz_in, ranks_lo_out, ranks_hi_out) }
    })
}

/// Bulk WGS84 authalic `(lon_deg, lat_deg)` to Catalan A4 SliceDice zone ranks.
///
/// # Safety
/// For `n > 0`, `lon_deg` and `lat_deg` must point to `n` readable `f64` values,
/// and `ranks_lo_out`, `ranks_hi_out` must point to `n` writable `u64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_a4_lonlat_to_zones(
    level: u8,
    n: usize,
    lon_deg: *const f64,
    lat_deg: *const f64,
    ranks_lo_out: *mut u64,
    ranks_hi_out: *mut u64,
) -> i32 {
    ffi_guard(|| {
        let grid = match default_a4_grid() {
            Ok(g) => g,
            Err(code) => return code,
        };
        // SAFETY: Validation of all pointers, alignment, lengths, and non-overlap happens inside `lonlat_to_zones_impl`.
        unsafe {
            lonlat_to_zones_impl(grid, level, n, lon_deg, lat_deg, ranks_lo_out, ranks_hi_out)
        }
    })
}

/// Bulk Catalan A4 SliceDice zone ranks to unit-sphere `(x, y, z)` centers.
///
/// # Safety
/// For `n > 0`, `ranks_lo` and `ranks_hi` must point to `n` readable `u64` values,
/// and `xyz_out` must point to `3 * n` writable `f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_a4_zones_to_centers(
    level: u8,
    n: usize,
    ranks_lo: *const u64,
    ranks_hi: *const u64,
    xyz_out: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let grid = match default_a4_grid() {
            Ok(g) => g,
            Err(code) => return code,
        };
        // SAFETY: Validation of all pointers, alignment, lengths, and non-overlap happens inside `zones_to_centers_impl`.
        unsafe { zones_to_centers_impl(grid, level, n, ranks_lo, ranks_hi, xyz_out) }
    })
}

/// Bulk Catalan A4 SliceDice zone ranks to WGS84 authalic `(lon_deg, lat_deg)` centers.
///
/// # Safety
/// For `n > 0`, `ranks_lo` and `ranks_hi` must point to `n` readable `u64` values,
/// and `lon_deg_out`, `lat_deg_out` must point to `n` writable `f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_a4_zones_to_lonlat(
    level: u8,
    n: usize,
    ranks_lo: *const u64,
    ranks_hi: *const u64,
    lon_deg_out: *mut f64,
    lat_deg_out: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let grid = match default_a4_grid() {
            Ok(g) => g,
            Err(code) => return code,
        };
        if grid.count_zones(level).is_err() {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        if n == 0 {
            return CATALAN_FFI_OK;
        }
        if ranks_lo.is_null()
            || ranks_hi.is_null()
            || lon_deg_out.is_null()
            || lat_deg_out.is_null()
        {
            return CATALAN_FFI_ERR_NULL_POINTER;
        }
        let lo_buf = match validate_const_buf(ranks_lo, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let hi_buf = match validate_const_buf(ranks_hi, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let lon_buf = match validate_mut_buf(lon_deg_out, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let lat_buf = match validate_mut_buf(lat_deg_out, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        if let Err(code) = check_non_overlapping(&[lo_buf, hi_buf, lon_buf, lat_buf]) {
            return code;
        }
        // SAFETY: All pointers are validated non-null, aligned, within `isize::MAX` bytes
        // without address wrap, and writable outputs are pairwise non-overlapping with all buffers.
        let lo = unsafe { slice::from_raw_parts(ranks_lo, n) };
        let hi = unsafe { slice::from_raw_parts(ranks_hi, n) };
        let lon_out = unsafe { slice::from_raw_parts_mut(lon_deg_out, n) };
        let lat_out = unsafe { slice::from_raw_parts_mut(lat_deg_out, n) };

        // Items fail in input order, as in a serial loop: the first invalid
        // rank bounds the batch, and a native failure before it wins.
        let surface = grid.surface();
        let zones: Vec<_> = (0..n)
            .map_while(|i| {
                let rank = u128::from(lo[i]) | (u128::from(hi[i]) << 64);
                grid.zone_at_rank(level, rank).ok()
            })
            .collect();
        let Ok(centers) = grid.centers_bulk(&zones, Threads::Auto) else {
            return CATALAN_FFI_ERR_NATIVE;
        };
        for (i, c) in centers.into_iter().enumerate() {
            let Ok([lat, lon]) = surface.geographic(c) else {
                return CATALAN_FFI_ERR_NATIVE;
            };
            lon_out[i] = lon;
            lat_out[i] = lat;
        }
        if zones.len() < n {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        CATALAN_FFI_OK
    })
}

/// Bulk Catalan A4 SliceDice zone ranks to WGS84 authalic cell areas ($\text{m}^2$).
///
/// # Safety
/// For `n > 0`, `ranks_lo` and `ranks_hi` must point to `n` readable `u64` values,
/// and `areas_out` must point to `n` writable `f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_a4_zone_areas(
    level: u8,
    n: usize,
    ranks_lo: *const u64,
    ranks_hi: *const u64,
    areas_out: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let grid = match default_a4_grid() {
            Ok(g) => g,
            Err(code) => return code,
        };
        // SAFETY: Validation of all pointers, alignment, lengths, and non-overlap happens inside `zone_areas_impl`.
        unsafe { zone_areas_impl(grid, level, n, ranks_lo, ranks_hi, areas_out) }
    })
}

/// Bulk unit-sphere Cartesian `(x, y, z)` to Catalan A4 `SmoothCatalan` zone ranks.
///
/// # Safety
/// For `n > 0`, `xyz_in` must point to `3 * n` readable `f64` values, and
/// `ranks_lo_out`, `ranks_hi_out` must point to `n` writable `u64` values
/// (non-overlapping with `xyz_in` and with each other).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_smooth_a4_points_to_zones(
    level: u8,
    n: usize,
    xyz_in: *const f64,
    ranks_lo_out: *mut u64,
    ranks_hi_out: *mut u64,
) -> i32 {
    ffi_guard(|| {
        let grid = match default_smooth_a4_grid() {
            Ok(g) => g,
            Err(code) => return code,
        };
        // SAFETY: Validation of all pointers, alignment, lengths, and non-overlap happens inside `points_to_zones_impl`.
        unsafe { points_to_zones_impl(grid, level, n, xyz_in, ranks_lo_out, ranks_hi_out) }
    })
}

/// Bulk WGS84 authalic `(lon_deg, lat_deg)` to Catalan A4 `SmoothCatalan` zone ranks.
///
/// # Safety
/// For `n > 0`, `lon_deg` and `lat_deg` must point to `n` readable `f64` values,
/// and `ranks_lo_out`, `ranks_hi_out` must point to `n` writable `u64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_smooth_a4_lonlat_to_zones(
    level: u8,
    n: usize,
    lon_deg: *const f64,
    lat_deg: *const f64,
    ranks_lo_out: *mut u64,
    ranks_hi_out: *mut u64,
) -> i32 {
    ffi_guard(|| {
        let grid = match default_smooth_a4_grid() {
            Ok(g) => g,
            Err(code) => return code,
        };
        // SAFETY: Validation of all pointers, alignment, lengths, and non-overlap happens inside `lonlat_to_zones_impl`.
        unsafe {
            lonlat_to_zones_impl(grid, level, n, lon_deg, lat_deg, ranks_lo_out, ranks_hi_out)
        }
    })
}

/// Bulk Catalan A4 `SmoothCatalan` zone ranks to unit-sphere `(x, y, z)` centers.
///
/// # Safety
/// For `n > 0`, `ranks_lo` and `ranks_hi` must point to `n` readable `u64` values,
/// and `xyz_out` must point to `3 * n` writable `f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_smooth_a4_zones_to_centers(
    level: u8,
    n: usize,
    ranks_lo: *const u64,
    ranks_hi: *const u64,
    xyz_out: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let grid = match default_smooth_a4_grid() {
            Ok(g) => g,
            Err(code) => return code,
        };
        // SAFETY: Validation of all pointers, alignment, lengths, and non-overlap happens inside `zones_to_centers_impl`.
        unsafe { zones_to_centers_impl(grid, level, n, ranks_lo, ranks_hi, xyz_out) }
    })
}

/// Bulk Catalan A4 `SmoothCatalan` zone ranks to WGS84 authalic cell areas ($\text{m}^2$).
///
/// # Safety
/// For `n > 0`, `ranks_lo` and `ranks_hi` must point to `n` readable `u64` values,
/// and `areas_out` must point to `n` writable `f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_smooth_a4_zone_areas(
    level: u8,
    n: usize,
    ranks_lo: *const u64,
    ranks_hi: *const u64,
    areas_out: *mut f64,
) -> i32 {
    ffi_guard(|| {
        let grid = match default_smooth_a4_grid() {
            Ok(g) => g,
            Err(code) => return code,
        };
        // SAFETY: Validation of all pointers, alignment, lengths, and non-overlap happens inside `zone_areas_impl`.
        unsafe { zone_areas_impl(grid, level, n, ranks_lo, ranks_hi, areas_out) }
    })
}

/// Bulk 128-bit CFL-coupled spatiotemporal key encoding (`catalan-st-v1`).
///
/// # Safety
/// For `n > 0`, `ranks_lo`, `ranks_hi`, `t_steps`, and `z_layers` must point to
/// `n` readable elements, and `keys_lo_out`, `keys_hi_out` must point to `n`
/// writable `u64` elements.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn catalan_st_encode_batch(
    regime: u8,
    curve: u8,
    gamma: i8,
    z_onset: u8,
    level: u8,
    n: usize,
    ranks_lo: *const u64,
    ranks_hi: *const u64,
    t_steps: *const u64,
    z_layers: *const u32,
    keys_lo_out: *mut u64,
    keys_hi_out: *mut u64,
) -> i32 {
    ffi_guard(|| {
        let Ok(regime) = SpacetimeRegime::from_u8(regime) else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        let Ok(curve) = SpacetimeCurve::from_u8(curve) else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        let Ok(config) = SpacetimeConfig::new(regime, curve, gamma, z_onset) else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        if level > config.max_level() {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        let hex_grid = match default_a4_hex() {
            Ok(h) => h,
            Err(code) => return code,
        };
        let Ok(cell_count) = hex_grid.cell_count(level) else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        if n == 0 {
            return CATALAN_FFI_OK;
        }
        if ranks_lo.is_null()
            || ranks_hi.is_null()
            || t_steps.is_null()
            || z_layers.is_null()
            || keys_lo_out.is_null()
            || keys_hi_out.is_null()
        {
            return CATALAN_FFI_ERR_NULL_POINTER;
        }
        let r_lo_buf = match validate_const_buf(ranks_lo, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let r_hi_buf = match validate_const_buf(ranks_hi, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let ts_buf = match validate_const_buf(t_steps, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let zs_buf = match validate_const_buf(z_layers, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let k_lo_buf = match validate_mut_buf(keys_lo_out, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let k_hi_buf = match validate_mut_buf(keys_hi_out, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        if let Err(code) =
            check_non_overlapping(&[r_lo_buf, r_hi_buf, ts_buf, zs_buf, k_lo_buf, k_hi_buf])
        {
            return code;
        }
        // SAFETY: All pointers are validated non-null, aligned, within `isize::MAX` bytes
        // without address wrap, and writable outputs are pairwise non-overlapping with all buffers.
        let r_lo = unsafe { slice::from_raw_parts(ranks_lo, n) };
        let r_hi = unsafe { slice::from_raw_parts(ranks_hi, n) };
        let ts = unsafe { slice::from_raw_parts(t_steps, n) };
        let zs = unsafe { slice::from_raw_parts(z_layers, n) };
        let k_lo = unsafe { slice::from_raw_parts_mut(keys_lo_out, n) };
        let k_hi = unsafe { slice::from_raw_parts_mut(keys_hi_out, n) };

        for i in 0..n {
            if r_hi[i] != 0 || r_lo[i] >= cell_count {
                return CATALAN_FFI_ERR_INVALID_ARGUMENT;
            }
            let cell = HexCell {
                resolution: level,
                vertex: r_lo[i],
            };
            let Ok(key) = SpacetimeKey::encode_hex_cell(hex_grid, config, cell, ts[i], zs[i])
            else {
                return CATALAN_FFI_ERR_INVALID_ARGUMENT;
            };
            let raw = key.raw();
            k_lo[i] = raw as u64;
            k_hi[i] = (raw >> 64) as u64;
        }
        CATALAN_FFI_OK
    })
}

/// Bulk 128-bit CFL-coupled spatiotemporal key decoding (`catalan-st-v1`) back to
/// `(level, rank_lo, rank_hi, t_step, z_layer)`.
///
/// # Safety
/// For `n > 0`, `keys_lo` and `keys_hi` must point to `n` readable `u64` elements,
/// and `level_out`, `ranks_lo_out`, `ranks_hi_out`, `t_steps_out`, `z_layers_out`
/// must point to `n` writable elements, pairwise non-overlapping with all inputs and
/// other outputs.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn catalan_st_decode_batch(
    n: usize,
    keys_lo: *const u64,
    keys_hi: *const u64,
    level_out: *mut u8,
    ranks_lo_out: *mut u64,
    ranks_hi_out: *mut u64,
    t_steps_out: *mut u64,
    z_layers_out: *mut u32,
) -> i32 {
    ffi_guard(|| {
        let hex_grid = match default_a4_hex() {
            Ok(h) => h,
            Err(code) => return code,
        };
        if n == 0 {
            return CATALAN_FFI_OK;
        }
        if keys_lo.is_null()
            || keys_hi.is_null()
            || level_out.is_null()
            || ranks_lo_out.is_null()
            || ranks_hi_out.is_null()
            || t_steps_out.is_null()
            || z_layers_out.is_null()
        {
            return CATALAN_FFI_ERR_NULL_POINTER;
        }
        let k_lo_buf = match validate_const_buf(keys_lo, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let k_hi_buf = match validate_const_buf(keys_hi, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let lvl_buf = match validate_mut_buf(level_out, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let r_lo_buf = match validate_mut_buf(ranks_lo_out, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let r_hi_buf = match validate_mut_buf(ranks_hi_out, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let ts_buf = match validate_mut_buf(t_steps_out, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let zs_buf = match validate_mut_buf(z_layers_out, n) {
            Ok(b) => b,
            Err(code) => return code,
        };
        if let Err(code) = check_non_overlapping(&[
            k_lo_buf, k_hi_buf, lvl_buf, r_lo_buf, r_hi_buf, ts_buf, zs_buf,
        ]) {
            return code;
        }
        // SAFETY: All pointers are validated non-null, aligned, within `isize::MAX` bytes
        // without address wrap, and writable outputs are pairwise non-overlapping with all buffers.
        let k_lo = unsafe { slice::from_raw_parts(keys_lo, n) };
        let k_hi = unsafe { slice::from_raw_parts(keys_hi, n) };
        let levels = unsafe { slice::from_raw_parts_mut(level_out, n) };
        let r_lo = unsafe { slice::from_raw_parts_mut(ranks_lo_out, n) };
        let r_hi = unsafe { slice::from_raw_parts_mut(ranks_hi_out, n) };
        let t_steps = unsafe { slice::from_raw_parts_mut(t_steps_out, n) };
        let z_layers = unsafe { slice::from_raw_parts_mut(z_layers_out, n) };

        for i in 0..n {
            let raw = u128::from(k_lo[i]) | (u128::from(k_hi[i]) << 64);
            let Ok((cell, t_step, z)) = SpacetimeKey(raw).decode_hex_cell(hex_grid) else {
                return CATALAN_FFI_ERR_INVALID_ARGUMENT;
            };
            let rank = u128::from(cell.vertex);
            levels[i] = cell.resolution;
            r_lo[i] = rank as u64;
            r_hi[i] = (rank >> 64) as u64;
            t_steps[i] = t_step;
            z_layers[i] = z;
        }
        CATALAN_FFI_OK
    })
}

/// Exact conservative remapping from a regular `(n_lat, n_lon)` latitude-longitude
/// grid to the Catalan A4 SliceDice grid at `target_level`.
///
/// Latitude convention: rows are equal steps of **authalic** latitude (the source
/// mesh is `SphericalCellMesh::regular_lon_lat`), not of the geodetic latitude used
/// by `catalan_a4_lonlat_to_zones` / `catalan_a4_zones_to_lonlat`. A field on a
/// regular geodetic grid (for example ERA5) therefore lands up to about 0.13 degrees
/// of latitude off (near 45 degrees). The Rust constructor
/// `SphericalCellMesh::regular_lon_lat_geodetic` builds rows at equal steps of
/// geodetic latitude; it is not exposed through this ABI.
///
/// - `u_src` has row-major shape `[n_lat, n_lon]` (`j * n_lon + i`, south-to-north,
///   west-to-east).
/// - `u_dst_out` must hold `30 * 4^target_level + 2` `f64` values.
/// - `second_order`: `0` for 1st-order piecewise-constant remap, `1` for 2nd-order
///   Barth-Jespersen slope-limited conservative remap.
///
/// # Safety
/// `u_src` must point to `n_lon * n_lat` readable `f64` values and `u_dst_out`
/// must point to `30 * 4^target_level + 2` writable `f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_remap_latlon_to_a4(
    n_lon: usize,
    n_lat: usize,
    target_level: u8,
    u_src: *const f64,
    u_dst_out: *mut f64,
    second_order: u8,
) -> i32 {
    ffi_guard(|| {
        if second_order > 1 || n_lon < 3 || n_lat < 2 || target_level > MAX_REMAP_TARGET_LEVEL {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        let Some(src_len) = n_lon.checked_mul(n_lat) else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        if src_len == 0 || src_len > MAX_REMAP_CELLS {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        let grid = match default_a4_grid() {
            Ok(g) => g,
            Err(code) => return code,
        };
        let Ok(dst_len_u128) = grid.count_zones(target_level) else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        let Ok(dst_len) = usize::try_from(dst_len_u128) else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        if dst_len == 0 || dst_len > MAX_REMAP_CELLS {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        if u_src.is_null() || u_dst_out.is_null() {
            return CATALAN_FFI_ERR_NULL_POINTER;
        }
        let src_buf = match validate_const_buf(u_src, src_len) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let dst_buf = match validate_mut_buf(u_dst_out, dst_len) {
            Ok(b) => b,
            Err(code) => return code,
        };
        if let Err(code) = check_non_overlapping(&[src_buf, dst_buf]) {
            return code;
        }

        // Construct and validate source/target meshes and remapper BEFORE creating raw slices.
        let (remapper, built_src, built_dst) =
            match build_latlon_to_a4_remapper(n_lon, n_lat, target_level) {
                Ok(v) => v,
                Err(code) => return code,
            };
        if built_src != src_len || built_dst != dst_len {
            return CATALAN_FFI_ERR_NATIVE;
        }

        // SAFETY: Both pointers are validated non-null, aligned, within `isize::MAX` bytes
        // without address wrap, and non-overlapping; mesh dimensions match `src_len`/`dst_len`.
        let src_vals = unsafe { slice::from_raw_parts(u_src, src_len) };
        let remapped = if second_order == 1 {
            remapper.remap_second_order(src_vals)
        } else {
            remapper.remap_first_order(src_vals)
        };
        let Ok(result) = remapped else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        if result.len() != dst_len {
            return CATALAN_FFI_ERR_NATIVE;
        }
        let dst_vals = unsafe { slice::from_raw_parts_mut(u_dst_out, dst_len) };
        dst_vals.copy_from_slice(&result);
        CATALAN_FFI_OK
    })
}

/// Create a reusable opaque `ConservativeRemapper` handle mapping a regular
/// `(n_lat, n_lon)` latitude-longitude grid to the Catalan A4 SliceDice grid at
/// `target_level`.
///
/// Latitude convention: rows are equal steps of **authalic** latitude (the source
/// mesh is `SphericalCellMesh::regular_lon_lat`), not of the geodetic latitude used
/// by `catalan_a4_lonlat_to_zones` / `catalan_a4_zones_to_lonlat`. A field on a
/// regular geodetic grid (for example ERA5) therefore lands up to about 0.13 degrees
/// of latitude off (near 45 degrees). The Rust constructor
/// `SphericalCellMesh::regular_lon_lat_geodetic` builds rows at equal steps of
/// geodetic latitude; it is not exposed through this ABI.
///
/// The returned handle must eventually be freed with [`catalan_remapper_destroy`].
///
/// # Safety
/// `handle_out` must be a valid, aligned, writable pointer to a `*mut c_void`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_remapper_create_latlon_to_a4(
    n_lon: usize,
    n_lat: usize,
    target_level: u8,
    handle_out: *mut *mut c_void,
) -> i32 {
    ffi_guard(|| {
        if handle_out.is_null() {
            return CATALAN_FFI_ERR_NULL_POINTER;
        }
        if let Err(code) = validate_mut_buf(handle_out, 1) {
            return code;
        }
        let (remapper, _, _) = match build_latlon_to_a4_remapper(n_lon, n_lat, target_level) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let raw = Box::into_raw(Box::new(FfiRemapper {
            magic: REMAPPER_HANDLE_MAGIC,
            remapper,
        }))
        .cast::<c_void>();
        // SAFETY: `handle_out` is validated non-null, aligned, and writable for 1 pointer slot.
        unsafe {
            *handle_out = raw;
        }
        CATALAN_FFI_OK
    })
}

/// Apply a prebuilt opaque `ConservativeRemapper` handle (`target <- source`).
///
/// For handles from [`catalan_remapper_create_latlon_to_a4`] the source rows are
/// equal steps of **authalic** latitude, not geodetic latitude (see that function).
///
/// # Safety
/// `handle` must be a live handle returned by [`catalan_remapper_create_latlon_to_a4`],
/// `u_src` must point to `src_len` readable `f64` values, and `u_dst_out` must point to
/// `dst_len` writable `f64` values (non-overlapping with `u_src` and `handle`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_remapper_apply(
    handle: *const c_void,
    src_len: usize,
    u_src: *const f64,
    dst_len: usize,
    u_dst_out: *mut f64,
    second_order: u8,
) -> i32 {
    ffi_guard(|| {
        if second_order > 1 {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        if handle.is_null() || u_src.is_null() || u_dst_out.is_null() {
            return CATALAN_FFI_ERR_NULL_POINTER;
        }
        let handle_ptr = handle.cast::<FfiRemapper>();
        let handle_buf = match validate_const_buf(handle_ptr, 1) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let src_buf = match validate_const_buf(u_src, src_len) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let dst_buf = match validate_mut_buf(u_dst_out, dst_len) {
            Ok(b) => b,
            Err(code) => return code,
        };
        if let Err(code) = check_non_overlapping(&[handle_buf, src_buf, dst_buf]) {
            return code;
        }
        // SAFETY: `handle_ptr` is non-null, aligned, non-wrapping, and disjoint from writable `u_dst_out`.
        let wrapper = unsafe { &*handle_ptr };
        if wrapper.magic != REMAPPER_HANDLE_MAGIC {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        if src_len != wrapper.remapper.source_count() || dst_len != wrapper.remapper.target_count()
        {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        // SAFETY: `u_src` and `u_dst_out` are validated non-null, aligned, non-wrapping,
        // non-overlapping, and match `source_count()` / `target_count()`.
        let src_vals = unsafe { slice::from_raw_parts(u_src, src_len) };
        let remapped = if second_order == 1 {
            wrapper.remapper.remap_second_order(src_vals)
        } else {
            wrapper.remapper.remap_first_order(src_vals)
        };
        let Ok(result) = remapped else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        if result.len() != dst_len {
            return CATALAN_FFI_ERR_NATIVE;
        }
        let dst_vals = unsafe { slice::from_raw_parts_mut(u_dst_out, dst_len) };
        dst_vals.copy_from_slice(&result);
        CATALAN_FFI_OK
    })
}

/// Apply the exact mass-adjoint of a prebuilt opaque `ConservativeRemapper` handle
/// (`source <- target`).
///
/// For handles from [`catalan_remapper_create_latlon_to_a4`] the output rows are
/// equal steps of **authalic** latitude, not geodetic latitude (see that function).
///
/// # Safety
/// `handle` must be a live handle returned by [`catalan_remapper_create_latlon_to_a4`],
/// `u_dst` must point to `dst_len` readable `f64` values, and `u_src_out` must point to
/// `src_len` writable `f64` values (non-overlapping with `u_dst` and `handle`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_remapper_apply_adjoint(
    handle: *const c_void,
    dst_len: usize,
    u_dst: *const f64,
    src_len: usize,
    u_src_out: *mut f64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || u_dst.is_null() || u_src_out.is_null() {
            return CATALAN_FFI_ERR_NULL_POINTER;
        }
        let handle_ptr = handle.cast::<FfiRemapper>();
        let handle_buf = match validate_const_buf(handle_ptr, 1) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let dst_buf = match validate_const_buf(u_dst, dst_len) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let src_buf = match validate_mut_buf(u_src_out, src_len) {
            Ok(b) => b,
            Err(code) => return code,
        };
        if let Err(code) = check_non_overlapping(&[handle_buf, dst_buf, src_buf]) {
            return code;
        }
        // SAFETY: `handle_ptr` is non-null, aligned, non-wrapping, and disjoint from writable `u_src_out`.
        let wrapper = unsafe { &*handle_ptr };
        if wrapper.magic != REMAPPER_HANDLE_MAGIC {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        if dst_len != wrapper.remapper.target_count() || src_len != wrapper.remapper.source_count()
        {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        // SAFETY: `u_dst` and `u_src_out` are validated non-null, aligned, non-wrapping,
        // non-overlapping, and match `target_count()` / `source_count()`.
        let dst_vals = unsafe { slice::from_raw_parts(u_dst, dst_len) };
        let Ok(result) = wrapper.remapper.remap_adjoint(dst_vals) else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        if result.len() != src_len {
            return CATALAN_FFI_ERR_NATIVE;
        }
        let src_vals = unsafe { slice::from_raw_parts_mut(u_src_out, src_len) };
        src_vals.copy_from_slice(&result);
        CATALAN_FFI_OK
    })
}

/// Destroy a prebuilt opaque `ConservativeRemapper` handle.
///
/// Passing `NULL` is a safe no-op returning `CATALAN_FFI_OK`.
///
/// # Safety
/// If non-null, `handle` must be a live handle returned by
/// [`catalan_remapper_create_latlon_to_a4`] and must not be used after destruction.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_remapper_destroy(handle: *mut c_void) -> i32 {
    ffi_guard(|| {
        if handle.is_null() {
            return CATALAN_FFI_OK;
        }
        let handle_ptr = handle.cast::<FfiRemapper>();
        if let Err(code) = validate_mut_buf(handle_ptr, 1) {
            return code;
        }
        // SAFETY: `handle_ptr` is non-null, aligned, and points to a boxed `FfiRemapper`.
        let valid = unsafe { (*handle_ptr).magic == REMAPPER_HANDLE_MAGIC };
        if !valid {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        unsafe {
            (*handle_ptr).magic = 0;
            drop(Box::from_raw(handle_ptr));
        }
        CATALAN_FFI_OK
    })
}

/// Encode a Catalan A4 SliceDice fine-level field into a self-describing `CATWSHD1`
/// conservation-guaranteed spherical wavelet shard.
///
/// - Uses `QuantizationMode::Lossless` when `abs_tol == 0.0`, or
///   `QuantizationMode::ErrorBounded { abs_tol }` when `abs_tol > 0.0`.
/// - Requires `coarse_level < fine_level && fine_level <= 6`.
/// - If `out_buf` is null or `out_cap < bytes.len()`, writes the required byte length
///   to `*out_len` and returns `CATALAN_FFI_ERR_BUFFER_TOO_SMALL` (`-5`).
///
/// # Safety
/// `u_fine` must point to `n_fine` readable `f64` values, `out_len` must point to a
/// writable `usize`, and if `out_buf` is non-null it must point to `out_cap` writable
/// bytes non-overlapping with `u_fine` and `out_len`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn catalan_codec_a4_encode(
    coarse_level: u8,
    fine_level: u8,
    n_fine: usize,
    u_fine: *const f64,
    abs_tol: f64,
    block_size: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if coarse_level >= fine_level || fine_level > MAX_CODEC_FINE_LEVEL {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        if block_size == 0 || block_size > u32::MAX as usize {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        if !abs_tol.is_finite() || abs_tol < 0.0 {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        let mode = if abs_tol == 0.0 {
            QuantizationMode::Lossless
        } else {
            QuantizationMode::ErrorBounded { abs_tol }
        };
        if u_fine.is_null() || out_len.is_null() {
            return CATALAN_FFI_ERR_NULL_POINTER;
        }
        let u_buf = match validate_const_buf(u_fine, n_fine) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let len_buf = match validate_mut_buf(out_len, 1) {
            Ok(b) => b,
            Err(code) => return code,
        };
        if !out_buf.is_null() {
            let out_range = match validate_mut_buf(out_buf, out_cap) {
                Ok(b) => b,
                Err(code) => return code,
            };
            if let Err(code) = check_non_overlapping(&[u_buf, len_buf, out_range]) {
                return code;
            }
        } else if let Err(code) = check_non_overlapping(&[u_buf, len_buf]) {
            return code;
        }

        let grid = match default_a4_grid() {
            Ok(g) => g,
            Err(code) => return code,
        };
        let Ok(expected_fine_u128) = grid.count_zones(fine_level) else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        if usize::try_from(expected_fine_u128) != Ok(n_fine) {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        let codec = match default_a4_codec(coarse_level, fine_level) {
            Ok(c) => c,
            Err(code) => return code,
        };
        if codec.hierarchy().fine_count() != n_fine {
            return CATALAN_FFI_ERR_NATIVE;
        }

        // SAFETY: `u_fine` is validated non-null, aligned, non-wrapping, non-overlapping with outputs,
        // and `n_fine` matches the fine-level zone count.
        let input = unsafe { slice::from_raw_parts(u_fine, n_fine) };
        let shard = match codec.encode_shard(input, mode, block_size) {
            Ok(s) => s,
            Err(CodecError::InvalidParameter(_) | CodecError::DimensionMismatch { .. }) => {
                return CATALAN_FFI_ERR_INVALID_ARGUMENT;
            }
            Err(_) => return CATALAN_FFI_ERR_NATIVE,
        };

        // SAFETY: `out_len` is validated non-null, aligned, writable, and non-overlapping.
        unsafe {
            *out_len = shard.bytes.len();
        }
        if out_buf.is_null() || out_cap < shard.bytes.len() {
            return CATALAN_FFI_ERR_BUFFER_TOO_SMALL;
        }
        // SAFETY: `out_buf` is validated non-null, aligned, writable for `out_cap >= shard.bytes.len()`,
        // and non-overlapping with `u_fine` and `out_len`.
        let dst = unsafe { slice::from_raw_parts_mut(out_buf, shard.bytes.len()) };
        dst.copy_from_slice(&shard.bytes);
        CATALAN_FFI_OK
    })
}

/// Decode a `CATWSHD1` conservation-guaranteed spherical wavelet shard back to a
/// Catalan A4 SliceDice fine-level field.
///
/// Requires `coarse_level < fine_level && fine_level <= 6`.
///
/// # Safety
/// `in_buf` must point to `in_len` readable bytes and `u_fine_out` must point to
/// `n_fine` writable `f64` values (non-overlapping with `in_buf`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_codec_a4_decode(
    coarse_level: u8,
    fine_level: u8,
    in_len: usize,
    in_buf: *const u8,
    n_fine: usize,
    u_fine_out: *mut f64,
) -> i32 {
    ffi_guard(|| {
        if coarse_level >= fine_level || fine_level > MAX_CODEC_FINE_LEVEL {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        if in_buf.is_null() || u_fine_out.is_null() {
            return CATALAN_FFI_ERR_NULL_POINTER;
        }
        if in_len == 0 {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        let in_range = match validate_const_buf(in_buf, in_len) {
            Ok(b) => b,
            Err(code) => return code,
        };
        let out_range = match validate_mut_buf(u_fine_out, n_fine) {
            Ok(b) => b,
            Err(code) => return code,
        };
        if let Err(code) = check_non_overlapping(&[in_range, out_range]) {
            return code;
        }

        let grid = match default_a4_grid() {
            Ok(g) => g,
            Err(code) => return code,
        };
        let Ok(expected_fine_u128) = grid.count_zones(fine_level) else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        if usize::try_from(expected_fine_u128) != Ok(n_fine) {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        let codec = match default_a4_codec(coarse_level, fine_level) {
            Ok(c) => c,
            Err(code) => return code,
        };
        if codec.hierarchy().fine_count() != n_fine {
            return CATALAN_FFI_ERR_NATIVE;
        }

        // SAFETY: `in_buf` is validated non-null, aligned, non-wrapping, and disjoint from `u_fine_out`.
        let bytes = unsafe { slice::from_raw_parts(in_buf, in_len) };
        let decoded = match codec.decode_shard(bytes) {
            Ok(v) => v,
            Err(
                CodecError::InvalidParameter(_)
                | CodecError::DimensionMismatch { .. }
                | CodecError::CorruptShard(_)
                | CodecError::ChecksumMismatch,
            ) => return CATALAN_FFI_ERR_INVALID_ARGUMENT,
            Err(_) => return CATALAN_FFI_ERR_NATIVE,
        };
        if decoded.len() != n_fine {
            return CATALAN_FFI_ERR_NATIVE;
        }
        // SAFETY: `u_fine_out` is validated non-null, aligned, writable for `n_fine`, and disjoint from `in_buf`.
        let dst = unsafe { slice::from_raw_parts_mut(u_fine_out, n_fine) };
        dst.copy_from_slice(&decoded);
        CATALAN_FFI_OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn ffi_version_and_a4_hex_geometry_and_overflow_guard() {
        assert_eq!(catalan_ffi_version(), 2);
        let hex = default_a4_hex().unwrap();
        assert_eq!(hex.geometry(), HexGeometry::SliceDice);

        // Huge finite coordinates whose length_squared overflows to +inf must return -2 cleanly.
        let huge = [1e200_f64, 1e200, 1e200];
        let mut lo = [0u64; 1];
        let mut hi = [0u64; 1];
        let rc = unsafe {
            catalan_a4_points_to_zones(2, 1, huge.as_ptr(), lo.as_mut_ptr(), hi.as_mut_ptr())
        };
        assert_eq!(rc, CATALAN_FFI_ERR_INVALID_ARGUMENT);
        let rc_smooth = unsafe {
            catalan_smooth_a4_points_to_zones(2, 1, huge.as_ptr(), lo.as_mut_ptr(), hi.as_mut_ptr())
        };
        assert_eq!(rc_smooth, CATALAN_FFI_ERR_INVALID_ARGUMENT);
    }

    #[test]
    fn smooth_a4_bulk_roundtrip_and_areas() {
        let level = 2u8;
        let pts = [
            1.0_f64,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.577_350_269_189_625_8,
            0.577_350_269_189_625_8,
            0.577_350_269_189_625_8,
        ];
        let n = 4usize;
        let mut lo = [0u64; 4];
        let mut hi = [0u64; 4];
        let mut centers = [0.0_f64; 12];
        let mut areas = [0.0_f64; 4];

        assert_eq!(
            unsafe {
                catalan_smooth_a4_points_to_zones(
                    level,
                    n,
                    pts.as_ptr(),
                    lo.as_mut_ptr(),
                    hi.as_mut_ptr(),
                )
            },
            CATALAN_FFI_OK
        );
        assert_eq!(
            unsafe {
                catalan_smooth_a4_zones_to_centers(
                    level,
                    n,
                    lo.as_ptr(),
                    hi.as_ptr(),
                    centers.as_mut_ptr(),
                )
            },
            CATALAN_FFI_OK
        );
        assert_eq!(
            unsafe {
                catalan_smooth_a4_zone_areas(level, n, lo.as_ptr(), hi.as_ptr(), areas.as_mut_ptr())
            },
            CATALAN_FFI_OK
        );
        for i in 0..n {
            let c = Vec3::new(centers[3 * i], centers[3 * i + 1], centers[3 * i + 2]);
            assert!((c.length() - 1.0).abs() < 1e-13);
            assert!(areas[i] > 0.0 && areas[i].is_finite());
        }

        // Lon/lat -> SmoothCatalan zones matches points -> SmoothCatalan zones for matching directions.
        let lons = [0.0_f64, 90.0, -122.4, 15.2];
        let lats = [0.0_f64, 0.0, 37.8, -45.0];
        let mut ll_lo = [0u64; 4];
        let mut ll_hi = [0u64; 4];
        assert_eq!(
            unsafe {
                catalan_smooth_a4_lonlat_to_zones(
                    level,
                    n,
                    lons.as_ptr(),
                    lats.as_ptr(),
                    ll_lo.as_mut_ptr(),
                    ll_hi.as_mut_ptr(),
                )
            },
            CATALAN_FFI_OK
        );
        // Equator (0, 0) -> +X and (90, 0) -> +Y match first two points.
        assert_eq!(ll_lo[0], lo[0]);
        assert_eq!(ll_lo[1], lo[1]);
    }

    #[test]
    fn st_encode_and_decode_batch_roundtrip() {
        let level = 5u8;
        let ranks_lo = [0u64, 1, 31, 100, 30 * 1024 + 1];
        let ranks_hi = [0u64; 5];
        let t_steps = [0u64, 17, 1024, 999_999, 42];
        let z_layers = [0u32, 3, 7, 1, 5];
        let n = ranks_lo.len();

        let mut keys_lo = [0u64; 5];
        let mut keys_hi = [0u64; 5];
        assert_eq!(
            unsafe {
                catalan_st_encode_batch(
                    SpacetimeRegime::Hyperbolic3D1D as u8,
                    SpacetimeCurve::Hilbert as u8,
                    4,
                    2,
                    level,
                    n,
                    ranks_lo.as_ptr(),
                    ranks_hi.as_ptr(),
                    t_steps.as_ptr(),
                    z_layers.as_ptr(),
                    keys_lo.as_mut_ptr(),
                    keys_hi.as_mut_ptr(),
                )
            },
            CATALAN_FFI_OK
        );

        let mut dec_lvl = [0u8; 5];
        let mut dec_r_lo = [0u64; 5];
        let mut dec_r_hi = [0u64; 5];
        let mut dec_t = [0u64; 5];
        let mut dec_z = [0u32; 5];
        assert_eq!(
            unsafe {
                catalan_st_decode_batch(
                    n,
                    keys_lo.as_ptr(),
                    keys_hi.as_ptr(),
                    dec_lvl.as_mut_ptr(),
                    dec_r_lo.as_mut_ptr(),
                    dec_r_hi.as_mut_ptr(),
                    dec_t.as_mut_ptr(),
                    dec_z.as_mut_ptr(),
                )
            },
            CATALAN_FFI_OK
        );
        assert_eq!(dec_lvl, [level; 5]);
        assert_eq!(dec_r_lo, ranks_lo);
        assert_eq!(dec_r_hi, ranks_hi);
        assert_eq!(dec_t, t_steps);
        assert_eq!(dec_z, z_layers);

        // Corrupt key rejected cleanly.
        let bad_lo = [0u64];
        let bad_hi = [0u64];
        assert_eq!(
            unsafe {
                catalan_st_decode_batch(
                    1,
                    bad_lo.as_ptr(),
                    bad_hi.as_ptr(),
                    dec_lvl.as_mut_ptr(),
                    dec_r_lo.as_mut_ptr(),
                    dec_r_hi.as_mut_ptr(),
                    dec_t.as_mut_ptr(),
                    dec_z.as_mut_ptr(),
                )
            },
            CATALAN_FFI_ERR_INVALID_ARGUMENT
        );
    }

    #[test]
    fn opaque_remapper_handle_lifecycle_forward_and_adjoint() {
        let n_lon = 12usize;
        let n_lat = 6usize;
        let target_level = 1u8;
        let src_len = n_lon * n_lat;
        let dst_len = 30 * 4 + 2;

        let mut handle: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                catalan_remapper_create_latlon_to_a4(n_lon, n_lat, target_level, &mut handle)
            },
            CATALAN_FFI_OK
        );
        assert!(!handle.is_null());

        let u_src = vec![2.5_f64; src_len];
        let mut u_dst = vec![0.0_f64; dst_len];
        assert_eq!(
            unsafe {
                catalan_remapper_apply(
                    handle.cast_const(),
                    src_len,
                    u_src.as_ptr(),
                    dst_len,
                    u_dst.as_mut_ptr(),
                    1,
                )
            },
            CATALAN_FFI_OK
        );
        for &v in &u_dst {
            assert!((v - 2.5).abs() < 1e-13);
        }

        let mut u_adj = vec![0.0_f64; src_len];
        assert_eq!(
            unsafe {
                catalan_remapper_apply_adjoint(
                    handle.cast_const(),
                    dst_len,
                    u_dst.as_ptr(),
                    src_len,
                    u_adj.as_mut_ptr(),
                )
            },
            CATALAN_FFI_OK
        );
        for &v in &u_adj {
            assert!((v - 2.5).abs() < 1e-13);
        }

        // Dimension mismatch & overlapping buffer rejected.
        assert_eq!(
            unsafe {
                catalan_remapper_apply(
                    handle.cast_const(),
                    src_len - 1,
                    u_src.as_ptr(),
                    dst_len,
                    u_dst.as_mut_ptr(),
                    0,
                )
            },
            CATALAN_FFI_ERR_INVALID_ARGUMENT
        );

        assert_eq!(unsafe { catalan_remapper_destroy(handle) }, CATALAN_FFI_OK);
        assert_eq!(
            unsafe { catalan_remapper_destroy(ptr::null_mut()) },
            CATALAN_FFI_OK
        );
    }

    #[test]
    fn codec_a4_encode_decode_size_query_lossless_and_error_bounded() {
        let coarse = 0u8;
        let fine = 2u8;
        let n_fine = 30 * 16 + 2;
        let u_fine: Vec<f64> = (0..n_fine)
            .map(|i| 1.5 + ((i as f64) * 0.037).sin())
            .collect();

        // 1. Null-buffer size query returns CATALAN_FFI_ERR_BUFFER_TOO_SMALL (-5) and fills out_len.
        let mut needed = 0usize;
        let rc_query = unsafe {
            catalan_codec_a4_encode(
                coarse,
                fine,
                n_fine,
                u_fine.as_ptr(),
                1e-3,
                64,
                ptr::null_mut(),
                0,
                &mut needed,
            )
        };
        assert_eq!(rc_query, CATALAN_FFI_ERR_BUFFER_TOO_SMALL);
        assert!(needed > 44);

        // 2. Undersized buffer returns -5 and fills exact needed size.
        let mut tiny = vec![0u8; needed - 1];
        let mut needed2 = 0usize;
        let rc_small = unsafe {
            catalan_codec_a4_encode(
                coarse,
                fine,
                n_fine,
                u_fine.as_ptr(),
                1e-3,
                64,
                tiny.as_mut_ptr(),
                tiny.len(),
                &mut needed2,
            )
        };
        assert_eq!(rc_small, CATALAN_FFI_ERR_BUFFER_TOO_SMALL);
        assert_eq!(needed2, needed);

        // 3. Full encode + decode (error-bounded).
        let mut buf = vec![0u8; needed];
        let mut written = 0usize;
        assert_eq!(
            unsafe {
                catalan_codec_a4_encode(
                    coarse,
                    fine,
                    n_fine,
                    u_fine.as_ptr(),
                    1e-3,
                    64,
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut written,
                )
            },
            CATALAN_FFI_OK
        );
        assert_eq!(written, needed);

        let mut decoded = vec![0.0_f64; n_fine];
        assert_eq!(
            unsafe {
                catalan_codec_a4_decode(
                    coarse,
                    fine,
                    written,
                    buf.as_ptr(),
                    n_fine,
                    decoded.as_mut_ptr(),
                )
            },
            CATALAN_FFI_OK
        );
        let max_err = u_fine
            .iter()
            .zip(&decoded)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err <= 1e-3);

        // 4. Lossless mode (abs_tol == 0.0).
        let mut ll_needed = 0usize;
        assert_eq!(
            unsafe {
                catalan_codec_a4_encode(
                    coarse,
                    fine,
                    n_fine,
                    u_fine.as_ptr(),
                    0.0,
                    64,
                    ptr::null_mut(),
                    0,
                    &mut ll_needed,
                )
            },
            CATALAN_FFI_ERR_BUFFER_TOO_SMALL
        );
        let mut ll_buf = vec![0u8; ll_needed];
        let mut ll_written = 0usize;
        assert_eq!(
            unsafe {
                catalan_codec_a4_encode(
                    coarse,
                    fine,
                    n_fine,
                    u_fine.as_ptr(),
                    0.0,
                    64,
                    ll_buf.as_mut_ptr(),
                    ll_buf.len(),
                    &mut ll_written,
                )
            },
            CATALAN_FFI_OK
        );
        let mut ll_dec = vec![0.0_f64; n_fine];
        assert_eq!(
            unsafe {
                catalan_codec_a4_decode(
                    coarse,
                    fine,
                    ll_written,
                    ll_buf.as_ptr(),
                    n_fine,
                    ll_dec.as_mut_ptr(),
                )
            },
            CATALAN_FFI_OK
        );
        let ll_err = u_fine
            .iter()
            .zip(&ll_dec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(ll_err < 1e-13);

        // 5. Invalid level bounds (fine > 6 or coarse >= fine) rejected cleanly.
        assert_eq!(
            unsafe {
                catalan_codec_a4_encode(
                    2,
                    2,
                    n_fine,
                    u_fine.as_ptr(),
                    1e-3,
                    64,
                    ptr::null_mut(),
                    0,
                    &mut needed,
                )
            },
            CATALAN_FFI_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                catalan_codec_a4_encode(
                    1,
                    7,
                    n_fine,
                    u_fine.as_ptr(),
                    1e-3,
                    64,
                    ptr::null_mut(),
                    0,
                    &mut needed,
                )
            },
            CATALAN_FFI_ERR_INVALID_ARGUMENT
        );
    }

    #[test]
    fn grid_for_selects_the_root_map() {
        assert!(ptr::eq(grid_for(0).unwrap(), default_a4_grid().unwrap()));
        assert!(ptr::eq(
            grid_for(1).unwrap(),
            default_smooth_a4_grid().unwrap()
        ));
        assert_eq!(
            grid_for(0).unwrap().hex_geometry(),
            Some(HexGeometry::SliceDice)
        );
        assert_eq!(
            grid_for(1).unwrap().hex_geometry(),
            Some(HexGeometry::SmoothCatalan)
        );
        for bad in [2u8, 3, 255] {
            assert_eq!(grid_for(bad).err(), Some(CATALAN_FFI_ERR_INVALID_ARGUMENT));
        }
    }

    #[test]
    fn write_variable_copies_when_capacity_suffices() {
        const SENTINEL: u64 = 0xDEAD_BEEF;
        let items = [7u64, 8, 9];
        for cap in [3usize, 4] {
            let mut out = [SENTINEL; 4];
            let mut len = usize::MAX;
            let rc = unsafe { write_variable(&items, out.as_mut_ptr(), cap, &mut len) };
            assert_eq!(rc, CATALAN_FFI_OK);
            assert_eq!(len, 3);
            assert_eq!(out, [7, 8, 9, SENTINEL]);
        }
        let bytes = b"{\"a\":1}";
        let mut out = [0u8; 16];
        let mut len = 0usize;
        let rc = unsafe { write_variable(bytes, out.as_mut_ptr(), out.len(), &mut len) };
        assert_eq!(rc, CATALAN_FFI_OK);
        assert_eq!(&out[..len], bytes);
    }

    #[test]
    fn write_variable_reports_length_without_writing_when_too_small() {
        const SENTINEL: u64 = 0xDEAD_BEEF;
        let items = [7u64, 8, 9];
        // Null output pointer: size query.
        let mut len = usize::MAX;
        let rc = unsafe { write_variable(&items, ptr::null_mut(), 0, &mut len) };
        assert_eq!(rc, CATALAN_FFI_ERR_BUFFER_TOO_SMALL);
        assert_eq!(len, 3);
        // Null output pointer with a nonzero capacity is still a size query.
        let mut len = usize::MAX;
        let rc = unsafe { write_variable(&items, ptr::null_mut(), 100, &mut len) };
        assert_eq!(rc, CATALAN_FFI_ERR_BUFFER_TOO_SMALL);
        assert_eq!(len, 3);
        // Insufficient capacity: nothing but the length is written.
        for cap in [0usize, 1, 2] {
            let mut out = [SENTINEL; 4];
            let mut len = usize::MAX;
            let rc = unsafe { write_variable(&items, out.as_mut_ptr(), cap, &mut len) };
            assert_eq!(rc, CATALAN_FFI_ERR_BUFFER_TOO_SMALL);
            assert_eq!(len, 3);
            assert_eq!(out, [SENTINEL; 4]);
        }
    }

    #[test]
    fn write_variable_zero_length_results() {
        const SENTINEL: u64 = 0xDEAD_BEEF;
        let items: [u64; 0] = [];
        let mut out = [SENTINEL; 2];
        for cap in [0usize, 2] {
            let mut len = usize::MAX;
            let rc = unsafe { write_variable(&items, out.as_mut_ptr(), cap, &mut len) };
            assert_eq!(rc, CATALAN_FFI_OK);
            assert_eq!(len, 0);
            assert_eq!(out, [SENTINEL; 2]);
        }
        // A null output pointer is always a size query, even for zero items.
        let mut len = usize::MAX;
        let rc = unsafe { write_variable(&items, ptr::null_mut(), 0, &mut len) };
        assert_eq!(rc, CATALAN_FFI_ERR_BUFFER_TOO_SMALL);
        assert_eq!(len, 0);
    }

    #[test]
    fn write_variable_rejects_bad_pointers_without_writing() {
        const SENTINEL: u64 = 0xDEAD_BEEF;
        let items = [7u64, 8, 9];
        // Null length pointer.
        let mut out = [SENTINEL; 4];
        let rc = unsafe { write_variable(&items, out.as_mut_ptr(), 4, ptr::null_mut()) };
        assert_eq!(rc, CATALAN_FFI_ERR_NULL_POINTER);
        assert_eq!(out, [SENTINEL; 4]);
        // Misaligned output buffer.
        let mut raw = [0u8; 64];
        let misaligned = unsafe { raw.as_mut_ptr().add(1) }.cast::<u64>();
        let mut len = usize::MAX;
        let rc = unsafe { write_variable(&items, misaligned, 4, &mut len) };
        assert_eq!(rc, CATALAN_FFI_ERR_INVALID_ARGUMENT);
        assert_eq!(len, usize::MAX);
        assert_eq!(raw, [0u8; 64]);
        // Misaligned length pointer.
        let mut words = [0usize; 3];
        let misaligned_len = unsafe { words.as_mut_ptr().cast::<u8>().add(1) }.cast::<usize>();
        let mut out = [SENTINEL; 4];
        let rc = unsafe { write_variable(&items, out.as_mut_ptr(), 4, misaligned_len) };
        assert_eq!(rc, CATALAN_FFI_ERR_INVALID_ARGUMENT);
        assert_eq!(out, [SENTINEL; 4]);
        assert_eq!(words, [0usize; 3]);
        // Capacity whose byte size overflows.
        let mut out = [SENTINEL; 4];
        let mut len = usize::MAX;
        let rc = unsafe { write_variable(&items, out.as_mut_ptr(), usize::MAX, &mut len) };
        assert_eq!(rc, CATALAN_FFI_ERR_INVALID_ARGUMENT);
        assert_eq!(len, usize::MAX);
        // Length pointer inside the output buffer.
        let mut out = [SENTINEL; 4];
        let base = out.as_mut_ptr();
        let len_inside = unsafe { base.add(3) }.cast::<usize>();
        let rc = unsafe { write_variable(&items, base, 4, len_inside) };
        assert_eq!(rc, CATALAN_FFI_ERR_INVALID_ARGUMENT);
        assert_eq!(out, [SENTINEL; 4]);
        // Output buffer overlapping the items.
        let mut shared = [1u64, 2, 3, 4];
        let mut len = usize::MAX;
        let base = shared.as_mut_ptr();
        let view = unsafe { slice::from_raw_parts(base.cast_const(), 2) };
        let rc = unsafe { write_variable(view, base.wrapping_add(1), 2, &mut len) };
        assert_eq!(rc, CATALAN_FFI_ERR_INVALID_ARGUMENT);
        assert_eq!(len, usize::MAX);
    }
}
