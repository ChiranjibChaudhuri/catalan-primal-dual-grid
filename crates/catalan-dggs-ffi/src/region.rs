//! Region covering exports (`catalan_a4_cover_polygon`, `catalan_a4_trace_path`,
//! `catalan_a4_cover_cap`). Variable-length outputs use `crate::write_variable`;
//! the root map is chosen with `crate::grid_for`.
//!
//! Coordinates are WGS84 longitude and latitude in degrees. Enumerations:
//! `mode` 0 center, 1 intersects, 2 within; `edges` 0 great-circle, 1
//! longitude–latitude; `orientation` 0 smaller side, 1 right-hand (RFC 7946).
//! Ranks are returned as low and high `u64` words in two arrays of capacity
//! `out_cap`; `*out_len` always receives the cell count. A null output array
//! or a short capacity returns `CATALAN_FFI_ERR_BUFFER_TOO_SMALL` and writes
//! nothing else, so callers size the buffers with a first call.

use crate::{
    BufferRange, CATALAN_FFI_ERR_BUFFER_TOO_SMALL, CATALAN_FFI_ERR_INVALID_ARGUMENT,
    CATALAN_FFI_ERR_NATIVE, CATALAN_FFI_ERR_NULL_POINTER, CATALAN_FFI_OK, check_non_overlapping,
    ffi_guard, grid_for, validate_const_buf, validate_mut_buf, write_variable,
};
use catalan_dggs::{
    geographic::Crs,
    native::{
        NativeError, NativeGrid, Zone,
        region::{CoverMode, EdgeKind, RingOrientation, SphericalRegion, path_from_crs},
    },
};
use std::slice;

fn mode_of(mode: u8) -> Result<CoverMode, i32> {
    match mode {
        0 => Ok(CoverMode::Center),
        1 => Ok(CoverMode::Intersects),
        2 => Ok(CoverMode::Within),
        _ => Err(CATALAN_FFI_ERR_INVALID_ARGUMENT),
    }
}

fn edges_of(edges: u8) -> Result<EdgeKind, i32> {
    match edges {
        0 => Ok(EdgeKind::GreatCircle),
        1 => Ok(EdgeKind::LonLat),
        _ => Err(CATALAN_FFI_ERR_INVALID_ARGUMENT),
    }
}

fn orientation_of(orientation: u8) -> Result<RingOrientation, i32> {
    match orientation {
        0 => Ok(RingOrientation::SmallerSide),
        1 => Ok(RingOrientation::RightHand),
        _ => Err(CATALAN_FFI_ERR_INVALID_ARGUMENT),
    }
}

/// Bad arguments are `INVALID_ARGUMENT`; budgets and grid failures `NATIVE`.
fn status(error: NativeError) -> i32 {
    match error {
        NativeError::Parameter(_) | NativeError::Geographic(_) => CATALAN_FFI_ERR_INVALID_ARGUMENT,
        _ => CATALAN_FFI_ERR_NATIVE,
    }
}

/// Reads `n` longitude/latitude pairs, recording their buffer ranges.
///
/// # Safety
/// For `n > 0`, `lon` and `lat` must point to `n` readable `f64` values.
unsafe fn read_lonlat(
    n: usize,
    lon: *const f64,
    lat: *const f64,
    ranges: &mut Vec<BufferRange>,
) -> Result<Vec<[f64; 2]>, i32> {
    if n == 0 {
        return Ok(Vec::new());
    }
    ranges.push(validate_const_buf(lon, n)?);
    ranges.push(validate_const_buf(lat, n)?);
    // SAFETY: both pointers are validated non-null, aligned and in range for
    // `n` values by the caller's contract.
    let (lon, lat) = unsafe { (slice::from_raw_parts(lon, n), slice::from_raw_parts(lat, n)) };
    Ok(lon.iter().zip(lat).map(|(&x, &y)| [x, y]).collect())
}

/// Writes the ranks of `zones` in the variable-length convention.
///
/// # Safety
/// `out_len` must be null or point to a writable `usize`; non-null `lo` and
/// `hi` must point to `out_cap` writable `u64` values each.
unsafe fn write_ranks(
    grid: &NativeGrid,
    zones: &[Zone],
    lo: *mut u64,
    hi: *mut u64,
    out_cap: usize,
    out_len: *mut usize,
    inputs: &[BufferRange],
) -> i32 {
    let mut ranks_lo = Vec::with_capacity(zones.len());
    let mut ranks_hi = Vec::with_capacity(zones.len());
    for &z in zones {
        let Ok(rank) = grid.zone_rank(z) else {
            return CATALAN_FFI_ERR_NATIVE;
        };
        ranks_lo.push(rank as u64);
        ranks_hi.push((rank >> 64) as u64);
    }
    if out_len.is_null() {
        return CATALAN_FFI_ERR_NULL_POINTER;
    }
    if lo.is_null() || hi.is_null() || out_cap < zones.len() {
        // SAFETY: a size query; `write_variable` validates `out_len`.
        let rc = unsafe { write_variable(&ranks_lo, std::ptr::null_mut(), 0, out_len) };
        return if rc == CATALAN_FFI_ERR_BUFFER_TOO_SMALL || rc == CATALAN_FFI_OK {
            CATALAN_FFI_ERR_BUFFER_TOO_SMALL
        } else {
            rc
        };
    }
    let checked = (|| {
        let mut ranges = inputs.to_vec();
        ranges.push(validate_mut_buf(lo, out_cap)?);
        ranges.push(validate_mut_buf(hi, out_cap)?);
        ranges.push(validate_mut_buf(out_len, 1)?);
        check_non_overlapping(&ranges)
    })();
    if let Err(code) = checked {
        return code;
    }
    // SAFETY: `lo`, `hi` and `out_len` are validated, writable by contract and
    // pairwise disjoint; both arrays hold at least `zones.len()` values.
    unsafe {
        let rc = write_variable(&ranks_lo, lo, out_cap, out_len);
        if rc != CATALAN_FFI_OK {
            return rc;
        }
        write_variable(&ranks_hi, hi, out_cap, out_len)
    }
}

/// Cells of a polygon with holes: `ring_count` rings (the first is the
/// exterior) of `ring_sizes[i]` vertices, read consecutively from `lon` and
/// `lat`. A repeated closing vertex is accepted.
///
/// # Safety
/// `ring_sizes` must point to `ring_count` readable `usize` values; `lon`
/// and `lat` to their sum of readable `f64` values; `out_len` to a writable
/// `usize`; non-null `ranks_lo_out` and `ranks_hi_out` to `out_cap` writable
/// `u64` values each, disjoint from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_a4_cover_polygon(
    level: u8,
    geometry: u8,
    ring_count: usize,
    ring_sizes: *const usize,
    lon: *const f64,
    lat: *const f64,
    mode: u8,
    edges: u8,
    orientation: u8,
    ranks_lo_out: *mut u64,
    ranks_hi_out: *mut u64,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let run = || -> Result<i32, i32> {
            let grid = grid_for(geometry)?;
            let (mode, edges, orientation) = (
                mode_of(mode)?,
                edges_of(edges)?,
                orientation_of(orientation)?,
            );
            if ring_count == 0 {
                return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
            }
            let mut ranges = vec![validate_const_buf(ring_sizes, ring_count)?];
            // SAFETY: validated non-null, aligned and in range above.
            let sizes = unsafe { slice::from_raw_parts(ring_sizes, ring_count) };
            let total = sizes
                .iter()
                .try_fold(0usize, |sum, &n| sum.checked_add(n))
                .ok_or(CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
            // SAFETY: the caller provides `total` coordinates.
            let points = unsafe { read_lonlat(total, lon, lat, &mut ranges)? };
            let mut rings = Vec::with_capacity(ring_count);
            let mut start = 0;
            for &n in sizes {
                rings.push(points[start..start + n].to_vec());
                start += n;
            }
            let region = SphericalRegion::from_crs(
                grid.surface(),
                Crs::Crs84,
                &rings[0],
                &rings[1..],
                edges,
                orientation,
                grid.limits().max_visits,
            )
            .map_err(status)?;
            let zones = grid.cover_region(level, &region, mode).map_err(status)?;
            // SAFETY: forwarded caller contract for the outputs.
            Ok(unsafe {
                write_ranks(
                    grid,
                    &zones,
                    ranks_lo_out,
                    ranks_hi_out,
                    out_cap,
                    out_len,
                    &ranges,
                )
            })
        };
        run().unwrap_or_else(|code| code)
    })
}

/// Cells along the path through `n` points, in path order without
/// consecutive duplicates.
///
/// # Safety
/// `lon` and `lat` must point to `n` readable `f64` values; outputs as for
/// `catalan_a4_cover_polygon`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_a4_trace_path(
    level: u8,
    geometry: u8,
    n: usize,
    lon: *const f64,
    lat: *const f64,
    edges: u8,
    ranks_lo_out: *mut u64,
    ranks_hi_out: *mut u64,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let run = || -> Result<i32, i32> {
            let grid = grid_for(geometry)?;
            let edges = edges_of(edges)?;
            if n == 0 {
                return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
            }
            let mut ranges = Vec::new();
            // SAFETY: the caller provides `n` coordinates.
            let points = unsafe { read_lonlat(n, lon, lat, &mut ranges)? };
            let path = path_from_crs(
                grid.surface(),
                Crs::Crs84,
                &points,
                edges,
                grid.limits().max_visits,
            )
            .map_err(status)?;
            let zones = grid.trace_path(level, &path).map_err(status)?;
            // SAFETY: forwarded caller contract for the outputs.
            Ok(unsafe {
                write_ranks(
                    grid,
                    &zones,
                    ranks_lo_out,
                    ranks_hi_out,
                    out_cap,
                    out_len,
                    &ranges,
                )
            })
        };
        run().unwrap_or_else(|code| code)
    })
}

/// Cells of the disk of geodesic radius `radius_m` (on the authalic sphere)
/// around `(lon, lat)`.
///
/// # Safety
/// Outputs as for `catalan_a4_cover_polygon`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_a4_cover_cap(
    level: u8,
    geometry: u8,
    lon: f64,
    lat: f64,
    radius_m: f64,
    mode: u8,
    ranks_lo_out: *mut u64,
    ranks_hi_out: *mut u64,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let run = || -> Result<i32, i32> {
            let grid = grid_for(geometry)?;
            let mode = mode_of(mode)?;
            let center = grid
                .surface()
                .from_crs(Crs::Crs84, [lon, lat])
                .map_err(|_| CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
            let zones = grid
                .cover_cap(level, center, radius_m, mode)
                .map_err(status)?;
            // SAFETY: forwarded caller contract for the outputs.
            Ok(unsafe {
                write_ranks(
                    grid,
                    &zones,
                    ranks_lo_out,
                    ranks_hi_out,
                    out_cap,
                    out_len,
                    &[],
                )
            })
        };
        run().unwrap_or_else(|code| code)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn cover_cap_sizes_then_fills_and_matches_the_library() {
        let grid = grid_for(0).unwrap();
        let center = grid.surface().from_crs(Crs::Crs84, [10.0, 45.0]).unwrap();
        let expected = grid
            .cover_cap(4, center, 300_000.0, CoverMode::Intersects)
            .unwrap();
        let mut len = 0usize;
        let rc = unsafe {
            catalan_a4_cover_cap(
                4,
                0,
                10.0,
                45.0,
                300_000.0,
                1,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut len,
            )
        };
        assert_eq!(rc, CATALAN_FFI_ERR_BUFFER_TOO_SMALL);
        assert_eq!(len, expected.len());
        let mut lo = vec![0u64; len];
        let mut hi = vec![7u64; len];
        // A short buffer writes nothing but the length.
        let rc = unsafe {
            catalan_a4_cover_cap(
                4,
                0,
                10.0,
                45.0,
                300_000.0,
                1,
                lo.as_mut_ptr(),
                hi.as_mut_ptr(),
                len - 1,
                &mut len,
            )
        };
        assert_eq!(rc, CATALAN_FFI_ERR_BUFFER_TOO_SMALL);
        assert!(lo.iter().all(|&r| r == 0) && hi.iter().all(|&r| r == 7));
        let rc = unsafe {
            catalan_a4_cover_cap(
                4,
                0,
                10.0,
                45.0,
                300_000.0,
                1,
                lo.as_mut_ptr(),
                hi.as_mut_ptr(),
                len,
                &mut len,
            )
        };
        assert_eq!(rc, CATALAN_FFI_OK);
        let ranks: Vec<u64> = expected
            .iter()
            .map(|&z| grid.zone_rank(z).unwrap() as u64)
            .collect();
        assert_eq!(lo, ranks);
        assert!(hi.iter().all(|&h| h == 0));
    }

    #[test]
    fn region_exports_reject_bad_arguments() {
        let mut len = 0usize;
        let sizes = [4usize];
        let lon = [0.0, 10.0, 10.0, 0.0];
        let lat = [0.0, 0.0, 10.0, 10.0];
        let polygon = |geometry, mode, edges, orientation, out_len: *mut usize| unsafe {
            catalan_a4_cover_polygon(
                3,
                geometry,
                1,
                sizes.as_ptr(),
                lon.as_ptr(),
                lat.as_ptr(),
                mode,
                edges,
                orientation,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                out_len,
            )
        };
        assert_eq!(
            polygon(0, 0, 0, 0, &mut len),
            CATALAN_FFI_ERR_BUFFER_TOO_SMALL
        );
        assert!(len > 0);
        for (g, m, e, o) in [(2, 0, 0, 0), (0, 3, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2)] {
            assert_eq!(
                polygon(g, m, e, o, &mut len),
                CATALAN_FFI_ERR_INVALID_ARGUMENT
            );
        }
        assert_eq!(
            polygon(0, 0, 0, 0, ptr::null_mut()),
            CATALAN_FFI_ERR_NULL_POINTER
        );
        let rc = unsafe {
            catalan_a4_cover_polygon(
                3,
                0,
                1,
                ptr::null(),
                lon.as_ptr(),
                lat.as_ptr(),
                0,
                0,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut len,
            )
        };
        assert_eq!(rc, CATALAN_FFI_ERR_NULL_POINTER);
        let rc = unsafe {
            catalan_a4_trace_path(
                3,
                0,
                2,
                lon.as_ptr(),
                ptr::null(),
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut len,
            )
        };
        assert_eq!(rc, CATALAN_FFI_ERR_NULL_POINTER);
        let rc = unsafe {
            catalan_a4_cover_cap(
                3,
                0,
                0.0,
                0.0,
                -1.0,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut len,
            )
        };
        assert_eq!(rc, CATALAN_FFI_ERR_INVALID_ARGUMENT);
        let rc = unsafe {
            catalan_a4_cover_cap(
                31,
                0,
                0.0,
                0.0,
                1.0,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut len,
            )
        };
        assert_eq!(rc, CATALAN_FFI_ERR_INVALID_ARGUMENT);
    }
}
