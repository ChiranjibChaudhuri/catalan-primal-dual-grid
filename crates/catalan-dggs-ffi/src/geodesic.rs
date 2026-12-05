//! WGS84 geodesic exports (`catalan_wgs84_inverse_batch`,
//! `catalan_wgs84_direct_batch`).
//!
//! Both take `n` and four input arrays of `n` doubles and write three output
//! arrays of `n` doubles. Angles are degrees, distances metres; see
//! `catalan_dggs::geodesic` for conventions. An invalid element (latitude
//! outside [-90, 90], a non-finite value) returns
//! `CATALAN_FFI_ERR_INVALID_ARGUMENT`; outputs are then unspecified.

use crate::{
    CATALAN_FFI_ERR_INVALID_ARGUMENT, CATALAN_FFI_OK, check_non_overlapping, ffi_guard,
    validate_const_buf, validate_mut_buf,
};
use catalan_dggs::geodesic::Ellipsoid;
use std::slice;

/// Validates the buffers (non-null, aligned, outputs disjoint from every
/// other buffer) and applies `f` element-wise.
///
/// # Safety
/// For `n > 0` every input must point to `n` readable `f64` values and every
/// output to `n` writable `f64` values.
unsafe fn batch(
    n: usize,
    inputs: [*const f64; 4],
    outputs: [*mut f64; 3],
    f: impl Fn([f64; 4]) -> Option<[f64; 3]>,
) -> i32 {
    if n == 0 {
        return CATALAN_FFI_OK;
    }
    let mut ranges = Vec::with_capacity(7);
    for &p in &inputs {
        match validate_const_buf(p, n) {
            Ok(r) => ranges.push(r),
            Err(code) => return code,
        }
    }
    for &p in &outputs {
        match validate_mut_buf(p, n) {
            Ok(r) => ranges.push(r),
            Err(code) => return code,
        }
    }
    if let Err(code) = check_non_overlapping(&ranges) {
        return code;
    }
    // SAFETY: every pointer is non-null, aligned and spans `n` values within
    // `isize::MAX` bytes; the outputs overlap neither each other nor any input.
    let ins = inputs.map(|p| unsafe { slice::from_raw_parts(p, n) });
    let [o0, o1, o2] = outputs.map(|p| unsafe { slice::from_raw_parts_mut(p, n) });
    for i in 0..n {
        let Some([a, b, c]) = f([ins[0][i], ins[1][i], ins[2][i], ins[3][i]]) else {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        };
        (o0[i], o1[i], o2[i]) = (a, b, c);
    }
    CATALAN_FFI_OK
}

/// Batch WGS84 inverse problem: for each `i`, the geodesic distance
/// `s12_out[i]` (metres) and the azimuths `azi1_out[i]`, `azi2_out[i]`
/// (degrees in (-180, 180]) from (`lat1[i]`, `lon1[i]`) to (`lat2[i]`, `lon2[i]`).
///
/// # Safety
/// For `n > 0`, `lat1`, `lon1`, `lat2`, `lon2` must point to `n` readable
/// `f64` values and `s12_out`, `azi1_out`, `azi2_out` to `n` writable `f64`
/// values; the outputs must not overlap each other or any input
/// (`CATALAN_FFI_ERR_INVALID_ARGUMENT` otherwise).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn catalan_wgs84_inverse_batch(
    n: usize,
    lat1: *const f64,
    lon1: *const f64,
    lat2: *const f64,
    lon2: *const f64,
    s12_out: *mut f64,
    azi1_out: *mut f64,
    azi2_out: *mut f64,
) -> i32 {
    ffi_guard(|| {
        // SAFETY: `batch` validates every buffer before reading or writing.
        unsafe {
            batch(
                n,
                [lat1, lon1, lat2, lon2],
                [s12_out, azi1_out, azi2_out],
                |[la1, lo1, la2, lo2]| {
                    let r = Ellipsoid::WGS84.inverse(la1, lo1, la2, lo2).ok()?;
                    Some([r.distance_m, r.azimuth1_deg, r.azimuth2_deg])
                },
            )
        }
    })
}

/// Batch WGS84 direct problem: for each `i`, the end point (`lat2_out[i]`,
/// `lon2_out[i]`) and final azimuth `azi2_out[i]` of the geodesic leaving
/// (`lat1[i]`, `lon1[i]`) at azimuth `azi1[i]` for `s12[i]` metres (negative
/// travels backwards).
///
/// # Safety
/// As for [`catalan_wgs84_inverse_batch`], with inputs `lat1`, `lon1`,
/// `azi1`, `s12` and outputs `lat2_out`, `lon2_out`, `azi2_out`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn catalan_wgs84_direct_batch(
    n: usize,
    lat1: *const f64,
    lon1: *const f64,
    azi1: *const f64,
    s12: *const f64,
    lat2_out: *mut f64,
    lon2_out: *mut f64,
    azi2_out: *mut f64,
) -> i32 {
    ffi_guard(|| {
        // SAFETY: `batch` validates every buffer before reading or writing.
        unsafe {
            batch(
                n,
                [lat1, lon1, azi1, s12],
                [lat2_out, lon2_out, azi2_out],
                |[la1, lo1, az1, s]| {
                    let d = Ellipsoid::WGS84.direct(la1, lo1, az1, s).ok()?;
                    Some([d.latitude_deg, d.longitude_deg, d.azimuth2_deg])
                },
            )
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CATALAN_FFI_ERR_NULL_POINTER;
    use std::ptr;

    #[test]
    fn batches_match_the_core_functions() {
        let lat1 = [51.5, -33.9, 0.0, 89.0];
        let lon1 = [-0.1, 18.4, 0.0, 10.0];
        let lat2 = [-33.9, 35.7, 0.5, -89.5];
        let lon2 = [18.4, 139.7, 179.7, -170.0];
        let (mut s, mut a1, mut a2) = ([0.0; 4], [0.0; 4], [0.0; 4]);
        let rc = unsafe {
            catalan_wgs84_inverse_batch(
                4,
                lat1.as_ptr(),
                lon1.as_ptr(),
                lat2.as_ptr(),
                lon2.as_ptr(),
                s.as_mut_ptr(),
                a1.as_mut_ptr(),
                a2.as_mut_ptr(),
            )
        };
        assert_eq!(rc, CATALAN_FFI_OK);
        let (mut la, mut lo, mut az) = ([0.0; 4], [0.0; 4], [0.0; 4]);
        let rc = unsafe {
            catalan_wgs84_direct_batch(
                4,
                lat1.as_ptr(),
                lon1.as_ptr(),
                a1.as_ptr(),
                s.as_ptr(),
                la.as_mut_ptr(),
                lo.as_mut_ptr(),
                az.as_mut_ptr(),
            )
        };
        assert_eq!(rc, CATALAN_FFI_OK);
        for i in 0..4 {
            let r = Ellipsoid::WGS84
                .inverse(lat1[i], lon1[i], lat2[i], lon2[i])
                .unwrap();
            assert_eq!(
                [s[i], a1[i], a2[i]],
                [r.distance_m, r.azimuth1_deg, r.azimuth2_deg]
            );
            let d = Ellipsoid::WGS84
                .direct(lat1[i], lon1[i], a1[i], s[i])
                .unwrap();
            assert_eq!(
                [la[i], lo[i], az[i]],
                [d.latitude_deg, d.longitude_deg, d.azimuth2_deg]
            );
        }
    }

    #[test]
    fn batches_reject_bad_input_and_buffers() {
        let ok = [10.0, 20.0];
        let bad = [10.0, 91.0];
        let nan = [0.0, f64::NAN];
        let mut out = [[0.0; 2]; 3];
        let [o0, o1, o2] = &mut out;
        let call = |a: &[f64; 2], b: &[f64; 2], o: [*mut f64; 3]| unsafe {
            catalan_wgs84_inverse_batch(
                2,
                a.as_ptr(),
                ok.as_ptr(),
                b.as_ptr(),
                ok.as_ptr(),
                o[0],
                o[1],
                o[2],
            )
        };
        let outs = [o0.as_mut_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr()];
        assert_eq!(call(&ok, &ok, outs), CATALAN_FFI_OK);
        assert_eq!(call(&bad, &ok, outs), CATALAN_FFI_ERR_INVALID_ARGUMENT);
        assert_eq!(call(&ok, &nan, outs), CATALAN_FFI_ERR_INVALID_ARGUMENT);
        // An output aliasing another output.
        assert_eq!(
            call(&ok, &ok, [outs[0], outs[0], outs[2]]),
            CATALAN_FFI_ERR_INVALID_ARGUMENT
        );
        // An output aliasing an input.
        let mut lat = [10.0, 20.0];
        let rc = unsafe {
            catalan_wgs84_direct_batch(
                2,
                lat.as_ptr(),
                ok.as_ptr(),
                ok.as_ptr(),
                ok.as_ptr(),
                lat.as_mut_ptr(),
                outs[1],
                outs[2],
            )
        };
        assert_eq!(rc, CATALAN_FFI_ERR_INVALID_ARGUMENT);
        // Null pointers, a negative-distance direct call, and n = 0.
        assert_eq!(
            call(&ok, &ok, [ptr::null_mut(), outs[1], outs[2]]),
            CATALAN_FFI_ERR_NULL_POINTER
        );
        let inf = [f64::INFINITY, 1.0];
        let rc = unsafe {
            catalan_wgs84_direct_batch(
                2,
                ok.as_ptr(),
                ok.as_ptr(),
                ok.as_ptr(),
                inf.as_ptr(),
                outs[0],
                outs[1],
                outs[2],
            )
        };
        assert_eq!(rc, CATALAN_FFI_ERR_INVALID_ARGUMENT);
        let rc = unsafe {
            catalan_wgs84_inverse_batch(
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        assert_eq!(rc, CATALAN_FFI_OK);
    }
}
