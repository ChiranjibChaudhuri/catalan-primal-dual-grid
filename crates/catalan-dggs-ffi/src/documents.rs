//! JSON document exports (`catalan_dec_complex_json`, `catalan_amr_mesh_json`,
//! `catalan_swath_cover_json`), returned as UTF-8 bytes through
//! `crate::write_variable`, and the geodetic-row variant of the cached
//! latitude-longitude remapper (`catalan_remapper_create_geodetic_latlon_to_a4`).
//!
//! The documents are the ones the `mbd` commands `dec-complex`, `amr-mesh` and
//! `swath` print, in compact form. A caller sizes the output with a first call
//! (null `out`, which answers `CATALAN_FFI_ERR_BUFFER_TOO_SMALL` with the size
//! in `*out_len`) and fills it with a second call with the same arguments; the
//! document built by the first call is kept for the second on the same thread,
//! so it is built once.

use crate::{
    CATALAN_FFI_ERR_INVALID_ARGUMENT, CATALAN_FFI_ERR_NATIVE, CATALAN_FFI_ERR_NULL_POINTER,
    CATALAN_FFI_OK, FfiRemapper, MAX_REMAP_CELLS, MAX_REMAP_TARGET_LEVEL, REMAPPER_HANDLE_MAGIC,
    default_a4_grid, default_a4_hex, ffi_guard, grid_for, validate_const_buf, validate_mut_buf,
    write_variable,
};
use catalan_dggs::{
    amr::{AmrLimits, AmrRefinement},
    analytic_base::pentakis_seed,
    dec::DecMesh,
    hex_a3::{Aperture, HexA3, HexGeometry},
    orbital::{KeplerianOrbit, OrbitalError, SwathCoverOptions, cover_swath_4d},
    remap::{ConservativeRemapper, SphericalCellMesh},
    spatiotemporal::{SpacetimeConfig, SpacetimeCurve, SpacetimeRegime},
};
use std::{cell::RefCell, ffi::c_void, slice, sync::OnceLock};

/// Sites (DEC) or cells (AMR) allowed in one exported document.
const MAX_DOCUMENT_SITES: usize = 200_000;
/// Refinement caps accepted by `catalan_amr_mesh_json`.
const MAX_AMR_CAPS: usize = 1024;
/// Upper bounds on the swath cover budgets a caller may request.
const MAX_SWATH_CELLS_PER_STEP: usize = 1_000_000;
const MAX_SWATH_INTERVALS: usize = 2_000_000;

/// The aperture-4 hex grid behind `grid_for(geometry)`.
fn hex_for(geometry: u8) -> Result<&'static HexA3, i32> {
    match geometry {
        0 => default_a4_hex(),
        1 => {
            static HEX: OnceLock<Result<HexA3, String>> = OnceLock::new();
            HEX.get_or_init(|| {
                let base = pentakis_seed().map_err(|e| e.to_string())?;
                HexA3::with_aperture(base, Aperture::Four)
                    .and_then(|h| h.with_geometry(HexGeometry::SmoothCatalan))
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|_| CATALAN_FFI_ERR_NATIVE)
        }
        _ => Err(CATALAN_FFI_ERR_INVALID_ARGUMENT),
    }
}

thread_local! {
    /// The last document built on this thread and the arguments it was built
    /// for; cleared once the document has been written out.
    static LAST_DOCUMENT: RefCell<Option<(Vec<u8>, Vec<u8>)>> = const { RefCell::new(None) };
}

/// Checks the output pointers, builds (or reuses) the document for `key`, and
/// writes it in the `write_variable` convention.
///
/// # Safety
/// As for [`write_variable`].
unsafe fn emit(
    key: Vec<u8>,
    out: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
    build: impl FnOnce() -> Result<String, i32>,
) -> i32 {
    // Reject bad output pointers before any work.
    if out_len.is_null() {
        return CATALAN_FFI_ERR_NULL_POINTER;
    }
    if let Err(code) = validate_mut_buf(out_len, 1) {
        return code;
    }
    if !out.is_null()
        && let Err(code) = validate_mut_buf(out, out_cap)
    {
        return code;
    }
    let cached = LAST_DOCUMENT.with(|cell| {
        cell.borrow_mut()
            .take()
            .filter(|(k, _)| *k == key)
            .map(|(_, bytes)| bytes)
    });
    let bytes = match cached {
        Some(bytes) => bytes,
        None => match build() {
            Ok(text) => text.into_bytes(),
            Err(code) => return code,
        },
    };
    // SAFETY: forwarded from the caller.
    let code = unsafe { write_variable(&bytes, out, out_cap, out_len) };
    if code != CATALAN_FFI_OK {
        LAST_DOCUMENT.with(|cell| *cell.borrow_mut() = Some((key, bytes)));
    }
    code
}

/// Byte key of a call's arguments, for reusing the document between the
/// sizing call and the filling call.
#[derive(Default)]
struct Key(Vec<u8>);

impl Key {
    fn tag(mut self, name: &str) -> Self {
        self.0.extend_from_slice(name.as_bytes());
        self.0.push(0);
        self
    }
    fn bytes(mut self, values: &[u8]) -> Self {
        self.0.extend_from_slice(&values.len().to_le_bytes());
        self.0.extend_from_slice(values);
        self
    }
    fn floats(mut self, values: &[f64]) -> Self {
        self.0.extend_from_slice(&values.len().to_le_bytes());
        for v in values {
            self.0.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        self
    }
}

/// `catalan-dec-complex-v1` document of level `level` of the default
/// aperture-4 grid (`geometry`: 0 SliceDice, 1 SmoothCatalan), as written by
/// `mbd dec-complex`.
///
/// The output is UTF-8 JSON bytes with no trailing NUL. Variable-length
/// convention of `catalan_codec_a4_encode`: the byte count is always written
/// to `*out_len`; a null `out` or an `out_cap` below it returns
/// `CATALAN_FFI_ERR_BUFFER_TOO_SMALL` and writes nothing else. Levels with
/// more than 200,000 sites (above level 6) return
/// `CATALAN_FFI_ERR_INVALID_ARGUMENT`.
///
/// # Safety
/// `out_len` must point to a writable `usize`; a non-null `out` must point to
/// `out_cap` writable bytes not overlapping `out_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_dec_complex_json(
    geometry: u8,
    level: u8,
    out: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let key = Key::default().tag("dec").bytes(&[geometry, level]).0;
        // SAFETY: forwarded from the caller.
        unsafe {
            emit(key, out, out_cap, out_len, || {
                let grid = grid_for(geometry)?;
                let hex = hex_for(geometry)?;
                let sites = grid
                    .count_zones(level)
                    .map_err(|_| CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
                if sites > MAX_DOCUMENT_SITES as u128 {
                    return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
                }
                let mesh = DecMesh::from_hex_a3(hex, level, MAX_DOCUMENT_SITES)
                    .map_err(|_| CATALAN_FFI_ERR_NATIVE)?;
                let doc = mesh
                    .to_json_document(grid.surface().radius())
                    .map_err(|_| CATALAN_FFI_ERR_NATIVE)?;
                Ok(doc.to_string())
            })
        }
    })
}

/// `catalan-amr-finite-volume-v1` document of the default aperture-4 grid
/// (`geometry`: 0 SliceDice, 1 SmoothCatalan) refined from `coarse_level`
/// towards `fine_level` inside `n_caps` spherical caps, as written by
/// `mbd amr-mesh`.
///
/// Cap `i` is centred at geodetic `cap_lat_deg[i]`, `cap_lon_deg[i]` with
/// radius `cap_radius_m[i]` metres on the WGS84 authalic sphere and refines to
/// `cap_level[i]` (in `coarse_level..=fine_level`). With `n_caps == 0` the
/// cap pointers may be null. At most 1,024 caps; the mesh may hold at most
/// 200,000 cells, else `CATALAN_FFI_ERR_NATIVE` (resource budget).
///
/// The output is UTF-8 JSON bytes with no trailing NUL, in the
/// variable-length convention of [`catalan_dec_complex_json`].
///
/// # Safety
/// For `n_caps > 0` the four cap pointers must point to `n_caps` readable
/// values; `out_len` and `out` as for [`catalan_dec_complex_json`].
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn catalan_amr_mesh_json(
    geometry: u8,
    coarse_level: u8,
    fine_level: u8,
    n_caps: usize,
    cap_lat_deg: *const f64,
    cap_lon_deg: *const f64,
    cap_radius_m: *const f64,
    cap_level: *const u8,
    out: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if n_caps > MAX_AMR_CAPS {
            return CATALAN_FFI_ERR_INVALID_ARGUMENT;
        }
        let (lat, lon, radius, levels): (&[f64], &[f64], &[f64], &[u8]) = if n_caps == 0 {
            (&[], &[], &[], &[])
        } else {
            for check in [
                validate_const_buf(cap_lat_deg, n_caps),
                validate_const_buf(cap_lon_deg, n_caps),
                validate_const_buf(cap_radius_m, n_caps),
            ] {
                if let Err(code) = check {
                    return code;
                }
            }
            if let Err(code) = validate_const_buf(cap_level, n_caps) {
                return code;
            }
            // SAFETY: validated non-null, aligned and in range; read only.
            unsafe {
                (
                    slice::from_raw_parts(cap_lat_deg, n_caps),
                    slice::from_raw_parts(cap_lon_deg, n_caps),
                    slice::from_raw_parts(cap_radius_m, n_caps),
                    slice::from_raw_parts(cap_level, n_caps),
                )
            }
        };
        let key = Key::default()
            .tag("amr")
            .bytes(&[geometry, coarse_level, fine_level])
            .floats(lat)
            .floats(lon)
            .floats(radius)
            .bytes(levels)
            .0;
        // SAFETY: forwarded from the caller.
        unsafe {
            emit(key, out, out_cap, out_len, || {
                let grid = grid_for(geometry)?;
                let hex = hex_for(geometry)?;
                let coarse_cells = grid
                    .count_zones(coarse_level)
                    .map_err(|_| CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
                if coarse_cells > MAX_DOCUMENT_SITES as u128 {
                    return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
                }
                let surface = grid.surface();
                let mut refinement = AmrRefinement::new(coarse_level, fine_level)
                    .map_err(|_| CATALAN_FFI_ERR_INVALID_ARGUMENT)?
                    .with_limits(AmrLimits {
                        max_faces: 2 * MAX_DOCUMENT_SITES,
                        max_sites: MAX_DOCUMENT_SITES,
                        ..AmrLimits::default()
                    });
                for i in 0..lat.len() {
                    if !radius[i].is_finite() || radius[i] < 0.0 {
                        return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
                    }
                    let center = surface
                        .direction(lat[i], lon[i])
                        .map_err(|_| CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
                    refinement = refinement
                        .with_cap(center, radius[i] / surface.radius(), levels[i])
                        .map_err(|_| CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
                }
                let mesh = refinement.build(hex).map_err(|_| CATALAN_FFI_ERR_NATIVE)?;
                let doc = mesh
                    .to_json_document(surface.radius())
                    .map_err(|_| CATALAN_FFI_ERR_NATIVE)?;
                Ok(doc.to_string())
            })
        }
    })
}

/// A finite `f64` in JSON (Rust's shortest round-trip form).
fn json_f64(v: f64) -> String {
    format!("{v:?}")
}

fn regime_name(regime: SpacetimeRegime) -> &'static str {
    match regime {
        SpacetimeRegime::Hyperbolic2D1D => "hyperbolic-2d",
        SpacetimeRegime::Diffusive2D1D => "diffusive-2d",
        SpacetimeRegime::Hyperbolic3D1D => "hyperbolic-3d",
        SpacetimeRegime::Diffusive3D1D => "diffusive-3d",
    }
}

/// `catalan-swath-cover-v1` document: the space-time key intervals swept by
/// the nadir swath of one Keplerian orbit over `[t_start_s, t_end_s]` at
/// `level` of the default aperture-4 grid (`geometry`: 0 SliceDice,
/// 1 SmoothCatalan), as printed by `mbd swath`.
///
/// - Keys use `regime` (0 hyperbolic-2d, 1 diffusive-2d, 2 hyperbolic-3d,
///   3 diffusive-3d), `curve` (0 Morton, 1 Hilbert), `gamma` and `z_onset`.
/// - Elements: semi-major axis in metres, eccentricity, angles in degrees,
///   `epoch_s` in seconds, sensor nadir half-angle `half_swath_deg`.
///   Earth rotation is measured from `t = 0` for every orbit, whatever its
///   epoch.
/// - `max_cells_per_step` (1 to 1,000,000) and `max_intervals` (1 to
///   2,000,000) bound the cover; exceeding them returns
///   `CATALAN_FFI_ERR_NATIVE`. Invalid elements or times return
///   `CATALAN_FFI_ERR_INVALID_ARGUMENT`.
///
/// Intervals are `[start, end]` pairs of keys written as `0x` and 32 hex
/// digits. The output is UTF-8 JSON bytes with no trailing NUL, in the
/// variable-length convention of [`catalan_dec_complex_json`].
///
/// # Safety
/// `out_len` and `out` as for [`catalan_dec_complex_json`].
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn catalan_swath_cover_json(
    geometry: u8,
    level: u8,
    regime: u8,
    curve: u8,
    gamma: i8,
    z_onset: u8,
    semi_major_axis_m: f64,
    eccentricity: f64,
    inclination_deg: f64,
    raan_deg: f64,
    arg_perigee_deg: f64,
    mean_anomaly_deg: f64,
    epoch_s: f64,
    half_swath_deg: f64,
    t_start_s: f64,
    t_end_s: f64,
    max_cells_per_step: usize,
    max_intervals: usize,
    out: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let elements = [
            semi_major_axis_m,
            eccentricity,
            inclination_deg,
            raan_deg,
            arg_perigee_deg,
            mean_anomaly_deg,
            epoch_s,
            half_swath_deg,
            t_start_s,
            t_end_s,
        ];
        let key = Key::default()
            .tag("swath")
            .bytes(&[geometry, level, regime, curve, gamma as u8, z_onset])
            .floats(&elements)
            .floats(&[max_cells_per_step as f64, max_intervals as f64])
            .0;
        // SAFETY: forwarded from the caller.
        unsafe {
            emit(key, out, out_cap, out_len, || {
                fn invalid<E>(_: E) -> i32 {
                    CATALAN_FFI_ERR_INVALID_ARGUMENT
                }
                if !(1..=MAX_SWATH_CELLS_PER_STEP).contains(&max_cells_per_step)
                    || !(1..=MAX_SWATH_INTERVALS).contains(&max_intervals)
                    || elements.iter().any(|v| !v.is_finite())
                {
                    return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
                }
                grid_for(geometry)?;
                let hex = hex_for(geometry)?;
                let cfg = SpacetimeConfig::new(
                    SpacetimeRegime::from_u8(regime).map_err(invalid)?,
                    SpacetimeCurve::from_u8(curve).map_err(invalid)?,
                    gamma,
                    z_onset,
                )
                .map_err(invalid)?;
                let orbit = KeplerianOrbit::new(
                    semi_major_axis_m,
                    eccentricity,
                    inclination_deg.to_radians(),
                    raan_deg.to_radians(),
                    arg_perigee_deg.to_radians(),
                    mean_anomaly_deg.to_radians(),
                    epoch_s,
                    half_swath_deg.to_radians(),
                )
                .map_err(invalid)?;
                let opts = SwathCoverOptions {
                    level,
                    max_cells_per_step,
                    max_intervals,
                    coalesce_gap: 0,
                };
                let intervals = cover_swath_4d(hex, cfg, &orbit, t_start_s, t_end_s, opts)
                    .map_err(|e| match e {
                        OrbitalError::InvalidParameter(_)
                        | OrbitalError::InvalidOrbit(_)
                        | OrbitalError::Spacetime(_) => CATALAN_FFI_ERR_INVALID_ARGUMENT,
                        _ => CATALAN_FFI_ERR_NATIVE,
                    })?;
                let mut text = format!(
                    "{{\"schema\":\"catalan-swath-cover-v1\",\"level\":{level},\
                     \"configuration\":{{\"regime\":\"{}\",\"curve\":\"{}\",\"gamma\":{},\"zOnset\":{}}},\
                     \"timeStepSeconds\":{},\"tStartSeconds\":{},\"tEndSeconds\":{},\
                     \"earthRotation\":\"measured from t = 0\",\"count\":{},\"intervals\":[",
                    regime_name(cfg.regime),
                    match cfg.curve {
                        SpacetimeCurve::Hilbert => "hilbert",
                        SpacetimeCurve::Morton => "morton",
                    },
                    cfg.gamma,
                    cfg.z_onset,
                    json_f64(cfg.dt_seconds(level)),
                    json_f64(t_start_s),
                    json_f64(t_end_s),
                    intervals.len(),
                );
                for (i, iv) in intervals.iter().enumerate() {
                    if i > 0 {
                        text.push(',');
                    }
                    text.push_str(&format!(
                        "[\"0x{:032x}\",\"0x{:032x}\"]",
                        iv.start.raw(),
                        iv.end.raw()
                    ));
                }
                text.push_str("]}");
                Ok(text)
            })
        }
    })
}

/// Create a reusable opaque `ConservativeRemapper` handle mapping a regular
/// `(n_lat, n_lon)` latitude-longitude grid whose rows are equal steps of
/// **geodetic** latitude (`SphericalCellMesh::regular_lon_lat_geodetic`) to
/// the Catalan A4 SliceDice grid at `target_level`.
///
/// This is the geodetic counterpart of `catalan_remapper_create_latlon_to_a4`
/// (whose rows are equal steps of authalic latitude), with the same limits,
/// cell order (`j * n_lon + i`, south to north, west to east from -180
/// degrees) and status codes. A field on a regular geodetic grid (for example
/// ERA5) lands where `catalan_a4_lonlat_to_zones` puts the same latitudes.
/// The handle works with `catalan_remapper_apply`,
/// `catalan_remapper_apply_adjoint` and must be freed with
/// `catalan_remapper_destroy`.
///
/// # Safety
/// `handle_out` must be a valid, aligned, writable pointer to a `*mut c_void`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catalan_remapper_create_geodetic_latlon_to_a4(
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
        let remapper = match build_geodetic_remapper(n_lon, n_lat, target_level) {
            Ok(r) => r,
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

/// `build_latlon_to_a4_remapper` with geodetic rows: same limits and errors.
fn build_geodetic_remapper(
    n_lon: usize,
    n_lat: usize,
    target_level: u8,
) -> Result<ConservativeRemapper, i32> {
    if n_lon < 3 || n_lat < 2 || target_level > MAX_REMAP_TARGET_LEVEL {
        return Err(CATALAN_FFI_ERR_INVALID_ARGUMENT);
    }
    let src_len = n_lon
        .checked_mul(n_lat)
        .filter(|&n| n > 0 && n <= MAX_REMAP_CELLS)
        .ok_or(CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
    let grid = default_a4_grid()?;
    let dst_len = grid
        .count_zones(target_level)
        .ok()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0 && n <= MAX_REMAP_CELLS)
        .ok_or(CATALAN_FFI_ERR_INVALID_ARGUMENT)?;
    let source = SphericalCellMesh::regular_lon_lat_geodetic(n_lon, n_lat)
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
    ConservativeRemapper::build(&source, &target, max_pairs).map_err(|_| CATALAN_FFI_ERR_NATIVE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CATALAN_FFI_ERR_BUFFER_TOO_SMALL, catalan_remapper_apply, catalan_remapper_destroy,
    };

    /// Size query then fill, as a caller does.
    fn fetch(call: impl Fn(*mut u8, usize, *mut usize) -> i32) -> Result<String, i32> {
        let mut len = 0usize;
        let rc = call(std::ptr::null_mut(), 0, &mut len);
        if rc != CATALAN_FFI_ERR_BUFFER_TOO_SMALL {
            return Err(rc);
        }
        let mut buf = vec![0u8; len];
        let rc = call(buf.as_mut_ptr(), buf.len(), &mut len);
        if rc != CATALAN_FFI_OK {
            return Err(rc);
        }
        assert_eq!(len, buf.len());
        Ok(String::from_utf8(buf).unwrap())
    }

    #[test]
    fn dec_document_matches_the_library_and_rejects_bad_arguments() {
        for geometry in [0u8, 1] {
            let text =
                fetch(|o, c, l| unsafe { catalan_dec_complex_json(geometry, 1, o, c, l) }).unwrap();
            let expected = DecMesh::from_hex_a3(hex_for(geometry).unwrap(), 1, 1000)
                .unwrap()
                .to_json_document(grid_for(geometry).unwrap().surface().radius())
                .unwrap()
                .to_string();
            assert_eq!(text, expected);
            assert!(text.starts_with("{\"") && !text.ends_with('\0'));
        }
        let mut len = 0usize;
        assert_eq!(
            unsafe { catalan_dec_complex_json(2, 1, std::ptr::null_mut(), 0, &mut len) },
            CATALAN_FFI_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { catalan_dec_complex_json(0, 7, std::ptr::null_mut(), 0, &mut len) },
            CATALAN_FFI_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe {
                catalan_dec_complex_json(0, 1, std::ptr::null_mut(), 0, std::ptr::null_mut())
            },
            CATALAN_FFI_ERR_NULL_POINTER
        );
        // A short buffer gets the size and nothing else.
        let mut small = [7u8; 4];
        let rc = unsafe { catalan_dec_complex_json(0, 0, small.as_mut_ptr(), 4, &mut len) };
        assert_eq!(rc, CATALAN_FFI_ERR_BUFFER_TOO_SMALL);
        assert!(len > 4);
        assert_eq!(small, [7u8; 4]);
    }

    #[test]
    fn amr_and_swath_documents_build_and_validate_arguments() {
        let (lat, lon, radius, level) = ([45.0f64], [10.0f64], [800_000.0f64], [3u8]);
        let call = |n: usize, lv: &[u8]| {
            let lv = lv.to_vec();
            move |o, c, l| unsafe {
                catalan_amr_mesh_json(
                    0,
                    1,
                    3,
                    n,
                    lat.as_ptr(),
                    lon.as_ptr(),
                    radius.as_ptr(),
                    lv.as_ptr(),
                    o,
                    c,
                    l,
                )
            }
        };
        let text = fetch(call(1, &level)).unwrap();
        assert!(text.contains("\"schema\":\"catalan-amr-finite-volume-v1\""));
        let uniform = fetch(call(0, &level)).unwrap();
        assert_ne!(text, uniform);
        assert_eq!(fetch(call(1, &[4])), Err(CATALAN_FFI_ERR_INVALID_ARGUMENT));

        let swath = |sma: f64| {
            move |o, c, l| unsafe {
                catalan_swath_cover_json(
                    0, 4, 0, 1, 13, 0, sma, 0.0, 90.0, 30.0, 0.0, 10.0, 0.0, 30.0, 2000.0, 4000.0,
                    4096, 65536, o, c, l,
                )
            }
        };
        let text = fetch(swath(7_078_000.0)).unwrap();
        assert!(text.starts_with("{\"schema\":\"catalan-swath-cover-v1\""));
        assert!(text.contains("\"intervals\":[[\"0x"));
        assert_eq!(
            fetch(swath(6_000_000.0)),
            Err(CATALAN_FFI_ERR_INVALID_ARGUMENT)
        );
        assert_eq!(
            fetch(swath(f64::NAN)),
            Err(CATALAN_FFI_ERR_INVALID_ARGUMENT)
        );
    }

    #[test]
    fn geodetic_remapper_handle_works_with_apply_and_destroy() {
        let mut handle: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { catalan_remapper_create_geodetic_latlon_to_a4(8, 4, 1, &mut handle) },
            CATALAN_FFI_OK
        );
        let src = vec![2.5f64; 32];
        let mut dst = vec![0f64; 122];
        let rc =
            unsafe { catalan_remapper_apply(handle, 32, src.as_ptr(), 122, dst.as_mut_ptr(), 0) };
        assert_eq!(rc, CATALAN_FFI_OK);
        assert!(dst.iter().all(|v| (v - 2.5).abs() < 1e-12));
        assert_eq!(unsafe { catalan_remapper_destroy(handle) }, CATALAN_FFI_OK);
        assert_eq!(
            unsafe { catalan_remapper_create_geodetic_latlon_to_a4(2, 4, 1, &mut handle) },
            CATALAN_FFI_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { catalan_remapper_create_geodetic_latlon_to_a4(8, 4, 9, &mut handle) },
            CATALAN_FFI_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { catalan_remapper_create_geodetic_latlon_to_a4(8, 4, 1, std::ptr::null_mut()) },
            CATALAN_FFI_ERR_NULL_POINTER
        );
    }
}
