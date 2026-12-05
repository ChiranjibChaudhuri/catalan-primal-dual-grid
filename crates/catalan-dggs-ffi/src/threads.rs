//! Thread-count exports (`catalan_set_num_threads`, `catalan_get_num_threads`)
//! for the parallel bulk queries.
//!
//! The existing bulk exports (`catalan_a4_points_to_zones` and the others)
//! run with `Threads::Auto`: batches under 2,048 items stay on the calling
//! thread, larger ones use up to the process default. Results do not depend
//! on the thread count.
use catalan_dggs::native::bulk::{default_threads, set_default_threads};
use std::num::NonZeroUsize;

use crate::{CATALAN_FFI_OK, ffi_guard};

/// Set the process default thread count for bulk queries; `0` restores the
/// automatic choice (`CATALAN_NUM_THREADS`, else the available parallelism).
/// Always returns `CATALAN_FFI_OK`.
#[unsafe(no_mangle)]
pub extern "C" fn catalan_set_num_threads(n: usize) -> i32 {
    ffi_guard(|| {
        set_default_threads(NonZeroUsize::new(n));
        CATALAN_FFI_OK
    })
}

/// The resolved process default thread count for bulk queries (at least 1).
#[unsafe(no_mangle)]
pub extern "C" fn catalan_get_num_threads() -> usize {
    default_threads()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalan_a4_points_to_zones, catalan_a4_zone_areas, catalan_smooth_a4_points_to_zones,
        catalan_smooth_a4_zone_areas,
    };

    type LookupFn = unsafe extern "C" fn(u8, usize, *const f64, *mut u64, *mut u64) -> i32;
    type AreaFn = unsafe extern "C" fn(u8, usize, *const u64, *const u64, *mut f64) -> i32;

    fn sphere_points(n: usize) -> Vec<f64> {
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut unit = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut xyz = Vec::with_capacity(3 * n);
        for _ in 0..n {
            let z = 2.0 * unit() - 1.0;
            let t = std::f64::consts::TAU * unit();
            let r = (1.0 - z * z).sqrt();
            xyz.extend([r * t.cos(), r * t.sin(), z]);
        }
        xyz
    }

    /// One test owns the process default, so no other test races on it.
    #[test]
    fn thread_count_round_trips_and_never_changes_results() {
        let n = 10_000;
        let xyz = sphere_points(n);
        let run = |smooth: bool| {
            let (mut lo, mut hi) = (vec![0u64; n], vec![0u64; n]);
            let (lookup, area) = if smooth {
                (
                    catalan_smooth_a4_points_to_zones as LookupFn,
                    catalan_smooth_a4_zone_areas as AreaFn,
                )
            } else {
                (
                    catalan_a4_points_to_zones as LookupFn,
                    catalan_a4_zone_areas as AreaFn,
                )
            };
            // SAFETY: buffers of the documented sizes, non-overlapping.
            let rc = unsafe { lookup(6, n, xyz.as_ptr(), lo.as_mut_ptr(), hi.as_mut_ptr()) };
            assert_eq!(rc, CATALAN_FFI_OK);
            let mut areas = vec![0.0; n];
            // SAFETY: as above.
            let rc = unsafe { area(6, n, lo.as_ptr(), hi.as_ptr(), areas.as_mut_ptr()) };
            assert_eq!(rc, CATALAN_FFI_OK);
            (lo, areas.iter().map(|a| a.to_bits()).collect::<Vec<_>>())
        };
        assert_eq!(catalan_set_num_threads(1), CATALAN_FFI_OK);
        assert_eq!(catalan_get_num_threads(), 1);
        let serial = [run(false), run(true)];
        for threads in [2, 3, 8] {
            assert_eq!(catalan_set_num_threads(threads), CATALAN_FFI_OK);
            assert_eq!(catalan_get_num_threads(), threads);
            assert_eq!([run(false), run(true)], serial, "{threads}");
        }
        assert_eq!(catalan_set_num_threads(0), CATALAN_FFI_OK);
        assert_eq!(catalan_get_num_threads(), default_threads());
        assert!(catalan_get_num_threads() >= 1);
        assert_eq!([run(false), run(true)], serial);
    }
}
