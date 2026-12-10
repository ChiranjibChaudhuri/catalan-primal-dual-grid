//! Parallel bulk queries (`Threads`, `set_default_threads`, `default_threads`,
//! and the `NativeGrid::*_bulk` lookups, centres, areas and boundaries),
//! bit-identical to the serial path.
//!
//! Each bulk function is a serial loop over its items that may be split into
//! contiguous chunks, one per worker thread (`std::thread::scope`). Every
//! worker owns its own [`GridQuery`] and writes into its own disjoint slice of
//! one output buffer, so the output order is the input order by construction.
//! A query's site cache only ever affects speed: when it is saturated
//! (`HexError::ResourceLimit`), the item is retried once on a fresh query,
//! exactly as the C ABI loops did before this module existed, so the value or
//! error of every item is that of a fresh query. When several items fail, the
//! error of the lowest index is returned, as a serial loop would return it.
//!
//! The result has one entry per input item. Its size is chosen by the caller,
//! so it is not capped by `Limits::max_zones`; each lookup is bounded by the
//! query's own `Limits::max_sites` budget.
use super::{GridQuery, NativeError, NativeGrid, Result, Zone};
use crate::{Vec3, hex_a3::HexError, spherical::SphericalPolygon};
use std::{
    num::NonZeroUsize,
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

// Every worker thread borrows the grid; this fails to compile if a field of
// `NativeGrid` ever stops being shareable between threads.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<NativeGrid>();
};

/// `Threads::Auto` uses one worker per this many items, so smaller batches run
/// on the calling thread without spawning.
const ITEMS_PER_AUTO_THREAD: usize = 2048;

/// Upper bound on worker threads for one call, whatever the request.
const MAX_WORKERS: usize = 1024;

/// Name of the environment variable read once for the process default.
pub const THREADS_ENV: &str = "CATALAN_NUM_THREADS";

/// Thread count for a bulk query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Threads {
    /// The process default (`default_threads`), capped at one thread per
    /// 2,048 items, so batches under 2,048 items run on the calling thread.
    Auto,
    /// This many workers, capped at the number of items.
    Exactly(NonZeroUsize),
}

/// 0 means "not set".
static DEFAULT_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Set the process default thread count; `None` restores the automatic
/// choice (`CATALAN_NUM_THREADS`, else the available parallelism).
pub fn set_default_threads(n: Option<NonZeroUsize>) {
    DEFAULT_OVERRIDE.store(n.map_or(0, NonZeroUsize::get), Ordering::Relaxed);
}

/// The resolved process default thread count: the value set by
/// `set_default_threads`, else `CATALAN_NUM_THREADS` (read once; values that
/// are not a positive integer are ignored), else
/// `std::thread::available_parallelism()` (1 if unknown).
pub fn default_threads() -> usize {
    match DEFAULT_OVERRIDE.load(Ordering::Relaxed) {
        0 => environment_threads().unwrap_or_else(available_threads),
        n => n,
    }
}

fn environment_threads() -> Option<usize> {
    static VALUE: OnceLock<Option<usize>> = OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var(THREADS_ENV)
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
    })
}

fn available_threads() -> usize {
    static VALUE: OnceLock<usize> = OnceLock::new();
    *VALUE.get_or_init(|| std::thread::available_parallelism().map_or(1, NonZeroUsize::get))
}

fn worker_count(threads: Threads, items: usize) -> usize {
    let requested = match threads {
        Threads::Auto => default_threads().min(items.div_ceil(ITEMS_PER_AUTO_THREAD)),
        Threads::Exactly(n) => n.get().min(items),
    };
    requested.clamp(1, MAX_WORKERS)
}

/// One item on `query`; a saturated site cache is cleared and the item retried
/// once. The retry's result, success or error, is final.
fn with_retry<'g, T, U>(
    query: &mut GridQuery<'g>,
    item: &T,
    op: &impl Fn(&mut GridQuery<'g>, &T) -> Result<U>,
) -> Result<U> {
    match op(query, item) {
        Err(NativeError::Hex(HexError::ResourceLimit)) => {
            // Clearing keeps the allocations; a fresh query would regrow them.
            query.clear_cache();
            op(query, item)
        }
        other => other,
    }
}

/// Serial loop over one contiguous chunk starting at global index `start`.
/// Returns the chunk's first error. Stops early, returning `None`, once an
/// error at a lower global index has been recorded in `first_error`: the
/// chunk's output is then never read.
fn run_chunk<'g, T, U>(
    grid: &'g NativeGrid,
    start: usize,
    items: &[T],
    out: &mut [Option<U>],
    first_error: &AtomicUsize,
    op: &impl Fn(&mut GridQuery<'g>, &T) -> Result<U>,
) -> Option<NativeError> {
    let mut query = grid.query();
    for (offset, (item, slot)) in items.iter().zip(out.iter_mut()).enumerate() {
        let index = start + offset;
        if first_error.load(Ordering::Relaxed) < index {
            return None;
        }
        match with_retry(&mut query, item, op) {
            Ok(value) => *slot = Some(value),
            Err(error) => {
                first_error.fetch_min(index, Ordering::Relaxed);
                return Some(error);
            }
        }
    }
    None
}

/// Apply `op` to every item, in contiguous chunks on up to `threads` workers.
fn bulk_map<'g, T, U, F>(
    grid: &'g NativeGrid,
    items: &[T],
    threads: Threads,
    op: F,
) -> Result<Vec<U>>
where
    T: Sync,
    U: Send,
    F: Fn(&mut GridQuery<'g>, &T) -> Result<U> + Sync,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let workers = worker_count(threads, items.len());
    let chunk = items.len().div_ceil(workers);
    let mut out: Vec<Option<U>> = std::iter::repeat_with(|| None).take(items.len()).collect();
    let first_error = AtomicUsize::new(usize::MAX);
    // One entry per chunk, in chunk order: `None` while the chunk has not run
    // (its worker thread could not be created), else the chunk's first error.
    let mut outcomes: Vec<Option<Option<NativeError>>> = Vec::with_capacity(workers);
    if workers == 1 {
        outcomes.push(Some(run_chunk(grid, 0, items, &mut out, &first_error, &op)));
    } else {
        let (first_error, op) = (&first_error, &op);
        std::thread::scope(|scope| {
            let mut chunks = items.chunks(chunk).zip(out.chunks_mut(chunk)).enumerate();
            let head = chunks.next();
            let handles: Vec<_> = chunks
                .map(|(index, (items, out))| {
                    let start = index * chunk;
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            run_chunk(grid, start, items, out, first_error, op)
                        })
                        .ok()
                })
                .collect();
            // The calling thread takes the first chunk itself.
            outcomes.push(
                head.map(|(_, (items, out))| run_chunk(grid, 0, items, out, first_error, op)),
            );
            for handle in handles {
                outcomes.push(handle.map(|handle| match handle.join() {
                    Ok(outcome) => outcome,
                    Err(payload) => std::panic::resume_unwind(payload),
                }));
            }
        });
        // A chunk whose thread could not be created runs here; only the
        // speed changes.
        for (index, outcome) in outcomes.iter_mut().enumerate() {
            if outcome.is_none() {
                let range = index * chunk..((index + 1) * chunk).min(items.len());
                *outcome = Some(run_chunk(
                    grid,
                    range.start,
                    &items[range.clone()],
                    &mut out[range],
                    first_error,
                    op,
                ));
            }
        }
    }
    // Chunks are contiguous and in input order, so the first chunk that
    // reports an error holds the lowest failing index (see `run_chunk`).
    if let Some(error) = outcomes.into_iter().flatten().flatten().next() {
        return Err(error);
    }
    out.into_iter()
        .collect::<Option<Vec<U>>>()
        .ok_or(NativeError::Parameter(
            "bulk query left an item unevaluated",
        ))
}

impl NativeGrid {
    /// `point_to_zone` for every point, in input order; bit-identical to a
    /// serial loop, including the error of the lowest failing index.
    pub fn points_to_zones_bulk(
        &self,
        level: u8,
        points: &[Vec3],
        threads: Threads,
    ) -> Result<Vec<Zone>> {
        bulk_map(self, points, threads, |query, &p| {
            query.point_to_zone(p, level)
        })
    }

    /// `center` for every zone, in input order.
    pub fn centers_bulk(&self, zones: &[Zone], threads: Threads) -> Result<Vec<Vec3>> {
        bulk_map(self, zones, threads, |query, &z| query.center(z))
    }

    /// `area` for every zone, in input order.
    pub fn areas_bulk(&self, zones: &[Zone], threads: Threads) -> Result<Vec<f64>> {
        bulk_map(self, zones, threads, |query, &z| query.area(z))
    }

    /// `polygon` for every zone, in input order.
    pub fn polygons_bulk(&self, zones: &[Zone], threads: Threads) -> Result<Vec<SphericalPolygon>> {
        bulk_map(self, zones, threads, |query, &z| query.polygon(z))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_runs_inline_below_one_chunk_and_exactly_is_capped_by_items() {
        for items in [0, 1, 2047, 2048] {
            assert_eq!(worker_count(Threads::Auto, items), 1, "{items}");
        }
        assert_eq!(worker_count(Threads::Auto, 2049), default_threads().min(2));
        assert_eq!(
            worker_count(Threads::Auto, 1 << 30),
            default_threads().min(MAX_WORKERS)
        );
        let seven = Threads::Exactly(NonZeroUsize::new(7).unwrap());
        assert_eq!(worker_count(seven, 3), 3);
        assert_eq!(worker_count(seven, 0), 1);
        assert_eq!(worker_count(seven, 100), 7);
    }
}
