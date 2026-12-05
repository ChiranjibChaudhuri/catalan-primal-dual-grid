//! Single-point lookup benchmark and golden-file check.
//!
//! For levels 2, 5, 8 x apertures 3, 4, 7, 13 x root maps SliceDice and
//! SmoothCatalan, looks up the same seeded points on one thread (one query
//! reused across the batch, rebuilt when its site cache saturates, as the
//! bulk functions do) and prints nanoseconds per point: the minimum over
//! `--reps` repetitions. Then times the bulk lookup of aperture 4 level 8 at
//! 1, 2, 4, 8 and all threads.
//!
//! `--golden PATH` writes a SHA-256 of every configuration's ranks to PATH,
//! or, if PATH exists, verifies them and exits with status 1 on a mismatch.
//!
//! Run: cargo run --release --example lookup_benchmark -- [--golden PATH]
//!      [--points N] [--reps R] [--no-scaling] [--only A4-slice-dice-L8]
use catalan_dggs::{
    Vec3,
    geographic::Surface,
    native::{
        Family, Limits, NativeGrid, Zone,
        bulk::{Threads, default_threads},
    },
};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, num::NonZeroUsize, time::Instant};

struct Options {
    golden: Option<String>,
    points: usize,
    reps: usize,
    scaling: bool,
    only: Option<String>,
}

fn options() -> Options {
    let mut options = Options {
        golden: None,
        points: 1_000_000,
        reps: 5,
        scaling: true,
        only: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage(&arg));
        match arg.as_str() {
            "--golden" => options.golden = Some(value()),
            "--points" => options.points = value().parse().unwrap_or_else(|_| usage("--points")),
            "--reps" => options.reps = value().parse().unwrap_or_else(|_| usage("--reps")),
            "--only" => options.only = Some(value()),
            "--no-scaling" => options.scaling = false,
            other => usage(other),
        }
    }
    options.reps = options.reps.max(1);
    options
}

fn usage(arg: &str) -> ! {
    eprintln!(
        "bad argument {arg:?}; usage: lookup_benchmark [--golden PATH] [--points N] \
         [--reps R] [--no-scaling] [--only NAME]"
    );
    std::process::exit(2)
}

/// Seeded uniform directions on the sphere (xorshift64).
fn points(n: usize) -> Vec<Vec3> {
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut unit = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let z = 2.0 * unit() - 1.0;
            let t = std::f64::consts::TAU * unit();
            let r = (1.0 - z * z).sqrt();
            Vec3::new(r * t.cos(), r * t.sin(), z)
        })
        .collect()
}

fn grid(aperture: u8, smooth: bool) -> NativeGrid {
    let family = match aperture {
        3 => Family::Hexagon,
        4 => Family::Hexagon4,
        7 => Family::Hexagon7,
        _ => Family::Hexagon13,
    };
    let (surface, limits) = (Surface::Wgs84Authalic, Limits::default());
    if smooth {
        NativeGrid::smooth_catalan_with_family(family, surface, limits)
    } else {
        NativeGrid::primal_dual(family, surface, limits)
    }
    .expect("benchmark grid")
}

fn digest(grid: &NativeGrid, zones: &[Zone]) -> String {
    let mut hash = Sha256::new();
    for &zone in zones {
        hash.update(grid.zone_rank(zone).expect("rank").to_le_bytes());
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Minimum wall time per point over `reps` runs, and the last run's zones.
fn time_lookups(
    grid: &NativeGrid,
    level: u8,
    pts: &[Vec3],
    threads: Threads,
    reps: usize,
) -> (f64, Vec<Zone>) {
    let mut best = f64::INFINITY;
    let mut zones = Vec::new();
    for _ in 0..reps {
        let start = Instant::now();
        zones = grid
            .points_to_zones_bulk(level, pts, threads)
            .expect("lookup");
        best = best.min(start.elapsed().as_secs_f64());
    }
    (best * 1e9 / pts.len() as f64, zones)
}

fn main() {
    let options = options();
    let pts = points(options.points);
    let expected: Option<BTreeMap<String, String>> = options.golden.as_ref().and_then(|path| {
        std::fs::read_to_string(path).ok().map(|text| {
            text.lines()
                .filter_map(|line| line.split_once(' '))
                .map(|(k, v)| (k.to_string(), v.trim().to_string()))
                .collect()
        })
    });
    let one = Threads::Exactly(NonZeroUsize::MIN);
    let mut recorded = Vec::new();
    let mut mismatches = 0;
    println!(
        "points={} reps={} (minimum shown) threads=1",
        pts.len(),
        options.reps
    );
    println!("{:<28} {:>12}  sha256(ranks)", "configuration", "ns/point");
    for smooth in [false, true] {
        for aperture in [3u8, 4, 7, 13] {
            let grid = grid(aperture, smooth);
            for level in [2u8, 5, 8] {
                let map = if smooth {
                    "smooth-catalan"
                } else {
                    "slice-dice"
                };
                let name = format!("A{aperture}-{map}-L{level}");
                if options
                    .only
                    .as_ref()
                    .is_some_and(|only| !name.contains(only.as_str()))
                {
                    continue;
                }
                let (ns, zones) = time_lookups(&grid, level, &pts, one, options.reps);
                let hash = digest(&grid, &zones);
                let status = match expected.as_ref().map(|e| e.get(&name)) {
                    None => "",
                    Some(Some(e)) if *e == hash => "golden ok",
                    Some(Some(_)) => {
                        mismatches += 1;
                        "GOLDEN MISMATCH"
                    }
                    Some(None) => "not in golden file",
                };
                println!("{name:<28} {ns:>12.0}  {hash} {status}");
                recorded.push(format!("{name} {hash}"));
            }
        }
    }
    if options.scaling {
        let grid = grid(4, false);
        let all = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        println!(
            "\nbulk scaling, A4 slice-dice L8, {} points, default threads {}",
            pts.len(),
            default_threads()
        );
        println!("{:>8} {:>12} {:>9}", "threads", "ns/point", "speedup");
        let mut base = None;
        for n in [1, 2, 4, 8, all] {
            let threads = Threads::Exactly(NonZeroUsize::new(n).expect("n > 0"));
            let (ns, _) = time_lookups(&grid, 8, &pts, threads, options.reps);
            let base = *base.get_or_insert(ns);
            println!("{n:>8} {ns:>12.0} {:>9.2}", base / ns);
        }
    }
    if let Some(path) = &options.golden {
        if expected.is_none() {
            std::fs::write(path, recorded.join("\n") + "\n").expect("write golden file");
            println!("\nwrote golden file {path}");
        } else if mismatches > 0 {
            eprintln!("\n{mismatches} configuration(s) differ from {path}");
            std::process::exit(1);
        } else {
            println!("\ngolden file {path} verified");
        }
    }
}
