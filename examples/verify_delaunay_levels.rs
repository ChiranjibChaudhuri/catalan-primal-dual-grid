//! Exhaustive strict local Delaunay check of every face of the aperture-4
//! slice-and-dice grid, level by level (the test of `HexQuery::face_geometry`).
//!
//! cargo run --release --example verify_delaunay_levels -- <max_level> [threads] [min_level]
use catalan_dggs::{
    analytic_base::pentakis_seed,
    hex_a3::{Aperture, HexA3, HexGeometry},
    hex_metric::verify_delaunay_level,
};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let max: u8 = args.first().and_then(|s| s.parse().ok()).unwrap_or(8);
    let threads: usize = args
        .get(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(std::thread::available_parallelism().map_or(1, |n| n.get()));
    let min: u8 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let grid = HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Four)
        .unwrap()
        .with_geometry(HexGeometry::SliceDice)
        .unwrap();
    println!("level,faces,min_margin,seconds,status");
    for level in min..=max {
        let faces = grid.face_count(level).unwrap();
        let t = Instant::now();
        match verify_delaunay_level(&grid, level, threads, 4_000_000) {
            Ok(m) => println!(
                "{level},{faces},{m:.6e},{:.1},ok",
                t.elapsed().as_secs_f64()
            ),
            Err((face, e)) => {
                println!(
                    "{level},{faces},,{:.1},FAIL face {face}: {e}",
                    t.elapsed().as_secs_f64()
                );
                std::process::exit(1);
            }
        }
    }
}
