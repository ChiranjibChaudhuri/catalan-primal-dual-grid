//! Simple reproducible timing diagnostic; not a controlled paper benchmark.
use catalan_dggs::{Vec3, analytic_base::paper_pentakis_base, dggs::Mbd};
use std::{hint::black_box, time::Instant};
fn timing(label: &str, n: usize, mut f: impl FnMut(usize)) {
    let start = Instant::now();
    for i in 0..n {
        f(i);
    }
    let nanos = start.elapsed().as_nanos() as f64 / n as f64;
    println!("{label}: {nanos:.1} ns/op ({n} operations)");
}
fn main() {
    let mesh = paper_pentakis_base(2, 1000).unwrap();
    let start = Instant::now();
    let grid = Mbd::with_intersection_lookup(mesh, 278, 555).unwrap();
    println!("P R^2 M_s lookup construction: {:?}", start.elapsed());
    let n = 100_000;
    let mut state = 0x318f7c26475a912bu64;
    let mut rnd = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let points: Vec<_> = (0..n)
        .map(|_| {
            let z = 2. * rnd() - 1.;
            let lon = std::f64::consts::TAU * rnd();
            let r = (1. - z * z).sqrt();
            Vec3::new(r * lon.cos(), r * lon.sin(), z)
        })
        .collect();
    for level in [2, 12, 25] {
        timing(&format!("point-to-cell level {level}"), n, |i| {
            black_box(grid.point_to_cell(black_box(points[i]), level).unwrap());
        });
        let cells: Vec<_> = points
            .iter()
            .map(|&p| grid.point_to_cell(p, level).unwrap())
            .collect();
        timing(&format!("geometry level {level}"), n, |i| {
            black_box(grid.vertices(black_box(cells[i])).unwrap());
        });
        timing(&format!("neighbors level {level}"), n, |i| {
            black_box(grid.neighbors(black_box(cells[i])).unwrap());
        });
        timing(&format!("children level {level}"), n, |i| {
            black_box(black_box(cells[i]).children().unwrap());
        });
    }
}
