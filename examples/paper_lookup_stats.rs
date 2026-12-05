use catalan_dggs::{Vec3, analytic_base::paper_pentakis_base, lookup::FaceLocator};
fn main() {
    for (k, rows, cols) in [
        (0, 69, 137),
        (1, 139, 277),
        (2, 278, 555),
        (3, 555, 1109),
        (4, 1110, 2218),
    ] {
        let mesh = paper_pentakis_base(k, 16_000).unwrap();
        let start = std::time::Instant::now();
        let loc = FaceLocator::new_intersections(mesh, rows, cols).unwrap();
        let build = start.elapsed();
        let mut min = usize::MAX;
        let mut max = 0;
        let mut sum = 0;
        for row in 0..rows {
            for col in 0..cols {
                let lat = -std::f64::consts::FRAC_PI_2
                    + std::f64::consts::PI * (row as f64 + 0.5) / rows as f64;
                let lon = -std::f64::consts::PI
                    + std::f64::consts::TAU * (col as f64 + 0.5) / cols as f64;
                let p = Vec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
                let n = loc.candidates(p).unwrap().len();
                min = min.min(n);
                max = max.max(n);
                sum += n;
            }
        }
        println!(
            "k={k} buckets={rows}x{cols} min={min} mean={:.6} max={max} build={build:?}",
            sum as f64 / (rows * cols) as f64
        );
    }
}
