use catalan_dggs::{
    analytic_base::paper_pentakis_base,
    hex_a3::{Aperture, HexA3, HexCell},
    hex_metric::HexQuery,
};
fn main() {
    let base = paper_pentakis_base(4, 16000).unwrap();
    let mut seed = 0x35ae8621f4938dd1u64;
    for a in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let g = HexA3::with_aperture(base.clone(), a).unwrap();
        for w in [2, 4, 6] {
            let n = g.cell_count(w).unwrap();
            let mut sum = 0.;
            let mut sum2 = 0.;
            let mut min = f64::INFINITY;
            let mut max = 0f64;
            let mut errors = 0;
            for _ in 0..10000 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let v = seed % n;
                let mut q = HexQuery::new(&g, 100_000);
                match q.area(HexCell {
                    resolution: w,
                    vertex: v,
                }) {
                    Ok(area) => {
                        let r = area * (n as f64) / (4. * std::f64::consts::PI);
                        sum += r;
                        sum2 += r * r;
                        min = min.min(r);
                        max = max.max(r);
                    }
                    Err(_) => errors += 1,
                }
            }
            let nn = (10000 - errors) as f64;
            let mean = sum / nn;
            let cv = (sum2 / nn - mean * mean).max(0.).sqrt() / mean;
            println!(
                "{a:?} {w} n={n} mean={mean:.8} cv={cv:.8} min={min:.8} max={max:.8} errors={errors}"
            );
        }
    }
}
