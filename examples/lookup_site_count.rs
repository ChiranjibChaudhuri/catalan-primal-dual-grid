//! Counts native sites evaluated per point-to-zone lookup (supplementary lookup analysis).
//! Run: cargo run --release --example lookup_site_count
use catalan_dggs::{
    Vec3, analytic_base,
    hex_a3::{Aperture, HexA3, HexGeometry},
    hex_metric::HexQuery,
};
fn main() {
    let ap = [
        (3u8, Aperture::Three),
        (4, Aperture::Four),
        (7, Aperture::Seven),
        (13, Aperture::Thirteen),
    ];
    for (name, a) in ap {
        let g = HexA3::with_aperture(analytic_base::pentakis_seed().unwrap(), a)
            .unwrap()
            .with_geometry(HexGeometry::SliceDice)
            .unwrap();
        let b = g.base().vertices().to_vec();
        // degree-five seed vertex: the first base vertex with 5 neighbours
        for w in [2u8, 4, 8, 12] {
            if g.cell_count(w).is_err() {
                continue;
            }
            let mut q = HexQuery::new(&g, 1_000_000);
            let pent = (0..b.len())
                .find(|&i| {
                    g.neighbors(catalan_dggs::hex_a3::HexCell {
                        resolution: 0,
                        vertex: i as u64,
                    })
                    .unwrap()
                    .len()
                        == 5
                })
                .unwrap();
            let c = q.point_to_cell(b[pent], w).unwrap();
            let np = q.evaluated_sites();
            // deterministic pseudo-random points
            let mut s: u64 = 0x9E3779B97F4A7C15;
            let n = 2000;
            let mut tot = 0usize;
            let mut mx = 0usize;
            let mut mn = usize::MAX;
            for _ in 0..n {
                let mut r = || {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 11) as f64 / (1u64 << 53) as f64
                };
                let z = 2.0 * r() - 1.0;
                let t = 2.0 * std::f64::consts::PI * r();
                let rr = (1.0 - z * z).sqrt();
                let p = Vec3::new(rr * t.cos(), rr * t.sin(), z);
                let mut q = HexQuery::new(&g, 1_000_000);
                q.point_to_cell(p, w).unwrap();
                let k = q.evaluated_sites();
                tot += k;
                mx = mx.max(k);
                mn = mn.min(k);
            }
            println!(
                "A{name} w={w} pentagon_query_vertex={} sites={} | random n={n} sites min={mn} mean={:.1} max={mx}",
                c.vertex,
                np,
                tot as f64 / n as f64
            );
        }
    }
}
