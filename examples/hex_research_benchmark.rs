//! Paired local diagnostics, not a reproduction of another implementation's speed.
use catalan_dggs::{
    Vec3,
    analytic_base::paper_pentakis_base,
    hex_a3::{Aperture, HexA3, HexCell, HexGeometry},
    hex_metric::HexQuery,
};
use serde_json::json;
use std::{error::Error, hint::black_box, path::Path, time::Instant};
fn main() -> Result<(), Box<dyn Error>> {
    let output = std::env::args()
        .nth(1)
        .unwrap_or("experiments/hex-finalization/benchmark.json".into());
    let base = paper_pentakis_base(4, 16000)?;
    let mut records = Vec::new();
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let legacy = HexA3::with_aperture(base.clone(), aperture)?;
        for geometry in [HexGeometry::Interpolating, HexGeometry::Intrinsic] {
            let grid = legacy.clone().with_geometry(geometry)?;
            for level in [2, 6, 8] {
                let n = grid.cell_count(level)?;
                let mut seed = 0x529c8a137ef3d40bu64;
                let ids: Vec<_> = (0..256)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        seed % n
                    })
                    .collect();
                // Warm the shared base lookup before measuring queries.
                HexQuery::new(&grid, 100000).point_to_cell(Vec3::X, level)?;
                let mut area_times = Vec::new();
                let mut lookup_times = Vec::new();
                let mut site_counts = Vec::new();
                for repeat in 0..3 {
                    let started = Instant::now();
                    let mut sites = 0;
                    for &vertex in &ids {
                        let mut q = HexQuery::new(&grid, 100000);
                        black_box(q.area(HexCell {
                            resolution: level,
                            vertex,
                        })?);
                        sites += q.evaluated_sites();
                    }
                    area_times.push(started.elapsed().as_secs_f64() / ids.len() as f64);
                    if repeat == 0 {
                        site_counts.push(sites as f64 / ids.len() as f64);
                    }
                    let started = Instant::now();
                    for i in 0..64 {
                        let p = Vec3::new((i as f64 * 1.7).sin(), (i as f64 * 2.3).cos(), 0.31)
                            .normalize();
                        black_box(HexQuery::new(&grid, 100000).point_to_cell(p, level)?);
                    }
                    lookup_times.push(started.elapsed().as_secs_f64() / 64.0);
                }
                eprintln!(
                    "{aperture:?} {geometry:?} w={level} area_us={:.2}",
                    area_times[1] * 1e6
                );
                records.push(json!({"aperture":aperture.ratio(),"geometry":format!("{geometry:?}"),"level":level,"area_seconds_per_cold_query_repeats":area_times,"lookup_seconds_per_cold_query_repeats":lookup_times,"mean_sites_evaluated_per_area":site_counts[0]}));
            }
        }
    }
    let path = Path::new(&output);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(
        path,
        serde_json::to_vec_pretty(
            &json!({"version":env!("CARGO_PKG_VERSION"),"os":std::env::consts::OS,"arch":std::env::consts::ARCH,"profile":"release","base_refinements":4,"area_queries_per_repeat":256,"point_queries_per_repeat":64,"repeats":3,"lookup_preprocessing":"excluded after warming the shared base locator","records":records}),
        )?,
    )?;
    Ok(())
}
