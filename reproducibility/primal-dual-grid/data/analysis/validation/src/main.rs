//! Paper A complete-population exports: sites, rings, native areas and native
//! polygon boundaries for apertures 3, 4, 7 and 13 (slice-and-dice default).
//! Adapted from experiments/primal-dual-v0.9 with a larger budget and boundaries.
use catalan_dggs::{
    analytic_base::pentakis_seed,
    hex_a3::{Aperture, HexA3, HexCell, HexGeometry},
    hex_metric::HexQuery,
};
use serde_json::{Value, json};
use std::{error::Error, fs, path::Path, time::Instant};

const BUDGET: u64 = 200_000;

fn export_grid(aperture: Aperture, level: u8) -> Result<Value, Box<dyn Error>> {
    let started = Instant::now();
    let grid =
        HexA3::with_aperture(pentakis_seed()?, aperture)?.with_geometry(HexGeometry::SliceDice)?;
    let count = grid.cell_count(level)?;
    if count > BUDGET {
        return Err("complete export budget exceeded".into());
    }
    let mut query = HexQuery::new(&grid, count as usize + 1);
    let mut centers = Vec::with_capacity(count as usize);
    let mut degrees = Vec::with_capacity(count as usize);
    let mut neighbors = Vec::with_capacity(count as usize);
    let mut areas = Vec::with_capacity(count as usize);
    let mut boundaries = Vec::with_capacity(count as usize);
    let mut errors = Vec::with_capacity(count as usize);
    for vertex in 0..count {
        let cell = HexCell {
            resolution: level,
            vertex,
        };
        centers.push(query.center(cell)?.to_array());
        let ring = grid.neighbors(cell)?;
        degrees.push(ring.len());
        neighbors.push(ring.into_iter().map(|n| n.vertex).collect::<Vec<_>>());
        match (query.area(cell), query.boundary(cell)) {
            (Ok(area), Ok(boundary)) => {
                areas.push(Some(area));
                boundaries.push(Some(
                    boundary.iter().map(|v| v.to_array()).collect::<Vec<_>>(),
                ));
                errors.push(None);
            }
            (Err(error), _) | (_, Err(error)) => {
                areas.push(None);
                boundaries.push(None);
                errors.push(Some(error.to_string()));
            }
        }
    }
    Ok(json!({
        "aperture": aperture.ratio(), "level": level, "count": count,
        "policy": "slice-dice-primal-v1", "centers": centers,
        "degrees": degrees, "neighbors": neighbors, "native_areas": areas,
        "native_boundaries": boundaries, "native_area_errors": errors,
        "evaluated_sites": query.evaluated_sites(),
        "elapsed_seconds": started.elapsed().as_secs_f64(),
    }))
}

fn main() -> Result<(), Box<dyn Error>> {
    let output = std::env::args()
        .nth(1)
        .ok_or("usage: reference-export OUTPUT_DIRECTORY")?;
    let output = Path::new(&output);
    fs::create_dir_all(output)?;
    for (aperture, max_level) in [
        (Aperture::Four, 6),
        (Aperture::Three, 5),
        (Aperture::Seven, 3),
        (Aperture::Thirteen, 3),
    ] {
        for level in 0..=max_level {
            let record = export_grid(aperture, level)?;
            let path = output.join(format!("a{}-l{level}.json", aperture.ratio()));
            fs::write(path, serde_json::to_vec(&record)?)?;
            println!(
                "a{} level {level}: {} sites, {:.3}s",
                aperture.ratio(),
                record["count"],
                record["elapsed_seconds"].as_f64().unwrap()
            );
        }
    }
    Ok(())
}
