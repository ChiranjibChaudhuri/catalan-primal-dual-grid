//! Finite complete exports and bounded sparse probes for the new metric.
use catalan_dggs::{
    analytic_base::{paper_pentakis_base, pentakis_seed},
    hex_a3::{Aperture, HexA3, HexCell, HexGeometry},
    hex_metric::HexQuery,
};
use serde_json::{Value, json};
use std::{error::Error, fs, path::Path, time::Instant};

fn export_grid(aperture: Aperture, level: u8) -> Result<Value, Box<dyn Error>> {
    let started = Instant::now();
    let grid =
        HexA3::with_aperture(pentakis_seed()?, aperture)?.with_geometry(HexGeometry::SliceDice)?;
    let count = grid.cell_count(level)?;
    if count > 10_000 {
        return Err("complete export budget exceeded".into());
    }
    let mut query = HexQuery::new(&grid, count as usize + 1);
    let mut centers = Vec::with_capacity(count as usize);
    let mut degrees = Vec::with_capacity(count as usize);
    let mut neighbors = Vec::with_capacity(count as usize);
    let mut areas = Vec::with_capacity(count as usize);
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
        match query.area(cell) {
            Ok(area) => {
                areas.push(Some(area));
                errors.push(None);
            }
            Err(error) => {
                areas.push(None);
                errors.push(Some(error.to_string()));
            }
        }
    }
    let paper = if aperture == Aperture::Four {
        Some(
            paper_pentakis_base(level, 60 * 4usize.pow(u32::from(level)))?
                .vertices()
                .iter()
                .map(|v| v.to_array())
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };
    Ok(json!({
        "aperture": aperture.ratio(), "level": level, "count": count,
        "policy": "slice-dice-primal-v1", "centers": centers,
        "degrees": degrees, "neighbors": neighbors, "native_areas": areas,
        "native_area_errors": errors, "paper_factory_centers": paper,
        "evaluated_sites": query.evaluated_sites(),
        "elapsed_seconds": started.elapsed().as_secs_f64(),
    }))
}

fn sparse_probes(aperture: Aperture, level: u8) -> Result<Value, Box<dyn Error>> {
    let grid =
        HexA3::with_aperture(pentakis_seed()?, aperture)?.with_geometry(HexGeometry::SliceDice)?;
    let count = match grid.cell_count(level) {
        Ok(count) => count,
        Err(error) => {
            return Ok(
                json!({"aperture":aperture.ratio(),"level":level,"count_error":error.to_string()}),
            );
        }
    };
    let old = if level == 0 {
        0
    } else {
        grid.cell_count(level - 1)?
    };
    let mut ids = vec![
        0,
        1,
        11,
        12,
        31,
        old,
        old.saturating_add(1),
        count / 3,
        count / 2,
        count - 1,
    ];
    ids.retain(|&v| v < count);
    ids.sort_unstable();
    ids.dedup();
    let mut records = Vec::new();
    for vertex in ids {
        let mut query = HexQuery::new(&grid, 4096);
        let cell = HexCell {
            resolution: level,
            vertex,
        };
        let center = query.center(cell).map(|p| p.to_array());
        let area = query.area(cell);
        records.push(json!({
            "vertex": vertex.to_string(), "center": center.as_ref().ok(),
            "center_error": center.err().map(|e| e.to_string()),
            "area": area.as_ref().ok(), "area_error": area.err().map(|e| e.to_string()),
            "evaluated_sites": query.evaluated_sites(), "site_budget":4096,
        }));
    }
    Ok(
        json!({"aperture":aperture.ratio(),"level":level,"count":count.to_string(),"probes":records}),
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let output = std::env::args()
        .nth(1)
        .ok_or("usage: reference-export OUTPUT_DIRECTORY")?;
    let output = Path::new(&output);
    fs::create_dir_all(output)?;
    for (aperture, max_level) in [
        (Aperture::Four, 4),
        (Aperture::Three, 2),
        (Aperture::Seven, 2),
        (Aperture::Thirteen, 2),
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
    let mut probes = Vec::new();
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        for level in [4, 8, 12] {
            probes.push(sparse_probes(aperture, level)?);
        }
    }
    fs::write(
        output.join("sparse-probes.json"),
        serde_json::to_vec_pretty(&probes)?,
    )?;
    Ok(())
}
