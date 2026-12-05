//! Native geometry export for the prospectively specified paper study.
use catalan_dggs::{
    analytic_base::paper_pentakis_base,
    hex_a3::{Aperture, HexA3, HexCell, HexGeometry},
    hex_metric::HexQuery,
    polyhedra::icosahedron,
};
use serde_json::{Value, json};
use std::{error::Error, fs, path::Path, time::Instant};

fn export_grid(
    base_name: &str,
    refinement: u8,
    aperture: u64,
    level: u8,
    policy: &str,
) -> Result<Value, Box<dyn Error>> {
    let started = Instant::now();
    let base = match base_name {
        "catalan" => paper_pentakis_base(refinement, 16_000)?,
        "icosahedron" => icosahedron(),
        _ => return Err("base must be catalan or icosahedron".into()),
    };
    let aperture = match aperture {
        3 => Aperture::Three,
        4 => Aperture::Four,
        7 => Aperture::Seven,
        13 => Aperture::Thirteen,
        _ => return Err("unsupported aperture".into()),
    };
    let geometry = match policy {
        "intrinsic" => HexGeometry::Intrinsic,
        "legacy" => HexGeometry::Interpolating,
        _ => return Err("policy must be intrinsic or legacy".into()),
    };
    let grid = HexA3::with_aperture(base, aperture)?.with_geometry(geometry)?;
    let n = grid.cell_count(level)?;
    if n > 1_000_000 {
        return Err("complete-export budget is one million cells".into());
    }
    let mut query = HexQuery::new(&grid, n as usize + 1);
    let mut centers = Vec::with_capacity(n as usize);
    let mut indices = Vec::with_capacity(n as usize);
    let mut degrees = Vec::with_capacity(n as usize);
    let mut areas = Vec::with_capacity(n as usize);
    let mut errors = Vec::with_capacity(n as usize);
    for vertex in 0..n {
        let cell = HexCell {
            resolution: level,
            vertex,
        };
        centers.push(query.center(cell)?.to_array());
        let neighbors = grid.neighbors(cell)?;
        degrees.push(neighbors.len() as u8);
        let mut row = [vertex; 7];
        for (slot, neighbor) in neighbors.iter().enumerate() {
            row[slot + 1] = neighbor.vertex;
        }
        indices.push(row);
        match query.area(cell) {
            Ok(a) => {
                areas.push(Some(a));
                errors.push(None);
            }
            Err(e) => {
                areas.push(None);
                errors.push(Some(e.to_string()));
            }
        }
    }
    let failures = errors.iter().filter(|e| e.is_some()).count();
    eprintln!(
        "export {base_name} k={refinement} a={} r={level} {policy}: N={n}, native-area failures={failures}, seconds={:.3}",
        aperture.ratio(),
        started.elapsed().as_secs_f64()
    );
    Ok(
        json!({"schema":"paper-native-grid-v1","metadata":{"family":base_name,"base_refinement":refinement,"aperture":aperture.ratio(),"level":level,"policy":policy,"count":n,"native_area_semantics":"public HexQuery::area; strict local Delaunay checks; errors retained","native_area_failures":failures},"centers":centers,"indices":indices,"degrees":degrees,"native_areas":areas,"native_area_errors":errors,"cell_ids":(0..n).map(|v|v.to_string()).collect::<Vec<_>>(),"base_vertices":grid.base().vertices().iter().map(|v|v.to_array()).collect::<Vec<_>>(),"base_faces":grid.base().faces(),"elapsed_seconds":started.elapsed().as_secs_f64()}),
    )
}
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 7 {
        return Err("usage: paper_grid_export OUTPUT BASE REFINEMENT APERTURE LEVEL POLICY".into());
    }
    let result = export_grid(
        &args[2],
        args[3].parse()?,
        args[4].parse()?,
        args[5].parse()?,
        &args[6],
    )?;
    let path = Path::new(&args[1]);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, serde_json::to_vec(&result)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn export_preserves_native_neighbors_and_explicit_pentagon_padding() {
        let result = export_grid("icosahedron", 0, 3, 0, "intrinsic").unwrap();
        assert_eq!(result["centers"].as_array().unwrap().len(), 12);
        assert_eq!(result["base_faces"].as_array().unwrap().len(), 20);
        for (i, row) in result["indices"].as_array().unwrap().iter().enumerate() {
            assert_eq!(row.as_array().unwrap().len(), 7);
            assert_eq!(row[0], i as u64);
            assert_eq!(row[6], i as u64);
            assert_eq!(result["degrees"][i], 5);
            assert!(result["native_areas"][i].as_f64().unwrap() > 0.0);
            assert!(result["native_area_errors"][i].is_null());
        }
        let area: f64 = result["native_areas"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a.as_f64().unwrap())
            .sum();
        assert!((area - 4.0 * std::f64::consts::PI).abs() < 1e-12);
    }
}
