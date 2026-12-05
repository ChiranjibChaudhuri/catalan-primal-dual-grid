//! All twelve defects, every requested level, with failures retained.
use catalan_dggs::{
    analytic_base::paper_pentakis_base,
    hex_a3::{Aperture, HexA3, HexCell, HexGeometry},
    hex_metric::HexQuery,
};
use serde_json::{Value, json};
use std::{error::Error, fs, path::Path, time::Instant};

fn defect_report(refinement: u8, max_level: u8) -> Result<Value, Box<dyn Error>> {
    let started = Instant::now();
    let base = paper_pentakis_base(refinement, 16_000)?;
    let mut degree = vec![0; base.vertices().len()];
    for face in base.faces() {
        for &v in face {
            degree[v as usize] += 1;
        }
    }
    let defects: Vec<_> = degree
        .iter()
        .enumerate()
        .filter_map(|(v, &d)| (d == 5).then_some(v as u64))
        .collect();
    assert_eq!(defects.len(), 12);
    let mut populations = Vec::new();
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        for (policy, geometry) in [
            ("legacy", HexGeometry::Interpolating),
            ("intrinsic", HexGeometry::Intrinsic),
        ] {
            let grid = HexA3::with_aperture(base.clone(), aperture)?.with_geometry(geometry)?;
            for level in 0..=max_level {
                let count = grid.cell_count(level);
                let mut query = HexQuery::new(&grid, 2_000_000);
                let mut cells = Vec::new();
                for &vertex in &defects {
                    let cell = HexCell {
                        resolution: level,
                        vertex,
                    };
                    let d = grid.neighbors(cell).map(|n| n.len());
                    match &count {
                        Err(e)=>cells.push(json!({"vertex":vertex.to_string(),"degree":d.ok(),"ratio":null,"area_steradians":null,"error":e.to_string()})),
                        Ok(n)=>match query.area(cell) {
                            Ok(area)=>cells.push(json!({"vertex":vertex.to_string(),"degree":d.ok(),"area_steradians":area,"ratio":area*(*n as f64)/(4.0*std::f64::consts::PI),"error":null})),
                            Err(e)=>cells.push(json!({"vertex":vertex.to_string(),"degree":d.ok(),"area_steradians":null,"ratio":null,"error":e.to_string()})),
                        }
                    }
                }
                let failures = cells.iter().filter(|c| !c["error"].is_null()).count();
                eprintln!(
                    "defects k={refinement} a={} r={level} {policy}: failures={failures}, evaluated={}",
                    aperture.ratio(),
                    query.evaluated_sites()
                );
                populations.push(json!({"aperture":aperture.ratio(),"policy":policy,"level":level,"count":count.as_ref().ok().map(|n|n.to_string()),"count_error":count.err().map(|e|e.to_string()),"requested_cells":12,"failures":failures,"evaluated_sites":query.evaluated_sites(),"cells":cells}));
            }
        }
    }
    Ok(
        json!({"schema":"paper-defects-v1","base_refinement":refinement,"base_vertices":base.vertices().iter().map(|v|v.to_array()).collect::<Vec<_>>(),"base_faces":base.faces(),"selection":"all twelve topological degree-five base vertices retained at every requested level","requested_levels":[0,max_level],"area_semantics":"native public sparse HexQuery::area with strict local Delaunay check, not an independent nearest-site Voronoi reconstruction at unmaterialized levels","populations":populations,"elapsed_seconds":started.elapsed().as_secs_f64()}),
    )
}
fn main() -> Result<(), Box<dyn Error>> {
    let output = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "experiments/paper-study-v1/defect-results.json".into());
    let report = defect_report(4, 12)?;
    let path = Path::new(&output);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn records_all_twelve_pentagons_for_both_policies_and_every_aperture() {
        let report = defect_report(0, 0).unwrap();
        let populations = report["populations"].as_array().unwrap();
        assert_eq!(populations.len(), 8);
        for p in populations {
            assert_eq!(p["cells"].as_array().unwrap().len(), 12);
            for cell in p["cells"].as_array().unwrap() {
                assert_eq!(cell["degree"], 5);
                assert!(cell["ratio"].as_f64().unwrap() > 0.0);
                assert!(cell["error"].is_null());
            }
        }
    }
}
