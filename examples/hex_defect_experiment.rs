//! Targeted defect measurements; failures are explicit per-cell records.
use catalan_dggs::{
    analytic_base::paper_pentakis_base,
    hex_a3::{Aperture, HexA3, HexCell, HexGeometry},
    hex_metric::HexQuery,
};
use serde_json::json;
use std::{collections::BTreeMap, error::Error, path::Path};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    let k: u8 = args.get(1).map(|x| x.parse()).transpose()?.unwrap_or(4);
    let output = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("experiments/hex-finalization/baseline-defects.json");
    let geometry=match args.get(3).map(String::as_str).unwrap_or("legacy") {
        "legacy"=>HexGeometry::Interpolating,
        #[cfg(feature = "experimental-pentagon-calibration")]
        "balanced"=>HexGeometry::BalancedPentagons,
        "intrinsic"=>HexGeometry::Intrinsic,_=>return Err("policy must be legacy or intrinsic; balanced requires experimental-pentagon-calibration".into())
    };
    let mesh = paper_pentakis_base(k, 16000)?;
    let mut degree = vec![0; mesh.vertices().len()];
    for f in mesh.faces() {
        for &v in f {
            degree[v as usize] += 1;
        }
    }
    let defects: Vec<_> = degree
        .iter()
        .enumerate()
        .filter_map(|(v, &n)| (n == 5).then_some(v as u64))
        .collect();
    assert_eq!(defects.len(), 12);
    let mut populations = Vec::new();
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let grid = HexA3::with_aperture(mesh.clone(), aperture)?.with_geometry(geometry)?;
        for level in 0..=8 {
            let count = grid.cell_count(level)?;
            let mut rings: BTreeMap<u64, u8> = defects.iter().map(|&v| (v, 0)).collect();
            // Retain every previous defect-ring generator: at fine levels
            // these are far outside the current two-ring neighborhood.
            for old_level in 0..level {
                for &vertex in &defects {
                    for neighbor in grid.neighbors(HexCell {
                        resolution: old_level,
                        vertex,
                    })? {
                        rings.entry(neighbor.vertex).or_insert(0);
                    }
                }
            }
            for ring in 1..=2 {
                let previous: Vec<_> = rings
                    .iter()
                    .filter_map(|(&v, &r)| (r == ring - 1).then_some(v))
                    .collect();
                for v in previous {
                    for neighbor in grid.neighbors(HexCell {
                        resolution: level,
                        vertex: v,
                    })? {
                        rings.entry(neighbor.vertex).or_insert(ring);
                    }
                }
            }
            let mut query = HexQuery::new(&grid, 1_000_000);
            let mut cells = Vec::new();
            for (vertex, ring) in rings {
                let cell = HexCell {
                    resolution: level,
                    vertex,
                };
                let ratio = match query.area(cell) {
                    Ok(area) => area * count as f64 / (4.0 * std::f64::consts::PI),
                    Err(error) => {
                        cells.push(json!({"vertex":vertex,"ring":ring,"error":error.to_string()}));
                        continue;
                    }
                };
                let born = (0..=level)
                    .find(|&w| vertex < grid.cell_count(w).unwrap())
                    .unwrap();
                cells.push(json!({"vertex":vertex,"ring":ring,"born":born,"degree":grid.neighbors(cell)?.len(),"ratio":ratio}));
            }
            let pent: Vec<_> = cells
                .iter()
                .filter(|x| x["degree"] == 5)
                .map(|x| x["ratio"].as_f64().unwrap())
                .collect();
            let min = cells
                .iter()
                .filter_map(|x| x["ratio"].as_f64())
                .fold(f64::INFINITY, f64::min);
            let errors = cells.iter().filter(|x| x.get("error").is_some()).count();
            eprintln!(
                "k={k} aperture={} level={level} pent={:.9} neighborhood_min={min:.9} errors={errors}",
                aperture.ratio(),
                pent.iter().sum::<f64>() / 12.0
            );
            populations.push(json!({"aperture":aperture.ratio(),"level":level,"count":count.to_string(),"evaluated_sites":query.evaluated_sites(),"errors":errors,"cells":cells}));
        }
    }
    let path = Path::new(output);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(
        path,
        serde_json::to_vec_pretty(
            &json!({"schema":"hex-defects-v2","base_refinements":k,"policy":format!("{geometry:?}"),"selection":"all twelve pentagons, every preceding pentagon-ring generator, and graph distance at most two from that lineage","populations":populations}),
        )?,
    )?;
    Ok(())
}
