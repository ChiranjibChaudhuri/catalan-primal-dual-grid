//! Reproducible native geometry for the CPDG manuscript (no alternate tessellation).
use catalan_dggs::{
    Vec3,
    geographic::Surface,
    native::{Family, Limits, NativeGrid},
};
use serde_json::json;
use std::{error::Error, fs, path::PathBuf};

fn main() -> Result<(), Box<dyn Error>> {
    let output = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: cpdg_export OUTPUT_DIRECTORY")?;
    fs::create_dir_all(&output)?;
    for (aperture, family) in [
        (3, Family::Hexagon),
        (4, Family::Hexagon4),
        (7, Family::Hexagon7),
        (13, Family::Hexagon13),
    ] {
        let grid =
            NativeGrid::primal_dual(family, Surface::Sphere { radius: 1.0 }, Limits::default())?;
        let mut query = grid.query();
        for level in 0..=if aperture == 4 { 4 } else { 2 } {
            let count = grid.count_zones(level)?;
            let mut cells = Vec::new();
            let mut sum = 0.0;
            for rank in 0..count {
                let zone = grid.zone_at_rank(level, rank)?;
                let polygon = query.polygon(zone)?;
                let area = polygon.area();
                sum += area;
                cells.push(json!({"rank":rank as u64,"id":grid.text_id(zone)?,
                    "center":query.center(zone)?.to_array(),"degree":grid.neighbors(zone)?.len(),
                    "area":area,"vertices":polygon.vertices().iter().map(|v|v.to_array()).collect::<Vec<_>>(),
                    "neighbors":grid.neighbors(zone)?.into_iter().map(|z|grid.zone_rank(z).map(|r|r as u64)).collect::<Result<Vec<_>,_>>()?}));
            }
            if (sum / (4.0 * std::f64::consts::PI) - 1.0).abs() > 1e-9 {
                return Err("native area closure failed".into());
            }
            let document = json!({"metadata":{"aperture":aperture,"level":level,"count":count as u64,
                "configuration":grid.configuration_id(),"policy":"slice-dice-primal-v1","surface":"unit-sphere",
                "geometry":"native prescribed circumcenter rings","area_steradians":sum},"cells":cells});
            fs::write(
                output.join(format!("native-a{aperture}-l{level}.json")),
                serde_json::to_vec(&document)?,
            )?;
            eprintln!(
                "A{aperture} L{level}: {count} native cells, closure {:.3e}",
                sum / (4.0 * std::f64::consts::PI) - 1.0
            );
        }
    }
    // A declared, deterministic overlap demonstration; no observed GIS data.
    let grid = NativeGrid::primal_dual(
        Family::Hexagon4,
        Surface::Sphere { radius: 1.0 },
        Limits::default(),
    )?;
    let parent = grid
        .query()
        .point_to_zone(Vec3::new(1.0, 0.4, 0.3).normalize(), 1)?;
    let parent_polygon = grid.polygon(parent)?;
    let mut children = Vec::new();
    for child in grid.subzones(parent, 1)? {
        let polygon = grid.polygon(child)?;
        children.push(
            json!({"rank":grid.zone_rank(child)? as u64,"id":grid.text_id(child)?,
            "overlap":parent_polygon.intersection_area(&polygon),"area":polygon.area()}),
        );
    }
    fs::write(
        output.join("overlap-a4-l1-l2.json"),
        serde_json::to_vec_pretty(&json!({
        "parent_rank":grid.zone_rank(parent)? as u64,"parent_id":grid.text_id(parent)?,
        "parent_area":parent_polygon.area(),"children":children,
        "scope":"deterministic algorithm demonstration, not observed data"}))?,
    )?;
    Ok(())
}
