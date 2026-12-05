//! Reproducible native capability fixtures and independent-moment inputs.
use catalan_dggs::{
    Vec3,
    analytic_base::paper_pentakis_base,
    geographic::Surface,
    hex_a3::HexGeometry,
    native::{Family, Limits, NativeGrid},
    spherical::SphericalPolygon,
};
use serde_json::{Value, json};
use std::{error::Error, path::Path};
fn polygon_case(label: String, polygon: &SphericalPolygon) -> Result<Value, Box<dyn Error>> {
    Ok(
        json!({"label":label,"vertices":polygon.vertices().iter().map(|p|p.to_array()).collect::<Vec<_>>(),"area":polygon.area(),"perimeter":polygon.perimeter(),"moment":polygon.first_moment()?.to_array(),"area_centroid":polygon.area_centroid()?.to_array()}),
    )
}
fn main() -> Result<(), Box<dyn Error>> {
    if env!("CARGO_PKG_VERSION") != "0.3.0" {
        return Err("This is the frozen v0.3 snapshot runner. Extract output/catalan_native_capabilities_v0.3.0.zip (historical archive, not included in this repository) to reproduce it.".into());
    }
    let output = std::env::args()
        .nth(1)
        .unwrap_or("experiments/native-capabilities-v0.3/snapshot.json".into());
    let mut cases = vec![polygon_case(
        "unit octant".into(),
        &SphericalPolygon::new(vec![Vec3::X, Vec3::Y, Vec3::Z])?,
    )?];
    cases.push(polygon_case(
        "axis-aligned h=1e-90".into(),
        &SphericalPolygon::new(vec![
            Vec3::X,
            Vec3::new(1.0, 1e-90, 0.0),
            Vec3::new(1.0, 0.0, 1e-90),
        ])?,
    )?);
    let e = 1e-6_f64;
    cases.push(polygon_case(
        "long nearly antipodal edge".into(),
        &SphericalPolygon::new(vec![Vec3::X, Vec3::new(-e.cos(), e.sin(), 0.0), Vec3::Z])?,
    )?);
    let p = Vec3::new(1.0, 2.0, 3.0).normalize();
    let u = p.cross(Vec3::X).normalize();
    let v = p.cross(u);
    for h in [1e-2, 1e-4, 1e-6, 1e-9] {
        cases.push(polygon_case(
            format!("rotated asymmetric h={h}"),
            &SphericalPolygon::new(vec![
                p,
                (p + 3.0 * h * u).normalize(),
                (p + h * v).normalize(),
            ])?,
        )?);
    }
    let base = paper_pentakis_base(1, 240)?;
    let mut audits = Vec::new();
    for family in [
        Family::Triangle,
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
    ] {
        let grid = NativeGrid::new(
            base.clone(),
            family,
            Surface::Sphere { radius: 1.0 },
            Limits::default(),
        )?;
        let grid = if family == Family::Triangle {
            grid
        } else {
            grid.with_hex_geometry(HexGeometry::Intrinsic)?
        };
        for level in [1, 4, grid.max_level()] {
            let count = grid.count_zones(level)?;
            for rank in [0, count / 3, count - 1] {
                let zone = grid.zone_at_rank(level, rank)?;
                cases.push(polygon_case(
                    format!("{family:?} level={level} rank={rank}"),
                    &grid.polygon(zone)?,
                )?);
            }
        }
        for level in [0, 1, 2] {
            let r = grid.validate_level(level)?;
            audits.push(json!({"family":format!("{family:?}"),"level":level,"zones":r.checked_zones.to_string(),"pentagons":r.pentagons.to_string(),"mean_ratio":r.area.mean_ratio,"cv":r.area.cv,"min_ratio":r.area.min_ratio,"max_ratio":r.area.max_ratio,"area_closure":r.area_closure_residual,"minimum_delaunay_margin":r.min_delaunay_margin}));
        }
    }
    let grid = NativeGrid::new(
        base,
        Family::Hexagon,
        Surface::Sphere { radius: 1.0 },
        Limits::default(),
    )?
    .with_hex_geometry(HexGeometry::Intrinsic)?;
    let origin = grid.zone_at_rank(2, 0)?;
    let target = grid.grid_ring(origin, 3)?[0];
    let path = grid.shortest_path(origin, target)?;
    let topology = json!({"origin":grid.text_id(origin)?,"disk_radius_3_count":grid.grid_disk(origin,3)?.len(),"ring_radius_3_count":grid.grid_ring(origin,3)?.len(),"distance":grid.grid_distance(origin,target)?,"path":path.into_iter().map(|z|grid.text_id(z)).collect::<Result<Vec<_>,_>>()?});
    let path = Path::new(&output);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(
        path,
        serde_json::to_vec_pretty(
            &json!({"version":env!("CARGO_PKG_VERSION"),"surface":"unit sphere","centroid_definition":"normalized surface first moment","polygon_cases":cases,"complete_level_audits":audits,"topology":topology}),
        )?,
    )?;
    println!(
        "{} polygon fixtures, {} complete audits written to {}",
        cases.len(),
        audits.len(),
        path.display()
    );
    Ok(())
}
