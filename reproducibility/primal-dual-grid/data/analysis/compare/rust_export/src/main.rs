//! Raw unit-sphere geometry export for the zone-geometry comparison.
//!
//! Usage:
//!   compare-export export GRID LEVEL OUTDIR
//!   compare-export locate GRID LEVEL POINTS.f64 OUT.u64
//!
//! GRID is one of
//!   cpdg-a4          CPDG aperture 4 (default grid recipe, slice-dice), unit sphere
//!   mbd-analytic16   triangular MBD (src/dggs.rs Mbd) on the frequency-16 analytic pentakis base
//!   mbd-paper4       triangular MBD on the P R^4 M_s paper base
//!
//! `export` writes little-endian binaries: centers.f64 (N x 3), counts.u32 (N),
//! vertices.f64 (sum(counts) x 3, polygon order), lib_area.f64 (N, library
//! SphericalPolygon::area on the unit sphere) and meta.json.
//! `locate` reads N x 3 f64 unit vectors and writes N u64 zone ranks
//! (the grid's own point-to-zone lookup).
use catalan_dggs::{
    Vec3,
    geographic::Surface,
    native::{Family, Limits, NativeGrid, Zone, bulk::Threads},
};
use serde_json::json;
use std::{
    error::Error,
    fs::{self, File},
    io::{BufWriter, Read, Write},
    path::PathBuf,
    time::Instant,
};

fn grid(name: &str) -> Result<NativeGrid, Box<dyn Error>> {
    let sphere = Surface::Sphere { radius: 1.0 };
    let limits = Limits {
        max_zones: 100_000,
        max_visits: 1_000_000,
        max_sites: 2_000_000,
    };
    Ok(match name {
        // Same recipe as NativeGrid::default_grid(), but on the unit sphere.
        "cpdg-a4" => NativeGrid::primal_dual(Family::Hexagon4, sphere, limits)?,
        "mbd-analytic16" => NativeGrid::analytical(Family::Triangle, 16, sphere, limits, 100_000)?,
        "mbd-paper4" => NativeGrid::paper(4, sphere, limits, 100_000)?,
        _ => return Err(format!("unknown grid {name}").into()),
    })
}

fn write_f64(path: PathBuf, values: impl Iterator<Item = f64>) -> Result<(), Box<dyn Error>> {
    let mut w = BufWriter::new(File::create(path)?);
    for v in values {
        w.write_all(&v.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

fn export(name: &str, level: u8, out: PathBuf) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    fs::create_dir_all(&out)?;
    let g = grid(name)?;
    let count = g.count_zones(level)? as usize;
    let zones: Vec<Zone> = (0..count as u128)
        .map(|r| g.zone_at_rank(level, r))
        .collect::<Result<_, _>>()?;
    let centers = g.centers_bulk(&zones, Threads::Auto)?;
    let polygons = g.polygons_bulk(&zones, Threads::Auto)?;
    write_f64(out.join("centers.f64"), centers.iter().flat_map(|c| c.to_array()))?;
    let mut w = BufWriter::new(File::create(out.join("counts.u32"))?);
    for p in &polygons {
        w.write_all(&(p.vertices().len() as u32).to_le_bytes())?;
    }
    w.flush()?;
    write_f64(
        out.join("vertices.f64"),
        polygons.iter().flat_map(|p| p.vertices().iter().flat_map(|v| v.to_array())),
    )?;
    let areas: Vec<f64> = polygons.iter().map(|p| p.area()).collect();
    write_f64(out.join("lib_area.f64"), areas.iter().copied())?;
    let total: f64 = areas.iter().sum();
    let degrees: Vec<usize> = zones
        .iter()
        .map(|&z| g.neighbors(z).map(|n| n.len()))
        .collect::<Result<_, _>>()?;
    let pentagons = degrees.iter().filter(|&&d| d == 5).count();
    fs::write(
        out.join("meta.json"),
        serde_json::to_vec_pretty(&json!({
            "grid": name, "level": level, "count": count,
            "configuration_id": g.configuration_id(),
            "surface": "unit sphere (Surface::Sphere { radius: 1.0 })",
            "library_area_sum_sr": total,
            "library_closure_rel": total / (4.0 * std::f64::consts::PI) - 1.0,
            "degree5_count": pentagons,
            "vertex_count_histogram": histogram(&polygons.iter().map(|p| p.vertices().len()).collect::<Vec<_>>()),
            "export_seconds": start.elapsed().as_secs_f64(),
        }))?,
    )?;
    eprintln!(
        "{name} L{level}: {count} zones, closure {:.3e}, {:.1}s",
        total / (4.0 * std::f64::consts::PI) - 1.0,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn histogram(v: &[usize]) -> serde_json::Value {
    let mut m = std::collections::BTreeMap::new();
    for &x in v {
        *m.entry(x.to_string()).or_insert(0u64) += 1;
    }
    json!(m)
}

fn locate(name: &str, level: u8, points: PathBuf, out: PathBuf) -> Result<(), Box<dyn Error>> {
    let g = grid(name)?;
    let mut bytes = Vec::new();
    File::open(points)?.read_to_end(&mut bytes)?;
    let values: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let pts: Vec<Vec3> = values.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
    let zones = g.points_to_zones_bulk(level, &pts, Threads::Auto)?;
    let mut w = BufWriter::new(File::create(out)?);
    for z in zones {
        w.write_all(&(g.zone_rank(z)? as u64).to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("export") if a.len() == 5 => export(&a[2], a[3].parse()?, a[4].clone().into()),
        Some("locate") if a.len() == 6 => {
            locate(&a[2], a[3].parse()?, a[4].clone().into(), a[5].clone().into())
        }
        _ => Err("usage: compare-export export GRID LEVEL OUTDIR | locate GRID LEVEL POINTS OUT".into()),
    }
}
