//! Binary exports and bulk point-to-zone lookups for the real-data case
//! studies of the paper (default aperture-4 Catalan grid, WGS84 authalic).
//!
//! Usage:
//!   case_study_export grid OUTDIR LMIN LMAX VERTMAX
//!       centres (f64 xyz), areas (f64 sr), neighbour CSR (u32) per level;
//!       vertex rings (f32 xyz, CSR) for levels <= VERTMAX.
//!   case_study_export stencil OUTDIR L
//!       geometric parents stencil: rows = level-L zones, cols = level-(L-1)
//!       zones, values = exact spherical overlap areas (sr).
//!   case_study_export lookup POINTS LEVEL OUT THREADS
//!       POINTS: f64 (lon,lat) pairs in CRS84; OUT: u32 zone ranks.
//!   case_study_export raster NROWS NCOLS LEVEL OUT THREADS
//!       zone rank of every pixel centre of a global north-up lat/lon grid.
use catalan_dggs::{
    geographic::{Crs, Surface},
    native::{Family, HierarchyRelation, Limits, NativeGrid},
};
use std::{error::Error, fs, io::Write, path::PathBuf, time::Instant};

type R<T> = Result<T, Box<dyn Error>>;

fn grid() -> R<NativeGrid> {
    let limits = Limits {
        max_zones: 50_000_000,
        max_visits: 500_000_000,
        max_sites: 50_000_000,
    };
    Ok(NativeGrid::primal_dual(
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        limits,
    )?)
}

fn write<T: Copy>(path: PathBuf, data: &[T]) -> R<()> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    fs::File::create(path)?.write_all(bytes)?;
    Ok(())
}

fn lookup_all(g: &NativeGrid, pts: &[[f64; 2]], level: u8, threads: usize) -> R<Vec<u32>> {
    let mut out = vec![0u32; pts.len()];
    let chunk = pts.len().div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| -> R<()> {
        let mut handles = Vec::new();
        for (p, o) in pts.chunks(chunk).zip(out.chunks_mut(chunk)) {
            handles.push(s.spawn(move || -> Result<(), String> {
                let mut q = g.query();
                for (x, y) in p.iter().zip(o.iter_mut()) {
                    let v = Surface::Wgs84Authalic
                        .from_crs(Crs::Crs84, *x)
                        .map_err(|e| e.to_string())?;
                    let z = q.point_to_zone(v, level).map_err(|e| e.to_string())?;
                    *y = g.zone_rank(z).map_err(|e| e.to_string())? as u32;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| "thread panic")??;
        }
        Ok(())
    })?;
    Ok(out)
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().collect();
    let g = grid()?;
    match a.get(1).map(String::as_str) {
        Some("grid") => {
            let dir = PathBuf::from(&a[2]);
            fs::create_dir_all(&dir)?;
            let (lmin, lmax, vmax): (u8, u8, u8) = (a[3].parse()?, a[4].parse()?, a[5].parse()?);
            for level in lmin..=lmax {
                let t = Instant::now();
                let n = g.count_zones(level)? as usize;
                let mut q = g.query();
                let (mut c, mut ar) = (Vec::with_capacity(3 * n), Vec::with_capacity(n));
                let (mut no, mut ni) = (vec![0u32], Vec::with_capacity(6 * n));
                let (mut vo, mut vv) = (vec![0u32], Vec::new());
                for r in 0..n {
                    let z = g.zone_at_rank(level, r as u128)?;
                    c.extend_from_slice(&q.center(z)?.to_array());
                    let poly = q.polygon(z)?;
                    ar.push(poly.area());
                    for nb in g.neighbors(z)? {
                        ni.push(g.zone_rank(nb)? as u32);
                    }
                    no.push(ni.len() as u32);
                    if level <= vmax {
                        for v in poly.vertices() {
                            vv.extend_from_slice(&[v.x as f32, v.y as f32, v.z as f32]);
                        }
                        vo.push((vv.len() / 3) as u32);
                    }
                }
                let s: f64 = ar.iter().sum();
                write(dir.join(format!("L{level}_centers.f64")), &c)?;
                write(dir.join(format!("L{level}_areas.f64")), &ar)?;
                write(dir.join(format!("L{level}_nbr_off.u32")), &no)?;
                write(dir.join(format!("L{level}_nbr_idx.u32")), &ni)?;
                if level <= vmax {
                    write(dir.join(format!("L{level}_vert_off.u32")), &vo)?;
                    write(dir.join(format!("L{level}_verts.f32")), &vv)?;
                }
                println!(
                    "{{\"level\":{level},\"zones\":{n},\"area_closure\":{:e},\"seconds\":{:.3}}}",
                    s / (4.0 * std::f64::consts::PI) - 1.0,
                    t.elapsed().as_secs_f64()
                );
            }
        }
        Some("stencil") => {
            let dir = PathBuf::from(&a[2]);
            let level: u8 = a[3].parse()?;
            let t = Instant::now();
            let s = g.geometric_hierarchy_stencil(level, HierarchyRelation::Parents, None)?;
            let secs = t.elapsed().as_secs_f64();
            let rows: Vec<u32> = s.output_ranks.iter().map(|&r| r as u32).collect();
            let cols: Vec<u32> = s.input_ranks.iter().map(|&r| r as u32).collect();
            write(dir.join(format!("S{level}_rows.u32")), &rows)?;
            write(dir.join(format!("S{level}_cols.u32")), &cols)?;
            write(dir.join(format!("S{level}_off.u32")), &s.offsets)?;
            write(dir.join(format!("S{level}_idx.u32")), &s.indices)?;
            write(dir.join(format!("S{level}_w.f64")), &s.overlap_areas)?;
            println!(
                "{{\"level\":{level},\"rows\":{},\"nnz\":{},\"seconds\":{secs:.3}}}",
                rows.len(),
                s.indices.len()
            );
        }
        Some("lookup") => {
            let raw = fs::read(&a[2])?;
            let level: u8 = a[3].parse()?;
            let threads: usize = a[5].parse()?;
            let pts: Vec<[f64; 2]> = raw
                .chunks_exact(16)
                .map(|b| {
                    [
                        f64::from_le_bytes(b[..8].try_into().unwrap()),
                        f64::from_le_bytes(b[8..].try_into().unwrap()),
                    ]
                })
                .collect();
            let t = Instant::now();
            let out = lookup_all(&g, &pts, level, threads)?;
            let secs = t.elapsed().as_secs_f64();
            write(PathBuf::from(&a[4]), &out)?;
            println!(
                "{{\"level\":{level},\"points\":{},\"threads\":{threads},\"seconds\":{secs:.4}}}",
                pts.len()
            );
        }
        Some("raster") => {
            let (nr, nc): (usize, usize) = (a[2].parse()?, a[3].parse()?);
            let level: u8 = a[4].parse()?;
            let threads: usize = a[6].parse()?;
            let (dy, dx) = (180.0 / nr as f64, 360.0 / nc as f64);
            let mut pts = Vec::with_capacity(nr * nc);
            for i in 0..nr {
                let lat = 90.0 - (i as f64 + 0.5) * dy;
                for j in 0..nc {
                    pts.push([-180.0 + (j as f64 + 0.5) * dx, lat]);
                }
            }
            let t = Instant::now();
            let out = lookup_all(&g, &pts, level, threads)?;
            let secs = t.elapsed().as_secs_f64();
            write(PathBuf::from(&a[5]), &out)?;
            println!(
                "{{\"level\":{level},\"points\":{},\"threads\":{threads},\"seconds\":{secs:.4}}}",
                pts.len()
            );
        }
        _ => return Err("usage: see module documentation".into()),
    }
    Ok(())
}
