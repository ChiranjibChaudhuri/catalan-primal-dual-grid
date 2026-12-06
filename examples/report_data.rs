//! Export exhaustive geometric measurements for the technical report.
//! No core algorithm is reimplemented here: all cells, geometry and parents
//! come from the public library. Summary statistics are population statistics.
use catalan_dggs::{
    bim::BimCell,
    dggs::Mbd,
    hex_a3::{HexA3, HexCell},
    polyhedra::icosahedron,
};
use std::{
    error::Error,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0., 0.);
    for value in values {
        let y = value - c;
        let t = s + y;
        c = (t - s) - y;
        s = t;
    }
    s
}
fn summary(
    out: &mut impl Write,
    family: &str,
    w: u8,
    areas: &[f64],
    pentagons: usize,
) -> std::io::Result<()> {
    let total = sum(areas.iter().copied());
    let mean = total / areas.len() as f64;
    let variance = sum(areas.iter().map(|a| (a / mean - 1.).powi(2))) / areas.len() as f64;
    let expected = 4. * std::f64::consts::PI / areas.len() as f64;
    let min = areas.iter().copied().fold(f64::INFINITY, f64::min) / expected;
    let max = areas.iter().copied().fold(f64::NEG_INFINITY, f64::max) / expected;
    let closure = (total - 4. * std::f64::consts::PI).abs() / (4. * std::f64::consts::PI);
    writeln!(
        out,
        "{family},{w},{},{total:.17e},{mean:.17e},{:.17e},{min:.17e},{max:.17e},{pentagons},{closure:.17e}",
        areas.len(),
        100. * variance.sqrt()
    )
}
fn csv(root: &Path, name: &str, header: &str) -> Result<BufWriter<File>, Box<dyn Error>> {
    let mut f = BufWriter::new(File::create(root.join(name))?);
    writeln!(f, "{header}")?;
    Ok(f)
}
fn main() -> Result<(), Box<dyn Error>> {
    let arg = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "out/report-data/raw".to_string());
    let root = Path::new(&arg);
    fs::create_dir_all(root)?;
    let mut areas_csv = csv(
        root,
        "areas.csv",
        "family,resolution,cell_id,area_sr,degree",
    )?;
    let mut levels = csv(
        root,
        "levels.csv",
        "family,resolution,cells,total_area_sr,mean_area_sr,cv_pct,min_relative_area,max_relative_area,pentagons,relative_closure_error",
    )?;
    let mut geometry = csv(
        root,
        "geometry.csv",
        "family,resolution,cell_id,degree,corner,x,y,z",
    )?;
    let mut centers = csv(
        root,
        "centers.csv",
        "family,resolution,cell_id,degree,x,y,z",
    )?;
    let mut distortion = csv(
        root,
        "base_distortion.csv",
        "base_level,faces,vertices,max_radius_deg,max_anisotropy_excess_pct,max_normalized_areal_scale_excess_pct,base_area_cv_pct",
    )?;
    let mut counts = csv(
        root,
        "counts.csv",
        "resolution,triangle_cells,hex_pent_cells,pentagons",
    )?;
    let mut base_areas = csv(
        root,
        "base_refined_areas.csv",
        "base_level,face,cell_id,area_sr",
    )?;
    let mut base_comparison = csv(
        root,
        "base_comparison.csv",
        "base_level,base_faces,internal_resolution,cells,global_cv_pct,max_within_face_cv_pct,min_relative_area,max_relative_area",
    )?;
    let mut parents_csv = csv(
        root,
        "hex_parents.csv",
        "child_resolution,child_vertex,parent_resolution,parent_vertex",
    )?;
    let base = icosahedron();
    let mbd = Mbd::new(base.clone())?;
    let hex = HexA3::new(base)?;
    let mut triangle_cells: Vec<_> = (0..20)
        .map(|face| BimCell {
            face,
            resolution: 0,
            a: 0,
            b: 0,
            c: 0,
        })
        .collect();
    for w in 0..=6 {
        let mut areas = Vec::with_capacity(triangle_cells.len());
        for &cell in &triangle_cells {
            let area = mbd.area(cell)?;
            assert!(area > 0. && area.is_finite());
            areas.push(area);
            let id = format!("{}:{}:{}:{}:{}", cell.face, w, cell.a, cell.b, cell.c);
            writeln!(areas_csv, "triangle,{w},{id},{area:.17e},3")?;
            if w == 2 {
                let p = mbd.center(cell)?;
                writeln!(
                    centers,
                    "triangle,{w},{id},3,{:.17e},{:.17e},{:.17e}",
                    p.x, p.y, p.z
                )?;
                for (i, p) in mbd.vertices(cell)?.iter().enumerate() {
                    writeln!(
                        geometry,
                        "triangle,{w},{id},3,{i},{:.17e},{:.17e},{:.17e}",
                        p.x, p.y, p.z
                    )?;
                }
            }
        }
        summary(&mut levels, "triangle", w, &areas, 0)?;
        if w < 6 {
            triangle_cells = triangle_cells
                .into_iter()
                .flat_map(|c| c.children().unwrap())
                .collect();
        }

        let level = hex.materialize(w, 10000)?;
        let mut areas = Vec::with_capacity(level.cell_count() as usize);
        let mut pentagons = 0;
        for vertex in 0..level.cell_count() {
            let cell = HexCell {
                resolution: w,
                vertex,
            };
            let degree = hex.neighbors(cell)?.len();
            if degree == 5 {
                pentagons += 1;
            } else {
                assert_eq!(degree, 6);
            }
            let area = level.area(cell)?;
            assert!(area > 0. && area.is_finite());
            areas.push(area);
            writeln!(areas_csv, "hex,{w},{vertex},{area:.17e},{degree}")?;
            if w == 1 || w == 2 {
                let p = level.center(cell)?;
                writeln!(
                    centers,
                    "hex,{w},{vertex},{degree},{:.17e},{:.17e},{:.17e}",
                    p.x, p.y, p.z
                )?;
                for (i, p) in level.boundary(cell)?.iter().enumerate() {
                    writeln!(
                        geometry,
                        "hex,{w},{vertex},{degree},{i},{:.17e},{:.17e},{:.17e}",
                        p.x, p.y, p.z
                    )?;
                }
            }
        }
        assert_eq!(pentagons, 12);
        summary(&mut levels, "hex", w, &areas, pentagons)?;
        let mesh = level.primal_mesh();
        let mut radius = 0f64;
        let mut face_areas = Vec::with_capacity(mesh.faces().len());
        for f in 0..mesh.faces().len() as u32 {
            let [a, b, c] = mesh.face_vertices(f).unwrap();
            let normal = (b - a).cross(c - a).normalize();
            for v in [a, b, c] {
                radius = radius.max(normal.cross(v).length().atan2(normal.dot(v)));
            }
            face_areas.push(catalan_dggs::mesh::signed_triangle_area([a, b, c]));
        }
        let mean = sum(face_areas.iter().copied()) / face_areas.len() as f64;
        let cv = (sum(face_areas.iter().map(|a| (a / mean - 1.).powi(2)))
            / face_areas.len() as f64)
            .sqrt()
            * 100.;
        let sec = 1. / radius.cos();
        writeln!(
            distortion,
            "{w},{},{},{:.17e},{:.17e},{:.17e},{cv:.17e}",
            mesh.faces().len(),
            mesh.vertices().len(),
            radius.to_degrees(),
            100. * (sec - 1.),
            100. * (sec.powi(3) - 1.)
        )?;
        let refined = Mbd::new(mesh.clone())?;
        let mut refined_areas = Vec::new();
        let mut max_local_cv = 0f64;
        for face in 0..mesh.faces().len() as u32 {
            let root = BimCell {
                face,
                resolution: 0,
                a: 0,
                b: 0,
                c: 0,
            };
            let cells: Vec<_> = root
                .children()?
                .into_iter()
                .flat_map(|c| c.children().unwrap())
                .collect();
            let local: Vec<_> = cells.iter().map(|&c| refined.area(c).unwrap()).collect();
            let local_mean = sum(local.iter().copied()) / local.len() as f64;
            let local_cv = (sum(local.iter().map(|a| (a / local_mean - 1.).powi(2)))
                / local.len() as f64)
                .sqrt()
                * 100.;
            max_local_cv = max_local_cv.max(local_cv);
            for (cell, area) in cells.iter().zip(&local) {
                writeln!(
                    base_areas,
                    "{w},{face},{}:{}:{}:{},{area:.17e}",
                    cell.resolution, cell.a, cell.b, cell.c
                )?;
            }
            refined_areas.extend(local);
        }
        let refined_mean = sum(refined_areas.iter().copied()) / refined_areas.len() as f64;
        let global_cv = (sum(refined_areas
            .iter()
            .map(|a| (a / refined_mean - 1.).powi(2)))
            / refined_areas.len() as f64)
            .sqrt()
            * 100.;
        let min = refined_areas.iter().copied().fold(f64::INFINITY, f64::min) / refined_mean;
        let max = refined_areas
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            / refined_mean;
        writeln!(
            base_comparison,
            "{w},{},2,{},{global_cv:.17e},{max_local_cv:.17e},{min:.17e},{max:.17e}",
            mesh.faces().len(),
            refined_areas.len()
        )?;
    }
    for w in 0..=8 {
        writeln!(
            counts,
            "{w},{},{},12",
            20u64 * 4u64.pow(w as u32),
            hex.cell_count(w)?
        )?;
    }
    let child = HexCell {
        resolution: 2,
        vertex: 32,
    };
    for parent in hex.parents(child)? {
        writeln!(parents_csv, "2,32,{},{}", parent.resolution, parent.vertex)?;
    }
    for writer in [
        &mut areas_csv,
        &mut levels,
        &mut geometry,
        &mut centers,
        &mut distortion,
        &mut counts,
        &mut parents_csv,
        &mut base_areas,
        &mut base_comparison,
    ] {
        writer.flush()?;
    }
    println!(
        "Exported exhaustive levels 0-6, geometric illustrations and counts to {}",
        root.display()
    );
    Ok(())
}
