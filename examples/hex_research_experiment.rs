//! Complete finite-level geometry checks and paired deeper samples.
use catalan_dggs::{
    analytic_base::paper_pentakis_base,
    hex_a3::{Aperture, HexA3, HexCell, HexGeometry},
    hex_metric::{HexQuery, circumcenter},
    mesh::signed_triangle_area,
};
use serde_json::{Value, json};
use std::{
    error::Error,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

fn stats(values: &[f64]) -> Value {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let cv = (values
        .iter()
        .map(|&x| (x / mean - 1.0).powi(2))
        .sum::<f64>()
        / values.len() as f64)
        .sqrt();
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let quantiles: Vec<_> = [0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0]
        .into_iter()
        .map(|p| sorted[(p * (sorted.len() - 1) as f64).round() as usize])
        .collect();
    json!({"n":values.len(),"mean":mean,"cv":cv,"quantiles":quantiles,"quantile_probabilities":[0,0.001,0.01,0.5,0.99,0.999,1]})
}
fn full(grid: &HexA3, k: u8, w: u8, folder: &Path) -> Result<Value, Box<dyn Error>> {
    let started = Instant::now();
    let n = grid.cell_count(w)? as usize;
    let nf = grid.face_count(w)?;
    let mut q = HexQuery::new(grid, n + 1);
    let vertices: Vec<_> = (0..n as u64)
        .map(|vertex| {
            q.center(HexCell {
                resolution: w,
                vertex,
            })
        })
        .collect::<Result<_, _>>()?;
    let faces: Vec<_> = (0..nf)
        .map(|f| grid.face_vertices(w, f))
        .collect::<Result<_, _>>()?;
    let centers: Vec<_> = faces
        .iter()
        .map(|f| circumcenter(f.map(|v| vertices[v as usize])))
        .collect::<Result<_, _>>()?;
    let mut areas = vec![0.0; n];
    let mut degree = vec![0; n];
    let mut primal_area = 0.0;
    let mut margin = f64::INFINITY;
    let mut invalid = 0;
    for (f, face) in faces.iter().enumerate() {
        primal_area += signed_triangle_area(face.map(|v| vertices[v as usize]));
        let radius = (centers[f] - vertices[face[0] as usize]).length_squared();
        for (i, &vertex) in face.iter().enumerate() {
            let (g, j) = grid.face_neighbor(w, f as u64, (i + 2) % 3)?;
            let opposite = vertices[faces[g as usize][j] as usize];
            let other = (centers[f] - opposite).length_squared();
            let m = (other - radius) / (other + radius);
            margin = margin.min(m);
            if m <= 256.0 * f64::EPSILON {
                invalid += 1;
            }
            let v = vertex as usize;
            areas[v] += signed_triangle_area([vertices[v], centers[g as usize], centers[f]]);
            degree[v] += 1;
        }
    }
    let ideal = 4.0 * std::f64::consts::PI / n as f64;
    let ratios: Vec<_> = areas.iter().map(|x| x / ideal).collect();
    let pent: Vec<_> = ratios
        .iter()
        .zip(&degree)
        .filter_map(|(&x, &d)| (d == 5).then_some(x))
        .collect();
    let hex: Vec<_> = ratios
        .iter()
        .zip(&degree)
        .filter_map(|(&x, &d)| (d == 6).then_some(x))
        .collect();
    assert_eq!(pent.len(), 12);
    assert_eq!(pent.len() + hex.len(), n);
    let min_vertex = (0..n)
        .min_by(|&a, &b| ratios[a].total_cmp(&ratios[b]))
        .unwrap();
    let policy = policy_name(grid.geometry());
    let stem = format!("{policy}-k{k}-a{}-w{w}", grid.aperture().ratio());
    let mut raw = BufWriter::new(File::create(folder.join(format!("{stem}.csv")))?);
    writeln!(raw, "vertex,degree,area_ratio")?;
    for v in 0..n {
        writeln!(raw, "{v},{},{:.17}", degree[v], ratios[v])?;
    }
    raw.flush()?;
    if (k == 2 && w == 1) || (k == 4 && w == 1) || (k == 0 && w == 2) {
        fs::write(
            folder.join(format!("{stem}-mesh.json")),
            serde_json::to_vec(
                &json!({"vertices":vertices.iter().map(|p|p.to_array()).collect::<Vec<_>>(),"faces":faces,"area_ratios":ratios}),
            )?,
        )?;
    }
    // Independent public sparse boundary path for selected cells.
    for vertex in [0, n / 3, n / 2, n - 1, min_vertex] {
        let sparse = q.area(HexCell {
            resolution: w,
            vertex: vertex as u64,
        });
        if invalid == 0 {
            assert!((sparse? / areas[vertex] - 1.0).abs() < 2e-9);
        }
    }
    let result = json!({"base_refinements":k,"aperture":grid.aperture().ratio(),"level":w,"policy":policy,"domain":"complete population","all":stats(&ratios),"hexagons":stats(&hex),"pentagons":stats(&pent),"min_vertex":min_vertex,"invalid_or_nonstrict_directed_edges":invalid,"min_delaunay_margin":margin,"primal_area_residual":primal_area-4.0*std::f64::consts::PI,"dual_area_residual":areas.iter().sum::<f64>()-4.0*std::f64::consts::PI,"elapsed_seconds":started.elapsed().as_secs_f64(),"raw_csv":format!("{stem}.csv")});
    eprintln!(
        "{stem} n={n} cv={:.7} min={:.7} max={:.7} invalid={invalid}",
        result["all"]["cv"].as_f64().unwrap(),
        result["all"]["quantiles"][0].as_f64().unwrap(),
        result["all"]["quantiles"][6].as_f64().unwrap()
    );
    Ok(result)
}
fn sampled(grid: &HexA3, w: u8, folder: &Path) -> Result<Value, Box<dyn Error>> {
    let n = grid.cell_count(w)?;
    let mut values = Vec::new();
    let mut errors = Vec::new();
    let policy = policy_name(grid.geometry());
    let stem = format!("{policy}-k4-a{}-w{w}-samples", grid.aperture().ratio());
    let mut raw = BufWriter::new(File::create(folder.join(format!("{stem}.csv")))?);
    writeln!(raw, "seed,vertex,area_ratio,error")?;
    for initial in [
        0x35ae8621f4938dd1u64,
        0x6e12b74f931c850du64,
        0x941a5bd3a7e8c621u64,
    ] {
        let mut seed = initial;
        for _ in 0..2000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let vertex = seed % n;
            let mut q = HexQuery::new(grid, 100_000);
            match q.area(HexCell {
                resolution: w,
                vertex,
            }) {
                Ok(area) => {
                    let r = area * n as f64 / (4.0 * std::f64::consts::PI);
                    values.push(r);
                    writeln!(raw, "{initial},{vertex},{r:.17},")?;
                }
                Err(e) => {
                    writeln!(raw, "{initial},{vertex},,{e}")?;
                    errors.push(json!({"seed":initial.to_string(),"vertex":vertex.to_string(),"error":e.to_string()}));
                }
            }
        }
    }
    raw.flush()?;
    eprintln!("{stem} cv={} errors={}", stats(&values)["cv"], errors.len());
    Ok(
        json!({"base_refinements":4,"aperture":grid.aperture().ratio(),"level":w,"policy":policy,"domain":"three independent fixed seeds, 2000 IDs each, with replacement","requested":6000,"successful":values.len(),"errors":errors,"statistics_conditional_on_success":stats(&values),"raw_csv":format!("{stem}.csv")}),
    )
}
fn policy_name(geometry: HexGeometry) -> &'static str {
    match geometry {
        HexGeometry::Interpolating => "legacy",
        HexGeometry::Intrinsic => "intrinsic",
        HexGeometry::SliceDice => "slice-dice",
        HexGeometry::SmoothCatalan => "smooth-catalan",
        #[cfg(feature = "experimental-pentagon-calibration")]
        HexGeometry::BalancedPentagons => "balanced",
    }
}
fn main() -> Result<(), Box<dyn Error>> {
    let root = std::env::args()
        .nth(1)
        .unwrap_or("experiments/hex-finalization".into());
    let root = Path::new(&root);
    let raw = root.join("raw");
    fs::create_dir_all(&raw)?;
    let mode = std::env::args().nth(2).unwrap_or_default();
    if !["", "intrinsic", "holdout"].contains(&mode.as_str()) {
        return Err("mode must be intrinsic or holdout".into());
    }
    let intrinsic_only = !mode.is_empty();
    let policies = if intrinsic_only {
        vec![HexGeometry::Intrinsic]
    } else {
        #[cfg(feature = "experimental-pentagon-calibration")]
        {
            vec![HexGeometry::Interpolating, HexGeometry::BalancedPentagons]
        }
        #[cfg(not(feature = "experimental-pentagon-calibration"))]
        {
            vec![HexGeometry::Interpolating]
        }
    };
    let mut complete = Vec::new();
    let mut samples = Vec::new();
    let base_levels = if mode == "holdout" {
        vec![1, 3]
    } else {
        vec![0, 2, 4]
    };
    for k in base_levels {
        let base = paper_pentakis_base(k, 16_000)?;
        for aperture in [
            Aperture::Three,
            Aperture::Four,
            Aperture::Seven,
            Aperture::Thirteen,
        ] {
            for &geometry in &policies {
                let grid = HexA3::with_aperture(base.clone(), aperture)?.with_geometry(geometry)?;
                let max = match (k, aperture) {
                    (0, Aperture::Three) => 6,
                    (0, Aperture::Four) => 5,
                    (0, _) => 3,
                    (2, Aperture::Three) => 4,
                    (2, Aperture::Four) => 3,
                    (2, _) => 2,
                    (4, Aperture::Three) => 3,
                    (4, Aperture::Four | Aperture::Seven) => 2,
                    (4, _) => 1,
                    (1 | 3, Aperture::Three) => 4,
                    (1 | 3, Aperture::Four) => 3,
                    (1 | 3, _) => 2,
                    _ => unreachable!(),
                };
                for w in 0..=max {
                    complete.push(full(&grid, k, w, &raw)?);
                }
                if k == 4 {
                    for w in [4, 6, 8] {
                        samples.push(sampled(&grid, w, &raw)?);
                    }
                }
                fs::write(
                    root.join(if mode == "holdout" {
                        "measurements-holdout.json"
                    } else if intrinsic_only {
                        "measurements-intrinsic.json"
                    } else {
                        "measurements.json"
                    }),
                    serde_json::to_vec_pretty(
                        &json!({"schema":"hex-research-v1","kind":"exploratory computational experiments","complete":complete,"samples":samples}),
                    )?,
                )?;
            }
        }
    }
    Ok(())
}
