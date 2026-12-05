//! Export the current Catalan-based implementation for report figures and audit.
use catalan_dggs::{
    Vec3,
    analytic_base::paper_pentakis_base,
    bim::BimCell,
    geographic::Surface,
    hex_a3::{Aperture, HexA3, HexCell},
    hex_metric::HexQuery,
    lookup::FaceLocator,
    mesh::{TriMesh, signed_triangle_area},
    native::{Family, Limits, NativeGrid, Zone},
};
use serde_json::{Value, json};
use std::{
    f64::consts::{FRAC_PI_2, PI, TAU},
    path::PathBuf,
};

#[derive(Clone)]
struct Stats {
    n: u64,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
    sum: f64,
}
impl Stats {
    fn new() -> Self {
        Self {
            n: 0,
            mean: 0.,
            m2: 0.,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            sum: 0.,
        }
    }
    fn add(&mut self, x: f64) {
        assert!(x.is_finite());
        self.n += 1;
        let d = x - self.mean;
        self.mean += d / self.n as f64;
        self.m2 += d * (x - self.mean);
        self.min = self.min.min(x);
        self.max = self.max.max(x);
        self.sum += x;
    }
    fn value(&self) -> Value {
        let var = self.m2 / self.n as f64;
        json!({"evaluated":self.n,"mean":self.mean,"std_population":var.sqrt(),"std_sample":(self.m2/(self.n-1).max(1) as f64).sqrt(),"cv":var.sqrt()/self.mean,"min":self.min,"max":self.max,"rmse_one":(var+(self.mean-1.).powi(2)).sqrt(),"rms_zero":(var+self.mean*self.mean).sqrt(),"sum":self.sum})
    }
}
fn stats(v: &[f64]) -> Value {
    let mut s = Stats::new();
    for &x in v {
        s.add(x);
    }
    s.value()
}
fn compact(p: [Vec3; 3]) -> f64 {
    let ar = signed_triangle_area(p);
    let perimeter = [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])]
        .into_iter()
        .map(|(a, b)| a.cross(b - a).length().atan2(a.dot(b)))
        .sum::<f64>();
    (4. * PI * ar - ar * ar).sqrt() / perimeter / 0.8245737
}
fn mesh_value(m: &TriMesh) -> Value {
    json!({"vertices":m.vertices().iter().map(|p|p.to_array()).collect::<Vec<_>>(),"faces":m.faces()})
}
fn polygon_value(g: &NativeGrid, z: Zone) -> Value {
    json!({"id":g.zone_rank(z).unwrap().to_string(),"center":g.center(z).unwrap().to_array(),"vertices":g.polygon(z).unwrap().vertices().iter().map(|p|p.to_array()).collect::<Vec<_>>()})
}
fn main() {
    let path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("report/current/data/snapshot.json"));
    let mut bases = Vec::new();
    let mut metrics = Vec::new();
    for k in 0..=4u8 {
        let mesh = paper_pentakis_base(k, 16_000).unwrap();
        let n = mesh.faces().len();
        let ratios: Vec<_> = mesh
            .faces()
            .iter()
            .map(|f| {
                signed_triangle_area(f.map(|i| mesh.vertices()[i as usize])) * n as f64 / (4. * PI)
            })
            .collect();
        let compactness: Vec<_> = mesh
            .faces()
            .iter()
            .map(|f| compact(f.map(|i| mesh.vertices()[i as usize])))
            .collect();
        bases.push(json!({"k":k,"faces":n,"vertices":mesh.vertices().len(),"area":stats(&ratios),"compactness":stats(&compactness),"area_ratios":ratios,"compactness_values":compactness,"geometry":mesh_value(&mesh)}));
        let mut areas5 = Stats::new();
        let mut areas6 = Stats::new();
        let mut angles = Stats::new();
        let mut comp_matched = Stats::new();
        let mut comp8 = Stats::new();
        let mut per_level = vec![Stats::new(); 9];
        for f in 0..n / 60 {
            let base = mesh.face_vertices(f as u32).unwrap();
            let normal = (base[1] - base[0]).cross(base[2] - base[0]).normalize();
            let mut cells = vec![BimCell {
                face: f as u32,
                resolution: 0,
                a: 0,
                b: 0,
                c: 0,
            }];
            for w in 0..=8u8 {
                for &cell in &cells {
                    let p = cell.spherical_vertices(base).unwrap();
                    let ratio =
                        signed_triangle_area(p) * n as f64 * 4f64.powi(w.into()) / (4. * PI);
                    per_level[w as usize].add(ratio);
                    if w <= 5 {
                        areas5.add(ratio);
                    }
                    if w <= 6 {
                        areas6.add(ratio);
                    }
                    let c = compact(p);
                    comp8.add(c);
                    if w <= 6 - k {
                        comp_matched.add(c);
                    }
                    if w == 6 {
                        let verts = cell.planar_vertices().unwrap();
                        let b: [f64; 3] =
                            std::array::from_fn(|i| verts.iter().map(|p| p[i]).sum::<f64>() / 3.);
                        let center = (base[0] * b[0] + base[1] * b[1] + base[2] * b[2]).normalize();
                        let cos = normal.dot(center).clamp(-1., 1.);
                        angles.add(2. * ((1. - cos) / (1. + cos)).asin());
                    }
                }
                if w < 8 {
                    cells = cells.iter().flat_map(|c| c.children().unwrap()).collect();
                }
            }
        }
        metrics.push(json!({"k":k,"symmetry_multiplier":60,"area_levels_0_5":areas5.value(),"area_levels_0_6":areas6.value(),"angle_level_6":angles.value(),"compactness_levels_0_to_6_minus_k":comp_matched.value(),"compactness_levels_0_8":comp8.value(),"per_level_area":per_level.iter().map(Stats::value).collect::<Vec<_>>()}));
        eprintln!("base and triangular metrics k={k} done");
    }
    let base = paper_pentakis_base(4, 16_000).unwrap();
    let mut hex_metrics = Vec::new();
    let mut hex_views = Vec::new();
    let mut deep = Vec::new();
    let mut seed = 0x35ae8621f4938dd1u64;
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let grid = HexA3::with_aperture(base.clone(), aperture).unwrap();
        for w in 0..=1 {
            let full = grid.materialize(w, 100_000).unwrap();
            let count = grid.cell_count(w).unwrap();
            let mut ratios = Vec::new();
            let mut pent = Vec::new();
            let mut hex = Vec::new();
            let mut sum = 0.;
            for vertex in 0..count {
                let c = HexCell {
                    resolution: w,
                    vertex,
                };
                let a = full.area(c).unwrap();
                sum += a;
                let ratio = a * count as f64 / (4. * PI);
                ratios.push(ratio);
                if grid.neighbors(c).unwrap().len() == 5 {
                    pent.push(ratio);
                } else {
                    hex.push(ratio);
                }
            }
            hex_metrics.push(json!({"aperture":aperture.ratio(),"level":w,"count":count.to_string(),"all":stats(&ratios),"pentagons":stats(&pent),"hexagons":stats(&hex),"pentagon_count":pent.len(),"area_residual":sum-4.*PI,"ratios":ratios}));
        }
        let view_grid =
            HexA3::with_aperture(paper_pentakis_base(1, 240).unwrap(), aperture).unwrap();
        let full = view_grid.materialize(1, 2000).unwrap();
        let mut polygons = Vec::new();
        for vertex in 0..view_grid.cell_count(1).unwrap() {
            let c = HexCell {
                resolution: 1,
                vertex,
            };
            polygons.push(json!({"vertex":vertex,"degree":view_grid.neighbors(c).unwrap().len(),"center":full.center(c).unwrap().to_array(),"vertices":full.boundary(c).unwrap().iter().map(|p|p.to_array()).collect::<Vec<_>>()}));
        }
        let max_level = (0..=30)
            .rev()
            .find(|&w| grid.cell_count(w).is_ok())
            .unwrap();
        hex_views.push(json!({"aperture":aperture.ratio(),"base_k":1,"level":1,"polygons":polygons,"max_level_on_PR4":max_level}));
        for w in [2, 4, 6] {
            let count = grid.cell_count(w).unwrap();
            let mut ratios = Vec::new();
            for _ in 0..10000 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let c = HexCell {
                    resolution: w,
                    vertex: seed % count,
                };
                let mut q = HexQuery::new(&grid, 100_000);
                ratios.push(q.area(c).unwrap() * count as f64 / (4. * PI));
            }
            deep.push(json!({"aperture":aperture.ratio(),"level":w,"population":count.to_string(),"sample_size":ratios.len(),"stats":stats(&ratios),"ratios":ratios}));
        }
        eprintln!("hex aperture {} done", aperture.ratio());
    }
    let mut lookup = Vec::new();
    for (k, rows, cols) in [
        (0, 69, 137),
        (1, 139, 277),
        (2, 278, 555),
        (3, 555, 1109),
        (4, 1110, 2218),
    ] {
        let loc =
            FaceLocator::new_intersections(paper_pentakis_base(k, 16_000).unwrap(), rows, cols)
                .unwrap();
        let mut counts = Stats::new();
        for row in 0..rows {
            for col in 0..cols {
                let lat = -FRAC_PI_2 + PI * (row as f64 + 0.5) / rows as f64;
                let lon = -PI + TAU * (col as f64 + 0.5) / cols as f64;
                let p = Vec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
                counts.add(loc.candidates(p).unwrap().len() as f64);
            }
        }
        lookup.push(json!({"k":k,"rows":rows,"cols":cols,"candidates":counts.value()}));
        eprintln!("lookup k={k} done");
    }
    let hierarchy_grid = NativeGrid::new(
        paper_pentakis_base(0, 60).unwrap(),
        Family::Hexagon,
        Surface::Sphere { radius: 1. },
        Limits::default(),
    )
    .unwrap();
    let parent = hierarchy_grid.zone_at_rank(0, 12).unwrap();
    let logical = hierarchy_grid.children(parent).unwrap();
    let overlap = hierarchy_grid.subzones(parent, 1).unwrap();
    let mut union = logical.clone();
    for &z in &overlap {
        if !union.contains(&z) {
            union.push(z);
        }
    }
    let hierarchy = json!({"parent":polygon_value(&hierarchy_grid,parent),"children":union.iter().map(|&z|json!({"geometry":polygon_value(&hierarchy_grid,z),"logical":logical.contains(&z),"overlaps":overlap.contains(&z)})).collect::<Vec<_>>(),"logical_count":logical.len(),"overlap_count":overlap.len()});
    let data = json!({"schema":"catalan-report-v2","base":"paper_pentakis_base","snapshot_date":"2026-10-29","bases":bases,"triangle_metrics":metrics,"hex_metrics":hex_metrics,"hex_views":hex_views,"deep_samples":deep,"lookup":lookup,"hierarchy":hierarchy,"deep_sample_seed":"0x35ae8621f4938dd1","deep_sample_scheme":"xorshift64, IDs with replacement, stream continued across apertures/levels"});
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&path, serde_json::to_vec(&data).unwrap()).unwrap();
    eprintln!("wrote {}", path.display());
}
