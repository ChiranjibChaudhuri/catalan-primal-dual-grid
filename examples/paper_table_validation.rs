//! Reproduce paper metrics using one of 60 symmetry-equivalent pentakis faces.
use catalan_dggs::{analytic_base::paper_pentakis_base, bim::BimCell, mesh::signed_triangle_area};
#[derive(Default)]
struct Stats {
    n: u64,
    sum: f64,
    sq: f64,
    lo: f64,
    hi: f64,
}
impl Stats {
    fn new() -> Self {
        Self {
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
            ..Self::default()
        }
    }
    fn add(&mut self, x: f64) {
        self.n += 1;
        self.sum += x;
        self.sq += x * x;
        self.lo = self.lo.min(x);
        self.hi = self.hi.max(x);
    }
    fn display(&self) -> String {
        let n = self.n as f64;
        let mean = self.sum / n;
        format!(
            "n={} mean={:.9} std={:.9} min={:.9} max={:.9} rms_zero={:.9} rmse_one={:.9}",
            self.n,
            mean,
            (self.sq / n - mean * mean).max(0.).sqrt(),
            self.lo,
            self.hi,
            (self.sq / n).sqrt(),
            (self.sq / n - 2. * mean + 1.).max(0.).sqrt()
        )
    }
}
fn main() {
    for k in 0..=4 {
        let mesh = paper_pentakis_base(k, 16_000).unwrap();
        let count = mesh.faces().len();
        let mut areas = Stats::new();
        let mut comp = Stats::new();
        let mut comp_global6 = Stats::new();
        let mut comp5 = Stats::new();
        let mut comp6 = Stats::new();
        let mut comp7 = Stats::new();
        let mut angles = Stats::new();
        for face in 0..count / 60 {
            let base = mesh.face_vertices(face as u32).unwrap();
            let normal = (base[1] - base[0]).cross(base[2] - base[0]).normalize();
            let mut cells = vec![BimCell {
                face: face as u32,
                resolution: 0,
                a: 0,
                b: 0,
                c: 0,
            }];
            for w in 0..=8u8 {
                for &cell in &cells {
                    let p = cell.spherical_vertices(base).unwrap();
                    let area = signed_triangle_area(p);
                    if w <= 5 {
                        areas.add(
                            area * (count as f64) * 4f64.powi(w.into())
                                / (4. * std::f64::consts::PI),
                        );
                    }
                    let perimeter = [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])]
                        .into_iter()
                        .map(|(a, b)| a.cross(b).length().atan2(a.dot(b)))
                        .sum::<f64>();
                    let compactness = (4. * std::f64::consts::PI * area - area * area).sqrt()
                        / perimeter
                        / 0.8245737;
                    comp.add(compactness);
                    if w <= 6 - k {
                        comp_global6.add(compactness);
                    }
                    if w <= 5 {
                        comp5.add(compactness);
                    }
                    if w <= 6 {
                        comp6.add(compactness);
                    }
                    if w <= 7 {
                        comp7.add(compactness);
                    }
                    if w == 6 {
                        let verts = cell.planar_vertices().unwrap();
                        let bary: [f64; 3] =
                            std::array::from_fn(|i| verts.iter().map(|v| v[i]).sum::<f64>() / 3.);
                        let center =
                            (base[0] * bary[0] + base[1] * bary[1] + base[2] * bary[2]).normalize();
                        let cosine = normal.dot(center).clamp(-1., 1.);
                        angles.add(2. * ((1. - cosine) / (1. + cosine)).asin());
                    }
                }
                if w < 8 {
                    cells = cells.iter().flat_map(|c| c.children().unwrap()).collect();
                }
            }
        }
        println!(
            "P R^{k} Ms faces={count}\n area levels 0..5 {}\n compactness levels 0..6-k {}\n compactness levels 0..5 {}\n compactness levels 0..6 {}\n compactness levels 0..7 {}\n compactness levels 0..8 {}\n angle level 6 {}",
            areas.display(),
            comp_global6.display(),
            comp5.display(),
            comp6.display(),
            comp7.display(),
            comp.display(),
            angles.display()
        );
    }
}
