use catalan_dggs::{
    analytic_base::paper_pentakis_base,
    bim::BimCell,
    dggs::Mbd,
    hex_a3::{Aperture, HexA3, HexCell},
};
fn stats(a: &[f64]) -> (f64, f64, f64, f64) {
    let n = a.len() as f64;
    let mean = a.iter().sum::<f64>() / n;
    let cv = (a.iter().map(|x| (x / mean - 1.).powi(2)).sum::<f64>() / n).sqrt();
    let min = a.iter().copied().fold(f64::INFINITY, f64::min) / mean;
    let max = a.iter().copied().fold(0., f64::max) / mean;
    (cv, min, max, mean)
}
fn main() {
    let base = paper_pentakis_base(4, 20_000).unwrap();
    let mbd = Mbd::new(base.clone()).unwrap();
    let mut cells: Vec<_> = (0..base.faces().len() as u32)
        .map(|face| BimCell {
            face,
            resolution: 0,
            a: 0,
            b: 0,
            c: 0,
        })
        .collect();
    for level in 0..=2 {
        let areas: Vec<_> = cells.iter().map(|&c| mbd.area(c).unwrap()).collect();
        println!(
            "triangle level={} n={} stats={:?}",
            level,
            areas.len(),
            stats(&areas)
        );
        if level < 2 {
            cells = cells.iter().flat_map(|c| c.children().unwrap()).collect()
        }
    }
    for (name, a) in [
        ("3", Aperture::Three),
        ("4", Aperture::Four),
        ("7", Aperture::Seven),
        ("13", Aperture::Thirteen),
    ] {
        let grid = HexA3::with_aperture(base.clone(), a).unwrap();
        for level in 0..=1 {
            let mesh = grid.materialize(level, 100_000).unwrap();
            let mut areas = Vec::new();
            let mut hex = Vec::new();
            let mut pen = Vec::new();
            for vertex in 0..grid.cell_count(level).unwrap() {
                let c = HexCell {
                    resolution: level,
                    vertex,
                };
                let ar = mesh.area(c).unwrap();
                areas.push(ar);
                if grid.neighbors(c).unwrap().len() == 5 {
                    pen.push(ar)
                } else {
                    hex.push(ar)
                }
            }
            println!(
                "hex aperture={} level={} n={} stats={:?} hex={:?} pent={:?}",
                name,
                level,
                areas.len(),
                stats(&areas),
                stats(&hex),
                stats(&pen)
            );
        }
    }
}
