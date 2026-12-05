use catalan_dggs::{
    Vec3,
    analytic_base::{paper_pentakis_base, slice_dice_inverse},
    hex_a3::HexA3,
    mesh::signed_triangle_area,
    polyhedra::icosahedron,
};

#[test]
fn slice_dice_matches_spherical_area_partition_and_reflection() {
    let seed = HexA3::new(icosahedron())
        .unwrap()
        .materialize(1, 32)
        .unwrap()
        .primal_mesh()
        .clone();
    let f = seed.faces()[0];
    let apex = f.iter().position(|&v| v < 12).unwrap();
    let b = seed.vertices()[f[apex] as usize];
    let a = seed.vertices()[f[(apex + 1) % 3] as usize];
    let c = seed.vertices()[f[(apex + 2) % 3] as usize];
    for m in [0.0, 0.1, 0.25, 0.5, 0.9, 1.0] {
        let d = slice_dice_inverse([b, a, c], [0., 1. - m, m]).unwrap();
        let ratio = signed_triangle_area([b, a, d]).abs() / signed_triangle_area([b, a, c]).abs();
        assert!((ratio - m).abs() < 3e-14, "m={m} got={ratio}");
        for s in [0., 0.1, 0.5, 0.9, 1.] {
            let p = slice_dice_inverse([b, a, c], [1. - s, s * (1. - m), s * m]).unwrap();
            let swapped = slice_dice_inverse([b, c, a], [1. - s, s * m, s * (1. - m)]).unwrap();
            assert!((p - swapped).length() < 2e-14);
            assert!(((p - b).length_squared() - s * s * (d - b).length_squared()).abs() < 3e-14);
        }
    }
    assert!(slice_dice_inverse([b, a, c], [-0.1, 0.3, 0.8]).is_err());
    assert!(slice_dice_inverse([Vec3::ZERO, a, c], [0.2, 0.3, 0.5]).is_err());
}

#[test]
fn slice_dice_preserves_local_area_by_independent_finite_difference() {
    let seed = HexA3::new(icosahedron())
        .unwrap()
        .materialize(1, 32)
        .unwrap()
        .primal_mesh()
        .clone();
    let f = seed.faces()[0];
    let apex = f.iter().position(|&i| i < 12).unwrap();
    let vertices =
        [f[apex], f[(apex + 1) % 3], f[(apex + 2) % 3]].map(|i| seed.vertices()[i as usize]);
    let total = signed_triangle_area(vertices).abs();
    let h = 1e-5;
    for i in 1..=19 {
        for j in 1..=(20 - i) {
            let a = i as f64 / 22.;
            let c = j as f64 / 22.;
            let b = 1. - a - c;
            let p = slice_dice_inverse(vertices, [b, a, c]).unwrap();
            let x = slice_dice_inverse(vertices, [b - h, a + h, c]).unwrap();
            let y = slice_dice_inverse(vertices, [b - h, a, c + h]).unwrap();
            let ratio = signed_triangle_area([p, x, y]).abs() / (total * h * h);
            assert!((ratio - 1.).abs() < 3e-5, "i={i} j={j} ratio={ratio}");
        }
    }
}

#[test]
fn slice_dice_rejects_ill_conditioned_nearly_antipodal_edges() {
    for e in [3e-8_f64, 1e-6, 1e-5] {
        let b = Vec3::X;
        let a = Vec3::new(-e.cos(), e.sin(), 0.);
        let c = Vec3::Z;
        assert!(slice_dice_inverse([b, a, c], [0.5, 0.25, 0.25]).is_err());
        assert!(slice_dice_inverse([b, c, a], [0.5, 0.25, 0.25]).is_err());
    }
}

#[test]
fn paper_pentakis_matches_published_base_area_statistics() {
    for (k, std, lo, hi) in [
        (1, 0.03455178, 0.9491076, 1.04642628),
        (2, 0.02124141, 0.9366072, 1.03659233),
        (3, 0.01203511, 0.9335000, 1.03422711),
        (4, 0.00663269, 0.9327243, 1.03364117),
    ] {
        let mesh = paper_pentakis_base(k, 16_000).unwrap();
        let n = mesh.faces().len();
        assert_eq!(n, 60 * 4usize.pow(k.into()));
        let areas: Vec<_> = mesh
            .faces()
            .iter()
            .map(|f| {
                let pts = f.map(|i| mesh.vertices()[i as usize]);
                signed_triangle_area(pts) * n as f64 / (4. * std::f64::consts::PI)
            })
            .collect();
        let mean = areas.iter().sum::<f64>() / n as f64;
        let actual_std =
            (areas.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
        let min = areas.iter().copied().fold(f64::INFINITY, f64::min);
        let max = areas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!((mean - 1.).abs() < 2e-14);
        assert!((actual_std - std).abs() < 6e-8, "k={k} std={actual_std}");
        assert!((min - lo).abs() < 6e-8, "k={k} min={min}");
        assert!((max - hi).abs() < 6e-8, "k={k} max={max}");
    }
    assert!(paper_pentakis_base(4, 15_359).is_err());
    assert!(paper_pentakis_base(32, usize::MAX).is_err());
}

#[test]
fn paper_reference_is_available_natively_and_through_the_cli() {
    use catalan_dggs::{
        geographic::Surface,
        native::{Family, Limits, NativeGrid},
    };
    use std::process::Command;
    let g = NativeGrid::paper(2, Surface::Wgs84Authalic, Limits::default(), 1000).unwrap();
    assert_eq!(g.family(), Family::Triangle);
    assert_eq!(g.count_zones(0).unwrap(), 960);
    assert_eq!(g.count_zones(2).unwrap(), 15360);
    let z = g.zone_at_rank(1, 13).unwrap();
    assert_eq!(g.query().point_to_zone(g.center(z).unwrap(), 1).unwrap(), z);
    let out = Command::new(env!("CARGO_BIN_EXE_mbd"))
        .args([
            "--family",
            "triangle",
            "--base",
            "paper",
            "--refinements",
            "2",
            "level",
            "0",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["count"], "960");
    for args in [
        ["--base", "paper", "--frequency", "2", "info"],
        ["--base", "analytic", "--refinements", "2", "info"],
        ["--family", "triangle", "--base", "missing", "info"],
    ] {
        assert!(
            !Command::new(env!("CARGO_BIN_EXE_mbd"))
                .args(args)
                .output()
                .unwrap()
                .status
                .success()
        );
    }
}

#[test]
fn paper_reference_descendant_area_and_base_compactness_match_tables() {
    use catalan_dggs::{bim::BimCell, dggs::Mbd};
    let mesh = paper_pentakis_base(1, 240).unwrap();
    let mut compact = Vec::new();
    for f in mesh.faces() {
        let [a, b, c] = f.map(|i| mesh.vertices()[i as usize]);
        let area = signed_triangle_area([a, b, c]);
        let perimeter = [(a, b), (b, c), (c, a)]
            .iter()
            .map(|(a, b)| a.cross(*b).length().atan2(a.dot(*b)))
            .sum::<f64>();
        compact
            .push((4. * std::f64::consts::PI * area - area * area).sqrt() / perimeter / 0.8245737);
    }
    assert!((compact.iter().sum::<f64>() / compact.len() as f64 - 0.9443524).abs() < 1e-7);
    let g = Mbd::new(mesh).unwrap();
    let mut cells: Vec<_> = (0..240)
        .map(|face| BimCell {
            face,
            resolution: 0,
            a: 0,
            b: 0,
            c: 0,
        })
        .collect();
    let mut n = 0usize;
    let mut sumsq = 0.;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    // The published Table 2 values match levels 0..=5, despite its caption
    // specifying 0..=6. See docs/validation/paper_baseline_audit.json.
    for level in 0..=5 {
        let scale = cells.len() as f64 / (4. * std::f64::consts::PI);
        for &cell in &cells {
            let a = g.area(cell).unwrap() * scale;
            n += 1;
            sumsq += (a - 1.).powi(2);
            lo = lo.min(a);
            hi = hi.max(a);
        }
        if level < 5 {
            cells = cells.iter().flat_map(|c| c.children().unwrap()).collect();
        }
    }
    assert!(((sumsq / n as f64).sqrt() - 0.03649339).abs() < 7e-8);
    assert!((lo - 0.9114017).abs() < 7e-8);
    assert!((hi - 1.06349944).abs() < 7e-8);
}

#[test]
fn paper_reference_level_six_angular_distortion_matches_table() {
    use catalan_dggs::{bim::BimCell, dggs::Mbd};
    let g = Mbd::new(paper_pentakis_base(1, 240).unwrap()).unwrap();
    let mut cells: Vec<_> = (0..240)
        .map(|face| BimCell {
            face,
            resolution: 0,
            a: 0,
            b: 0,
            c: 0,
        })
        .collect();
    for _ in 0..6 {
        cells = cells.iter().flat_map(|c| c.children().unwrap()).collect();
    }
    let mut sum = 0.;
    let mut sumsq = 0.;
    let mut max = 0f64;
    for &c in &cells {
        let [a, b, d] = g.mesh().face_vertices(c.face).unwrap();
        let normal = (b - a).cross(d - a).normalize();
        let cosine = normal.dot(g.center(c).unwrap()).clamp(-1., 1.);
        let angle = 2. * ((1. - cosine) / (1. + cosine)).asin();
        sum += angle;
        sumsq += angle * angle;
        max = max.max(angle);
    }
    let n = cells.len() as f64;
    assert!((sum / n - 0.0052484).abs() < 1e-7);
    assert!(((sumsq / n).sqrt() - 0.0066150).abs() < 1e-7);
    assert!((max - 0.0205927).abs() < 1e-7);
}

#[test]
fn paper_compactness_table_matches_total_refinement_depth_six() {
    use catalan_dggs::{bim::BimCell, dggs::Mbd};
    let mesh = paper_pentakis_base(4, 16_000).unwrap();
    let g = Mbd::new(mesh).unwrap();
    let mut cells: Vec<_> = (0..15_360)
        .map(|face| BimCell {
            face,
            resolution: 0,
            a: 0,
            b: 0,
            c: 0,
        })
        .collect();
    let mut n = 0.;
    let mut sum = 0.;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for level in 0..=2 {
        for &cell in &cells {
            let [a, b, c] = g.vertices(cell).unwrap();
            let area = signed_triangle_area([a, b, c]);
            let perimeter = [(a, b), (b, c), (c, a)]
                .into_iter()
                .map(|(a, b)| a.cross(b).length().atan2(a.dot(b)))
                .sum::<f64>();
            let x = (4. * std::f64::consts::PI * area - area * area).sqrt() / perimeter / 0.8245737;
            n += 1.;
            sum += x;
            lo = lo.min(x);
            hi = hi.max(x);
        }
        if level < 2 {
            cells = cells.iter().flat_map(|c| c.children().unwrap()).collect();
        }
    }
    assert!((sum / n - 0.9393230_f64).abs() < 7e-8);
    assert!((lo - 0.9335654_f64).abs() < 7e-8);
    assert!((hi - 0.9421495_f64).abs() < 7e-8);
}
