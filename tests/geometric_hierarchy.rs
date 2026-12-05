use catalan_dggs::{
    geographic::Surface,
    native::{Family, HierarchyRelation, Limits, NativeError, NativeGrid},
    polyhedra::icosahedron,
};
use std::collections::BTreeMap;
use std::process::Command;

#[test]
fn geometric_cli_exposes_complete_center_and_cyclic_permutations() {
    for relation in ["children", "parents"] {
        let level = if relation == "children" { "0" } else { "1" };
        let result = Command::new(env!("CARGO_BIN_EXE_mbd"))
            .args([
                "--family",
                "hex",
                "--aperture",
                "3",
                "--base",
                "icosahedron",
                "--hex-geometry",
                "interpolating",
                "geometric-stencil",
                level,
                "--relation",
                relation,
            ])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let d: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(d["cyclicOrder"], "central-first-ccw-min-rank-v1");
        let centers = d["centralInputs"]
            .as_array()
            .expect("central roles exported");
        let rings = d["cyclicInputs"].as_array().expect("cyclic slots exported");
        let offsets = d["offsets"].as_array().unwrap();
        let indices = d["indices"].as_array().unwrap();
        assert_eq!(centers.len(), rings.len());
        for i in 0..centers.len() {
            let mut ordered = rings[i].as_array().unwrap().clone();
            let side = ordered
                .iter()
                .map(|x| x.as_u64().unwrap())
                .collect::<Vec<_>>();
            if !side.is_empty() {
                assert_eq!(side[0], *side.iter().min().unwrap());
            }
            if !centers[i].is_null() {
                ordered.push(centers[i].clone());
            }
            ordered.sort_by_key(|x| x.as_u64().unwrap());
            let a = offsets[i].as_u64().unwrap() as usize;
            let b = offsets[i + 1].as_u64().unwrap() as usize;
            assert_eq!(ordered, indices[a..b]);
        }
    }
}

#[test]
fn overlaps_match_all_pairs_clipping_and_both_direction_weights() {
    for family in [
        Family::Triangle,
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
    ] {
        let g = NativeGrid::icosahedral(family).unwrap();
        let r = g
            .geometric_hierarchy_stencil(0, HierarchyRelation::Children, None)
            .unwrap();
        let p = g
            .geometric_hierarchy_stencil(1, HierarchyRelation::Parents, None)
            .unwrap();
        let mut expected = BTreeMap::new();
        let mut query = g.query();
        for c in 0..g.count_zones(0).unwrap() {
            let coarse = query.polygon(g.zone_at_rank(0, c).unwrap()).unwrap();
            for f in 0..g.count_zones(1).unwrap() {
                let fine = query.polygon(g.zone_at_rank(1, f).unwrap()).unwrap();
                let a = coarse.intersection_area(&fine);
                if a > 2048.0 * f64::EPSILON * coarse.area().min(fine.area()) {
                    expected.insert((c, f), a);
                }
            }
        }
        let mut down = BTreeMap::new();
        let mut up = BTreeMap::new();
        for s in [&r, &p] {
            for (i, &out) in s.output_ranks.iter().enumerate() {
                let mut sum = 0.0;
                for k in s.offsets[i] as usize..s.offsets[i + 1] as usize {
                    let input = s.input_ranks[s.indices[k] as usize];
                    let key = if s.relation == HierarchyRelation::Children {
                        (out, input)
                    } else {
                        (input, out)
                    };
                    if s.relation == HierarchyRelation::Children {
                        down.insert(key, s.overlap_areas[k]);
                    } else {
                        up.insert(key, s.overlap_areas[k]);
                    }
                    sum += s.overlap_areas[k];
                }
                assert!(
                    (sum / s.output_areas[i] - 1.0).abs() < 2e-9,
                    "{family:?} {out}"
                );
            }
        }
        assert_eq!(down, expected, "{family:?}");
        assert_eq!(up, expected, "{family:?}");
        assert!((r.output_areas.iter().sum::<f64>() - 4.0 * std::f64::consts::PI).abs() < 1e-11);
        let mut received = vec![0.0; r.input_ranks.len()];
        for (&j, &a) in r.indices.iter().zip(&r.overlap_areas) {
            received[j as usize] += a;
        }
        for (a, b) in received.iter().zip(&r.input_areas) {
            assert!((a / b - 1.0).abs() < 2e-9);
        }
    }
}

#[test]
fn geometric_halos_include_every_parent_not_only_logical_parent() {
    let g = NativeGrid::icosahedral(Family::Hexagon7).unwrap();
    let full = g
        .geometric_hierarchy_stencil(1, HierarchyRelation::Parents, None)
        .unwrap();
    let row = full
        .offsets
        .windows(2)
        .position(|p| p[1] - p[0] > 1)
        .expect("non-nested cells have several geometric parents");
    let z = g.zone_at_rank(1, full.output_ranks[row]).unwrap();
    assert_eq!(g.parents(z).unwrap().len(), 1);
    let patch = g
        .geometric_hierarchy_stencil(1, HierarchyRelation::Parents, Some(&[z]))
        .unwrap();
    let range = full.offsets[row] as usize..full.offsets[row + 1] as usize;
    let expected = full.indices[range.clone()]
        .iter()
        .map(|&j| full.input_ranks[j as usize])
        .collect::<Vec<_>>();
    assert_eq!(patch.input_ranks, expected);
    assert_eq!(patch.overlap_areas, full.overlap_areas[range]);
}

#[test]
fn weighted_transfer_preserves_constants_integrals_and_mass_adjoint() {
    let g = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    let r = g
        .geometric_hierarchy_stencil(0, HierarchyRelation::Children, None)
        .unwrap();
    let p = g
        .geometric_hierarchy_stencil(1, HierarchyRelation::Parents, None)
        .unwrap();
    let x = r
        .input_ranks
        .iter()
        .map(|&i| (i as f64 * 0.31).sin())
        .collect::<Vec<_>>();
    let y = p
        .input_ranks
        .iter()
        .map(|&i| (i as f64 * 0.27).cos())
        .collect::<Vec<_>>();
    let apply = |s: &catalan_dggs::native::GeometricHierarchyStencil, v: &[f64]| {
        (0..s.output_ranks.len())
            .map(|i| {
                (s.offsets[i] as usize..s.offsets[i + 1] as usize)
                    .map(|k| s.overlap_areas[k] * v[s.indices[k] as usize] / s.output_areas[i])
                    .sum::<f64>()
            })
            .collect::<Vec<_>>()
    };
    let rx = apply(&r, &x);
    let py = apply(&p, &y);
    let lhs = rx
        .iter()
        .zip(&y)
        .zip(&r.output_areas)
        .map(|((a, b), m)| a * b * m)
        .sum::<f64>();
    let rhs = x
        .iter()
        .zip(&py)
        .zip(&r.input_areas)
        .map(|((a, b), m)| a * b * m)
        .sum::<f64>();
    assert!((lhs - rhs).abs() < 1e-12);
    let before = x
        .iter()
        .zip(&r.input_areas)
        .map(|(x, a)| x * a)
        .sum::<f64>();
    let after = rx
        .iter()
        .zip(&r.output_areas)
        .map(|(x, a)| x * a)
        .sum::<f64>();
    assert!((before - after).abs() < 1e-12);
    for v in apply(&r, &vec![1.0; x.len()]) {
        assert!((v - 1.0).abs() < 2e-9);
    }
}

#[test]
fn invalid_selection_and_small_metric_budgets_fail() {
    let g = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    assert!(
        g.geometric_hierarchy_stencil(0, HierarchyRelation::Parents, None)
            .is_err()
    );
    assert!(
        g.geometric_hierarchy_stencil(0, HierarchyRelation::Children, Some(&[]))
            .is_err()
    );
    let z = g.zone_at_rank(0, 0).unwrap();
    assert!(
        g.geometric_hierarchy_stencil(0, HierarchyRelation::Children, Some(&[z, z]))
            .is_err()
    );
    let small = NativeGrid::new(
        icosahedron(),
        Family::Hexagon,
        Surface::Wgs84Authalic,
        Limits {
            max_zones: 2,
            max_visits: 2,
            max_sites: 2,
        },
    )
    .unwrap();
    assert!(matches!(
        small.geometric_hierarchy_stencil(0, HierarchyRelation::Children, Some(&[z])),
        Err(NativeError::ResourceLimit) | Err(NativeError::Hex(_))
    ));
}

#[test]
fn fine_resolution_patches_close_without_materializing_the_globe() {
    use catalan_dggs::hex_a3::HexGeometry;
    for (family, level) in [
        (Family::Hexagon, 16),
        (Family::Hexagon4, 13),
        (Family::Hexagon7, 9),
        (Family::Hexagon13, 7),
    ] {
        let g = NativeGrid::icosahedral(family)
            .unwrap()
            .with_hex_geometry(HexGeometry::Intrinsic)
            .unwrap();
        let count = g.count_zones(level).unwrap();
        let selection = [0, 12, count / 3, count - 1].map(|r| g.zone_at_rank(level, r).unwrap());
        let stencil = g
            .geometric_hierarchy_stencil(level, HierarchyRelation::Parents, Some(&selection))
            .unwrap_or_else(|e| panic!("{family:?} level{level}: {e}"));
        assert_eq!(stencil.output_ranks.len(), 4);
        assert!(stencil.input_ranks.len() < 32);
        for (i, p) in stencil.offsets.windows(2).enumerate() {
            let sum: f64 = stencil.overlap_areas[p[0] as usize..p[1] as usize]
                .iter()
                .sum();
            assert!((sum / stencil.output_areas[i] - 1.0).abs() <= 2e-9);
            assert!(stencil.output_areas[i] > 0.0);
        }
    }
}
