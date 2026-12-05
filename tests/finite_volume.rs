use catalan_dggs::{
    geographic::Surface,
    hex_a3::{HexError, HexGeometry},
    mesh::TriMesh,
    native::{Family, FiniteVolumeStencil, Limits, NativeError, NativeGrid},
    polyhedra::icosahedron,
};
use std::collections::BTreeMap;

fn families() -> [Family; 4] {
    [
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
    ]
}

fn apply(stencil: &FiniteVolumeStencil, input: &[f64]) -> Vec<f64> {
    let graph = stencil.topology();
    graph
        .indices
        .iter()
        .enumerate()
        .map(|(i, row)| {
            (0..graph.degrees[i] as usize)
                .map(|slot| {
                    stencil.conductances()[i][slot]
                        * (input[row[slot + 1] as usize] - input[row[0] as usize])
                })
                .sum::<f64>()
                / stencil.output_areas()[i]
        })
        .collect()
}

#[test]
fn finite_volume_exports_native_graph_and_positive_reciprocal_edge_geometry() {
    for family in families() {
        let grid = NativeGrid::icosahedral(family).unwrap();
        for level in 0..=1 {
            let stencil = grid.finite_volume_stencil(level, None).unwrap();
            let graph = stencil.topology();
            let doc = stencil.to_document(&grid).unwrap();
            assert_eq!(doc["schema"], "catalan-finite-volume-v1");
            assert_eq!(doc["configuration"], grid.configuration_id());
            assert_eq!(doc["topology"]["schema"], "catalan-hex-stencil-v1");
            assert_eq!(doc["topology"]["neighborOrder"], "native-cyclic-v1");
            assert_eq!(doc["topology"]["support"]["complete"], true);
            assert_eq!(doc["units"]["areas"], "steradians");
            assert_eq!(doc["units"]["edgeDistances"], "radians");
            assert_eq!(doc["units"]["dualLengths"], "radians");
            assert_eq!(doc["units"]["conductances"], "dimensionless");
            assert_eq!(stencil.input_areas().len(), graph.input_ranks.len());
            assert_eq!(stencil.output_areas().len(), graph.output_ranks.len());
            assert!(
                (stencil.output_areas().iter().sum::<f64>() - 4.0 * std::f64::consts::PI).abs()
                    < 1e-11
            );
            let mut edges = BTreeMap::new();
            let mut stable_step = f64::INFINITY;
            let mut query = grid.query();
            for (i, row) in graph.indices.iter().enumerate() {
                let rank = graph.output_ranks[i];
                let polygon = query
                    .polygon(grid.zone_at_rank(level, rank).unwrap())
                    .unwrap();
                assert_eq!(stencil.output_areas()[i], polygon.area());
                let mut sum = 0.0;
                for slot in 0..6 {
                    let d = stencil.edge_distances()[i][slot];
                    let l = stencil.dual_lengths()[i][slot];
                    let c = stencil.conductances()[i][slot];
                    if slot >= graph.degrees[i] as usize {
                        assert_eq!([d, l, c], [0.0; 3]);
                        continue;
                    }
                    assert!(d.is_finite() && d > 0.0);
                    assert!(l.is_finite() && l > 0.0);
                    assert!(c.is_finite() && c > 0.0);
                    assert_eq!(c, l / d);
                    let neighbor = graph.input_ranks[row[slot + 1] as usize];
                    edges.insert((rank, neighbor), (d.to_bits(), l.to_bits(), c.to_bits()));
                    sum += c;
                }
                stable_step = stable_step.min(stencil.output_areas()[i] / sum);
            }
            for (&(a, b), value) in &edges {
                assert_eq!(
                    Some(value),
                    edges.get(&(b, a)),
                    "{family:?} level={level}: {a},{b}"
                );
            }
            assert_eq!(stencil.max_stable_unit_step(), stable_step);
            assert!(stable_step.is_finite() && stable_step > 0.0);
        }
    }
}

#[test]
fn closed_finite_volume_preserves_constants_mass_adjointness_and_dissipates_energy() {
    for family in families() {
        let grid = NativeGrid::icosahedral(family).unwrap();
        let stencil = grid.finite_volume_stencil(1, None).unwrap();
        let n = stencil.input_areas().len();
        assert_eq!(apply(&stencil, &vec![1.0; n]), vec![0.0; n]);
        let x = (0..n).map(|i| (i as f64 * 0.37).sin()).collect::<Vec<_>>();
        let y = (0..n).map(|i| (i as f64 * 0.29).cos()).collect::<Vec<_>>();
        let lx = apply(&stencil, &x);
        let ly = apply(&stencil, &y);
        let mass = lx
            .iter()
            .zip(stencil.output_areas())
            .map(|(x, a)| x * a)
            .sum::<f64>();
        assert!(mass.abs() < 2e-12, "{family:?}: {mass}");
        let xy = x
            .iter()
            .zip(&ly)
            .zip(stencil.output_areas())
            .map(|((x, y), a)| x * y * a)
            .sum::<f64>();
        let yx = y
            .iter()
            .zip(&lx)
            .zip(stencil.output_areas())
            .map(|((y, x), a)| y * x * a)
            .sum::<f64>();
        assert!((xy - yx).abs() < 2e-12, "{family:?}: {xy}, {yx}");
        let energy = x
            .iter()
            .zip(&lx)
            .zip(stencil.output_areas())
            .map(|((x, l), a)| x * l * a)
            .sum::<f64>();
        let graph = stencil.topology();
        let expected: f64 = -0.5
            * graph
                .indices
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    (0..graph.degrees[i] as usize)
                        .map(|slot| {
                            stencil.conductances()[i][slot]
                                * (x[row[slot + 1] as usize] - x[row[0] as usize]).powi(2)
                        })
                        .sum::<f64>()
                })
                .sum::<f64>();
        assert!(energy < 0.0);
        assert!((energy - expected).abs() < 2e-12 * expected.abs().max(1.0));
    }
}

#[test]
fn finite_volume_patch_rows_are_identical_to_whole_level_rows() {
    for family in families() {
        let grid = NativeGrid::icosahedral(family)
            .unwrap()
            .with_hex_geometry(HexGeometry::Intrinsic)
            .unwrap();
        let full = grid.finite_volume_stencil(1, None).unwrap();
        let count = grid.count_zones(1).unwrap();
        let selected = [
            grid.zone_at_rank(1, count - 1).unwrap(),
            grid.zone_at_rank(1, 0).unwrap(),
        ];
        let patch = grid.finite_volume_stencil(1, Some(&selected)).unwrap();
        assert_eq!(patch.topology().output_ranks, [0, count - 1]);
        for (i, &rank) in patch.topology().output_ranks.iter().enumerate() {
            let global = rank as usize;
            assert_eq!(patch.output_areas()[i], full.output_areas()[global]);
            assert_eq!(patch.edge_distances()[i], full.edge_distances()[global]);
            assert_eq!(patch.dual_lengths()[i], full.dual_lengths()[global]);
            assert_eq!(patch.conductances()[i], full.conductances()[global]);
        }
        for (i, &rank) in patch.topology().input_ranks.iter().enumerate() {
            assert_eq!(patch.input_areas()[i], full.input_areas()[rank as usize]);
        }
        assert_eq!(
            patch.to_document(&grid).unwrap()["topology"]["support"]["outputDomainComplete"],
            false
        );
    }
}

#[test]
fn finite_volume_rejects_invalid_selection_foreign_configuration_and_resource_budgets() {
    let grid = NativeGrid::icosahedral(Family::Hexagon4).unwrap();
    let selected = [grid.zone_at_rank(1, 0).unwrap()];
    let stencil = grid.finite_volume_stencil(1, Some(&selected)).unwrap();
    assert!(grid.finite_volume_stencil(1, Some(&[])).is_err());
    assert!(
        grid.finite_volume_stencil(1, Some(&[selected[0], selected[0]]))
            .is_err()
    );
    assert!(grid.finite_volume_stencil(0, Some(&selected)).is_err());
    assert!(
        NativeGrid::icosahedral(Family::Triangle)
            .unwrap()
            .finite_volume_stencil(0, None)
            .is_err()
    );
    let foreign = grid
        .clone()
        .with_hex_geometry(HexGeometry::Intrinsic)
        .unwrap();
    assert!(stencil.to_document(&foreign).is_err());
    let low_sites = NativeGrid::new(
        icosahedron(),
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits {
            max_zones: 100,
            max_visits: 1000,
            max_sites: 1,
        },
    )
    .unwrap();
    assert!(low_sites.finite_volume_stencil(1, Some(&selected)).is_err());
    assert!(matches!(
        stencil.to_document(&low_sites),
        Err(NativeError::ResourceLimit)
    ));
    let low_zones = NativeGrid::new(
        icosahedron(),
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits {
            max_zones: 2,
            max_visits: 1000,
            max_sites: 1000,
        },
    )
    .unwrap();
    assert!(matches!(
        low_zones.finite_volume_stencil(1, Some(&selected)),
        Err(NativeError::ResourceLimit)
    ));
}

#[test]
fn finite_volume_uses_existing_dual_checks_to_reject_non_delaunay_geometry() {
    let ico = icosahedron();
    let mut points = ico.vertices().to_vec();
    points[0] = (points[0] * 0.01 + points[1] * 0.495 + points[5] * 0.495).normalize();
    let mesh = TriMesh::new(points, ico.faces().to_vec()).unwrap();
    let grid = NativeGrid::new(
        mesh,
        Family::Hexagon,
        Surface::Wgs84Authalic,
        Limits::default(),
    )
    .unwrap();
    assert!(matches!(
        grid.finite_volume_stencil(0, None),
        Err(NativeError::Hex(HexError::NotDelaunay))
    ));
}

#[test]
fn regular_icosahedral_dual_has_analytic_edge_lengths_and_masses() {
    let grid = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    let stencil = grid.finite_volume_stencil(0, None).unwrap();
    let distance = (1.0 / 5.0_f64.sqrt()).acos();
    let length = (5.0_f64.sqrt() / 3.0).acos();
    for i in 0..12 {
        assert!((stencil.output_areas()[i] - std::f64::consts::PI / 3.0).abs() < 1e-14);
        for slot in 0..5 {
            assert!((stencil.edge_distances()[i][slot] - distance).abs() < 1e-14);
            assert!((stencil.dual_lengths()[i][slot] - length).abs() < 1e-14);
            assert!((stencil.conductances()[i][slot] - length / distance).abs() < 1e-14);
        }
    }
}

#[test]
fn finite_volume_checks_halo_metric_visit_budget_and_keeps_unit_geometry_radius_independent() {
    let grid = NativeGrid::icosahedral(Family::Hexagon4).unwrap();
    let selected = [grid.zone_at_rank(1, 0).unwrap()];
    let stencil = grid.finite_volume_stencil(1, Some(&selected)).unwrap();
    let low_visits = NativeGrid::new(
        icosahedron(),
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits {
            max_zones: 10,
            max_visits: 10,
            max_sites: 1000,
        },
    )
    .unwrap();
    low_visits.hex_stencil(1, Some(&selected)).unwrap();
    assert!(matches!(
        low_visits.finite_volume_stencil(1, Some(&selected)),
        Err(NativeError::ResourceLimit)
    ));
    assert!(matches!(
        stencil.to_document(&low_visits),
        Err(NativeError::ResourceLimit)
    ));
    let sphere = NativeGrid::new(
        icosahedron(),
        Family::Hexagon4,
        Surface::Sphere { radius: 2.0 },
        Limits::default(),
    )
    .unwrap();
    let sphere_stencil = sphere.finite_volume_stencil(1, Some(&selected)).unwrap();
    assert_eq!(sphere_stencil.radius_meters(), 2.0);
    assert_eq!(sphere_stencil.input_areas(), stencil.input_areas());
    assert_eq!(sphere_stencil.conductances(), stencil.conductances());
    assert_eq!(
        sphere_stencil.max_stable_unit_step(),
        stencil.max_stable_unit_step()
    );
}

#[test]
fn fine_resolution_finite_volume_patches_need_only_bounded_halo_geometry() {
    for (family, level) in [
        (Family::Hexagon, 16),
        (Family::Hexagon4, 13),
        (Family::Hexagon7, 9),
        (Family::Hexagon13, 7),
    ] {
        let grid = NativeGrid::new(
            icosahedron(),
            family,
            Surface::Wgs84Authalic,
            Limits {
                max_zones: 28,
                max_visits: 1000,
                max_sites: 200_000,
            },
        )
        .unwrap()
        .with_hex_geometry(HexGeometry::Intrinsic)
        .unwrap();
        let count = grid.count_zones(level).unwrap();
        let selected =
            [0, 12, count / 3, count - 1].map(|rank| grid.zone_at_rank(level, rank).unwrap());
        let stencil = grid
            .finite_volume_stencil(level, Some(&selected))
            .unwrap_or_else(|error| panic!("{family:?} level={level}: {error}"));
        assert_eq!(stencil.topology().output_ranks.len(), 4);
        assert!(stencil.topology().input_ranks.len() <= 28);
        assert!(
            stencil
                .input_areas()
                .iter()
                .all(|area| area.is_finite() && *area > 0.0)
        );
        for (i, &degree) in stencil.topology().degrees.iter().enumerate() {
            assert!(
                stencil.conductances()[i][..degree as usize]
                    .iter()
                    .all(|c| c.is_finite() && *c > 0.0)
            );
        }
        stencil.to_document(&grid).unwrap();
        assert!(matches!(
            grid.finite_volume_stencil(level, None),
            Err(NativeError::ResourceLimit)
        ));
    }
}
