use catalan_dggs::{
    geographic::Surface,
    hex_a3::{HexError, HexGeometry},
    native::{
        Family, GeometricHierarchyStencil, HierarchyRelation, Limits, NativeError, NativeGrid,
        OVERLAP_CLOSURE_TOLERANCE,
    },
    polyhedra::icosahedron,
};
use serde_json::json;
use std::collections::BTreeSet;

fn families() -> [Family; 4] {
    [
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
    ]
}

fn ids(grid: &NativeGrid, level: u8, ranks: &[u128]) -> Vec<String> {
    ranks
        .iter()
        .map(|&rank| {
            grid.text_id(grid.zone_at_rank(level, rank).unwrap())
                .unwrap()
        })
        .collect()
}

#[test]
fn graph_support_distinguishes_complete_rows_from_complete_level_domains() {
    for family in families() {
        let grid = NativeGrid::icosahedral(family).unwrap();
        let full = grid.hex_stencil(1, None).unwrap();
        let support = full.support_document(&grid).unwrap();
        assert_eq!(support["schema"], "catalan-stencil-support-v1");
        assert_eq!(support["scope"], "topological-one-ring");
        assert_eq!(support["complete"], true);
        assert_eq!(support["inputDomainComplete"], true);
        assert_eq!(support["outputDomainComplete"], true);
        assert_eq!(support["haloIds"], json!([]));
        assert_eq!(
            support["rowComplete"],
            json!(vec![true; full.output_ranks.len()])
        );

        let selected = [grid.zone_at_rank(1, 0).unwrap()];
        let patch = grid.hex_stencil(1, Some(&selected)).unwrap();
        let support = patch.support_document(&grid).unwrap();
        let mut expected = BTreeSet::new();
        for neighbor in grid.neighbors(selected[0]).unwrap() {
            expected.insert(grid.zone_rank(neighbor).unwrap());
        }
        let halo = ids(&grid, 1, &expected.into_iter().collect::<Vec<_>>());
        assert_eq!(
            support["requiredInputIds"],
            json!(ids(&grid, 1, &patch.input_ranks))
        );
        assert_eq!(
            support["outputIds"],
            json!(ids(&grid, 1, &patch.output_ranks))
        );
        assert_eq!(support["haloIds"], json!(halo));
        assert_eq!(support["rowComplete"], json!([true]));
        assert_eq!(support["complete"], true);
        assert_eq!(support["inputDomainComplete"], false);
        assert_eq!(support["outputDomainComplete"], false);
        assert!(support.get("inputComplete").is_none());
    }
}

#[test]
fn geometric_support_covers_every_output_without_claiming_partial_input_columns() {
    for family in families() {
        let grid = NativeGrid::icosahedral(family).unwrap();
        for (level, relation) in [
            (0, HierarchyRelation::Children),
            (1, HierarchyRelation::Parents),
        ] {
            let full = grid
                .geometric_hierarchy_stencil(level, relation, None)
                .unwrap();
            let support = full.support_document(&grid).unwrap();
            assert_eq!(support["scope"], "geometric-relative-closure");
            assert_eq!(support["complete"], true);
            assert_eq!(support["inputDomainComplete"], true);
            assert_eq!(support["outputDomainComplete"], true);
            assert_eq!(
                support["inputComplete"],
                json!(vec![true; full.input_ranks.len()])
            );
            assert_eq!(support["coverageTolerance"], OVERLAP_CLOSURE_TOLERANCE);
            assert_eq!(support["haloIds"], support["requiredInputIds"]);
            for fraction in support["outputCoverageFractions"].as_array().unwrap() {
                assert!((fraction.as_f64().unwrap() - 1.0).abs() <= OVERLAP_CLOSURE_TOLERANCE);
            }

            let selected = [grid.zone_at_rank(level, 0).unwrap()];
            let patch = grid
                .geometric_hierarchy_stencil(level, relation, Some(&selected))
                .unwrap();
            let support = patch.support_document(&grid).unwrap();
            assert_eq!(
                support["requiredInputIds"],
                json!(ids(&grid, patch.input_level, &patch.input_ranks))
            );
            assert_eq!(
                support["outputIds"],
                json!(ids(&grid, patch.output_level, &patch.output_ranks))
            );
            assert_eq!(support["haloIds"], support["requiredInputIds"]);
            assert_eq!(support["complete"], true);
            assert_eq!(support["rowComplete"], json!([true]));
            assert_eq!(support["inputDomainComplete"], false);
            assert_eq!(support["outputDomainComplete"], false);
            assert!(
                support["inputComplete"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v == false)
            );
            let fractions = support["inputCoverageFractions"].as_array().unwrap();
            for (j, area) in patch.input_areas.iter().enumerate() {
                let expected = patch
                    .indices
                    .iter()
                    .zip(&patch.overlap_areas)
                    .filter(|(index, _)| **index as usize == j)
                    .map(|(_, area)| area)
                    .sum::<f64>()
                    / area;
                assert!((fractions[j].as_f64().unwrap() - expected).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn parent_order_is_global_rank_order_and_does_not_change_physical_roles() {
    for family in families() {
        let grid = NativeGrid::icosahedral(family).unwrap();
        let parents = grid
            .geometric_hierarchy_stencil(1, HierarchyRelation::Parents, None)
            .unwrap();
        let original_cycles = parents.cyclic_inputs.clone();
        let order = parents.parent_input_order().unwrap();
        assert_eq!(order.len(), parents.output_ranks.len());
        for (i, ordered) in order.iter().enumerate() {
            let a = parents.offsets[i] as usize;
            let b = parents.offsets[i + 1] as usize;
            assert_eq!(ordered, &parents.indices[a..b]);
            let ranks = ordered
                .iter()
                .map(|&j| parents.input_ranks[j as usize])
                .collect::<Vec<_>>();
            assert!(ranks.windows(2).all(|r| r[0] < r[1]));
        }
        assert_eq!(parents.cyclic_inputs, original_cycles);
        let children = grid
            .geometric_hierarchy_stencil(0, HierarchyRelation::Children, None)
            .unwrap();
        assert!(children.parent_input_order().is_err());
    }
}

#[test]
fn geometric_support_rejects_tampering_in_all_public_array_contracts() {
    let grid = NativeGrid::icosahedral(Family::Hexagon7).unwrap();
    let selected = [grid.zone_at_rank(1, 12).unwrap()];
    let good = grid
        .geometric_hierarchy_stencil(1, HierarchyRelation::Parents, Some(&selected))
        .unwrap();
    type StencilMutation = Box<dyn Fn(&mut GeometricHierarchyStencil)>;
    let mutations: Vec<StencilMutation> = vec![
        Box::new(|s| s.overlap_areas[0] *= 0.5),
        Box::new(|s| {
            s.overlap_areas[0] *= 0.5;
            s.output_areas[0] = s.overlap_areas.iter().sum();
        }),
        Box::new(|s| s.input_areas[0] *= 2.0),
        Box::new(|s| s.input_areas[0] = f64::NAN),
        Box::new(|s| s.output_areas[0] = 0.0),
        Box::new(|s| s.offsets[0] = 1),
        Box::new(|s| s.offsets[1] += 1),
        Box::new(|s| s.indices[0] = u32::MAX),
        Box::new(|s| {
            s.input_ranks.push(s.input_ranks[0]);
            s.input_areas.push(1.0);
        }),
        Box::new(|s| s.output_ranks[0] = u128::MAX),
        Box::new(|s| s.input_level = 2),
        Box::new(|s| s.central_inputs[0] = Some(u32::MAX)),
        Box::new(|s| s.cyclic_inputs[0].clear()),
    ];
    for (i, mutate) in mutations.iter().enumerate() {
        let mut bad = good.clone();
        mutate(&mut bad);
        assert!(
            bad.support_document(&grid).is_err(),
            "accepted mutation {i}"
        );
    }
    let mut bad = good.clone();
    bad.indices[0] = u32::MAX;
    assert!(bad.parent_input_order().is_err());
}

#[test]
fn graph_support_checks_actual_neighbors_degree_and_pentagon_padding() {
    let grid = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    let selected = [grid.zone_at_rank(1, 0).unwrap()];
    let good = grid.hex_stencil(1, Some(&selected)).unwrap();
    assert_eq!(good.degrees, [5]);
    let mut bad = good.clone();
    bad.indices[0][1] = bad.indices[0][0];
    assert!(bad.support_document(&grid).is_err());
    let mut bad = good.clone();
    bad.indices[0][6] = bad.indices[0][1];
    assert!(bad.support_document(&grid).is_err());
    let mut bad = good.clone();
    bad.indices[0].swap(1, 2);
    assert!(bad.support_document(&grid).is_err());
    let mut bad = good.clone();
    bad.degrees[0] = 6;
    assert!(bad.support_document(&grid).is_err());
    let mut bad = good.clone();
    bad.indices[0][1] = u32::MAX;
    assert!(bad.support_document(&grid).is_err());
    let mut bad = good.clone();
    bad.output_ranks[0] = u128::MAX;
    assert!(bad.support_document(&grid).is_err());
    let mut bad = good.clone();
    bad.input_ranks.push(bad.input_ranks[0]);
    assert!(bad.support_document(&grid).is_err());
}

#[test]
fn support_documents_reject_foreign_grid_bounds_and_resource_limits() {
    let grid = NativeGrid::icosahedral(Family::Hexagon13).unwrap();
    let selected = [grid
        .zone_at_rank(1, grid.count_zones(1).unwrap() - 1)
        .unwrap()];
    let graph = grid.hex_stencil(1, Some(&selected)).unwrap();
    let geometric = grid
        .geometric_hierarchy_stencil(1, HierarchyRelation::Parents, Some(&selected))
        .unwrap();
    let foreign = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    assert!(graph.support_document(&foreign).is_err());
    assert!(geometric.support_document(&foreign).is_err());
    let limited = NativeGrid::new(
        icosahedron(),
        Family::Hexagon13,
        Surface::Wgs84Authalic,
        Limits {
            max_zones: 2,
            max_visits: 2,
            max_sites: 2,
        },
    )
    .unwrap();
    assert!(matches!(
        graph.support_document(&limited),
        Err(NativeError::ResourceLimit)
    ));
    assert!(matches!(
        geometric.support_document(&limited),
        Err(NativeError::ResourceLimit) | Err(NativeError::Hex(HexError::ResourceLimit))
    ));
    let coarse = [grid.zone_at_rank(0, 0).unwrap()];
    let wide = grid
        .geometric_hierarchy_stencil(0, HierarchyRelation::Children, Some(&coarse))
        .unwrap();
    assert!(wide.input_ranks.len() > 2);
    assert!(matches!(
        wide.support_document(&limited),
        Err(NativeError::ResourceLimit)
    ));
    let triangle = NativeGrid::icosahedral(Family::Triangle).unwrap();
    assert!(graph.support_document(&triangle).is_err());
}

#[test]
fn support_provenance_binds_the_factory_configuration_even_when_topology_matches() {
    let grid = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    let foreign = grid
        .clone()
        .with_hex_geometry(HexGeometry::Intrinsic)
        .unwrap();
    let graph = grid.hex_stencil(1, None).unwrap();
    assert!(graph.support_document(&foreign).is_err());
    let geometric = grid
        .geometric_hierarchy_stencil(1, HierarchyRelation::Parents, None)
        .unwrap();
    assert!(geometric.support_document(&foreign).is_err());
}

#[test]
fn provenance_rejects_area_bit_changes_that_still_satisfy_closure() {
    let grid = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    let good = grid
        .geometric_hierarchy_stencil(1, HierarchyRelation::Parents, None)
        .unwrap();
    for field in 0..3 {
        let mut bad = good.clone();
        let area = match field {
            0 => &mut bad.overlap_areas[0],
            1 => &mut bad.input_areas[0],
            _ => &mut bad.output_areas[0],
        };
        *area = f64::from_bits(area.to_bits() + 1);
        assert!(
            bad.support_document(&grid).is_err(),
            "accepted changed field {field}"
        );
    }
}
