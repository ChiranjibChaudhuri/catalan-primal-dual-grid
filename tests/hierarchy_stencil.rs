use catalan_dggs::{
    geographic::Surface,
    hex_a3::Aperture,
    native::{Family, HierarchyRelation, Limits, NativeError, NativeGrid},
    polyhedra::icosahedron,
};
use std::{collections::BTreeSet, process::Command};

fn families() -> Vec<Family> {
    let mut f = vec![
        Family::Triangle,
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
    ];
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        f.push(Family::HexPower { aperture, steps: 2 });
    }
    f
}

#[test]
fn exact_heterogeneous_rows_and_reciprocal_edges_for_all_families() {
    for family in families() {
        let g = NativeGrid::icosahedral(family).unwrap();
        let down = g
            .hierarchy_stencil(0, HierarchyRelation::Children, None)
            .unwrap();
        let up = g
            .hierarchy_stencil(1, HierarchyRelation::Parents, None)
            .unwrap();
        assert_eq!((down.input_level, down.output_level), (1, 0));
        assert_eq!((up.input_level, up.output_level), (0, 1));
        let mut down_edges = BTreeSet::new();
        let mut up_edges = BTreeSet::new();
        for s in [&down, &up] {
            assert_eq!(s.offsets.len(), s.output_ranks.len() + 1);
            assert_eq!(s.offsets[0], 0);
            assert_eq!(*s.offsets.last().unwrap() as usize, s.indices.len());
            for (i, &rank) in s.output_ranks.iter().enumerate() {
                let z = g.zone_at_rank(s.output_level, rank).unwrap();
                let neighbors = match s.relation {
                    HierarchyRelation::Parents => g.parents(z).unwrap(),
                    HierarchyRelation::Children => g.children(z).unwrap(),
                };
                let mut expected = neighbors
                    .iter()
                    .map(|&z| g.zone_rank(z).unwrap())
                    .collect::<Vec<_>>();
                expected.sort_unstable();
                let actual = s.indices[s.offsets[i] as usize..s.offsets[i + 1] as usize]
                    .iter()
                    .map(|&j| s.input_ranks[j as usize])
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected, "{family:?} {rank}");
                for r in actual {
                    if s.relation == HierarchyRelation::Children {
                        down_edges.insert((rank, r));
                    } else {
                        up_edges.insert((r, rank));
                    }
                }
            }
        }
        assert_eq!(down_edges, up_edges, "{family:?}");
        if g.max_parents() > 1 {
            assert!(
                up.offsets.windows(2).any(|p| p[1] - p[0] > 1),
                "must retain shared parents"
            );
        }
    }
}

#[test]
fn patches_have_complete_related_input_union_and_exact_full_rows() {
    for family in families() {
        let g = NativeGrid::icosahedral(family).unwrap();
        for (level, relation) in [
            (0, HierarchyRelation::Children),
            (1, HierarchyRelation::Parents),
        ] {
            let full = g.hierarchy_stencil(level, relation, None).unwrap();
            let last = g.count_zones(level).unwrap() - 1;
            let selection = [
                g.zone_at_rank(level, last).unwrap(),
                g.zone_at_rank(level, 0).unwrap(),
            ];
            let patch = g
                .hierarchy_stencil(level, relation, Some(&selection))
                .unwrap();
            assert_eq!(patch.output_ranks, vec![0, last]);
            let mut union = BTreeSet::new();
            for (i, &rank) in patch.output_ranks.iter().enumerate() {
                let row = patch.indices[patch.offsets[i] as usize..patch.offsets[i + 1] as usize]
                    .iter()
                    .map(|&j| patch.input_ranks[j as usize])
                    .collect::<Vec<_>>();
                let expected = full.indices[full.offsets[rank as usize] as usize
                    ..full.offsets[rank as usize + 1] as usize]
                    .iter()
                    .map(|&j| full.input_ranks[j as usize])
                    .collect::<Vec<_>>();
                assert_eq!(row, expected);
                union.extend(row);
            }
            assert_eq!(patch.input_ranks, union.into_iter().collect::<Vec<_>>());
        }
    }
}

#[test]
fn high_level_patches_are_integer_only_with_large_global_ranks() {
    for family in [
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
    ] {
        let g = NativeGrid::new(
            icosahedron(),
            family,
            Surface::Wgs84Authalic,
            Limits {
                max_zones: 200,
                max_visits: 2000,
                max_sites: 1,
            },
        )
        .unwrap();
        let level = g.max_level();
        let last = g.count_zones(level).unwrap() - 1;
        if family == Family::Hexagon4 {
            assert!(last > 2u128.pow(53));
        }
        let z = g.zone_at_rank(level, last).unwrap();
        let s = g
            .hierarchy_stencil(level, HierarchyRelation::Parents, Some(&[z]))
            .unwrap();
        assert_eq!(s.output_ranks, vec![last]);
        assert!(s.input_ranks.len() < 200);
        assert!(
            g.hierarchy_stencil(level, HierarchyRelation::Parents, None)
                .is_err()
        );
    }
}

#[test]
fn boundaries_duplicates_wrong_levels_and_budgets_fail() {
    let g = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    let z = g.zone_at_rank(1, 0).unwrap();
    assert!(
        g.hierarchy_stencil(0, HierarchyRelation::Parents, None)
            .is_err()
    );
    assert!(
        g.hierarchy_stencil(g.max_level(), HierarchyRelation::Children, None)
            .is_err()
    );
    assert!(
        g.hierarchy_stencil(1, HierarchyRelation::Parents, Some(&[]))
            .is_err()
    );
    assert!(
        g.hierarchy_stencil(1, HierarchyRelation::Parents, Some(&[z, z]))
            .is_err()
    );
    assert!(
        g.hierarchy_stencil(0, HierarchyRelation::Children, Some(&[z]))
            .is_err()
    );
    let small = NativeGrid::new(
        icosahedron(),
        Family::Hexagon13,
        Surface::Wgs84Authalic,
        Limits {
            max_zones: 12,
            max_visits: 12,
            max_sites: 1,
        },
    )
    .unwrap();
    assert!(matches!(
        small.hierarchy_stencil(0, HierarchyRelation::Children, None),
        Err(NativeError::ResourceLimit)
    ));
}

#[test]
fn cli_exports_exact_schema_and_rejects_invalid_relation() {
    let bin = env!("CARGO_BIN_EXE_mbd");
    let args = [
        "--family",
        "hex",
        "--aperture",
        "7",
        "--base",
        "icosahedron",
        "--hex-geometry",
        "interpolating",
        "hierarchy-stencil",
        "1",
        "--relation",
        "parents",
    ];
    let result = Command::new(bin).args(args).output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let doc: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(doc["schema"], "catalan-hierarchy-stencil-v1");
    assert_eq!(doc["layout"], "csr-input-rows-v1");
    assert_eq!(doc["relation"], "parents");
    assert_eq!(doc["inputLevel"], 0);
    assert_eq!(doc["outputLevel"], 1);
    assert_eq!(doc["outputRanks"].as_array().unwrap().len(), 72);
    assert!(doc["outputRanks"][0].is_string());
    assert!(
        !Command::new(bin)
            .args(["hierarchy-stencil", "1", "--relation", "invalid"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        !Command::new(bin)
            .args(["stencil", "1", "--relation", "parents"])
            .output()
            .unwrap()
            .status
            .success()
    );
}
