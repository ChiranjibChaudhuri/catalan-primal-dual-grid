mod common;
use catalan_dggs::{bim::BimCell, dggs::Mbd};
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn every_neighbor_matches_independent_shared_edge_geometry() {
    for mesh in [
        common::tetrahedron(),
        common::octahedron(),
        common::icosahedron(),
    ] {
        let dggs = Mbd::new(mesh.clone()).unwrap();
        for w in 0..=4 {
            let mut cells = Vec::new();
            for face in 0..mesh.faces().len() as u32 {
                let mut level = vec![BimCell {
                    face,
                    resolution: 0,
                    a: 0,
                    b: 0,
                    c: 0,
                }];
                for _ in 0..w {
                    level = level
                        .into_iter()
                        .flat_map(|c| c.children().unwrap())
                        .collect();
                }
                cells.extend(level);
            }
            // Quantized coordinates are used only as an independent small-level
            // geometry oracle; production neighbors use integer transforms.
            let mut edges: BTreeMap<_, Vec<_>> = BTreeMap::new();
            for &cell in &cells {
                let v = dggs
                    .vertices(cell)
                    .unwrap()
                    .map(|p| p.to_array().map(|x| (x * 1e11).round() as i64));
                for i in 0..3 {
                    let mut e = [v[(i + 1) % 3], v[(i + 2) % 3]];
                    e.sort();
                    edges.entry(e).or_default().push(cell);
                }
            }
            assert!(edges.values().all(|e| e.len() == 2));
            let mut expected: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
            for e in edges.values() {
                expected.entry(e[0]).or_default().insert(e[1]);
                expected.entry(e[1]).or_default().insert(e[0]);
            }
            for cell in cells {
                let ns = dggs.neighbors(cell).unwrap();
                assert_eq!(ns.into_iter().collect::<BTreeSet<_>>(), expected[&cell]);
                assert!(!ns.contains(&cell));
                for n in ns {
                    assert!(dggs.neighbors(n).unwrap().contains(&cell));
                }
            }
        }
    }
}
