use catalan_dggs::{
    Vec3,
    hex_a3::{HexA3, HexCell, HexError},
    hex_metric::HexQuery,
    mesh::signed_triangle_area,
    polyhedra::icosahedron,
};

#[test]
fn sparse_metrics_match_independently_materialized_levels() {
    let grid = HexA3::new(icosahedron()).unwrap();
    for w in 0..=4 {
        let reference = grid.materialize(w, 1000).unwrap();
        let mut query = HexQuery::new(&grid, 10000);
        for vertex in 0..grid.cell_count(w).unwrap() {
            let cell = HexCell {
                resolution: w,
                vertex,
            };
            let p = query.center(cell).unwrap();
            assert!((p - reference.center(cell).unwrap()).length() < 2e-15);
            let polygon = query.boundary(cell).unwrap();
            let expected = reference.boundary(cell).unwrap();
            assert_eq!(polygon.len(), expected.len());
            for x in polygon {
                assert!(expected.iter().any(|y| (x - *y).length() < 2e-13));
            }
            assert!((query.area(cell).unwrap() - reference.area(cell).unwrap()).abs() < 2e-14);
            assert_eq!(query.point_to_cell(p, w).unwrap(), cell);
        }
        // Independent circumcenter oracle: on moderate-scale levels w=0..=4,
        // every circumcenter must be equidistant from all three face vertices
        // and agree with the algebraic plane normal `(b - a) x (c - a)`.
        let mesh = reference.primal_mesh();
        for f in 0..mesh.faces().len() as u32 {
            let pts = mesh.face_vertices(f).unwrap();
            let c = catalan_dggs::hex_metric::circumcenter(pts).unwrap();
            let oracle = (pts[1] - pts[0]).cross(pts[2] - pts[0]).normalize();
            assert!(
                (c - oracle).length() < 1e-13,
                "circumcenter diverged from plane-normal oracle at w={w} f={f}"
            );
            let r0 = (c - pts[0]).length_squared();
            for p in &pts[1..] {
                assert!(((c - *p).length_squared() - r0).abs() < 1e-13);
            }
        }
        for i in 0..101 {
            let p = Vec3::new((i as f64 * 1.7).sin(), (i as f64 * 2.3).cos(), 0.31).normalize();
            let want = (0..grid.cell_count(w).unwrap())
                .min_by(|&a, &b| {
                    let da = (p - reference
                        .center(HexCell {
                            resolution: w,
                            vertex: a,
                        })
                        .unwrap())
                    .length_squared();
                    let db = (p - reference
                        .center(HexCell {
                            resolution: w,
                            vertex: b,
                        })
                        .unwrap())
                    .length_squared();
                    da.total_cmp(&db).then(a.cmp(&b))
                })
                .unwrap();
            assert_eq!(query.point_to_cell(p, w).unwrap().vertex, want);
        }
    }
}

#[test]
fn fine_queries_remain_local_and_preserve_center_identity() {
    let grid = HexA3::new(icosahedron()).unwrap();
    for w in [10, 16, 22, 26, 30] {
        let n = grid.cell_count(w).unwrap();
        for vertex in [0, 11, n / 3, n / 2, n - 1] {
            let mut query = HexQuery::new(&grid, 20000);
            let c = HexCell {
                resolution: w,
                vertex,
            };
            let p = query.center(c).unwrap();
            assert_eq!(query.point_to_cell(p, w).unwrap(), c, "w={w}, v={vertex}");
            let area = query.area(c).unwrap();
            assert!(
                area.is_finite() && area > 0.0,
                "w={w}, v={vertex}, area={area}"
            );
            assert!(query.evaluated_sites() < 20000);
        }
    }
}

#[test]
fn invalid_indices_and_sparse_budgets_are_checked() {
    let grid = HexA3::new(icosahedron()).unwrap();
    let mut q = HexQuery::new(&grid, 1);
    assert!(matches!(
        q.center(HexCell {
            resolution: 4,
            vertex: 100
        }),
        Err(HexError::ResourceLimit)
    ));
    assert!(
        q.center(HexCell {
            resolution: 31,
            vertex: 0
        })
        .is_err()
    );
    assert!(
        q.center(HexCell {
            resolution: 0,
            vertex: 12
        })
        .is_err()
    );
    assert!(q.point_to_cell(Vec3::ZERO, 3).is_err());
}

#[test]
fn small_triangle_area_avoids_global_cross_product_cancellation() {
    let a = Vec3::new(1.0, 2.0, 3.0).normalize();
    let u = a.cross(Vec3::X).normalize();
    let v = a.cross(u);
    for h in [1e-4, 1e-8, 1e-10] {
        let b = (a + h * u).normalize();
        let c = (a + h * v).normalize();
        let area = signed_triangle_area([a, b, c]);
        assert!(
            (area / (h * h / 2.0) - 1.0).abs() < 1e-5,
            "h={h}, area={area}"
        );
    }
}

#[test]
fn sparse_random_queries_cover_every_supported_level() {
    let grid = HexA3::new(icosahedron()).unwrap();
    let mut seed = 123456789u64;
    for w in 0..=30 {
        let n = grid.cell_count(w).unwrap();
        for _ in 0..8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let cell = HexCell {
                resolution: w,
                vertex: seed % n,
            };
            let mut q = HexQuery::new(&grid, 20000);
            let p = q.center(cell).unwrap();
            assert_eq!(q.point_to_cell(p, w).unwrap(), cell);
            let point = Vec3::new(
                (seed as f64).sin(),
                (seed.rotate_left(17) as f64).cos(),
                0.23,
            )
            .normalize();
            let found = q.point_to_cell(point, w).unwrap();
            let center = q.center(found).unwrap();
            let distance = (point - center).length_squared();
            for neighbor in grid.neighbors(found).unwrap() {
                let nd = (point - q.center(neighbor).unwrap()).length_squared();
                assert!(nd + 128.0 * f64::EPSILON * distance + 1e-29 >= distance);
            }
        }
    }
}
