#[cfg(feature = "experimental-pentagon-calibration")]
use catalan_dggs::polyhedra::icosahedron;
use catalan_dggs::{
    Vec3,
    analytic_base::paper_pentakis_base,
    hex_a3::{Aperture, HexA3, HexCell, HexError, HexGeometry},
    hex_metric::HexQuery,
    mesh::TriMesh,
};

#[test]
#[cfg(feature = "experimental-pentagon-calibration")]
fn balanced_pentagons_keep_their_ideal_area_at_deep_levels() {
    let base = paper_pentakis_base(2, 960).unwrap();
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let grid = HexA3::with_aperture(base.clone(), aperture)
            .unwrap()
            .with_geometry(HexGeometry::BalancedPentagons)
            .unwrap();
        let pentagons: Vec<_> = (0..base.vertices().len() as u64)
            .filter(|&vertex| {
                grid.neighbors(HexCell {
                    resolution: 0,
                    vertex,
                })
                .unwrap()
                .len()
                    == 5
            })
            .collect();
        assert_eq!(pentagons.len(), 12);
        for resolution in [1, 3, 6] {
            let mut query = HexQuery::new(&grid, 200_000);
            for &vertex in &pentagons {
                let ratio = query.area(HexCell { resolution, vertex }).unwrap()
                    * grid.cell_count(resolution).unwrap() as f64
                    / (4.0 * std::f64::consts::PI);
                assert!(
                    (ratio - 1.0).abs() < 2e-8,
                    "aperture={aperture:?} level={resolution} vertex={vertex} ratio={ratio}"
                );
            }
        }
    }
}

#[test]
#[cfg(feature = "experimental-pentagon-calibration")]
fn correction_rejects_adjacent_or_irregular_pentagons() {
    assert!(matches!(
        HexA3::new(icosahedron())
            .unwrap()
            .with_geometry(HexGeometry::BalancedPentagons),
        Err(HexError::GeometryDomain)
    ));
    let base = paper_pentakis_base(1, 240).unwrap();
    let grid = HexA3::new(base.clone()).unwrap();
    let center = base.vertices()[0];
    let neighbor = grid
        .neighbors(HexCell {
            resolution: 0,
            vertex: 0,
        })
        .unwrap()[0]
        .vertex as usize;
    for angle_only in [false, true] {
        let mut vertices = base.vertices().to_vec();
        vertices[neighbor] = if angle_only {
            glam::DQuat::from_axis_angle(center, 0.001) * vertices[neighbor]
        } else {
            (vertices[neighbor] + center * 0.002).normalize()
        };
        let bad = TriMesh::new(vertices, base.faces().to_vec()).unwrap();
        assert!(matches!(
            HexA3::new(bad)
                .unwrap()
                .with_geometry(HexGeometry::BalancedPentagons),
            Err(HexError::GeometryDomain)
        ));
    }
}

#[test]
fn intrinsic_sparse_and_materialized_geometry_and_lookup_agree() {
    let base = paper_pentakis_base(0, 60).unwrap();
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let grid = HexA3::with_aperture(base.clone(), aperture)
            .unwrap()
            .with_geometry(HexGeometry::Intrinsic)
            .unwrap();
        for resolution in 1..=2 {
            let full = grid.materialize(resolution, 6000).unwrap();
            let n = grid.cell_count(resolution).unwrap();
            let mut query = HexQuery::new(&grid, 20000);
            let mut total = 0.0;
            for vertex in 0..n {
                let cell = HexCell { resolution, vertex };
                let area = full.area(cell).unwrap();
                total += area;
                assert!(area > 0.0);
                if vertex % 7 == 0 {
                    assert!(
                        (query.center(cell).unwrap() - full.center(cell).unwrap()).length() < 3e-15
                    );
                    assert!((query.area(cell).unwrap() / area - 1.0).abs() < 3e-11);
                }
            }
            assert!((total - 4.0 * std::f64::consts::PI).abs() < 2e-12);
            for i in 0..60 {
                let p = Vec3::new((i as f64 * 1.7).sin(), (i as f64 * 2.3).cos(), 0.31).normalize();
                let found = query.point_to_cell(p, resolution).unwrap();
                assert_eq!(found, full.point_to_cell(p).unwrap());
                let nearest = (0..n)
                    .min_by(|&a, &b| {
                        let distance = |vertex| {
                            (p - full.center(HexCell { resolution, vertex }).unwrap())
                                .length_squared()
                        };
                        distance(a).total_cmp(&distance(b)).then(a.cmp(&b))
                    })
                    .unwrap();
                assert_eq!(found.vertex, nearest);
            }
        }
    }
}

#[test]
fn correction_is_rotation_equivariant_and_retains_birth_coordinates() {
    let base = paper_pentakis_base(2, 960).unwrap();
    let rotation = glam::DQuat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 0.713);
    let rotated = TriMesh::new(
        base.vertices().iter().map(|&p| rotation * p).collect(),
        base.faces().to_vec(),
    )
    .unwrap();
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let grid = HexA3::with_aperture(base.clone(), aperture)
            .unwrap()
            .with_geometry(HexGeometry::Intrinsic)
            .unwrap();
        let other = HexA3::with_aperture(rotated.clone(), aperture)
            .unwrap()
            .with_geometry(HexGeometry::Intrinsic)
            .unwrap();
        let mut q = HexQuery::new(&grid, 50000);
        let mut r = HexQuery::new(&other, 50000);
        for resolution in [1, 3, 6] {
            for vertex in [
                0,
                grid.cell_count(0).unwrap(),
                grid.cell_count(1).unwrap() - 1,
                grid.cell_count(resolution).unwrap() - 1,
            ] {
                let cell = HexCell { resolution, vertex };
                let p = q.center(cell).unwrap();
                assert!((rotation * p - r.center(cell).unwrap()).length() < 2e-14);
                assert!(
                    (p - q
                        .center(HexCell {
                            resolution: resolution + 1,
                            vertex
                        })
                        .unwrap())
                    .length()
                        < 1e-15
                );
            }
        }
        let mut tiny = HexQuery::new(&grid, 1);
        assert!(matches!(
            tiny.area(HexCell {
                resolution: 3,
                vertex: grid.cell_count(3).unwrap() - 1
            }),
            Err(HexError::ResourceLimit)
        ));
    }
}

#[test]
fn legacy_pentagon_contraction_matches_the_planar_stencil_prediction() {
    let base = paper_pentakis_base(4, 16000).unwrap();
    let cosine = (std::f64::consts::TAU / 5.0).cos();
    for (aperture, predicted) in [
        (
            Aperture::Three,
            4.0 * (std::f64::consts::PI / 5.0).cos().powi(2) / 3.0,
        ),
        (Aperture::Four, 1.0),
        (Aperture::Seven, (5.0 + 4.0 * cosine) / 7.0),
        (Aperture::Thirteen, (10.0 + 6.0 * cosine) / 13.0),
    ] {
        let grid = HexA3::with_aperture(base.clone(), aperture).unwrap();
        let mut q = HexQuery::new(&grid, 20000);
        let area = |query: &mut HexQuery<'_>, resolution| {
            query
                .area(HexCell {
                    resolution,
                    vertex: 0,
                })
                .unwrap()
                * grid.cell_count(resolution).unwrap() as f64
        };
        let ratio = area(&mut q, 6) / area(&mut q, 5);
        assert!(
            (ratio - predicted).abs() < 1e-6,
            "{aperture:?} {ratio} {predicted}"
        );
    }
}

#[test]
fn intrinsic_refinement_prevents_exponential_pentagon_area_decay() {
    let base = paper_pentakis_base(4, 16000).unwrap();
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let grid = HexA3::with_aperture(base.clone(), aperture)
            .unwrap()
            .with_geometry(HexGeometry::Intrinsic)
            .unwrap();
        let mut q = HexQuery::new(&grid, 50000);
        for resolution in [2, 4, 6, 8] {
            let cell = HexCell {
                resolution,
                vertex: 0,
            };
            let ratio = q.area(cell).unwrap() * grid.cell_count(resolution).unwrap() as f64
                / (4.0 * std::f64::consts::PI);
            assert!(
                (0.75..1.15).contains(&ratio),
                "{aperture:?} {resolution} {ratio}"
            );
        }
    }
}

#[test]
fn native_geometry_policy_has_a_distinct_identity_and_preserves_legacy() {
    use catalan_dggs::{
        geographic::Surface,
        native::{Family, Limits, NativeGrid},
    };
    let legacy = NativeGrid::paper_with_family(
        Family::Hexagon,
        2,
        Surface::Wgs84Authalic,
        Limits::default(),
        960,
    )
    .unwrap();
    let before = legacy.configuration_id().to_owned();
    let zone = legacy.zone_at_rank(2, 123).unwrap();
    let old_id = legacy.text_id(zone).unwrap();
    let intrinsic = legacy
        .clone()
        .with_hex_geometry(HexGeometry::Intrinsic)
        .unwrap();
    assert_ne!(intrinsic.configuration_id(), before);
    assert!(intrinsic.parse_id(&old_id).is_err());
    assert_eq!(
        intrinsic
            .parse_id(&intrinsic.text_id(zone).unwrap())
            .unwrap(),
        zone
    );
    let reverted = intrinsic
        .with_hex_geometry(HexGeometry::Interpolating)
        .unwrap();
    assert_eq!(reverted.configuration_id(), before);
    assert_eq!(reverted.text_id(zone).unwrap(), old_id);
    assert!(
        NativeGrid::paper(0, Surface::Wgs84Authalic, Limits::default(), 60)
            .unwrap()
            .with_hex_geometry(HexGeometry::Intrinsic)
            .is_err()
    );
}

#[test]
fn cli_selects_intrinsic_geometry_and_rejects_inapplicable_choices() {
    use std::process::Command;
    let common = ["--family", "hex", "--base", "paper", "--refinements", "2"];
    let execute = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_mbd"))
            .args(common)
            .args(extra)
            .output()
            .unwrap()
    };
    let old = execute(&["info"]);
    assert!(old.status.success());
    let new = execute(&["--hex-geometry", "intrinsic", "info"]);
    assert!(new.status.success());
    let old: serde_json::Value = serde_json::from_slice(&old.stdout).unwrap();
    let new: serde_json::Value = serde_json::from_slice(&new.stdout).unwrap();
    assert_eq!(new["hexGeometry"], "Intrinsic");
    assert_ne!(old["dggrs"], new["dggrs"]);
    assert!(
        !execute(&["--hex-geometry", "balanced", "info"])
            .status
            .success()
    );
    assert!(
        !Command::new(env!("CARGO_BIN_EXE_mbd"))
            .args([
                "--family",
                "triangle",
                "--base",
                "icosahedron",
                "--hex-geometry",
                "intrinsic",
                "info"
            ])
            .output()
            .unwrap()
            .status
            .success()
    );
    let located = execute(&["--hex-geometry", "intrinsic", "zone", "43.65,-79.38", "6"]);
    assert!(
        located.status.success(),
        "{}",
        String::from_utf8_lossy(&located.stderr)
    );
}

#[test]
fn intrinsic_sparse_centers_and_areas_cover_the_checked_upper_domain() {
    let base = paper_pentakis_base(4, 16000).unwrap();
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let grid = HexA3::with_aperture(base.clone(), aperture)
            .unwrap()
            .with_geometry(HexGeometry::Intrinsic)
            .unwrap();
        for resolution in 0..=30 {
            let Ok(n) = grid.cell_count(resolution) else {
                continue;
            };
            for vertex in [0, 11, n / 3, n / 2, n - 1] {
                let mut q = HexQuery::new(&grid, 20000);
                let cell = HexCell { resolution, vertex };
                let p = q.center(cell).unwrap();
                assert_eq!(
                    q.point_to_cell(p, resolution).unwrap(),
                    cell,
                    "{aperture:?} {resolution} {vertex}"
                );
                assert!(q.area(cell).unwrap() > 0.0);
                assert!(q.evaluated_sites() < 20000);
            }
        }
    }
}

#[test]
fn grouped_intrinsic_geometry_matches_primitive_refinement_steps() {
    use catalan_dggs::{
        geographic::Surface,
        native::{Family, Limits, NativeGrid},
    };
    let base = paper_pentakis_base(1, 240).unwrap();
    for aperture in [
        Aperture::Three,
        Aperture::Four,
        Aperture::Seven,
        Aperture::Thirteen,
    ] {
        let group = NativeGrid::new(
            base.clone(),
            Family::HexPower { aperture, steps: 2 },
            Surface::Sphere { radius: 1.0 },
            Limits::default(),
        )
        .unwrap()
        .with_hex_geometry(HexGeometry::Intrinsic)
        .unwrap();
        let primitive = HexA3::with_aperture(base.clone(), aperture)
            .unwrap()
            .with_geometry(HexGeometry::Intrinsic)
            .unwrap();
        assert_eq!(
            group.count_zones(1).unwrap(),
            primitive.cell_count(2).unwrap() as u128
        );
        let mut q = HexQuery::new(&primitive, 20000);
        for vertex in [0, 123, primitive.cell_count(2).unwrap() - 1] {
            let zone = group.zone_at_rank(1, vertex as u128).unwrap();
            let cell = HexCell {
                resolution: 2,
                vertex,
            };
            assert!((group.center(zone).unwrap() - q.center(cell).unwrap()).length() < 1e-15);
            assert!((group.area(zone).unwrap() / q.area(cell).unwrap() - 1.0).abs() < 1e-12);
            let p = q.center(cell).unwrap();
            assert_eq!(group.query().point_to_zone(p, 1).unwrap(), zone);
        }
    }
}

#[test]
#[cfg(feature = "experimental-pentagon-calibration")]
fn rejected_radius_correction_reports_its_known_deep_failure() {
    let grid = HexA3::new(paper_pentakis_base(4, 16000).unwrap())
        .unwrap()
        .with_geometry(HexGeometry::BalancedPentagons)
        .unwrap();
    assert!(matches!(
        HexQuery::new(&grid, 20000).area(HexCell {
            resolution: 8,
            vertex: 7682
        }),
        Err(HexError::NotDelaunay)
    ));
}
