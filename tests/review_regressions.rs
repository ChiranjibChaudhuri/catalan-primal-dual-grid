use catalan_dggs::{
    Vec3,
    analytic_base::{slice_dice_inverse, warp_triangle},
    dggs::DggsError,
    geographic::Surface,
    hex_a3::Aperture,
    lookup::{FaceLocator, LookupError},
    native::{Family, Limits, NativeError, NativeGrid},
    polyhedra::icosahedron,
};

#[test]
fn inverse_rejects_nearly_flat_spherical_faces_in_either_orientation() {
    let rotation = glam::DQuat::from_axis_angle(Vec3::new(1., 2., 3.).normalize(), 0.71);
    let a = rotation * Vec3::X;
    let c = rotation * Vec3::new(3.13f64.cos(), 3.13f64.sin(), 0.);
    for height in [1e-14, 1e-12] {
        let b = rotation * Vec3::new(1.2f64.cos(), 1.2f64.sin(), height).normalize();
        assert!(slice_dice_inverse([b, a, c], [0., 0.63, 0.37]).is_err());
        assert!(slice_dice_inverse([b, c, a], [0., 0.37, 0.63]).is_err());
    }
}

#[test]
fn base_constructors_validate_configuration_before_base_generation() {
    let invalid = Surface::Sphere { radius: f64::NAN };
    for result in [
        NativeGrid::paper(4, invalid, Limits::default(), 0),
        NativeGrid::analytical(Family::Triangle, 16, invalid, Limits::default(), 0),
        NativeGrid::paper_with_family(Family::Hexagon, 4, invalid, Limits::default(), 0),
    ] {
        assert!(matches!(result, Err(NativeError::Geographic(_))));
    }
    let limits = Limits {
        max_zones: 0,
        ..Limits::default()
    };
    assert!(matches!(
        NativeGrid::paper(4, Surface::Wgs84Authalic, limits, 0),
        Err(NativeError::Parameter("resource limits"))
    ));
}

#[test]
fn unsupported_paper_lookup_dimensions_are_rejected_before_base_generation() {
    // k=5 exceeds the locator's four-million-bucket ceiling. A zero base
    // budget makes the ordering observable without allocating a large mesh.
    assert!(matches!(
        NativeGrid::paper(5, Surface::Wgs84Authalic, Limits::default(), 0),
        Err(NativeError::Mbd(DggsError::Lookup(LookupError::Dimensions)))
    ));
}

#[test]
fn scalar_centroid_relationships_do_not_enumerate_child_collections() {
    for family in [
        Family::Triangle,
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
        Family::HexPower {
            aperture: Aperture::Thirteen,
            steps: 2,
        },
    ] {
        let g = NativeGrid::new(
            icosahedron(),
            family,
            Surface::Wgs84Authalic,
            Limits {
                max_zones: 1,
                max_visits: 1,
                max_sites: 200_000,
            },
        )
        .unwrap();
        let root = g.zone_at_rank(0, 0).unwrap();
        let c = g.centroid_child(root).unwrap();
        assert_eq!(g.centroid_parent(c).unwrap(), Some(root));
        assert!(g.is_centroid_child(c).unwrap());
        assert_eq!(g.centroid_parent(root).unwrap(), None);
        let last = g.zone_at_rank(g.max_level(), 0).unwrap();
        assert!(g.centroid_child(last).is_err());
    }
}

#[test]
fn analytical_warp_accepts_all_corner_permutations() {
    let p = warp_triangle([Vec3::X, Vec3::Y, Vec3::Z], [0.2, 0.3, 0.5]).unwrap();
    let vertices = [Vec3::X, Vec3::Y, Vec3::Z];
    let bary = [0.2, 0.3, 0.5];
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let q = warp_triangle(order.map(|i| vertices[i]), order.map(|i| bary[i])).unwrap();
        assert!((p - q).length() < 1e-15);
    }
}

#[test]
fn inverse_thin_face_slices_stay_on_arc_and_respect_reflection() {
    let rotation = glam::DQuat::from_axis_angle(Vec3::new(1., 2., 3.).normalize(), 0.71);
    let a = rotation * Vec3::X;
    let c = rotation * Vec3::new(3.13f64.cos(), 3.13f64.sin(), 0.);
    let arc = a.cross(c).length().atan2(a.dot(c));
    for h in [1e-6, 1e-8] {
        let b = rotation * Vec3::new(1.2f64.cos(), 1.2f64.sin(), h).normalize();
        let p = slice_dice_inverse([b, a, c], [0., 0.63, 0.37]).unwrap();
        let q = slice_dice_inverse([b, c, a], [0., 0.37, 0.63]).unwrap();
        assert!(
            (p - q).length() < 3e-12,
            "h={h} distance={}",
            (p - q).length()
        );
        let distance = |x: Vec3, y: Vec3| x.cross(y).length().atan2(x.dot(y));
        assert!((distance(a, p) + distance(p, c) - arc).abs() < 3e-12);
    }
}

#[test]
fn inverse_normalizes_accepted_near_unit_vertices() {
    let e = 0.00015f64;
    let vertices = [Vec3::Z, Vec3::X, Vec3::new(-e.cos(), e.sin(), 0.)];
    let reference = slice_dice_inverse(vertices, [0., 0.63, 0.37]).unwrap();
    for scale in [1. + 9e-13, 1. - 9e-13] {
        let v = vertices.map(|p| p * scale);
        let p = slice_dice_inverse(v, [0., 0.63, 0.37]).unwrap();
        let q = slice_dice_inverse([v[0], v[2], v[1]], [0., 0.37, 0.63]).unwrap();
        assert!((p - reference).length() < 2e-12);
        assert!((p - q).length() < 2e-12);
    }
}

#[test]
fn lookup_limits_total_candidate_storage_including_polar_faces() {
    use catalan_dggs::mesh::TriMesh;
    let mut vertices = vec![Vec3::Z, -Vec3::Z];
    for i in 0..8 {
        let a = std::f64::consts::TAU * i as f64 / 8.;
        vertices.push(Vec3::new(a.cos(), a.sin(), 0.));
    }
    let mut faces = Vec::new();
    for i in 0..8u32 {
        let a = 2 + i;
        let b = 2 + (i + 1) % 8;
        faces.push([0, a, b]);
        faces.push([1, b, a]);
    }
    let mesh = TriMesh::new(vertices, faces).unwrap();
    // A single latitude row touches both poles. Every face must enter every
    // longitude bucket: bucket count alone cannot bound candidate storage.
    assert!(matches!(
        FaceLocator::new_with_candidate_budget(mesh.clone(), 1, 100, 100),
        Err(LookupError::CandidateLimit)
    ));
    assert!(matches!(
        FaceLocator::new_intersections_with_candidate_budget(mesh.clone(), 1, 100, 100),
        Err(LookupError::CandidateLimit)
    ));
    let loc = FaceLocator::new_with_candidate_budget(mesh, 1, 100, 1600).unwrap();
    assert_eq!(loc.candidates(Vec3::X).unwrap().len(), 16);
}

#[test]
fn inverse_matches_high_precision_oracle_for_near_endpoint_slice() {
    // Reference computed independently with 60-digit spherical-area bisection
    // from the normalized exact f64 input directions.
    let vertices = [
        Vec3::new(-0.29797560418688973, 0.8898075006491283, -0.345619951822822),
        Vec3::new(
            -0.29775303493963357,
            0.889936401302314,
            -0.34547985733082054,
        ),
        Vec3::new(
            0.29781601519386564,
            -0.8899967872153617,
            0.34526995212497313,
        ),
    ];
    let bary = [0.6735746177995495, 0.25650109633744084, 0.06992428586300964];
    let reference = Vec3::new(-0.14897646135010364, 0.5039995348466696, -0.850758768886893);
    let p = slice_dice_inverse(vertices, bary).unwrap();
    let q = slice_dice_inverse(
        [vertices[0], vertices[2], vertices[1]],
        [bary[0], bary[2], bary[1]],
    )
    .unwrap();
    assert!(
        (p - reference).length() < 1e-11,
        "error={}",
        (p - reference).length()
    );
    assert!((p - q).length() < 1e-11);
}
