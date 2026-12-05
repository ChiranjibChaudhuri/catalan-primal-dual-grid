use catalan_dggs::{
    Vec3,
    geographic::{Crs, GeoExtent, Surface},
    spherical::SphericalPolygon,
};

#[test]
fn convex_spherical_intersection_distinguishes_contact_from_area() {
    let octant = SphericalPolygon::new(vec![Vec3::X, Vec3::Y, Vec3::Z]).unwrap();
    assert!((octant.area() - std::f64::consts::FRAC_PI_2).abs() < 1e-14);
    let inner = SphericalPolygon::new(vec![
        Vec3::new(2., 1., 1.),
        Vec3::new(1., 2., 1.),
        Vec3::new(1., 1., 2.),
    ])
    .unwrap();
    assert!(octant.contains_polygon(&inner));
    assert!(octant.overlaps(&inner));
    assert!((octant.intersection_area(&inner) - inner.area()).abs() < 1e-14);
    let adjacent = SphericalPolygon::new(vec![Vec3::Y, -Vec3::X, Vec3::Z]).unwrap();
    assert!(!octant.overlaps(&adjacent));
    assert!(octant.contains(Vec3::X));
    assert!(!inner.contains(Vec3::X));
    assert!(SphericalPolygon::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y]).is_err());
}

#[test]
fn polygon_constructor_rejects_repeated_traversal() {
    let a = Vec3::new(1., 0., 1.).normalize();
    let b = Vec3::new(0., 1., 1.).normalize();
    assert!(SphericalPolygon::new(vec![a, b, Vec3::Z, a, b, Vec3::Z]).is_err());

    // Distinct-vertex winding-2 loop around the north pole (every local turn is
    // strictly convex and total area < 2*pi, so only the global winding guard rejects it).
    let s = Surface::Sphere { radius: 1. };
    let double_wound = [0.0, 120.0, -120.0, 10.0, 130.0, -110.0]
        .into_iter()
        .map(|lon| s.direction(60.0, lon).unwrap())
        .collect();
    assert!(SphericalPolygon::new(double_wound).is_err());
}

#[test]
fn extent_longitude_identifies_both_dateline_representations() {
    let extent = GeoExtent::new(-10., -180., 10., -180.).unwrap();
    assert!(extent.contains([0., 180.]));
    assert!(extent.contains([0., -180.]));
    let extent = GeoExtent::new(-10., 170., 10., 180.).unwrap();
    assert!(extent.contains([0., -180.]));
}

#[test]
fn adjacent_fine_triangles_have_zero_area_intersection() {
    use catalan_dggs::{
        bim::BimCell,
        native::{Family, NativeGrid, Zone},
    };
    let grid = NativeGrid::icosahedral(Family::Triangle).unwrap();
    let a = Zone::Triangle(BimCell {
        face: 0,
        resolution: 30,
        a: 110224801,
        b: 1073393797,
        c: 963865049,
    });
    let b = Zone::Triangle(BimCell {
        face: 0,
        resolution: 30,
        a: 110224801,
        b: 1073393796,
        c: 963865049,
    });
    assert!(grid.are_neighbors(a, b).unwrap());
    assert!(!grid.polygon(a).unwrap().overlaps(&grid.polygon(b).unwrap()));
    use catalan_dggs::hex_a3::HexCell;
    let hex = NativeGrid::icosahedral(Family::Hexagon).unwrap();
    let a = Zone::Hexagon(HexCell {
        resolution: 20,
        vertex: 22305937966,
    });
    let b = Zone::Hexagon(HexCell {
        resolution: 20,
        vertex: 15065708400,
    });
    assert!(hex.are_neighbors(a, b).unwrap());
    assert!(!hex.polygon(a).unwrap().overlaps(&hex.polygon(b).unwrap()));
}

#[test]
fn authalic_coordinates_round_trip_and_honor_crs_axis_order() {
    let surface = Surface::Wgs84Authalic;
    for lat in [-90., -89.9999, -45., 0., 23.5, 89.9999, 90.] {
        for lon in [-180., -97., 0., 179.9] {
            let p = surface.from_crs(Crs::Epsg4326, [lat, lon]).unwrap();
            let [x, y] = surface.to_crs(Crs::Crs84, p).unwrap();
            assert!((lat - y).abs() < 2e-8, "{lat} -> {y}");
            if lat.abs() < 90. {
                assert!((x - lon).abs() < 1e-10)
            }
        }
    }
    assert!(surface.from_crs(Crs::Crs84, [0., 91.]).is_err());
    assert!(surface.from_crs(Crs::Crs84, [f64::NAN, 0.]).is_err());
    assert!((surface.radius() - 6371007.180918474).abs() < 1e-8);
    assert!(
        (surface
            .direction(45., 0.)
            .unwrap()
            .z
            .atan2(surface.direction(45., 0.).unwrap().x)
            .to_degrees()
            - 44.8717028734)
            .abs()
            < 1e-9
    );
}

#[test]
fn geographic_bounds_include_arc_extrema_and_wrap_dateline() {
    let s = Surface::Sphere { radius: 1. };
    let polygon = SphericalPolygon::new(vec![
        s.direction(30., -60.).unwrap(),
        s.direction(30., 60.).unwrap(),
        s.direction(0., 0.).unwrap(),
    ])
    .unwrap();
    let extent = GeoExtent::from_polygon(&polygon, s).unwrap();
    assert!(extent.north > 49. && extent.north < 50.);
    for p in polygon.refined(100).unwrap() {
        assert!(extent.contains(s.geographic(p).unwrap()))
    }
    let wrapped = SphericalPolygon::new(vec![
        s.direction(-10., 170.).unwrap(),
        s.direction(-10., -170.).unwrap(),
        s.direction(20., 180.).unwrap(),
    ])
    .unwrap();
    let extent = GeoExtent::from_polygon(&wrapped, s).unwrap();
    assert!(extent.west > extent.east);
    assert!(
        GeoExtent::new(-1., 179., 1., -179.)
            .unwrap()
            .intersects_polygon(&wrapped, s)
            .unwrap()
    );
    assert!(
        !GeoExtent::new(-1., -1., 1., 1.)
            .unwrap()
            .intersects_polygon(&wrapped, s)
            .unwrap()
    );
    let polar = SphericalPolygon::new(vec![
        s.direction(80., 0.).unwrap(),
        s.direction(80., 120.).unwrap(),
        s.direction(80., -120.).unwrap(),
    ])
    .unwrap();
    let extent = GeoExtent::from_polygon(&polar, s).unwrap();
    assert_eq!(extent.north, 90.);
    assert_eq!((extent.west, extent.east), (-180., 180.));
    assert!(
        GeoExtent::new(89., -1., 90., 1.)
            .unwrap()
            .intersects_polygon(&polar, s)
            .unwrap()
    );
}
