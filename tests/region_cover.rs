//! Region covering: `SphericalRegion`, exact arc tracing, polygon and cap
//! covering. Every covering result is compared with an independent oracle
//! (brute force over all cells of a coarse level, dense sampling, or
//! hand-picked points).
use catalan_dggs::{
    Vec3,
    geographic::{Crs, Surface},
    native::{
        Family, Limits, NativeError, NativeGrid, Zone,
        region::{CoverMode, EdgeKind, RingOrientation, SphericalRegion},
    },
};
use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};

fn ll(lon: f64, lat: f64) -> Vec3 {
    Surface::Sphere { radius: 1.0 }.direction(lat, lon).unwrap()
}

fn parameter<T: std::fmt::Debug>(r: Result<T, NativeError>) {
    assert!(
        matches!(r, Err(NativeError::Parameter(_))),
        "expected a parameter error, got {r:?}"
    );
}

// ---------------------------------------------------------------- R1

#[test]
fn region_construction_rules() {
    let (x, y, z) = (Vec3::X, Vec3::Y, Vec3::Z);
    let plain = SphericalRegion::new(vec![x, y, z], vec![], RingOrientation::SmallerSide).unwrap();
    // A repeated closing vertex and consecutive duplicates are dropped.
    for ring in [
        vec![x, y, z, x],
        vec![x, x, y, z],
        vec![x, y, y, z, z, x, x],
        vec![x * 2.0, y * 0.5, z * 7.0],
    ] {
        let r = SphericalRegion::new(ring, vec![], RingOrientation::SmallerSide).unwrap();
        assert_eq!(r.rings().next().unwrap().len(), 3);
        assert!((r.area() - plain.area()).abs() < 1e-14);
    }
    // Fewer than three distinct vertices.
    parameter(SphericalRegion::new(
        vec![x, y, x],
        vec![],
        RingOrientation::SmallerSide,
    ));
    parameter(SphericalRegion::new(
        vec![x, x, y, y],
        vec![],
        RingOrientation::SmallerSide,
    ));
    parameter(SphericalRegion::new(
        vec![],
        vec![],
        RingOrientation::SmallerSide,
    ));
    // Non-finite, zero and antipodal neighbours.
    parameter(SphericalRegion::new(
        vec![x, y, Vec3::new(f64::NAN, 0.0, 1.0)],
        vec![],
        RingOrientation::SmallerSide,
    ));
    parameter(SphericalRegion::new(
        vec![x, y, Vec3::new(f64::INFINITY, 0.0, 1.0)],
        vec![],
        RingOrientation::SmallerSide,
    ));
    parameter(SphericalRegion::new(
        vec![x, y, Vec3::ZERO],
        vec![],
        RingOrientation::SmallerSide,
    ));
    parameter(SphericalRegion::new(
        vec![x, -x, y],
        vec![],
        RingOrientation::SmallerSide,
    ));
    // A bad hole is rejected like a bad exterior.
    parameter(SphericalRegion::new(
        vec![x, y, z],
        vec![vec![x, y]],
        RingOrientation::SmallerSide,
    ));
}

#[test]
fn region_area_follows_orientation() {
    let (x, y, z) = (Vec3::X, Vec3::Y, Vec3::Z);
    let ccw = [x, y, z];
    let cw = [x, z, y];
    for orientation in [RingOrientation::SmallerSide, RingOrientation::RightHand] {
        let r = SphericalRegion::new(ccw.to_vec(), vec![], orientation).unwrap();
        assert!((r.area() - PI / 2.0).abs() < 1e-12, "{orientation:?}");
        assert!(r.contains(Vec3::ONE.normalize()));
        assert!(!r.contains(-Vec3::ONE.normalize()));
    }
    let small = SphericalRegion::new(cw.to_vec(), vec![], RingOrientation::SmallerSide).unwrap();
    assert!((small.area() - PI / 2.0).abs() < 1e-12);
    assert!(small.contains(Vec3::ONE.normalize()));
    assert!(!small.contains(-Vec3::ONE.normalize()));
    let big = SphericalRegion::new(cw.to_vec(), vec![], RingOrientation::RightHand).unwrap();
    assert!((big.area() - 3.5 * PI).abs() < 1e-12);
    assert!(!big.contains(Vec3::ONE.normalize()));
    assert!(big.contains(-Vec3::ONE.normalize()));
    // Boundary points count as inside.
    for r in [&small, &big] {
        assert!(r.contains(x));
        assert!(r.contains((x + y).normalize()));
    }
}

/// A concave "C" shape (lon/lat degrees) with a square hole in its body.
fn concave_with_hole(orientation: RingOrientation) -> SphericalRegion {
    let exterior = [
        (0., 0.),
        (30., 0.),
        (30., 10.),
        (10., 10.),
        (10., 20.),
        (30., 20.),
        (30., 30.),
        (0., 30.),
    ]
    .map(|(lon, lat)| ll(lon, lat));
    let hole = [(2., 12.), (2., 18.), (8., 18.), (8., 12.)].map(|(lon, lat)| ll(lon, lat));
    SphericalRegion::new(exterior.to_vec(), vec![hole.to_vec()], orientation).unwrap()
}

#[test]
fn region_contains_concave_polygon_with_hole() {
    let r = concave_with_hole(RingOrientation::SmallerSide);
    for (lon, lat) in [
        (5., 5.),
        (25., 5.),
        (5., 25.),
        (25., 25.),
        (1., 15.),
        (9., 15.),
    ] {
        assert!(r.contains(ll(lon, lat)), "inside {lon},{lat}");
    }
    for (lon, lat) in [
        (20., 15.),    // in the notch
        (5., 15.),     // in the hole
        (-5., 15.),    // west
        (45., 15.),    // east
        (15., -5.),    // south
        (15., 35.),    // north
        (-165., -15.), // far side
    ] {
        assert!(!r.contains(ll(lon, lat)), "outside {lon},{lat}");
    }
    // Area: 30x30 box minus the notch minus the hole, on the unit sphere.
    let box_area = |w0: f64, w1: f64, s: f64, n: f64| {
        // A lon/lat box with great-circle edges; compute through its own region.
        SphericalRegion::new(
            vec![ll(w0, s), ll(w1, s), ll(w1, n), ll(w0, n)],
            vec![],
            RingOrientation::SmallerSide,
        )
        .unwrap()
        .area()
    };
    let expected =
        box_area(0., 30., 0., 30.) - box_area(10., 30., 10., 20.) - box_area(2., 8., 12., 18.);
    assert!(
        (r.area() - expected).abs() < 1e-12,
        "{} {expected}",
        r.area()
    );
    // RFC 7946 winding (exterior counterclockwise, hole clockwise) gives the
    // same region under `RightHand`.
    let rh = concave_with_hole(RingOrientation::RightHand);
    assert!((rh.area() - r.area()).abs() < 1e-12);
    for (lon, lat) in [(5., 5.), (5., 15.), (20., 15.), (1., 15.)] {
        assert_eq!(rh.contains(ll(lon, lat)), r.contains(ll(lon, lat)));
    }
}

#[test]
fn region_from_crs_lonlat_and_great_circle_edges() {
    let surface = Surface::Wgs84Authalic;
    let corners = [[-10.0, 50.0], [10.0, 50.0], [10.0, 60.0], [-10.0, 60.0]];
    let make = |edges| {
        SphericalRegion::from_crs(
            surface,
            Crs::Crs84,
            &corners,
            &[],
            edges,
            RingOrientation::SmallerSide,
            1_000_000,
        )
        .unwrap()
    };
    let lonlat = make(EdgeKind::LonLat);
    let great = make(EdgeKind::GreatCircle);
    let on_parallel = surface.direction(60.0, 0.0).unwrap();
    let north = surface.direction(60.1, 0.0).unwrap();
    assert!(lonlat.contains(on_parallel));
    assert!(great.contains(on_parallel));
    assert!(great.contains(north));
    assert!(!lonlat.contains(north));
    assert!(lonlat.rings().next().unwrap().len() > 100);
    assert_eq!(great.rings().next().unwrap().len(), 4);
    // EPSG:4326 swaps the axes.
    let swapped: Vec<[f64; 2]> = corners.iter().map(|&[a, b]| [b, a]).collect();
    let epsg = SphericalRegion::from_crs(
        surface,
        Crs::Epsg4326,
        &swapped,
        &[],
        EdgeKind::LonLat,
        RingOrientation::SmallerSide,
        1_000_000,
    )
    .unwrap();
    assert!((epsg.area() - lonlat.area()).abs() < 1e-15);
    // A closing vertex is accepted; the densified size is bounded.
    let mut closed = corners.to_vec();
    closed.push(corners[0]);
    let again = SphericalRegion::from_crs(
        surface,
        Crs::Crs84,
        &closed,
        &[],
        EdgeKind::LonLat,
        RingOrientation::SmallerSide,
        1_000_000,
    )
    .unwrap();
    assert!((again.area() - lonlat.area()).abs() < 1e-15);
    assert!(matches!(
        SphericalRegion::from_crs(
            surface,
            Crs::Crs84,
            &corners,
            &[],
            EdgeKind::LonLat,
            RingOrientation::SmallerSide,
            50,
        ),
        Err(NativeError::ResourceLimit)
    ));
    // Out-of-range coordinates are rejected.
    assert!(
        SphericalRegion::from_crs(
            surface,
            Crs::Crs84,
            &[[0.0, 0.0], [10.0, 0.0], [10.0, 95.0]],
            &[],
            EdgeKind::GreatCircle,
            RingOrientation::SmallerSide,
            100,
        )
        .is_err()
    );
    // A longitude difference above 180 degrees goes the long way.
    let long_way = SphericalRegion::from_crs(
        surface,
        Crs::Crs84,
        &[[170.0, -5.0], [-170.0, -5.0], [-170.0, 5.0], [170.0, 5.0]],
        &[],
        EdgeKind::LonLat,
        RingOrientation::SmallerSide,
        1_000_000,
    )
    .unwrap();
    assert!(long_way.contains(surface.direction(0.0, 0.0).unwrap()));
    assert!(!long_way.contains(surface.direction(0.0, 180.0).unwrap()));
}

/// Seeded uniform points on the unit sphere.
fn random_points(seed: u64, n: usize) -> Vec<Vec3> {
    let mut rng = Lcg(seed);
    (0..n).map(|_| rng.point()).collect()
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn point(&mut self) -> Vec3 {
        let z = 2.0 * self.next() - 1.0;
        let phi = TAU * self.next();
        let r = (1.0 - z * z).sqrt();
        Vec3::new(r * phi.cos(), r * phi.sin(), z)
    }
}

#[test]
fn region_contains_agrees_with_convex_cell_polygons() {
    // Cell polygons are convex; `SphericalPolygon::contains` is an
    // independent half-space test.
    let grid = NativeGrid::default_grid().unwrap();
    let points = random_points(7, 4000);
    for rank in [0u128, 5, 17, 40, 77, 121] {
        let z = grid.zone_at_rank(1, rank).unwrap();
        let polygon = grid.polygon(z).unwrap();
        let centre = grid.center(z).unwrap();
        let near: Vec<Vec3> = points
            .iter()
            .map(|&p| (centre + p * 0.4).normalize())
            .collect();
        for orientation in [RingOrientation::SmallerSide, RingOrientation::RightHand] {
            let region =
                SphericalRegion::new(polygon.vertices().to_vec(), vec![], orientation).unwrap();
            assert!((region.area() - polygon.area()).abs() < 1e-12);
            for &p in near.iter().chain(&points) {
                assert_eq!(region.contains(p), polygon.contains(p), "{rank} {p:?}");
            }
        }
    }
}

// ---------------------------------------------------------------- R2

/// Sweep size. `Quick` runs by default: aperture 4 on both root maps and
/// aperture 7 SliceDice, small levels, fewer samples. `Full` is the
/// exhaustive release-mode sweep over all apertures and root maps.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Tier {
    Quick,
    Full,
}

impl Tier {
    /// Cell-count and level caps for trace sweeps.
    fn trace_levels(self) -> (u128, u8) {
        match self {
            Tier::Quick => (2_000, 2),
            Tier::Full => (60_000, 4),
        }
    }
    /// Samples per traced arc.
    fn samples(self) -> usize {
        match self {
            Tier::Quick => 10_000,
            Tier::Full => 100_000,
        }
    }
}

/// Apertures and root maps of a tier (all four apertures on both root maps
/// for `Full`).
fn configs(tier: Tier) -> Vec<(String, NativeGrid)> {
    let mut out = Vec::new();
    for family in [
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
    ] {
        if tier == Tier::Quick && !matches!(family, Family::Hexagon4 | Family::Hexagon7) {
            continue;
        }
        let limits = Limits {
            max_zones: 200_000,
            max_visits: 10_000_000,
            max_sites: 2_000_000,
        };
        out.push((
            format!("{family:?}/slice-dice"),
            NativeGrid::primal_dual(family, Surface::Wgs84Authalic, limits).unwrap(),
        ));
        if tier == Tier::Quick && family != Family::Hexagon4 {
            continue;
        }
        out.push((
            format!("{family:?}/smooth"),
            NativeGrid::smooth_catalan_with_family(family, Surface::Wgs84Authalic, limits).unwrap(),
        ));
    }
    out
}

/// Largest level of `grid` with at most `cells` cells, capped at `cap`.
fn levels_up_to(grid: &NativeGrid, cells: u128, cap: u8) -> Vec<u8> {
    (0..=cap)
        .filter(|&l| grid.count_zones(l).unwrap() <= cells)
        .collect()
}

/// The arc from `a` towards `b`: `(u, theta)` with p(s) = a cos s + u sin s.
fn arc_frame(a: Vec3, b: Vec3) -> (Vec3, f64) {
    let n = a.cross(b);
    if n.length() == 0.0 {
        return (Vec3::ZERO, 0.0);
    }
    let theta = n.length().atan2(a.dot(b));
    (n.normalize().cross(a), theta)
}

/// Length of the part of the arc inside a convex cell polygon, by
/// intersecting the arc with each edge's half-space.
fn arc_length_in_cell(vertices: &[Vec3], centre: Vec3, a: Vec3, b: Vec3) -> f64 {
    let (u, theta) = arc_frame(a, b);
    let (mut lo, mut hi) = (0.0f64, theta);
    let k = vertices.len();
    for i in 0..k {
        let mut n = vertices[i].cross(vertices[(i + 1) % k]);
        if n.dot(centre) < 0.0 {
            n = -n;
        }
        // f(s) = A cos s + B sin s >= 0 on [0, theta] is a single interval.
        let (fa, fb) = (n.dot(a), n.dot(u));
        let f = |s: f64| fa * s.cos() + fb * s.sin();
        let (f0, f1) = (f(0.0), f(theta));
        if f0 >= 0.0 && f1 >= 0.0 {
            continue;
        }
        if f0 < 0.0 && f1 < 0.0 {
            return 0.0;
        }
        let mut root = (-fa).atan2(fb).rem_euclid(PI);
        if root > theta {
            root -= PI;
        }
        let root = root.clamp(0.0, theta);
        if f0 >= 0.0 {
            hi = hi.min(root);
        } else {
            lo = lo.max(root);
        }
    }
    (hi - lo).max(0.0)
}

/// Checks a trace against `samples` samples of the arc and adjacency.
fn check_trace(grid: &NativeGrid, level: u8, a: Vec3, b: Vec3, samples: usize, label: &str) {
    let traced = grid.trace_arc(level, a, b).unwrap();
    let mut q = grid.query();
    assert_eq!(traced[0], q.point_to_zone(a, level).unwrap(), "{label}");
    assert_eq!(
        *traced.last().unwrap(),
        q.point_to_zone(b, level).unwrap(),
        "{label}"
    );
    for w in traced.windows(2) {
        assert!(grid.are_neighbors(w[0], w[1]).unwrap(), "{label}: {w:?}");
    }
    let (u, theta) = arc_frame(a, b);
    let mut sampled = BTreeSet::new();
    for i in 0..samples {
        let s = theta * i as f64 / (samples - 1) as f64;
        sampled.insert(q.point_to_zone(a * s.cos() + u * s.sin(), level).unwrap());
    }
    let traced_set: BTreeSet<Zone> = traced.iter().copied().collect();
    for &z in traced_set.symmetric_difference(&sampled) {
        let polygon = q.polygon(z).unwrap();
        let length = arc_length_in_cell(polygon.vertices(), q.center(z).unwrap(), a, b);
        assert!(
            length < 1e-9,
            "{label}: {z:?} in only one set but the arc runs {length} rad inside it \
             (traced {}, sampled {})",
            traced_set.contains(&z),
            sampled.contains(&z)
        );
    }
}

fn trace_sweep(tier: Tier) {
    let mut rng = Lcg(11);
    let (cells, cap) = tier.trace_levels();
    for (name, grid) in configs(tier) {
        for level in levels_up_to(&grid, cells, cap) {
            for k in 0..2 {
                let a = rng.point();
                let b = (a + rng.point() * (0.2 + k as f64)).normalize();
                let label = format!("{name} L{level} random {k}");
                check_trace(&grid, level, a, b, tier.samples(), &label);
            }
        }
    }
}

#[test]
fn trace_matches_dense_samples() {
    trace_sweep(Tier::Quick);
}

#[test]
#[ignore = "exhaustive brute-force sweep; run with --release -- --include-ignored"]
fn trace_matches_dense_samples_on_all_configurations() {
    trace_sweep(Tier::Full);
}

fn degenerate_sweep(tier: Tier) {
    let samples = tier.samples();
    for (name, grid) in configs(tier) {
        let (cells, cap) = match tier {
            Tier::Quick => (2_000, 2),
            Tier::Full => (8_000, 3),
        };
        let level = *levels_up_to(&grid, cells, cap).last().unwrap();
        let mut q = grid.query();
        let pentagon = (0..grid.count_zones(level).unwrap())
            .map(|r| grid.zone_at_rank(level, r).unwrap())
            .find(|&z| grid.edge_count(z).unwrap() == 5)
            .unwrap();
        let pc = q.center(pentagon).unwrap();
        let polygon = q.polygon(pentagon).unwrap();
        let corner = polygon.vertices()[0];
        let next_corner = polygon.vertices()[1];
        let side = (pc.cross(Vec3::Z) + Vec3::new(0.01, 0.02, 0.0)).normalize() * 0.3;
        // Base-mesh seam: the arc between two adjacent level-0 sites.
        let root = grid.zone_at_rank(0, 0).unwrap();
        let root_neighbor = grid.neighbors(root).unwrap()[0];
        let (s0, s1) = (q.center(root).unwrap(), q.center(root_neighbor).unwrap());
        let cases = [
            (
                "through a pentagon",
                (pc - side).normalize(),
                (pc + side).normalize(),
            ),
            (
                "through a corner",
                (corner - side).normalize(),
                (corner + side).normalize(),
            ),
            ("from a corner", corner, (corner + side).normalize()),
            ("along a seam", s0, s1),
            ("zero length", pc, pc),
        ];
        for (label, a, b) in cases {
            check_trace(
                &grid,
                level,
                a,
                b,
                samples,
                &format!("{name} L{level} {label}"),
            );
        }
        assert_eq!(grid.trace_arc(level, pc, pc).unwrap(), vec![pentagon]);
        // Along a cell edge every cell is tied with its neighbour across the
        // edge: only cells at the edge or its two corners may appear.
        let along = grid.trace_arc(level, corner, next_corner).unwrap();
        for w in along.windows(2) {
            assert!(grid.are_neighbors(w[0], w[1]).unwrap(), "{name} along edge");
        }
        for &z in &along {
            let touches = q
                .polygon(z)
                .unwrap()
                .vertices()
                .iter()
                .any(|&v| (v - corner).length() < 1e-12 || (v - next_corner).length() < 1e-12);
            assert!(touches, "{name} along edge: {z:?}");
        }
        assert!(along.len() <= 4, "{name} along edge: {along:?}");
        // Just under pi.
        let a = Vec3::new(0.3, -0.2, 0.9).normalize();
        let axis = a.cross(Vec3::X).normalize();
        let theta = PI - 1e-6;
        let b = a * theta.cos() + axis.cross(a) * theta.sin();
        let label = format!("{name} just under pi");
        check_trace(&grid, level.min(2), a, b, samples, &label);
        // Antipodal endpoints are rejected.
        parameter(grid.trace_arc(level, a, -a));
        parameter(grid.trace_arc(level, a, Vec3::new(f64::NAN, 0.0, 0.0)));
        parameter(grid.trace_path(level, &[]));
        assert_eq!(
            grid.trace_path(level, &[a]).unwrap(),
            vec![q.point_to_zone(a, level).unwrap()]
        );
    }
}

#[test]
fn trace_degenerate_arcs() {
    degenerate_sweep(Tier::Quick);
}

#[test]
#[ignore = "exhaustive brute-force sweep; run with --release -- --include-ignored"]
fn trace_degenerate_arcs_on_all_configurations() {
    degenerate_sweep(Tier::Full);
}

#[test]
fn trace_path_concatenates_without_consecutive_duplicates() {
    let grid = NativeGrid::default_grid().unwrap();
    let points = [
        ll(0., 0.),
        ll(10., 5.),
        ll(10., 5.),
        ll(20., -5.),
        ll(0., 0.),
    ];
    let path = grid.trace_path(3, &points).unwrap();
    let mut expected: Vec<Zone> = Vec::new();
    for w in points.windows(2) {
        for z in grid.trace_arc(3, w[0], w[1]).unwrap() {
            if expected.last() != Some(&z) {
                expected.push(z);
            }
        }
    }
    assert_eq!(path, expected);
    for w in path.windows(2) {
        assert_ne!(w[0], w[1]);
    }
}

#[test]
fn trace_rejects_triangle_grids() {
    let grid = NativeGrid::icosahedral(Family::Triangle).unwrap();
    parameter(grid.trace_arc(2, Vec3::X, Vec3::Y));
    parameter(grid.trace_path(2, &[Vec3::X, Vec3::Y]));
}

/// A seeded wiggly 100-vertex polygon of about 0.6 degrees radius.
fn hundred_vertex_polygon() -> SphericalRegion {
    let c = ll(8.0, 47.0);
    let e1 = c.cross(Vec3::Z).normalize();
    let e2 = c.cross(e1);
    let mut rng = Lcg(5);
    let ring = (0..100)
        .map(|k| {
            let t = TAU * k as f64 / 100.0;
            let r = 0.01 * (1.0 + 0.3 * rng.next());
            c * r.cos() + (e1 * t.cos() + e2 * t.sin()) * r.sin()
        })
        .collect();
    SphericalRegion::new(ring, vec![], RingOrientation::SmallerSide).unwrap()
}

#[test]
fn fine_level_cover_smoke_test() {
    // The cost is proportional to boundary plus result cells, not to the
    // level size (5e8 cells at level 12): the cell count tracks the area.
    let grid = NativeGrid::default_grid().unwrap();
    let region = hundred_vertex_polygon();
    for level in [6u8, 9, 12] {
        let start = std::time::Instant::now();
        let cells = grid
            .cover_region(level, &region, CoverMode::Center)
            .unwrap();
        let elapsed = start.elapsed();
        let mean = 4.0 * PI / grid.count_zones(level).unwrap() as f64;
        let estimate = region.area() / mean;
        eprintln!(
            "100-vertex polygon, level {level}: {} cells (area estimate {estimate:.0}) in {elapsed:?}",
            cells.len()
        );
        if level >= 9 {
            assert!((cells.len() as f64 - estimate).abs() < 0.1 * estimate);
        }
    }
}

#[test]
fn fine_level_trace_cost_does_not_depend_on_level_size() {
    // Every lookup counts against `max_visits`; 2,000 must suffice.
    let grid = NativeGrid::primal_dual(
        Family::Hexagon4,
        Surface::Wgs84Authalic,
        Limits {
            max_zones: 2_000,
            max_visits: 2_000,
            max_sites: 200_000,
        },
    )
    .unwrap();
    let a = ll(12.3, 45.6);
    let (u, _) = arc_frame(a, ll(13.0, 46.0));
    let b = a * 0.01f64.cos() + u * 0.01f64.sin();
    let cells = grid.trace_arc(12, a, b).unwrap();
    assert!(cells.len() > 30, "{}", cells.len());
    for w in cells.windows(2) {
        assert!(grid.are_neighbors(w[0], w[1]).unwrap());
    }
}

// ---------------------------------------------------------------- R3

/// Every cell of one level with its centre, polygon and circumradius.
struct LevelCells {
    zones: Vec<Zone>,
    centres: Vec<Vec3>,
    polygons: Vec<Vec<Vec3>>,
    radii: Vec<f64>,
}

fn level_cells(grid: &NativeGrid, level: u8) -> LevelCells {
    let mut q = grid.query();
    let mut cells = LevelCells {
        zones: Vec::new(),
        centres: Vec::new(),
        polygons: Vec::new(),
        radii: Vec::new(),
    };
    for rank in 0..grid.count_zones(level).unwrap() {
        let z = grid.zone_at_rank(level, rank).unwrap();
        let c = q.center(z).unwrap();
        let mut v = q.polygon(z).unwrap().vertices().to_vec();
        // Counterclockwise around the centre.
        if v[0].cross(v[1]).dot(c) < 0.0 {
            v.reverse();
        }
        cells
            .radii
            .push(v.iter().map(|&p| t_angle(c, p)).fold(0.0, f64::max));
        cells.zones.push(z);
        cells.centres.push(c);
        cells.polygons.push(v);
    }
    cells
}

fn t_angle(a: Vec3, b: Vec3) -> f64 {
    a.cross(b).length().atan2(a.dot(b))
}

/// Test-side distance from `p` to the minor arc `a`-`b`.
fn t_arc_distance(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let n = a.cross(b);
    if n.length() == 0.0 {
        return t_angle(p, a).min(t_angle(p, b));
    }
    let n = n.normalize();
    let foot = p - n * n.dot(p);
    if a.cross(foot).dot(n) >= 0.0 && foot.cross(b).dot(n) >= 0.0 {
        n.dot(p).abs().asin()
    } else {
        t_angle(p, a).min(t_angle(p, b))
    }
}

/// Test-side proper crossing of arcs `a`-`b` and `c`-`d`.
fn t_crosses(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> bool {
    let n1 = a.cross(b);
    let n2 = c.cross(d);
    let (sc, sd) = (n1.dot(c), n1.dot(d));
    let (sa, sb) = (n2.dot(a), n2.dot(b));
    if sc * sd >= 0.0 || sa * sb >= 0.0 {
        return false;
    }
    let x = n1.cross(n2);
    let x = if x.dot(a + b) >= 0.0 { x } else { -x };
    x.dot(c + d) > 0.0
}

/// Brute-force membership per cell: `None` when the ring passes within
/// 1e-9 rad of a cell corner or a ring vertex lies within 1e-9 rad of the
/// cell boundary (single-point touches may fall either way).
fn oracle(cells: &LevelCells, region: &SphericalRegion) -> Vec<Option<(bool, bool)>> {
    let edges: Vec<(Vec3, Vec3, Vec3, f64)> = region
        .rings()
        .flat_map(|r| {
            (0..r.len()).map(move |i| {
                let (a, b) = (r[i], r[(i + 1) % r.len()]);
                (a, b, (a + b).normalize(), t_angle(a, b) / 2.0)
            })
        })
        .collect();
    (0..cells.zones.len())
        .map(|k| {
            let (c, poly, radius) = (cells.centres[k], &cells.polygons[k], cells.radii[k]);
            let centre_in = region.contains(c);
            let near: Vec<_> = edges
                .iter()
                .filter(|e| t_angle(c, e.2) <= e.3 + radius + 1e-6)
                .collect();
            let n = poly.len();
            let mut touch = false;
            for &&(a, b, ..) in &near {
                if poly.iter().any(|&v| t_arc_distance(v, a, b) < 1e-9) {
                    return None;
                }
                for i in 0..n {
                    let (u, v) = (poly[i], poly[(i + 1) % n]);
                    if t_arc_distance(a, u, v) < 1e-9 {
                        return None;
                    }
                    touch |= t_crosses(a, b, u, v);
                }
                touch |= (0..n).all(|i| poly[i].cross(poly[(i + 1) % n]).dot(a) > 0.0);
            }
            Some((centre_in, touch))
        })
        .collect()
}

/// Compares the three modes with the oracle; returns the excluded count.
fn check_cover(
    grid: &NativeGrid,
    cells: &LevelCells,
    level: u8,
    region: &SphericalRegion,
    label: &str,
) -> usize {
    let truth = oracle(cells, region);
    let excluded = truth.iter().filter(|t| t.is_none()).count();
    for mode in [CoverMode::Center, CoverMode::Intersects, CoverMode::Within] {
        let got = grid.cover_region(level, region, mode).unwrap();
        assert!(
            got.windows(2).all(|w| w[0] < w[1]),
            "{label} {mode:?} not sorted"
        );
        assert!(
            got.windows(2)
                .all(|w| grid.numeric_id(w[0]).unwrap() < grid.numeric_id(w[1]).unwrap()),
            "{label} {mode:?} not in numeric-ID order"
        );
        let got: BTreeSet<Zone> = got.into_iter().collect();
        for (k, t) in truth.iter().enumerate() {
            let Some((centre, touch)) = *t else { continue };
            let expected = match mode {
                CoverMode::Center => centre,
                CoverMode::Intersects => centre || touch,
                CoverMode::Within => centre && !touch,
            };
            let z = cells.zones[k];
            assert_eq!(
                got.contains(&z),
                expected,
                "{label} {mode:?} {z:?} centre {centre} touch {touch}"
            );
        }
    }
    excluded
}

fn lonlat_region(
    exterior: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
    orientation: RingOrientation,
) -> SphericalRegion {
    SphericalRegion::from_crs(
        Surface::Wgs84Authalic,
        Crs::Crs84,
        exterior,
        holes,
        EdgeKind::GreatCircle,
        orientation,
        1_000_000,
    )
    .unwrap()
}

/// The named cases of the spec, for one grid at one level.
fn named_cases(grid: &NativeGrid, level: u8) -> Vec<(&'static str, SphericalRegion)> {
    let small = RingOrientation::SmallerSide;
    let surface = Surface::Wgs84Authalic;
    let convex = [[10.0, 0.0], [35.0, 5.0], [30.0, 25.0], [12.0, 20.0]];
    let mut reversed = convex;
    reversed.reverse();
    let concave = [
        [0.0, 0.0],
        [30.0, 0.0],
        [30.0, 10.0],
        [10.0, 10.0],
        [10.0, 20.0],
        [30.0, 20.0],
        [30.0, 30.0],
        [0.0, 30.0],
    ];
    let hole = vec![[2.0, 12.0], [2.0, 18.0], [8.0, 18.0], [8.0, 12.0]];
    let hole2 = vec![[3.0, 2.0], [3.0, 7.0], [25.0, 7.0], [25.0, 2.0]];
    let pentagon = grid.zone_at_rank(0, 0).unwrap();
    let [plon, plat] = grid.zone_center_crs(pentagon, Crs::Crs84).unwrap();
    let around: Vec<[f64; 2]> = (0..7)
        .map(|k| {
            let t = TAU * k as f64 / 7.0;
            [
                plon + 9.0 * t.cos() / plat.to_radians().cos().max(0.2),
                plat + 9.0 * t.sin(),
            ]
        })
        .map(|[lon, lat]| {
            [
                ((lon + 180.0).rem_euclid(360.0)) - 180.0,
                lat.clamp(-89.0, 89.0),
            ]
        })
        .collect();
    let mesh = grid.mesh();
    let face = mesh.faces()[0];
    let seam: Vec<Vec3> = face.iter().map(|&i| mesh.vertices()[i as usize]).collect();
    let cell = grid
        .zone_at_rank(level, grid.count_zones(level).unwrap() / 3)
        .unwrap();
    let cc = grid.center(cell).unwrap();
    let t1 = cc.cross(Vec3::Z).normalize() * 1e-4;
    let t2 = cc.cross(t1).normalize() * 1e-4;
    let tiny = vec![
        (cc + t1).normalize(),
        (cc + t2).normalize(),
        (cc - t1 - t2 * 0.3).normalize(),
    ];
    vec![
        ("convex", lonlat_region(&convex, &[], small)),
        ("wrongly wound", lonlat_region(&reversed, &[], small)),
        ("concave", lonlat_region(&concave, &[], small)),
        ("holes", lonlat_region(&concave, &[hole, hole2], small)),
        (
            "pole inside",
            lonlat_region(
                &[[0.0, 70.0], [90.0, 72.0], [180.0, 68.0], [-90.0, 71.0]],
                &[],
                small,
            ),
        ),
        (
            "antimeridian",
            lonlat_region(
                &[
                    [170.0, -10.0],
                    [-170.0, -10.0],
                    [-165.0, 12.0],
                    [172.0, 8.0],
                ],
                &[],
                small,
            ),
        ),
        ("around a pentagon", lonlat_region(&around, &[], small)),
        (
            "along seams",
            SphericalRegion::new(seam, vec![], small).unwrap(),
        ),
        (
            "sliver",
            lonlat_region(
                &[[0.0, 0.0], [40.0, 3.0], [40.0, 3.04], [0.0, 0.03]],
                &[],
                small,
            ),
        ),
        (
            "inside one cell",
            SphericalRegion::new(tiny, vec![], small).unwrap(),
        ),
        (
            "larger than a hemisphere",
            lonlat_region(&reversed, &[], RingOrientation::RightHand),
        ),
        (
            "lonlat box",
            SphericalRegion::from_crs(
                surface,
                Crs::Crs84,
                &[[-5.0, 0.0], [5.0, 0.0], [5.0, 8.0], [-5.0, 8.0]],
                &[],
                EdgeKind::LonLat,
                small,
                1_000_000,
            )
            .unwrap(),
        ),
    ]
}

/// Covering levels: 2 to 5 with at most 40,000 cells (`Full`), or 2 to 3
/// with at most 2,000 cells (`Quick`).
fn cover_levels(grid: &NativeGrid, tier: Tier) -> Vec<u8> {
    let (top, cells) = match tier {
        Tier::Quick => (3, 2_000),
        Tier::Full => (5, 40_000),
    };
    (2..=top)
        .filter(|&l| grid.count_zones(l).unwrap() <= cells)
        .collect()
}

fn named_sweep(tier: Tier) {
    let mut excluded = 0;
    let mut compared = 0;
    for (name, grid) in configs(tier) {
        for level in cover_levels(&grid, tier) {
            let cells = level_cells(&grid, level);
            for (case, region) in named_cases(&grid, level) {
                excluded += check_cover(
                    &grid,
                    &cells,
                    level,
                    &region,
                    &format!("{name} L{level} {case}"),
                );
                compared += cells.zones.len();
            }
        }
    }
    eprintln!("named cases ({tier:?}): {excluded} of {compared} cell comparisons excluded");
    assert!(excluded * 100 < compared);
}

#[test]
fn cover_region_matches_brute_force_on_named_cases() {
    named_sweep(Tier::Quick);
}

#[test]
#[ignore = "exhaustive brute-force sweep; run with --release -- --include-ignored"]
fn cover_region_matches_brute_force_on_named_cases_on_all_configurations() {
    named_sweep(Tier::Full);
}

/// A seeded random star-shaped (simple) polygon.
fn random_polygon(rng: &mut Lcg) -> SphericalRegion {
    let c = rng.point();
    let e1 = c.cross(rng.point()).normalize();
    let e2 = c.cross(e1);
    let k = 3 + (rng.next() * 10.0) as usize;
    let mut angles: Vec<f64> = (0..k).map(|_| rng.next() * TAU).collect();
    angles.sort_by(f64::total_cmp);
    let ring = angles
        .iter()
        .map(|&t| {
            let r = 0.05 + 0.5 * rng.next();
            c * r.cos() + (e1 * t.cos() + e2 * t.sin()) * r.sin()
        })
        .collect();
    let orientation = if rng.next() < 0.5 {
        RingOrientation::SmallerSide
    } else {
        RingOrientation::RightHand
    };
    SphericalRegion::new(ring, vec![], orientation).unwrap()
}

fn random_sweep(tier: Tier, count: usize) {
    let mut rng = Lcg(2026);
    let grids = configs(tier);
    let mut cache = std::collections::BTreeMap::new();
    let (mut excluded, mut compared) = (0, 0);
    for i in 0..count {
        let (name, grid) = &grids[i % grids.len()];
        let levels = cover_levels(grid, tier);
        let level = levels[(i / grids.len()) % levels.len()];
        let cells = cache
            .entry((i % grids.len(), level))
            .or_insert_with(|| level_cells(grid, level));
        let region = random_polygon(&mut rng);
        excluded += check_cover(
            grid,
            cells,
            level,
            &region,
            &format!("{name} L{level} random {i}"),
        );
        compared += cells.zones.len();
    }
    eprintln!("random polygons ({tier:?}): {excluded} of {compared} cell comparisons excluded");
    assert!(excluded * 100 < compared);
}

#[test]
fn cover_region_matches_brute_force_on_random_polygons() {
    random_sweep(Tier::Quick, 12);
}

#[test]
#[ignore = "exhaustive brute-force sweep; run with --release -- --include-ignored"]
fn cover_region_matches_brute_force_on_200_random_polygons() {
    random_sweep(Tier::Full, 200);
}

fn lonlat_box_sweep(max_level: u8) {
    let grid = NativeGrid::default_grid().unwrap();
    let corners = [[-20.0, 40.0], [20.0, 40.0], [20.0, 60.0], [-20.0, 60.0]];
    let lonlat = SphericalRegion::from_crs(
        Surface::Wgs84Authalic,
        Crs::Crs84,
        &corners,
        &[],
        EdgeKind::LonLat,
        RingOrientation::SmallerSide,
        1_000_000,
    )
    .unwrap();
    // By hand: 0.01-degree steps along the parallels (deviation about
    // 2e-9 rad), so cells with a corner within 1e-8 rad of the ring may differ.
    let steps = 4_000;
    let mut ring = Vec::new();
    for i in 0..steps {
        ring.push([-20.0 + 40.0 * i as f64 / steps as f64, 40.0]);
    }
    ring.push([20.0, 40.0]);
    for i in 0..steps {
        ring.push([20.0 - 40.0 * i as f64 / steps as f64, 60.0]);
    }
    ring.push([-20.0, 60.0]);
    let by_hand = lonlat_region(&ring, &[], RingOrientation::SmallerSide);
    let mut differ = 0;
    for level in 2..=max_level {
        for mode in [CoverMode::Center, CoverMode::Intersects, CoverMode::Within] {
            let a: BTreeSet<Zone> = grid
                .cover_region(level, &lonlat, mode)
                .unwrap()
                .into_iter()
                .collect();
            let b: BTreeSet<Zone> = grid
                .cover_region(level, &by_hand, mode)
                .unwrap()
                .into_iter()
                .collect();
            for &z in a.symmetric_difference(&b) {
                let corners = grid.polygon(z).unwrap().vertices().to_vec();
                let ring = lonlat.rings().next().unwrap();
                let near = (0..ring.len()).any(|i| {
                    let (p, q) = (ring[i], ring[(i + 1) % ring.len()]);
                    corners.iter().any(|&v| t_arc_distance(v, p, q) < 1e-8)
                });
                let [lon, lat] = grid.zone_center_crs(z, Crs::Crs84).unwrap();
                assert!(near, "L{level} {mode:?}: {z:?} at {lon},{lat} differs");
                differ += 1;
            }
        }
    }
    eprintln!("lon-lat box: {differ} cells differ next to the ring");
}

#[test]
fn lonlat_box_equals_hand_densified_box() {
    lonlat_box_sweep(4);
}

#[test]
#[ignore = "exhaustive brute-force sweep; run with --release -- --include-ignored"]
fn lonlat_box_equals_hand_densified_box_to_level_6() {
    lonlat_box_sweep(6);
}

#[test]
fn cover_region_budget_and_family_errors() {
    let limits = Limits {
        max_zones: 500,
        max_visits: 1_000_000,
        max_sites: 200_000,
    };
    let grid = NativeGrid::primal_dual(Family::Hexagon4, Surface::Wgs84Authalic, limits).unwrap();
    let big = lonlat_region(
        &[[0.0, 0.0], [60.0, 0.0], [60.0, 50.0], [0.0, 50.0]],
        &[],
        RingOrientation::SmallerSide,
    );
    for mode in [CoverMode::Center, CoverMode::Intersects, CoverMode::Within] {
        assert!(grid.cover_region(2, &big, mode).unwrap().len() < 500);
        assert!(matches!(
            grid.cover_region(5, &big, mode),
            Err(NativeError::ResourceLimit)
        ));
    }
    // A region covering nearly the whole sphere stops at the budget.
    let mut reversed = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
    reversed.reverse();
    let huge = lonlat_region(&reversed, &[], RingOrientation::RightHand);
    assert!(matches!(
        grid.cover_region(3, &huge, CoverMode::Center),
        Err(NativeError::ResourceLimit)
    ));
    let triangle = NativeGrid::icosahedral(Family::Triangle).unwrap();
    parameter(triangle.cover_region(1, &big, CoverMode::Center));
    parameter(grid.cover_region(31, &big, CoverMode::Center));
}

// ---------------------------------------------------------------- R4

/// Test-side distance from `p` to a convex counterclockwise cell polygon.
fn t_polygon_distance(p: Vec3, poly: &[Vec3]) -> f64 {
    let n = poly.len();
    if (0..n).all(|i| poly[i].cross(poly[(i + 1) % n]).dot(p) >= 0.0) {
        return 0.0;
    }
    (0..n)
        .map(|i| t_arc_distance(p, poly[i], poly[(i + 1) % n]))
        .fold(f64::INFINITY, f64::min)
}

/// Brute-force cap membership; `None` within 1e-9 rad of a decision boundary.
fn cap_oracle(cells: &LevelCells, c: Vec3, r: f64, mode: CoverMode) -> Vec<Option<bool>> {
    (0..cells.zones.len())
        .map(|k| {
            let d = match mode {
                CoverMode::Center => t_angle(c, cells.centres[k]),
                CoverMode::Intersects => t_polygon_distance(c, &cells.polygons[k]),
                CoverMode::Within => PI - t_polygon_distance(-c, &cells.polygons[k]),
            };
            ((d - r).abs() >= 1e-9).then_some(d <= r)
        })
        .collect()
}

fn cap_sweep(tier: Tier) {
    let (mut excluded, mut compared) = (0, 0);
    for (name, grid) in configs(tier) {
        let radius = grid.surface().radius();
        for level in cover_levels(&grid, tier) {
            let cells = level_cells(&grid, level);
            let cell = (4.0 * PI / cells.zones.len() as f64).sqrt();
            let pentagon = cells.centres[0];
            let seam = grid.mesh().vertices()[0] + grid.mesh().vertices()[1];
            let pole = Vec3::Z;
            let other = Vec3::new(0.3, -0.7, 0.2).normalize();
            for (where_, c) in [
                ("pentagon", pentagon),
                ("seam", seam.normalize()),
                ("pole", pole),
                ("other", other),
            ] {
                for r in [0.0, 0.5 * cell, 3.0 * cell, 1e6 / radius, PI / 2.0, PI] {
                    for mode in [CoverMode::Center, CoverMode::Intersects, CoverMode::Within] {
                        let got: BTreeSet<Zone> = grid
                            .cover_cap(level, c, r * radius, mode)
                            .unwrap_or_else(|e| {
                                panic!("{name} L{level} {where_} {r} {mode:?}: {e}")
                            })
                            .into_iter()
                            .collect();
                        for (k, t) in cap_oracle(&cells, c, r, mode).into_iter().enumerate() {
                            compared += 1;
                            let Some(expected) = t else {
                                excluded += 1;
                                continue;
                            };
                            assert_eq!(
                                got.contains(&cells.zones[k]),
                                expected,
                                "{name} L{level} {where_} r={r} {mode:?} {:?}",
                                cells.zones[k]
                            );
                        }
                    }
                }
            }
        }
    }
    eprintln!("caps ({tier:?}): {excluded} of {compared} cell comparisons excluded");
    assert!(excluded * 100 < compared);
}

#[test]
fn cover_cap_matches_brute_force() {
    cap_sweep(Tier::Quick);
}

#[test]
#[ignore = "exhaustive brute-force sweep; run with --release -- --include-ignored"]
fn cover_cap_matches_brute_force_on_all_configurations() {
    cap_sweep(Tier::Full);
}

#[test]
fn cover_cap_budget_and_argument_errors() {
    let limits = Limits {
        max_zones: 1_000,
        max_visits: 1_000_000,
        max_sites: 200_000,
    };
    let grid = NativeGrid::primal_dual(Family::Hexagon4, Surface::Wgs84Authalic, limits).unwrap();
    let radius = grid.surface().radius();
    let c = ll(10.0, 20.0);
    // The whole sphere under `Center` when it fits, else `ResourceLimit`.
    let all = grid
        .cover_cap(2, c, PI * radius, CoverMode::Center)
        .unwrap();
    assert_eq!(all.len() as u128, grid.count_zones(2).unwrap());
    assert!(all.windows(2).all(|w| w[0] < w[1]));
    for mode in [CoverMode::Center, CoverMode::Intersects, CoverMode::Within] {
        assert!(matches!(
            grid.cover_cap(4, c, PI * radius, mode),
            Err(NativeError::ResourceLimit)
        ));
    }
    for bad in [-1.0, f64::NAN, f64::INFINITY, PI * radius * 1.000001] {
        parameter(grid.cover_cap(2, c, bad, CoverMode::Center));
    }
    parameter(grid.cover_cap(2, Vec3::ZERO, 1.0, CoverMode::Center));
    let triangle = NativeGrid::icosahedral(Family::Triangle).unwrap();
    parameter(triangle.cover_cap(1, c, 1.0, CoverMode::Center));
}
