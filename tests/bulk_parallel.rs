//! Parallel bulk queries against a plain serial loop, compared bit for bit.
//!
//! The oracle is the loop the C ABI ran before the bulk functions existed:
//! one query for the whole batch, rebuilt and retried once when its site
//! cache is saturated. A second oracle, a fresh query for every item, checks
//! the premise that the cache affects only speed, never values or errors.
use catalan_dggs::{
    Vec3,
    geographic::Surface,
    hex_a3::{Aperture, HexError},
    native::{
        Family, GridQuery, Limits, NativeError, NativeGrid, Zone,
        bulk::{THREADS_ENV, Threads, default_threads, set_default_threads},
    },
    polyhedra::icosahedron,
};
use std::num::NonZeroUsize;

const SIZES: [usize; 5] = [0, 1, 2047, 2048, 2049];

fn exactly(n: usize) -> Threads {
    Threads::Exactly(NonZeroUsize::new(n).unwrap())
}

fn thread_settings() -> [Threads; 5] {
    [
        exactly(1),
        exactly(2),
        exactly(3),
        exactly(7),
        Threads::Auto,
    ]
}

/// Every grid kind: the four hex apertures and a composite aperture under
/// both root maps, the interpolating icosahedral dual, and the triangle family.
fn grids() -> Vec<(String, NativeGrid, u8)> {
    let surface = Surface::Wgs84Authalic;
    let limits = Limits::default();
    let mut grids = Vec::new();
    for family in [
        Family::Hexagon,
        Family::Hexagon4,
        Family::Hexagon7,
        Family::Hexagon13,
        Family::HexPower {
            aperture: Aperture::Four,
            steps: 2,
        },
    ] {
        let level = if matches!(family, Family::HexPower { .. }) {
            2
        } else {
            3
        };
        grids.push((
            format!("slice-dice {family:?}"),
            NativeGrid::primal_dual(family, surface, limits).unwrap(),
            level,
        ));
        grids.push((
            format!("smooth-catalan {family:?}"),
            NativeGrid::smooth_catalan_with_family(family, surface, limits).unwrap(),
            level,
        ));
    }
    grids.push((
        "interpolating Hexagon".into(),
        NativeGrid::new(icosahedron(), Family::Hexagon, surface, limits).unwrap(),
        3,
    ));
    grids.push((
        "triangle".into(),
        NativeGrid::icosahedral(Family::Triangle).unwrap(),
        4,
    ));
    grids
}

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn direction(&mut self) -> Vec3 {
        let z = 2.0 * self.unit() - 1.0;
        let t = std::f64::consts::TAU * self.unit();
        let r = (1.0 - z * z).sqrt();
        Vec3::new(r * t.cos(), r * t.sin(), z)
    }
}

/// Special points first (apices, seams, cell corners, poles, non-unit
/// directions), then seeded random directions up to `n`.
fn points(grid: &NativeGrid, level: u8, n: usize, seed: u64) -> Vec<Vec3> {
    let mesh = grid.mesh();
    let mut out: Vec<Vec3> = mesh.vertices().to_vec();
    for face in mesh.faces() {
        for axis in 0..3 {
            let a = mesh.vertices()[face[axis] as usize];
            let b = mesh.vertices()[face[(axis + 1) % 3] as usize];
            for t in [0.5, 1.0 / 3.0, std::f64::consts::FRAC_1_SQRT_2] {
                out.push((a * (1.0 - t) + b * t).normalize());
            }
        }
    }
    let count = grid.count_zones(level).unwrap();
    for i in 0..40u128 {
        let zone = grid.zone_at_rank(level, i * count / 40).unwrap();
        out.extend_from_slice(grid.polygon(zone).unwrap().vertices());
    }
    out.extend([
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::new(3.0, -4.0, 12.0),
        Vec3::X * 1e-3,
    ]);
    let mut rng = Rng(seed);
    while out.len() < n {
        out.push(rng.direction());
    }
    out.truncate(n);
    out
}

fn zones(grid: &NativeGrid, level: u8, n: usize, seed: u64) -> Vec<Zone> {
    let count = grid.count_zones(level).unwrap();
    let mut rng = Rng(seed);
    (0..n)
        .map(|i| {
            let rank = if i < 64 {
                (i as u128).min(count - 1)
            } else {
                ((rng.unit() * count as f64) as u128).min(count - 1)
            };
            grid.zone_at_rank(level, rank).unwrap()
        })
        .collect()
}

/// The serial loop with the saturated-cache retry, as the C ABI ran it.
fn serial<'g, T, U>(
    grid: &'g NativeGrid,
    items: &[T],
    op: impl Fn(&mut GridQuery<'g>, &T) -> Result<U, NativeError>,
) -> Result<Vec<U>, NativeError> {
    let mut query = grid.query();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let value = match op(&mut query, item) {
            Err(NativeError::Hex(HexError::ResourceLimit)) => {
                query = grid.query();
                op(&mut query, item)
            }
            other => other,
        }?;
        out.push(value);
    }
    Ok(out)
}

fn vec_bits(v: &[Vec3]) -> Vec<[u64; 3]> {
    v.iter().map(|p| p.to_array().map(f64::to_bits)).collect()
}

fn same_error<T: std::fmt::Debug>(
    actual: Result<T, NativeError>,
    expected: &Result<Vec<impl Sized>, NativeError>,
    label: &str,
) {
    match (actual, expected) {
        (Err(a), Err(e)) => assert_eq!(format!("{a:?}"), format!("{e:?}"), "{label}"),
        (a, e) => panic!("{label}: bulk {:?} vs serial ok={}", a.err(), e.is_ok()),
    }
}

/// Compare every bulk function with the serial loop on `pts` and `zs`.
fn check_all(grid: &NativeGrid, level: u8, pts: &[Vec3], zs: &[Zone], label: &str) {
    let lookups = serial(grid, pts, |q, &p| q.point_to_zone(p, level));
    let centers = serial(grid, zs, |q, &z| q.center(z));
    let areas = serial(grid, zs, |q, &z| q.area(z));
    let polygons = serial(grid, zs, |q, &z| q.polygon(z));
    for threads in thread_settings() {
        let label = format!("{label} n={} {threads:?}", pts.len());
        let bulk = grid.points_to_zones_bulk(level, pts, threads);
        match &lookups {
            Ok(expected) => assert_eq!(&bulk.unwrap(), expected, "{label} lookup"),
            Err(_) => same_error(bulk, &lookups, &label),
        }
        let bulk = grid.centers_bulk(zs, threads);
        match &centers {
            Ok(expected) => assert_eq!(vec_bits(&bulk.unwrap()), vec_bits(expected), "{label}"),
            Err(_) => same_error(bulk, &centers, &label),
        }
        let bulk = grid.areas_bulk(zs, threads);
        match &areas {
            Ok(expected) => assert_eq!(
                bulk.unwrap()
                    .iter()
                    .map(|a| a.to_bits())
                    .collect::<Vec<_>>(),
                expected.iter().map(|a| a.to_bits()).collect::<Vec<_>>(),
                "{label} area"
            ),
            Err(_) => same_error(bulk, &areas, &label),
        }
        let bulk = grid.polygons_bulk(zs, threads);
        match &polygons {
            Ok(expected) => {
                let bulk = bulk.unwrap();
                assert_eq!(bulk.len(), expected.len(), "{label}");
                for (b, e) in bulk.iter().zip(expected) {
                    assert_eq!(vec_bits(b.vertices()), vec_bits(e.vertices()), "{label}");
                }
            }
            Err(_) => same_error(bulk, &polygons, &label),
        }
    }
}

#[test]
fn bulk_equals_serial_for_every_grid_batch_size_and_thread_count() {
    for (name, grid, level) in grids() {
        let pts = points(&grid, level, 2049, 0x9E37_79B9_7F4A_7C15);
        let zs = zones(&grid, level, 2049, 0xD1B5_4A32_D192_ED03);
        for n in SIZES {
            check_all(&grid, level, &pts[..n], &zs[..n], &name);
        }
    }
}

#[test]
fn bulk_equals_serial_on_large_batches() {
    let surface = Surface::Wgs84Authalic;
    let large = [
        (
            "slice-dice A4 L8",
            NativeGrid::primal_dual(Family::Hexagon4, surface, Limits::default()).unwrap(),
            8,
        ),
        (
            "smooth-catalan A4 L5",
            NativeGrid::smooth_catalan_grid().unwrap(),
            5,
        ),
        (
            "triangle L9",
            NativeGrid::icosahedral(Family::Triangle).unwrap(),
            9,
        ),
    ];
    for (name, grid, level) in large {
        let pts = points(&grid, level, 100_000, 0x2545_F491_4F6C_DD1D);
        let zs = zones(&grid, level, 100_000, 0x6A09_E667_F3BC_C909);
        check_all(&grid, level, &pts, &zs, name);
    }
}

/// The site cache must never change a value: a fresh query for every item
/// gives the same results as one warm query, and a tiny site budget that
/// saturates the cache every few items (and makes some items fail outright)
/// gives the same results and the same first error on every thread count.
#[test]
fn site_cache_state_never_changes_values_or_errors() {
    for (name, grid, level) in grids() {
        let pts = points(&grid, level, 600, 0xBF58_476D_1CE4_E5B9);
        let zs = zones(&grid, level, 600, 0x94D0_49BB_1331_11EB);
        let warm = serial(&grid, &pts, |q, &p| q.point_to_zone(p, level)).unwrap();
        let fresh: Vec<_> = pts
            .iter()
            .map(|&p| grid.query().point_to_zone(p, level).unwrap())
            .collect();
        assert_eq!(warm, fresh, "{name}");
        let warm = serial(&grid, &zs, |q, &z| q.area(z)).unwrap();
        let fresh: Vec<_> = zs.iter().map(|&z| grid.area(z).unwrap()).collect();
        assert_eq!(
            warm.iter().map(|a| a.to_bits()).collect::<Vec<_>>(),
            fresh.iter().map(|a| a.to_bits()).collect::<Vec<_>>(),
            "{name}"
        );
    }
    let (mut saturated, mut failed) = (0, 0);
    for max_sites in [40, 120, 400] {
        let limits = Limits {
            max_zones: 10,
            max_visits: 10,
            max_sites,
        };
        let surface = Surface::Wgs84Authalic;
        for grid in [
            NativeGrid::primal_dual(Family::Hexagon7, surface, limits).unwrap(),
            NativeGrid::smooth_catalan_with_family(Family::Hexagon4, surface, limits).unwrap(),
            NativeGrid::new(icosahedron(), Family::Hexagon, surface, limits).unwrap(),
        ] {
            let level = 4;
            let label = format!("max_sites={max_sites} {:?}", grid.hex_geometry());
            let pts = points(&grid, level, 3000, 0xA076_1D64_78BD_642F);
            let zs = zones(&grid, level, 3000, 0xE703_7ED1_A0B4_28DB);
            // Whole batches: values, or the same first error.
            check_all(&grid, level, &pts, &zs, &label);
            // The items a fresh query can evaluate: every thread count must
            // reproduce them although one query saturates every few items.
            let fresh: Vec<_> = pts
                .iter()
                .map(|&p| grid.query().point_to_zone(p, level))
                .collect();
            failed += fresh.iter().filter(|r| r.is_err()).count();
            let good: Vec<Vec3> = pts
                .iter()
                .zip(&fresh)
                .filter_map(|(&p, r)| r.is_ok().then_some(p))
                .collect();
            let mut one = grid.query();
            if good.iter().any(|&p| one.point_to_zone(p, level).is_err()) {
                saturated += 1;
            }
            let expected: Vec<Zone> = fresh.into_iter().filter_map(Result::ok).collect();
            for threads in thread_settings() {
                assert_eq!(
                    grid.points_to_zones_bulk(level, &good, threads).unwrap(),
                    expected,
                    "{label} {threads:?}"
                );
            }
            check_all(&grid, level, &good, &zs, &label);
        }
    }
    assert!(saturated >= 6, "the tiny budgets must saturate the cache");
    assert!(failed > 0, "the tiniest budget must make some lookups fail");
}

#[test]
fn lowest_index_error_wins() {
    let grid = NativeGrid::primal_dual(Family::Hexagon4, Surface::Wgs84Authalic, Limits::default())
        .unwrap();
    let level = 5;
    let bad_level = Zone::Hexagon(catalan_dggs::hex_a3::HexCell {
        resolution: 31,
        vertex: 0,
    });
    let bad_vertex = Zone::Hexagon(catalan_dggs::hex_a3::HexCell {
        resolution: level,
        vertex: u64::MAX,
    });
    let level_error = format!("{:?}", grid.center(bad_level).unwrap_err());
    let vertex_error = format!("{:?}", grid.center(bad_vertex).unwrap_err());
    assert_ne!(level_error, vertex_error);
    for (first, second, expected) in [
        (bad_level, bad_vertex, &level_error),
        (bad_vertex, bad_level, &vertex_error),
    ] {
        let mut zs = zones(&grid, level, 10_000, 7);
        zs[10] = first;
        zs[5000] = second;
        let serial_error = serial(&grid, &zs, |q, &z| q.center(z)).unwrap_err();
        assert_eq!(&format!("{serial_error:?}"), expected);
        for threads in thread_settings() {
            for result in [
                grid.centers_bulk(&zs, threads).map(|_| ()),
                grid.areas_bulk(&zs, threads).map(|_| ()),
                grid.polygons_bulk(&zs, threads).map(|_| ()),
            ] {
                assert_eq!(
                    &format!("{:?}", result.unwrap_err()),
                    expected,
                    "{threads:?}"
                );
            }
        }
    }
    let mut pts = points(&grid, level, 10_000, 11);
    pts[10] = Vec3::splat(f64::NAN);
    pts[5000] = Vec3::ZERO;
    let serial_error = serial(&grid, &pts, |q, &p| q.point_to_zone(p, level)).unwrap_err();
    for threads in thread_settings() {
        let error = grid.points_to_zones_bulk(level, &pts, threads).unwrap_err();
        assert_eq!(
            format!("{error:?}"),
            format!("{serial_error:?}"),
            "{threads:?}"
        );
    }
    // An invalid level fails at the first item, as the serial loop does, and
    // an empty batch succeeds whatever the level, as the serial loop does.
    let serial_error = serial(&grid, &pts, |q, &p| q.point_to_zone(p, 31)).unwrap_err();
    for threads in thread_settings() {
        let error = grid.points_to_zones_bulk(31, &pts, threads).unwrap_err();
        assert_eq!(format!("{error:?}"), format!("{serial_error:?}"));
        assert!(
            grid.points_to_zones_bulk(31, &[], threads)
                .unwrap()
                .is_empty()
        );
    }
}

const PROBE: &str = "CATALAN_BULK_THREADS_PROBE";

/// Runs only in a child process started by `default_threads_precedence`:
/// reports the resolved default before, during and after an override.
#[test]
fn child_reports_default_threads() {
    if std::env::var_os(PROBE).is_none() {
        return;
    }
    let before = default_threads();
    set_default_threads(NonZeroUsize::new(5));
    let overridden = default_threads();
    set_default_threads(None);
    let after = default_threads();
    println!("PROBE {before} {overridden} {after}");
}

fn probe(env: Option<&str>) -> [usize; 3] {
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "child_reports_default_threads",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(PROBE, "1");
    match env {
        Some(value) => command.env(THREADS_ENV, value),
        None => command.env_remove(THREADS_ENV),
    };
    let output = command.output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let line = stdout
        .lines()
        .find_map(|line| line.split_once("PROBE ").map(|(_, rest)| rest))
        .expect("probe line")
        .trim();
    let values: Vec<usize> = line.split(' ').map(|v| v.parse().unwrap()).collect();
    [values[0], values[1], values[2]]
}

#[test]
fn default_threads_precedence() {
    let available = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    assert_eq!(probe(None), [available, 5, available]);
    assert_eq!(probe(Some("3")), [3, 5, 3]);
    assert_eq!(probe(Some(" 12 ")), [12, 5, 12]);
    for invalid in ["0", "-2", "abc", "", "1.5"] {
        assert_eq!(
            probe(Some(invalid)),
            [available, 5, available],
            "{invalid:?}"
        );
    }
}
