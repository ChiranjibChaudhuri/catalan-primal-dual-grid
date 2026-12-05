//! Executed invariants of the exact conservative remapper between regular
//! latitude-longitude grids and the Catalan A4 grid (both root maps).
//!
//! For every case the remapper is built from exact overlap areas and checked for:
//! - non-negative overlaps and weights (forward and adjoint);
//! - raw overlap closure per source cell (sum over targets) and per target cell
//!   (sum over sources) within the module's own `AREA_CLOSURE_TOLERANCE`;
//! - constant reproduction by first-order, second-order and adjoint transfers;
//! - global integral preservation by first-order and second-order remap
//!   (`sum A_t u_t == sum A_s u_s`, documented `< 1e-14`) and by the adjoint
//!   (mass conservation and `<R u_s, u_t>_{M_t} == <u_s, P u_t>_{M_s}`,
//!   documented `< 1e-14`);
//! - the same checks restricted to the pole rows and the antimeridian column.
//!
//! Heavier sizes run with `cargo test --release --test remap_invariants -- --ignored`.

use catalan_dggs::{
    geographic::Surface,
    native::NativeGrid,
    remap::{AREA_CLOSURE_TOLERANCE, ConservativeRemapper, RemapError, SphericalCellMesh},
};
use std::time::Instant;

/// Documented global-integral tolerance (`remap_second_order`, `remap_adjoint` docs),
/// measured relative to `sum A |u|` so it is independent of the field's sign.
const MASS_TOLERANCE: f64 = 1e-14;
/// Constant reproduction tolerance used by the existing remap suite.
const CONSTANT_TOLERANCE: f64 = 1e-14;
const MAX_PAIRS: usize = 50_000_000;

#[derive(Clone, Copy, Debug)]
enum RootMap {
    SliceDice,
    Smooth,
}

fn catalan_mesh(map: RootMap, level: u8) -> SphericalCellMesh {
    let grid = match map {
        RootMap::SliceDice => NativeGrid::default_grid().unwrap(),
        RootMap::Smooth => NativeGrid::smooth_catalan_grid().unwrap(),
    };
    let mut mesh = SphericalCellMesh::from_native_grid(&grid, level).unwrap();
    mesh.name = format!("{map:?}-L{level}");
    mesh
}

fn kahan(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
    for x in values {
        let y = x - comp;
        let t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    sum
}

fn mass(areas: &[f64], u: &[f64]) -> f64 {
    kahan(areas.iter().zip(u).map(|(&a, &v)| a * v))
}

fn abs_mass(areas: &[f64], u: &[f64]) -> f64 {
    kahan(areas.iter().zip(u).map(|(&a, &v)| a * v.abs())).max(f64::MIN_POSITIVE)
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

/// Cells of a `regular_lon_lat(n_lon, n_lat)` mesh lying in a pole row or in
/// the antimeridian column (`i == 0` starts at -180 degrees, `i == n_lon - 1`
/// ends at +180 degrees).
fn latlon_special_cells(n_lon: usize, n_lat: usize) -> Vec<(&'static str, Vec<usize>)> {
    let south: Vec<usize> = (0..n_lon).collect();
    let north: Vec<usize> = (0..n_lon).map(|i| (n_lat - 1) * n_lon + i).collect();
    let antimeridian: Vec<usize> = (0..n_lat)
        .flat_map(|j| [j * n_lon, j * n_lon + n_lon - 1])
        .collect();
    vec![
        ("south-pole-row", south),
        ("north-pole-row", north),
        ("antimeridian-column", antimeridian),
    ]
}

fn indicator(n: usize, cells: &[usize]) -> Vec<f64> {
    let mut u = vec![0.0; n];
    for &c in cells {
        u[c] = 1.0;
    }
    u
}

/// Which side of the remapper is the latitude-longitude mesh.
#[derive(Clone, Copy, PartialEq)]
enum LatLonSide {
    Source,
    Target,
}

struct Worst {
    closure: f64,
    mass: f64,
    constant: f64,
}

fn rel_mass_error(m_out: f64, m_in: f64, scale: f64) -> f64 {
    (m_out - m_in).abs() / scale
}

/// Check every invariant on one built remapper. Returns the worst values seen.
fn check_invariants(
    src: &SphericalCellMesh,
    tgt: &SphericalCellMesh,
    r: &ConservativeRemapper,
    latlon: (LatLonSide, usize, usize),
) -> Worst {
    let label = format!("{} -> {}", src.name, tgt.name);
    let (ns, nt) = (src.len(), tgt.len());

    // 1. Non-negativity.
    assert!(
        r.r_overlaps.iter().all(|&o| o > 0.0),
        "{label}: raw overlap <= 0"
    );
    assert!(
        r.r_balanced_overlaps.iter().all(|&o| o >= 0.0),
        "{label}: balanced overlap < 0"
    );
    assert!(
        r.r_weights.iter().all(|&w| w >= 0.0),
        "{label}: forward weight < 0"
    );
    assert!(
        r.p_weights.iter().all(|&w| w >= 0.0),
        "{label}: adjoint weight < 0"
    );

    // 2. Raw overlap closure in both directions, recomputed independently.
    let mut col_sum = vec![Vec::new(); ns];
    let row_err: Vec<f64> = (0..nt)
        .map(|i| {
            let range = r.r_offsets[i]..r.r_offsets[i + 1];
            for e in range.clone() {
                col_sum[r.r_indices[e]].push(r.r_overlaps[e]);
            }
            let s = kahan(r.r_overlaps[range].iter().copied());
            (s - tgt.areas[i]).abs() / tgt.areas[i]
        })
        .collect();
    let col_err: Vec<f64> = (0..ns)
        .map(|j| (kahan(col_sum[j].iter().copied()) - src.areas[j]).abs() / src.areas[j])
        .collect();
    let max_row = row_err.iter().copied().fold(0.0, f64::max);
    let max_col = col_err.iter().copied().fold(0.0, f64::max);
    assert!(
        max_row <= AREA_CLOSURE_TOLERANCE,
        "{label}: row closure {max_row:e}"
    );
    assert!(
        max_col <= AREA_CLOSURE_TOLERANCE,
        "{label}: column closure {max_col:e}"
    );

    // 3. Fields: constant, smooth, noise.
    let mut rng = Lcg(0x5eed ^ (ns as u64) << 20 ^ nt as u64);
    let smooth: Vec<f64> = src
        .centers
        .iter()
        .map(|c| 1.5 + 0.8 * c.z + 1.2 * (c.x * c.x - c.y * c.y) + 0.6 * c.x * c.y * c.z)
        .collect();
    let noise: Vec<f64> = (0..ns).map(|_| rng.next() * 2.0 - 0.5).collect();
    let constant = vec![2.75_f64; ns];
    let mut fields: Vec<(String, Vec<f64>)> = vec![
        ("constant".into(), constant),
        ("smooth".into(), smooth),
        ("noise".into(), noise),
    ];
    let (side, n_lon, n_lat) = latlon;
    let special = latlon_special_cells(n_lon, n_lat);
    if side == LatLonSide::Source {
        for (name, cells) in &special {
            fields.push(((*name).into(), indicator(ns, cells)));
        }
    }

    let mut worst_mass = 0.0_f64;
    let mut worst_const = 0.0_f64;
    for (name, u) in &fields {
        let m_in = mass(&src.areas, u);
        let scale = abs_mass(&src.areas, u);
        for (order, out) in [
            (1, r.remap_first_order(u).unwrap()),
            (2, r.remap_second_order(u).unwrap()),
        ] {
            let e = rel_mass_error(mass(&tgt.areas, &out), m_in, scale);
            assert!(
                e < MASS_TOLERANCE,
                "{label}: order {order} global integral of {name} off by {e:e}"
            );
            worst_mass = worst_mass.max(e);
            if name == "constant" {
                for (i, &v) in out.iter().enumerate() {
                    let d = (v - 2.75).abs() / 2.75;
                    assert!(
                        d < CONSTANT_TOLERANCE,
                        "{label}: order {order} constant at target {i}: {v}"
                    );
                    worst_const = worst_const.max(d);
                }
            }
        }
    }

    // 4. Adjoint: constants, mass conservation and the discrete adjoint identity.
    let const_t = vec![-1.25_f64; nt];
    for (j, &v) in r.remap_adjoint(&const_t).unwrap().iter().enumerate() {
        let d = (v + 1.25).abs() / 1.25;
        assert!(
            d < CONSTANT_TOLERANCE,
            "{label}: adjoint constant at source {j}: {v}"
        );
        worst_const = worst_const.max(d);
    }
    let mut adj_fields: Vec<(String, Vec<f64>)> = vec![(
        "noise".into(),
        (0..nt).map(|_| rng.next() * 3.0 - 1.0).collect(),
    )];
    if side == LatLonSide::Target {
        for (name, cells) in &special {
            adj_fields.push(((*name).into(), indicator(nt, cells)));
        }
    }
    let u_s = &fields[2].1;
    let ru = r.remap_first_order(u_s).unwrap();
    for (name, v_t) in &adj_fields {
        let pv = r.remap_adjoint(v_t).unwrap();
        let e = rel_mass_error(
            mass(&src.areas, &pv),
            mass(&tgt.areas, v_t),
            abs_mass(&tgt.areas, v_t),
        );
        assert!(
            e < MASS_TOLERANCE,
            "{label}: adjoint mass of {name} off by {e:e}"
        );
        worst_mass = worst_mass.max(e);
        let lhs = kahan((0..nt).map(|i| tgt.areas[i] * ru[i] * v_t[i]));
        let rhs = kahan((0..ns).map(|j| src.areas[j] * u_s[j] * pv[j]));
        let scale =
            kahan((0..nt).map(|i| tgt.areas[i] * (ru[i] * v_t[i]).abs())).max(f64::MIN_POSITIVE);
        let e = (lhs - rhs).abs() / scale;
        assert!(
            e < MASS_TOLERANCE,
            "{label}: adjoint identity with {name} off by {e:e}"
        );
        worst_mass = worst_mass.max(e);
    }

    // 5. Pole rows and antimeridian column: per-cell closure on those cells.
    let errs = match side {
        LatLonSide::Source => &col_err,
        LatLonSide::Target => &row_err,
    };
    for (name, cells) in &special {
        for &c in cells {
            assert!(
                errs[c] <= AREA_CLOSURE_TOLERANCE,
                "{label}: {name} cell {c} closure {:e}",
                errs[c]
            );
        }
    }

    Worst {
        closure: max_row.max(max_col),
        mass: worst_mass,
        constant: worst_const,
    }
}

fn run_case(n_lon: usize, n_lat: usize, map: RootMap, level: u8, both_directions: bool) {
    let ll = SphericalCellMesh::regular_lon_lat(n_lon, n_lat).unwrap();
    let cat = catalan_mesh(map, level);
    let t0 = Instant::now();
    let fwd = ConservativeRemapper::build(&ll, &cat, MAX_PAIRS)
        .unwrap_or_else(|e| panic!("{} -> {}: build failed: {e}", ll.name, cat.name));
    let t_build = t0.elapsed().as_secs_f64();
    let w = check_invariants(&ll, &cat, &fwd, (LatLonSide::Source, n_lon, n_lat));
    println!(
        "{:>26} -> {:<14} nnz={:>8} closure={:.1e} mass={:.1e} const={:.1e} build={t_build:.2}s",
        ll.name,
        cat.name,
        fwd.nnz(),
        w.closure,
        w.mass,
        w.constant
    );
    if both_directions {
        let t0 = Instant::now();
        let back = ConservativeRemapper::build(&cat, &ll, MAX_PAIRS)
            .unwrap_or_else(|e| panic!("{} -> {}: build failed: {e}", cat.name, ll.name));
        let t_build = t0.elapsed().as_secs_f64();
        let w = check_invariants(&cat, &ll, &back, (LatLonSide::Target, n_lon, n_lat));
        println!(
            "{:>26} -> {:<14} nnz={:>8} closure={:.1e} mass={:.1e} const={:.1e} build={t_build:.2}s",
            cat.name,
            ll.name,
            back.nnz(),
            w.closure,
            w.mass,
            w.constant
        );
    }
}

fn run_sizes(sizes: &[(usize, usize)], levels: std::ops::RangeInclusive<u8>, both: bool) {
    for &(n_lon, n_lat) in sizes {
        for level in levels.clone() {
            for map in [RootMap::SliceDice, RootMap::Smooth] {
                run_case(n_lon, n_lat, map, level, both);
            }
        }
    }
}

#[test]
fn small_and_typical_latlon_grids_all_levels_both_root_maps() {
    run_sizes(&[(3, 2), (4, 3), (36, 18), (72, 36)], 0..=4, true);
}

#[test]
fn strongly_anisotropic_latlon_grids() {
    run_sizes(&[(3, 200), (400, 2)], 0..=2, true);
}

#[test]
#[ignore = "heavy: anisotropic grids at levels 3-4"]
fn strongly_anisotropic_latlon_grids_fine_levels() {
    run_sizes(&[(3, 200), (400, 2)], 3..=4, true);
}

/// 360x180 (1 degree) cells are much finer than Catalan L0-L2 cells; 8x4 and
/// 6x3 cells are much coarser than L3-L4 cells.
#[test]
fn latlon_cells_much_finer_and_much_coarser_than_catalan() {
    run_sizes(&[(8, 4), (6, 3)], 3..=4, true);
    run_sizes(&[(360, 180)], 0..=1, false);
}

#[test]
#[ignore = "heavy: 1-degree grid against levels 2-4 in both directions"]
fn latlon_cells_much_finer_than_catalan_heavy() {
    run_sizes(&[(360, 180)], 2..=4, true);
}

/// Pole rows (polar triangles sharing the exact pole vector) and the
/// antimeridian column: indicator fields on exactly those cells must keep
/// their integral, and the cells must close individually (checked inside
/// `check_invariants` for every case; here on dedicated sizes whose pole and
/// antimeridian cells straddle several Catalan cells).
#[test]
fn pole_rows_and_antimeridian_column_are_closed_and_conserved() {
    for (n_lon, n_lat) in [(5, 7), (24, 12), (7, 90)] {
        for map in [RootMap::SliceDice, RootMap::Smooth] {
            run_case(n_lon, n_lat, map, 3, true);
        }
    }
}
// ---------------------------------------------------------------------------
// FFI-01: latitude convention of the regular latitude-longitude mesh.
// ---------------------------------------------------------------------------

/// Mean of (remapped value - geodetic latitude of the Catalan cell centre) over
/// cells whose centre's geodetic latitude lies in `lo..hi` degrees.
fn band_mean_offset(cat: &SphericalCellMesh, out: &[f64], lo: f64, hi: f64) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for (i, &c) in cat.centers.iter().enumerate() {
        let [lat, _] = Surface::Wgs84Authalic.geographic(c).unwrap();
        if lat > lo && lat < hi {
            sum += out[i] - lat;
            n += 1;
        }
    }
    assert!(n > 0);
    sum / n as f64
}

#[test]
fn geodetic_latlon_grid_lands_on_geodetic_latitude() {
    let (n_lon, n_lat) = (180, 90);
    let row_centre_lat: Vec<f64> = (0..n_lat)
        .flat_map(|j| {
            let lat = -90.0 + (j as f64 + 0.5) * 180.0 / n_lat as f64;
            std::iter::repeat_n(lat, n_lon)
        })
        .collect();
    let cat = catalan_mesh(RootMap::SliceDice, 4);

    // Contrast: the authalic-spaced mesh shifts a geodetic field by ~0.128 deg.
    let authalic = SphericalCellMesh::regular_lon_lat(n_lon, n_lat).unwrap();
    let r = ConservativeRemapper::build(&authalic, &cat, MAX_PAIRS).unwrap();
    let out = r.remap_second_order(&row_centre_lat).unwrap();
    let north = band_mean_offset(&cat, &out, 40.0, 50.0);
    let south = band_mean_offset(&cat, &out, -50.0, -40.0);
    println!("regular_lon_lat: mean offset 40..50N {north:+.4} deg, 40..50S {south:+.4} deg");
    assert!(north < -0.12 && north > -0.14, "{north}");
    assert!(south > 0.12 && south < 0.14, "{south}");

    let geodetic = SphericalCellMesh::regular_lon_lat_geodetic(n_lon, n_lat).unwrap();
    assert_eq!(geodetic.len(), authalic.len());
    assert_eq!(geodetic.ids, authalic.ids);
    let r = ConservativeRemapper::build(&geodetic, &cat, MAX_PAIRS).unwrap();
    let out = r.remap_second_order(&row_centre_lat).unwrap();
    let north = band_mean_offset(&cat, &out, 40.0, 50.0);
    let south = band_mean_offset(&cat, &out, -50.0, -40.0);
    println!(
        "regular_lon_lat_geodetic: mean offset 40..50N {north:+.4} deg, 40..50S {south:+.4} deg"
    );
    assert!(north.abs() < 0.01, "{north}");
    assert!(south.abs() < 0.01, "{south}");
}

#[test]
fn geodetic_latlon_grid_layout_matches_authalic_grid() {
    for (n_lon, n_lat) in [(3, 2), (4, 3), (36, 18), (7, 90)] {
        let a = SphericalCellMesh::regular_lon_lat(n_lon, n_lat).unwrap();
        let g = SphericalCellMesh::regular_lon_lat_geodetic(n_lon, n_lat).unwrap();
        assert_eq!(a.ids, g.ids);
        assert!((g.total_area() - 4.0 * std::f64::consts::PI).abs() < AREA_CLOSURE_TOLERANCE);
        // Same vertex layout as `regular_lon_lat` (row-major, south to north,
        // west to east from -180 degrees); only the row-edge latitudes move,
        // and every non-pole vertex lies on a geodetic row edge.
        for j in 0..n_lat {
            let lo = -90.0 + 180.0 * j as f64 / n_lat as f64;
            let hi = -90.0 + 180.0 * (j + 1) as f64 / n_lat as f64;
            for i in 0..n_lon {
                let k = j * n_lon + i;
                let (va, vg) = (a.polygons[k].vertices(), g.polygons[k].vertices());
                assert_eq!(va.len(), vg.len(), "{n_lon}x{n_lat} cell {k}");
                for (&pa, &pg) in va.iter().zip(vg) {
                    if pg.z.abs() == 1.0 {
                        assert_eq!(pa, pg, "{n_lon}x{n_lat} cell {k}: pole vertex");
                        continue;
                    }
                    let ha = pa.x.hypot(pa.y);
                    let hg = pg.x.hypot(pg.y);
                    assert!(
                        (pa.x / ha - pg.x / hg).abs() < 1e-14
                            && (pa.y / ha - pg.y / hg).abs() < 1e-14,
                        "{n_lon}x{n_lat} cell {k}: longitude moved"
                    );
                    let [lat, _] = Surface::Wgs84Authalic.geographic(pg).unwrap();
                    assert!(
                        (lat - lo).abs() < 1e-9 || (lat - hi).abs() < 1e-9,
                        "{n_lon}x{n_lat} cell {k}: vertex at geodetic {lat}, row {lo}..{hi}"
                    );
                }
            }
        }
        // Row edges sit at the authalic latitude of the geodetic edge.
        for j in 1..n_lat {
            let lat_deg = -90.0 + 180.0 * j as f64 / n_lat as f64;
            let edge = Surface::Wgs84Authalic.direction(lat_deg, -180.0).unwrap();
            let v = g.polygons[j * n_lon].vertices();
            assert!(
                v.iter().any(|&p| (p - edge).length() < 1e-14),
                "{n_lon}x{n_lat} row {j}"
            );
        }
    }
    assert!(matches!(
        SphericalCellMesh::regular_lon_lat_geodetic(2, 5),
        Err(RemapError::InvalidParameter(_))
    ));
    assert!(matches!(
        SphericalCellMesh::regular_lon_lat_geodetic(5, 1),
        Err(RemapError::InvalidParameter(_))
    ));
}

// ---------------------------------------------------------------------------
// Second-order remap near the largest finite values.
// ---------------------------------------------------------------------------

/// Differences such as `u_k - u_j` overflow for these fields; the gradient
/// reconstruction then yields a non-finite gradient, which is dropped (that
/// cell falls back to first order), so the output stays finite.
#[test]
fn second_order_near_f64_max_stays_finite() {
    let ll = SphericalCellMesh::regular_lon_lat(36, 18).unwrap();
    let cat = catalan_mesh(RootMap::SliceDice, 2);
    let r = ConservativeRemapper::build(&ll, &cat, MAX_PAIRS).unwrap();
    let big = f64::MAX / 4.0;
    let fields: Vec<(&str, Vec<f64>)> = vec![
        (
            "+-alternating",
            (0..ll.len())
                .map(|k| if k % 2 == 0 { big } else { -big })
                .collect(),
        ),
        ("ramp", ll.centers.iter().map(|c| big * c.z).collect()),
        (
            "checker",
            (0..ll.len())
                .map(|k| if (k / 36 + k) % 3 == 0 { big } else { -big })
                .collect(),
        ),
        (
            "near-max",
            (0..ll.len())
                .map(|k| if k % 2 == 0 { f64::MAX } else { -f64::MAX })
                .collect(),
        ),
    ];
    for (name, u) in &fields {
        let out = r
            .remap_second_order(u)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            out.iter().all(|v| v.is_finite()),
            "{name}: non-finite second-order output"
        );
    }
}
