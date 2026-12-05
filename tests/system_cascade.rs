//! End-to-end multi-layer scientific cascade integration tests:
//!
//! 1. **SmoothCatalan vs. SliceDice TRiSK Williamson-2 Shallow-Water Benchmark** (L1, L2, L3):
//!    compares the C^1-smoothed `SmoothCatalan` DGGS against `SliceDice` on exact
//!    geostrophic balance, mass/energy conservation, zero Coriolis work, and dual-cell
//!    area regularity.
//! 2. **All-Aperture SmoothCatalan Native/Hex Cascade** (A3, A4, A7, A13):
//!    verifies O(1)/O(w) warm-start locate, center/neighbor Voronoi optimality, and strict
//!    Delaunay materialization across all four Eisenstein apertures.
//! 3. **Full Cross-Module Scientific Cascade**:
//!    `SmoothCatalan` 2:1 AMR -> `DecMesh::from_amr` -> `SphericalCellMesh::from_amr` &
//!    `from_dec` conservative remapping -> `ConservationCodec` `CATWSHD1` shard with
//!    `FLAG_ORDERING_DIGEST` anti-scrambling -> 4D LEO/UAV orbital corridor conflict
//!    detection (`try_detect_corridor_conflicts`, bit-exact `EARTH_RADIUS_M`).

use catalan_dggs::{
    Vec3,
    amr::AmrRefinement,
    analytic_base::pentakis_seed,
    codec::{ConservationCodec, CsrOverlapLevel, QuantizationMode, SHARD_MAGIC, WaveletHierarchy},
    dec::{DecMesh, TriskParams},
    geographic::Surface,
    hex_a3::{Aperture, HexA3, HexGeometry},
    hex_metric::HexQuery,
    native::{HierarchyRelation, NativeGrid},
    orbital::{
        AltitudeShell, EARTH_RADIUS_M, SwathCoverOptions, UavCorridor, UavWaypoint,
        cover_uav_corridor_4d, try_detect_corridor_conflicts,
    },
    remap::{ConservativeRemapper, SphericalCellMesh},
    spatiotemporal::{SpacetimeConfig, SpacetimeCurve},
};
use std::f64::consts::PI;

fn rel_l2_err(a: &[f64], b: &[f64], weights: &[f64]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .zip(weights)
        .map(|((&x, &y), &w)| w * (x - y) * (x - y))
        .sum();
    let den: f64 = b.iter().zip(weights).map(|(&y, &w)| w * y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

fn area_stats(areas: &[f64]) -> (f64, f64) {
    let min_a = areas.iter().copied().fold(f64::INFINITY, f64::min);
    let max_a = areas.iter().copied().fold(0.0_f64, f64::max);
    let mean = areas.iter().sum::<f64>() / (areas.len() as f64);
    let var = areas.iter().map(|&a| (a - mean).powi(2)).sum::<f64>() / (areas.len() as f64);
    (max_a / min_a, var.sqrt() / mean)
}

#[test]
fn smooth_catalan_vs_slice_dice_trisk_williamson2_benchmark() {
    let params = TriskParams::earth_williamson(0.0).unwrap();
    let r = params.radius_meters;
    let u0 = 2.0 * PI * r / (12.0 * 86_400.0);
    let h0 = 2.94e4 / params.gravity;
    let t_total = 86_400.0; // 1 simulated day

    let mut smooth_h_errs = Vec::new();
    let mut slice_h_errs = Vec::new();

    for (level, dt) in [(1u8, 1800.0_f64), (2u8, 900.0_f64), (3u8, 450.0_f64)] {
        let dec_smooth = DecMesh::from_smooth_catalan(level, 50_000).unwrap();
        let slice_grid = HexA3::with_aperture(pentakis_seed().unwrap(), Aperture::Four)
            .unwrap()
            .with_geometry(HexGeometry::SliceDice)
            .unwrap();
        let dec_slice = DecMesh::from_hex_a3(&slice_grid, level, 50_000).unwrap();

        assert_eq!(dec_smooth.vertex_count(), dec_slice.vertex_count());
        assert_eq!(dec_smooth.edge_count(), dec_slice.edge_count());
        assert_eq!(dec_smooth.face_count(), dec_slice.face_count());

        let (smooth_ratio, smooth_cv) = area_stats(dec_smooth.star0());
        let (slice_ratio, slice_cv) = area_stats(dec_slice.star0());
        assert!(
            smooth_ratio < slice_ratio,
            "L{level}: SmoothCatalan area ratio ({smooth_ratio:.5}) should beat SliceDice ({slice_ratio:.5})"
        );
        assert!(
            smooth_cv < slice_cv,
            "L{level}: SmoothCatalan area CV ({smooth_cv:.5}) should beat SliceDice ({slice_cv:.5})"
        );

        let steps = (t_total / dt).round() as usize;
        let run = |dec: &DecMesh| {
            let diag = dec.verify_complex();
            assert_eq!(diag.max_d1_d0, 0.0);
            assert!(diag.max_div_skew_grad < 1e-14);
            assert!(diag.trisk_skew_error < 1e-14);
            assert!(diag.min_star1 > 0.0);
            assert!(diag.min_delaunay_margin > 0.0);

            let s0 = dec.williamson2_state(&params, u0, h0, 0.0).unwrap();
            let d0 = dec.trisk_diagnostics(&s0, &params).unwrap();
            let work_scale = d0.total_energy * params.omega;
            let mut st = s0.clone();
            for _ in 0..steps {
                st = dec.trisk_step_rk4(&st, &params, dt).unwrap();
            }
            let d1 = dec.trisk_diagnostics(&st, &params).unwrap();
            let mass_drift = (d1.total_mass - d0.total_mass).abs() / d0.total_mass.abs();
            let energy_drift = (d1.total_energy - d0.total_energy).abs() / d0.total_energy.abs();
            let cor_work = d1.coriolis_work.abs() / work_scale;
            let h_err = rel_l2_err(&st.h, &s0.h, dec.star0());
            let u_err = rel_l2_err(&st.u, &s0.u, dec.star1());
            assert!(mass_drift < 1e-13, "mass drift {mass_drift:.3e}");
            assert!(energy_drift < 1e-7, "energy drift {energy_drift:.3e}");
            assert!(cor_work < 1e-13, "Coriolis work {cor_work:.3e}");
            (h_err, u_err, mass_drift, energy_drift, cor_work)
        };

        let (sh, su, sm, se, sc) = run(&dec_smooth);
        let (dh, du, dm, de, dc) = run(&dec_slice);
        println!(
            "[W2 L{level} N={}] SmoothCatalan(h={sh:.3e}, u={su:.3e}, ratio={smooth_ratio:.4}, cv={smooth_cv:.4}, m={sm:.1e}, e={se:.1e}, c={sc:.1e}) | \
             SliceDice(h={dh:.3e}, u={du:.3e}, ratio={slice_ratio:.4}, cv={slice_cv:.4}, m={dm:.1e}, e={de:.1e}, c={dc:.1e})",
            dec_smooth.vertex_count()
        );
        smooth_h_errs.push(sh);
        slice_h_errs.push(dh);
    }

    // Both converge monotonically L1 -> L2 -> L3; SmoothCatalan reaches < 5e-3 at L3.
    assert!(smooth_h_errs[1] < smooth_h_errs[0] && smooth_h_errs[2] < smooth_h_errs[1]);
    assert!(slice_h_errs[1] < slice_h_errs[0] && slice_h_errs[2] < slice_h_errs[1]);
    assert!(
        smooth_h_errs[2] < 5e-3,
        "SmoothCatalan L3 W2 error too large: {:.3e}",
        smooth_h_errs[2]
    );
}

#[test]
fn smooth_catalan_all_four_apertures_delaunay_and_locate_cascade() {
    let probes = [
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.42, -0.61, 0.671_788_657_242_737_2).normalize(),
        Vec3::new(-0.81, 0.27, -0.520_576_603_392_814_8).normalize(),
        Vec3::new(0.11, 0.99, -0.088_317_608_663_278_46).normalize(),
    ];

    for (aperture, max_mat_level, deep_level) in [
        (Aperture::Three, 3u8, 10u8),
        (Aperture::Four, 3u8, 10u8),
        (Aperture::Seven, 2u8, 8u8),
        (Aperture::Thirteen, 2u8, 6u8),
    ] {
        let hex = HexA3::with_aperture(pentakis_seed().unwrap(), aperture)
            .unwrap()
            .with_geometry(HexGeometry::SmoothCatalan)
            .unwrap();

        // 1. Strict spherical Delaunay materialization holds across all levels <= max_mat_level.
        for lvl in 0..=max_mat_level {
            let mat = hex.materialize(lvl, 50_000).unwrap();
            assert_eq!(mat.cell_count(), hex.cell_count(lvl).unwrap());
        }

        // 2. Deep O(w) warm-start locate matches brute-force neighbor optimality.
        let mut q = HexQuery::new(&hex, 100_000);
        for &p in &probes {
            let cell = q.point_to_cell(p, deep_level).unwrap();
            let c = q.center(cell).unwrap();
            let d_v = (p - c).length_squared();
            for nb in hex.neighbors(cell).unwrap() {
                let cn = q.center(nb).unwrap();
                let d_n = (p - cn).length_squared();
                assert!(
                    d_v <= d_n + 1e-12,
                    "aperture {aperture:?} L{deep_level}: located site not Voronoi-nearest ({d_v:.3e} > {d_n:.3e})"
                );
            }
        }
    }

    // NativeGrid first-class SmoothCatalan constructor works and keeps distinct configuration_id.
    let g_default = NativeGrid::default_grid().unwrap();
    let g_smooth = NativeGrid::smooth_catalan_grid().unwrap();
    assert_ne!(g_default.configuration_id(), g_smooth.configuration_id());
    assert_eq!(
        g_default.count_zones(4).unwrap(),
        g_smooth.count_zones(4).unwrap()
    );
}

#[test]
fn full_cross_module_scientific_cascade_amr_dec_remap_codec_orbital() {
    // 1. Layer 0-2: SmoothCatalan 2:1-balanced adaptive AMR mesh around a storm cap.
    let storm = Vec3::new(
        0.45,
        0.55,
        (1.0 - 0.45_f64.powi(2) - 0.55_f64.powi(2)).sqrt(),
    );
    let amr_hex = AmrRefinement::default_smooth_catalan_a4_grid().unwrap();
    let amr = AmrRefinement::new(1, 2)
        .unwrap()
        .with_cap(storm, 0.7, 2)
        .unwrap()
        .build(&amr_hex)
        .unwrap();
    assert!(amr.cell_count() > 122 && amr.cell_count() < 482);
    assert!(amr.area_closure_error() < 1e-11);
    assert!(amr.min_delaunay_margin() > 0.0);

    // 2. AMR -> DEC complex with exact de Rham & TRiSK invariants.
    let dec_amr = DecMesh::from_amr(&amr).unwrap();
    let diag = dec_amr.verify_complex();
    assert_eq!(diag.max_d1_d0, 0.0);
    assert!(diag.max_div_skew_grad < 1e-14);
    assert!(diag.trisk_skew_error < 1e-14);
    assert!(diag.min_star1 > 0.0);
    let amr_doc = amr.to_json_document(EARTH_RADIUS_M).unwrap();
    let dec_doc = dec_amr.to_json_document(EARTH_RADIUS_M).unwrap();
    assert_eq!(amr_doc["sites"].as_array().unwrap().len(), amr.cell_count());
    assert_eq!(
        dec_doc["sites"].as_array().unwrap().len(),
        dec_amr.vertex_count()
    );

    // 3. Conservative remapping: LatLon -> SmoothCatalan AMR -> uniform SmoothCatalan DEC L2.
    let latlon = SphericalCellMesh::regular_lon_lat(24, 12).unwrap();
    let amr_cells = SphericalCellMesh::from_amr(&amr).unwrap();
    let dec_smooth_l2 = DecMesh::from_smooth_catalan(2, 50_000).unwrap();
    let dec_cells = SphericalCellMesh::from_dec(&dec_smooth_l2).unwrap();

    let r_ll_to_amr = ConservativeRemapper::build(&latlon, &amr_cells, 200_000).unwrap();
    let r_amr_to_dec = ConservativeRemapper::build(&amr_cells, &dec_cells, 200_000).unwrap();

    let field_ll: Vec<f64> = latlon
        .centers
        .iter()
        .map(|c| 2.0 + 0.9 * c.z + 0.6 * (c.x * c.x - c.y * c.y))
        .collect();
    let mass_ll: f64 = latlon
        .areas
        .iter()
        .zip(&field_ll)
        .map(|(&a, &v)| a * v)
        .sum();
    let field_amr = r_ll_to_amr.remap_second_order(&field_ll).unwrap();
    let field_dec = r_amr_to_dec.remap_second_order(&field_amr).unwrap();
    let mass_amr: f64 = amr_cells
        .areas
        .iter()
        .zip(&field_amr)
        .map(|(&a, &v)| a * v)
        .sum();
    let mass_dec: f64 = dec_cells
        .areas
        .iter()
        .zip(&field_dec)
        .map(|(&a, &v)| a * v)
        .sum();
    assert!((mass_amr - mass_ll).abs() / mass_ll.abs() < 1e-13);
    assert!((mass_dec - mass_ll).abs() / mass_ll.abs() < 1e-13);

    // Verify new remapper JSON schema fields (rBalancedOverlaps, sourceCenters, targetCenters).
    let remap_doc = r_amr_to_dec.to_json_document();
    assert_eq!(
        remap_doc["rBalancedOverlaps"].as_array().unwrap().len(),
        r_amr_to_dec.nnz()
    );
    assert_eq!(
        remap_doc["sourceCenters"].as_array().unwrap().len(),
        amr_cells.len()
    );
    assert_eq!(
        remap_doc["targetCenters"].as_array().unwrap().len(),
        dec_cells.len()
    );

    // 4. Conservation-guaranteed wavelet compression of the SmoothCatalan L2 field + anti-scrambling.
    let g_smooth = NativeGrid::smooth_catalan_grid().unwrap();
    let hier_hilbert = WaveletHierarchy::from_native_grid(&g_smooth, 0, 2).unwrap();
    let codec = ConservationCodec::new(hier_hilbert);
    let shard = codec
        .encode_shard(
            &field_dec,
            QuantizationMode::ErrorBounded { abs_tol: 1e-3 },
            64,
        )
        .unwrap();
    assert_eq!(&shard.bytes[0..8], SHARD_MAGIC);
    let decoded = codec.decode_shard(&shard.bytes).unwrap();
    let mass_decoded: f64 = codec
        .hierarchy()
        .fine_areas()
        .iter()
        .zip(&decoded)
        .map(|(&a, &v)| a * v)
        .sum();
    let mass_fine_src: f64 = codec
        .hierarchy()
        .fine_areas()
        .iter()
        .zip(&field_dec)
        .map(|(&a, &v)| a * v)
        .sum();
    assert!((mass_decoded - mass_fine_src).abs() / mass_fine_src.abs() < 1e-14);
    let max_err = field_dec
        .iter()
        .zip(&decoded)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_err <= 1e-3 + 1e-12);

    // Mismatched ordering hierarchy (identity rank order vs Hilbert) MUST fail cleanly!
    let mut csr_levels = Vec::new();
    for lvl in 0u8..2u8 {
        let st = g_smooth
            .geometric_hierarchy_stencil(lvl, HierarchyRelation::Children, None)
            .unwrap();
        csr_levels.push(CsrOverlapLevel {
            coarse_count: st.output_ranks.len(),
            fine_count: st.input_ranks.len(),
            coarse_areas: st.output_areas,
            fine_areas: st.input_areas,
            r_offsets: st.offsets.iter().map(|&v| v as usize).collect(),
            r_indices: st.indices.iter().map(|&v| v as usize).collect(),
            overlap_areas: st.overlap_areas,
            fine_order: None,
        });
    }
    let hier_identity = WaveletHierarchy::from_csr(&csr_levels).unwrap();
    let bad_codec = ConservationCodec::new(hier_identity);
    assert!(bad_codec.decode_shard(&shard.bytes).is_err());

    // 5. 4D Orbital & UAV corridor cascade: bit-exact EARTH_RADIUS_M & conflict detection.
    assert_eq!(
        EARTH_RADIUS_M.to_bits(),
        Surface::Wgs84Authalic.radius().to_bits()
    );
    let st_cfg = SpacetimeConfig::for_wave_speed(25.0, SpacetimeCurve::Hilbert, Some(10)).unwrap();
    let shell = AltitudeShell::new(0.0, 25.0).unwrap();
    let c1 = UavCorridor {
        uav_id: 1,
        waypoints: vec![
            UavWaypoint::from_lat_lon(37.5, -122.02, 150.0, 0.0).unwrap(),
            UavWaypoint::from_lat_lon(37.5, -121.98, 150.0, 60.0).unwrap(),
        ],
        horiz_sep_m: 1500.0,
        vert_sep_m: 50.0,
    };
    let c2 = UavCorridor {
        uav_id: 2,
        waypoints: vec![
            UavWaypoint::from_lat_lon(37.48, -122.00, 150.0, 0.0).unwrap(),
            UavWaypoint::from_lat_lon(37.52, -122.00, 150.0, 60.0).unwrap(),
        ],
        horiz_sep_m: 1500.0,
        vert_sep_m: 50.0,
    };
    let opts = SwathCoverOptions {
        level: 13,
        max_cells_per_step: 512,
        max_intervals: 4_096,
        coalesce_gap: 0,
    };
    let cov1 = cover_uav_corridor_4d(&amr_hex, st_cfg, shell, &c1, opts).unwrap();
    let cov2 = cover_uav_corridor_4d(&amr_hex, st_cfg, shell, &c2, opts).unwrap();
    let conflicts = try_detect_corridor_conflicts(&[(1, cov1), (2, cov2)]).unwrap();
    assert!(
        !conflicts.is_empty(),
        "crossing UAV corridors on SmoothCatalan A4 must report 4D conflict"
    );
}
