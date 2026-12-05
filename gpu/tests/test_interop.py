"""Unit tests for native C-ABI FFI bridge and xdggs / DuckDB / GeoParquet interop."""
from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))

from catalan_dggs_gpu.interop import (
    CachedLatLonRemapper,
    CatalanGridInfo,
    CatalanNativeBridge,
    ConservativeRemapOperator,
    DecodedSpacetimeKeys,
    DuckDBParquetSpacetimeHelper,
    REMAP_SCHEMA,
    U128_MAX,
    WGS84_AUTHALIC_RADIUS_M,
    _get_default_bridge,
    find_native_ffi_library,
    latlon_grid_geometry,
)


def _ensure_ffi_library() -> Path:
    try:
        return find_native_ffi_library()
    except FileNotFoundError:
        manifest = ROOT / "crates" / "catalan-dggs-ffi" / "Cargo.toml"
        subprocess.run(
            ["cargo", "build", "--release", "--manifest-path", str(manifest)],
            cwd=str(ROOT),
            check=True,
        )
        return find_native_ffi_library()


def _find_mbd_binary() -> Path:
    candidates = (
        ("target/release/mbd.exe", "target/debug/mbd.exe", "target/release/mbd", "target/debug/mbd")
        if os.name == "nt"
        else ("target/release/mbd", "target/debug/mbd", "target/release/mbd.exe", "target/debug/mbd.exe")
    )
    for rel in candidates:
        path = ROOT / rel
        if path.is_file():
            return path
    subprocess.run(["cargo", "build", "--release", "--bin", "mbd"], cwd=str(ROOT), check=True)
    for rel in candidates:
        path = ROOT / rel
        if path.is_file():
            return path
    raise FileNotFoundError("could not locate or build mbd executable")


def _smooth_harmonic(xyz: np.ndarray) -> np.ndarray:
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    return 1.5 + 0.8 * z + 1.2 * (x * x - y * y) + 0.6 * x * y * z


class InteropNativeBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_path = _ensure_ffi_library()
        cls.bridge = CatalanNativeBridge(cls.lib_path)
        cls.mbd = _find_mbd_binary()

    def test_01_host_only_import_isolation(self) -> None:
        """Importing catalan_dggs_gpu.interop must NOT import torch, tinygrad, or scipy."""
        code = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(ROOT / 'gpu')!r})",
                "import catalan_dggs_gpu.interop as m",
                "for forbidden in ('torch', 'tinygrad', 'scipy'):",
                "    assert forbidden not in sys.modules, f'{forbidden} was imported!'",
                "print('ISOLATED', len(m.__all__))",
            ]
        )
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("ISOLATED", run.stdout)

    def test_02_ffi_version_empty_batches_and_error_safety(self) -> None:
        """Version check, zero-length arrays, null pointers, and bad arguments fail safely."""
        self.assertEqual(self.bridge.version(), 2)
        self.assertEqual(self.bridge.cell_count(0), 32)
        self.assertEqual(self.bridge.cell_count(2), 482)
        self.assertEqual(self.bridge.cell_count(3), 1922)

        # Empty batches succeed cleanly.
        empty_xyz = np.zeros((0, 3), dtype=np.float64)
        self.assertEqual(self.bridge.points_to_zones(empty_xyz, 2).shape, (0,))
        self.assertEqual(self.bridge.lonlat_to_zones([], [], 2).shape, (0,))
        self.assertEqual(self.bridge.zones_to_centers([], 2).shape, (0, 3))
        self.assertEqual(self.bridge.zone_areas([], 2).shape, (0,))
        lo_k, hi_k = self.bridge.spacetime_encode_batch([], [], 2)
        self.assertEqual(lo_k.shape, (0,))
        self.assertEqual(hi_k.shape, (0,))

        # Direct null-pointer check against raw C symbol returns -1 without crashing.
        null_f64 = ctypes.POINTER(ctypes.c_double)()
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        rc = self.bridge._lib.catalan_a4_points_to_zones(2, 1, null_f64, null_u64, null_u64)
        self.assertEqual(rc, -1)

        # Bad arguments rejected cleanly.
        with self.assertRaises(ValueError):
            self.bridge.points_to_zones(np.array([[0.0, 0.0, 0.0]]), 2)
        with self.assertRaises(ValueError):
            self.bridge.points_to_zones(np.array([[float("nan"), 0.0, 1.0]]), 2)
        with self.assertRaises(ValueError):
            self.bridge.lonlat_to_zones([200.0], [10.0], 2)
        with self.assertRaises(ValueError):
            self.bridge.zone_areas([999_999], 2)
        with self.assertRaises(ValueError):
            self.bridge.points_to_zones(np.array([[1.0, 0.0, 0.0]]), 31)

    def test_03_exact_bit_for_bit_parity_with_mbd_cli(self) -> None:
        """CatalanNativeBridge matches `mbd` CLI bit-for-bit on zone ranks, centers, and areas."""
        test_coords = [
            (-122.4194, 37.7749),
            (0.0, 0.0),
            (139.6917, 35.6895),
            (-73.9857, 40.7484),
            (151.2093, -33.8688),
            (-179.75, 71.29),
            (28.9784, 41.0082),
            (-43.1729, -22.9068),
            (10.0, -89.2),
            (179.8, 0.5),
        ]
        lons = np.array([c[0] for c in test_coords], dtype=np.float64)
        lats = np.array([c[1] for c in test_coords], dtype=np.float64)

        for level in (1, 2, 3):
            ranks_ffi = self.bridge.lonlat_to_zones(lons, lats, level)
            areas_ffi = self.bridge.zone_areas(ranks_ffi, level, units="m2")
            lon_c_ffi, lat_c_ffi = self.bridge.zones_to_lonlat(ranks_ffi, level)
            xyz_c_ffi = self.bridge.zones_to_centers(ranks_ffi, level)

            # Round-trip xyz centers -> points_to_zones recovers identical ranks!
            ranks_from_xyz = self.bridge.points_to_zones(xyz_c_ffi, level)
            np.testing.assert_array_equal(ranks_from_xyz, ranks_ffi)

            # Check subset against `mbd` CLI for exact bit-for-bit parity.
            for idx in (0, 2, 5, 8):
                lon, lat = test_coords[idx]
                z_run = subprocess.run(
                    [str(self.mbd), "zone", "--crs", "OGC:CRS84", f"{lon},{lat}", str(level)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                z_doc = json.loads(z_run.stdout)
                zone_id = z_doc["zoneId"]
                cli_rank = int(zone_id.rsplit(".", 1)[1])
                self.assertEqual(int(ranks_ffi[idx]), cli_rank)

                info_run = subprocess.run(
                    [str(self.mbd), "info", "--crs", "OGC:CRS84", zone_id],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                info_doc = json.loads(info_run.stdout)
                self.assertEqual(float(areas_ffi[idx]), float(info_doc["area_m2"]))
                self.assertEqual(float(lon_c_ffi[idx]), float(info_doc["center"][0]))
                self.assertEqual(float(lat_c_ffi[idx]), float(info_doc["center"][1]))

    def test_04_bulk_10k_lookup_speedup_exceeds_50x_vs_cli(self) -> None:
        """Bulk 10,000-point FFI lookup is dramatically (>50x) faster than `mbd` CLI."""
        rng = np.random.default_rng(20261126)
        n_bulk = 10_000
        pts = rng.normal(size=(n_bulk, 3))
        pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
        level = 4

        # Warm up OnceLock cache.
        _ = self.bridge.points_to_zones(pts[:16], level)

        t0 = time.perf_counter()
        ranks = self.bridge.points_to_zones(pts, level)
        dt_ffi = time.perf_counter() - t0

        self.assertEqual(ranks.shape, (n_bulk,))
        self.assertTrue(np.all(ranks < self.bridge.cell_count(level)))
        pts_per_sec = n_bulk / dt_ffi

        # Time 10 CLI subprocess invocations and extrapolate to 10,000 points.
        n_cli = 10
        lons = rng.uniform(-180.0, 180.0, size=n_cli)
        lats = rng.uniform(-85.0, 85.0, size=n_cli)
        t_cli0 = time.perf_counter()
        for lon, lat in zip(lons, lats):
            subprocess.run(
                [str(self.mbd), "zone", "--crs", "OGC:CRS84", f"{lon:.6f},{lat:.6f}", str(level)],
                capture_output=True,
                check=True,
            )
        dt_cli_per_pt = (time.perf_counter() - t_cli0) / n_cli
        dt_cli_10k_est = dt_cli_per_pt * n_bulk
        speedup = dt_cli_10k_est / dt_ffi

        print(
            f"\n[FFI benchmark] 10,000 pts @ A4 L{level}: {dt_ffi * 1000.0:.2f} ms "
            f"({pts_per_sec:,.0f} pts/s), est CLI 10k: {dt_cli_10k_est:.2f} s, speedup: {speedup:,.1f}x"
        )
        self.assertGreater(speedup, 50.0)

    def test_05_remap_latlon_to_a4_conservation_and_second_order_accuracy(self) -> None:
        """FFI conservative remap preserves mass (<1e-13), DMP, and improves L2 accuracy at 2nd order."""
        n_lon, n_lat = 36, 18
        target_level = 2
        src_centers, src_areas_sr = latlon_grid_geometry(n_lon, n_lat)
        self.assertAlmostEqual(float(src_areas_sr.sum()), 4.0 * math.pi, places=13)

        n_dst = self.bridge.cell_count(target_level)
        dst_ranks = np.arange(n_dst, dtype=np.uint64)
        dst_centers = self.bridge.zones_to_centers(dst_ranks, target_level)
        dst_areas_sr = self.bridge.zone_areas(dst_ranks, target_level, units="sr")
        self.assertAlmostEqual(float(dst_areas_sr.sum()), 4.0 * math.pi, places=12)

        # Constant preservation.
        const_src = np.full((n_lat, n_lon), 2.5, dtype=np.float64)
        const_1 = self.bridge.remap_latlon_to_a4(const_src, target_level, second_order=False)
        const_2 = self.bridge.remap_latlon_to_a4(const_src, target_level, second_order=True)
        np.testing.assert_allclose(const_1, 2.5, atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(const_2, 2.5, atol=1e-13, rtol=0.0)

        # Smooth spherical harmonic field.
        u_src = _smooth_harmonic(src_centers)
        u_exact_dst = _smooth_harmonic(dst_centers)
        u_dst_1 = self.bridge.remap_latlon_to_a4(u_src, target_level, second_order=False)
        u_dst_2 = self.bridge.remap_latlon_to_a4(u_src, target_level, second_order=True)

        mass_src = float(np.sum(src_areas_sr * u_src))
        mass_1 = float(np.sum(dst_areas_sr * u_dst_1))
        mass_2 = float(np.sum(dst_areas_sr * u_dst_2))
        rel_mass_1 = abs(mass_1 - mass_src) / abs(mass_src)
        rel_mass_2 = abs(mass_2 - mass_src) / abs(mass_src)
        self.assertLess(rel_mass_1, 1e-13)
        self.assertLess(rel_mass_2, 1e-13)

        l2_1 = math.sqrt(
            float(np.sum(dst_areas_sr * (u_dst_1 - u_exact_dst) ** 2))
            / float(np.sum(dst_areas_sr * u_exact_dst ** 2))
        )
        l2_2 = math.sqrt(
            float(np.sum(dst_areas_sr * (u_dst_2 - u_exact_dst) ** 2))
            / float(np.sum(dst_areas_sr * u_exact_dst ** 2))
        )
        print(
            f"\n[FFI remap 36x18 -> A4 L2] mass_err_1={rel_mass_1:.2e}, mass_err_2={rel_mass_2:.2e}, "
            f"L2_1st={l2_1:.4e}, L2_2nd={l2_2:.4e}"
        )
        self.assertLess(l2_2, l2_1)

        # Discontinuous field satisfies discrete maximum principle.
        disc_src = np.where(src_centers[..., 2] > 0.2, 5.0, -2.0)
        disc_dst_2 = self.bridge.remap_latlon_to_a4(disc_src, target_level, second_order=True)
        self.assertGreaterEqual(float(disc_dst_2.min()), -2.0 - 1e-13)
        self.assertLessEqual(float(disc_dst_2.max()), 5.0 + 1e-13)

    def test_06_xdggs_catalan_grid_info_adapter(self) -> None:
        """CatalanGridInfo matches xdggs GridInfo conventions and exact spherical areas."""
        info = CatalanGridInfo(level=2, bridge=self.bridge)
        self.assertEqual(info.name, "catalan-a4")
        self.assertEqual(info.aperture, 4)
        self.assertEqual(info.n_cells, 482)

        doc = info.to_dict()
        self.assertEqual(doc["grid_name"], "catalan-a4")
        self.assertEqual(doc["level"], 2)
        self.assertEqual(doc["aperture"], 4)

        restored = CatalanGridInfo.from_dict(doc, bridge=self.bridge)
        self.assertEqual(restored, info)

        all_ids = np.arange(info.n_cells, dtype=np.uint64)
        lons, lats = info.cell_ids_to_lonlat(all_ids)
        roundtrip_ids = info.lonlat_to_cell_ids(lons, lats)
        np.testing.assert_array_equal(roundtrip_ids, all_ids)

        areas_m2 = info.cell_areas(all_ids, units="m2")
        expected_earth_area = 4.0 * math.pi * (WGS84_AUTHALIC_RADIUS_M ** 2)
        self.assertLess(abs(float(areas_m2.sum()) - expected_earth_area) / expected_earth_area, 1e-12)

        with self.assertRaises(ValueError):
            CatalanGridInfo(level=2, name="h3")
        with self.assertRaises(ValueError):
            CatalanGridInfo(level=2, aperture=7)

    def test_07_spacetime_batch_and_duckdb_geoparquet_interop(self) -> None:
        """128-bit SpacetimeKey FFI encoding, big-endian bytes, coalescing, SQL, and RG pruning."""
        level = 3
        ranks = np.array([0, 1, 2, 15, 100, 1921], dtype=np.uint64)
        t_steps = np.array([0, 1, 2, 3, 7, 15], dtype=np.uint64)
        z_layers = np.zeros(len(ranks), dtype=np.uint32)

        # Hyperbolic 2D+1D Hilbert (regime=0, curve=1) & Diffusive 2D+1D Morton (regime=1, curve=0).
        k_lo, k_hi = self.bridge.spacetime_encode_batch(
            ranks, t_steps, level, z_layers=z_layers, regime=0, curve=1, gamma=3, z_onset=0
        )
        # Upper nibble is KEY_VERSION == 1 (bits 127..124 -> bits 63..60 of k_hi).
        self.assertTrue(np.all((k_hi >> np.uint64(60)) == 1))
        self.assertTrue(np.all((k_lo & np.uint64(0x1F)) == level))

        # Big-endian byte serialization preserves exact unsigned 128-bit ordering & round-trips.
        be = DuckDBParquetSpacetimeHelper.keys_to_u128_bytes(k_lo, k_hi)
        self.assertEqual(be.shape, (len(ranks), 16))
        self.assertEqual(be.dtype, np.uint8)
        lo_rt, hi_rt = DuckDBParquetSpacetimeHelper.u128_bytes_to_keys(be)
        np.testing.assert_array_equal(lo_rt, k_lo)
        np.testing.assert_array_equal(hi_rt, k_hi)

        u128_ints = DuckDBParquetSpacetimeHelper.keys_to_u128_ints(k_lo, k_hi)
        byte_strs = [be[i].tobytes() for i in range(len(ranks))]
        self.assertEqual(
            [i for _, i in sorted((v, i) for i, v in enumerate(u128_ints))],
            [i for _, i in sorted((b, i) for i, b in enumerate(byte_strs))],
        )

        # Range coalescing: overlapping, adjacent, and max_gap merging.
        merged_exact = DuckDBParquetSpacetimeHelper.coalesce_u128_ranges(
            [(20, 25), (10, 12), (13, 15), (11, 14)], max_gap=0
        )
        self.assertEqual(merged_exact, [(10, 15), (20, 25)])
        merged_gap = DuckDBParquetSpacetimeHelper.coalesce_u128_ranges(
            [(20, 25), (10, 15)], max_gap=4
        )
        self.assertEqual(merged_gap, [(10, 25)])

        # Coalesce directly from (keys_lo, keys_hi) arrays.
        key_ranges = DuckDBParquetSpacetimeHelper.coalesce_u128_ranges((k_lo, k_hi), max_gap=0)
        self.assertEqual(len(key_ranges), len(set(u128_ints)))

        # Byte-range coalescing.
        br = DuckDBParquetSpacetimeHelper.coalesce_byte_ranges([128, 0, 16, 16, 40], 16, max_gap_bytes=8)
        self.assertEqual(br, [(0, 56, 48), (128, 144, 16)])

        # DuckDB SQL generation in all 3 modes + empty range.
        self.assertEqual(DuckDBParquetSpacetimeHelper.duckdb_range_filter_sql([]), "FALSE")
        sql_uh = DuckDBParquetSpacetimeHelper.duckdb_range_filter_sql(
            key_ranges[:2], column="st_key", mode="uhugeint"
        )
        self.assertIn("BETWEEN", sql_uh)
        self.assertIn("::UHUGEINT", sql_uh)
        sql_blob = DuckDBParquetSpacetimeHelper.duckdb_range_filter_sql(
            key_ranges[:1], column="st_key_bytes", mode="blob"
        )
        self.assertIn("::BLOB", sql_blob)
        sql_split = DuckDBParquetSpacetimeHelper.duckdb_range_filter_sql(
            [(10, (1 << 64) + 5)], column="st_key", mode="split_u64"
        )
        self.assertIn("::UBIGINT", sql_split)

        # Strict injection safety: reject SQL injection in column or non-int/bool/overflow bounds.
        for bad_col in ("st_key; DROP TABLE t", "1col", "a-b", "", 'col" OR 1=1'):
            with self.assertRaises(ValueError):
                DuckDBParquetSpacetimeHelper.duckdb_range_filter_sql([(1, 2)], column=bad_col)
        for bad_ranges in (
            [("1 OR 1=1", 2)],
            [(True, 2)],
            [(-1, 2)],
            [(0, U128_MAX + 1)],
            [(10, 5)],
        ):
            with self.assertRaises(ValueError):
                DuckDBParquetSpacetimeHelper.duckdb_range_filter_sql(bad_ranges)

        # Sorted Parquet row-group pruning on a real batch of 1,922 A4 L3 cells.
        all_l3 = np.arange(self.bridge.cell_count(level), dtype=np.uint64)
        ts_all = np.zeros_like(all_l3)
        all_lo, all_hi = self.bridge.spacetime_encode_batch(all_l3, ts_all, level, regime=0, curve=1)
        all_sorted = sorted(DuckDBParquetSpacetimeHelper.keys_to_u128_ints(all_lo, all_hi))
        rg_size = 64
        rg_stats = [
            (all_sorted[i], all_sorted[min(i + rg_size, len(all_sorted)) - 1])
            for i in range(0, len(all_sorted), rg_size)
        ]
        # Query a narrow spatial-temporal slice covering 20 sorted keys -> prunes > 90% of row groups!
        q_slice = [(all_sorted[200], all_sorted[219])]
        kept_rgs = DuckDBParquetSpacetimeHelper.prune_parquet_row_groups(rg_stats, q_slice)
        self.assertGreaterEqual(len(kept_rgs), 1)
        self.assertLessEqual(len(kept_rgs), 2)
        self.assertLess(len(kept_rgs) / len(rg_stats), 0.1)

        # GeoParquet 2.0 metadata.
        meta = DuckDBParquetSpacetimeHelper.geoparquet_dggs_metadata(
            CatalanGridInfo(level=3, bridge=self.bridge),
            key_column="st_key",
            geometry_column="geometry",
        )
        self.assertEqual(meta["dggs"]["grid_name"], "catalan-a4")
        self.assertEqual(meta["spacetime_index"]["schema"], "catalan-st-v1")
        self.assertEqual(meta["primary_column"], "geometry")

    def test_08_unaligned_views_and_ffi_pointer_safety(self) -> None:
        """Unaligned NumPy views succeed safely via np.require, while raw bad FFI pointers return -2."""
        # Build unaligned float64 view at byte offset +1.
        raw = np.zeros(256, dtype=np.uint8)
        xyz_unaligned = np.ndarray(shape=(3, 3), dtype=np.float64, buffer=raw[1:])
        self.assertFalse(xyz_unaligned.flags.aligned)
        pts = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        xyz_unaligned[:] = pts
        ranks_aligned = self.bridge.points_to_zones(pts, 2)
        ranks_unaligned = self.bridge.points_to_zones(xyz_unaligned, 2)
        np.testing.assert_array_equal(ranks_unaligned, ranks_aligned)

        # Unaligned uint64 ranks view at byte offset +1.
        raw_u64 = np.zeros(128, dtype=np.uint8)
        ranks_u = np.ndarray(shape=(3,), dtype=np.uint64, buffer=raw_u64[1:])
        self.assertFalse(ranks_u.flags.aligned)
        ranks_u[:] = ranks_aligned
        np.testing.assert_array_equal(
            self.bridge.zone_areas(ranks_u, 2),
            self.bridge.zone_areas(ranks_aligned, 2),
        )
        np.testing.assert_array_equal(
            self.bridge.zones_to_centers(ranks_u, 2),
            self.bridge.zones_to_centers(ranks_aligned, 2),
        )

        # Unaligned 2D field view into remap_latlon_to_a4.
        raw_field = np.zeros(1 + 2 * 3 * 8, dtype=np.uint8)
        field_u = np.ndarray(shape=(2, 3), dtype=np.float64, buffer=raw_field[1:])
        self.assertFalse(field_u.flags.aligned)
        field_u[:] = 4.25
        remapped = self.bridge.remap_latlon_to_a4(field_u, 0, second_order=False)
        np.testing.assert_allclose(remapped, 4.25, atol=1e-13, rtol=0.0)

        # Direct ctypes calls: unaligned pointer returns -2 (CATALAN_FFI_ERR_INVALID_ARGUMENT).
        lo_out = np.empty(3, dtype=np.uint64)
        hi_out = np.empty(3, dtype=np.uint64)
        unaligned_f64_p = ctypes.cast(xyz_unaligned.ctypes.data, ctypes.POINTER(ctypes.c_double))
        rc_unaligned = self.bridge._lib.catalan_a4_points_to_zones(
            2,
            3,
            unaligned_f64_p,
            lo_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            hi_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        self.assertEqual(rc_unaligned, -2)

        # Direct ctypes calls: aliased outputs (ranks_lo_out == ranks_hi_out) return -2.
        rc_alias_out = self.bridge._lib.catalan_a4_points_to_zones(
            2,
            3,
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            lo_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            lo_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        self.assertEqual(rc_alias_out, -2)

        # Direct ctypes calls: overlapping input & output buffers return -2.
        shared = np.zeros(64, dtype=np.float64)
        shared[:3] = [1.0, 0.0, 0.0]
        rc_overlap_io = self.bridge._lib.catalan_a4_points_to_zones(
            2,
            1,
            shared.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.cast(shared.ctypes.data + 8, ctypes.POINTER(ctypes.c_uint64)),
            hi_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        self.assertEqual(rc_overlap_io, -2)

        rc_remap_overlap = self.bridge._lib.catalan_remap_latlon_to_a4(
            3,
            2,
            0,
            shared.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.cast(shared.ctypes.data + 16, ctypes.POINTER(ctypes.c_double)),
            0,
        )
        self.assertEqual(rc_remap_overlap, -2)

        # Direct ctypes call: target_level=15 with tiny dst buffer returns -2 cleanly (no OOB UB!).
        tiny_src = np.ones((2, 3), dtype=np.float64)
        tiny_dst = np.empty(1, dtype=np.float64)
        rc_huge_lvl = self.bridge._lib.catalan_remap_latlon_to_a4(
            3,
            2,
            15,
            tiny_src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tiny_dst.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            0,
        )
        self.assertEqual(rc_huge_lvl, -2)

        rc_huge_src = self.bridge._lib.catalan_remap_latlon_to_a4(
            2000,
            2000,
            0,
            tiny_src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tiny_dst.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            0,
        )
        self.assertEqual(rc_huge_src, -2)

    def test_09_sql_outer_parens_contract_validation_and_custom_radius(self) -> None:
        """Multi-range SQL outer parentheses, level/n==0 validation, ABI check, and radius scaling."""
        # Multi-range SQL predicates in all 3 modes MUST be wrapped in outer parentheses.
        multi_ranges = [(10, 20), (40, (1 << 64) + 5)]
        for mode in ("uhugeint", "blob", "split_u64"):
            sql = DuckDBParquetSpacetimeHelper.duckdb_range_filter_sql(
                multi_ranges, column="st_key", mode=mode
            )
            self.assertTrue(sql.startswith("("), f"{mode}: missing leading '(' in {sql}")
            self.assertTrue(sql.endswith(")"), f"{mode}: missing trailing ')' in {sql}")
            self.assertIn(" OR ", sql)
            # Verify the opening '(' only closes at the very last character (true outer grouping).
            depth = 0
            for idx, ch in enumerate(sql):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                if idx < len(sql) - 1:
                    self.assertGreater(depth, 0, f"{mode}: outer parens closed early at {idx}: {sql}")
            self.assertEqual(depth, 0)

        # Level 30 exceeds pentakis A4 u64 capacity -> rejected everywhere (including n==0).
        with self.assertRaises(ValueError):
            self.bridge.cell_count(30)
        with self.assertRaises(ValueError):
            self.bridge.points_to_zones(np.zeros((0, 3), dtype=np.float64), 30)
        with self.assertRaises(ValueError):
            self.bridge.lonlat_to_zones([], [], 30)
        with self.assertRaises(ValueError):
            self.bridge.zones_to_centers([], 30)
        with self.assertRaises(ValueError):
            self.bridge.zones_to_lonlat([], 30)
        with self.assertRaises(ValueError):
            self.bridge.zone_areas([], 30)
        with self.assertRaises(ValueError):
            CatalanGridInfo(level=30)

        # Remap limits & latlon_grid_geometry size limit rejected before allocating.
        with self.assertRaises(ValueError):
            self.bridge.remap_latlon_to_a4(np.ones((2, 3), dtype=np.float64), target_level=9)
        with self.assertRaises(ValueError):
            self.bridge.remap_latlon_to_a4(np.broadcast_to(1.0, (2000, 2000)), target_level=0)
        with self.assertRaises(ValueError):
            latlon_grid_geometry(2000, 2000)

        # n == 0 spacetime calls still validate regime/curve/gamma/z_onset/level strictly.
        with self.assertRaises(ValueError):
            self.bridge.spacetime_encode_batch([], [], level=2, regime=0, z_onset=3)
        with self.assertRaises(ValueError):
            self.bridge.spacetime_encode_batch([], [], level=20, regime=1)
        with self.assertRaises(ValueError):
            self.bridge.spacetime_encode_batch([], [], level=2, regime=9)
        with self.assertRaises(ValueError):
            self.bridge.spacetime_encode_batch([], [], level=2, curve=2)
        with self.assertRaises(ValueError):
            self.bridge.spacetime_encode_batch([], [], level=2, gamma=16)

        # CatalanGridInfo geometry & surface validation + custom radius_m physical area scaling.
        with self.assertRaises(ValueError):
            CatalanGridInfo(level=2, geometry="interpolating")
        with self.assertRaises(ValueError):
            CatalanGridInfo(level=2, surface="unit-sphere")
        self.assertEqual(CatalanGridInfo(level=2, geometry="slice-dice").geometry, "slice-dice")

        unit_info = CatalanGridInfo(level=2, radius_m=1.0, bridge=self.bridge)
        all_ids = np.arange(unit_info.n_cells, dtype=np.uint64)
        unit_areas_m2 = unit_info.cell_areas(all_ids, units="m2")
        unit_areas_sr = unit_info.cell_areas(all_ids, units="sr")
        self.assertLess(abs(float(unit_areas_m2.sum()) - 4.0 * math.pi), 1e-12)
        np.testing.assert_allclose(unit_areas_m2, unit_areas_sr, rtol=1e-14, atol=0.0)

        mars_r = 3_389_500.0
        mars_info = CatalanGridInfo(level=2, radius_m=mars_r, bridge=self.bridge)
        mars_areas_m2 = mars_info.cell_areas(all_ids, units="m2")
        expected_mars_area = 4.0 * math.pi * (mars_r ** 2)
        self.assertLess(
            abs(float(mars_areas_m2.sum()) - expected_mars_area) / expected_mars_area, 1e-12
        )

        # ABI version check inside CatalanNativeBridge.__init__ raises RuntimeError on mismatch.
        class _WrongAbiBridge(CatalanNativeBridge):
            def version(self) -> int:
                return 99

        with self.assertRaises(RuntimeError):
            _WrongAbiBridge(self.lib_path)

    def test_10_conservative_remap_operator_and_hardening_regressions(self) -> None:
        """Host ConservativeRemapOperator JSON loader, 16-byte u128 stats, u64 overflow, bool rejection, and thread-safe singleton."""
        # 1. Valid catalan-cross-dggs-remap-v1 JSON with exact mass-adjointness M_t R == (M_s P)^T.
        #    3 source cells (areas 1, 2, 1) -> 2 target cells (areas 2, 2); overlaps O = [[1, 1, 0], [0, 1, 1]].
        remap_doc = {
            "schema": REMAP_SCHEMA,
            "sourceName": "src-test",
            "targetName": "dst-test",
            "sourceCount": 3,
            "targetCount": 2,
            "overlapCount": 4,
            "sourceIds": ["0", "1", "2"],
            "targetIds": ["10", "20"],
            "sourceAreas": [1.0, 2.0, 1.0],
            "targetAreas": [2.0, 2.0],
            "sourceCenters": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "targetCenters": [[0.7071067811865476, 0.7071067811865476, 0.0], [0.0, 0.7071067811865476, 0.7071067811865476]],
            "areaUnits": "steradians",
            "rOffsets": [0, 2, 4],
            "rIndices": [0, 1, 1, 2],
            "rOverlaps": [1.0, 1.0, 1.0, 1.0],
            "rBalancedOverlaps": [1.0, 1.0, 1.0, 1.0],
            "rWeights": [0.5, 0.5, 0.5, 0.5],
            "pOffsets": [0, 1, 3, 4],
            "pIndices": [0, 0, 1, 1],
            "pWeights": [1.0, 0.5, 0.5, 1.0],
            "maxRowClosureError": 0.0,
            "maxColClosureError": 0.0,
        }
        op = ConservativeRemapOperator.from_document(remap_doc)
        self.assertEqual((op.source_count, op.target_count, op.nnz), (3, 2, 4))
        self.assertEqual(op.target_ids, (10, 20))

        # Also works without optional rBalancedOverlaps (compat with current Rust export).
        doc_no_bal = dict(remap_doc)
        doc_no_bal.pop("rBalancedOverlaps")
        op_no_bal = ConservativeRemapOperator.from_document(doc_no_bal)
        np.testing.assert_allclose(op_no_bal.r_balanced_overlaps, op.r_balanced_overlaps, atol=0.0, rtol=0.0)

        with tempfile.TemporaryDirectory(prefix="catalan-remap-") as tmp:
            jpath = Path(tmp) / "remap.json"
            jpath.write_text(json.dumps(remap_doc), encoding="utf-8")
            op_json = ConservativeRemapOperator.from_json(jpath)
            np.testing.assert_allclose(op_json.r_weights, op.r_weights, atol=0.0, rtol=0.0)

        # Constant preservation, global mass conservation, and exact mass-adjointness (1D & 2D).
        u_src = np.array([3.5, -1.25, 7.0], dtype=np.float64)
        u_dst = np.array([2.25, -4.5], dtype=np.float64)
        r_u = op.remap_first_order(u_src)
        p_v = op.remap_adjoint(u_dst)
        np.testing.assert_allclose(op.remap_first_order(np.full(3, 4.2)), 4.2, atol=1e-15, rtol=0.0)
        np.testing.assert_allclose(op.remap_adjoint(np.full(2, -1.7)), -1.7, atol=1e-15, rtol=0.0)
        self.assertLess(
            abs(float(np.dot(op.target_areas, r_u)) - float(np.dot(op.source_areas, u_src))),
            1e-14,
        )
        self.assertLess(
            abs(float(np.dot(op.target_areas, r_u * u_dst)) - float(np.dot(op.source_areas, u_src * p_v))),
            1e-14,
        )
        u_src_2d = np.column_stack((u_src, 2.0 * u_src - 1.0))
        r_u_2d = op.remap_first_order(u_src_2d)
        self.assertEqual(r_u_2d.shape, (2, 2))
        np.testing.assert_allclose(r_u_2d[:, 0], r_u, atol=1e-15, rtol=0.0)

        # Strict tamper rejection on ConservativeRemapOperator.
        for bad_patch in (
            {"schema": "wrong"},
            {"areaUnits": "m2"},
            {"extraField": 1},
            {"rWeights": [0.6, 0.4, 0.5, 0.5]},
            {"pWeights": [1.0, 0.6, 0.4, 1.0]},
            {"rBalancedOverlaps": [1.5, 0.5, 1.0, 1.0]},
            {"pIndices": [0, 1, 0, 1]},
            {"sourceCenters": [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
        ):
            with self.assertRaises(ValueError):
                ConservativeRemapOperator.from_document({**remap_doc, **bad_patch})
        with self.assertRaises(ValueError):
            op.remap_first_order(np.ones(3, dtype=bool))
        with self.assertRaises(ValueError):
            op.remap_adjoint(np.array([float("nan"), 1.0]))

        # 2. _coerce_u128_endpoint accepts 16-byte big-endian bytes/bytearray/memoryview & uint8(16) ndarray.
        k_lo = np.array([10, 50, 100], dtype=np.uint64)
        k_hi = np.array([1, 1, 2], dtype=np.uint64)
        be = DuckDBParquetSpacetimeHelper.keys_to_u128_bytes(k_lo, k_hi)
        u_ints = DuckDBParquetSpacetimeHelper.keys_to_u128_ints(k_lo, k_hi)
        rg_bytes = [
            (bytes(be[0].tobytes()), bytearray(be[1].tobytes())),
            (memoryview(bytes(be[2].tobytes())), be[2]),
        ]
        kept = DuckDBParquetSpacetimeHelper.prune_parquet_row_groups(
            rg_bytes, [(be[1], be[1])]
        )
        self.assertEqual(kept, [0])
        merged_b = DuckDBParquetSpacetimeHelper.coalesce_u128_ranges(
            [(be[0], be[1]), (bytes(be[2].tobytes()), memoryview(be[2].tobytes()))]
        )
        self.assertEqual(merged_b, [(u_ints[0], u_ints[1]), (u_ints[2], u_ints[2])])
        for bad_ep in (b"\x00" * 15, b"\x00" * 17, np.zeros(16, dtype=np.int64), np.zeros((4, 4), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                DuckDBParquetSpacetimeHelper.coalesce_u128_ranges([(bad_ep, bad_ep)])

        # 3. coalesce_byte_ranges rejects offset + record_bytes > 2^64 - 1.
        u64_max = (1 << 64) - 1
        with self.assertRaises(ValueError):
            DuckDBParquetSpacetimeHelper.coalesce_byte_ranges([u64_max - 8], 16)
        self.assertEqual(
            DuckDBParquetSpacetimeHelper.coalesce_byte_ranges([u64_max - 16], 16),
            [(u64_max - 16, u64_max, 16)],
        )

        # 4. CatalanGridInfo smooth geometry acceptance & bool/non-numeric rejection in from_dict and bridge.
        for geom_name in ("smooth-catalan", "smooth-catalan-v1"):
            gi = CatalanGridInfo(level=2, geometry=geom_name, bridge=self.bridge)
            self.assertEqual(gi.geometry, geom_name)
            self.assertTrue(gi.is_smooth)
            self.assertEqual(CatalanGridInfo.from_dict(gi.to_dict(), bridge=self.bridge), gi)

        for bad_dict in (
            {"level": 2, "radius_m": True},
            {"level": 2, "radius_m": "6371000"},
            {"level": 2, "geometry": 123},
            {"level": 2, "grid_name": None},
        ):
            with self.assertRaises(ValueError):
                CatalanGridInfo.from_dict(bad_dict)

        for bad_xyz in ([[True, False, True]], [["1.0", "0.0", "0.0"]], np.ones((2, 3), dtype=bool)):
            with self.assertRaises(ValueError):
                self.bridge.points_to_zones(bad_xyz, 2)
        with self.assertRaises(ValueError):
            self.bridge.lonlat_to_zones([True], [False], 2)
        with self.assertRaises(ValueError):
            self.bridge.remap_latlon_to_a4(np.ones((2, 3), dtype=bool), 0)

        # 5. Thread-safe _get_default_bridge() returns a single shared instance.
        results: list[CatalanNativeBridge] = []
        barrier = threading.Barrier(4)

        def _worker() -> None:
            barrier.wait()
            results.append(_get_default_bridge())

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(results), 4)
        self.assertTrue(all(r is results[0] for r in results))

    def test_11_extended_ffi_symbols_smooth_st_decode_cached_remapper_and_codec(self) -> None:
        """Exercise the 11 additive ABI v1 FFI symbols when present in the compiled native DLL."""
        required_new = (
            "catalan_smooth_a4_points_to_zones",
            "catalan_smooth_a4_lonlat_to_zones",
            "catalan_smooth_a4_zones_to_centers",
            "catalan_smooth_a4_zone_areas",
            "catalan_st_decode_batch",
            "catalan_remapper_create_latlon_to_a4",
            "catalan_remapper_apply",
            "catalan_remapper_apply_adjoint",
            "catalan_remapper_destroy",
            "catalan_codec_a4_encode",
            "catalan_codec_a4_decode",
        )
        missing = [s for s in required_new if not self.bridge.has_symbol(s)]
        if missing:
            # Verify missing symbols fail cleanly with informative RuntimeError instead of AttributeError.
            with self.assertRaisesRegex(RuntimeError, "not exported"):
                self.bridge.smooth_points_to_zones(np.array([[1.0, 0.0, 0.0]]), 2)
            with self.assertRaisesRegex(RuntimeError, "not exported"):
                self.bridge.spacetime_decode_batch([0], [0])
            with self.assertRaisesRegex(RuntimeError, "not exported"):
                self.bridge.cached_latlon_remapper(6, 4, 1)
            with self.assertRaisesRegex(RuntimeError, "not exported"):
                self.bridge.encode_rust_wavelet_shard(np.ones(self.bridge.cell_count(1)), 0, 1)
            self.skipTest(f"native DLL not yet rebuilt with Wave 2A symbols: {missing}")

        # 1. Smooth-Catalan A4 bulk lookups, centers, and exact 4*pi areas.
        lvl = 2
        n_cells = self.bridge.cell_count(lvl)
        all_ranks = np.arange(n_cells, dtype=np.uint64)
        centers = self.bridge.smooth_zones_to_centers(all_ranks, lvl)
        self.assertEqual(centers.shape, (n_cells, 3))
        np.testing.assert_allclose(np.linalg.norm(centers, axis=1), 1.0, atol=1e-12, rtol=0.0)
        roundtrip_ranks = self.bridge.smooth_points_to_zones(centers, lvl)
        np.testing.assert_array_equal(roundtrip_ranks, all_ranks)
        areas_sr = self.bridge.smooth_zone_areas(all_ranks, lvl, units="sr")
        self.assertLess(abs(float(np.sum(areas_sr)) - 4.0 * math.pi), 1e-11)

        smooth_info = CatalanGridInfo(level=lvl, geometry="smooth-catalan-v1", bridge=self.bridge)
        lons_s, lats_s = smooth_info.cell_ids_to_lonlat(all_ranks[:16])
        rt_ll = smooth_info.lonlat_to_cell_ids(lons_s, lats_s)
        np.testing.assert_array_equal(rt_ll, all_ranks[:16])

        # 2. Spacetime batch decode exact round-trip of spacetime_encode_batch.
        ranks_st = np.array([0, 5, 42, 481], dtype=np.uint64)
        t_st = np.array([0, 1, 9, 123], dtype=np.uint64)
        z_st = np.array([0, 0, 0, 0], dtype=np.uint32)
        k_lo, k_hi = self.bridge.spacetime_encode_batch(
            ranks_st, t_st, lvl, z_layers=z_st, regime=0, curve=1, gamma=2
        )
        decoded = self.bridge.spacetime_decode_batch(k_lo, k_hi)
        self.assertIsInstance(decoded, DecodedSpacetimeKeys)
        np.testing.assert_array_equal(decoded.levels, np.full(4, lvl, dtype=np.uint8))
        np.testing.assert_array_equal(decoded.ranks_lo, ranks_st)
        np.testing.assert_array_equal(decoded.ranks_hi, np.zeros(4, dtype=np.uint64))
        np.testing.assert_array_equal(decoded.t_steps, t_st)
        np.testing.assert_array_equal(decoded.z_layers, z_st)

        # 3. CachedLatLonRemapper context manager: exact parity with remap_latlon_to_a4 + mass-adjointness.
        n_lon, n_lat = 24, 12
        src_c, src_a = latlon_grid_geometry(n_lon, n_lat)
        dst_a = self.bridge.zone_areas(np.arange(self.bridge.cell_count(1), dtype=np.uint64), 1, units="sr")
        u_src = _smooth_harmonic(src_c)
        with self.bridge.cached_latlon_remapper(n_lon, n_lat, 1) as remapper:
            self.assertIsInstance(remapper, CachedLatLonRemapper)
            y1 = remapper.apply(u_src, second_order=False)
            y2 = remapper.apply(u_src, second_order=True)
            ref1 = self.bridge.remap_latlon_to_a4(u_src, 1, second_order=False)
            ref2 = self.bridge.remap_latlon_to_a4(u_src, 1, second_order=True)
            np.testing.assert_allclose(y1, ref1, atol=1e-14, rtol=1e-14)
            np.testing.assert_allclose(y2, ref2, atol=1e-14, rtol=1e-14)

            v_dst = np.linspace(-1.0, 2.5, self.bridge.cell_count(1), dtype=np.float64)
            adj = remapper.apply_adjoint(v_dst)
            self.assertEqual(adj.shape, (n_lat, n_lon))
            lhs = float(np.sum(dst_a * y1 * v_dst))
            rhs = float(np.sum(src_a * u_src * adj))
            self.assertLess(abs(lhs - rhs), 1e-13 * max(abs(lhs), 1.0))
        self.assertTrue(remapper.closed)
        remapper.close()  # idempotent
        with self.assertRaises(ValueError):
            remapper.apply(u_src)

        # 4. Rust wavelet shard encode/decode round-trip (CATWSHD1, hard L_inf <= abs_tol, mass conservation).
        c2 = self.bridge.zones_to_centers(np.arange(self.bridge.cell_count(2), dtype=np.uint64), 2)
        a2 = self.bridge.zone_areas(np.arange(self.bridge.cell_count(2), dtype=np.uint64), 2, units="sr")
        u_f = _smooth_harmonic(c2)
        shard = self.bridge.encode_rust_wavelet_shard(u_f, 0, 2, abs_tol=1e-3, block_size=64)
        self.assertEqual(shard[:8], b"CATWSHD1")
        u_dec = self.bridge.decode_rust_wavelet_shard(shard, 0, 2)
        self.assertLessEqual(float(np.max(np.abs(u_dec - u_f))), 1e-3)
        self.assertLess(abs(float(np.dot(a2, u_dec)) - float(np.dot(a2, u_f))), 1e-13)


if __name__ == "__main__":
    unittest.main(verbosity=2)
