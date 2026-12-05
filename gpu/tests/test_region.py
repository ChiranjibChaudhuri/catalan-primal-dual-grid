"""Region covering through the C ABI bridge, compared with the `mbd` CLI."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))

from catalan_dggs_gpu.interop import CatalanNativeBridge, find_native_ffi_library

SQUARE = [[10.0, 0.0], [30.0, 0.0], [30.0, 20.0], [10.0, 20.0], [10.0, 0.0]]
HOLE = [[15.0, 5.0], [15.0, 10.0], [20.0, 10.0], [15.0, 5.0]]
LINE = [[0.0, 0.0], [20.0, 10.0], [25.0, 40.0]]


def _find_mbd() -> Path:
    names = ("mbd.exe", "mbd") if os.name == "nt" else ("mbd", "mbd.exe")
    for directory in ("target/release", "target/debug"):
        for name in names:
            path = ROOT / directory / name
            if path.is_file():
                return path
    raise unittest.SkipTest("mbd binary not found; run `cargo build --release --bin mbd`")


def _bridge() -> CatalanNativeBridge:
    try:
        find_native_ffi_library()
    except FileNotFoundError as exc:  # pragma: no cover - depends on the build
        raise unittest.SkipTest(str(exc))
    bridge = CatalanNativeBridge()
    if not bridge.has_symbol("catalan_a4_cover_polygon"):
        raise unittest.SkipTest("library predates the region covering exports")
    return bridge


def _cli_ranks(args: list[str], geojson: dict | None = None) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        argv = [str(_find_mbd())]
        if geojson is not None:
            path = Path(tmp) / "input.json"
            path.write_text(json.dumps(geojson), encoding="utf-8")
            argv += [args[0], str(path), *args[1:]]
        else:
            argv += args
        out = subprocess.run(argv, capture_output=True, text=True, check=True)
    ids = json.loads(out.stdout)
    return np.array([int(i.rsplit(".", 1)[1]) for i in ids], dtype=np.uint64)


class RegionBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = _bridge()

    def test_polygon_center_matches_cli(self) -> None:
        got = self.bridge.cover_polygon(np.array(SQUARE), 4)
        want = _cli_ranks(["cover", "4"], {"type": "Polygon", "coordinates": [SQUARE]})
        self.assertGreater(len(want), 10)
        np.testing.assert_array_equal(got, want)

    def test_polygon_with_hole_lonlat_right_hand_matches_cli(self) -> None:
        got = self.bridge.cover_polygon(
            SQUARE,
            3,
            holes=[HOLE],
            mode="intersects",
            edges="lonlat",
            orientation="right-hand",
        )
        want = _cli_ranks(
            ["cover", "3", "--mode", "intersects", "--edges", "lonlat", "--orientation", "right-hand"],
            {"type": "Polygon", "coordinates": [SQUARE, HOLE]},
        )
        np.testing.assert_array_equal(got, want)
        lo, hi = self.bridge.cover_polygon(
            SQUARE, 3, holes=[HOLE], mode="intersects", edges="lonlat",
            orientation="right-hand", return_hi=True,
        )
        np.testing.assert_array_equal(lo, want)
        self.assertFalse(np.any(hi))

    def test_trace_matches_cli(self) -> None:
        got = self.bridge.trace_path(np.array(LINE), 5, edges="lonlat")
        want = _cli_ranks(
            ["trace", "5", "--edges", "lonlat"],
            {"type": "LineString", "coordinates": LINE},
        )
        self.assertGreater(len(want), 20)
        np.testing.assert_array_equal(got, want)

    def test_cap_within_matches_cli(self) -> None:
        got = self.bridge.cover_cap(10.0, 45.0, 900_000.0, 4, mode="within")
        want = _cli_ranks(
            ["buffer", "10,45", "900000", "4", "--crs", "OGC:CRS84", "--mode", "within"]
        )
        self.assertGreater(len(want), 5)
        np.testing.assert_array_equal(got, want)

    def test_smooth_polygon_matches_cli(self) -> None:
        got = self.bridge.cover_polygon(SQUARE, 3, mode="within", smooth=True)
        want = _cli_ranks(
            ["cover", "3", "--mode", "within", "--hex-geometry", "smooth-catalan"],
            {"type": "Polygon", "coordinates": [SQUARE]},
        )
        np.testing.assert_array_equal(got, want)
        plain = self.bridge.cover_polygon(SQUARE, 3, mode="within")
        self.assertGreater(len(plain), 0)

    def test_python_argument_errors(self) -> None:
        with self.assertRaises(ValueError):
            self.bridge.cover_polygon(SQUARE, 3, mode="nearby")
        with self.assertRaises(ValueError):
            self.bridge.cover_polygon(SQUARE, 3, edges="rhumb")
        with self.assertRaises(ValueError):
            self.bridge.cover_polygon(SQUARE, 3, orientation="left")
        with self.assertRaises(ValueError):
            self.bridge.cover_polygon(SQUARE, 30)
        with self.assertRaises(ValueError):
            self.bridge.cover_polygon(np.zeros((4, 3)), 3)
        with self.assertRaises(ValueError):  # fewer than three distinct vertices
            self.bridge.cover_polygon([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]], 3)
        with self.assertRaises(ValueError):
            self.bridge.trace_path(np.zeros((0, 2)), 3)
        with self.assertRaises(ValueError):
            self.bridge.cover_cap(0.0, 0.0, -1.0, 3)
        with self.assertRaises(ValueError):
            self.bridge.cover_cap(0.0, 95.0, 1.0, 3)

    def test_c_abi_status_codes(self) -> None:
        fn = self.bridge._require_symbol("catalan_a4_cover_cap")
        u64p = ctypes.POINTER(ctypes.c_uint64)
        size = ctypes.c_size_t(0)
        # Bad enumerations and geometry.
        self.assertEqual(fn(3, 0, 0.0, 0.0, 1e5, 9, u64p(), u64p(), 0, ctypes.byref(size)), -2)
        self.assertEqual(fn(3, 5, 0.0, 0.0, 1e5, 0, u64p(), u64p(), 0, ctypes.byref(size)), -2)
        # A null length pointer.
        self.assertEqual(fn(3, 0, 0.0, 0.0, 1e5, 0, u64p(), u64p(), 0, None), -1)
        # Size query, then a short buffer: only the length is written.
        self.assertEqual(fn(3, 0, 0.0, 0.0, 5e5, 1, u64p(), u64p(), 0, ctypes.byref(size)), -5)
        n = size.value
        self.assertGreater(n, 1)
        lo = np.full(n, 99, dtype=np.uint64)
        hi = np.full(n, 99, dtype=np.uint64)
        rc = fn(3, 0, 0.0, 0.0, 5e5, 1, lo.ctypes.data_as(u64p), hi.ctypes.data_as(u64p), n - 1,
                ctypes.byref(size))
        self.assertEqual(rc, -5)
        self.assertEqual(size.value, n)
        self.assertTrue(np.all(lo == 99) and np.all(hi == 99))
        rc = fn(3, 0, 0.0, 0.0, 5e5, 1, lo.ctypes.data_as(u64p), hi.ctypes.data_as(u64p), n,
                ctypes.byref(size))
        self.assertEqual(rc, 0)
        np.testing.assert_array_equal(lo, self.bridge.cover_cap(0.0, 0.0, 5e5, 3, mode="intersects"))
        # Bad enumeration and null ring sizes on the polygon export.
        poly = self.bridge._require_symbol("catalan_a4_cover_polygon")
        sizes = (ctypes.c_size_t * 1)(4)
        lon = (ctypes.c_double * 4)(0.0, 10.0, 10.0, 0.0)
        lat = (ctypes.c_double * 4)(0.0, 0.0, 10.0, 10.0)
        self.assertEqual(
            poly(3, 0, 1, sizes, lon, lat, 0, 7, 0, u64p(), u64p(), 0, ctypes.byref(size)), -2
        )
        self.assertEqual(
            poly(3, 0, 1, None, lon, lat, 0, 0, 0, u64p(), u64p(), 0, ctypes.byref(size)), -1
        )
        trace = self.bridge._require_symbol("catalan_a4_trace_path")
        self.assertEqual(trace(3, 0, 4, lon, None, 0, u64p(), u64p(), 0, ctypes.byref(size)), -1)
        self.assertEqual(trace(3, 0, 4, lon, lat, 3, u64p(), u64p(), 0, ctypes.byref(size)), -2)


if __name__ == "__main__":
    unittest.main()
