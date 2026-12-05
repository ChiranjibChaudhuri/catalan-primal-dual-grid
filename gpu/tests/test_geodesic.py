"""WGS84 geodesic bridge methods against the geographiclib reference fixture."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))

from catalan_dggs_gpu.interop import CatalanNativeBridge, find_native_ffi_library

FIXTURE = ROOT / "tests" / "fixtures" / "geodesic-wgs84-vectors.json"
A = 6378137.0
F = 1.0 / 298.257223563
E2 = F * (2.0 - F)


def _bridge_or_skip() -> CatalanNativeBridge:
    try:
        bridge = CatalanNativeBridge(find_native_ffi_library())
    except FileNotFoundError as exc:  # pragma: no cover - depends on the build
        raise unittest.SkipTest(str(exc))
    if not bridge.has_symbol("catalan_wgs84_inverse_batch"):  # pragma: no cover
        raise unittest.SkipTest("library predates the WGS84 geodesic exports")
    return bridge


def _angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.mod(a - b, 360.0)
    return np.minimum(d, 360.0 - d)


def _local_offset_m(lat_a, lon_a, lat_b, lon_b) -> np.ndarray:
    """Separation of nearby points from the local metric of the ellipsoid."""
    phi = np.radians(0.5 * (lat_a + lat_b))
    w = np.sqrt(1.0 - E2 * np.sin(phi) ** 2)
    meridional = A * (1.0 - E2) / w**3
    prime_vertical = A / w
    return np.hypot(
        meridional * np.radians(lat_a - lat_b),
        prime_vertical * np.cos(phi) * np.radians(_angle_diff(lon_a, lon_b)),
    )


def _separation_deg(lat1, lon1, lat2, lon2) -> np.ndarray:
    def v(lat, lon):
        p, l = np.radians(lat), np.radians(lon)
        return np.stack([np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p)], axis=-1)

    a, b = v(lat1, lon1), v(lat2, lon2)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


class Wgs84GeodesicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = _bridge_or_skip()
        data = json.loads(FIXTURE.read_text(encoding="utf-8"))
        assert float(data["a"]) == A and float(data["f"]) == F
        # Numbers are decimal strings; float() recovers the exact doubles.
        inv = np.array([[float(x) for x in row[1:]] for row in data["inverse"]])
        cls.lat1, cls.lon1, cls.lat2, cls.lon2, cls.s12, cls.azi1, cls.azi2 = inv.T
        cls.direct_rows = np.array([[float(x) for x in row] for row in data["direct"]])

    def test_inverse_matches_the_reference(self) -> None:
        s12, azi1, azi2 = self.bridge.wgs84_inverse(self.lat1, self.lon1, self.lat2, self.lon2)
        self.assertEqual(s12.shape, self.s12.shape)
        self.assertLessEqual(float(np.max(np.abs(s12 - self.s12))), 1e-7)
        self.assertTrue(np.all((azi1 > -180.0) & (azi1 <= 180.0)))
        sep = _separation_deg(self.lat1, self.lon1, self.lat2, self.lon2)
        ill = (sep <= 1e-6) | (sep >= 180.0 - 1e-6)
        err = np.maximum(_angle_diff(azi1, self.azi1), _angle_diff(azi2, self.azi2))
        # 1e-9 deg, or for lines under ~100 m (below double resolution) at
        # most 1e-8 m of sideways displacement at point 2; see tests/geodesic.rs.
        ok = (err <= 1e-9) | (np.radians(err) * self.s12 <= 1e-8)
        bad = np.flatnonzero(~ill & ~ok)
        self.assertEqual(bad.size, 0, f"azimuth mismatches at {bad[:10]}")
        # Ill-conditioned pairs: direct from the returned azimuth lands on point 2.
        lat2, lon2, _ = self.bridge.wgs84_direct(self.lat1[ill], self.lon1[ill], azi1[ill], s12[ill])
        miss = _local_offset_m(lat2, lon2, self.lat2[ill], self.lon2[ill])
        self.assertLessEqual(float(np.max(miss)), 1e-7)

    def test_direct_matches_the_reference(self) -> None:
        lat1, lon1, azi1, s12, lat2, lon2, azi2 = self.direct_rows.T
        out_lat, out_lon, out_azi = self.bridge.wgs84_direct(lat1, lon1, azi1, s12)
        self.assertLessEqual(float(np.max(_local_offset_m(out_lat, out_lon, lat2, lon2))), 1e-7)
        self.assertLessEqual(float(np.max(_angle_diff(out_azi, azi2))), 1e-9)
        # Every inverse record: direct from the reference azimuth reaches point 2.
        out_lat, out_lon, _ = self.bridge.wgs84_direct(self.lat1, self.lon1, self.azi1, self.s12)
        miss = _local_offset_m(out_lat, out_lon, self.lat2, self.lon2)
        self.assertLessEqual(float(np.max(miss)), 1e-7)

    def test_scalars_and_broadcasting(self) -> None:
        s, a1, a2 = self.bridge.wgs84_inverse(51.5, -0.1, -33.9, 18.4)
        self.assertEqual(s.shape, ())
        self.assertAlmostEqual(float(s), 9631973.173935277, delta=1e-6)
        lat2 = np.array([[10.0, 20.0, 30.0], [-10.0, -20.0, -30.0]])
        s, a1, a2 = self.bridge.wgs84_inverse(0.0, [0.0, 5.0, 10.0], lat2, 40.0)
        self.assertEqual(s.shape, (2, 3))
        for i in range(2):
            for j in range(3):
                one = self.bridge.wgs84_inverse(0.0, [0.0, 5.0, 10.0][j], lat2[i, j], 40.0)
                self.assertEqual(float(s[i, j]), float(one[0]))
                self.assertEqual(float(a1[i, j]), float(one[1]))
        lat, lon, azi = self.bridge.wgs84_direct(0.0, 0.0, [0.0, 90.0], 0.0)
        np.testing.assert_array_equal(lat, [0.0, 0.0])
        np.testing.assert_array_equal(azi, [0.0, 90.0])
        empty = self.bridge.wgs84_inverse([], [], [], [])
        self.assertTrue(all(x.shape == (0,) for x in empty))

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.bridge.wgs84_inverse(91.0, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            self.bridge.wgs84_inverse([0.0, math.nan], 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            self.bridge.wgs84_direct(0.0, 0.0, 0.0, math.inf)
        with self.assertRaises(ValueError):
            self.bridge.wgs84_inverse([0.0, 1.0], [0.0, 1.0, 2.0], 0.0, 0.0)
        with self.assertRaises(ValueError):
            self.bridge.wgs84_inverse("a", 0.0, 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
