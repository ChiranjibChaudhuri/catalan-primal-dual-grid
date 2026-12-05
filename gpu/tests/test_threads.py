"""Thread count of the parallel bulk queries through the C ABI bridge.

Oracle: the same batch run with one thread. Results must be bit-identical
whatever the thread count, for every bulk method and both root maps.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))

from catalan_dggs_gpu.interop import CatalanNativeBridge, find_native_ffi_library


def _bridge_or_skip() -> CatalanNativeBridge:
    try:
        bridge = CatalanNativeBridge(find_native_ffi_library())
    except FileNotFoundError as exc:  # pragma: no cover - depends on the build
        raise unittest.SkipTest(str(exc))
    if not bridge.has_symbol("catalan_set_num_threads"):
        raise unittest.SkipTest("library predates the thread-count exports")
    return bridge


def _batch(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1.0, 1.0, n)
    t = rng.uniform(0.0, 2.0 * np.pi, n)
    r = np.sqrt(1.0 - z * z)
    xyz = np.stack([r * np.cos(t), r * np.sin(t), z], axis=1)
    xyz[:3] = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [2.0, 0.0, 0.0]]
    lon = rng.uniform(-180.0, 180.0, n)
    lat = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    return xyz, lon, lat


class ThreadCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = _bridge_or_skip()

    def tearDown(self) -> None:
        self.bridge.set_num_threads(None)

    def _run_all(self, level: int) -> dict[str, bytes]:
        b = self.bridge
        xyz, lon, lat = _batch(20_000, 7)
        out: dict[str, bytes] = {}
        for name, lookup, lonlat, centers, areas in [
            ("sd", b.points_to_zones, b.lonlat_to_zones, b.zones_to_centers, b.zone_areas),
            (
                "sc",
                b.smooth_points_to_zones,
                b.smooth_lonlat_to_zones,
                b.smooth_zones_to_centers,
                b.smooth_zone_areas,
            ),
        ]:
            ranks = lookup(xyz, level)
            out[f"{name} points"] = ranks.tobytes()
            out[f"{name} lonlat"] = lonlat(lon, lat, level).tobytes()
            out[f"{name} centers"] = centers(ranks, level).tobytes()
            out[f"{name} areas"] = areas(ranks, level).tobytes()
        lons, lats = b.zones_to_lonlat(b.points_to_zones(xyz, level), level)
        out["sd zones_to_lonlat"] = lons.tobytes() + lats.tobytes()
        return out

    def test_set_and_get_round_trip(self) -> None:
        b = self.bridge
        for n in (1, 3, 8):
            b.set_num_threads(n)
            self.assertEqual(b.num_threads(), n)
        b.set_num_threads(None)
        automatic = b.num_threads()
        self.assertGreaterEqual(automatic, 1)
        b.set_num_threads(5)
        b.set_num_threads(0)
        self.assertEqual(b.num_threads(), automatic)

    def test_invalid_counts_are_rejected(self) -> None:
        b = self.bridge
        b.set_num_threads(4)
        with self.assertRaises(ValueError):
            b.set_num_threads(-1)
        with self.assertRaises(TypeError):
            b.set_num_threads(2.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            b.set_num_threads(True)  # type: ignore[arg-type]
        self.assertEqual(b.num_threads(), 4)

    def test_results_do_not_depend_on_thread_count(self) -> None:
        for level in (3, 8):
            self.bridge.set_num_threads(1)
            serial = self._run_all(level)
            for n in (2, 3, 8):
                self.bridge.set_num_threads(n)
                self.assertEqual(self._run_all(level), serial, f"level {level}, {n} threads")
            self.bridge.set_num_threads(None)
            self.assertEqual(self._run_all(level), serial, f"level {level}, automatic")

    def test_errors_do_not_depend_on_thread_count(self) -> None:
        b = self.bridge
        xyz, lon, lat = _batch(10_000, 11)
        xyz[9000] = [np.nan, 0.0, 0.0]
        bad_ranks = b.points_to_zones(xyz[:5000], 5)
        bad_ranks[4000] = 30 * 4**5 + 2
        for n in (1, 3, 8):
            b.set_num_threads(n)
            with self.assertRaises(ValueError):
                b.points_to_zones(xyz, 5)
            with self.assertRaises(ValueError):
                b.zones_to_centers(bad_ranks, 5)
            with self.assertRaises(ValueError):
                b.smooth_zone_areas(bad_ranks, 5)


if __name__ == "__main__":
    unittest.main()
