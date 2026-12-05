"""Documents exported by the running Rust code, loaded by the Python validators.

The `mbd` commands (`remap-weights`, `dec-complex`, `amr-mesh`, `swath`) and the
C ABI document exports (through `CatalanNativeBridge`) produce JSON that the
validators in this package must accept under their default strict checks.
"""
from __future__ import annotations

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

from catalan_dggs_gpu.amr import AmrFiniteVolumeTopology  # noqa: E402
from catalan_dggs_gpu.dec import DecComplex  # noqa: E402
from catalan_dggs_gpu.interop import (  # noqa: E402
    CachedLatLonRemapper,
    CatalanNativeBridge,
    ConservativeRemapOperator,
    find_native_ffi_library,
)


def _mbd_or_skip() -> Path:
    names = ("mbd.exe", "mbd") if os.name == "nt" else ("mbd", "mbd.exe")
    for profile in ("release", "debug"):
        for name in names:
            path = ROOT / "target" / profile / name
            if path.is_file():
                return path
    raise unittest.SkipTest("mbd is not built; run cargo build --release --bin mbd")


def _mbd_json(*args: str) -> dict | list:
    out = subprocess.run(
        [str(_mbd_or_skip()), *args], capture_output=True, check=False
    )
    if out.returncode != 0:
        raise AssertionError(f"mbd {' '.join(args)} failed: {out.stderr.decode()}")
    return json.loads(out.stdout)


class RemapWeightsDocumentTests(unittest.TestCase):
    def test_cli_weights_load_and_match_cli_remap(self) -> None:
        for latitude in ("geodetic", "authalic"):
            with self.subTest(latitude=latitude):
                doc = _mbd_json(
                    "remap-weights", "2", "--nlon", "24", "--nlat", "12", "--latitude", latitude
                )
                self.assertEqual(doc["schema"], "catalan-cross-dggs-remap-v1")
                op = ConservativeRemapOperator.from_document(doc)
                self.assertEqual((op.source_count, op.target_count), (288, 30 * 16 + 2))
                # The loaded operator gives the CLI's own first-order remap.
                field = np.random.default_rng(3).normal(size=op.source_count)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "field.json"
                    path.write_text(json.dumps(field.tolist()), encoding="utf-8")
                    cli = np.asarray(
                        _mbd_json(
                            "remap-latlon", str(path), "2", "--nlon", "24", "--nlat", "12",
                            "--latitude", latitude,
                        )
                    )
                np.testing.assert_allclose(op.remap_first_order(field), cli, rtol=0.0, atol=1e-12)


def _bridge_or_skip() -> CatalanNativeBridge:
    try:
        bridge = CatalanNativeBridge(find_native_ffi_library())
    except FileNotFoundError as exc:  # pragma: no cover - depends on the build
        raise unittest.SkipTest(str(exc))
    if not bridge.has_symbol("catalan_dec_complex_json"):
        raise unittest.SkipTest("native library predates the document exports; rebuild it")
    return bridge


class DecDocumentTests(unittest.TestCase):
    """DEC documents from the C ABI and from `mbd` pass strict `DecComplex` validation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = _bridge_or_skip()

    def test_bridge_and_cli_documents_load_and_give_the_same_laplacian(self) -> None:
        for geometry, level in (("slice-dice", 2), ("smooth-catalan", 2), ("slice-dice", 3)):
            with self.subTest(geometry=geometry, level=level):
                from_bridge = self.bridge.dec_complex_document(level, geometry=geometry)
                from_cli = _mbd_json("--hex-geometry", geometry, "dec-complex", str(level))
                self.assertEqual(from_bridge["schema"], "catalan-dec-complex-v1")
                # Strict validation (the default) recomputes the TRiSK weights
                # and checks outward face orientation.
                a = DecComplex.from_document(from_bridge)
                b = DecComplex.from_document(from_cli)
                self.assertEqual(a.vertex_count, 30 * 4**level + 2)
                self.assertEqual(from_bridge, from_cli)
                phi = np.random.default_rng(level).normal(size=a.vertex_count)
                lap_a, lap_b = a.hodge_laplacian_0(phi), b.hodge_laplacian_0(phi)
                np.testing.assert_array_equal(lap_a, lap_b)
                # The Laplacian annihilates constants and is star0-symmetric.
                np.testing.assert_allclose(a.hodge_laplacian_0(np.ones(a.vertex_count)), 0.0, atol=1e-9)
                psi = np.random.default_rng(level + 10).normal(size=a.vertex_count)
                lhs = float(np.dot(a.star0 * lap_a, psi))
                rhs = float(np.dot(phi, a.star0 * a.hodge_laplacian_0(psi)))
                self.assertAlmostEqual(lhs, rhs, delta=1e-9 * max(1.0, abs(lhs)))

    def test_bad_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.bridge.dec_complex_document(7)
        with self.assertRaises(ValueError):
            self.bridge.dec_complex_document(1, geometry="interpolating")
        # The C ABI refuses levels above its site budget on its own.
        with self.assertRaises(ValueError):
            self.bridge._json_document("catalan_dec_complex_json", 0, 7)
        with self.assertRaises(ValueError):
            self.bridge._json_document("catalan_dec_complex_json", 2, 1)


class AmrDocumentTests(unittest.TestCase):
    """AMR documents from the C ABI and from `mbd` pass strict `AmrFiniteVolumeTopology` validation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = _bridge_or_skip()

    def test_bridge_and_cli_documents_load(self) -> None:
        cases = (
            ("slice-dice", 1, 3, [(45.0, 10.0, 800_000.0)], "45,10,800000"),
            ("smooth-catalan", 0, 3, [(45.0, 10.0, 800_000.0, 2), (-30.0, 100.0, 300_000.0)],
             "45,10,800000,2;-30,100,300000"),
            ("slice-dice", 2, 2, [], None),
        )
        for geometry, coarse, fine, caps, cap_text in cases:
            with self.subTest(geometry=geometry, caps=caps):
                from_bridge = self.bridge.amr_mesh_document(coarse, fine, caps, geometry=geometry)
                args = ["--hex-geometry", geometry, "amr-mesh", "--coarse-level", str(coarse),
                        "--level", str(fine)]
                if cap_text is not None:
                    args += ["--cap", cap_text]
                from_cli = _mbd_json(*args)
                self.assertEqual(from_bridge["schema"], "catalan-amr-finite-volume-v1")
                self.assertEqual(from_bridge, from_cli)
                # Strict validation recomputes areas and face lengths from the sites.
                topo = AmrFiniteVolumeTopology.from_document(from_bridge)
                levels = set(from_bridge["cellLevels"])
                self.assertEqual(min(levels), coarse)
                self.assertEqual(max(levels), fine if caps else coarse)
                u = np.random.default_rng(1).normal(size=topo.cell_count)
                lap = topo.laplacian(u)
                # The finite-volume Laplacian conserves the area integral.
                self.assertAlmostEqual(float(np.dot(topo.areas, lap)), 0.0, delta=1e-9)

    def test_bad_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.bridge.amr_mesh_document(3, 1)
        with self.assertRaises(ValueError):
            self.bridge.amr_mesh_document(1, 3, [(45.0, 10.0, 1000.0, 4)])
        with self.assertRaises(ValueError):
            self.bridge.amr_mesh_document(1, 3, [(45.0, 10.0)])
        with self.assertRaises(ValueError):
            self.bridge.amr_mesh_document(1, 3, [(45.0, 10.0, float("nan"))])
        with self.assertRaises(ValueError):
            self.bridge.amr_mesh_document(1, 3, [(45.0, 10.0, -1.0)])


class SwathDocumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = _bridge_or_skip()

    def test_bridge_matches_cli(self) -> None:
        for inc, curve in ((90.0, "hilbert"), (53.0, "morton")):
            with self.subTest(inclination=inc, curve=curve):
                doc = self.bridge.swath_cover_document(
                    semi_major_axis_m=7_078_000.0, inclination_deg=inc, half_swath_deg=30.0,
                    raan_deg=30.0, mean_anomaly_deg=10.0, t_start_s=2000.0, t_end_s=4000.0,
                    level=4, curve=curve,
                )
                cli = _mbd_json(
                    "swath", "4", "--sma-km", "7078", "--inc-deg", str(inc), "--half-swath-deg", "30",
                    "--raan-deg", "30", "--ma-deg", "10", "--t0", "2000", "--t1", "4000",
                    "--curve", curve,
                )
                self.assertEqual(doc, cli)
                self.assertEqual(doc["schema"], "catalan-swath-cover-v1")
                self.assertGreater(doc["count"], 0)
                self.assertEqual(doc["count"], len(doc["intervals"]))
                for start, end in doc["intervals"]:
                    self.assertTrue(start.startswith("0x") and len(start) == 34)
                    self.assertLessEqual(int(start, 16), int(end, 16))

    def test_invalid_elements_raise(self) -> None:
        base = dict(semi_major_axis_m=7_078_000.0, inclination_deg=98.0, half_swath_deg=30.0,
                    t_end_s=600.0, level=4)
        for change in ({"semi_major_axis_m": 6_000_000.0}, {"eccentricity": 1.2},
                       {"half_swath_deg": 95.0}, {"t_start_s": 700.0}, {"curve": "peano"},
                       {"gamma": 40}, {"semi_major_axis_m": float("inf")}):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    self.bridge.swath_cover_document(**{**base, **change})


class GeodeticRemapperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = _bridge_or_skip()

    def test_geodetic_handle_matches_cli_and_differs_from_authalic(self) -> None:
        field = np.random.default_rng(5).normal(size=(12, 24))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "field.json"
            path.write_text(json.dumps(field.reshape(-1).tolist()), encoding="utf-8")
            cli = np.asarray(_mbd_json("remap-latlon", str(path), "2", "--nlon", "24", "--nlat", "12"))
        with self.bridge.cached_geodetic_latlon_remapper(24, 12, 2) as geodetic:
            self.assertIsInstance(geodetic, CachedLatLonRemapper)
            out = geodetic.apply(field)
            np.testing.assert_allclose(out, cli, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(geodetic.apply(np.full((12, 24), 2.5)), 2.5, atol=1e-12)
            back = geodetic.apply_adjoint(np.full(geodetic.target_count, -1.0))
            np.testing.assert_allclose(back, -1.0, atol=1e-12)
        with self.bridge.cached_latlon_remapper(24, 12, 2) as authalic:
            self.assertGreater(float(np.max(np.abs(authalic.apply(field) - out))), 1e-6)
        with self.assertRaises(ValueError):
            self.bridge.cached_geodetic_latlon_remapper(2, 12, 2)
        with self.assertRaises(ValueError):
            self.bridge.cached_geodetic_latlon_remapper(24, 12, 9)


if __name__ == "__main__":
    unittest.main()
