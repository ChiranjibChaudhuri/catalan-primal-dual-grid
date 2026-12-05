"""Feature mixin hooks of `CatalanNativeBridge` (groundwork for the extension packages)."""
from __future__ import annotations

import ast
import ctypes
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))

from catalan_dggs_gpu import _bridge_documents, _bridge_geodesic, _bridge_region, _bridge_threads
from catalan_dggs_gpu.interop import CatalanNativeBridge, find_native_ffi_library

MIXINS = (
    (_bridge_region, "RegionBridgeMixin"),
    (_bridge_threads, "ThreadsBridgeMixin"),
    (_bridge_geodesic, "GeodesicBridgeMixin"),
    (_bridge_documents, "DocumentsBridgeMixin"),
)


def _library_or_skip() -> Path:
    try:
        return find_native_ffi_library()
    except FileNotFoundError as exc:  # pragma: no cover - depends on the build
        raise unittest.SkipTest(str(exc))


class BridgeMixinLayoutTests(unittest.TestCase):
    def test_bridge_inherits_every_mixin(self) -> None:
        for module, name in MIXINS:
            mixin = getattr(module, name)
            self.assertTrue(issubclass(CatalanNativeBridge, mixin), name)
            self.assertTrue(mixin.__doc__, name)

    def test_mixin_modules_do_not_import_interop_at_module_level(self) -> None:
        for module, _ in MIXINS:
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                for imported in names:
                    self.assertNotIn("interop", imported, module.__name__)


class BindFeatureHookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_path = _library_or_skip()

    def test_bind_feature_runs_once_per_class_per_instance(self) -> None:
        calls: list[tuple[str, int]] = []

        class CountingRegion(_bridge_region.RegionBridgeMixin):
            def _bind_feature(self) -> None:
                calls.append(("region", id(self)))

        class CountingThreads(_bridge_threads.ThreadsBridgeMixin):
            def _bind_feature(self) -> None:
                calls.append(("threads", id(self)))

        class Bridge(CountingRegion, CountingThreads, CatalanNativeBridge):
            pass

        class InheritingBridge(Bridge):
            """Inherits `_bind_feature` without defining it: no extra call."""

        first = Bridge(self.lib_path)
        second = InheritingBridge(self.lib_path)
        self.assertEqual(
            sorted(calls),
            sorted([("region", id(first)), ("threads", id(first)),
                    ("region", id(second)), ("threads", id(second))]),
        )

    def test_bind_feature_sees_core_symbols_and_tolerates_missing_ones(self) -> None:
        seen: dict[str, bool] = {}

        class Probe(_bridge_geodesic.GeodesicBridgeMixin):
            def _bind_feature(self) -> None:
                # The core symbols are bound before any feature hook runs.
                seen["core"] = self.has_symbol("catalan_codec_a4_encode")
                self._bind_optional({
                    "catalan_no_such_export_for_tests": ([ctypes.c_size_t], ctypes.c_int32),
                    "catalan_ffi_version": ([], ctypes.c_uint32),
                })

        class Bridge(Probe, CatalanNativeBridge):
            pass

        bridge = Bridge(self.lib_path)
        self.assertTrue(seen["core"])
        self.assertFalse(bridge.has_symbol("catalan_no_such_export_for_tests"))
        self.assertTrue(bridge.has_symbol("catalan_ffi_version"))
        with self.assertRaises(RuntimeError):
            bridge._require_symbol("catalan_no_such_export_for_tests")

    def test_accepts_abi_versions_one_and_two(self) -> None:
        self.assertEqual(CatalanNativeBridge(self.lib_path).version(), 2)

        class VersionOne(CatalanNativeBridge):
            def version(self) -> int:
                return 1

        self.assertEqual(VersionOne(self.lib_path).version(), 1)

        class VersionThree(CatalanNativeBridge):
            def version(self) -> int:
                return 3

        with self.assertRaises(RuntimeError):
            VersionThree(self.lib_path)


if __name__ == "__main__":
    unittest.main()
