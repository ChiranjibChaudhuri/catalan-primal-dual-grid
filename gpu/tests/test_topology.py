import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile

import numpy as np
from catalan_dggs_gpu import SparseTopology, Stencil

ROOT = Path(__file__).resolve().parents[2]


def _find_mbd() -> Path:
    candidates = (
        ("target/release/mbd.exe", "target/debug/mbd.exe", "target/release/mbd", "target/debug/mbd")
        if os.name == "nt"
        else ("target/release/mbd", "target/debug/mbd", "target/release/mbd.exe", "target/debug/mbd.exe")
    )
    for rel in candidates:
        p = ROOT / rel
        if p.exists():
            return p
    raise FileNotFoundError("mbd binary not found; build with `cargo build --release --bin mbd`")


BINARY = _find_mbd()
LEGACY_HEX = ("--family", "hex", "--aperture", "3", "--base", "icosahedron", "--hex-geometry", "interpolating")


def document():
    return dict(schema="catalan-hierarchy-stencil-v1", layout="csr-input-rows-v1",
                configuration="0"*64, relation="parents", inputLevel=28, outputLevel=29,
                inputRanks=["0", "10", "9007199254741001", "9007199254741011"],
                outputRanks=["9007199254742001", "9007199254742011", "9007199254742021"],
                offsets=[0, 1, 4, 6], indices=[0, 0, 1, 2, 1, 2])


class TopologyTests(unittest.TestCase):
    def test_heterogeneous_forward_and_reverse_exact_with_unused_input(self):
        s = SparseTopology.from_document(document())
        self.assertEqual(s.input_count, 4)
        self.assertEqual(s.output_count, 3)
        self.assertEqual(s.input_ranks[2], 9007199254741001)
        np.testing.assert_array_equal(s.degrees, [1, 3, 2])
        np.testing.assert_array_equal(s.indices, [[0, 0, 0], [0, 1, 2], [1, 2, 0]])
        edges = []
        for source, (indices, mask) in enumerate(zip(s.reverse_indices, s.reverse_mask)):
            for flat in indices[mask]:
                self.assertEqual(s.indices.reshape(-1)[flat], source)
                edges.append(int(flat))
        self.assertEqual(sorted(edges), [0, 3, 4, 5, 6, 7])
        self.assertFalse(s.reverse_mask[-1].any())
        for array in [s.indices, s.mask, s.offsets, s.csr_indices, s.degrees, s.reverse_indices, s.reverse_mask]:
            self.assertFalse(array.flags.writeable)

    def test_csr_validation_and_canonical_metadata(self):
        mutations = [
            {"offsets": [1, 2, 5, 7]}, {"offsets": [0, 0, 4, 6]},
            {"offsets": [0, 4, 2, 6]}, {"offsets": [0, 1, 4, 5]},
            {"indices": [0, 0, 1, 4, 1, 2]}, {"indices": [0, 0, 0, 2, 1, 2]},
            {"indices": [False, 0, 1, 2, 1, 2]}, {"inputLevel": 29},
            {"relation": "nearest"}, {"outputLevel": True}, {"schema": "unknown"},
            {"inputRanks": ["00", "10", "20", "30"]},
            {"inputRanks": ["0", "10", "20", str(2**128)]},
            {"inputRanks": ["0", "20", "10", "30"]}, {"configuration": "x"*64},
            {"outputRanks": ["1", "1", "2"]},
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                SparseTopology.from_document(dict(document(), **mutation))

    def test_forward_and_reverse_padded_allocations_are_independently_bounded(self):
        # Six edges but nine padded forward entries.
        with self.assertRaises(ValueError):
            SparseTopology.from_document(document(), max_padded_samples=8)
        # One row with three inputs + many unused inputs gives wide reverse allocation.
        d = document(); d.update(inputRanks=[str(i) for i in range(10)], outputRanks=["99"], offsets=[0, 3], indices=[0, 1, 2])
        with self.assertRaises(ValueError):
            SparseTopology.from_document(d, max_padded_samples=9)
        with self.assertRaises(ValueError):
            SparseTopology.from_document(document(), max_edges=5)
        with self.assertRaises(ValueError):
            SparseTopology.from_document(document(), max_input_cells=3)

    def test_pickle_free_cache_round_trip_and_dtype_rejection(self):
        s = SparseTopology.from_document(document())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"topology.npz"
            s.save(path)
            restored = SparseTopology.load(path)
            self.assertEqual(restored.input_ranks, s.input_ranks)
            np.testing.assert_array_equal(restored.indices, s.indices)
            with np.load(path, allow_pickle=False) as z:
                arrays = dict(z)
            arrays["indices"] = arrays["indices"].astype(np.float64)
            np.savez(path, **arrays)
            with self.assertRaises(ValueError): SparseTopology.load(path)

    def test_native_bridge_all_apertures_and_neighbor_conversion(self):
        for aperture in [3, 4, 7, 13, 9, 16, 49, 169]:
            for level, relation in [(1, "parents"), (0, "children")]:
                s = SparseTopology.from_native(BINARY, level, relation=relation,
                        grid_args=("--family", "hex", "--aperture", str(aperture), "--base", "icosahedron", "--hex-geometry", "interpolating"))
                self.assertEqual(s.relation, relation)
                self.assertTrue(np.all(s.degrees > 0))
                np.testing.assert_array_equal(s.mask.sum(axis=1), s.degrees)
        native = Stencil.from_native(BINARY, 1, grid_args=LEGACY_HEX)
        for center in [False, True]:
            s = SparseTopology.from_stencil(native, include_center=center)
            np.testing.assert_array_equal(s.degrees, native.degrees + int(center))
            for i, degree in enumerate(native.degrees):
                expected = native.indices[i, :degree+1] if center else native.indices[i, 1:degree+1]
                np.testing.assert_array_equal(s.indices[i, :len(expected)], expected)

    def test_loading_is_host_only(self):
        code = "import sys; from catalan_dggs_gpu import SparseTopology; assert 'tinygrad' not in sys.modules"
        subprocess.run([__import__('sys').executable, "-c", code], check=True)

    def test_duplicate_and_missing_zip_members_rejected_with_value_error(self):
        s = SparseTopology.from_document(document())
        with tempfile.TemporaryDirectory() as folder:
            good = Path(folder) / "good.npz"
            dup = Path(folder) / "dup.npz"
            missing = Path(folder) / "missing.npz"
            s.save(good)
            with zipfile.ZipFile(good, "r") as zin, zipfile.ZipFile(dup, "w") as zout:
                for info in zin.infolist():
                    zout.writestr(info.filename, zin.read(info.filename))
                zout.writestr("indices.npy", zin.read("indices.npy"))
            with self.assertRaises(ValueError):
                SparseTopology.load(dup)
            with zipfile.ZipFile(good, "r") as zin, zipfile.ZipFile(missing, "w") as zout:
                for info in zin.infolist():
                    if info.filename != "offsets.npy":
                        zout.writestr(info.filename, zin.read(info.filename))
            with self.assertRaises(ValueError):
                SparseTopology.load(missing)
