import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from catalan_dggs_gpu import Stencil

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


class StencilTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(subprocess.check_output([str(BINARY), *LEGACY_HEX, "stencil", "1"]))

    def test_load_and_pickle_free_cache_preserve_exact_arrays_and_ranks(self):
        s = Stencil.from_document(self.document)
        self.assertEqual((s.input_count, s.output_count), (32, 32))
        self.assertEqual(np.count_nonzero(s.degrees == 5), 12)
        self.assertEqual(s.indices.dtype, np.int32)
        self.assertEqual(s.mask.shape, (32, 7))
        self.assertFalse(s.indices.flags.writeable)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stencil.npz"
            s.save(path)
            loaded = Stencil.load(path)
            np.testing.assert_array_equal(loaded.indices, s.indices)
            self.assertEqual(loaded.input_ranks, s.input_ranks)
            self.assertEqual(loaded.configuration, s.configuration)
            with np.load(path, allow_pickle=False) as z:
                self.assertNotEqual(z["input_ranks"].dtype.kind, "O")

    def test_bridge_patches_have_full_halos_and_preserve_large_rank_strings(self):
        g = ["--family", "hex", "--aperture", "4", "--base", "icosahedron", "--hex-geometry", "interpolating", "--max-sites", "1"]
        cap = json.loads(subprocess.check_output([str(BINARY)] + g + ["capabilities"]))
        level = cap["maxLevel"]
        levels = json.loads(subprocess.check_output([str(BINARY)] + g + ["level"]))
        ordinal = sum(int(row["count"]) for row in levels[:-1]) + int(levels[-1]["count"]) // 3
        z = json.loads(subprocess.check_output([str(BINARY)] + g + ["numeric-id", str(ordinal)]))["zoneId"]
        s = Stencil.from_native(BINARY, level, grid_args=g, zones=[z])
        self.assertEqual(s.output_count, 1)
        self.assertGreater(s.output_ranks[0], 2**53)
        self.assertEqual(s.input_count, int(s.degrees[0]) + 1)
        self.assertEqual(s.input_ranks[s.indices[0, 0]], s.output_ranks[0])
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "large.npz"
            s.save(p)
            self.assertEqual(Stencil.load(p).input_ranks, s.input_ranks)

    def test_corrupt_metadata_indices_degrees_and_reciprocity_are_rejected(self):
        mutations = []
        for field, value in [("schema", "foreign"), ("layout", "unknown"), ("configuration", "bad"), ("level", 31), ("level", True)]:
            d = copy.deepcopy(self.document); d[field] = value; mutations.append(d)
        for field, value in [("inputRanks", []), ("outputRanks", []), ("degrees", [5]), ("indices", [[0]*7])]:
            d = copy.deepcopy(self.document); d[field] = value; mutations.append(d)
        for field in ["inputRanks", "outputRanks"]:
            d = copy.deepcopy(self.document); d[field][1] = d[field][0]; mutations.append(d)
            d = copy.deepcopy(self.document); d[field][0] = "01"; mutations.append(d)
        for bad in [-1, 32, 0.0, True]:
            d = copy.deepcopy(self.document); d["indices"][0][1] = bad; mutations.append(d)
        d = copy.deepcopy(self.document); d["degrees"][0] = 4; mutations.append(d)
        d = copy.deepcopy(self.document); d["indices"][0][1] = d["indices"][0][0]; mutations.append(d)
        d = copy.deepcopy(self.document); d["indices"][0][0] = 1; mutations.append(d)
        # Keep unique neighbors but break reciprocity.
        d = copy.deepcopy(self.document)
        row = d["indices"][0]; used = set(row[:d["degrees"][0]+1]); row[1] = next(i for i in range(32) if i not in used)
        mutations.append(d)
        for i,d in enumerate(mutations):
            with self.subTest(mutation=i):
                with self.assertRaises((ValueError, TypeError)):
                    Stencil.from_document(d)

    def test_complete_whole_level_requires_exactly_twelve_pentagons(self):
        # OPS-02: removing one hexagon-hexagon edge from both rows keeps reciprocity but leaves
        # 14 pentagons, which no closed whole-level hexagonal grid can have.
        d = copy.deepcopy(self.document)
        support = d["support"]
        self.assertTrue(support["inputDomainComplete"] and support["outputDomainComplete"])
        deg, rows = d["degrees"], d["indices"]
        n = len(deg)
        self.assertEqual(sum(deg), 6 * n - 12)
        edge = next((i, j) for i in range(n) for j in rows[i][1:7] if j != i and deg[i] == 6 and deg[j] == 6)
        for a, b in (edge, edge[::-1]):
            rows[a].remove(b); rows[a].append(a); deg[a] = 5
        self.assertEqual(deg.count(5), 14)
        with self.assertRaisesRegex(ValueError, "pentagon"):
            Stencil.from_document(d)
        # Untouched whole levels still load.
        self.assertEqual(int(Stencil.from_document(self.document).degrees.sum()), 6 * n - 12)

    def test_caps_are_enforced_before_gpu_allocation(self):
        for limits in [dict(max_input_cells=31), dict(max_output_cells=31), dict(max_samples=223), dict(max_samples=True)]:
            with self.assertRaises((ValueError, TypeError)):
                Stencil.from_document(self.document, **limits)

    def test_cache_object_arrays_are_rejected_without_pickle(self):
        s = Stencil.from_document(self.document)
        with tempfile.TemporaryDirectory() as folder:
            good = Path(folder) / "good.npz"; bad = Path(folder) / "bad.npz"
            s.save(good)
            with np.load(good, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
            data["indices"] = np.array([[object()]], dtype=object)
            np.savez(bad, **data)
            with self.assertRaises(ValueError):
                Stencil.load(bad)

    def test_stencil_import_does_not_import_gpu_runtime(self):
        result = subprocess.run([sys.executable,"-c","import sys; from catalan_dggs_gpu import Stencil; assert 'tinygrad' not in sys.modules"],capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr.decode(errors="replace"))

    def test_reverse_references_cover_active_slots_once_with_bounded_fan_in(self):
        s = Stencil.from_document(self.document)
        self.assertEqual(s.reverse_indices.shape,(s.input_count,7))
        self.assertEqual(s.reverse_mask.shape,(s.input_count,7))
        positions = s.reverse_indices[s.reverse_mask]
        expected = np.flatnonzero(s.mask.reshape(-1))
        np.testing.assert_array_equal(np.sort(positions),expected)
        for source in range(s.input_count):
            slots = s.reverse_indices[source,s.reverse_mask[source]]
            np.testing.assert_array_equal(s.indices.reshape(-1)[slots],source)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"reverse.npz"; s.save(path)
            np.testing.assert_array_equal(Stencil.load(path).reverse_indices,s.reverse_indices)

    def test_non_hexagonal_patch_fan_in_is_rejected(self):
        # Eight outputs cannot all be neighbors of one degree-at-most-six halo cell.
        doc = dict(schema="catalan-hex-stencil-v1",layout="center-plus-native-neighbor-slots-v1",configuration="0"*64,
                   level=0,inputRanks=[str(i) for i in range(41)],outputRanks=[str(i) for i in range(8)],
                   degrees=[5]*8,indices=[[i,8,9+4*i,10+4*i,11+4*i,12+4*i,i] for i in range(8)])
        with self.assertRaises(ValueError):
            Stencil.from_document(doc)

    def test_duplicate_and_missing_zip_members_rejected_with_value_error(self):
        s = Stencil.from_document(self.document)
        with tempfile.TemporaryDirectory() as folder:
            good = Path(folder) / "good.npz"
            dup = Path(folder) / "dup.npz"
            missing = Path(folder) / "missing.npz"
            s.save(good)
            with zipfile.ZipFile(good, "r") as zin, zipfile.ZipFile(dup, "w") as zout:
                for info in zin.infolist():
                    payload = zin.read(info.filename)
                    zout.writestr(info.filename, payload)
                # Append a duplicate member name
                zout.writestr("degrees.npy", zin.read("degrees.npy"))
            with self.assertRaises(ValueError):
                Stencil.load(dup)
            with zipfile.ZipFile(good, "r") as zin, zipfile.ZipFile(missing, "w") as zout:
                for info in zin.infolist():
                    if info.filename != "degrees.npy":
                        zout.writestr(info.filename, zin.read(info.filename))
            with self.assertRaises(ValueError):
                Stencil.load(missing)

    def test_damaged_zip_archives_rejected_with_value_error(self):
        s = Stencil.from_document(self.document)

        def patch_headers(data, *, method=None, flags=None):
            # Rewrite every local (PK\x03\x04) and central (PK\x01\x02) header field in place.
            out = bytearray(data)
            for sig, flag_at, method_at in ((b"PK\x03\x04", 6, 8), (b"PK\x01\x02", 8, 10)):
                pos = out.find(sig)
                while pos >= 0:
                    if method is not None:
                        out[pos + method_at:pos + method_at + 2] = method.to_bytes(2, "little")
                    if flags is not None:
                        out[pos + flag_at:pos + flag_at + 2] = flags.to_bytes(2, "little")
                    pos = out.find(sig, pos + 4)
            return bytes(out)

        with tempfile.TemporaryDirectory() as folder:
            good = Path(folder) / "good.npz"
            s.save(good)
            deflated = Path(folder) / "deflated.npz"
            with zipfile.ZipFile(good, "r") as zin, zipfile.ZipFile(deflated, "w", zipfile.ZIP_DEFLATED) as zout:
                for info in zin.infolist():
                    zout.writestr(info.filename, zin.read(info.filename))
            self.assertEqual(Stencil.load(deflated).indices.tolist(), s.indices.tolist())
            raw = good.read_bytes()
            draw = deflated.read_bytes()
            with zipfile.ZipFile(deflated) as z:
                info = z.getinfo("indices.npy")
                start = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
                size = info.compress_size
            corrupt = bytearray(draw)
            for k in range(start + size // 4, start + size // 2):
                corrupt[k] ^= 0x5A
            with zipfile.ZipFile(good) as z:
                info = z.getinfo("indices.npy")
                start = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
                end = start + info.compress_size
            bad_crc = bytearray(raw)
            bad_crc[end - 4] ^= 0x01  # payload byte of a stored member: CRC-32 mismatch
            cases = {
                "truncated": raw[: len(raw) // 2],
                "corrupt-deflate": bytes(corrupt),
                "bad-crc": bytes(bad_crc),
                "unsupported-method": patch_headers(raw, method=99),
                "encrypted-flag": patch_headers(raw, flags=1),
            }
            for label, data in cases.items():
                path = Path(folder) / f"{label}.npz"
                path.write_bytes(data)
                with self.subTest(case=label):
                    with self.assertRaises(ValueError):
                        Stencil.load(path)


if __name__ == "__main__":
    unittest.main()
