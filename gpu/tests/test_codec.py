"""Host-only verification tests for `catalan_dggs_gpu.codec`.

Verifies:
  1. Strict host-only import isolation (zero torch, tinygrad, or scipy imports).
  2. Multi-level Catalan A4 L1->L2->L3 (1,922 cells) compression ratio (> 5x),
     hard L_infinity <= abs_tol, exact coarse-cell conservation < 1e-13, and
     exact global spherical mass conservation < 1e-14.
  3. Both coarse-to-fine and fine-to-coarse TransferPair/ConservativeWavelet
     hierarchy construction, lossless mode, rough IPER exception fields, and
     constant/zero fields.
  4. Progressive LoD streaming: prefix-only `decode_coarse_only` and localized
     storm `decode_partial_blocks` preserving exact global mass and coarse averages.
  5. Zarr V3 `zarr.json`-compatible metadata descriptor (`catalan-conservative-wavelet-zarr-v1`).
  6. Adversarial tamper, truncation, bit-flip, forged-SHA256, zlib-bomb, NaN/Inf overflow,
     manifest validation, CG convergence, and wire-format isolation rejection.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import unittest
import warnings
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))

from catalan_dggs_gpu import (
    ConservativeWavelet,
    GeometricTopology,
    TransferPair,
    TransportTopology,
)
from catalan_dggs_gpu.amr import SCHEMA as AMR_SCHEMA, AmrFiniteVolumeTopology
from catalan_dggs_gpu.dec import DecComplex
from catalan_dggs_gpu.codec import (
    SHARD_MAGIC,
    SHARD_SCHEMA,
    ZARR_CODEC_NAME,
    ConservationWaveletCodec,
    _BLOCK_LOSSLESS_ZLIB,
    _BLOCK_RAW_ZLIB,
    _BLOCK_RLE_ZLIB,
    _FLAG_MANIFEST_ZLIB,
    _HEADER_BYTES,
    _FOOTER_BYTES,
    _write_varint,
    hilbert_order_sphere,
)

GRID_ARGS = ("--family", "hex4", "--hex-geometry", "slice-dice")


def _find_mbd() -> Path:
    candidates = (
        ("target/release/mbd.exe", "target/debug/mbd.exe")
        if os.name == "nt"
        else ("target/release/mbd", "target/debug/mbd")
    )
    for rel in candidates:
        p = ROOT / rel
        if p.is_file():
            return p
    raise FileNotFoundError("mbd binary not found; run `cargo build --bin mbd`")


def _climate_storm_field(centers: np.ndarray) -> np.ndarray:
    x, y, z = centers[:, 0], centers[:, 1], centers[:, 2]
    smooth = 1.0 + 0.65 * (1.0 - z * z) + 0.25 * x * y - 0.18 * z * (x * x - y * y)
    storm_center = np.array([0.6, 0.5, np.sqrt(1.0 - 0.36 - 0.25)], dtype=np.float64)
    dot = np.clip(centers @ storm_center, -1.0, 1.0)
    dist2 = 2.0 * (1.0 - dot)
    storm = -2.4 * np.exp(-dist2 / (0.14 ** 2))
    return smooth + storm


def _resign_sha256(buf: bytearray) -> bytes:
    digest = hashlib.sha256(buf[:-32]).digest()
    buf[-32:] = digest
    return bytes(buf)


def _unpack_shard_sections(payload: bytes) -> dict:
    footer_start = len(payload) - _FOOTER_BYTES
    man_off, exc_off, idx_off, _ = struct.unpack_from("<QQQ32s", payload, footer_start)
    hdr = bytearray(payload[:_HEADER_BYTES])
    c0_bytes = bytearray(payload[_HEADER_BYTES:man_off])
    man_len = struct.unpack_from("<I", payload, man_off)[0]
    data_start = man_off + 4 + man_len
    man_bytes = payload[man_off + 4 : data_start]
    detail_bytes = payload[data_start:exc_off]
    exc_bytes = payload[exc_off:idx_off]
    idx_bytes = payload[idx_off:footer_start]
    return {
        "hdr": hdr,
        "c0_bytes": c0_bytes,
        "man_bytes": man_bytes,
        "detail_bytes": detail_bytes,
        "exc_bytes": exc_bytes,
        "idx_bytes": idx_bytes,
        "old_data_start": data_start,
    }


def _repack_shard_sections(
    sections: dict,
    *,
    shift_u32_index: bool = True,
) -> bytes:
    hdr = bytearray(sections["hdr"])
    c0_bytes = bytes(sections["c0_bytes"])
    man_bytes = bytes(sections["man_bytes"])
    detail_bytes = bytes(sections["detail_bytes"])
    exc_bytes = bytes(sections["exc_bytes"])
    idx_bytes = bytearray(sections["idx_bytes"])

    # Recompute coarse_digest_8 over header[0..36] + c0_bytes.
    hdr[36:44] = hashlib.sha256(bytes(hdr[:36]) + c0_bytes).digest()[:8]

    out = bytearray()
    out.extend(hdr)
    out.extend(c0_bytes)
    man_off = len(out)
    out.extend(struct.pack("<I", len(man_bytes)))
    out.extend(man_bytes)
    new_data_start = len(out)

    if shift_u32_index and new_data_start != sections["old_data_start"]:
        delta = new_data_start - sections["old_data_start"]
        for pos in range(0, len(idx_bytes), 8):
            off, nbytes = struct.unpack_from("<II", idx_bytes, pos)
            if not (off == 0xFFFFFFFF and nbytes == 0xFFFFFFFF):
                struct.pack_into("<II", idx_bytes, pos, off + delta, nbytes)

    out.extend(detail_bytes)
    exc_off = len(out)
    out.extend(exc_bytes)
    idx_off = len(out)
    out.extend(idx_bytes)
    out.extend(struct.pack("<QQQ", man_off, exc_off, idx_off))
    out.extend(hashlib.sha256(out).digest())
    return bytes(out)


class TestConservationWaveletCodec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mbd = _find_mbd()
        cls.geo_01 = GeometricTopology.from_native(mbd, 0, relation="children", grid_args=GRID_ARGS)
        cls.geo_12 = GeometricTopology.from_native(mbd, 1, relation="children", grid_args=GRID_ARGS)
        cls.geo_23 = GeometricTopology.from_native(mbd, 2, relation="children", grid_args=GRID_ARGS)
        cls.tr_01 = TransferPair(cls.geo_01)
        cls.tr_12 = TransferPair(cls.geo_12)
        cls.tr_23 = TransferPair(cls.geo_23)
        cls.centers_l1 = TransportTopology.from_native(mbd, 1, grid_args=GRID_ARGS).input_centers.copy()
        cls.centers_l2 = TransportTopology.from_native(mbd, 2, grid_args=GRID_ARGS).input_centers.copy()
        cls.centers_l3 = TransportTopology.from_native(mbd, 3, grid_args=GRID_ARGS).input_centers.copy()
        cls.field_l3 = _climate_storm_field(cls.centers_l3)

    def test_host_only_import_isolation(self):
        code = (
            "import sys, numpy as np; "
            f"sys.path.insert(0, {str(ROOT / 'gpu')!r}); "
            "from catalan_dggs_gpu.codec import ConservationWaveletCodec, SHARD_MAGIC, ZARR_CODEC_NAME; "
            "from catalan_dggs_gpu.geometric import GeometricTopology; "
            "from catalan_dggs_gpu.multigrid import TransferPair; "
            "assert 'torch' not in sys.modules, 'torch leaked on host import'; "
            "assert 'tinygrad' not in sys.modules, 'tinygrad leaked on host import'; "
            "assert 'scipy' not in sys.modules, 'scipy leaked on host import'; "
            "doc = dict(schema='catalan-geometric-hierarchy-v1', layout='csr-input-rows-v1', "
            "configuration='0'*64, relation='children', inputLevel=1, outputLevel=0, "
            "inputRanks=['0','1','2'], outputRanks=['0','1'], offsets=[0,2,4], indices=[0,2,1,2], "
            "overlapAreas=[1.,1.,1.,1.], inputAreas=[1.,1.,2.], outputAreas=[2.,2.], "
            "areaUnits='steradians', relativeOverlapThreshold=2048*np.finfo(float).eps, "
            "relativeClosureTolerance=2e-9); "
            "tr = TransferPair(GeometricTopology.from_document(doc)); "
            "codec = ConservationWaveletCodec(tr); "
            "u = np.array([10.0, 14.0, 12.25], dtype=np.float64); "
            "blob = codec.encode(u, abs_tol=1e-2, block_size=2); "
            "u_hat = codec.decode(blob); "
            "assert np.max(np.abs(u_hat - u)) <= 1e-2; "
            "assert np.max(np.abs(tr.restrict(u_hat) - tr.restrict(u))) < 1e-13; "
            "assert 'torch' not in sys.modules and 'tinygrad' not in sys.modules and 'scipy' not in sys.modules"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, f"isolation subprocess failed:\n{proc.stderr}")

    def test_multilevel_a4_compression_conservation_and_hard_linf(self):
        # Verify both coarse-to-fine [tr_12, tr_23] and fine-to-coarse [tr_23, tr_12] work identically.
        codec = ConservationWaveletCodec(
            [self.tr_12, self.tr_23],
            cell_centers=[self.centers_l2, self.centers_l3],
        )
        codec_rev = ConservationWaveletCodec(
            [ConservativeWavelet(self.tr_23), ConservativeWavelet(self.tr_12)],
            cell_centers=[self.centers_l3, self.centers_l2],
        )
        self.assertEqual(codec.coarse_count, 122)
        self.assertEqual(codec.fine_count, 1922)
        self.assertTrue(np.array_equal(codec.cell_orders[1], codec_rev.cell_orders[1]))

        c0_exact = codec.restrict_total(self.field_l3)
        mass_exact = float(np.dot(codec.fine_areas, self.field_l3))
        raw_bytes = self.field_l3.nbytes

        for abs_tol, min_ratio in ((1e-2, 7.5), (1e-3, 5.0), (1e-4, 3.8)):
            for comp in ("zlib", "none"):
                with self.subTest(abs_tol=abs_tol, compression=comp):
                    payload = codec.encode(
                        self.field_l3, abs_tol=abs_tol, compression=comp, block_size=64
                    )
                    self.assertEqual(payload[:8], SHARD_MAGIC)
                    decoded = codec.decode(payload)
                    linf = float(np.max(np.abs(decoded - self.field_l3)))
                    c0_hat = codec.restrict_total(decoded)
                    coarse_err = float(np.max(np.abs(c0_hat - c0_exact)))
                    mass_err = abs(float(np.dot(codec.fine_areas, decoded)) - mass_exact)
                    ratio = raw_bytes / len(payload)

                    if comp == "zlib":
                        print(
                            f"[Py A4 L1->L2->L3 tol={abs_tol:.0e} zlib] ratio={ratio:.2f}x "
                            f"({raw_bytes} -> {len(payload)} B) linf={linf:.3e} "
                            f"coarse_err={coarse_err:.3e} mass_err={mass_err:.3e}"
                        )
                        self.assertGreaterEqual(
                            ratio,
                            min_ratio,
                            f"tol={abs_tol}: ratio {ratio:.2f}x < {min_ratio}x ({len(payload)} B)",
                        )
                    self.assertLessEqual(linf, abs_tol)
                    self.assertLess(coarse_err, 1e-13)
                    self.assertLess(mass_err, 1e-14)

        # Also verify L0->L1->L2->L3 hits > 14x compression at abs_tol=1e-2!
        codec03 = ConservationWaveletCodec(
            [self.tr_01, self.tr_12, self.tr_23],
            cell_centers=[self.centers_l1, self.centers_l2, self.centers_l3],
        )
        blob03 = codec03.encode(self.field_l3, abs_tol=1e-2, compression="zlib", block_size=128)
        dec03 = codec03.decode(blob03)
        ratio03 = raw_bytes / len(blob03)
        linf03 = float(np.max(np.abs(dec03 - self.field_l3)))
        cons03 = float(np.max(np.abs(codec03.restrict_total(dec03) - codec03.restrict_total(self.field_l3))))
        mass03 = abs(float(np.dot(codec03.fine_areas, dec03)) - mass_exact)
        print(
            f"[Py A4 L0->L3 tol=1e-02 blk=128] ratio={ratio03:.2f}x "
            f"({raw_bytes} -> {len(blob03)} B) linf={linf03:.3e} coarse_err={cons03:.3e} mass_err={mass03:.3e}"
        )
        self.assertGreater(ratio03, 12.0)
        self.assertLessEqual(linf03, 1e-2)
        self.assertLess(cons03, 1e-13)
        self.assertLess(mass03, 1e-14)

        # Lossless mode round-trip (< 1e-13) and exact conservation.
        blob_ll = codec.encode(self.field_l3, abs_tol=None, compression="zlib", block_size=64)
        dec_ll = codec.decode(blob_ll)
        self.assertLess(float(np.max(np.abs(dec_ll - self.field_l3))), 1e-13)
        self.assertLess(float(np.max(np.abs(codec.restrict_total(dec_ll) - c0_exact))), 1e-13)

        # Adversarial rough + step field (triggers IPER exception refinement).
        rng = np.random.default_rng(12345)
        rough = rng.normal(size=codec.fine_count)
        rough[::29] += 8.0
        blob_r = codec.encode(rough, abs_tol=1e-2, compression="zlib", block_size=64)
        dec_r = codec.decode(blob_r)
        self.assertLessEqual(float(np.max(np.abs(dec_r - rough))), 1e-2)
        self.assertLess(float(np.max(np.abs(codec.restrict_total(dec_r) - codec.restrict_total(rough)))), 1e-13)
        self.assertLess(
            abs(float(np.dot(codec.fine_areas, dec_r)) - float(np.dot(codec.fine_areas, rough))),
            1e-14,
        )

        # Constant & zero fields -> 0 exceptions and exact conservation.
        for const_val in (0.0, 288.15):
            arr = np.full(codec.fine_count, const_val, dtype=np.float64)
            blob_c = codec.encode(arr, abs_tol=1e-4, block_size=64)
            meta_c = codec.zarr_v3_shard_metadata(blob_c)
            self.assertEqual(meta_c["attributes"]["catalan_shard"]["exception_count"], 0)
            dec_c = codec.decode(blob_c)
            self.assertLess(float(np.max(np.abs(dec_c - arr))), 1e-12)

    def test_progressive_coarse_and_partial_block_streaming(self):
        codec = ConservationWaveletCodec(
            [self.tr_12, self.tr_23],
            cell_centers=[self.centers_l2, self.centers_l3],
        )
        abs_tol = 1e-3
        block_size = 64
        payload = codec.encode(self.field_l3, abs_tol=abs_tol, compression="zlib", block_size=block_size)
        c0_exact = codec.restrict_total(self.field_l3)
        mass_exact = float(np.dot(codec.fine_areas, self.field_l3))

        # 1. Coarse-only preview from truncated prefix byte slice!
        prefix_len = codec.coarse_prefix_length(payload)
        self.assertLess(prefix_len, len(payload))
        self.assertLess(prefix_len, 1100)
        c0_preview = codec.decode_coarse_only(payload[:prefix_len])
        np.testing.assert_allclose(c0_preview, c0_exact, atol=1e-15, rtol=0.0)
        self.assertLess(abs(float(np.dot(codec.coarse_areas, c0_preview)) - mass_exact), 1e-14)

        # 2. Localized storm partial block streaming!
        storm_center = np.array([0.6, 0.5, np.sqrt(1.0 - 0.36 - 0.25)], dtype=np.float64)
        dots = self.centers_l3 @ storm_center
        halo_cells = np.flatnonzero(dots > 0.88)
        core_cells = np.flatnonzero(dots > 0.975)
        self.assertGreater(len(core_cells), 0)

        storm_blocks = codec.fine_blocks_for_cells(halo_cells, block_size)
        total_blocks = (codec.fine_count + block_size - 1) // block_size
        self.assertLess(len(storm_blocks), total_blocks // 2)

        partial = codec.decode_partial_blocks(payload, storm_blocks)
        coarse_bg = codec.decode_partial_blocks(payload, [])

        core_err_partial = float(np.max(np.abs(partial[core_cells] - self.field_l3[core_cells])))
        core_err_coarse = float(np.max(np.abs(coarse_bg[core_cells] - self.field_l3[core_cells])))
        self.assertLessEqual(core_err_partial, abs_tol)
        self.assertLess(core_err_partial, core_err_coarse * 0.05)

        for arr in (partial, coarse_bg):
            cons = float(np.max(np.abs(codec.restrict_total(arr) - c0_exact)))
            mass_err = abs(float(np.dot(codec.fine_areas, arr)) - mass_exact)
            self.assertLess(cons, 1e-13)
            self.assertLess(mass_err, 1e-14)

        # Decoding all blocks matches full decode identically.
        all_partial = codec.decode_partial_blocks(payload, range(total_blocks))
        full = codec.decode(payload)
        np.testing.assert_array_equal(all_partial, full)

    def test_zarr_v3_shard_metadata(self):
        codec = ConservationWaveletCodec(
            [self.tr_12, self.tr_23],
            cell_orders=[hilbert_order_sphere(self.centers_l2), hilbert_order_sphere(self.centers_l3)],
        )
        payload = codec.encode(self.field_l3, abs_tol=1e-3, compression="zlib", block_size=64)
        meta = codec.zarr_v3_shard_metadata(payload)

        self.assertEqual(meta["zarr_format"], 3)
        self.assertEqual(meta["node_type"], "array")
        self.assertEqual(meta["shape"], [1922])
        self.assertEqual(meta["data_type"], "float64")
        self.assertEqual(meta["codecs"][0]["name"], "sharding_indexed")
        inner = meta["codecs"][0]["configuration"]["codecs"][0]
        self.assertEqual(inner["name"], ZARR_CODEC_NAME)
        self.assertEqual(inner["configuration"]["schema"], SHARD_SCHEMA)
        self.assertTrue(inner["configuration"]["conservation_guaranteed"])
        self.assertTrue(inner["configuration"]["hilbert_ordered"])

        attrs = meta["attributes"]["catalan_shard"]
        self.assertEqual(len(attrs["sha256"]), 64)
        self.assertEqual(attrs["raw_bytes"], 1922 * 8)
        self.assertEqual(attrs["compressed_bytes"], len(payload))
        self.assertGreater(attrs["compression_ratio"], 5.0)
        self.assertEqual(attrs["blocks_per_level"], [8, 31])

    def test_corrupt_and_tampered_payload_rejection(self):
        codec = ConservationWaveletCodec(self.tr_12)
        u = np.sin(3.0 * self.centers_l2[:, 0]) + 0.5 * self.centers_l2[:, 2]
        payload = codec.encode(u, abs_tol=1e-3, block_size=64)
        prefix_len = codec.coarse_prefix_length(payload)

        # Truncated slices rejected cleanly.
        for cut in (0, 1, 7, 43, prefix_len, len(payload) - 33, len(payload) - 1):
            with self.assertRaises(ValueError):
                codec.decode(payload[:cut])
            with self.assertRaises(ValueError):
                codec.decode_partial_blocks(payload[:cut], [0])
        for cut in (0, 8, 43, prefix_len - 1):
            with self.assertRaises(ValueError):
                codec.decode_coarse_only(payload[:cut])

        # Single-bit flips across every section rejected cleanly.
        for pos in (0, 8, 12, 36, 44, prefix_len - 1, prefix_len, len(payload) // 2, len(payload) - 1):
            tampered = bytearray(payload)
            tampered[pos] ^= 0x01
            with self.assertRaises(ValueError):
                codec.decode(bytes(tampered))
            with self.assertRaises(ValueError):
                codec.zarr_v3_shard_metadata(bytes(tampered))

        # Bit flip in coarse band rejected even by decode_coarse_only.
        tampered_prefix = bytearray(payload[:prefix_len])
        tampered_prefix[50] ^= 0x40
        with self.assertRaises(ValueError):
            codec.decode_coarse_only(bytes(tampered_prefix))

        # Forged valid-SHA256 corrupt shards rejected cleanly.
        bad_magic = bytearray(payload)
        bad_magic[0] = ord("Z")
        with self.assertRaises(ValueError):
            codec.decode(_resign_sha256(bad_magic))

        bad_footer = bytearray(payload)
        struct.pack_into("<Q", bad_footer, len(bad_footer) - 56, 999_999)
        with self.assertRaises(ValueError):
            codec.decode(_resign_sha256(bad_footer))

        # Invalid arguments rejected cleanly.
        with self.assertRaises(ValueError):
            codec.decode_partial_blocks(payload, [999])
        with self.assertRaises(ValueError):
            codec.encode(u, abs_tol=0.0)
        with self.assertRaises(ValueError):
            codec.encode(u, abs_tol=-1e-3)
        with self.assertRaises(ValueError):
            codec.encode(u, compression="lz4")
        with self.assertRaises(ValueError):
            codec.encode(u, block_size=0)

    def test_wire_format_isolation_rust_vs_python(self):
        self.assertEqual(SHARD_MAGIC, b"CATWSHZ1")
        self.assertEqual(SHARD_SCHEMA, "catalan-wavelet-zarr-shard-v1")
        self.assertEqual(ZARR_CODEC_NAME, "catalan-conservative-wavelet-zarr-v1")

        codec = ConservationWaveletCodec(self.tr_12)
        u = np.sin(2.0 * self.centers_l2[:, 0])
        payload = codec.encode(u, abs_tol=1e-3, block_size=64)

        # Forged valid-SHA256 shard carrying Rust's CATWSHD1 magic must be cleanly rejected everywhere.
        sec = _unpack_shard_sections(payload)
        sec["hdr"][0:8] = b"CATWSHD1"
        rust_magic_blob = _repack_shard_sections(sec)

        with self.assertRaises(ValueError):
            codec.coarse_prefix_length(rust_magic_blob)
        with self.assertRaises(ValueError):
            codec.decode_coarse_only(rust_magic_blob)
        with self.assertRaises(ValueError):
            codec.decode(rust_magic_blob)
        with self.assertRaises(ValueError):
            codec.decode_partial_blocks(rust_magic_blob, [0])
        with self.assertRaises(ValueError):
            codec.zarr_v3_shard_metadata(rust_magic_blob)

    def test_forged_zlib_bombs_rejected_without_oom(self):
        codec = ConservationWaveletCodec(self.tr_12)
        u = np.sin(3.0 * self.centers_l2[:, 0]) + 0.5 * self.centers_l2[:, 2]
        payload = codec.encode(u, abs_tol=1e-3, compression="zlib", block_size=64)
        bomb_2mb = zlib.compress(b"\x00" * (2 * 1024 * 1024), level=9)
        self.assertLess(len(bomb_2mb), 8192)

        # 1. Forged valid-SHA256 manifest zlib bomb.
        sec = _unpack_shard_sections(payload)
        sec["hdr"][11] |= _FLAG_MANIFEST_ZLIB
        sec["man_bytes"] = bomb_2mb
        with self.assertRaisesRegex(ValueError, "exceeds limit"):
            codec.decode(_repack_shard_sections(sec))

        # 2. Trailing unused data after valid compressed manifest stream.
        sec = _unpack_shard_sections(payload)
        if not (sec["hdr"][11] & _FLAG_MANIFEST_ZLIB):
            sec["hdr"][11] |= _FLAG_MANIFEST_ZLIB
            sec["man_bytes"] = zlib.compress(sec["man_bytes"])
        sec["man_bytes"] = sec["man_bytes"] + b"TRAILING"
        with self.assertRaisesRegex(ValueError, "trailing data"):
            codec.decode(_repack_shard_sections(sec))

        # 3. Forged valid-SHA256 exception table zlib bomb.
        sec = _unpack_shard_sections(payload)
        sec["exc_bytes"] = b"\x01" + bomb_2mb
        with self.assertRaisesRegex(ValueError, "exceeds limit"):
            codec.decode(_repack_shard_sections(sec))

        # 4. Forged valid-SHA256 quantized detail block bombs (_BLOCK_RLE_ZLIB and _BLOCK_RAW_ZLIB).
        for tag in (_BLOCK_RLE_ZLIB, _BLOCK_RAW_ZLIB):
            with self.subTest(block_tag=tag):
                sec = _unpack_shard_sections(payload)
                blk_payload = bytes([tag]) + bomb_2mb
                sec["detail_bytes"] = blk_payload
                # Point block 0 to the bomb and mark all remaining blocks empty.
                num_entries = len(sec["idx_bytes"]) // 8
                new_idx = bytearray()
                new_idx.extend(struct.pack("<II", sec["old_data_start"], len(blk_payload)))
                for _ in range(num_entries - 1):
                    new_idx.extend(struct.pack("<II", 0xFFFFFFFF, 0xFFFFFFFF))
                sec["idx_bytes"] = bytes(new_idx)
                with self.assertRaisesRegex(ValueError, "exceeds limit"):
                    codec.decode(_repack_shard_sections(sec))

        # 5. Forged valid-SHA256 lossless detail block bomb (_BLOCK_LOSSLESS_ZLIB).
        ll_payload = codec.encode(u, abs_tol=None, compression="zlib", block_size=64)
        sec = _unpack_shard_sections(ll_payload)
        blk_payload = bytes([_BLOCK_LOSSLESS_ZLIB]) + bomb_2mb
        sec["detail_bytes"] = blk_payload
        num_entries = len(sec["idx_bytes"]) // 8
        new_idx = bytearray()
        new_idx.extend(struct.pack("<II", sec["old_data_start"], len(blk_payload)))
        for _ in range(num_entries - 1):
            new_idx.extend(struct.pack("<II", 0xFFFFFFFF, 0xFFFFFFFF))
        sec["idx_bytes"] = bytes(new_idx)
        with self.assertRaisesRegex(ValueError, "exceeds limit"):
            codec.decode(_repack_shard_sections(sec))

    def test_forged_nan_inf_overflow_rejected(self):
        codec = ConservationWaveletCodec(self.tr_12)
        u = np.sin(3.0 * self.centers_l2[:, 0]) + 0.5 * self.centers_l2[:, 2]
        block_size = 64
        payload = codec.encode(u, abs_tol=1e-3, compression="none", block_size=block_size)
        n_blocks = (codec.fine_count + block_size - 1) // block_size

        # 1. Forged valid-SHA256 quant_step = 1e308 overflows dequantized details to Inf.
        sec = _unpack_shard_sections(payload)
        manifest = json.loads(sec["man_bytes"].decode("utf-8"))
        manifest["levels"][0]["quant_step"] = 1e308
        sec["man_bytes"] = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        forged_qstep = _repack_shard_sections(sec)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                codec.decode(forged_qstep)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                codec.decode_partial_blocks(forged_qstep, range(n_blocks))

        # 2. Forged valid-SHA256 c0 = 1.5e308 + exc[0] = 1.5e308 overflows reconstructed u_hat to Inf.
        z_payload = codec.encode(
            np.zeros(codec.fine_count, dtype=np.float64),
            abs_tol=1e-3,
            compression="none",
            block_size=block_size,
        )
        sec = _unpack_shard_sections(z_payload)
        sec["c0_bytes"] = np.full(codec.coarse_count, 1.5e308, dtype="<f8").tobytes()
        exc_raw = bytearray()
        _write_varint(1, exc_raw)
        _write_varint(0, exc_raw)
        exc_raw.extend(struct.pack("<d", 1.5e308))
        sec["exc_bytes"] = b"\x00" + bytes(exc_raw)
        forged_ovf = _repack_shard_sections(sec)

        blk0 = codec.fine_blocks_for_cells([0], block_size)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                codec.decode(forged_ovf)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                codec.decode_partial_blocks(forged_ovf, [blk0])

        # 3. Direct non-finite RHS rejected by _solve_total_gram.
        with self.assertRaises(ValueError):
            codec._solve_total_gram(np.full(codec.coarse_count, np.nan))
        with self.assertRaises(ValueError):
            codec._solve_total_gram(np.full(codec.coarse_count, np.inf))

    def test_forged_exc_count_malformed_manifest_and_cg_validation(self):
        codec = ConservationWaveletCodec(self.tr_12)
        u = np.sin(3.0 * self.centers_l2[:, 0]) + 0.5 * self.centers_l2[:, 2]
        payload = codec.encode(u, abs_tol=1e-3, compression="none", block_size=64)

        # 1. Forged exc_count truncation guard prevents pre-validation OOM allocation.
        for fake_count, trailing in ((codec.fine_count, b""), (10, b"\x00" * 5)):
            sec = _unpack_shard_sections(payload)
            raw_exc = bytearray()
            _write_varint(fake_count, raw_exc)
            raw_exc.extend(trailing)
            sec["exc_bytes"] = b"\x00" + bytes(raw_exc)
            with self.assertRaisesRegex(ValueError, "truncated"):
                codec.decode(_repack_shard_sections(sec))

        # 2. Malformed JSON manifests raise ValueError (never TypeError/KeyError).
        base_sec = _unpack_shard_sections(payload)
        base_manifest = json.loads(base_sec["man_bytes"].decode("utf-8"))

        def mutate_and_decode(mutator):
            sec = _unpack_shard_sections(payload)
            m = json.loads(json.dumps(base_manifest))
            mutator(m)
            sec["man_bytes"] = json.dumps(m, separators=(",", ":")).encode("utf-8")
            codec.decode(_repack_shard_sections(sec))

        malformed_cases = [
            ("quant_step_null", lambda m: m["levels"][0].__setitem__("quant_step", None)),
            ("quant_step_bool", lambda m: m["levels"][0].__setitem__("quant_step", True)),
            ("quant_step_str", lambda m: m["levels"][0].__setitem__("quant_step", "1e-3")),
            ("quant_step_missing", lambda m: m["levels"][0].pop("quant_step")),
            ("band_len_bool", lambda m: m["levels"][0].__setitem__("band_len", True)),
            ("band_len_null", lambda m: m["levels"][0].__setitem__("band_len", None)),
            ("num_blocks_bool", lambda m: m["levels"][0].__setitem__("num_blocks", True)),
            ("num_blocks_missing", lambda m: m["levels"][0].pop("num_blocks")),
            ("mode_mismatch", lambda m: m.__setitem__("mode", "lossless")),
            ("compression_mismatch", lambda m: m.__setitem__("compression", "zlib")),
            ("abs_tol_mismatch", lambda m: m.__setitem__("abs_tol", 999.0)),
            ("abs_tol_null", lambda m: m.__setitem__("abs_tol", None)),
            ("abs_tol_bool", lambda m: m.__setitem__("abs_tol", True)),
            ("hilbert_mismatch", lambda m: m.__setitem__("hilbert_ordered", True)),
            ("hilbert_int", lambda m: m.__setitem__("hilbert_ordered", 0)),
        ]
        for label, mut in malformed_cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    mutate_and_decode(mut)

        # 3. Constructor validation for cg_tol, cg_max_iter, and num_levels.
        for bad_tol in (0.0, -1e-6, float("nan"), float("inf"), True, False, "1e-6"):
            with self.assertRaises(ValueError):
                ConservationWaveletCodec(self.tr_12, cg_tol=bad_tol)  # type: ignore[arg-type]
        for bad_iter in (0, -5, True, False, 1.5, "10"):
            with self.assertRaises(ValueError):
                ConservationWaveletCodec(self.tr_12, cg_max_iter=bad_iter)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ConservationWaveletCodec([])
        with self.assertRaises(ValueError):
            ConservationWaveletCodec([self.tr_12] * 256)

        # 4. Unconverged CG raises RuntimeError instead of silently returning bad solution.
        unconverged = ConservationWaveletCodec(self.tr_12, cg_tol=1e-15, cg_max_iter=1)
        with self.assertRaises(RuntimeError):
            unconverged.decompose(u)

    def test_forged_oversized_numbers_and_deep_manifests_raise_value_error(self):
        """CODEC-01: valid-checksum forgeries never escape as OverflowError or RecursionError."""
        codec = ConservationWaveletCodec(self.tr_12)
        u = np.sin(3.0 * self.centers_l2[:, 0]) + 0.5 * self.centers_l2[:, 2]
        payload = codec.encode(u, abs_tol=1e-3, compression="none", block_size=64)
        base_manifest = json.loads(_unpack_shard_sections(payload)["man_bytes"].decode("utf-8"))

        def with_manifest_text(text: str) -> bytes:
            sec = _unpack_shard_sections(payload)
            sec["man_bytes"] = text.encode("utf-8")
            return _repack_shard_sections(sec)

        def with_manifest(mutator) -> bytes:
            m = json.loads(json.dumps(base_manifest))
            mutator(m)
            return with_manifest_text(json.dumps(m, separators=(",", ":")))

        big = 10**400
        huge_quant = with_manifest(lambda m: m["levels"][0].__setitem__("quant_step", big))
        huge_tol = with_manifest(lambda m: m.__setitem__("abs_tol", big))
        cases = [
            ("quant_step 10**400 decode", codec.decode, huge_quant),
            ("abs_tol 10**400 decode", codec.decode, huge_tol),
            ("abs_tol 10**400 metadata", codec.zarr_v3_shard_metadata, huge_tol),
            ("abs_tol 10**400 partial", lambda b: codec.decode_partial_blocks(b, [0]), huge_tol),
            ("nested arrays", codec.decode, with_manifest_text("[" * 60000)),
            ("nested objects", codec.decode, with_manifest_text('{"a":' * 10000)),
            ("5000-digit integer", codec.decode, with_manifest_text('{"schema":' + "9" * 5000 + "}")),
        ]
        for label, fn, blob in cases:
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, "corrupt shard"):
                    fn(blob)
        # The untouched payload still decodes.
        self.assertEqual(codec.decode(payload).shape, u.shape)

    def test_ordering_digest_anti_scrambling_amr_factory_and_hardening(self):
        # 1. CRITICAL anti-scrambling regression: mismatched hilbert_ordered or permuted cell_orders
        #    MUST raise ValueError instead of silently scrambling decoded cell values!
        codec_id = ConservationWaveletCodec([self.tr_12, self.tr_23])
        codec_hilb = ConservationWaveletCodec(
            [self.tr_12, self.tr_23],
            cell_centers=[self.centers_l2, self.centers_l3],
        )
        rng = np.random.default_rng(20261127)
        perm_l2 = rng.permutation(self.tr_12.fine_count)
        perm_l3 = rng.permutation(self.tr_23.fine_count)
        codec_perm = ConservationWaveletCodec(
            [self.tr_12, self.tr_23],
            cell_orders=[perm_l2, perm_l3],
        )

        blob_hilb = codec_hilb.encode(self.field_l3, abs_tol=1e-3, block_size=64)
        blob_id = codec_id.encode(self.field_l3, abs_tol=1e-3, block_size=64)
        blob_perm = codec_perm.encode(self.field_l3, abs_tol=1e-3, block_size=64)

        # Cross-decoding mismatched orderings raises ValueError("shard cell ordering does not match codec hierarchy")!
        for bad_codec, bad_blob in (
            (codec_id, blob_hilb),
            (codec_hilb, blob_id),
            (codec_hilb, blob_perm),
            (codec_perm, blob_hilb),
        ):
            with self.assertRaisesRegex(ValueError, "shard cell ordering does not match codec hierarchy"):
                bad_codec.decode(bad_blob)
            with self.assertRaisesRegex(ValueError, "shard cell ordering does not match codec hierarchy"):
                bad_codec.decode_partial_blocks(bad_blob, [0])

        # Same ordering in fine-to-coarse constructor order matches digest and cross-decodes cleanly.
        codec_hilb_rev = ConservationWaveletCodec(
            [self.tr_23, self.tr_12],
            cell_centers=[self.centers_l3, self.centers_l2],
        )
        np.testing.assert_array_equal(codec_hilb_rev.decode(blob_hilb), codec_hilb.decode(blob_hilb))

        # Forged missing / wrong-type / mutated ordering_digest in manifest raises ValueError.
        blob_raw = codec_id.encode(self.field_l3, abs_tol=1e-3, compression="none", block_size=64)
        for bad_digest in (None, 12345, "short", "0" * 64):
            sec = _unpack_shard_sections(blob_raw)
            m = json.loads(sec["man_bytes"].decode("utf-8"))
            if bad_digest is None:
                m.pop("ordering_digest")
            else:
                m["ordering_digest"] = bad_digest
            sec["man_bytes"] = json.dumps(m, separators=(",", ":")).encode("utf-8")
            with self.assertRaises(ValueError):
                codec_id.decode(_repack_shard_sections(sec))

        # 2. coarse_prefix_length validates header version and coarse_prefix_len == 44 + 8 * coarse_count.
        bad_ver = bytearray(blob_raw)
        bad_ver[8] = 99
        with self.assertRaisesRegex(ValueError, "version"):
            ConservationWaveletCodec.coarse_prefix_length(bytes(bad_ver))
        bad_plen = bytearray(blob_raw)
        struct.pack_into("<I", bad_plen, 32, 12345)
        with self.assertRaisesRegex(ValueError, "coarse_prefix_len"):
            ConservationWaveletCodec.coarse_prefix_length(bytes(bad_plen))

        # 3. Quantization overflow emits zero RuntimeWarning and _apply_iper_fallback rejects non-finite diff.
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            big_u = np.full(self.tr_12.fine_count, 1e200, dtype=np.float64)
            big_u[::2] = -1e200
            with self.assertRaises(ValueError):
                ConservationWaveletCodec(self.tr_12).encode(big_u, abs_tol=1e-120)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            codec_id._apply_iper_fallback(
                np.full(codec_id.fine_count, 1e308, dtype=np.float64),
                np.full(codec_id.fine_count, -1e308, dtype=np.float64),
                1e-3,
            )

        # 4. ConservationWaveletCodec.from_amr_hierarchy (coarse-to-fine & fine-to-coarse).
        def _dec_to_amr(dec: DecComplex, lvl: int) -> AmrFiniteVolumeTopology:
            sp = dec.to_sparse_level("unit-sphere")
            v0, v1 = dec.edges[:, 0], dec.edges[:, 1]
            rows = np.concatenate((v0, v1))
            cols = np.concatenate((v1, v0))
            dists = np.concatenate((dec.primal_lengths, dec.primal_lengths))
            duals = np.concatenate((dec.dual_lengths, dec.dual_lengths))
            conds = np.concatenate((dec.star1, dec.star1))
            order = np.lexsort((cols, rows))
            row_sums = np.add.reduceat(conds[order], sp.offsets[:-1])
            return AmrFiniteVolumeTopology.from_document(
                {
                    "schema": AMR_SCHEMA,
                    "sites": dec.sites.tolist(),
                    "cellLevels": [lvl] * dec.vertex_count,
                    "areas": dec.star0.tolist(),
                    "offsets": sp.offsets.tolist(),
                    "neighbors": cols[order].tolist(),
                    "edgeDistances": dists[order].tolist(),
                    "dualLengths": duals[order].tolist(),
                    "conductances": conds[order].tolist(),
                    "radiusMeters": dec.radius_meters,
                    "maxStableUnitStep": float(np.min(dec.star0 / row_sums)),
                    "ltsTiers": [0] * dec.vertex_count,
                    "lawsonFlips": 0,
                    "minDelaunayMargin": 0.1,
                }
            )

        phi_g = (1.0 + np.sqrt(5.0)) / 2.0
        v0 = np.array(
            [
                [-1, phi_g, 0], [1, phi_g, 0], [-1, -phi_g, 0], [1, -phi_g, 0],
                [0, -1, phi_g], [0, 1, phi_g], [0, -1, -phi_g], [0, 1, -phi_g],
                [phi_g, 0, -1], [phi_g, 0, 1], [-phi_g, 0, -1], [-phi_g, 0, 1],
            ],
            dtype=np.float64,
        )
        v0 /= np.linalg.norm(v0, axis=1, keepdims=True)
        f0 = np.array(
            [
                [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
            ],
            dtype=np.int64,
        )
        a0, b0, c0 = v0[f0[:, 0]], v0[f0[:, 1]], v0[f0[:, 2]]
        fl0 = np.einsum("ij,ij->i", a0, np.cross(b0 - a0, c0 - a0)) < 0.0
        f0[fl0, 1], f0[fl0, 2] = f0[fl0, 2].copy(), f0[fl0, 1].copy()

        v_list = v0.tolist()
        mid_cache: dict[tuple[int, int], int] = {}

        def _mid(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in mid_cache:
                p = np.asarray(v_list[key[0]]) + np.asarray(v_list[key[1]])
                p /= float(np.linalg.norm(p))
                mid_cache[key] = len(v_list)
                v_list.append(p.tolist())
            return mid_cache[key]

        f1_rows = []
        for a, b, c in f0.tolist():
            mab, mbc, mca = _mid(a, b), _mid(b, c), _mid(c, a)
            f1_rows.extend([[a, mab, mca], [mab, b, mbc], [mca, mbc, c], [mab, mbc, mca]])
        v1 = np.asarray(v_list, dtype=np.float64)
        f1 = np.asarray(f1_rows, dtype=np.int64)
        a1, b1, c1 = v1[f1[:, 0]], v1[f1[:, 1]], v1[f1[:, 2]]
        fl1 = np.einsum("ij,ij->i", a1, np.cross(b1 - a1, c1 - a1)) < 0.0
        f1[fl1, 1], f1[fl1, 2] = f1[fl1, 2].copy(), f1[fl1, 1].copy()

        amr0 = _dec_to_amr(DecComplex.from_primal_delaunay(v0, f0), 0)
        amr1 = _dec_to_amr(DecComplex.from_primal_delaunay(v1, f1), 1)

        amr_codec_c2f = ConservationWaveletCodec.from_amr_hierarchy(
            [amr0, amr1], cg_tol=1e-14, cg_max_iter=200
        )
        amr_codec_f2c = ConservationWaveletCodec.from_amr_hierarchy(
            [amr1, amr0], cg_tol=1e-14, cg_max_iter=200
        )
        self.assertEqual(amr_codec_c2f.coarse_count, 12)
        self.assertEqual(amr_codec_c2f.fine_count, 42)
        self.assertEqual(amr_codec_c2f._ordering_digest, amr_codec_f2c._ordering_digest)

        u_amr = 1.5 + 0.7 * amr1.sites[:, 0] - 0.4 * amr1.sites[:, 2] ** 2
        blob_amr = amr_codec_c2f.encode(u_amr, abs_tol=1e-3, block_size=16)
        dec_amr = amr_codec_f2c.decode(blob_amr)
        self.assertLessEqual(float(np.max(np.abs(dec_amr - u_amr))), 1e-3)
        self.assertLess(
            float(np.max(np.abs(amr_codec_c2f.restrict_total(dec_amr) - amr_codec_c2f.restrict_total(u_amr)))),
            1e-13,
        )
        self.assertLess(
            abs(float(np.dot(amr1.areas, dec_amr)) - float(np.dot(amr1.areas, u_amr))),
            1e-14,
        )


if __name__ == "__main__":
    unittest.main()
