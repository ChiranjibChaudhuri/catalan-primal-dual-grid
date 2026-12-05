"""End-to-end cross-language Rust <-> Python/CUDA scientific cascade tests.

Verifies the complete integrated stack without SciPy imports (Windows OpenMP-safe
alongside PyTorch CUDA):
1. Live Rust C-ABI FFI (`catalan_dggs_ffi`) -> SmoothCatalan vs SliceDice area
   uniformity, cached conservative remapping + exact adjoint, Rust `CATWSHD1`
   wavelet shard conservation, and 4D SpacetimeKey DuckDB 16-byte BE pruning.
2. Live Rust `mbd --hex-geometry smooth-catalan` CLI -> `snapshot_identity`,
   `FiniteVolumeTopology`, `TransportTopology`, `GeometricTopology` stencils ->
   PyTorch CUDA `TorchFiniteVolumeOperator` + `TorchGaugeVectorConv` +
   Python `ConservationWaveletCodec` (anti-scrambling `ordering_digest` verified).
3. Full GPU/CUDA multi-module scientific pipeline:
   `DecComplex` -> CUDA `TorchDecOperator` TRiSK Williamson-2 shallow-water step
   -> `BenamouBrenierW2Solver(dec)` optimal transport displacement
   -> `SphericalAttentionGeometry.from_dec(dec)` + `TorchS2GaugeRoPEAttention`
      exact SO(2) gauge equivariance on CUDA.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))

import catalan_dggs_gpu as cdg
from catalan_dggs_gpu import (
    BenamouBrenierW2Solver,
    CachedLatLonRemapper,
    CatalanGridInfo,
    CatalanNativeBridge,
    ConservationWaveletCodec,
    ConservativeRemapOperator,
    DecComplex,
    DecodedSpacetimeKeys,
    DuckDBParquetSpacetimeHelper,
    FiniteVolumeTopology,
    GeometricTopology,
    SphericalAttentionGeometry,
    TransportTopology,
    snapshot_identity,
)

try:
    import torch
    from catalan_dggs_gpu import (
        TorchDecOperator,
        TorchFiniteVolumeOperator,
        TorchGaugeVectorConv,
        TorchS2GaugeRoPEAttention,
    )

    HAS_TORCH = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    HAS_TORCH = False
    CUDA_AVAILABLE = False


def _find_mbd() -> Path:
    exe = "mbd.exe" if os.name == "nt" else "mbd"
    for profile in ("release", "debug"):
        cand = ROOT / "target" / profile / exe
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate {exe} under target/{{release,debug}}")


def _run_mbd(*args: str) -> dict:
    mbd = _find_mbd()
    out = subprocess.check_output(
        [str(mbd), *args],
        cwd=str(ROOT),
        text=True,
        encoding="utf-8",
    )
    return json.loads(out)


def _icosahedron_subdivided(steps: int = 2) -> tuple[np.ndarray, np.ndarray]:
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int64,
    )
    for _ in range(steps):
        v_list = verts.tolist()
        mid_cache: dict[tuple[int, int], int] = {}

        def midpoint(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in mid_cache:
                m = np.array(v_list[i]) + np.array(v_list[j])
                m /= np.linalg.norm(m)
                mid_cache[key] = len(v_list)
                v_list.append(m.tolist())
            return mid_cache[key]

        new_faces = []
        for a, b, c in faces:
            ab = midpoint(int(a), int(b))
            bc = midpoint(int(b), int(c))
            ca = midpoint(int(c), int(a))
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        verts = np.asarray(v_list, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)

    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    flip = np.einsum("ij,ij->i", a, np.cross(b - a, c - a)) < 0.0
    faces[flip, 1], faces[flip, 2] = faces[flip, 2].copy(), faces[flip, 1].copy()
    return verts, faces


class SystemCascadeTests(unittest.TestCase):
    def test_01_rust_ffi_smooth_catalan_remapper_codec_and_spacetime(self):
        """Full live Rust FFI cascade: SmoothCatalan -> CachedRemapper -> CATWSHD1 -> 4D DuckDB."""
        bridge = CatalanNativeBridge()
        level = 2
        n_cells = 30 * (4**level) + 2
        ranks = np.arange(n_cells, dtype=np.uint64)

        # 1. SmoothCatalan beats SliceDice on dual-cell area uniformity via live FFI.
        smooth_centers = bridge.smooth_zones_to_centers(ranks, level)
        smooth_areas = bridge.smooth_zone_areas(ranks, level, units="sr")
        slice_areas = bridge.zone_areas(ranks, level, units="sr")
        self.assertAlmostEqual(float(smooth_areas.sum()), 4.0 * math.pi, places=10)
        smooth_cv = float(np.std(smooth_areas) / np.mean(smooth_areas))
        slice_cv = float(np.std(slice_areas) / np.mean(slice_areas))
        self.assertLess(smooth_cv, slice_cv)
        self.assertLess(
            float(smooth_areas.max() / smooth_areas.min()),
            float(slice_areas.max() / slice_areas.min()),
        )

        # SmoothCatalan round-trip point & lon/lat lookup matches ranks exactly.
        roundtrip_xyz = bridge.smooth_points_to_zones(smooth_centers, level)
        np.testing.assert_array_equal(roundtrip_xyz, ranks)
        smooth_info = CatalanGridInfo(level=level, geometry="smooth-catalan", bridge=bridge)
        lon, lat = smooth_info.cell_ids_to_lonlat(ranks)
        roundtrip_ll = smooth_info.lonlat_to_cell_ids(lon, lat)
        np.testing.assert_array_equal(roundtrip_ll, ranks)

        # 2. CachedLatLonRemapper: mass conservation & exact discrete L2 adjointness.
        n_lon, n_lat = 36, 18
        src_xyz, src_areas_2d = cdg.latlon_grid_geometry(n_lon, n_lat)
        src_xyz_flat = src_xyz.reshape(-1, 3)
        src_areas = src_areas_2d.reshape(-1)
        u_src = (
            2.0
            + 0.8 * src_xyz_flat[:, 2]
            + 0.5 * (src_xyz_flat[:, 0] ** 2 - src_xyz_flat[:, 1] ** 2)
        )
        v_tgt = 0.7 - 0.6 * smooth_centers[:, 2] + 0.4 * smooth_centers[:, 0] * smooth_centers[:, 1]
        with bridge.cached_latlon_remapper(n_lon, n_lat, level) as remapper:
            self.assertIsInstance(remapper, CachedLatLonRemapper)
            u_t1 = remapper.apply(u_src, second_order=False)
            u_t2 = remapper.apply(u_src, second_order=True)
            v_adj = remapper.apply_adjoint(v_tgt, reshape_2d=False)
            mass_s = float(np.dot(src_areas, u_src))
            mass_t1 = float(np.dot(slice_areas, u_t1))
            mass_t2 = float(np.dot(slice_areas, u_t2))
            self.assertLess(abs(mass_t1 - mass_s) / abs(mass_s), 1e-13)
            self.assertLess(abs(mass_t2 - mass_s) / abs(mass_s), 1e-13)
            lhs = float(np.dot(slice_areas * u_t1, v_tgt))
            rhs = float(np.dot(src_areas * u_src, v_adj))
            self.assertLess(abs(lhs - rhs) / max(abs(lhs), 1.0), 1e-13)

        # 3. Live Rust CATWSHD1 wavelet codec round-trip (mass conservation + hard L_inf).
        shard = bridge.encode_rust_wavelet_shard(u_t2, coarse_level=0, fine_level=level, abs_tol=1e-3)
        self.assertTrue(shard.startswith(b"CATWSHD1"))
        self.assertTrue(bool(shard[11] & 0x02))  # FLAG_ORDERING_DIGEST set by Rust
        decoded = bridge.decode_rust_wavelet_shard(shard, coarse_level=0, fine_level=level)
        self.assertLessEqual(float(np.max(np.abs(decoded - u_t2))), 1e-3 + 1e-12)
        mass_dec = float(np.dot(slice_areas, decoded))
        self.assertLess(abs(mass_dec - mass_t2) / abs(mass_t2), 1e-14)

        # 4. 4D SpacetimeKey encode -> decode -> DuckDB 16-byte BE row-group pruning.
        sample_ranks = np.array([0, 7, 42, 481], dtype=np.uint64)
        t_steps = np.array([0, 10, 25, 100], dtype=np.uint64)
        z_layers = np.array([0, 1, 2, 3], dtype=np.uint32)
        lo, hi = bridge.spacetime_encode_batch(
            sample_ranks, t_steps, level, z_layers=z_layers, regime=2, z_onset=0
        )
        dec_st = bridge.spacetime_decode_batch(lo, hi)
        self.assertIsInstance(dec_st, DecodedSpacetimeKeys)
        np.testing.assert_array_equal(dec_st.levels, np.full(4, level, dtype=np.uint8))
        np.testing.assert_array_equal(dec_st.ranks_lo, sample_ranks)
        np.testing.assert_array_equal(dec_st.t_steps, t_steps)
        np.testing.assert_array_equal(dec_st.z_layers, z_layers)

        be_keys = sorted(
            int((int(h) << 64) | int(l)).to_bytes(16, "big")
            for l, h in zip(lo, hi)
        )
        # Verify 16-byte big-endian endpoints work directly in prune_parquet_row_groups.
        row_groups = [
            (be_keys[0], be_keys[1]),
            (be_keys[2], be_keys[3]),
        ]
        keep = DuckDBParquetSpacetimeHelper.prune_parquet_row_groups(
            row_groups, [(be_keys[2], be_keys[3])]
        )
        self.assertEqual(keep, [1])

    def test_02_mbd_smooth_catalan_stencils_to_gpu_and_wavelet_codec(self):
        """Real Rust `mbd --hex-geometry smooth-catalan` -> Python/CUDA FV, Gauge, Wavelet Codec."""
        info_doc = _run_mbd("--hex-geometry", "smooth-catalan", "info")
        snap_doc = _run_mbd("--hex-geometry", "smooth-catalan", "configuration-snapshot")
        self.assertEqual(snap_doc["hexGeometry"], "smooth-catalan")
        snap_hex = snapshot_identity(snap_doc)[0]
        self.assertEqual(f"urn:samavati-mbd:1:{snap_hex}", info_doc["dggrs"])

        fv_doc = _run_mbd("--hex-geometry", "smooth-catalan", "finite-volume-stencil", "2")
        tr_doc = _run_mbd("--hex-geometry", "smooth-catalan", "transport-stencil", "2")
        g01_doc = _run_mbd(
            "--hex-geometry", "smooth-catalan", "geometric-stencil", "0", "--relation", "children"
        )
        g12_doc = _run_mbd(
            "--hex-geometry", "smooth-catalan", "geometric-stencil", "1", "--relation", "children"
        )

        fv = FiniteVolumeTopology.from_document(fv_doc)
        tr = TransportTopology.from_document(tr_doc)
        g01 = GeometricTopology.from_document(g01_doc)
        g12 = GeometricTopology.from_document(g12_doc)
        self.assertEqual(fv.output_count, 482)
        self.assertEqual(tr.output_count, 482)

        # Python ConservationWaveletCodec built directly from SmoothCatalan geometric stencils.
        tr1_doc = _run_mbd("--hex-geometry", "smooth-catalan", "transport-stencil", "1")
        tr1 = TransportTopology.from_document(tr1_doc)
        tp01 = cdg.TransferPair(g01)
        tp12 = cdg.TransferPair(g12)
        codec_hilb = ConservationWaveletCodec([tp01, tp12], cell_centers=[tr1.input_centers, tr.input_centers])
        codec_id = ConservationWaveletCodec([tp01, tp12])
        centers = tr.input_centers
        field = 1.5 + 0.7 * centers[:, 2] + 0.4 * (centers[:, 0] ** 2 - centers[:, 1] ** 2)
        shard = codec_hilb.encode(field, abs_tol=1e-3, block_size=64)
        recon = codec_hilb.decode(shard)
        self.assertLessEqual(float(np.max(np.abs(recon - field))), 1e-3 + 1e-12)
        mass_orig = float(np.dot(fv.output_areas, field))
        mass_rec = float(np.dot(fv.output_areas, recon))
        self.assertLess(abs(mass_rec - mass_orig) / abs(mass_orig), 1e-14)
        # Anti-scrambling: decoding Hilbert-ordered shard with non-Hilbert codec MUST raise ValueError.
        with self.assertRaises(ValueError):
            codec_id.decode(shard)

        if HAS_TORCH:
            device = "cuda" if CUDA_AVAILABLE else "cpu"
            op_fv = TorchFiniteVolumeOperator(fv, device=device, dtype=torch.float64)
            u0 = torch.tensor(field, device=device, dtype=torch.float64).unsqueeze(0).unsqueeze(-1)
            dt = 0.25 * op_fv.max_stable_step
            u1 = op_fv.diffuse(u0, dt=dt)
            w = torch.tensor(fv.output_areas, device=device, dtype=torch.float64)
            m0 = float((u0[0, :, 0] * w).sum().item())
            m1 = float((u1[0, :, 0] * w).sum().item())
            self.assertLess(abs(m1 - m0) / abs(m0), 1e-14)

            gconv = TorchGaugeVectorConv(tr, 2, 2, device=device, dtype=torch.float64)
            vec_in = torch.randn(1, tr.output_count, 2, 2, device=device, dtype=torch.float64)
            vec_out = gconv(vec_in)
            self.assertEqual(tuple(vec_out.shape), (1, tr.output_count, 2, 2))
            self.assertTrue(bool(torch.isfinite(vec_out).all().item()))

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for GPU DEC/OT/Attention cascade")
    def test_03_full_cuda_dec_trisk_to_ot_and_gauge_attention_pipeline(self):
        """End-to-end GPU pipeline: DecComplex -> CUDA TRiSK W2 -> W2 OT -> S2-Gauge-RoPE."""
        device = "cuda" if CUDA_AVAILABLE else "cpu"
        verts, faces = _icosahedron_subdivided(steps=2)  # V=162, E=480, F=320
        dec = DecComplex.from_primal_delaunay(verts, faces, radius_meters=6_371_007.180_918_474)

        # 1. Differentiable CUDA TRiSK Williamson-2 rotating shallow-water rollout.
        op = TorchDecOperator(dec, device=device, dtype=torch.float64)
        R = dec.radius_meters
        omega = 7.29212e-5
        gravity = 9.80616
        u0_speed = 2.0 * math.pi * R / (12.0 * 86_400.0)
        h0_depth = 2.94e4 / gravity
        h_np, u_np = dec.williamson2_state(R, omega, gravity, u0_speed, h0_depth, alpha_rad=0.0)
        h_t = torch.tensor(h_np, device=device, dtype=torch.float64, requires_grad=True)
        u_t = torch.tensor(u_np, device=device, dtype=torch.float64, requires_grad=True)
        d0 = op.trisk_diagnostics(h_t.detach(), u_t.detach(), omega=omega, gravity=gravity)
        h1, u1 = op.trisk_step_rk4(h_t, u_t, dt=600.0, omega=omega, gravity=gravity)
        h2, u2 = op.trisk_step_rk4(h1, u1, dt=600.0, omega=omega, gravity=gravity)
        d2 = op.trisk_diagnostics(h2.detach(), u2.detach(), omega=omega, gravity=gravity)

        mass_drift = abs(float(d2["total_mass"]) - float(d0["total_mass"])) / abs(float(d0["total_mass"]))
        energy_drift = abs(float(d2["total_energy"]) - float(d0["total_energy"])) / abs(float(d0["total_energy"]))
        cor_work = abs(float(d2["coriolis_work"])) / (float(d0["total_energy"]) * omega)
        self.assertLess(mass_drift, 1e-14)
        self.assertLess(energy_drift, 1e-8)
        self.assertLess(cor_work, 1e-14)

        # Verify backpropagation through 2 nonlinear TRiSK RK4 steps on CUDA.
        loss = (h2 * h2).mean() + (u2 * u2).mean()
        loss.backward()
        self.assertTrue(bool(torch.isfinite(h_t.grad).all().item()))
        self.assertTrue(bool(torch.isfinite(u_t.grad).all().item()))
        self.assertGreater(float(h_t.grad.abs().max().item()), 0.0)

        # 2. Direct DecComplex -> BenamouBrenierW2Solver optimal transport on evolved density.
        h0_pos = h_np / float(np.dot(dec.star0, h_np))
        h2_np = h2.detach().cpu().numpy()
        p0 = np.exp(2.0 * dec.sites[:, 2])
        p0 /= float(np.dot(dec.star0, p0))
        p1 = np.exp(2.0 * (0.8 * dec.sites[:, 2] + 0.6 * dec.sites[:, 0]))
        p1 /= float(np.dot(dec.star0, p1))
        w2_solver = BenamouBrenierW2Solver(dec, num_time_steps=6)
        w2_res = w2_solver.solve(p0, p1, max_iter=150, tol=1e-5)
        self.assertTrue(math.isfinite(w2_res.distance) and w2_res.distance > 0.0)
        self.assertLess(w2_res.mass_error, 1e-12)
        h2_pos = h2_np / float(np.dot(dec.star0, h2_np))
        w2_self = w2_solver.solve(h0_pos, h2_pos, max_iter=80, tol=1e-5)
        self.assertTrue(math.isfinite(w2_self.distance) and w2_self.distance < 0.05)

        # 3. Direct DecComplex -> SphericalAttentionGeometry.from_dec -> CUDA S2-Gauge-RoPE SO(2) equivariance.
        geom = SphericalAttentionGeometry.from_dec(dec, include_adjacency=True)
        self.assertEqual(geom.centers.shape[0], dec.vertex_count)
        attn = TorchS2GaugeRoPEAttention(
            geom, embed_dim=16, num_heads=4, spin=1, device=device, dtype=torch.float64, seed=2026
        )
        attn.eval()
        rng = np.random.default_rng(2026)
        x = torch.tensor(rng.normal(size=(1, dec.vertex_count, 16, 2)), device=device, dtype=torch.float64)
        out = attn(x)

        # Apply random per-cell local frame gauge rotation theta_i in SO(2) (spin=1).
        theta = rng.uniform(-math.pi, math.pi, size=(dec.vertex_count,))
        c, s = np.cos(theta), np.sin(theta)
        e1_rot = c[:, None] * geom.frames[:, 0, :] + s[:, None] * geom.frames[:, 1, :]
        e2_rot = -s[:, None] * geom.frames[:, 0, :] + c[:, None] * geom.frames[:, 1, :]
        frames_rot = np.stack([e1_rot, e2_rot], axis=1)
        geom_rot = SphericalAttentionGeometry.from_dec(dec, frames=frames_rot, include_adjacency=True)

        ct = torch.tensor(c, device=device, dtype=torch.float64)[None, :, None]
        st = torch.tensor(s, device=device, dtype=torch.float64)[None, :, None]

        def rotate_spin1(t: torch.Tensor) -> torch.Tensor:
            re, im = t[..., 0], t[..., 1]
            out_re = ct * re + st * im
            out_im = -st * re + ct * im
            return torch.stack([out_re, out_im], dim=-1)

        out_rot = attn(rotate_spin1(x), geom=geom_rot)
        out_expected = rotate_spin1(out)
        self.assertLess(float((out_rot - out_expected).abs().max().item()), 1e-12)

    def test_04_top_level_exports_and_conservative_remap_operator_schema(self):
        """Top-level lazy re-exports stay host-clean and ConservativeRemapOperator validates schema."""
        for sym in (
            "ConservativeRemapOperator",
            "CachedLatLonRemapper",
            "DecodedSpacetimeKeys",
            "REMAP_SCHEMA",
            "snapshot_identity",
            "zcdp_rho_from_eps_delta",
            "eps_from_zcdp_rho_delta",
            "geodesic_distances",
            "voronoi_polygons_from_centers",
            "project_nonneg_simplex",
        ):
            self.assertIn(sym, cdg.__all__)
            self.assertIsNotNone(getattr(cdg, sym))

        # Construct a valid 2-cell -> 2-cell mass-adjoint conservative remapper JSON document.
        half = 2.0 * math.pi
        doc = {
            "schema": cdg.REMAP_SCHEMA,
            "sourceName": "unit-src",
            "targetName": "unit-tgt",
            "sourceCount": 2,
            "targetCount": 2,
            "overlapCount": 4,
            "areaUnits": "steradians",
            "sourceAreas": [half, half],
            "targetAreas": [half, half],
            "sourceCenters": [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
            "targetCenters": [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            "rOffsets": [0, 2, 4],
            "rIndices": [0, 1, 0, 1],
            "rOverlaps": [0.5 * half, 0.5 * half, 0.5 * half, 0.5 * half],
            "rBalancedOverlaps": [0.5 * half, 0.5 * half, 0.5 * half, 0.5 * half],
            "rWeights": [0.5, 0.5, 0.5, 0.5],
            "pOffsets": [0, 2, 4],
            "pIndices": [0, 1, 0, 1],
            "pWeights": [0.5, 0.5, 0.5, 0.5],
        }
        op = ConservativeRemapOperator.from_document(doc)
        u = np.array([3.0, 7.0], dtype=np.float64)
        np.testing.assert_allclose(op.remap_first_order(u), np.array([5.0, 5.0]), atol=1e-14)
        np.testing.assert_allclose(op.remap_adjoint(u), np.array([5.0, 5.0]), atol=1e-14)


if __name__ == "__main__":
    unittest.main()
