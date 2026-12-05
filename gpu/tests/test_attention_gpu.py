"""Host + PyTorch CUDA verification tests for `catalan_dggs_gpu.attention`.

Covers:
  1. Host-only import isolation (`torch`, `tinygrad`, `scipy` NOT imported).
  2. Exact local SO(2) gauge equivariance across `spin in {0, 1, 2, 3}` on Catalan A4 L1/L2
     (FP64 < 1e-12, FP32 < 1e-5 on CUDA), plus dense/block-tiled/sparse-local/SDPA parity.
  3. Exact global SO(3) rotation equivariance/invariance including rotating a vortex directly
     over the North Pole with fresh canonical frames (zero pole artifacts).
  4. `ConservativeAmrTokenizer` on a localized tropical cyclone at Catalan A4 L2->L3 and
     3-level L1->L2->L3: exact mass conservation (< 1e-14), exact 4*pi area closure (< 1e-13),
     > 3x token compression, and strictly lower reconstruction L2 error than uniform coarse
     at the same or fewer tokens.
  5. `TorchAmrViTBlock` CUDA forward, autograd backward + finite-difference check, end-to-end
     integral conservation, `.to()/.float()/.double()`, strict validation, and zero warnings.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import unittest
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))

from catalan_dggs_gpu.amr import AmrFiniteVolumeTopology
from catalan_dggs_gpu.dec import DecComplex
from catalan_dggs_gpu.attention import (
    ANTIPODAL_DOT_TOLERANCE,
    CANONICAL_FRAME_POLICY,
    ConservativeAmrTokenizer,
    SphericalAttentionGeometry,
    TokenizedField,
)
from catalan_dggs_gpu.geometric import GeometricTopology
from catalan_dggs_gpu.metric import FiniteVolumeTopology
from catalan_dggs_gpu.multigrid import TransferPair
from catalan_dggs_gpu.transport import TransportTopology

try:
    import torch
    from catalan_dggs_gpu.attention import TorchAmrViTBlock, TorchS2GaugeRoPEAttention

    HAS_TORCH = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    HAS_TORCH = False
    CUDA_AVAILABLE = False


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
    raise FileNotFoundError("mbd binary not found; build with `cargo build --release --bin mbd`")


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs[None, :]
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


def _rotation_x_to_north_pole() -> np.ndarray:
    """Exact SO(3) rotation mapping (1, 0, 0) -> (0, 0, 1) (equator directly to North Pole)."""
    return np.array(
        [
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )


def _icosahedron_amr_topology() -> AmrFiniteVolumeTopology:
    """Build a valid 12-cell regular icosahedron `AmrFiniteVolumeTopology` in pure NumPy."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    sites = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    sites /= np.linalg.norm(sites, axis=1, keepdims=True)
    n = len(sites)
    # Regular icosahedron geometry: every vertex has 5 nearest neighbors at angle acos(1/sqrt(5)).
    edge_angle = math.acos(1.0 / math.sqrt(5.0))
    # Dual pentagon edge length = spherical angle between adjacent face centers = acos(sqrt(5)/3).
    dual_len = math.acos(math.sqrt(5.0) / 3.0)
    cond = dual_len / edge_angle
    area = 4.0 * math.pi / n

    offsets = [0]
    neighbors: list[int] = []
    dists: list[float] = []
    duals: list[float] = []
    conds: list[float] = []
    dots = sites @ sites.T
    for i in range(n):
        nbrs = np.flatnonzero((dots[i] > 0.3) & (dots[i] < 0.99))
        for j in nbrs.tolist():
            d_ij = 2.0 * math.atan2(
                float(np.linalg.norm(sites[i] - sites[j])),
                float(np.linalg.norm(sites[i] + sites[j])),
            )
            neighbors.append(j)
            dists.append(d_ij)
            duals.append(dual_len)
            conds.append(dual_len / d_ij)
        offsets.append(len(neighbors))

    row_sums = np.add.reduceat(np.asarray(conds, dtype=np.float64), np.asarray(offsets[:-1], dtype=np.int64))
    max_step = float(np.min(np.full(n, area, dtype=np.float64) / row_sums))
    doc = {
        "schema": "catalan-amr-finite-volume-v1",
        "sites": sites.tolist(),
        "cellLevels": [0] * n,
        "areas": [area] * n,
        "offsets": offsets,
        "neighbors": neighbors,
        "edgeDistances": dists,
        "dualLengths": duals,
        "conductances": conds,
        "radiusMeters": 6_371_007.180_918_474,
        "maxStableUnitStep": max_step,
        "ltsTiers": [0] * n,
        "lawsonFlips": 0,
        "minDelaunayMargin": 0.2,
    }
    return AmrFiniteVolumeTopology.from_document(doc)


def _tropical_cyclone_field(centers: np.ndarray) -> np.ndarray:
    """Localized intense tropical cyclone + spiral rainbands + smooth planetary background on S^2."""
    eye = np.array([0.6, 0.55, 0.5809475019311126], dtype=np.float64)
    eye /= np.linalg.norm(eye)
    theta = 2.0 * np.arctan2(
        np.linalg.norm(centers - eye[None, :], axis=1),
        np.linalg.norm(centers + eye[None, :], axis=1),
    )
    # Local tangent angle around cyclone eye for realistic spiral rainbands.
    axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e1 = axis - np.dot(axis, eye) * eye
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(eye, e1)
    phi = np.arctan2(centers @ e2, centers @ e1)

    r_eye = 0.095
    eye_drop = -1.5 * np.exp(-0.5 * (theta / r_eye) ** 2)
    eyewall_ring = 0.95 * np.exp(-0.5 * ((theta - 0.13) / 0.055) ** 2) * (1.0 + 0.35 * np.cos(2.0 * phi - 9.0 * theta))
    background = 1.0 + 0.04 * centers[:, 2] + 0.02 * centers[:, 0] * centers[:, 1]
    return background + eye_drop + eyewall_ring


def _vortex_tangent_vector_3d(centers: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Smooth physical swirling vortex tangent vector field V(x) in T_x S^2 around `core`."""
    core_u = core / np.linalg.norm(core)
    theta = 2.0 * np.arctan2(
        np.linalg.norm(centers - core_u[None, :], axis=1),
        np.linalg.norm(centers + core_u[None, :], axis=1),
    )
    # Tangent swirl direction: core x x (strictly orthogonal to x!).
    swirl = np.cross(core_u[None, :], centers)
    # Radial profile peaking near r = 0.45 rad, smooth at core and antipode.
    profile = 3.0 * np.exp(-((theta - 0.45) / 0.35) ** 2) + 0.4 * np.cos(theta)
    return swirl * profile[:, None]


def _rotate_spin_k(x: "torch.Tensor", angles: "torch.Tensor", spin: int) -> "torch.Tensor":
    """Apply spin-k local gauge transformation R(-k * angles) to `[B, N, C, 2]`."""
    c = torch.cos(-spin * angles)[None, :, None]
    s = torch.sin(-spin * angles)[None, :, None]
    return torch.stack((c * x[..., 0] - s * x[..., 1], s * x[..., 0] + c * x[..., 1]), dim=-1)


class TestAttentionGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mbd = _find_mbd()
        cls.transport_l1 = TransportTopology.from_native(mbd, 1, grid_args=GRID_ARGS)
        cls.transport_l2 = TransportTopology.from_native(mbd, 2, grid_args=GRID_ARGS)
        cls.transport_l3 = TransportTopology.from_native(mbd, 3, grid_args=GRID_ARGS)
        cls.fv_l1 = FiniteVolumeTopology.from_native(mbd, 1, grid_args=GRID_ARGS)
        cls.fv_l2 = FiniteVolumeTopology.from_native(mbd, 2, grid_args=GRID_ARGS)
        cls.fv_l3 = FiniteVolumeTopology.from_native(mbd, 3, grid_args=GRID_ARGS)
        cls.geo_l1_l2 = GeometricTopology.from_native(mbd, 1, relation="children", grid_args=GRID_ARGS)
        cls.geo_l2_l3 = GeometricTopology.from_native(mbd, 2, relation="children", grid_args=GRID_ARGS)
        cls.tr_l1_l2 = TransferPair(cls.geo_l1_l2)
        cls.tr_l2_l3 = TransferPair(cls.geo_l2_l3)
        cls.geom_l1 = SphericalAttentionGeometry.from_transport(cls.transport_l1, cls.fv_l1.output_areas)
        cls.geom_l2 = SphericalAttentionGeometry.from_transport(cls.transport_l2, cls.fv_l2.output_areas)
        cls.device = "cuda" if CUDA_AVAILABLE else "cpu"

    def test_01_host_only_import_isolation(self):
        """Importing and executing host attention geometry & tokenizer must NEVER import torch/tinygrad/scipy."""
        code = (
            "import sys, math, numpy as np; "
            f"sys.path.insert(0, {str(ROOT / 'gpu')!r}); "
            "from catalan_dggs_gpu.attention import ("
            "SphericalAttentionGeometry, ConservativeAmrTokenizer, TokenizedField, "
            "CANONICAL_FRAME_POLICY, ANTIPODAL_DOT_TOLERANCE"
            "); "
            "assert 'torch' not in sys.modules, 'torch leaked on host import'; "
            "assert 'tinygrad' not in sys.modules, 'tinygrad leaked on host import'; "
            "assert 'scipy' not in sys.modules, 'scipy leaked on host import'; "
            "phi = (1.0 + math.sqrt(5.0)) / 2.0; "
            "pts = np.array([[-1,phi,0],[1,phi,0],[-1,-phi,0],[1,-phi,0],"
            "[0,-1,phi],[0,1,phi],[0,-1,-phi],[0,1,-phi],"
            "[phi,0,-1],[phi,0,1],[-phi,0,-1],[-phi,0,1]], dtype=np.float64); "
            "pts /= np.linalg.norm(pts, axis=1, keepdims=True); "
            "areas = np.full(12, 4.0 * math.pi / 12.0, dtype=np.float64); "
            "g = SphericalAttentionGeometry(pts, areas); "
            "assert g.frame_policy == CANONICAL_FRAME_POLICY; "
            "assert int(g.antipodal_mask.sum()) == 12; "
            "g_reg = g.regauge(np.linspace(-1.0, 1.0, 12)); "
            "g_rot = g.rotate_global(np.array([[0.,0.,-1.],[0.,1.,0.],[1.,0.,0.]])); "
            "c2, s2 = g_reg.spin_rotors(2); "
            "assert np.allclose(c2, c2.T, atol=1e-15) and np.allclose(s2, -s2.T, atol=1e-15); "
            "assert 'torch' not in sys.modules and 'tinygrad' not in sys.modules and 'scipy' not in sys.modules"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_02_geometry_properties_and_local_so2_gauge_equivariance(self):
        """Exact pairwise geometry invariants + spin in {0, 1, 2, 3} local SO(2) gauge equivariance on L1/L2."""
        for tr, geom in ((self.transport_l1, self.geom_l1), (self.transport_l2, self.geom_l2)):
            n = geom.cell_count
            # Exact 1-ring parity with TransportTopology.rotations.
            for row, deg, rot_row in zip(tr.stencil.indices, tr.stencil.degrees, tr.rotations):
                i = int(row[0])
                for slot in range(int(deg)):
                    j = int(row[slot + 1])
                    r_ref = rot_row[slot]
                    self.assertAlmostEqual(float(geom.transport_cos[i, j]), float(r_ref[0, 0]), places=12)
                    self.assertAlmostEqual(float(geom.transport_sin[i, j]), float(r_ref[1, 0]), places=12)

            # Exact reciprocity, unit norm, diagonal identity, and centrosymmetric antipodal detection.
            np.testing.assert_allclose(geom.transport_cos, geom.transport_cos.T, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(geom.transport_sin, -geom.transport_sin.T, atol=1e-15, rtol=0.0)
            np.testing.assert_allclose(np.diag(geom.transport_cos), 1.0, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(np.diag(geom.transport_sin), 0.0, atol=0.0, rtol=0.0)
            self.assertEqual(int(geom.antipodal_mask.sum()), n)
            valid = ~geom.antipodal_mask
            np.testing.assert_allclose(
                geom.transport_cos[valid] ** 2 + geom.transport_sin[valid] ** 2, 1.0, atol=1e-14, rtol=0.0
            )
            np.testing.assert_allclose(geom.geodesic_angles[geom.antipodal_mask], math.pi, atol=1e-12, rtol=0.0)
            self.assertEqual(float(np.max(np.abs(np.diag(geom.geodesic_angles)))), 0.0)

        # Verify geodesic angle precision near 0 and pi (1e-9 rad and pi - 1e-9 rad).
        eps = 1e-9
        pts_ext = np.array(
            [
                [1.0, 0.0, 0.0],
                [math.cos(eps), math.sin(eps), 0.0],
                [-math.cos(eps), math.sin(eps), 0.0],
                [-1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        g_ext = SphericalAttentionGeometry(pts_ext, np.ones(4, dtype=np.float64))
        self.assertAlmostEqual(float(g_ext.geodesic_angles[0, 1]), eps, delta=1e-15)
        self.assertAlmostEqual(float(g_ext.geodesic_angles[0, 2]), math.pi - eps, delta=1e-14)
        self.assertTrue(bool(g_ext.antipodal_mask[0, 3]))
        self.assertAlmostEqual(float(g_ext.geodesic_angles[0, 3]), math.pi, delta=1e-15)

        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")

        dev = self.device
        rng = np.random.default_rng(2026)

        # Test exact local SO(2) gauge equivariance across spin in {0, 1, 2, 3} on Catalan A4 L1 & L2!
        for label, geom in (("L1", self.geom_l1), ("L2", self.geom_l2)):
            angles_np = rng.uniform(-math.pi, math.pi, size=geom.cell_count)
            geom_reg = geom.regauge(angles_np)
            for dtype, max_tol in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
                angles_t = torch.as_tensor(angles_np, dtype=dtype, device=dev)
                for spin in (0, 1, 2, 3):
                    attn1 = TorchS2GaugeRoPEAttention(
                        geom, embed_dim=16, num_heads=4, spin=spin, area_weighted=True,
                        device=dev, dtype=dtype, seed=17 + spin,
                    )
                    attn2 = TorchS2GaugeRoPEAttention(
                        geom_reg, embed_dim=16, num_heads=4, spin=spin, area_weighted=True,
                        device=dev, dtype=dtype, seed=17 + spin,
                    )
                    gen = torch.Generator(device="cpu").manual_seed(100 + spin)
                    x = torch.randn(2, geom.cell_count, 16, 2, generator=gen, dtype=torch.float64).to(
                        device=dev, dtype=dtype
                    )
                    x_rot = _rotate_spin_k(x, angles_t, spin)

                    y1, w1 = attn1(x, return_attention_weights=True)
                    y2, w2 = attn2(x_rot, return_attention_weights=True)
                    y1_rot = _rotate_spin_k(y1, angles_t, spin)

                    rel_err = float(
                        torch.linalg.norm(y2 - y1_rot).item() / max(torch.linalg.norm(y1_rot).item(), 1e-30)
                    )
                    w_err = float((w2 - w1).abs().max().item())
                    self.assertLess(
                        rel_err,
                        max_tol,
                        f"{label} {dtype} spin-{spin} local SO(2) gauge equivariance rel_err={rel_err:.3e}",
                    )
                    self.assertLess(
                        w_err,
                        max_tol,
                        f"{label} {dtype} spin-{spin} attention weight invariance err={w_err:.3e}",
                    )

        # Verify exact parity across dense, query-block-tiled, sparse-local, and SDPA modes!
        kh2 = self.geom_l1.k_hop_mask(2)
        gen = torch.Generator(device="cpu").manual_seed(77)
        x_vec = torch.randn(2, self.geom_l1.cell_count, 16, 2, generator=gen, dtype=torch.float64).to(dev)
        a_dense = TorchS2GaugeRoPEAttention(
            self.geom_l1, 16, 4, spin=1, k_hop_mask=kh2, mode="dense", device=dev, dtype=torch.float64, seed=5
        )
        a_tiled = TorchS2GaugeRoPEAttention(
            self.geom_l1, 16, 4, spin=1, k_hop_mask=kh2, mode="dense", block_size=31,
            device=dev, dtype=torch.float64, seed=5,
        )
        a_sparse = TorchS2GaugeRoPEAttention(
            self.geom_l1, 16, 4, spin=1, k_hop_mask=kh2, mode="sparse_local", device=dev, dtype=torch.float64, seed=5
        )
        y_dense = a_dense(x_vec)
        y_tiled = a_tiled(x_vec)
        y_sparse = a_sparse(x_vec)
        self.assertLess(float((y_tiled - y_dense).abs().max().item()), 1e-14)
        self.assertLess(float((y_sparse - y_dense).abs().max().item()), 1e-13)

        # Scalar spin=0 SDPA vs dense parity (also with max_angle_rad cutoff!).
        x_sc = torch.randn(2, self.geom_l1.cell_count, 16, generator=gen, dtype=torch.float64).to(dev)
        s_dense = TorchS2GaugeRoPEAttention(
            self.geom_l1, 16, 4, spin=0, max_angle_rad=0.9, mode="dense", device=dev, dtype=torch.float64, seed=9
        )
        s_sdpa = TorchS2GaugeRoPEAttention(
            self.geom_l1, 16, 4, spin=0, max_angle_rad=0.9, mode="sdpa", device=dev, dtype=torch.float64, seed=9
        )
        s_sparse = TorchS2GaugeRoPEAttention(
            self.geom_l1, 16, 4, spin=0, max_angle_rad=0.9, mode="sparse_local",
            device=dev, dtype=torch.float64, seed=9,
        )
        ys_d = s_dense(x_sc)
        ys_sdpa = s_sdpa(x_sc)
        ys_sp = s_sparse(x_sc)
        self.assertLess(float((ys_sdpa - ys_d).abs().max().item()), 1e-13)
        self.assertLess(float((ys_sp - ys_d).abs().max().item()), 1e-13)

        # Verify full TorchAmrViTBlock local SO(2) gauge equivariance for spin in {1, 2}!
        angles_l1 = rng.uniform(-math.pi, math.pi, size=self.geom_l1.cell_count)
        geom_l1_reg = self.geom_l1.regauge(angles_l1)
        angles_l1_t = torch.as_tensor(angles_l1, dtype=torch.float64, device=dev)
        for spin in (1, 2):
            blk = TorchAmrViTBlock(16, 4, spin=spin, mlp_ratio=2.0, device=dev, dtype=torch.float64, seed=31)
            yb1 = blk(x_vec, self.geom_l1)
            yb2 = blk(_rotate_spin_k(x_vec, angles_l1_t, spin), geom_l1_reg)
            yb1_rot = _rotate_spin_k(yb1, angles_l1_t, spin)
            rel_b = float(torch.linalg.norm(yb2 - yb1_rot).item() / max(torch.linalg.norm(yb1_rot).item(), 1e-30))
            self.assertLess(rel_b, 1e-12, f"TorchAmrViTBlock spin-{spin} gauge equivariance err={rel_b:.3e}")

    def test_03_global_so3_rotation_equivariance_over_north_pole(self):
        """Exact global SO(3) equivariance/invariance including rotating a vortex directly over the North Pole."""
        # Also verify SphericalAttentionGeometry.from_amr on a valid icosahedral AMR topology.
        amr_ico = _icosahedron_amr_topology()
        g_amr = SphericalAttentionGeometry.from_amr(amr_ico)
        self.assertEqual(g_amr.cell_count, 12)
        self.assertTrue(g_amr.has_adjacency)
        self.assertEqual(int(g_amr.k_hop_mask(1).sum()), 12 * 6)

        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")

        dev = self.device
        geom = self.geom_l2  # Catalan A4 L2 (482 cells)
        rot_north = _rotation_x_to_north_pole()
        rot_rand = _random_so3(2027)

        # Build physical equatorial vortex vector field (multi-channel) and scalar vorticity field.
        core_eq = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v3d_base = _vortex_tangent_vector_3d(geom.centers, core_eq)  # [N, 3]
        # Build C=8 distinct physical tangent channels by combining orthogonal vortex cores.
        cores = [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.8, 0.6, 0.0]),
            np.array([0.7, -0.5, 0.5099019513592785]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.3, 0.4, 0.8660254037844386]),
            np.array([-0.6, 0.8, 0.0]),
            np.array([0.5, 0.5, math.sqrt(0.5)]),
            np.array([0.9, -0.3, 0.31622776601683794]),
        ]
        v3d_ch = np.stack([_vortex_tangent_vector_3d(geom.centers, c) for c in cores], axis=1)  # [N, 8, 3]
        # Scalar channels from spherical distance to each vortex core (strictly SO(3) scalar fields!).
        s_ch = np.stack(
            [
                np.exp(-2.0 * (1.0 - geom.centers @ (c / np.linalg.norm(c))))
                for c in cores
            ],
            axis=1,
        )  # [N, 8]

        for rot_name, G in (("north_pole", rot_north), ("random_so3", rot_rand)):
            # Confirm the North Pole rotation actually places the vortex core right at (0, 0, 1)!
            if rot_name == "north_pole":
                np.testing.assert_allclose(G @ core_eq, np.array([0.0, 0.0, 1.0]), atol=1e-15)

            geom_co = geom.rotate_global(G)
            # Fresh canonical least-aligned-axis-v1 frames at the rotated sites (independent local gauges at North Pole!).
            geom_canon_rot = SphericalAttentionGeometry(geom.centers @ G.T, geom.areas)

            # Rotate 3D tangent vectors physically: V'_3d(G x) = G V_3d(x).
            v3d_rot = np.einsum("ab,ncb->nca", G, v3d_ch)
            # Project onto local tangent frames: [N, C, 2]
            v_orig_loc = np.einsum("nkd,ncd->nck", geom.frames, v3d_ch)
            v_co_loc = np.einsum("nkd,ncd->nck", geom_co.frames, v3d_rot)
            v_canon_loc = np.einsum("nkd,ncd->nck", geom_canon_rot.frames, v3d_rot)

            for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
                # 1. Spin-0 scalar SO(3) invariance!
                a0_orig = TorchS2GaugeRoPEAttention(geom, 8, 4, spin=0, device=dev, dtype=dtype, seed=41)
                a0_rot = TorchS2GaugeRoPEAttention(geom_canon_rot, 8, 4, spin=0, device=dev, dtype=dtype, seed=41)
                s_t = torch.as_tensor(s_ch[None, :, :], dtype=dtype, device=dev)
                y0_orig = a0_orig(s_t)
                y0_rot = a0_rot(s_t)
                rel0 = float(
                    torch.linalg.norm(y0_rot - y0_orig).item() / max(torch.linalg.norm(y0_orig).item(), 1e-30)
                )
                self.assertLess(rel0, tol, f"{rot_name} {dtype} scalar SO(3) invariance rel_err={rel0:.3e}")

                # 2. Spin-1 vector SO(3) equivariance — BOTH co-rotating AND fresh canonical frames over North Pole!
                a1_orig = TorchS2GaugeRoPEAttention(geom, 8, 4, spin=1, device=dev, dtype=dtype, seed=42)
                a1_co = TorchS2GaugeRoPEAttention(geom_co, 8, 4, spin=1, device=dev, dtype=dtype, seed=42)
                a1_canon = TorchS2GaugeRoPEAttention(geom_canon_rot, 8, 4, spin=1, device=dev, dtype=dtype, seed=42)

                x_orig = torch.as_tensor(v_orig_loc[None, ...], dtype=dtype, device=dev)
                x_co = torch.as_tensor(v_co_loc[None, ...], dtype=dtype, device=dev)
                x_canon = torch.as_tensor(v_canon_loc[None, ...], dtype=dtype, device=dev)

                y1_orig = a1_orig(x_orig)[0].detach().cpu().numpy().astype(np.float64)  # [N, C, 2]
                y1_co = a1_co(x_co)[0].detach().cpu().numpy().astype(np.float64)
                y1_canon = a1_canon(x_canon)[0].detach().cpu().numpy().astype(np.float64)

                # Reconstruct 3D physical tangent vectors in R^3!
                out3d_orig = np.einsum("nck,nkd->ncd", y1_orig, geom.frames)
                out3d_expected = np.einsum("ab,ncb->nca", G, out3d_orig)
                out3d_co = np.einsum("nck,nkd->ncd", y1_co, geom_co.frames)
                out3d_canon = np.einsum("nck,nkd->ncd", y1_canon, geom_canon_rot.frames)

                denom = max(float(np.linalg.norm(out3d_expected)), 1e-30)
                rel_co = float(np.linalg.norm(out3d_co - out3d_expected)) / denom
                rel_canon = float(np.linalg.norm(out3d_canon - out3d_expected)) / denom
                self.assertLess(rel_co, tol, f"{rot_name} {dtype} co-rotating SO(3) rel_err={rel_co:.3e}")
                self.assertLess(
                    rel_canon,
                    tol,
                    f"{rot_name} {dtype} fresh-canonical-frame North-Pole SO(3) rel_err={rel_canon:.3e}",
                )

        # Sanity: verify v3d_base is genuinely tangent to S^2.
        self.assertLess(float(np.max(np.abs(np.sum(v3d_base * geom.centers, axis=1)))), 1e-15)

    def test_04_conservative_amr_tokenizer_tropical_cyclone(self):
        """ConservativeAmrTokenizer on Catalan A4 L2->L3 and 3-level L1->L2->L3 tropical cyclone."""
        c1 = self.transport_l1.input_centers
        c2 = self.transport_l2.input_centers
        c3 = self.transport_l3.input_centers
        a3 = self.tr_l2_l3.fine_areas
        u_cyclone = _tropical_cyclone_field(c3)
        true_mass = float(np.dot(a3, u_cyclone))

        # Baseline: uniform coarse L2 (482 cells) prolonged back to L3 (1922 cells).
        u_l2_uniform = self.tr_l2_l3.restrict(u_cyclone)
        u_l2_rec = self.tr_l2_l3.prolong(u_l2_uniform)
        l2_err_uniform_coarse = math.sqrt(float(np.dot(a3, (u_l2_rec - u_cyclone) ** 2)))

        # --- Case A: 2-level Catalan A4 L2 -> L3 (482 -> 1922) ---
        tok2 = ConservativeAmrTokenizer([self.tr_l2_l3], c3, [c2])
        tf2 = tok2.tokenize(u_cyclone, budget=24)
        self.assertIsInstance(tf2, TokenizedField)
        self.assertLess(tf2.mass_error, 1e-14, f"2-level mass error {tf2.mass_error:.3e}")
        area_err2 = abs(float(np.sum(tf2.areas)) - 4.0 * math.pi)
        self.assertLess(area_err2, 1e-13, f"2-level area closure error {area_err2:.3e}")
        self.assertGreater(tf2.compression_ratio, 3.0, f"2-level compression {tf2.compression_ratio:.2f}x")
        self.assertEqual(int(np.sum(tf2.is_fine)), len(tf2.fine_indices))
        self.assertEqual(int(np.sum(~tf2.is_fine)), len(tf2.coarse_indices))
        # Discrete maximum principle.
        self.assertGreaterEqual(float(tf2.values.min()), float(u_cyclone.min()) - 1e-12)
        self.assertLessEqual(float(tf2.values.max()), float(u_cyclone.max()) + 1e-12)

        rec2 = tf2.de_tokenize()
        rec2_mass_err = abs(float(np.dot(a3, rec2)) - true_mass)
        self.assertLess(rec2_mass_err, 1e-14)
        l2_err_2lvl = math.sqrt(float(np.dot(a3, (rec2 - u_cyclone) ** 2)))
        self.assertLess(
            l2_err_2lvl * 3.0,
            l2_err_uniform_coarse,
            f"2-level error {l2_err_2lvl:.4e} not much better than uniform coarse {l2_err_uniform_coarse:.4e}",
        )

        # Verify de_tokenize preserves exact global mass for ARBITRARY neural-network-perturbed token values!
        rng = np.random.default_rng(55)
        perturbed_vals = tf2.values + rng.normal(scale=2.5, size=tf2.values.shape)
        rec_pert = tf2.de_tokenize(perturbed_vals)
        pert_mass_tok = float(np.dot(tf2.areas, perturbed_vals))
        pert_mass_fine = float(np.dot(a3, rec_pert))
        self.assertLess(abs(pert_mass_fine - pert_mass_tok), 1e-13)

        # --- Case B: 3-level Catalan A4 L1 -> L2 -> L3 (122 -> 482 -> 1922) ---
        # Strictly <= 482 tokens (same or FEWER tokens than uniform coarse L2!), yet MUCH lower L2 error!
        tok3 = ConservativeAmrTokenizer([self.tr_l2_l3, self.tr_l1_l2], c3, [c2, c1])
        tf3 = tok3.tokenize(u_cyclone, budget=[28, 12])
        self.assertLess(tf3.mass_error, 1e-14, f"3-level mass error {tf3.mass_error:.3e}")
        area_err3 = abs(float(np.sum(tf3.areas)) - 4.0 * math.pi)
        self.assertLess(area_err3, 1e-13, f"3-level area closure error {area_err3:.3e}")
        self.assertLessEqual(
            tf3.token_count,
            self.tr_l2_l3.coarse_count,
            f"3-level token count {tf3.token_count} exceeded uniform L2 count {self.tr_l2_l3.coarse_count}",
        )
        self.assertGreater(tf3.compression_ratio, 4.0, f"3-level compression {tf3.compression_ratio:.2f}x")
        rec3 = tf3.de_tokenize()
        self.assertLess(abs(float(np.dot(a3, rec3)) - true_mass), 1e-14)
        l2_err_3lvl = math.sqrt(float(np.dot(a3, (rec3 - u_cyclone) ** 2)))
        self.assertLess(
            l2_err_3lvl * 2.5,
            l2_err_uniform_coarse,
            f"3-level error {l2_err_3lvl:.4e} (M={tf3.token_count}) not much better than "
            f"uniform L2 {l2_err_uniform_coarse:.4e} (N=482)",
        )
        # Arbitrary perturbed values on 3-level also conserve global mass to machine precision!
        pert3 = tf3.values + rng.normal(scale=1.7, size=tf3.values.shape)
        rec3_pert = tf3.de_tokenize(pert3)
        self.assertLess(abs(float(np.dot(a3, rec3_pert)) - float(np.dot(tf3.areas, pert3))), 1e-13)

        # --- Case C: threshold mode, boundary budgets, and batched [B, N_fine, C] fields ---
        energy = tok2.detail_energy(u_cyclone)
        thr = float(np.quantile(energy, 0.95))
        tf_thr = tok2.tokenize(u_cyclone, threshold=thr)
        self.assertLess(tf_thr.mass_error, 1e-14)
        self.assertGreater(tf_thr.compression_ratio, 3.0)

        tf_zero = tok2.tokenize(u_cyclone, budget=0)
        self.assertEqual(tf_zero.token_count, self.tr_l2_l3.coarse_count)
        self.assertEqual(len(tf_zero.fine_indices), 0)
        self.assertLess(tf_zero.mass_error, 1e-14)

        tf_full = tok2.tokenize(u_cyclone, budget=self.tr_l2_l3.coarse_count)
        self.assertEqual(tf_full.token_count, self.tr_l2_l3.fine_count)
        self.assertEqual(len(tf_full.coarse_indices), 0)
        np.testing.assert_allclose(tf_full.de_tokenize(), u_cyclone, atol=1e-15, rtol=0.0)

        # Batched [B=2, N_fine=1922, C=4] tokenization + de_tokenize.
        u_batch = np.stack(
            [
                np.stack([u_cyclone, 0.5 * u_cyclone + 1.0, -u_cyclone, u_cyclone * 0.25], axis=-1),
                np.stack([1.2 * u_cyclone, u_cyclone - 3.0, 0.3 * u_cyclone, np.ones_like(u_cyclone)], axis=-1),
            ],
            axis=0,
        )
        tf_batch = tok3.tokenize(u_batch, budget=[28, 12])
        self.assertEqual(tf_batch.values.shape, (2, tf_batch.token_count, 4))
        l1_mass_b = float(np.max(np.matmul(a3, np.abs(u_batch))))
        self.assertLess(tf_batch.mass_error / l1_mass_b, 1e-14)
        self.assertLess(tf_batch.mass_error, 5e-14)
        rec_batch = tf_batch.de_tokenize()
        self.assertEqual(rec_batch.shape, u_batch.shape)
        mass_in_b = np.matmul(a3, u_batch)
        mass_out_b = np.matmul(a3, rec_batch)
        self.assertLess(float(np.max(np.abs(mass_out_b - mass_in_b))) / l1_mass_b, 1e-14)
        np.testing.assert_allclose(mass_out_b, mass_in_b, atol=5e-14, rtol=0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_05_amr_vit_block_cuda_autograd_conservation_and_zero_warnings(self):
        """TorchAmrViTBlock CUDA forward, autograd backward, conservation, .to()/.float()/.double(), zero warnings."""
        c1 = self.transport_l1.input_centers
        c2 = self.transport_l2.input_centers
        c3 = self.transport_l3.input_centers
        a3 = self.tr_l2_l3.fine_areas
        u_cyclone = _tropical_cyclone_field(c3)

        tok3 = ConservativeAmrTokenizer([self.tr_l2_l3, self.tr_l1_l2], c3, [c2, c1])
        # Build batched [B=2, N_fine=1922, C=16] multi-channel feature field.
        rng = np.random.default_rng(99)
        shifts = rng.normal(scale=0.3, size=(2, 1, 16))
        scales = rng.uniform(0.5, 1.5, size=(2, 1, 16))
        u_batch = scales * u_cyclone[None, :, None] + shifts
        tf = tok3.tokenize(u_batch, budget=[24, 10])
        self.assertGreater(tf.compression_ratio, 4.0)

        dev = self.device
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # 1. FP64 CUDA forward + exact end-to-end integral conservation + full autograd!
            block = TorchAmrViTBlock(
                embed_dim=16,
                num_heads=4,
                spin=0,
                mlp_ratio=2.0,
                conserve_integral=True,
                device=dev,
                dtype=torch.float64,
                seed=123,
            )
            x_tok = torch.tensor(tf.values, device=dev, dtype=torch.float64, requires_grad=True)
            y_tok = block(x_tok, tf)
            self.assertEqual(tuple(y_tok.shape), (2, tf.token_count, 16))
            self.assertTrue(torch.isfinite(y_tok).all())

            # Exact global integral conservation in token space AND after de_tokenize to L3 (1922 cells)!
            areas_t = torch.as_tensor(tf.areas.copy(), device=dev, dtype=torch.float64)
            mass_tok_in = (areas_t[None, :, None] * x_tok).sum(dim=1)
            mass_tok_out = (areas_t[None, :, None] * y_tok).sum(dim=1)
            self.assertLess(float((mass_tok_out - mass_tok_in).abs().max().item()), 1e-12)

            u_fine_out = tf.de_tokenize(y_tok.detach().cpu().numpy())
            mass_fine_in = np.einsum("n,bnc->bc", a3, u_batch)
            mass_fine_out = np.einsum("n,bnc->bc", a3, u_fine_out)
            self.assertLess(float(np.max(np.abs(mass_fine_out - mass_fine_in))), 1e-12)

            # Full autograd check: input + EVERY single parameter has non-None finite gradient!
            loss = (y_tok * y_tok).mean()
            loss.backward()
            self.assertIsNotNone(x_tok.grad)
            self.assertTrue(torch.isfinite(x_tok.grad).all())
            for name, param in block.named_parameters():
                self.assertIsNotNone(param.grad, f"parameter {name} received None grad")
                self.assertTrue(torch.isfinite(param.grad).all(), f"parameter {name} has nonfinite grad")

            # Direct TokenizedField call signature: block(tf).
            y_direct = block(tf)
            torch.testing.assert_close(y_direct, y_tok.detach(), atol=1e-14, rtol=1e-14)

            # 2. .cpu() -> .to(dev) -> .float() -> .double() transitions!
            block.cpu()
            self.assertEqual(block.device, torch.device("cpu"))
            self.assertEqual(block.dtype, torch.float64)
            y_cpu = block(x_tok.detach().cpu(), tf)
            torch.testing.assert_close(y_cpu, y_tok.detach().cpu(), atol=1e-11, rtol=1e-11)

            block.to(device=dev).float()
            self.assertEqual(block.device.type, torch.device(dev).type)
            self.assertEqual(block.dtype, torch.float32)
            x_f32 = torch.tensor(tf.values, device=dev, dtype=torch.float32, requires_grad=True)
            y_f32 = block(x_f32, tf)
            self.assertEqual(y_f32.dtype, torch.float32)
            self.assertTrue(torch.isfinite(y_f32).all())
            areas_f32 = torch.as_tensor(tf.areas.copy(), device=dev, dtype=torch.float32)
            m_in_32 = (areas_f32[None, :, None] * x_f32).sum(dim=1)
            m_out_32 = (areas_f32[None, :, None] * y_f32).sum(dim=1)
            rel_m32 = float(
                ((m_out_32 - m_in_32).abs() / m_in_32.abs().clamp_min(1e-6)).max().item()
            )
            self.assertLess(rel_m32, 1e-5)
            y_f32.square().mean().backward()
            self.assertIsNotNone(x_f32.grad)
            self.assertTrue(torch.isfinite(x_f32.grad).all())

            block.double()
            self.assertEqual(block.dtype, torch.float64)
            y_f64_back = block(x_tok.detach(), tf)
            self.assertEqual(y_f64_back.dtype, torch.float64)

            # 3. Spin-1 TorchAmrViTBlock forward + backward + finite-difference gradient check on icosahedron!
            amr_ico = _icosahedron_amr_topology()
            g_ico = SphericalAttentionGeometry.from_amr(amr_ico)
            blk_s1 = TorchAmrViTBlock(
                embed_dim=4, num_heads=2, spin=1, mlp_ratio=2.0, device=dev, dtype=torch.float64, seed=7
            )
            gen = torch.Generator(device="cpu").manual_seed(11)
            x_s1 = torch.randn(1, 12, 4, 2, generator=gen, dtype=torch.float64).to(dev).requires_grad_(True)
            y_s1 = blk_s1(x_s1, g_ico)
            self.assertEqual(tuple(y_s1.shape), (1, 12, 4, 2))
            y_s1.square().sum().backward()
            self.assertIsNotNone(x_s1.grad)
            self.assertTrue(torch.isfinite(x_s1.grad).all())
            for name, param in blk_s1.named_parameters():
                self.assertIsNotNone(param.grad, f"spin-1 param {name} received None grad")
                self.assertTrue(torch.isfinite(param.grad).all(), f"spin-1 param {name} has nonfinite grad")

            # Numerical finite-difference gradient verification against autograd on spin-1 block!
            def _scalar_obj(inp: torch.Tensor) -> torch.Tensor:
                out = blk_s1(inp, g_ico)
                return 0.5 * (out * out).sum()

            x_fd = x_s1.detach().clone().requires_grad_(True)
            grad_auto = torch.autograd.grad(_scalar_obj(x_fd), x_fd)[0]
            eps_fd = 1e-6
            for flat_idx in (0, 7, 19, 43, 88):
                pert = torch.zeros_like(x_fd)
                pert.view(-1)[flat_idx] = eps_fd
                with torch.no_grad():
                    f_plus = float(_scalar_obj(x_fd + pert).item())
                    f_minus = float(_scalar_obj(x_fd - pert).item())
                fd_val = (f_plus - f_minus) / (2.0 * eps_fd)
                auto_val = float(grad_auto.view(-1)[flat_idx].item())
                self.assertAlmostEqual(auto_val, fd_val, delta=1e-7)

            # 4. Static TorchS2GaugeRoPEAttention .to()/.float()/.double() transitions!
            s_attn = TorchS2GaugeRoPEAttention(g_ico, 8, 2, spin=1, device=dev, dtype=torch.float64, seed=3)
            s_attn.cpu().float()
            self.assertEqual(s_attn.device, torch.device("cpu"))
            self.assertEqual(s_attn.dtype, torch.float32)
            x_ico32 = torch.randn(1, 12, 8, 2, dtype=torch.float32)
            self.assertEqual(tuple(s_attn(x_ico32).shape), (1, 12, 8, 2))
            s_attn.to(dev).double()
            self.assertEqual(s_attn.dtype, torch.float64)
            self.assertEqual(
                tuple(s_attn(x_ico32.to(device=dev, dtype=torch.float64)).shape),
                (1, 12, 8, 2),
            )

            # 5. Strict validation guards.
            with self.assertRaises(ValueError):
                TorchAmrViTBlock(8, 2, spin=1, conserve_integral=True, device=dev)
            with self.assertRaises(ValueError):
                s_attn(torch.randn(1, 12, 8, device=dev, dtype=torch.float64))  # 3D passed to spin=1
            with self.assertRaises(ValueError):
                s_attn(torch.randn(1, 12, 8, 2, device=dev, dtype=torch.float32))  # wrong dtype
            with self.assertRaises(ValueError):
                SphericalAttentionGeometry(np.ones((4, 3)), np.ones(4))  # non-unit centers
            with self.assertRaises(ValueError):
                g_ico.rotate_global(-np.eye(3))  # improper reflection det == -1

        self.assertEqual(
            len(caught),
            0,
            f"Unexpected warnings emitted: {[str(w.message) for w in caught]}",
        )

    def test_06_deep_review_regressions(self):
        """Targeted regression tests for k_hop_mask preservation, 256+ paths, FP16 areas, and strict guards."""
        # 1. SphericalAttentionGeometry.k_hop_mask with 256 paths (no uint8 modulo-256 wrap-around!).
        n_mid = 256
        n_bip = n_mid + 2
        idx = np.arange(n_bip, dtype=np.float64)
        z = 1.0 - 2.0 * (idx + 0.5) / n_bip
        r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
        phi = idx * (math.pi * (3.0 - math.sqrt(5.0)))
        pts_bip = np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)
        pts_bip /= np.linalg.norm(pts_bip, axis=1, keepdims=True)
        areas_bip = np.full(n_bip, 4.0 * math.pi / n_bip, dtype=np.float64)
        # Bipartite adjacency: node 0 <-> {1..256} <-> node 257 (exactly 256 length-2 paths 0 -> m -> 257).
        offsets = [0]
        neighbors: list[int] = []
        neighbors.extend(range(1, n_mid + 1))
        offsets.append(len(neighbors))
        for _ in range(1, n_mid + 1):
            neighbors.extend((0, n_bip - 1))
            offsets.append(len(neighbors))
        neighbors.extend(range(1, n_mid + 1))
        offsets.append(len(neighbors))
        g_bip = SphericalAttentionGeometry(
            pts_bip,
            areas_bip,
            adjacency=(np.asarray(offsets, dtype=np.int64), np.asarray(neighbors, dtype=np.int64)),
        )
        m1 = g_bip.k_hop_mask(1)
        self.assertFalse(bool(m1[0, n_bip - 1]))
        self.assertTrue(bool(m1[0, 1 : n_mid + 1].all()))
        m2 = g_bip.k_hop_mask(2)
        self.assertTrue(bool(m2[0, n_bip - 1]), "k_hop_mask(2) wrapped modulo 256 on 256 length-2 paths")
        self.assertTrue(bool(m2[n_bip - 1, 0]))
        self.assertTrue(bool(m2.all()))

        # 2. Zero-batch / zero-channel ConservativeAmrTokenizer and 0D TokenizedField.de_tokenize raise ValueError.
        tok2 = ConservativeAmrTokenizer(
            [self.tr_l2_l3], self.transport_l3.input_centers, [self.transport_l2.input_centers]
        )
        nf = self.tr_l2_l3.fine_count
        for bad_u in (
            np.zeros((nf, 0), dtype=np.float64),
            np.zeros((0, nf, 2), dtype=np.float64),
            np.zeros((2, nf, 0), dtype=np.float64),
        ):
            with self.assertRaises(ValueError):
                tok2.tokenize(bad_u, budget=4)
            with self.assertRaises(ValueError):
                tok2.detail_energy(bad_u)

        tf2 = tok2.tokenize(_tropical_cyclone_field(self.transport_l3.input_centers), budget=8)
        for bad_tok in (np.array(1.0, dtype=np.float64), 1.0, True):
            with self.assertRaises(ValueError):
                tf2.de_tokenize(bad_tok)

        if not HAS_TORCH:
            return

        dev = self.device
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            # 3. TorchS2GaugeRoPEAttention preserves __init__'s k_hop_mask when geom=... is passed.
            kh1 = self.geom_l1.k_hop_mask(1)
            gen = torch.Generator(device="cpu").manual_seed(2028)
            x_vec = torch.randn(2, self.geom_l1.cell_count, 8, 2, generator=gen, dtype=torch.float64).to(dev)
            attn_unmasked = TorchS2GaugeRoPEAttention(
                self.geom_l1, 8, 2, spin=1, mode="dense", device=dev, dtype=torch.float64, seed=23
            )
            y_unmasked = attn_unmasked(x_vec)

            y_static_by_mode: dict[str, torch.Tensor] = {}
            for mode in ("dense", "sparse_local"):
                kh1_caller = kh1.copy()
                attn = TorchS2GaugeRoPEAttention(
                    self.geom_l1,
                    8,
                    2,
                    spin=1,
                    k_hop_mask=kh1_caller,
                    mode=mode,
                    device=dev,
                    dtype=torch.float64,
                    seed=23,
                )
                # Mutating the caller's array after __init__ must not affect the stored read-only copy.
                kh1_caller[:] = True
                y_static = attn(x_vec)
                y_dyn = attn(x_vec, geom=self.geom_l1)
                torch.testing.assert_close(y_dyn, y_static, atol=1e-14, rtol=1e-14)
                self.assertGreater(float((y_dyn - y_unmasked).abs().max().item()), 1e-4)
                y_static_by_mode[mode] = y_static

            torch.testing.assert_close(
                y_static_by_mode["sparse_local"], y_static_by_mode["dense"], atol=1e-13, rtol=1e-13
            )
            # Dynamic-only module (geom=None) with __init__ k_hop_mask in sparse_local mode.
            attn_dyn_only = TorchS2GaugeRoPEAttention(
                None, 8, 2, spin=1, k_hop_mask=kh1, mode="sparse_local", device=dev, dtype=torch.float64, seed=23
            )
            y_dyn_only = attn_dyn_only(x_vec, geom=self.geom_l1)
            torch.testing.assert_close(y_dyn_only, y_static_by_mode["sparse_local"], atol=1e-14, rtol=1e-14)

            # Invalid k_hop_mask in __init__ raises ValueError.
            with self.assertRaises(ValueError):
                TorchS2GaugeRoPEAttention(self.geom_l1, 8, 2, k_hop_mask=np.ones((4, 4), dtype=bool), device=dev)
            with self.assertRaises(ValueError):
                TorchS2GaugeRoPEAttention(None, 8, 2, k_hop_mask=np.ones((4, 5), dtype=bool), device=dev)
            with self.assertRaises(ValueError):
                TorchS2GaugeRoPEAttention(None, 8, 2, k_hop_mask=np.ones((4, 4), dtype=np.int64), device=dev)

            # 4. TorchAmrViTBlock FP16 conserve_integral=True on tiny 1e-8 areas (no underflow / NaN!).
            amr_ico = _icosahedron_amr_topology()
            tiny_areas = np.linspace(0.8e-8, 1.2e-8, 12, dtype=np.float64)
            g_tiny = SphericalAttentionGeometry(amr_ico.sites, tiny_areas)
            blk_fp16 = TorchAmrViTBlock(
                embed_dim=8,
                num_heads=2,
                spin=0,
                mlp_ratio=2.0,
                conserve_integral=True,
                device=dev,
                dtype=torch.float16,
                seed=19,
            )
            x_fp16 = torch.randn(2, 12, 8, generator=gen, dtype=torch.float64).to(device=dev, dtype=torch.float16)
            y_fp16 = blk_fp16(x_fp16, g_tiny)
            self.assertEqual(y_fp16.dtype, torch.float16)
            self.assertTrue(torch.isfinite(y_fp16).all(), "FP16 conserve_integral produced NaN/Inf on 1e-8 areas")
            w_np = tiny_areas / float(np.sum(tiny_areas))
            m_in = np.einsum("n,bnc->bc", w_np, x_fp16.detach().cpu().numpy().astype(np.float64))
            m_out = np.einsum("n,bnc->bc", w_np, y_fp16.detach().cpu().numpy().astype(np.float64))
            self.assertLess(float(np.max(np.abs(m_out - m_in))), 1e-2)

            # 5. TorchAmrViTBlock.forward clean ValueError on wrong shape/ndim/dtype/device BEFORE norm1.
            g_ico = SphericalAttentionGeometry.from_amr(amr_ico)
            blk_s0 = TorchAmrViTBlock(8, 2, spin=0, device=dev, dtype=torch.float64, seed=5)
            blk_s1 = TorchAmrViTBlock(8, 2, spin=1, device=dev, dtype=torch.float64, seed=5)
            for bad_x0 in (
                torch.randn(1, 12, 6, device=dev, dtype=torch.float64),        # wrong C
                torch.randn(1, 10, 8, device=dev, dtype=torch.float64),        # wrong N
                torch.randn(12, 8, device=dev, dtype=torch.float64),           # 2D
                torch.randn(1, 12, 8, 2, 1, device=dev, dtype=torch.float64),  # 5D
                torch.randn(0, 12, 8, device=dev, dtype=torch.float64),        # zero batch
                torch.randn(1, 12, 8, 3, device=dev, dtype=torch.float64),     # bad trailing dim
                torch.randn(1, 12, 8, device=dev, dtype=torch.float32),        # wrong dtype
            ):
                with self.assertRaises(ValueError):
                    blk_s0(bad_x0, g_ico)

            for bad_x1 in (
                torch.randn(1, 12, 8, device=dev, dtype=torch.float64),        # 3D for spin=1
                torch.randn(1, 12, 6, 2, device=dev, dtype=torch.float64),     # wrong C
                torch.randn(1, 10, 8, 2, device=dev, dtype=torch.float64),     # wrong N
                torch.randn(1, 12, 8, 3, device=dev, dtype=torch.float64),     # bad trailing dim
                torch.randn(0, 12, 8, 2, device=dev, dtype=torch.float64),     # zero batch
                torch.randn(12, 8, 2, device=dev, dtype=torch.float64),        # 3D wrong shape
                torch.randn(1, 12, 8, 2, device=dev, dtype=torch.float32),     # wrong dtype
            ):
                with self.assertRaises(ValueError):
                    blk_s1(bad_x1, g_ico)

            if CUDA_AVAILABLE:
                with self.assertRaises(ValueError):
                    blk_s0(torch.randn(1, 12, 8, device="cpu", dtype=torch.float64), g_ico)
                with self.assertRaises(ValueError):
                    blk_s1(torch.randn(1, 12, 8, 2, device="cpu", dtype=torch.float64), g_ico)

        self.assertEqual(
            len(caught),
            0,
            f"Unexpected warnings emitted: {[str(w.message) for w in caught]}",
        )

    def test_07_from_dec_geometry_and_so2_gauge_equivariance(self):
        """SphericalAttentionGeometry.from_dec(dec) + TorchS2GaugeRoPEAttention exact SO(2) gauge equivariance."""
        phi_g = (1.0 + math.sqrt(5.0)) / 2.0
        verts = np.array(
            [
                [-1, phi_g, 0], [1, phi_g, 0], [-1, -phi_g, 0], [1, -phi_g, 0],
                [0, -1, phi_g], [0, 1, phi_g], [0, -1, -phi_g], [0, 1, -phi_g],
                [phi_g, 0, -1], [phi_g, 0, 1], [-phi_g, 0, -1], [-phi_g, 0, 1],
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
        # 1 subdivision -> V=42, E=120, F=80.
        v_list = verts.tolist()
        mid_cache: dict[tuple[int, int], int] = {}

        def _mid(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in mid_cache:
                p = np.asarray(v_list[key[0]]) + np.asarray(v_list[key[1]])
                p /= float(np.linalg.norm(p))
                mid_cache[key] = len(v_list)
                v_list.append(p.tolist())
            return mid_cache[key]

        new_faces = []
        for a, b, c in faces.tolist():
            mab, mbc, mca = _mid(a, b), _mid(b, c), _mid(c, a)
            new_faces.extend([[a, mab, mca], [mab, b, mbc], [mca, mbc, c], [mab, mbc, mca]])
        verts = np.asarray(v_list, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)
        a0, b0, c0 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        flip = np.einsum("ij,ij->i", a0, np.cross(b0 - a0, c0 - a0)) < 0.0
        faces[flip, 1], faces[flip, 2] = faces[flip, 2].copy(), faces[flip, 1].copy()

        dec = DecComplex.from_primal_delaunay(verts, faces)
        geom = SphericalAttentionGeometry.from_dec(dec)
        self.assertEqual(geom.cell_count, dec.vertex_count)
        np.testing.assert_allclose(geom.centers, dec.sites, atol=1e-15, rtol=0.0)
        np.testing.assert_allclose(geom.areas, dec.star0, atol=1e-15, rtol=0.0)
        self.assertTrue(geom.has_adjacency)
        # Every edge yields 2 directed adjacencies + V self-loops -> 2*E + V = 282 entries in 1-hop mask.
        self.assertEqual(int(geom.k_hop_mask(1).sum()), 2 * dec.edge_count + dec.vertex_count)

        geom_no_adj = SphericalAttentionGeometry.from_dec(dec, include_adjacency=False)
        self.assertFalse(geom_no_adj.has_adjacency)
        with self.assertRaises(ValueError):
            geom_no_adj.k_hop_mask(1)
        with self.assertRaises(TypeError):
            SphericalAttentionGeometry.from_dec("not-a-dec")  # type: ignore[arg-type]

        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")

        dev = self.device
        rng = np.random.default_rng(20261127)
        angles_np = rng.uniform(-math.pi, math.pi, size=geom.cell_count)
        geom_reg = geom.regauge(angles_np)
        angles_t = torch.as_tensor(angles_np, dtype=torch.float64, device=dev)

        for spin in (0, 1, 2):
            for k_hop in (None, 1):
                attn1 = TorchS2GaugeRoPEAttention(
                    geom, embed_dim=12, num_heads=3, spin=spin, k_hop=k_hop,
                    device=dev, dtype=torch.float64, seed=41 + spin,
                )
                attn2 = TorchS2GaugeRoPEAttention(
                    geom_reg, embed_dim=12, num_heads=3, spin=spin, k_hop=k_hop,
                    device=dev, dtype=torch.float64, seed=41 + spin,
                )
                gen = torch.Generator(device="cpu").manual_seed(300 + spin)
                x = torch.randn(2, geom.cell_count, 12, 2, generator=gen, dtype=torch.float64).to(dev)
                x_rot = _rotate_spin_k(x, angles_t, spin)
                y1, w1 = attn1(x, return_attention_weights=True)
                y2, w2 = attn2(x_rot, return_attention_weights=True)
                y1_rot = _rotate_spin_k(y1, angles_t, spin)
                rel_err = float(
                    torch.linalg.norm(y2 - y1_rot).item() / max(torch.linalg.norm(y1_rot).item(), 1e-30)
                )
                self.assertLess(rel_err, 1e-12, f"from_dec spin-{spin} k_hop={k_hop} SO(2) err={rel_err:.3e}")
                self.assertLess(float((w2 - w1).abs().max().item()), 1e-12)

    def _other_geometry_same_count(self) -> SphericalAttentionGeometry:
        """A different geometry with the same token count (permuted cells, regauged frames)."""
        g = self.geom_l1
        perm = np.random.default_rng(808).permutation(g.cell_count)
        return SphericalAttentionGeometry(g.centers[perm], g.areas[perm]).regauge(
            np.random.default_rng(809).uniform(-math.pi, math.pi, size=g.cell_count)
        )

    def test_08_geometry_buffers_follow_module_geometry(self):
        """ATT-01: geometry is not checkpoint state; loads, `geom =` and `replace` never leave stale geometry."""
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        import dataclasses

        g_a, g_b = self.geom_l1, self._other_geometry_same_count()
        n = g_a.cell_count
        geometry_keys = {"cos_theta", "valid_mask", "log_areas", "nbr_indices", "rotor_cos", "rotor_sin"}
        x = torch.randn(1, n, 8, 2, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
        for kw in ({}, {"mode": "sparse_local", "max_angle_rad": 0.6}):
            m_a = TorchS2GaugeRoPEAttention(g_a, 8, 2, spin=1, device="cpu", dtype="float64", seed=1, **kw)
            sd = m_a.state_dict()
            self.assertFalse(geometry_keys & set(sd), f"geometry leaked into state_dict: {sorted(sd)}")
            expected_b = m_a(x, geom=g_b)

            # 1. Checkpoint from geometry A into a module built on geometry B: B's geometry is kept.
            m_b = TorchS2GaugeRoPEAttention(g_b, 8, 2, spin=1, device="cpu", dtype="float64", seed=2, **kw)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                m_b.load_state_dict(sd)
            self.assertIs(m_b.geom, g_b)
            torch.testing.assert_close(m_b(x), expected_b, rtol=0.0, atol=1e-13)

            # Legacy checkpoints carrying geometry buffers still load strictly, with one warning,
            # and their geometry is ignored.
            legacy = dict(sd)
            for name, buf in m_a.named_buffers():
                legacy[name] = buf.clone()
            self.assertTrue({"cos_theta", "valid_mask", "log_areas", "rotor_cos"} <= set(legacy))
            m_b2 = TorchS2GaugeRoPEAttention(g_b, 8, 2, spin=1, device="cpu", dtype="float64", seed=2, **kw)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                m_b2.load_state_dict(legacy, strict=True)
            self.assertEqual(sum(issubclass(w.category, UserWarning) for w in caught), 1)
            torch.testing.assert_close(m_b2(x), expected_b, rtol=0.0, atol=1e-13)
            m_none = TorchS2GaugeRoPEAttention(None, 8, 2, spin=1, device="cpu", dtype="float64", seed=2, **kw)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m_none.load_state_dict(legacy, strict=True)
            torch.testing.assert_close(m_none(x, geom=g_b), expected_b, rtol=0.0, atol=1e-13)

            # 2. Reassigning `geom` rebuilds the buffers on the module's device and dtype.
            m_c = TorchS2GaugeRoPEAttention(g_a, 8, 2, spin=1, device="cpu", dtype="float64", seed=1, **kw)
            m_c.geom = g_b
            self.assertIs(m_c.geom, g_b)
            torch.testing.assert_close(m_c(x), expected_b, rtol=0.0, atol=1e-13)
            self.assertEqual(m_c.cos_theta.dtype, torch.float64)
            m_c.geom = None
            with self.assertRaises(ValueError):
                m_c(x)
            with self.assertRaises(TypeError):
                m_c.geom = "not-a-geometry"  # type: ignore[assignment]

        # 3. `dataclasses.replace` on a TokenizedField never carries the old cached geometry.
        tok = ConservativeAmrTokenizer([self.tr_l1_l2], self.transport_l2.input_centers, [self.transport_l1.input_centers])
        tf = tok.tokenize(_tropical_cyclone_field(self.transport_l2.input_centers), budget=10)
        g_before = tf.to_attention_geometry()
        self.assertIs(tf.to_attention_geometry(), g_before)
        tf2 = dataclasses.replace(tf, centers=tf.centers[::-1].copy(), areas=tf.areas[::-1].copy())
        g_after = tf2.to_attention_geometry()
        self.assertIsNot(g_after, g_before)
        np.testing.assert_allclose(g_after.centers, tf2.centers, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(g_after.areas, tf2.areas, rtol=1e-14, atol=0.0)

    def test_09_static_geometry_path_is_bit_identical_to_dynamic(self):
        """ATT-01 pin: buffers built at __init__ give exactly the outputs of geometry passed per call."""
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        g = self.geom_l1
        for dt in (torch.float64, torch.float32):
            for spin in (0, 1, 2):
                for kw in ({}, {"k_hop": 1}, {"mode": "sparse_local", "max_angle_rad": 0.6}):
                    m = TorchS2GaugeRoPEAttention(g, 8, 2, spin=spin, device="cpu", dtype=dt, seed=7, **kw)
                    shape = (2, g.cell_count, 8) if spin == 0 else (2, g.cell_count, 8, 2)
                    x = torch.randn(*shape, generator=torch.Generator().manual_seed(3), dtype=dt)
                    y_static, w_static = m(x, return_attention_weights=True)
                    y_dyn, w_dyn = m(x, geom=g, return_attention_weights=True)
                    self.assertTrue(torch.equal(y_static, y_dyn), f"{dt} spin={spin} {kw}")
                    self.assertTrue(torch.equal(w_static, w_dyn), f"{dt} spin={spin} {kw}")

    def test_10_dtype_conversion_rebuilds_geometry_buffers(self):
        """ATT-02: `.double()` on a float32-built layer gives float64-accurate geometry."""
        if not HAS_TORCH:
            self.skipTest("PyTorch not installed")
        g = self.geom_l1
        for kw in ({}, {"mode": "sparse_local", "max_angle_rad": 0.6}):
            m = TorchS2GaugeRoPEAttention(g, 8, 2, spin=1, device="cpu", dtype="float32", seed=1, **kw).double()
            ref = TorchS2GaugeRoPEAttention(g, 8, 2, spin=1, device="cpu", dtype="float64", seed=1, **kw)
            err = float((m.rotor_cos**2 + m.rotor_sin**2 - 1.0).abs()[m.valid_mask].max().item())
            self.assertLess(err, 1e-14, f"rotor unit-norm error after float32 -> double: {err:.3e}")
            for name in ("cos_theta", "log_areas", "rotor_cos", "rotor_sin"):
                self.assertTrue(torch.equal(getattr(m, name), getattr(ref, name)), name)
            self.assertTrue(torch.equal(m.valid_mask, ref.valid_mask))
            # A device-only move keeps the same buffer objects' values and dtype.
            before = m.rotor_cos
            m.to("cpu")
            self.assertTrue(torch.equal(m.rotor_cos, before))

    def test_11_tokenizer_refinement_is_scale_invariant_and_pinned(self):
        """ATT-03: refinement follows the detail at extreme magnitudes; ordinary fields keep their tokens."""
        import hashlib

        c1 = self.transport_l1.input_centers
        c2 = self.transport_l2.input_centers
        c3 = self.transport_l3.input_centers
        tok2 = ConservativeAmrTokenizer([self.tr_l2_l3], c3, [c2])
        tok3 = ConservativeAmrTokenizer([self.tr_l2_l3, self.tr_l1_l2], c3, [c2, c1])
        u = _tropical_cyclone_field(c3)
        noise = np.random.default_rng(7).normal(size=(c3.shape[0], 2))

        def digest(tf: TokenizedField) -> tuple[int, str]:
            h = hashlib.sha256()
            for a in (tf.token_levels, tf.fine_indices, tf.coarse_indices):
                h.update(np.ascontiguousarray(a, dtype=np.int64).tobytes())
            return tf.token_count, h.hexdigest()[:16]

        # Token sets recorded before the energy normalisation was introduced.
        pinned = [
            (tok2, u, {}, 626, "d7447e47e32138a1"),
            (tok2, u, {"budget": 24}, 575, "d570bb3e31216c9d"),
            (tok2, u, {"threshold": 0.05}, 547, "b22245960b5d9f51"),
            (tok2, noise, {"refine_fraction": 0.2}, 1068, "c6589c9613a22859"),
            (tok3, u, {"budget": [28, 12]}, 286, "367e6b502d9bd827"),
            (tok3, u, {"budget": 5}, 175, "2a4859ac359c459d"),
            (tok3, noise, {"threshold": [2.0, 1.5]}, 141, "4314ce6739f04e60"),
            (tok3, noise, {"threshold": [1.0, 2.0], "budget": [60, 9]}, 826, "39cbe073f5ddb273"),
            (tok3, noise, {}, 673, "bc25a917868c4e8f"),
        ]
        for tok, field, kw, count, dig in pinned:
            self.assertEqual(digest(tok.tokenize(field, **kw)), (count, dig), f"{kw}")

        spike = np.zeros(c3.shape[0])
        spike[c3.shape[0] // 3] = 1.0
        for base in (u, spike):
            for kw in ({}, {"budget": [28, 12]}):
                ref = digest(tok3.tokenize(base, **kw))
                for scale in (1e300, 1e-300):
                    with warnings.catch_warnings():
                        warnings.simplefilter("error")
                        got = digest(tok3.tokenize(base * scale, **kw))
                    self.assertEqual(got, ref, f"scale={scale:g} {kw}")
        # The threshold keeps its absolute meaning.
        e = tok2.detail_energy(u)
        thr = float(np.median(e))
        tf = tok2.tokenize(u, threshold=thr)
        self.assertEqual(digest(tf), digest(tok2.tokenize(u, budget=int(np.sum(e > thr)))))

    def test_12_tokenizer_budget_semantics(self):
        """ATT-04: a scalar budget is clamped per level; range errors name the level."""
        c1 = self.transport_l1.input_centers
        c2 = self.transport_l2.input_centers
        c3 = self.transport_l3.input_centers
        tok3 = ConservativeAmrTokenizer([self.tr_l2_l3, self.tr_l1_l2], c3, [c2, c1])
        u = _tropical_cyclone_field(c3)
        n_mid, n_top = self.tr_l2_l3.coarse_count, self.tr_l1_l2.coarse_count
        self.assertGreater(200, n_top)
        clamped = tok3.tokenize(u, budget=200)
        explicit = tok3.tokenize(u, budget=[200, n_top])
        np.testing.assert_array_equal(clamped.token_levels, explicit.token_levels)
        np.testing.assert_array_equal(clamped.fine_indices, explicit.fine_indices)
        np.testing.assert_array_equal(clamped.coarse_indices, explicit.coarse_indices)
        big = tok3.tokenize(u, budget=10**6)
        full = tok3.tokenize(u, budget=[n_mid, n_top])
        np.testing.assert_array_equal(big.token_levels, full.token_levels)
        with self.assertRaisesRegex(ValueError, "level 1"):
            tok3.tokenize(u, budget=[10, n_top + 1])
        with self.assertRaisesRegex(ValueError, "level 0"):
            tok3.tokenize(u, budget=[n_mid + 1, 0])
        with self.assertRaises(ValueError):
            tok3.tokenize(u, budget=-1)
        self.assertIn("before nesting", ConservativeAmrTokenizer.tokenize.__doc__)


if __name__ == "__main__":
    unittest.main(verbosity=2)
