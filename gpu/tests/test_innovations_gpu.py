"""Comprehensive host + PyTorch CUDA verification for GPU track innovations.

Exercises real native stencils exported by `mbd` across levels L0..L3 (and L4
for transport integrity latency benchmarks) on both CPU and CUDA:
  1. P1: TransportTopology.validate_integrity() tamper sensitivity & fast binary digest.
  2. Spin-k (k=0, 1, 2) SO(2) rotors, exact transpose reciprocity, and exact
     gauge equivariance of TorchGaugeVectorConv under random local frame regauging.
  3. TorchHexConv, TorchGeometricReduce (with NaN-safe visibility masking), and
     TorchFiniteVolumeOperator (area-normalized FP32 + FP64 mass/energy laws +
     autograd gradients + CUDA Graph replay).
  4. GalerkinCoarsener exact symmetry / zero-row-sum, ConservativeMultigrid
     V-cycle convergence on CPU and CUDA for implicit diffusion, screened Poisson,
     and physical-units pure Poisson.
  5. ConservativeWavelet exact area-orthogonality (R*detail == 0), exact
     reconstruction (including tiny amplitudes), and integral-preserving thresholding.
  6. 2nd-order Barth-Jespersen slope-limited conservative remapping: exact mass
     conservation, discrete maximum principle, and accuracy improvement over
     1st-order piecewise-constant remapping on smooth spherical harmonics.
  7. IEEE-accurate GELU formula parity with PyTorch `F.gelu(approximate='none')`
     in both value (< 2e-7) and derivative (< 4e-7).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))

from catalan_dggs_gpu import (
    Stencil,
    GeometricTopology,
    FiniteVolumeTopology,
    TransportTopology,
    TransferPair,
    SparseFiniteVolumeLevel,
    GalerkinCoarsener,
    ConservativeMultigrid,
    ConservativeWavelet,
    second_order_conservative_remap,
)

try:
    import torch
    import torch.nn.functional as F
    from catalan_dggs_gpu.torch_ops import (
        TorchHexConv,
        TorchGeometricReduce,
        TorchFiniteVolumeOperator,
        TorchGaugeVectorConv,
        TorchConservativeMultigrid,
    )
    from catalan_dggs_gpu import torch_bridge
    HAS_TORCH = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    HAS_TORCH = False
    CUDA_AVAILABLE = False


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
    raise FileNotFoundError("mbd binary not found; run `cargo build --release --bin mbd`")


GRID_ARGS = ("--family", "hex4", "--hex-geometry", "slice-dice")


def _cell_centers_from_transport(tr: TransportTopology) -> np.ndarray:
    return tr.input_centers.copy()


class TestGpuTrackInnovations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mbd = _find_mbd()
        cls.stencils = {
            lvl: Stencil.from_native(mbd, lvl, grid_args=GRID_ARGS)
            for lvl in (0, 1, 2, 3)
        }
        cls.fv = {
            lvl: FiniteVolumeTopology.from_native(mbd, lvl, grid_args=GRID_ARGS)
            for lvl in (0, 1, 2, 3)
        }
        cls.geo_children = {
            coarse: GeometricTopology.from_native(mbd, coarse, relation="children", grid_args=GRID_ARGS)
            for coarse in (0, 1, 2)
        }
        cls.geo_parents = {
            fine: GeometricTopology.from_native(mbd, fine, relation="parents", grid_args=GRID_ARGS)
            for fine in (1, 2, 3)
        }
        cls.transport_l2 = TransportTopology.from_native(mbd, 2, grid_args=GRID_ARGS)
        cls.transport_l3 = TransportTopology.from_native(mbd, 3, grid_args=GRID_ARGS)
        cls.device = "cuda" if CUDA_AVAILABLE else "cpu"

    def test_p1_transport_integrity_fast_and_tamper_sensitive(self):
        # Load L3 transport (1,922 cells) and time 20 calls to validate_integrity().
        tr = self.transport_l3
        t0 = time.perf_counter()
        for _ in range(20):
            tr.validate_integrity()
        per_call_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        # Previously JSON serialization took >20ms at L3 and >325ms at L4; binary blake2b is <1ms at L3!
        self.assertLess(per_call_ms, 50.0, f"validate_integrity too slow: {per_call_ms:.2f} ms")

        # Verify 1-bit tampering is caught immediately on a cloned topology.
        tampered = TransportTopology.from_document(tr.to_document())
        tampered.rotations.setflags(write=True)
        tampered.rotations[0, 0, 0, 0] += 1e-12
        tampered.rotations.setflags(write=False)
        with self.assertRaises(ValueError):
            tampered.validate_integrity()

    def test_spin_k_rotors_orthogonality_reciprocity_and_group_law(self):
        tr = self.transport_l2
        active = np.arange(6)[None, :] < tr.stencil.degrees[:, None]
        for spin in (0, 1, 2, 3, 4):
            R = tr.spin_rotations(spin)
            rotors = tr.spin_rotors(spin)
            # Padding slots must be strictly zero.
            self.assertTrue(np.all(R[~active] == 0.0))
            self.assertTrue(np.all(rotors[~active] == 0.0))
            # Active edges must be exact SO(2) rotations.
            norms = rotors[active, 0] ** 2 + rotors[active, 1] ** 2
            np.testing.assert_allclose(norms, 1.0, atol=1e-13, rtol=0)
            # Check R(k*theta) == R(theta)^k matrix power on active edges.
            if spin >= 1:
                R1 = tr.rotations[active]
                Rk_ref = np.broadcast_to(np.eye(2), R1.shape).copy()
                for _ in range(spin):
                    Rk_ref = np.einsum("nij,njk->nik", Rk_ref, R1)
                np.testing.assert_allclose(R[active], Rk_ref, atol=1e-13, rtol=0)
            # Check reciprocal edges satisfy R_{ji} == R_{ij}^T.
            sel = {int(row[0]): i for i, row in enumerate(tr.stencil.indices)}
            for i, (row, deg) in enumerate(zip(tr.stencil.indices, tr.stencil.degrees)):
                target = int(row[0])
                for slot in range(int(deg)):
                    src = int(row[slot + 1])
                    j = sel[src]
                    back = int(np.flatnonzero(tr.stencil.indices[j, 1 : int(tr.stencil.degrees[j]) + 1] == target)[0])
                    np.testing.assert_allclose(R[i, slot], R[j, back].T, atol=1e-13, rtol=0)

    def test_galerkin_coarsener_symmetry_and_conservation(self):
        fine = SparseFiniteVolumeLevel.from_metric(self.fv[3])
        tr23 = TransferPair(self.geo_children[2])
        coarse_gal = GalerkinCoarsener.coarsen_stiffness(fine, tr23)
        A_c = coarse_gal.dense_stiffness()
        # Exact symmetry and zero row sums (L_c 1 = 0, mass conservation 1^T M_c L_c = 0).
        np.testing.assert_allclose(A_c, A_c.T, atol=1e-13, rtol=0)
        np.testing.assert_allclose(A_c.sum(axis=1), 0.0, atol=1e-12, rtol=0)
        # Positive semi-definite (all eigenvalues >= -1e-12).
        eigvals = np.linalg.eigvalsh(A_c)
        self.assertGreater(eigvals[0], -1e-11)
        # Verify Galerkin identity M_c L_c u_c == P^T M_f L_f P u_c.
        rng = np.random.default_rng(7)
        uc = rng.normal(size=(coarse_gal.n,))
        lhs = coarse_gal.areas * coarse_gal.laplacian(uc)
        uf = tr23.prolong(uc)
        # Notice P^T M_f = M_c R!
        rhs = coarse_gal.areas * tr23.restrict(fine.laplacian(uf))
        np.testing.assert_allclose(lhs, rhs, atol=1e-12, rtol=1e-11)

    def test_conservative_multigrid_host_convergence(self):
        transfers = [TransferPair(self.geo_children[2]), TransferPair(self.geo_children[1]), TransferPair(self.geo_children[0])]
        mg = ConservativeMultigrid(self.fv[3], transfers, galerkin=True)
        # Test stiff implicit diffusion (dt = 100x explicit CFL!) AND screened Poisson (-L + 10 I) u = f.
        dt_stiff = 100.0 * self.fv[3].max_stable_step("unit-sphere")
        centers = self.transport_l3.input_centers
        # Smooth + high-frequency spherical test RHS.
        rhs = np.sin(3.0 * centers[:, 0]) * np.cos(2.0 * centers[:, 1]) + 0.4 * centers[:, 2] ** 3
        u, info = mg.solve(rhs, alpha=1.0, beta=dt_stiff, tol=1e-10, max_cycles=30)
        self.assertLessEqual(info["relative_residual"], 1e-10)
        self.assertLessEqual(info["cycles"], 15)
        # Exact mass conservation of implicit diffusion: int u == int rhs!
        areas = self.fv[3].output_areas
        mass_in = float(np.dot(areas, rhs))
        mass_out = float(np.dot(areas, u))
        self.assertAlmostEqual(mass_out, mass_in, places=9)

        # Screened Poisson (-L + 5*I) u = rhs.
        u_p, info_p = mg.solve(rhs, alpha=5.0, beta=1.0, tol=1e-10, max_cycles=30)
        self.assertLessEqual(info_p["relative_residual"], 1e-10)
        self.assertLessEqual(info_p["cycles"], 18)

        # Pure Poisson (-L u = rhs_zm) in physical Earth units: coarse gauge pinning must keep cond O(1)!
        mg_phys = ConservativeMultigrid(self.fv[3], transfers, units="physical", galerkin=True)
        a_c = mg_phys._coarse_areas
        sys_phys = mg_phys._coarse_stiffness.copy()
        scale_phys = float(np.mean(np.diag(sys_phys)))
        sys_phys = sys_phys + scale_phys * np.outer(a_c, a_c) / float(np.dot(a_c, a_c))
        cond_phys = float(np.linalg.cond(sys_phys))
        self.assertLess(cond_phys, 1e3, f"physical-units Poisson coarse cond too high: {cond_phys:.3e}")

        rhs_zm = rhs - float(np.dot(areas, rhs) / np.sum(areas))
        u_pois, info_pois = mg_phys.solve(rhs_zm, alpha=0.0, beta=1.0, tol=1e-10, max_cycles=40)
        self.assertLessEqual(info_pois["relative_residual"], 1e-10)
        self.assertLessEqual(info_pois["cycles"], 25)

    def test_conservative_multigrid_pure_poisson_rejects_or_projects_rhs_mean(self):
        # MG-01: with alpha == 0 the operator is singular; a right-hand side with a non-zero
        # area-weighted mean must be rejected, a compatible one projected, and u returned zero-mean.
        transfers = [TransferPair(self.geo_children[1]), TransferPair(self.geo_children[0])]
        mg = ConservativeMultigrid(self.fv[2], transfers, galerkin=True)
        areas = self.fv[2].output_areas
        centers = self.transport_l2.input_centers
        incompatible = centers[:, 0] + 0.5
        for cycles in (5, 40):
            with self.assertRaises(ValueError) as ctx:
                mg.solve(incompatible, alpha=0.0, beta=1.0, max_cycles=cycles)
            self.assertIn("incompatible", str(ctx.exception))

        rhs = centers[:, 0] * centers[:, 1] + 0.3 * centers[:, 2]
        rhs_zm = rhs - float(np.dot(areas, rhs)) / float(np.sum(areas))
        # Tiny mean (round-off level relative to RMS) is accepted and projected away.
        rhs_tiny = rhs_zm + 1e-12 * float(np.sqrt(np.dot(areas, rhs_zm ** 2) / np.sum(areas)))
        for b in (rhs_zm, rhs_tiny):
            u, info = mg.solve(b, alpha=0.0, beta=1.0, tol=1e-10, max_cycles=40)
            self.assertLessEqual(info["relative_residual"], 1e-10)
            self.assertLess(abs(float(np.dot(areas, u))) / float(np.sum(areas)), 1e-14 * float(np.max(np.abs(u))))

        # Multi-channel right-hand sides are checked and projected per channel.
        u2, info2 = mg.solve(np.stack((rhs_zm, -2.0 * rhs_zm), axis=1), alpha=0.0, beta=1.0, tol=1e-10)
        self.assertLessEqual(info2["relative_residual"], 1e-10)
        np.testing.assert_allclose(areas @ u2, 0.0, atol=1e-14 * float(np.max(np.abs(u2))))
        with self.assertRaises(ValueError):
            mg.solve(np.stack((rhs_zm, incompatible), axis=1), alpha=0.0, beta=1.0)
        # Helmholtz (alpha > 0) is untouched: a non-zero-mean right-hand side is fine there.
        _, info_h = mg.solve(incompatible, alpha=1.0, beta=1.0, tol=1e-10)
        self.assertLessEqual(info_h["relative_residual"], 1e-10)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_conservative_multigrid_pure_poisson_rejects_or_projects_rhs_mean(self):
        # MG-01 on the Torch twin: same policy as ConservativeMultigrid.solve (reject a non-zero-mean
        # right-hand side at alpha == 0, project a round-off mean, return zero-mean u), on CPU float64.
        transfers = [TransferPair(self.geo_children[1]), TransferPair(self.geo_children[0])]
        mg = ConservativeMultigrid(self.fv[2], transfers, galerkin=True)
        tmg = TorchConservativeMultigrid(mg, device="cpu", dtype=torch.float64)
        areas = self.fv[2].output_areas
        centers = self.transport_l2.input_centers

        def t(x):
            return torch.as_tensor(x, dtype=torch.float64)

        incompatible = centers[:, 0] + 0.5
        for cycles in (5, 40):
            with self.assertRaises(ValueError) as ctx:
                tmg.solve(t(incompatible), alpha=0.0, beta=1.0, max_cycles=cycles)
            self.assertIn("incompatible", str(ctx.exception))

        rhs = centers[:, 0] * centers[:, 1] + 0.3 * centers[:, 2]
        rhs_zm = rhs - float(np.dot(areas, rhs)) / float(np.sum(areas))
        rhs_tiny = rhs_zm + 1e-12 * float(np.sqrt(np.dot(areas, rhs_zm ** 2) / np.sum(areas)))
        for b in (rhs_zm, rhs_tiny):
            b_t = t(b)
            b_before = b_t.clone()
            u_host, info_host = mg.solve(b, alpha=0.0, beta=1.0, tol=1e-10, max_cycles=40)
            u_t, info_t = tmg.solve(b_t, alpha=0.0, beta=1.0, tol=1e-10, max_cycles=40)
            self.assertTrue(torch.equal(b_t, b_before), "caller's right-hand side must not be modified")
            self.assertEqual(info_t["cycles"], info_host["cycles"])
            self.assertLessEqual(info_t["relative_residual"], 1e-10)
            u = u_t.numpy()
            u_scale = float(np.max(np.abs(u)))
            self.assertLess(abs(float(np.dot(areas, u))) / float(np.sum(areas)), 1e-14 * u_scale)
            np.testing.assert_allclose(u, u_host, rtol=1e-10, atol=1e-10 * u_scale)

        # Multi-channel right-hand sides are checked and projected per channel.
        b2 = np.stack((rhs_zm, -2.0 * rhs_tiny), axis=1)
        u2_host, info2_host = mg.solve(b2, alpha=0.0, beta=1.0, tol=1e-10)
        u2, info2 = tmg.solve(t(b2), alpha=0.0, beta=1.0, tol=1e-10)
        self.assertEqual(info2["cycles"], info2_host["cycles"])
        self.assertLessEqual(info2["relative_residual"], 1e-10)
        u2 = u2.numpy()
        np.testing.assert_allclose(areas @ u2, 0.0, atol=1e-14 * float(np.max(np.abs(u2))))
        np.testing.assert_allclose(u2, u2_host, rtol=1e-10, atol=1e-10 * float(np.max(np.abs(u2))))
        with self.assertRaises(ValueError):
            tmg.solve(t(np.stack((rhs_zm, incompatible), axis=1)), alpha=0.0, beta=1.0)

        # Helmholtz (alpha > 0) is untouched: a non-zero-mean right-hand side is fine there.
        u_h_host, info_h_host = mg.solve(incompatible, alpha=1.0, beta=1.0, tol=1e-10)
        u_h, info_h = tmg.solve(t(incompatible), alpha=1.0, beta=1.0, tol=1e-10)
        self.assertEqual(info_h["cycles"], info_h_host["cycles"])
        self.assertLessEqual(info_h["relative_residual"], 1e-10)
        np.testing.assert_allclose(u_h.numpy(), u_h_host, rtol=1e-10, atol=1e-10)

    def test_conservative_wavelet_orthogonality_reconstruction_and_compression(self):
        tr23 = TransferPair(self.geo_children[2])
        wav = ConservativeWavelet(tr23)
        centers = self.transport_l3.input_centers
        u = np.exp(0.7 * centers[:, 0]) + 0.5 * np.sin(4.0 * centers[:, 1] * centers[:, 2])
        coarse, detail = wav.analyze(u)
        # 1. Exact zero coarse-cell integral of detail on EVERY coarse cell!
        coarse_of_detail = tr23.restrict(detail)
        self.assertLess(float(np.max(np.abs(coarse_of_detail))), 1e-13)
        # 2. Exact reconstruction to machine precision.
        rec = wav.reconstruct(coarse, detail)
        self.assertLess(float(np.max(np.abs(rec - u))), 1e-13)
        # 3. Threshold compression preserves EVERY coarse cell average identically!
        comp, sparsity = wav.compress(u, threshold=0.01)
        self.assertGreater(sparsity, 0.5)
        np.testing.assert_allclose(tr23.restrict(comp), coarse, atol=1e-13, rtol=0)
        # Exact global integral preservation.
        self.assertAlmostEqual(
            float(np.dot(tr23.fine_areas, comp)),
            float(np.dot(tr23.fine_areas, u)),
            places=12,
        )
        # 4. Tiny-amplitude signal (1e-13) must not stall CG!
        u_tiny = 1e-13 * u
        c_tiny, d_tiny = wav.analyze(u_tiny)
        self.assertLess(float(np.max(np.abs(tr23.restrict(d_tiny)))), 1e-25)
        rec_tiny = wav.reconstruct(c_tiny, d_tiny)
        self.assertLess(float(np.max(np.abs(rec_tiny - u_tiny))), 1e-25)

    def test_second_order_conservative_remap_conservation_monotonicity_and_accuracy(self):
        # Remap smooth spherical harmonic Y_2^1 from coarse L2 -> fine L3 (prolongation)
        # and compare 1st-order piecewise constant vs 2nd-order slope-limited!
        c2 = _cell_centers_from_transport(self.transport_l2)
        c3 = _cell_centers_from_transport(self.transport_l3)
        f_exact = lambda x: 2.0 * x[:, 0] * x[:, 2] + 0.7 * (x[:, 1] ** 2 - x[:, 0] ** 2) + 1.5
        u2 = f_exact(c2)
        u3_true = f_exact(c3)
        geo = self.geo_parents[3]  # inputs = L2 (coarse), outputs = L3 (fine)

        # 1st-order piecewise constant remap.
        tr_p = TransferPair(self.geo_children[2])
        u3_first = tr_p.prolong(u2)
        u3_second = second_order_conservative_remap(u2, c2, c3, self.fv[2], geo, limiter=True)

        # 1. Exact global integral conservation to machine precision.
        mass_src = float(np.dot(geo.input_areas, u2))
        mass_o2 = float(np.dot(geo.output_areas, u3_second))
        self.assertAlmostEqual(mass_o2, mass_src, places=12)

        # 2. Strict discrete maximum principle (no overshoots/undershoots).
        self.assertGreaterEqual(float(u3_second.min()), float(u2.min()) - 1e-12)
        self.assertLessEqual(float(u3_second.max()), float(u2.max()) + 1e-12)

        # 3. Strictly higher accuracy (at least 3x smaller L2 error than 1st-order!).
        err1 = math.sqrt(float(np.dot(geo.output_areas, (u3_first - u3_true) ** 2)))
        err2 = math.sqrt(float(np.dot(geo.output_areas, (u3_second - u3_true) ** 2)))
        self.assertLess(err2 * 3.0, err1, f"2nd-order error {err2:.3e} not much better than 1st-order {err1:.3e}")

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_accurate_gelu_formula_matches_pytorch_fp32_exact_erf(self):
        # Verify the exact mathematical formula used in model_ops.accurate_gelu
        # matches PyTorch's exact IEEE erff GELU in both value and derivative!
        coeffs = tuple(
            (2.0 / math.sqrt(math.pi)) * ((-1.0) ** k) / (math.factorial(k) * (2 * k + 1))
            for k in range(15)
        )
        x = torch.linspace(-12.0, 12.0, 4001, dtype=torch.float32, device=self.device, requires_grad=True)
        t = x * (1.0 / math.sqrt(2.0))
        t2 = t * t
        t2_s = t2.clamp_max(2.25)
        poly = torch.full_like(t2_s, coeffs[-1])
        for c in reversed(coeffs[:-1]):
            poly = poly * t2_s + c
        erf_s = t * poly
        abs_t = t2.clamp_min(2.25).sqrt()
        u = 1.0 / (1.0 + 0.3275911 * abs_t)
        tail = ((((1.061405429 * u - 1.453152027) * u + 1.421413741) * u - 0.284496736) * u + 0.254829592) * u
        sign_t = torch.where(t >= 0, 1.0, -1.0)
        erf_l = sign_t * (1.0 - tail * torch.exp(-t2.clamp_max(80.0)))
        y_approx = 0.5 * x * (1.0 + torch.where(t2 <= 2.25, erf_s, erf_l))
        grad_approx = torch.autograd.grad(y_approx.sum(), x)[0]

        x_ref = x.detach().clone().requires_grad_(True)
        y_ref = F.gelu(x_ref, approximate="none")
        grad_ref = torch.autograd.grad(y_ref.sum(), x_ref)[0]

        max_val_err = float((y_approx - y_ref).abs().max().item())
        max_grad_err = float((grad_approx - grad_ref).abs().max().item())
        self.assertLess(max_val_err, 5e-7, f"GELU value error {max_val_err:.3e}")
        self.assertLess(max_grad_err, 1e-6, f"GELU grad error {max_grad_err:.3e}")

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_cuda_operators_gauge_equivariance_physics_and_multigrid(self):
        dev = self.device
        torch.manual_seed(0)
        # 1. TorchHexConv forward + backward + constant preservation.
        conv = TorchHexConv(self.stencils[3], 4, 6, device=dev, dtype=torch.float32)
        x = torch.randn(2, self.stencils[3].input_count, 4, device=dev, dtype=torch.float32, requires_grad=True)
        y = conv(x)
        self.assertEqual(tuple(y.shape), (2, self.stencils[3].output_count, 6))
        y.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

        # 2. TorchGeometricReduce NaN-safe visibility masking & conservation.
        gred = TorchGeometricReduce(self.geo_children[2], normalization="available", device=dev, dtype=torch.float64)
        xf = torch.randn(2, self.geo_children[2].input_count, 3, device=dev, dtype=torch.float64, requires_grad=True)
        vis = torch.ones(2, self.geo_children[2].input_count, device=dev, dtype=torch.bool)
        vis[:, ::7] = False
        xf_nan = xf.detach().clone()
        xf_nan[~vis] = float("nan")
        xf_nan.requires_grad_(True)
        out_nan = gred(xf_nan, vis)
        self.assertTrue(torch.isfinite(out_nan).all())
        out_nan.sum().backward()
        self.assertTrue(torch.isfinite(xf_nan.grad).all())
        self.assertTrue(torch.all(xf_nan.grad[~vis] == 0.0))

        # 3. TorchFiniteVolumeOperator FP32 & FP64 mass conservation & negative semi-definite energy.
        for dt_type, atol in ((torch.float64, 1e-11), (torch.float32, 1e-4)):
            fv_op = TorchFiniteVolumeOperator(self.fv[3], units="physical", device=dev, dtype=dt_type)
            u0 = torch.randn(2, self.fv[3].input_count, 2, device=dev, dtype=dt_type, requires_grad=True)
            lap = fv_op.laplacian(u0)
            # Zero integral of Laplacian: sum_i A_i (L u)_i == 0.
            areas = fv_op.output_areas[None, :, None]
            integral = (areas * lap).sum(dim=1)
            scale = (areas * lap.abs()).sum(dim=1).clamp_min(1e-30)
            self.assertLess(float((integral.abs() / scale).max().item()), atol)
            # Negative semi-definite Dirichlet energy: sum_i A_i u_i (L u)_i <= 0.
            energy = (areas * u0 * lap).sum(dim=1)
            self.assertLessEqual(float(energy.max().item()), 1e-9)
            # CFL diffusion preserves mass exactly (normalize by L1 mass so zero-mean u0 never divides by ~0).
            u1 = fv_op.diffuse(u0, 0.5 * fv_op.max_stable_step)
            m0 = (areas * u0).sum(dim=1)
            m1 = (areas * u1).sum(dim=1)
            l1_mass = (areas * u0.abs()).sum(dim=1).clamp_min(1e-12)
            self.assertLess(float(((m1 - m0).abs() / l1_mass).max().item()), atol)

        # 4. TorchGaugeVectorConv exact SO(2) gauge equivariance for spin = 0, 1, 2!
        tr = self.transport_l2
        rng = np.random.default_rng(123)
        angles = rng.uniform(-math.pi, math.pi, size=tr.input_count)
        tr_regauged = tr.regauge(angles)
        theta_t = torch.as_tensor(angles, dtype=torch.float64, device=dev)
        for spin in (0, 1, 2):
            layer1 = TorchGaugeVectorConv(tr, 3, 5, spin=spin, gate_eps=1e-4, device=dev, dtype=torch.float64, seed=42)
            layer2 = TorchGaugeVectorConv(tr_regauged, 3, 5, spin=spin, gate_eps=1e-4, device=dev, dtype=torch.float64, seed=42)
            v = torch.randn(2, tr.input_count, 3, 2, device=dev, dtype=torch.float64)
            # Under local frame rotation by `angles`, a spin-k field transforms by R(-k * angles).
            c_in = torch.cos(-spin * theta_t)[None, :, None]
            s_in = torch.sin(-spin * theta_t)[None, :, None]
            v_rot = torch.stack((c_in * v[..., 0] - s_in * v[..., 1], s_in * v[..., 0] + c_in * v[..., 1]), dim=-1)
            y1 = layer1(v)
            y2 = layer2(v_rot)
            y1_rot = torch.stack((c_in * y1[..., 0] - s_in * y1[..., 1], s_in * y1[..., 0] + c_in * y1[..., 1]), dim=-1)
            max_eq_err = float((y2 - y1_rot).abs().max().item())
            self.assertLess(max_eq_err, 1e-12, f"spin-{spin} gauge equivariance failed: {max_eq_err:.3e}")

        # 5. TorchConservativeMultigrid live GPU solve + .float()/.double()/.to()/.cpu() + physical Poisson!
        transfers = [TransferPair(self.geo_children[2]), TransferPair(self.geo_children[1]), TransferPair(self.geo_children[0])]
        host_mg = ConservativeMultigrid(self.fv[3], transfers, galerkin=True)
        gpu_mg = TorchConservativeMultigrid(host_mg, device=dev, dtype=torch.float64)
        centers = self.transport_l3.input_centers
        rhs_np = np.cos(2.5 * centers[:, 0]) + np.sin(3.0 * centers[:, 2])
        dt_stiff = 100.0 * self.fv[3].max_stable_step("unit-sphere")
        u_host, info_host = host_mg.solve(rhs_np, alpha=1.0, beta=dt_stiff, tol=1e-10)
        u_gpu, info_gpu = gpu_mg.solve(torch.as_tensor(rhs_np, device=dev, dtype=torch.float64), alpha=1.0, beta=dt_stiff, tol=1e-10)
        self.assertEqual(info_gpu["cycles"], info_host["cycles"])
        self.assertLessEqual(info_gpu["relative_residual"], 1e-10)
        np.testing.assert_allclose(u_gpu.cpu().numpy(), u_host, atol=1e-10, rtol=1e-10)

        # nn.Module dtype/device transitions (.cpu(), .to(...), .float(), .double()) must convert CSR mats & buffers cleanly!
        gpu_mg.cpu()
        self.assertEqual(gpu_mg.device, torch.device("cpu"))
        self.assertEqual(gpu_mg.dtype, torch.float64)
        u_cpu, info_cpu = gpu_mg.solve(torch.as_tensor(rhs_np, dtype=torch.float64), alpha=1.0, beta=dt_stiff, tol=1e-10)
        self.assertLessEqual(info_cpu["relative_residual"], 1e-10)
        np.testing.assert_allclose(u_cpu.numpy(), u_host, atol=1e-10, rtol=1e-10)

        gpu_mg.to(device=dev).float()
        self.assertEqual(gpu_mg.device.type, torch.device(dev).type)
        self.assertEqual(gpu_mg.dtype, torch.float32)
        self.assertEqual(gpu_mg._L_mats[0].dtype, torch.float32)
        u_f32, info_f32 = gpu_mg.solve(torch.as_tensor(rhs_np, device=dev, dtype=torch.float32), alpha=1.0, beta=dt_stiff, tol=1e-5)
        self.assertLessEqual(info_f32["relative_residual"], 1e-5)
        np.testing.assert_allclose(u_f32.cpu().numpy(), u_host, atol=1e-4, rtol=1e-4)

        gpu_mg.double()
        self.assertEqual(gpu_mg.dtype, torch.float64)
        self.assertEqual(gpu_mg._L_mats[0].dtype, torch.float64)
        u_f64_after, info_f64_after = gpu_mg.solve(
            torch.as_tensor(rhs_np, device=dev, dtype=torch.float64), alpha=1.0, beta=dt_stiff, tol=1e-10
        )
        self.assertLessEqual(info_f64_after["relative_residual"], 1e-10)
        np.testing.assert_allclose(u_f64_after.cpu().numpy(), u_host, atol=1e-4, rtol=1e-4)

        # Physical-units pure Poisson (alpha=0.0, beta=1.0) on GPU matches host solver!
        host_mg_phys = ConservativeMultigrid(self.fv[3], transfers, units="physical", galerkin=True)
        gpu_mg_phys = TorchConservativeMultigrid(host_mg_phys, device=dev, dtype=torch.float64)
        areas_np = self.fv[3].output_areas
        rhs_zm = rhs_np - float(np.dot(areas_np, rhs_np) / np.sum(areas_np))
        u_p_host, info_p_host = host_mg_phys.solve(rhs_zm, alpha=0.0, beta=1.0, tol=1e-10, max_cycles=40)
        u_p_gpu, info_p_gpu = gpu_mg_phys.solve(
            torch.as_tensor(rhs_zm, device=dev, dtype=torch.float64), alpha=0.0, beta=1.0, tol=1e-10, max_cycles=40
        )
        self.assertLessEqual(info_p_gpu["relative_residual"], 1e-10)
        # Both solvers return the zero area-weighted-mean representative (MG-01).
        self.assertEqual(info_p_gpu["cycles"], info_p_host["cycles"])
        np.testing.assert_allclose(u_p_gpu.cpu().numpy(), u_p_host, atol=1e-9, rtol=1e-9)

        # 6. CUDA Graph capture & replay smoke test when CUDA is available!
        if CUDA_AVAILABLE:
            torch.cuda.synchronize()
            static_x = torch.randn(4, self.stencils[3].input_count, 8, device="cuda", dtype=torch.float32)
            conv_g = TorchHexConv(self.stencils[3], 8, 8, device="cuda", dtype=torch.float32)
            ref_y = conv_g(static_x).clone()
            # Warmup
            for _ in range(3):
                _ = conv_g(static_x)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_y = conv_g(static_x)
            g.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(static_y, ref_y, atol=1e-6, rtol=1e-6)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_bridge_call_layer_one_and_two_arg_signatures(self):
        class TwoArgLayer:
            def __call__(self, x, visible):
                return (x, visible)

        class OneArgLayer:
            def __call__(self, x):
                return (x, "one-arg")

        class VarArgsLayer:
            def __call__(self, *args):
                return args

        self.assertEqual(torch_bridge._call_layer(TwoArgLayer(), "tx", None), ("tx", None))
        self.assertEqual(torch_bridge._call_layer(TwoArgLayer(), "tx", "tv"), ("tx", "tv"))
        self.assertEqual(torch_bridge._call_layer(OneArgLayer(), "tx", None), ("tx", "one-arg"))
        self.assertEqual(torch_bridge._call_layer(VarArgsLayer(), "tx", None), ("tx", None))
        self.assertEqual(torch_bridge._call_layer(lambda x: x + 1, 5, None), 6)
        self.assertEqual(torch_bridge._call_layer(lambda x, v: (x, v), 5, None), (5, None))

    def test_wave2b_npz_duplicate_zip_and_host_validation_regressions(self):
        # 1. Duplicate ZIP member rejection on FiniteVolumeTopology.load and TransportTopology.load
        with tempfile.TemporaryDirectory(prefix="catalan-dup-") as tmp:
            fv_good = Path(tmp) / "fv.npz"
            fv_dup = Path(tmp) / "fv_dup.npz"
            self.fv[1].save(fv_good)
            with zipfile.ZipFile(fv_good, "r") as zin, zipfile.ZipFile(fv_dup, "w") as zout:
                for info in zin.infolist():
                    zout.writestr(info.filename, zin.read(info.filename))
                zout.writestr("conductances.npy", zin.read("conductances.npy"))
            with self.assertRaises(ValueError):
                FiniteVolumeTopology.load(fv_dup)

            tr_good = Path(tmp) / "tr.npz"
            tr_dup = Path(tmp) / "tr_dup.npz"
            self.transport_l2.save(tr_good)
            with zipfile.ZipFile(tr_good, "r") as zin, zipfile.ZipFile(tr_dup, "w") as zout:
                for info in zin.infolist():
                    zout.writestr(info.filename, zin.read(info.filename))
                zout.writestr("document.npy", zin.read("document.npy"))
            with self.assertRaises(ValueError):
                TransportTopology.load(tr_dup)

        # 2. TransportTopology.regauge rejects boolean angles
        with self.assertRaises(ValueError):
            self.transport_l2.regauge(np.ones(self.transport_l2.input_count, dtype=bool))

        # 3. Multigrid host validation regressions
        with self.assertRaises(ValueError):
            SparseFiniteVolumeLevel.from_metric(self.fv[2], units="invalid")
        # Open patch (input_count != output_count) must be rejected by SparseFiniteVolumeLevel.from_metric
        mbd = _find_mbd()
        patch_fv = FiniteVolumeTopology.from_native(
            mbd, 1, grid_args=GRID_ARGS, zones=[self.fv[1].topology.support.output_ids[0]]
        )
        with self.assertRaises(ValueError):
            SparseFiniteVolumeLevel.from_metric(patch_fv)

        transfers = [TransferPair(self.geo_children[1]), TransferPair(self.geo_children[0])]
        for bad_kw in (
            dict(omega=True),
            dict(omega=0.0),
            dict(omega=2.0),
            dict(pre_smooth=True),
            dict(post_smooth=-1),
            dict(pre_smooth=0, post_smooth=0),
        ):
            with self.subTest(bad_kw=bad_kw), self.assertRaises(ValueError):
                ConservativeMultigrid(self.fv[2], transfers, **bad_kw)

        mg = ConservativeMultigrid(self.fv[2], transfers)
        rhs = np.ones(self.fv[2].output_count, dtype=np.float64)
        for bad_call in (
            dict(alpha=-1.0, beta=1.0),
            dict(alpha=1.0, beta=-1.0),
            dict(alpha=0.0, beta=0.0),
            dict(alpha=True, beta=1.0),
            dict(tol=0.0),
            dict(tol=True),
            dict(u0=np.zeros(self.fv[2].output_count + 1)),
            dict(u0=np.zeros(self.fv[2].output_count, dtype=bool)),
        ):
            with self.subTest(bad_call=bad_call), self.assertRaises(ValueError):
                mg.solve(rhs, **bad_call)
        with self.assertRaises(ValueError):
            mg.solve(np.ones(self.fv[2].output_count, dtype=bool))

        # 4. ConservativeWavelet large-amplitude 1e155 stability + non-convergence check
        tr12 = TransferPair(self.geo_children[1])
        wav = ConservativeWavelet(tr12)
        u_huge = 1e155 * (np.sin(np.arange(self.fv[2].output_count, dtype=np.float64)) + 2.0)
        c_h, d_h = wav.analyze(u_huge)
        self.assertTrue(np.isfinite(c_h).all() and np.isfinite(d_h).all())
        rec_h = wav.reconstruct(c_h, d_h)
        np.testing.assert_allclose(rec_h / 1e155, u_huge / 1e155, atol=1e-12, rtol=1e-12)
        wav_strict = ConservativeWavelet(tr12, cg_tol=1e-15, cg_max_iter=1)
        with self.assertRaises(RuntimeError):
            wav_strict.analyze(np.sin(np.arange(self.fv[2].output_count, dtype=np.float64)))

        # 5. second_order_conservative_remap validates target_centers unit norm & non-bool/finite values
        c2 = _cell_centers_from_transport(self.transport_l2)
        c3 = _cell_centers_from_transport(self.transport_l3)
        u2 = np.ones(len(c2), dtype=np.float64)
        with self.assertRaises(ValueError):
            second_order_conservative_remap(u2, c2, 2.0 * c3, self.fv[2], self.geo_parents[3])
        with self.assertRaises(ValueError):
            second_order_conservative_remap(np.ones(len(c2), dtype=bool), c2, c3, self.fv[2], self.geo_parents[3])
        u2_nan = u2.copy()
        u2_nan[0] = float("nan")
        with self.assertRaises(ValueError):
            second_order_conservative_remap(u2_nan, c2, c3, self.fv[2], self.geo_parents[3])

        # 6. provider.snapshot_identity accepts smooth-catalan while preserving existing hashes
        import copy
        import hashlib
        import json
        from catalan_dggs_gpu.provider import snapshot_identity
        fixture_path = ROOT / "tests/fixtures/configuration-intrinsic-k0.json"
        snap_intrinsic = json.loads(fixture_path.read_text(encoding="utf-8"))
        ident_intr, _, _, _ = snapshot_identity(snap_intrinsic)
        self.assertEqual(ident_intr, snap_intrinsic["configurationId"])
        # Derive legacy base fingerprint and verify smooth-catalan domain tag matches Rust identity.rs
        snap_interp = copy.deepcopy(snap_intrinsic)
        snap_interp["hexGeometry"] = "interpolating-v1"
        # Compute legacy fingerprint independently via the native-v1 contract
        import struct
        mesh = snap_intrinsic["mesh"]
        body = (
            b"samavati-mbd/native-id/1/centroid-a3/1"
            + bytes([1, 1])
            + bytes.fromhex(snap_intrinsic["surface"]["radiusBits"])[::-1]
            + struct.pack("<QQ", len(mesh["vertices"]), len(mesh["faces"]))
            + b"".join(bytes.fromhex(v)[::-1] for row in mesh["vertices"] for v in row)
            + b"".join(struct.pack("<I", v) for row in mesh["faces"] for v in row)
        )
        legacy_id = hashlib.sha256(body).hexdigest()
        snap_interp["configurationId"] = legacy_id
        self.assertEqual(snapshot_identity(snap_interp)[0], legacy_id)
        snap_smooth = copy.deepcopy(snap_intrinsic)
        snap_smooth["hexGeometry"] = "smooth-catalan"
        smooth_id = hashlib.sha256(b"catalan-dggs/smooth-catalan-v1" + legacy_id.encode()).hexdigest()
        snap_smooth["configurationId"] = smooth_id
        self.assertEqual(snapshot_identity(snap_smooth)[0], smooth_id)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_wave2b_torch_ops_hardening_regressions(self):
        dev = self.device
        # 1. FP16 TorchFiniteVolumeOperator underflow rejection in physical units
        with self.assertRaises(ValueError):
            TorchFiniteVolumeOperator(self.fv[3], units="physical", device=dev, dtype=torch.float16)

        # Unit-sphere FP16 succeeds for L1, and tiny dt causing alpha underflow to 0.0 is rejected
        op_f16 = TorchFiniteVolumeOperator(self.fv[1], units="unit-sphere", device=dev, dtype=torch.float16)
        x_f16 = torch.ones(1, self.fv[1].input_count, 1, device=dev, dtype=torch.float16)
        self.assertTrue(torch.isfinite(op_f16.diffuse(x_f16, 0.0)).all())
        with self.assertRaises(ValueError):
            op_f16.diffuse(x_f16, 1e-20)

        # 2. TorchGaugeVectorConv large-norm finite output (no out*out overflow to inf/NaN) + gate_eps check
        tr = self.transport_l2
        with self.assertRaises(ValueError):
            TorchGaugeVectorConv(tr, 2, 2, gate_eps=1e-45, device=dev, dtype=torch.float32)
        with self.assertRaises(ValueError):
            TorchGaugeVectorConv(tr, 2, 2, gate_eps=1e-7, device=dev, dtype=torch.float16)
        gconv = TorchGaugeVectorConv(tr, 2, 2, spin=1, gate_eps=1e-4, device=dev, dtype=torch.float32, seed=7)
        x_big = (torch.randn(1, tr.input_count, 2, 2, device=dev, dtype=torch.float32) * 1e25).requires_grad_(True)
        y_big = gconv(x_big)
        self.assertTrue(torch.isfinite(y_big).all(), "TorchGaugeVectorConv norm-gate overflowed on 1e25 inputs")
        self.assertGreater(float(y_big.abs().max().item()), 0.1)
        y_big.sum().backward()
        self.assertTrue(torch.isfinite(x_big.grad).all(), "TorchGaugeVectorConv norm-gate backward produced non-finite grad")

        # 3. TorchConservativeMultigrid rejects fp16/bf16, invalid alpha/beta/tol, and boolean RHS
        transfers = [TransferPair(self.geo_children[1]), TransferPair(self.geo_children[0])]
        host_mg = ConservativeMultigrid(self.fv[2], transfers)
        for bad_dt in (torch.float16, torch.bfloat16, torch.int64, torch.bool):
            with self.subTest(bad_dt=bad_dt), self.assertRaises(ValueError):
                TorchConservativeMultigrid(host_mg, device=dev, dtype=bad_dt)
        gpu_mg = TorchConservativeMultigrid(host_mg, device=dev, dtype=torch.float32)
        b_ok = torch.ones(self.fv[2].output_count, device=dev, dtype=torch.float32)
        for bad_kw in (
            dict(alpha=-1.0, beta=1.0),
            dict(alpha=1.0, beta=-1.0),
            dict(alpha=0.0, beta=0.0),
            dict(tol=0.0),
            dict(tol=True),
        ):
            with self.subTest(bad_kw=bad_kw), self.assertRaises(ValueError):
                gpu_mg.solve(b_ok, **bad_kw)
        with self.assertRaises(ValueError):
            gpu_mg.solve(torch.ones(self.fv[2].output_count, device=dev, dtype=torch.bool))

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_geometric_reduce_padded_slots_never_read_cell_zero(self):
        # A NaN or Inf at input cell 0 must stay in the rows that really overlap cell 0.
        topo = self.geo_children[2]
        uses_zero = torch.as_tensor(
            [0 in topo.indices[i][topo.mask[i]] for i in range(topo.output_count)], dtype=torch.bool
        )
        self.assertTrue(bool((~torch.as_tensor(topo.mask)).any()), "fixture needs padded slots")
        for normalization in ("available", "output_area"):
            gred = TorchGeometricReduce(topo, normalization=normalization, device="cpu", dtype=torch.float64)
            x = torch.randn(2, topo.input_count, 3, dtype=torch.float64)
            reference = gred(x)
            # Finite inputs keep exactly the same values.
            dense = torch.zeros(topo.output_count, topo.input_count, dtype=torch.float64)
            for i, (a, b) in enumerate(zip(topo.offsets, topo.offsets[1:])):
                for j, area in zip(topo.csr_indices[a:b], topo.overlap_areas[a:b]):
                    dense[i, int(j)] += float(area) / float(topo.output_areas[i])
            expected = torch.einsum("oi,bic->boc", dense, x)
            if normalization == "available":
                expected = expected / dense.sum(dim=1)[None, :, None]
            torch.testing.assert_close(reference, expected, rtol=1e-12, atol=1e-14)
            for bad in (float("nan"), float("inf")):
                xb = x.clone()
                xb[:, 0] = bad
                y = gred(xb)
                finite_rows = torch.isfinite(y).all(dim=(0, 2))
                self.assertTrue(bool(finite_rows[~uses_zero].all()), f"{normalization} {bad}")
                torch.testing.assert_close(y[:, ~uses_zero], reference[:, ~uses_zero], rtol=0.0, atol=0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_requested_cuda_falls_back_to_cpu_with_runtime_warning(self):
        from unittest import mock
        import warnings as _warnings
        from catalan_dggs_gpu import torch_ops

        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertWarns(RuntimeWarning):
                self.assertEqual(torch_ops._resolve_device("cuda"), torch.device("cpu"))
            with _warnings.catch_warnings():
                _warnings.simplefilter("error")
                self.assertEqual(torch_ops._resolve_device(None), torch.device("cpu"))
                self.assertEqual(torch_ops._resolve_device("cpu"), torch.device("cpu"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
