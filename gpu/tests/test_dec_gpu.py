"""Host + PyTorch CUDA verification tests for `catalan_dggs_gpu.dec`."""
from __future__ import annotations

import copy
import gzip
import io
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))

from catalan_dggs_gpu.dec import SCHEMA, UNITS, DecComplex

try:
    import torch
    from catalan_dggs_gpu.dec import TorchDecOperator, TorchTopologicalNeuralOperator

    HAS_TORCH = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    HAS_TORCH = False
    CUDA_AVAILABLE = False


def _icosahedron_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Build exact outward-oriented unit-sphere icosahedron (V=12, E=30, F=20)."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array(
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
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int64,
    )
    return _orient_outward(verts, faces)


def _orient_outward(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    faces = faces.copy()
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    flip = np.einsum("ij,ij->i", a, np.cross(b - a, c - a)) < 0.0
    faces[flip, 1], faces[flip, 2] = faces[flip, 2].copy(), faces[flip, 1].copy()
    return verts, faces


def _subdivide_a4(verts: np.ndarray, faces: np.ndarray, steps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Aperture-4 spherical geodesic midpoint subdivision (strictly Delaunay on icosahedron)."""
    v = verts.copy()
    f = faces.copy()
    for _ in range(steps):
        v_list = v.tolist()
        mid_cache: dict[tuple[int, int], int] = {}

        def get_mid(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in mid_cache:
                p = np.array(v_list[key[0]]) + np.array(v_list[key[1]])
                p /= float(np.linalg.norm(p))
                mid_cache[key] = len(v_list)
                v_list.append(p.tolist())
            return mid_cache[key]

        new_faces = []
        for a, b, c in f.tolist():
            mab = get_mid(a, b)
            mbc = get_mid(b, c)
            mca = get_mid(c, a)
            new_faces.extend(
                [
                    [a, mab, mca],
                    [mab, b, mbc],
                    [mca, mbc, c],
                    [mab, mbc, mca],
                ]
            )
        v = np.asarray(v_list, dtype=np.float64)
        f = np.asarray(new_faces, dtype=np.int64)
    return _orient_outward(v, f)


class TestDecGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v0, f0 = _icosahedron_mesh()
        v2, f2 = _subdivide_a4(v0, f0, steps=2)  # V=162, E=480, F=320
        cls.c_small = DecComplex.from_primal_delaunay(v0, f0, radius_meters=6_371_007.180_918_474)
        cls.c_med = DecComplex.from_primal_delaunay(v2, f2, radius_meters=6_371_007.180_918_474)
        cls.device = "cuda" if CUDA_AVAILABLE else "cpu"

    def test_host_only_import_isolation(self):
        code = (
            "import sys, math, numpy as np; "
            f"sys.path.insert(0, {str(ROOT / 'gpu')!r}); "
            "from catalan_dggs_gpu.dec import DecComplex, SCHEMA, UNITS; "
            "assert 'torch' not in sys.modules, 'torch leaked on host import'; "
            "assert 'tinygrad' not in sys.modules, 'tinygrad leaked on host import'; "
            "assert 'scipy' not in sys.modules, 'scipy leaked on host import'; "
            "phi = (1.0 + math.sqrt(5.0)) / 2.0; "
            "v = np.array([[-1,phi,0],[1,phi,0],[-1,-phi,0],[1,-phi,0],"
            "[0,-1,phi],[0,1,phi],[0,-1,-phi],[0,1,-phi],"
            "[phi,0,-1],[phi,0,1],[-phi,0,-1],[-phi,0,1]], dtype=np.float64); "
            "v /= np.linalg.norm(v, axis=1, keepdims=True); "
            "f = np.array([[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],"
            "[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],"
            "[3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],"
            "[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]], dtype=np.int64); "
            "c = DecComplex.from_primal_delaunay(v, f); "
            "u = np.arange(c.edge_count, dtype=np.float64) * 0.1; "
            "res = c.helmholtz_hodge_decompose(u); "
            "assert res['orthogonality_error'] < 1e-12; "
            "assert 'torch' not in sys.modules and 'scipy' not in sys.modules and 'tinygrad' not in sys.modules"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_host_dec_identities_and_hhd(self):
        c = self.c_med
        self.assertEqual((c.vertex_count, c.edge_count, c.face_count), (162, 480, 320))
        diag = c.verify_complex()
        self.assertEqual(diag["max_d1_d0"], 0.0)
        self.assertLess(diag["max_div_skew_grad"], 1e-14)
        self.assertLess(diag["area_closure_primal"], 1e-11)
        self.assertLess(diag["area_closure_dual"], 1e-11)
        self.assertLess(diag["kite_closure_error"], 1e-12)
        self.assertGreater(diag["min_star1"], 0.0)
        self.assertLess(diag["trisk_skew_error"], 1e-14)

        rng = np.random.default_rng(42)
        phi = rng.normal(size=c.vertex_count)
        alpha = rng.normal(size=c.edge_count)
        gamma = rng.normal(size=c.face_count)
        u = rng.normal(size=c.edge_count)

        # Exact identities.
        self.assertLess(float(np.max(np.abs(c.d1(c.d0(phi))))), 1e-14)
        self.assertLess(float(np.max(np.abs(c.curl(c.grad(phi))))), 1e-12)
        psi_smooth = np.sin(1.7 * c.circumcenters[:, 0] - 0.8 * c.circumcenters[:, 1] + c.circumcenters[:, 2])
        self.assertLess(float(np.max(np.abs(c.div(c.skew_grad(psi_smooth))))), 1e-14)

        # Adjointness & commuting Laplacians.
        self.assertAlmostEqual(float(np.dot(c.d0(phi), alpha)), float(np.dot(phi, c.d0_transpose(alpha))), places=11)
        self.assertAlmostEqual(float(np.dot(c.d1(alpha), gamma)), float(np.dot(alpha, c.d1_transpose(gamma))), places=11)
        self.assertAlmostEqual(
            float(c.velocity_inner_product(u, c.grad(phi))),
            -float(np.sum(c.star0 * phi * c.div(u))),
            places=11,
        )
        self.assertAlmostEqual(
            float(c.velocity_inner_product(u, c.skew_grad(gamma))),
            -float(np.sum(c.tri_areas * gamma * c.curl(u))),
            places=11,
        )
        np.testing.assert_allclose(c.div(c.grad(phi)), -c.hodge_laplacian_0(phi), atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(c.hodge_laplacian_1(c.d0(phi)), c.d0(c.hodge_laplacian_0(phi)), atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(c.d1(c.hodge_laplacian_1(alpha)), c.hodge_laplacian_2(c.d1(alpha)), atol=1e-10, rtol=1e-10)

        # Host HHD & divergence-free projection.
        hhd = c.helmholtz_hodge_decompose(u, tol=1e-12, max_iters=2000)
        self.assertLess(hhd["orthogonality_error"], 1e-11)
        self.assertLess(hhd["harmonic_norm_ratio"], 1e-10)
        self.assertLess(float(np.max(np.abs(c.div(hhd["u_curl"])))), 1e-10)
        self.assertLess(float(np.max(np.abs(c.curl(hhd["u_div"])))), 1e-10)

        u_proj = c.project_divergence_free(u, tol=1e-12, max_iters=2000)
        self.assertLess(float(np.max(np.abs(c.div(u_proj)))), 1e-10)
        np.testing.assert_allclose(u_proj, hhd["u_curl"], atol=1e-10, rtol=1e-10)

    def test_json_npz_roundtrip_and_tamper_checks(self):
        c = self.c_med
        doc = c.to_document()
        self.assertEqual(doc["schema"], SCHEMA)
        self.assertEqual(doc["units"], UNITS)

        with tempfile.TemporaryDirectory(prefix="catalan-dec-") as tmp:
            jpath = Path(tmp) / "dec.json"
            jpath.write_text(json.dumps(doc), encoding="utf-8")
            cj = DecComplex.from_json(jpath)
            np.testing.assert_allclose(cj.star0, c.star0, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(cj.star1, c.star1, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(cj.trisk_weights, c.trisk_weights, atol=0.0, rtol=0.0)

            npath = Path(tmp) / "dec.npz"
            c.save(npath)
            cn = DecComplex.load(npath)
            np.testing.assert_array_equal(cn.edges, c.edges)
            np.testing.assert_array_equal(cn.face_edge_signs, c.face_edge_signs)
            np.testing.assert_allclose(cn.kite_areas, c.kite_areas, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(cn.trisk_weights, c.trisk_weights, atol=0.0, rtol=0.0)

            # Enforce allocation caps on cached load.
            with self.assertRaises(ValueError):
                DecComplex.load(npath, max_vertices=50)

            # Reject tampered NPZ header (wrong dtype itemsize / signedness).
            bad_npz = Path(tmp) / "bad_dtype.npz"
            with zipfile.ZipFile(npath, "r") as zin, zipfile.ZipFile(bad_npz, "w") as zout:
                for name in zin.namelist():
                    if name == "faceEdgeSigns.npy":
                        arr_path = Path(tmp) / "bad_signs.npy"
                        np.save(arr_path, c.face_edge_signs.astype(np.int32))
                        zout.write(arr_path, arcname=name)
                    else:
                        zout.writestr(name, zin.read(name))
            with self.assertRaises(ValueError):
                DecComplex.load(bad_npz)

            # Reject pickled object array in NPZ archive (blocked by ZIP NPY header check before np.load).
            pickle_npz = Path(tmp) / "pickle_obj.npz"
            with zipfile.ZipFile(npath, "r") as zin, zipfile.ZipFile(pickle_npz, "w") as zout:
                for name in zin.namelist():
                    if name == "star0.npy":
                        arr_path = Path(tmp) / "obj_star0.npy"
                        np.save(arr_path, np.array([object()] * c.vertex_count, dtype=object), allow_pickle=True)
                        zout.write(arr_path, arcname=name)
                    else:
                        zout.writestr(name, zin.read(name))
            with self.assertRaises(ValueError):
                DecComplex.load(pickle_npz)

            # Reject extra member in NPZ archive.
            extra_npz = Path(tmp) / "extra.npz"
            with zipfile.ZipFile(npath, "r") as zin, zipfile.ZipFile(extra_npz, "w") as zout:
                for name in zin.namelist():
                    zout.writestr(name, zin.read(name))
                zout.writestr("rogue.npy", b"not-allowed")
            with self.assertRaises(ValueError):
                DecComplex.load(extra_npz)

            # Reject duplicate ZIP member names (even when set(names) matches expected members).
            dup_npz = Path(tmp) / "dup_member.npz"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(npath, "r") as zin, zipfile.ZipFile(dup_npz, "w") as zout:
                    for name in zin.namelist():
                        payload = zin.read(name)
                        zout.writestr(name, payload)
                        if name == "star0.npy":
                            zout.writestr(name, payload)
            with self.assertRaises(ValueError):
                DecComplex.load(dup_npz)

        # Reject tampered schema, star1, star0, signs, TRiSK skew-symmetry, and invalid radius.
        with self.assertRaises(ValueError):
            DecComplex.from_document(dict(doc, schema="wrong-schema"))

        bad_s1 = json.loads(json.dumps(doc))
        bad_s1["star1"][0] *= 1.05
        with self.assertRaises(ValueError):
            DecComplex.from_document(bad_s1)

        bad_s0 = json.loads(json.dumps(doc))
        bad_s0["star0"][0] *= 1.2
        with self.assertRaises(ValueError):
            DecComplex.from_document(bad_s0)

        bad_sign = json.loads(json.dumps(doc))
        bad_sign["faceEdgeSigns"][0][0] *= -1
        with self.assertRaises(ValueError):
            DecComplex.from_document(bad_sign)

        bad_trisk = json.loads(json.dumps(doc))
        bad_trisk["triskWeights"][0] += 0.05
        with self.assertRaises(ValueError):
            DecComplex.from_document(bad_trisk)

        for bad_r in (-1.0, 0.0, float("nan"), 1e200):
            bad_rad = dict(doc, radiusMeters=bad_r)
            with self.assertRaises(ValueError):
                DecComplex.from_document(bad_rad)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_cuda_torch_dec_operator_identities_to_and_gradcheck(self):
        dev = self.device
        c = self.c_med
        rng = np.random.default_rng(123)

        # Verify PyTorch beta CSR warning is cleanly filtered on construction and .to()/.float()/.double().
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            op_cast = TorchDecOperator(c, device=dev, dtype=torch.float64)
            op_cast = op_cast.float().double().to(device=dev)
            op = TorchDecOperator(c, device=dev, dtype=torch.float64)
        csr_warns = [w for w in caught if "Sparse CSR tensor support is in beta state" in str(w.message)]
        self.assertEqual(len(csr_warns), 0, f"Unexpected CSR beta warning leaked: {csr_warns}")
        self.assertEqual(op_cast.dtype, torch.float64)
        self.assertEqual(op_cast._A0_csr.dtype, torch.float64)
        self.assertEqual(op_cast._A0_csr.device.type, torch.device(dev).type)

        phi_np = rng.normal(size=c.vertex_count)
        alpha_np = rng.normal(size=c.edge_count)
        gamma_np = rng.normal(size=c.face_count)
        u_np = rng.normal(size=c.edge_count)

        phi = torch.as_tensor(phi_np, device=dev, dtype=torch.float64)
        alpha = torch.as_tensor(alpha_np, device=dev, dtype=torch.float64)
        gamma = torch.as_tensor(gamma_np, device=dev, dtype=torch.float64)
        u = torch.as_tensor(u_np, device=dev, dtype=torch.float64)

        # Exact host vs CUDA agreement across all DEC operators.
        np.testing.assert_allclose(op.d0(phi).cpu().numpy(), c.d0(phi_np), atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(op.d1(alpha).cpu().numpy(), c.d1(alpha_np), atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(op.d0_transpose(alpha).cpu().numpy(), c.d0_transpose(alpha_np), atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(op.d1_transpose(gamma).cpu().numpy(), c.d1_transpose(gamma_np), atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(op.grad(phi).cpu().numpy(), c.grad(phi_np), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(op.div(u).cpu().numpy(), c.div(u_np), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(op.curl(u).cpu().numpy(), c.curl(u_np), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(op.skew_grad(gamma).cpu().numpy(), c.skew_grad(gamma_np), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(op.hodge_laplacian_0(phi).cpu().numpy(), c.hodge_laplacian_0(phi_np), atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(op.hodge_laplacian_1(alpha).cpu().numpy(), c.hodge_laplacian_1(alpha_np), atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(op.hodge_laplacian_2(gamma).cpu().numpy(), c.hodge_laplacian_2(gamma_np), atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(op.vector_laplacian(u).cpu().numpy(), c.vector_laplacian(u_np), atol=1e-11, rtol=1e-11)

        # Exact identities on CUDA: d1 d0 == 0, div(skew_grad) == 0, HHD orthogonality & zero harmonic part.
        self.assertLess(float(op.d1(op.d0(phi)).abs().max().item()), 1e-14)
        psi_sm = torch.as_tensor(
            np.cos(1.3 * c.circumcenters[:, 0] + 0.9 * c.circumcenters[:, 2]),
            device=dev,
            dtype=torch.float64,
        )
        self.assertLess(float(op.div(op.skew_grad(psi_sm)).abs().max().item()), 1e-14)

        hhd = op.helmholtz_hodge_decompose(u, tol=1e-12, max_iters=1000)
        ip_dc = float(op.velocity_inner_product(hhd["u_div"], hhd["u_curl"]).abs().item())
        nd = math.sqrt(float(op.velocity_inner_product(hhd["u_div"], hhd["u_div"]).item()))
        nc = math.sqrt(float(op.velocity_inner_product(hhd["u_curl"], hhd["u_curl"]).item()))
        self.assertLess(ip_dc / (nd * nc), 1e-11)
        nh = math.sqrt(float(op.velocity_inner_product(hhd["u_harmonic"], hhd["u_harmonic"]).item()))
        nu = math.sqrt(float(op.velocity_inner_product(u, u).item()))
        self.assertLess(nh / nu, 1e-10)

        u_proj = op.project_divergence_free(u, 1e-12, 1000)
        self.assertLess(float(op.div(u_proj).abs().max().item()), 1e-10)
        torch.testing.assert_close(u_proj, hhd["u_curl"], atol=1e-10, rtol=1e-10)

        # Exact FP64 torch.autograd.gradcheck on project_divergence_free (1D [E] and batched [B, E, C])!
        op_small = TorchDecOperator(self.c_small, device=dev, dtype=torch.float64)
        torch.manual_seed(7)
        u1d = torch.randn(self.c_small.edge_count, device=dev, dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x: op_small.project_divergence_free(x, tol=1e-12, max_iters=500),
                (u1d,),
                eps=1e-6,
                atol=1e-6,
                rtol=1e-5,
            )
        )
        u3d = torch.randn(2, self.c_small.edge_count, 2, device=dev, dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x: op_small.project_divergence_free(x, tol=1e-12, max_iters=500),
                (u3d,),
                eps=1e-6,
                atol=1e-6,
                rtol=1e-5,
            )
        )

        # Verify .to('cpu') / .float() / .to(dev) transitions cleanly keep CSR matrices synced.
        op_cpu32 = op_small.to(device="cpu", dtype=torch.float32)
        u_cpu32 = torch.randn(self.c_small.edge_count, device="cpu", dtype=torch.float32)
        p_cpu32 = op_cpu32.project_divergence_free(u_cpu32, tol=1e-5, max_iters=200)
        self.assertEqual(p_cpu32.device.type, "cpu")
        self.assertEqual(p_cpu32.dtype, torch.float32)
        self.assertLess(float(op_cpu32.div(p_cpu32).abs().max().item()), 1e-4)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_cuda_topological_neural_operator_forward_backward_divfree_and_cudagraph(self):
        dev = self.device
        c = self.c_med
        torch.manual_seed(11)

        # 1. FP64 forward, exact divergence-free output, backward, and directional finite-diff check.
        model = TorchTopologicalNeuralOperator(
            c,
            in_channels_0=3,
            in_channels_1=2,
            out_channels_0=2,
            out_channels_1=3,
            hidden_dim=16,
            num_layers=2,
            project_divergence_free=True,
            proj_tol=1e-12,
            proj_max_iters=600,
            device=dev,
            dtype=torch.float64,
            seed=17,
        )
        x0 = torch.randn(2, c.vertex_count, 3, device=dev, dtype=torch.float64, requires_grad=True)
        x1 = torch.randn(2, c.edge_count, 2, device=dev, dtype=torch.float64, requires_grad=True)
        out0, out1 = model(x0, x1)
        self.assertEqual(out0.shape, (2, c.vertex_count, 2))
        self.assertEqual(out1.shape, (2, c.edge_count, 3))

        # Exact divergence-free 1-form output!
        div_out1 = model.dec.div(out1)
        self.assertLess(float(div_out1.abs().max().item()), 1e-10)

        w0 = torch.randn_like(out0)
        w1 = torch.randn_like(out1)
        loss = (out0 * w0).sum() + (out1 * w1).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(x0.grad).all())
        self.assertTrue(torch.isfinite(x1.grad).all())
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"missing grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"nonfinite grad for {name}")

        # Directional derivative finite-difference verification through coupled layers + implicit PCG projection.
        d0 = torch.randn_like(x0)
        d1 = torch.randn_like(x1)
        eps = 1e-6
        with torch.no_grad():
            o0p, o1p = model(x0 + eps * d0, x1 + eps * d1)
            o0m, o1m = model(x0 - eps * d0, x1 - eps * d1)
            fd = float((((o0p - o0m) * w0).sum() + ((o1p - o1m) * w1).sum()).item() / (2.0 * eps))
        ad = float(((x0.grad * d0).sum() + (x1.grad * d1).sum()).item())
        self.assertAlmostEqual(ad, fd, delta=1e-5 * max(abs(ad), 1.0))

        # 2. Clean .float() / .to('cpu') / .to(dev) transitions without CSR warnings.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model_cpu = model.to(device="cpu", dtype=torch.float32)
            y0_c, y1_c = model_cpu(
                x0.detach().to("cpu", dtype=torch.float32),
                x1.detach().to("cpu", dtype=torch.float32),
                proj_fixed_iters=60,
            )
            self.assertEqual(y0_c.dtype, torch.float32)
            self.assertLess(float(model_cpu.dec.div(y1_c).abs().max().item()), 1e-4)
            model_dev = model_cpu.to(device=dev, dtype=torch.float32)
        csr_warns = [w for w in caught if "Sparse CSR tensor support is in beta state" in str(w.message)]
        self.assertEqual(len(csr_warns), 0)

        # 3. Live CUDA Graph capture & replay (with AND without divergence-free projection)!
        if CUDA_AVAILABLE:
            torch.cuda.synchronize()
            model_g = TorchTopologicalNeuralOperator(
                c,
                in_channels_0=3,
                in_channels_1=2,
                out_channels_0=2,
                out_channels_1=3,
                hidden_dim=16,
                num_layers=2,
                project_divergence_free=True,
                proj_fixed_iters=80,
                device="cuda",
                dtype=torch.float32,
                seed=29,
            )
            model_g.eval()
            static_x0 = torch.randn(4, c.vertex_count, 3, device="cuda", dtype=torch.float32)
            static_x1 = torch.randn(4, c.edge_count, 2, device="cuda", dtype=torch.float32)
            with torch.no_grad():
                ref0, ref1 = model_g(static_x0, static_x1)
                ref0, ref1 = ref0.clone(), ref1.clone()
                for _ in range(3):
                    _ = model_g(static_x0, static_x1)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    cap0, cap1 = model_g(static_x0, static_x1)
                graph.replay()
                torch.cuda.synchronize()
            torch.testing.assert_close(cap0, ref0, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(cap1, ref1, atol=1e-5, rtol=1e-5)
            self.assertLess(float(model_g.dec.div(cap1).abs().max().item()), 1e-4)

    def test_host_deep_review_regressions(self):
        c = self.c_small
        doc = c.to_document()

        # 1. Reject forged document where V - E + F == 2 holds but 3*F != 2*E (unbound extra edge + vertex).
        forged_3f = json.loads(json.dumps(doc))
        forged_3f["sites"].append([0.0, 0.0, 1.0])
        forged_3f["star0"].append(1e-3)
        forged_3f["edges"].append([0, c.vertex_count])
        forged_3f["edgeFaces"].append([0, 1])
        forged_3f["primalLengths"].append(0.5)
        forged_3f["dualLengths"].append(0.5)
        forged_3f["star1"].append(1.0)
        forged_3f["triskOffsets"].append(forged_3f["triskOffsets"][-1])
        with self.assertRaisesRegex(ValueError, "3\\*F"):
            DecComplex.from_document(forged_3f)

        # 2. Reject forged 2-component disconnected complex with V - E + F == 2 and 3*F == 2*E.
        # Two copies of icosahedron sharing antipodal non-adjacent vertices 0 and 3:
        # V = 12 + 12 - 2 = 22, E = 30 + 30 = 60, F = 20 + 20 = 40 -> V-E+F = 2, 3F = 2E.
        v_map = [0, 12, 13, 3, 14, 15, 16, 17, 18, 19, 20, 21]
        assert not any(set(e) == {0, 3} for e in c.edges.tolist())
        sites_b = [doc["sites"][i] for i in range(12) if i not in (0, 3)]
        comb_sites = doc["sites"] + sites_b
        faces_b = [[v_map[v] for v in tri] for tri in doc["faces"]]
        comb_faces = doc["faces"] + faces_b
        comb_cc = doc["circumcenters"] + doc["circumcenters"]
        edges_b = [sorted((v_map[u], v_map[v])) for u, v in doc["edges"]]
        edge_faces_b = []
        for idx, (u, v) in enumerate(doc["edges"]):
            tl, tr = doc["edgeFaces"][idx]
            if v_map[u] < v_map[v]:
                edge_faces_b.append([tl + 20, tr + 20])
            else:
                edge_faces_b.append([tr + 20, tl + 20])
        all_edges_raw = [
            (doc["edges"][i][0], doc["edges"][i][1], doc["edgeFaces"][i], doc["primalLengths"][i], doc["dualLengths"][i], doc["star1"][i])
            for i in range(30)
        ] + [
            (edges_b[i][0], edges_b[i][1], edge_faces_b[i], doc["primalLengths"][i], doc["dualLengths"][i], doc["star1"][i])
            for i in range(30)
        ]
        all_edges_raw.sort(key=lambda item: (item[0], item[1]))
        edge_lookup = {(item[0], item[1]): ei for ei, item in enumerate(all_edges_raw)}
        comb_face_edges = []
        comb_face_signs = []
        for f in comb_faces:
            fe_row, fs_row = [], []
            for k in range(3):
                u, v = f[k], f[(k + 1) % 3]
                if u < v:
                    fe_row.append(edge_lookup[(u, v)])
                    fs_row.append(1)
                else:
                    fe_row.append(edge_lookup[(v, u)])
                    fs_row.append(-1)
            comb_face_edges.append(fe_row)
            comb_face_signs.append(fs_row)
        comb_star0 = [0.5 * s for s in doc["star0"]] + [0.5 * doc["star0"][i] for i in range(12) if i not in (0, 3)]
        comb_star0[0] += 0.5 * doc["star0"][0]
        comb_star0[3] += 0.5 * doc["star0"][3]
        comb_tri = [0.5 * a for a in doc["triAreas"]] * 2
        comb_star2 = [1.0 / a for a in comb_tri]
        comb_kites = [[0.5 * x for x in row] for row in doc["kiteAreas"]] * 2
        forged_disconn = {
            "schema": SCHEMA,
            "radiusMeters": doc["radiusMeters"],
            "sites": comb_sites,
            "faces": comb_faces,
            "circumcenters": comb_cc,
            "edges": [[item[0], item[1]] for item in all_edges_raw],
            "edgeFaces": [item[2] for item in all_edges_raw],
            "faceEdges": comb_face_edges,
            "faceEdgeSigns": comb_face_signs,
            "star0": comb_star0,
            "triAreas": comb_tri,
            "star2": comb_star2,
            "primalLengths": [item[3] for item in all_edges_raw],
            "dualLengths": [item[4] for item in all_edges_raw],
            "star1": [item[5] for item in all_edges_raw],
            "kiteAreas": comb_kites,
            "triskOffsets": [0] * 61,
            "triskEdges": [],
            "triskWeights": [],
            "units": dict(UNITS),
        }
        with self.assertRaisesRegex(ValueError, "disconnected"):
            DecComplex.from_document(forged_disconn)

        # 3. Disparate-scale 2D host divergence-free projection & zero-norm column handling.
        cm = self.c_med
        rng = np.random.default_rng(2026)
        u_big = rng.normal(size=cm.edge_count) * 1e6
        u_zero = np.zeros(cm.edge_count, dtype=np.float64)
        u_small = rng.normal(size=cm.edge_count) * 1e-6
        u_2d = np.column_stack([u_big, u_zero, u_small])
        u_proj_2d = cm.project_divergence_free(u_2d, tol=1e-12, max_iters=2000)
        u_proj_small_ref = cm.project_divergence_free(u_small, tol=1e-12, max_iters=2000)
        self.assertLess(float(np.max(np.abs(cm.div(u_proj_2d[:, 0])))) / 1e6, 1e-10)
        self.assertEqual(float(np.max(np.abs(u_proj_2d[:, 1]))), 0.0)
        self.assertLess(float(np.max(np.abs(cm.div(u_proj_2d[:, 2])))) / 1e-6, 1e-10)
        np.testing.assert_allclose(u_proj_2d[:, 2], u_proj_small_ref, atol=1e-16, rtol=1e-10)

        # Empty-channel 2D host projection [E, 0] returns cleanly.
        u_empty = np.zeros((cm.edge_count, 0), dtype=np.float64)
        self.assertEqual(cm.project_divergence_free(u_empty).shape, (cm.edge_count, 0))

        # 4. Reject bool / non-numeric dtypes in _validate_cochain, 0-d arrays in from_document,
        #    and antipodal edge midpoints in from_primal_delaunay.
        for bad_phi in (
            np.zeros(c.vertex_count, dtype=bool),
            [True] * c.vertex_count,
            np.array(["1.0"] * c.vertex_count),
            np.zeros(c.vertex_count, dtype=np.complex128),
        ):
            with self.assertRaises(ValueError):
                c.d0(bad_phi)
        for bad_key in ("sites", "faces", "edges"):
            bad_0d = dict(doc)
            bad_0d[bad_key] = np.array(1.0)
            with self.assertRaises(ValueError):
                DecComplex.from_document(bad_0d)
        # Antipodal vertices in a tetrahedron-like setup must raise ValueError cleanly (no NaN divide).
        anti_pts = np.array(
            [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        anti_faces = np.array([[0, 2, 3], [2, 1, 3], [1, 0, 3], [0, 1, 2]], dtype=np.int64)
        with self.assertRaises(ValueError):
            DecComplex.from_primal_delaunay(anti_pts, anti_faces)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_deep_review_regressions(self):
        dev = self.device
        c = self.c_small
        op = TorchDecOperator(c, device=dev, dtype=torch.float64)

        # 1. Zero-batch / zero-channel tensors [0, E], [0, E, 3], [2, E, 0] work in PCG projection & HHD.
        for shape in ((0, c.edge_count), (0, c.edge_count, 3), (2, c.edge_count, 0)):
            for fixed in (None, 8):
                u0 = torch.zeros(shape, device=dev, dtype=torch.float64, requires_grad=True)
                p0 = op.project_divergence_free(u0, tol=1e-10, max_iters=100, fixed_iters=fixed)
                self.assertEqual(tuple(p0.shape), shape)
                p0.sum().backward()
                self.assertEqual(tuple(u0.grad.shape), shape)
                hhd0 = op.helmholtz_hodge_decompose(u0.detach(), tol=1e-10, max_iters=100, fixed_iters=fixed)
                self.assertEqual(tuple(hhd0["u_curl"].shape), shape)
                self.assertEqual(tuple(hhd0["u_div"].shape), shape)

        # Zero-batch forward & backward through TorchTopologicalNeuralOperator with divergence-free projection.
        model_zb = TorchTopologicalNeuralOperator(
            c,
            in_channels_0=2,
            in_channels_1=2,
            out_channels_0=2,
            out_channels_1=2,
            hidden_dim=8,
            num_layers=1,
            project_divergence_free=True,
            device=dev,
            dtype=torch.float64,
            seed=3,
        )
        x0_zb = torch.zeros(0, c.vertex_count, 2, device=dev, dtype=torch.float64, requires_grad=True)
        x1_zb = torch.zeros(0, c.edge_count, 2, device=dev, dtype=torch.float64, requires_grad=True)
        y0_zb, y1_zb = model_zb(x0_zb, x1_zb)
        self.assertEqual(tuple(y0_zb.shape), (0, c.vertex_count, 2))
        self.assertEqual(tuple(y1_zb.shape), (0, c.edge_count, 2))
        (y0_zb.sum() + y1_zb.sum()).backward()
        self.assertEqual(tuple(x0_zb.grad.shape), (0, c.vertex_count, 2))
        self.assertEqual(tuple(x1_zb.grad.shape), (0, c.edge_count, 2))

        # 2. Default device="cuda" falls back to CPU when torch.cuda.is_available() is False.
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            op_fb = TorchDecOperator(c)
            self.assertEqual(op_fb.device.type, "cpu")
            model_fb = TorchTopologicalNeuralOperator(
                c,
                in_channels_0=2,
                in_channels_1=2,
                out_channels_0=2,
                out_channels_1=2,
                hidden_dim=8,
                num_layers=1,
            )
            self.assertEqual(model_fb.dec.device.type, "cpu")

        # 3. Reject float16 / bfloat16 on CPU cleanly (at init and via .half() / .bfloat16() / .to()).
        for bad_dt in (torch.float16, torch.bfloat16, "fp16", "bf16"):
            with self.assertRaises(ValueError):
                TorchDecOperator(c, device="cpu", dtype=bad_dt)
            with self.assertRaises(ValueError):
                TorchTopologicalNeuralOperator(
                    c,
                    in_channels_0=2,
                    in_channels_1=2,
                    out_channels_0=2,
                    out_channels_1=2,
                    device="cpu",
                    dtype=bad_dt,
                )
        op_cpu = TorchDecOperator(c, device="cpu", dtype=torch.float32)
        with self.assertRaises(ValueError):
            op_cpu.half()
        with self.assertRaises(ValueError):
            op_cpu.bfloat16()
        with self.assertRaises(ValueError):
            op_cpu.to(device="cpu", dtype=torch.float16)
        self.assertEqual(op_cpu.dtype, torch.float32)

        # 4. Strict validation of proj_tol, proj_max_iters, seed, and project_divergence_free.
        base_kw = dict(
            in_channels_0=2,
            in_channels_1=2,
            out_channels_0=2,
            out_channels_1=2,
            hidden_dim=8,
            num_layers=1,
            device="cpu",
            dtype=torch.float32,
        )
        for bad_tol in (True, False, 0.0, -1e-6, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                TorchTopologicalNeuralOperator(c, proj_tol=bad_tol, **base_kw)
        for bad_iters in (True, False, 0, -5, 1.5):
            with self.assertRaises(ValueError):
                TorchTopologicalNeuralOperator(c, proj_max_iters=bad_iters, **base_kw)
        for bad_seed in (True, False, 1.5, "0", None):
            with self.assertRaises(ValueError):
                TorchTopologicalNeuralOperator(c, seed=bad_seed, **base_kw)
        for bad_pdf in (1, 0, "true", None):
            with self.assertRaises(ValueError):
                TorchTopologicalNeuralOperator(c, project_divergence_free=bad_pdf, **base_kw)

        # 5. Local torch.Generator weight init must not mutate global CPU or CUDA RNG state.
        cpu_rng_before = torch.get_rng_state().clone()
        cuda_rng_before = torch.cuda.get_rng_state().clone() if CUDA_AVAILABLE else None
        m1 = TorchTopologicalNeuralOperator(
            c,
            in_channels_0=2,
            in_channels_1=2,
            out_channels_0=2,
            out_channels_1=2,
            hidden_dim=8,
            num_layers=2,
            device=dev,
            dtype=torch.float64,
            seed=1234,
        )
        m2 = TorchTopologicalNeuralOperator(
            c,
            in_channels_0=2,
            in_channels_1=2,
            out_channels_0=2,
            out_channels_1=2,
            hidden_dim=8,
            num_layers=2,
            device=dev,
            dtype=torch.float64,
            seed=1234,
        )
        m3 = TorchTopologicalNeuralOperator(
            c,
            in_channels_0=2,
            in_channels_1=2,
            out_channels_0=2,
            out_channels_1=2,
            hidden_dim=8,
            num_layers=2,
            device=dev,
            dtype=torch.float64,
            seed=5678,
        )
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng_before))
        if CUDA_AVAILABLE:
            self.assertTrue(torch.equal(torch.cuda.get_rng_state(), cuda_rng_before))
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            torch.testing.assert_close(p1, p2, atol=0.0, rtol=0.0)
        self.assertFalse(torch.allclose(m1.lift0.weight, m3.lift0.weight))

    def test_host_sparse_level_diagnostics_validation_and_trisk_williamson2(self):
        c = self.c_med
        rng = np.random.default_rng(20261127)

        # 1. DecComplex.to_sparse_level exact parity with -hodge_laplacian_0 (unit-sphere & physical).
        phi = rng.normal(size=c.vertex_count)
        lvl_unit = c.to_sparse_level("unit-sphere")
        np.testing.assert_allclose(lvl_unit.laplacian(phi), -c.hodge_laplacian_0(phi), atol=1e-12, rtol=1e-12)
        lvl_phys = c.to_sparse_level("physical")
        np.testing.assert_allclose(
            lvl_phys.laplacian(phi),
            -c.hodge_laplacian_0(phi) / (c.radius_meters ** 2),
            atol=1e-24,
            rtol=1e-12,
        )
        with self.assertRaises(ValueError):
            c.to_sparse_level("invalid")

        # 2. Strict whitelisting and validation of diagnostics in DecComplex.from_document.
        doc = c.to_document()
        for bad_diag in (
            {"rogueKey": 0.0},
            {"minDelaunayMargin": 0.0},
            {"minDelaunayMargin": -0.1},
            {"minDelaunayMargin": None},
            {"minDelaunayMargin": True},
            {"areaClosurePrimal": -1e-15},
            {"areaClosureDual": float("nan")},
            {"kiteClosureError": float("inf")},
            {"triskSkewError": False},
        ):
            bad_doc = dict(doc, diagnostics=bad_diag)
            with self.assertRaises(ValueError, msg=f"accepted bad diagnostics {bad_diag!r}"):
                DecComplex.from_document(bad_doc)

        # 3. Exact skew-symmetry of trisk_perp_flux: <F, F^perp>_1 == 0.
        flux = rng.normal(size=c.edge_count)
        perp = c.trisk_perp_flux(flux)
        work_perp = abs(float(c.velocity_inner_product(flux, perp)))
        scale_perp = math.sqrt(float(c.velocity_inner_product(flux, flux)) * float(c.velocity_inner_product(perp, perp)))
        self.assertLess(work_perp / scale_perp, 1e-14)

        # 4. Host Williamson Test Case 2 (alpha=0 and tilted alpha=pi/4, plus topography):
        #    exact zero Coriolis work (< 1e-14), exact mass (< 1e-14), tight energy (< 1e-8).
        r = 6_371_220.0
        g = 9.80616
        omega = 7.292e-5
        u0 = 2.0 * math.pi * r / (12.0 * 86_400.0)
        h0 = 2.94e4 / g

        for alpha in (0.0, math.pi / 4.0):
            axis = (-math.sin(alpha), 0.0, math.cos(alpha))
            h, u = c.williamson2_state(r, omega, g, u0, h0, alpha_rad=alpha)
            # Initial streamfunction velocity is discretely divergence-free.
            self.assertLess(float(np.max(np.abs(c.div(u)))), 1e-12)
            d0 = c.trisk_diagnostics(h, u, radius=r, omega=omega, gravity=g, rotation_axis=axis)
            work_scale = d0["total_energy"] * omega
            self.assertLess(abs(d0["coriolis_work"]) / work_scale, 1e-14)

            h_cur, u_cur = h, u
            dt = 600.0
            for _ in range(12):
                h_cur, u_cur = c.trisk_step_rk4(
                    h_cur, u_cur, dt, radius=r, omega=omega, gravity=g, rotation_axis=axis
                )
            d1 = c.trisk_diagnostics(h_cur, u_cur, radius=r, omega=omega, gravity=g, rotation_axis=axis)
            mass_drift = abs(d1["total_mass"] - d0["total_mass"]) / abs(d0["total_mass"])
            energy_drift = abs(d1["total_energy"] - d0["total_energy"]) / abs(d0["total_energy"])
            cor_work_rel = abs(d1["coriolis_work"]) / work_scale
            self.assertLess(mass_drift, 1e-14)
            self.assertLess(energy_drift, 1e-8)
            self.assertLess(cor_work_rel, 1e-14)
            self.assertGreater(d1["min_h"], 0.0)

        # Topography support in Williamson 2 + RK4.
        topo = 250.0 * np.exp(-4.0 * ((c.sites[:, 0] - 0.5) ** 2 + c.sites[:, 1] ** 2))
        h_t, u_t = c.williamson2_state(r, omega, g, 20.0, 5960.0, 0.0, topography=topo)
        d0_t = c.trisk_diagnostics(h_t, u_t, radius=r, omega=omega, gravity=g, topography=topo)
        h_t1, u_t1 = c.trisk_step_rk4(h_t, u_t, 300.0, radius=r, omega=omega, gravity=g, topography=topo)
        d1_t = c.trisk_diagnostics(h_t1, u_t1, radius=r, omega=omega, gravity=g, topography=topo)
        self.assertLess(abs(d1_t["total_mass"] - d0_t["total_mass"]) / abs(d0_t["total_mass"]), 1e-14)
        self.assertLess(abs(d1_t["total_energy"] - d0_t["total_energy"]) / abs(d0_t["total_energy"]), 1e-8)
        self.assertLess(abs(d1_t["coriolis_work"]) / (d0_t["total_energy"] * omega), 1e-14)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_cuda_trisk_williamson2_conservation_autograd_and_pcg_error(self):
        dev = self.device
        c = self.c_med
        op = TorchDecOperator(c, device=dev, dtype=torch.float64)

        r = 6_371_220.0
        g = 9.80616
        omega = 7.292e-5
        u0 = 2.0 * math.pi * r / (12.0 * 86_400.0)
        h0 = 2.94e4 / g

        # 1. Exact host vs CUDA parity for TRiSK Coriolis f, perp flux, Williamson 2, RHS, RK4, diagnostics.
        h_np, u_np = c.williamson2_state(r, omega, g, u0, h0, alpha_rad=0.0)
        h_t, u_t = op.williamson2_state(r, omega, g, u0, h0, alpha_rad=0.0)
        np.testing.assert_allclose(h_t.cpu().numpy(), h_np, atol=1e-11, rtol=1e-13)
        np.testing.assert_allclose(u_t.cpu().numpy(), u_np, atol=1e-12, rtol=1e-13)
        np.testing.assert_allclose(
            op.trisk_coriolis_f(omega).cpu().numpy(),
            c.trisk_coriolis_f(omega),
            atol=1e-18,
            rtol=1e-14,
        )
        np.testing.assert_allclose(
            op.trisk_perp_flux(u_t).cpu().numpy(),
            c.trisk_perp_flux(u_np),
            atol=1e-12,
            rtol=1e-12,
        )

        dh_np, du_np = c.trisk_rhs(h_np, u_np, radius=r, omega=omega, gravity=g)
        dh_t, du_t = op.trisk_rhs(h_t, u_t, radius=r, omega=omega, gravity=g)
        np.testing.assert_allclose(dh_t.cpu().numpy(), dh_np, atol=1e-13, rtol=1e-12)
        np.testing.assert_allclose(du_t.cpu().numpy(), du_np, atol=1e-13, rtol=1e-12)

        # 2. Williamson 2 CUDA RK4 conservation: Coriolis work < 1e-14, mass < 1e-14, energy < 1e-8!
        d0 = op.trisk_diagnostics(h_t, u_t, radius=r, omega=omega, gravity=g)
        work_scale = float(d0["total_energy"].item()) * omega
        self.assertLess(abs(float(d0["coriolis_work"].item())) / work_scale, 1e-14)

        h_cur, u_cur = h_t, u_t
        dt = 600.0
        for _ in range(16):
            h_cur, u_cur = op.trisk_step_rk4(h_cur, u_cur, dt, radius=r, omega=omega, gravity=g)
        d1 = op.trisk_diagnostics(h_cur, u_cur, radius=r, omega=omega, gravity=g)
        mass_drift = abs(float(d1["total_mass"].item()) - float(d0["total_mass"].item())) / abs(
            float(d0["total_mass"].item())
        )
        energy_drift = abs(float(d1["total_energy"].item()) - float(d0["total_energy"].item())) / abs(
            float(d0["total_energy"].item())
        )
        cor_work_rel = abs(float(d1["coriolis_work"].item())) / work_scale
        self.assertLess(mass_drift, 1e-14)
        self.assertLess(energy_drift, 1e-8)
        self.assertLess(cor_work_rel, 1e-14)

        # 3. Batched 2D [B, V], [B, E] RK4 & diagnostics parity on CUDA.
        h_bat = torch.stack((h_t, h_t * 1.02), dim=0)
        u_bat = torch.stack((u_t, u_t * 0.95), dim=0)
        hb1, ub1 = op.trisk_step_rk4(h_bat, u_bat, 300.0, radius=r, omega=omega, gravity=g)
        h_s1, u_s1 = op.trisk_step_rk4(h_t, u_t, 300.0, radius=r, omega=omega, gravity=g)
        torch.testing.assert_close(hb1[0], h_s1, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(ub1[0], u_s1, atol=1e-12, rtol=1e-12)
        db1 = op.trisk_diagnostics(hb1, ub1, radius=r, omega=omega, gravity=g)
        self.assertEqual(tuple(db1["total_mass"].shape), (2,))

        # 4. Exact PyTorch autograd through `trisk_step_rk4` on CUDA (gradcheck + directional FD)!
        op_small = TorchDecOperator(self.c_small, device=dev, dtype=torch.float64)
        hs0, us0 = op_small.williamson2_state(1.0, 0.5, 1.5, 0.25, 2.0, alpha_rad=0.2)
        torch.manual_seed(2027)
        h_in = (hs0 + 0.05 * torch.randn_like(hs0)).detach().requires_grad_(True)
        u_in = (us0 + 0.05 * torch.randn_like(us0)).detach().requires_grad_(True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda hh, uu: op_small.trisk_step_rk4(
                    hh, uu, 0.05, radius=1.0, omega=0.5, gravity=1.5, rotation_axis=(0.0, 0.2, 1.0)
                ),
                (h_in, u_in),
                eps=1e-6,
                atol=1e-6,
                rtol=1e-5,
            )
        )

        # Multi-step CUDA autograd directional derivative check on c_med (V=162, E=480).
        h_m = (h_t + 1.0 * torch.randn_like(h_t)).detach().requires_grad_(True)
        u_m = (u_t + 0.5 * torch.randn_like(u_t)).detach().requires_grad_(True)
        wh = torch.randn_like(h_m)
        wu = torch.randn_like(u_m)

        def _rollout_loss(hh: torch.Tensor, uu: torch.Tensor) -> torch.Tensor:
            h1, u1 = op.trisk_step_rk4(hh, uu, 300.0, radius=r, omega=omega, gravity=g)
            h2, u2 = op.trisk_step_rk4(h1, u1, 300.0, radius=r, omega=omega, gravity=g)
            return (h2 * wh).sum() + (u2 * wu).sum()

        loss_m = _rollout_loss(h_m, u_m)
        gh, gu = torch.autograd.grad(loss_m, (h_m, u_m))
        self.assertTrue(torch.isfinite(gh).all() and torch.isfinite(gu).all())
        dh_dir = torch.randn_like(h_m)
        du_dir = torch.randn_like(u_m)
        eps_fd = 1e-4
        with torch.no_grad():
            fp = float(_rollout_loss(h_m + eps_fd * dh_dir, u_m + eps_fd * du_dir).item())
            fm = float(_rollout_loss(h_m - eps_fd * dh_dir, u_m - eps_fd * du_dir).item())
        fd = (fp - fm) / (2.0 * eps_fd)
        ad = float(((gh * dh_dir).sum() + (gu * du_dir).sum()).item())
        self.assertAlmostEqual(ad, fd, delta=1e-5 * max(abs(ad), 1.0))

        # 5. Unconverged GPU PCG (_pcg_a0_solve and _pcg_a2_solve) raises RuntimeError when fixed_iters is None!
        u_rand = torch.randn(c.edge_count, device=dev, dtype=torch.float64)
        with self.assertRaises(RuntimeError):
            op.project_divergence_free(u_rand, tol=1e-13, max_iters=1, fixed_iters=None)
        with self.assertRaises(RuntimeError):
            op.helmholtz_hodge_decompose(u_rand, tol=1e-13, max_iters=1, fixed_iters=None)
        # Meanwhile fixed_iters=1 succeeds cleanly (CUDA-Graph capturable mode).
        p_fixed = op.project_divergence_free(u_rand, tol=1e-13, max_iters=1, fixed_iters=1)
        self.assertEqual(tuple(p_fixed.shape), (c.edge_count,))

        # 6. .to('cpu').float() keeps _abs_d0t_csr and _trisk_t_csr synced with zero CSR warnings.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            op_f32 = op_small.to(device="cpu", dtype=torch.float32)
            hf, uf = op_f32.williamson2_state(1.0, 0.5, 1.5, 0.25, 2.0)
            hf1, uf1 = op_f32.trisk_step_rk4(hf, uf, 0.05, radius=1.0, omega=0.5, gravity=1.5)
            self.assertEqual(hf1.dtype, torch.float32)
            self.assertEqual(uf1.dtype, torch.float32)
        csr_warns = [w for w in caught if "Sparse CSR tensor support is in beta state" in str(w.message)]
        self.assertEqual(len(csr_warns), 0)


def _geometry_warnings(caught) -> list:
    return [w for w in caught if issubclass(w.category, UserWarning) and "geometry" in str(w.message)]


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestTorchDecModuleState(unittest.TestCase):
    """Checkpoints, copies and pickles of the Torch DEC modules (review findings DEC-01, DEC-02)."""

    @classmethod
    def setUpClass(cls):
        v0, f0 = _icosahedron_mesh()
        v2, f2 = _subdivide_a4(v0, f0, steps=2)
        cls.c_a = DecComplex.from_primal_delaunay(v2, f2)
        # Same connectivity and counts, different geometry (smooth warp that stays strictly Delaunay).
        w = v2 + 0.03 * np.stack([np.sin(3 * v2[:, 1]), np.cos(2 * v2[:, 2]), np.sin(2 * v2[:, 0])], axis=1)
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        cls.c_b = DecComplex.from_primal_delaunay(w, f2)
        assert np.array_equal(cls.c_a.edges, cls.c_b.edges)
        assert float(np.max(np.abs(cls.c_a.star1 - cls.c_b.star1))) > 1e-2

    @staticmethod
    def _model(c: DecComplex, seed: int, *, project: bool = False):
        return TorchTopologicalNeuralOperator(
            c,
            in_channels_0=1,
            in_channels_1=1,
            out_channels_0=1,
            out_channels_1=1,
            hidden_dim=4,
            num_layers=1,
            project_divergence_free=project,
            proj_tol=1e-12,
            proj_max_iters=2000,
            device="cpu",
            dtype=torch.float64,
            seed=seed,
        )

    def _lap0_identity_error(self, op, phi) -> float:
        return float((op.hodge_laplacian_0(phi) + op.div(op.grad(phi))).abs().max())

    def test_dec_operator_checkpoint_from_other_mesh_keeps_target_geometry(self):
        op_a = TorchDecOperator(self.c_a, device="cpu", dtype=torch.float64)
        op_b = TorchDecOperator(self.c_b, device="cpu", dtype=torch.float64)
        gen = torch.Generator().manual_seed(0)
        phi = torch.randn(self.c_a.vertex_count, generator=gen, dtype=torch.float64)
        u = torch.randn(self.c_a.edge_count, generator=gen, dtype=torch.float64)
        div_free_before = op_b.project_divergence_free(u, tol=1e-12, max_iters=2000)

        res = op_b.load_state_dict(op_a.state_dict())  # strict=True
        self.assertEqual((res.missing_keys, res.unexpected_keys), ([], []))
        self.assertLess(self._lap0_identity_error(op_b, phi), 1e-12)
        torch.testing.assert_close(op_b.star1, torch.as_tensor(self.c_b.star1), rtol=0.0, atol=0.0)
        div_free_after = op_b.project_divergence_free(u, tol=1e-12, max_iters=2000)
        torch.testing.assert_close(div_free_after, div_free_before, rtol=0.0, atol=0.0)
        # Geometry is constructor state, not learned state.
        self.assertEqual(len(op_a.state_dict()), 0)

        # A legacy checkpoint that still carries the geometry buffers loads under strict=True, ignores
        # them, and says so once.
        legacy = {name: buf.clone() for name, buf in op_a.named_buffers()}
        self.assertIn("star1", legacy)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = op_b.load_state_dict(legacy, strict=True)
        self.assertEqual((res.missing_keys, res.unexpected_keys), ([], []))
        self.assertEqual(len(_geometry_warnings(caught)), 1)
        self.assertIn("star1", legacy, "load_state_dict must not mutate the caller's dict")
        self.assertLess(self._lap0_identity_error(op_b, phi), 1e-12)
        torch.testing.assert_close(op_b.star1, torch.as_tensor(self.c_b.star1), rtol=0.0, atol=0.0)

    def test_neural_operator_checkpoint_from_other_mesh_loads_weights_only(self):
        m_a = self._model(self.c_a, 1, project=True)
        m_b = self._model(self.c_b, 2, project=True)
        gen = torch.Generator().manual_seed(1)
        x0 = torch.randn(2, self.c_a.vertex_count, 1, generator=gen, dtype=torch.float64)
        x1 = torch.randn(2, self.c_a.edge_count, 1, generator=gen, dtype=torch.float64)

        # Reference: mesh-B model whose parameters are overwritten with mesh-A weights directly.
        ref = self._model(self.c_b, 2, project=True)
        with torch.no_grad():
            for p, q in zip(ref.parameters(), m_a.parameters()):
                p.copy_(q)
        y_ref = ref(x0, x1)

        sd = m_a.state_dict()
        m_b.load_state_dict(sd)
        for p, q in zip(m_b.parameters(), m_a.parameters()):
            torch.testing.assert_close(p, q, rtol=0.0, atol=0.0)
        y = m_b(x0, x1)
        torch.testing.assert_close(y[0], y_ref[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(y[1], y_ref[1], rtol=0.0, atol=0.0)
        phi = torch.randn(self.c_a.vertex_count, generator=gen, dtype=torch.float64)
        self.assertLess(self._lap0_identity_error(m_b.dec, phi), 1e-12)
        self.assertFalse([k for k in sd if k.startswith("dec.")])

        legacy = dict(sd)
        legacy.update({"dec." + name: buf.clone() for name, buf in m_a.dec.named_buffers()})
        m_c = self._model(self.c_b, 3, project=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = m_c.load_state_dict(legacy, strict=True)
        self.assertEqual((res.missing_keys, res.unexpected_keys), ([], []))
        self.assertEqual(len(_geometry_warnings(caught)), 1)
        y_c = m_c(x0, x1)
        torch.testing.assert_close(y_c[0], y_ref[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(y_c[1], y_ref[1], rtol=0.0, atol=0.0)

    def test_deepcopy_pickle_torch_save_and_swa_reproduce_outputs(self):
        op = TorchDecOperator(self.c_a, device="cpu", dtype=torch.float64)
        model = self._model(self.c_a, 1, project=True)
        gen = torch.Generator().manual_seed(2)
        phi = torch.randn(self.c_a.vertex_count, generator=gen, dtype=torch.float64)
        gamma = torch.randn(self.c_a.face_count, generator=gen, dtype=torch.float64)
        u = torch.randn(self.c_a.edge_count, generator=gen, dtype=torch.float64)
        h = 1000.0 + 10.0 * torch.randn(self.c_a.vertex_count, generator=gen, dtype=torch.float64)
        x0 = torch.randn(2, self.c_a.vertex_count, 1, generator=gen, dtype=torch.float64)
        x1 = torch.randn(2, self.c_a.edge_count, 1, generator=gen, dtype=torch.float64)
        kw = dict(radius=6.371e6, omega=7.292e-5, gravity=9.80616)

        def op_outputs(o):
            return (
                o.hodge_laplacian_0(phi),
                o.hodge_laplacian_2(gamma),
                o.project_divergence_free(u, tol=1e-12, max_iters=2000),
                *o.trisk_rhs(h, u, **kw),
            )

        op_ref = op_outputs(op)
        model_ref = model(x0, x1)

        def check_op(o):
            self.assertIs(type(o), type(op))
            self.assertFalse(o.complex.trisk_weights.flags.writeable)
            for got, want in zip(op_outputs(o), op_ref):
                torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

        def check_model(m):
            self.assertIs(type(m), type(model))
            for got, want in zip(m(x0, x1), model_ref):
                torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

        def torch_round_trip(m):
            buf = io.BytesIO()
            torch.save(m, buf)
            buf.seek(0)
            return torch.load(buf, weights_only=False)

        check_op(copy.deepcopy(op))
        check_model(copy.deepcopy(model))
        swa = torch.optim.swa_utils.AveragedModel(model)
        check_model(swa.module)
        swa.update_parameters(model)
        check_model(swa.module)
        check_op(pickle.loads(pickle.dumps(op)))
        check_model(pickle.loads(pickle.dumps(model)))
        check_op(torch_round_trip(op))
        check_model(torch_round_trip(model))

        # A copy is independent of its source.
        twin = copy.deepcopy(model)
        with torch.no_grad():
            for p in twin.parameters():
                p.add_(1.0)
        check_model(model)


FIXTURES = Path(__file__).resolve().parent / "fixtures"
# `catalan-dec-complex-v1` documents exported by the Rust library (`DecMesh::to_json_document`).
DEC_FIXTURES = ("rust_dec_a3_sc_l1.json.gz", "rust_dec_a7_sd_l1.json.gz", "rust_dec_a4_sc_l2.json.gz")


def _load_fixture(name: str) -> dict:
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as fh:
        return json.load(fh)


class TestDecRustDocuments(unittest.TestCase):
    """Strict validation of Rust-exported DEC documents (review findings DEC-03, DEC-04)."""

    @classmethod
    def setUpClass(cls):
        cls.docs = {name: _load_fixture(name) for name in DEC_FIXTURES}
        cls.doc_l2 = cls.docs["rust_dec_a4_sc_l2.json.gz"]

    def _tampered(self, fn) -> dict:
        doc = copy.deepcopy(self.doc_l2)
        fn(doc)
        return doc

    def test_rust_documents_load_under_strict_validation(self):
        for name, doc in self.docs.items():
            with self.subTest(document=name):
                c = DecComplex.from_document(doc)
                self.assertEqual(c.vertex_count, len(doc["sites"]))
                DecComplex.from_document(doc, strict=True)
                DecComplex.from_document(doc, strict=False)
                rebuilt = DecComplex.from_primal_delaunay(c.sites, c.faces, radius_meters=c.radius_meters)
                np.testing.assert_array_equal(rebuilt.trisk_edges, c.trisk_edges)
                np.testing.assert_allclose(rebuilt.trisk_weights, c.trisk_weights, rtol=0.0, atol=1e-13)

    def test_strict_validation_rejects_wrong_trisk_weights_and_mirrored_orientation(self):
        def scale_weights(s):
            return lambda d: d.__setitem__("triskWeights", [s * w for w in d["triskWeights"]])

        def shift_reciprocal_pair(d):
            off, te, tw = d["triskOffsets"], d["triskEdges"], d["triskWeights"]
            k = off[0]
            ep = te[k]
            kk = off[ep] + te[off[ep] : off[ep + 1]].index(0)
            tw[k] += 0.3
            tw[kk] -= 0.3

        def mirror(d):
            d["sites"] = [[-x for x in p] for p in d["sites"]]
            d["circumcenters"] = [[-x for x in p] for p in d["circumcenters"]]

        cases = {
            "weights negated": (scale_weights(-1.0), "TRiSK"),
            "weights doubled": (scale_weights(2.0), "TRiSK"),
            "weights zeroed": (scale_weights(0.0), "TRiSK"),
            "one reciprocal pair shifted": (shift_reciprocal_pair, "TRiSK"),
            "mirrored sites and circumcenters": (mirror, "outward"),
        }
        for label, (fn, pattern) in cases.items():
            with self.subTest(corruption=label):
                doc = self._tampered(fn)
                with self.assertRaisesRegex(ValueError, pattern):
                    DecComplex.from_document(doc)
                # strict=False keeps the structural checks only (skew-symmetry, closure, ...).
                DecComplex.from_document(doc, strict=False)

    def test_trisk_stable_dt_guides_williamson2_rk4_steps(self):
        r, g, om = 6_371_220.0, 9.80616, 7.292e-5
        u0 = 2.0 * math.pi * r / (12.0 * 86400.0)
        h0 = 2.94e4 / g
        c = DecComplex.from_document(self.doc_l2)
        h, u = c.williamson2_state(r, om, g, u0, h0)
        dt_est = c.trisk_stable_dt((h, u), radius=r, gravity=g)
        expected = float(np.min(c.primal_lengths)) * r / (math.sqrt(g * float(np.max(h))) + float(np.max(np.abs(u))))
        self.assertAlmostEqual(dt_est, expected, delta=1e-12 * expected)
        dt = 0.5 * dt_est
        hh, uu = h, u
        for _ in range(50):
            hh, uu = c.trisk_step_rk4(hh, uu, dt, radius=r, omega=om, gravity=g)
        self.assertLess(float(np.max(np.abs(hh - h)) / h0), 1e-2)
        self.assertAlmostEqual(float(np.dot(c.star0, hh)) / float(np.dot(c.star0, h)), 1.0, places=12)
        with self.assertRaises(ValueError):
            c.trisk_stable_dt((-h, u), radius=r, gravity=g)

        if HAS_TORCH:
            op = TorchDecOperator(c, device="cpu", dtype=torch.float64)
            ht, ut = torch.as_tensor(h), torch.as_tensor(u)
            dt_t = op.trisk_stable_dt((ht, ut), radius=r, gravity=g)
            self.assertAlmostEqual(dt_t, dt_est, delta=1e-12 * dt_est)
            for _ in range(50):
                ht, ut = op.trisk_step_rk4(ht, ut, 0.5 * dt_t, radius=r, omega=om, gravity=g)
            np.testing.assert_allclose(ht.numpy(), hh, rtol=1e-10, atol=0.0)

    def test_empty_trisk_table_is_structurally_valid_but_not_strictly(self):
        ne = len(self.doc_l2["edges"])
        doc = self._tampered(
            lambda d: d.update(triskOffsets=[0] * (ne + 1), triskEdges=[], triskWeights=[])
        )
        c = DecComplex.from_document(doc, strict=False)
        self.assertEqual(len(c.trisk_edges), 0)
        np.testing.assert_array_equal(c.trisk_perp_flux(np.ones(ne)), np.zeros(ne))
        with self.assertRaisesRegex(ValueError, "TRiSK"):
            DecComplex.from_document(doc)


class TestDecImportWithoutTorch(unittest.TestCase):
    def test_dec_module_imports_and_works_when_torch_is_unavailable(self):
        code = "\n".join(
            [
                "import importlib.abc, sys",
                "class _BlockTorch(importlib.abc.MetaPathFinder):",
                "    def find_spec(self, name, path, target=None):",
                "        if name == 'torch' or name.startswith('torch.'):",
                "            raise ImportError('torch blocked for this test')",
                "        return None",
                "sys.meta_path.insert(0, _BlockTorch())",
                f"sys.path.insert(0, {str(ROOT / 'gpu')!r})",
                "import numpy as np",
                "import catalan_dggs_gpu.dec as dec",
                "v = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64) / np.sqrt(3.0)",
                "f = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]], dtype=np.int64)",
                "a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]",
                "flip = np.einsum('ij,ij->i', a, np.cross(b - a, c - a)) < 0.0",
                "f[flip, 1], f[flip, 2] = f[flip, 2].copy(), f[flip, 1].copy()",
                "cx = dec.DecComplex.from_primal_delaunay(v, f)",
                "assert cx.vertex_count == 4",
                "try:",
                "    dec.TorchDecOperator",
                "except ImportError:",
                "    pass",
                "else:",
                "    raise AssertionError('TorchDecOperator resolved without torch')",
                "assert 'torch' not in sys.modules",
            ]
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
