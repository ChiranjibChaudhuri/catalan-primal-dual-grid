"""Comprehensive host + PyTorch CUDA verification for spherical Optimal Transport.

Tests `catalan_dggs_gpu.optimal_transport` on real native Catalan A4 grids
exported by `mbd` (L0..L3):
  1. Strict host-only import isolation (no `torch`, `tinygrad`, or `scipy` leak).
  2. `BeckmannW1Solver`: linear-exact spherical tangent gradient & M-adjoint
     divergence, geodesic accuracy (< 4% error across theta in {0.3, 0.7, 1.2, 2.0}),
     rotational isotropy (< 2% spread across equatorial/polar/diagonal paths),
     symmetry, zero self-distance, triangle inequality, physical units, and
     strict validation (rejecting bools, NaNs, negatives, zero-mass, bad shapes).
  3. `BenamouBrenierW2Solver`: pure-NumPy DCT-II / IDCT-II exactness, isotropic
     Voronoi-Delaunay kinetic energy identity, dynamic W2 geodesic accuracy on
     Catalan A4 L2 & L3 with `ConservativeMultigrid`, monotonic linear W2 vs
     separation contrasted against the double-penalty RMSE plateau, exact mass
     conservation (< 1e-10) & non-negativity at every McCann geodesic time slice,
     plus `SparseFiniteVolumeLevel` and Jacobi-PCG (`multigrid=None`) parity.
  4. `spherical_wasserstein_barycenter` sharpness vs bimodal Euclidean mean on
     displaced spherical storms (2-member and 3-member ensembles) plus
     `otda_analysis` McCann geodesic interpolation accuracy & diagnostics.
  5. PyTorch CUDA `TorchBeckmannW1` and `TorchBenamouBrenierW2` parity with host
     FP64, exact conservation on CUDA, `.to()`/`.cpu()`/`.float()`/`.double()`
     conversions, and suppressed beta CSR warnings.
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

from catalan_dggs_gpu import (
    ConservativeMultigrid,
    FiniteVolumeTopology,
    GeometricTopology,
    SparseFiniteVolumeLevel,
    TransferPair,
    TransportTopology,
)
from catalan_dggs_gpu.amr import SCHEMA as AMR_SCHEMA, AmrFiniteVolumeTopology
from catalan_dggs_gpu.dec import DecComplex
from catalan_dggs_gpu.optimal_transport import (
    BeckmannW1Solver,
    BenamouBrenierW2Solver,
    OptimalTransportResult,
    TorchBeckmannW1,
    TorchBenamouBrenierW2,
    _dct2_numpy,
    _idct2_numpy,
    _prox_perspective_numpy,
    _prox_perspective_torch,
    otda_analysis,
    spherical_wasserstein_barycenter,
)

try:
    import torch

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
        if p.exists():
            return p
    raise FileNotFoundError("mbd binary not found; build with `cargo build --release --bin mbd`")


def _spherical_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2.0 * np.arctan2(np.linalg.norm(b - a, axis=-1), np.linalg.norm(b + a, axis=-1))


def _gaussian_blob(centers: np.ndarray, areas: np.ndarray, pole: np.ndarray, sigma: float = 0.16) -> np.ndarray:
    p = np.asarray(pole, dtype=np.float64)
    p = p / float(np.linalg.norm(p))
    ang = _spherical_angle(centers, p[None, :])
    raw = np.exp(-0.5 * (ang / sigma) ** 2)
    return raw / float(np.dot(areas, raw))


def _geodesic_point(start: np.ndarray, tangent: np.ndarray, theta: float) -> np.ndarray:
    s = start / float(np.linalg.norm(start))
    t = tangent - float(np.dot(tangent, s)) * s
    t = t / float(np.linalg.norm(t))
    p = math.cos(theta) * s + math.sin(theta) * t
    return p / float(np.linalg.norm(p))


def _spherical_centroid(centers: np.ndarray, areas: np.ndarray, density: np.ndarray) -> np.ndarray:
    v = np.sum((areas * density)[:, None] * centers, axis=0)
    return v / float(np.linalg.norm(v))


def _weighted_rmse(areas: np.ndarray, mu: np.ndarray, nu: np.ndarray) -> float:
    return math.sqrt(float(np.dot(areas, (mu - nu) ** 2)) / float(np.sum(areas)))


def _cell_graph_edges(fv: FiniteVolumeTopology, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Undirected neighbour pairs u < v of a full-domain FV topology with geodesic lengths."""
    n = fv.output_count
    degrees = fv.topology.degrees.astype(np.int64)
    rows = np.repeat(np.arange(n, dtype=np.int64), degrees)
    nbrs = fv.topology.indices[:, 1:][fv.active].astype(np.int64)
    keep = rows < nbrs
    u, v = rows[keep], nbrs[keep]
    return u, v, _spherical_angle(centers[u], centers[v])


def _graph_shortest_paths(fv: FiniteVolumeTopology, centers: np.ndarray) -> np.ndarray:
    from scipy import sparse
    from scipy.sparse.csgraph import shortest_path

    u, v, length = _cell_graph_edges(fv, centers)
    n = fv.output_count
    return shortest_path(sparse.csr_matrix((length, (u, v)), shape=(n, n)), directed=False)


def _graph_min_cost_flow(fv: FiniteVolumeTopology, centers: np.ndarray, supply: np.ndarray) -> float:
    """Exact min-cost flow on the cell graph (geodesic edge lengths) moving `supply` (masses, sum 0)."""
    from scipy import sparse
    from scipy.optimize import linprog

    u, v, length = _cell_graph_edges(fv, centers)
    n = fv.output_count
    e = len(u)
    data = np.concatenate((np.ones(e), -np.ones(e), -np.ones(e), np.ones(e)))
    rows = np.concatenate((u, v, u, v))
    cols = np.concatenate((np.arange(e), np.arange(e), e + np.arange(e), e + np.arange(e)))
    a_eq = sparse.csr_matrix((data, (rows, cols)), shape=(n, 2 * e))
    res = linprog(np.concatenate((length, length)), A_eq=a_eq, b_eq=supply, bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    return float(res.fun)


def _point_mass(n: int, areas: np.ndarray, cell: int) -> np.ndarray:
    d = np.zeros(n, dtype=np.float64)
    d[cell] = 1.0 / areas[cell]
    return d


# Six level-1 cell pairs from the OT-01 review (rng(5) draw); single-cell point masses.
_W1_L1_POINT_PAIRS = ((98, 81), (97, 57), (76, 34), (33, 6), (49, 69), (0, 5))


class TestSphericalOptimalTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mbd = _find_mbd()
        cls.fv = {
            lvl: FiniteVolumeTopology.from_native(cls.mbd, lvl, grid_args=GRID_ARGS)
            for lvl in (0, 1, 2, 3)
        }
        cls.geo_children = {
            coarse: GeometricTopology.from_native(cls.mbd, coarse, relation="children", grid_args=GRID_ARGS)
            for coarse in (0, 1, 2)
        }
        cls.centers_l0 = TransportTopology.from_native(cls.mbd, 0, grid_args=GRID_ARGS).input_centers.copy()
        cls.centers_l1 = TransportTopology.from_native(cls.mbd, 1, grid_args=GRID_ARGS).input_centers.copy()
        cls.centers_l2 = TransportTopology.from_native(cls.mbd, 2, grid_args=GRID_ARGS).input_centers.copy()
        cls.centers_l3 = TransportTopology.from_native(cls.mbd, 3, grid_args=GRID_ARGS).input_centers.copy()

        cls.mg_l1 = ConservativeMultigrid(
            cls.fv[1],
            [TransferPair(cls.geo_children[0])],
            galerkin=True,
        )
        cls.mg_l2 = ConservativeMultigrid(
            cls.fv[2],
            [TransferPair(cls.geo_children[1]), TransferPair(cls.geo_children[0])],
            galerkin=True,
        )
        cls.mg_l3 = ConservativeMultigrid(
            cls.fv[3],
            [
                TransferPair(cls.geo_children[2]),
                TransferPair(cls.geo_children[1]),
                TransferPair(cls.geo_children[0]),
            ],
            galerkin=True,
        )
        cls.device = "cuda" if CUDA_AVAILABLE else "cpu"

    # ------------------------------------------------------------------
    # Test 1: Strict host-only import isolation
    # ------------------------------------------------------------------

    def test_01_host_only_import_isolation(self):
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(ROOT / 'gpu')!r}); "
            "import catalan_dggs_gpu.optimal_transport as ot; "
            "from catalan_dggs_gpu.optimal_transport import ("
            "OptimalTransportResult, BeckmannW1Solver, BenamouBrenierW2Solver, "
            "spherical_wasserstein_barycenter, otda_analysis, "
            "TorchBeckmannW1, TorchBenamouBrenierW2); "
            "assert 'torch' not in sys.modules, 'torch leaked on host import'; "
            "assert 'tinygrad' not in sys.modules, 'tinygrad leaked on host import'; "
            "assert 'scipy' not in sys.modules, 'scipy leaked on host import'"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    # ------------------------------------------------------------------
    # Test 2: Beckmann W1 accuracy, isotropy, metric axioms & validation
    # ------------------------------------------------------------------

    def test_02_beckmann_w1_geodesic_accuracy_isotropy_axioms_and_validation(self):
        rng = np.random.default_rng(2026)
        solver_l3 = BeckmannW1Solver(self.fv[3], self.centers_l3, units="unit-sphere")
        areas3 = self.fv[3].output_areas

        # 1. Exact gradient on linear ambient functions phi(x) = a . x + c and exact M-adjoint div.
        a_vec = rng.normal(size=3)
        phi_lin = self.centers_l3 @ a_vec + 3.25
        g_lin = solver_l3.gradient(phi_lin)
        g_exact = np.stack((solver_l3.t1 @ a_vec, solver_l3.t2 @ a_vec), axis=-1)
        self.assertLess(float(np.max(np.abs(g_lin - g_exact))), 1e-13)
        self.assertLess(float(np.max(np.abs(solver_l3.gradient(np.ones(solver_l3.n))))), 1e-14)

        m_rand = rng.normal(size=(solver_l3.n, 2))
        div_m = solver_l3.divergence(m_rand)
        self.assertLess(abs(float(np.dot(areas3, div_m))), 1e-13)
        lhs_adj = float(np.sum(areas3[:, None] * g_lin * m_rand))
        rhs_adj = -float(np.dot(areas3, phi_lin * div_m))
        self.assertAlmostEqual(lhs_adj, rhs_adj, places=12)

        # 2. Geodesic accuracy (< 4%) across theta in {0.3, 0.7, 1.2, 2.0} and
        #    rotational isotropy (< 2% spread) across equatorial, polar, and diagonal paths!
        paths = {
            "equatorial": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
            "polar": (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
            "diagonal": (
                np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
                np.array([-1.0, 2.0, -1.0]) / math.sqrt(6.0),
            ),
        }
        thetas = (0.3, 0.7, 1.2, 2.0)
        max_rel_err = 0.0
        max_anisotropy = 0.0
        for theta in thetas:
            dists = []
            for path_name, (p0, tdir) in paths.items():
                p1 = _geodesic_point(p0, tdir, theta)
                mu = _gaussian_blob(self.centers_l3, areas3, p0, sigma=0.12)
                nu = _gaussian_blob(self.centers_l3, areas3, p1, sigma=0.12)
                res = solver_l3.solve(mu, nu, max_iter=3500, tol=5e-4)
                self.assertIsInstance(res, OptimalTransportResult)
                self.assertLess(res.mass_error, 1e-12)
                rel_err = abs(res.distance - theta) / theta
                max_rel_err = max(max_rel_err, rel_err)
                self.assertLess(
                    rel_err,
                    0.04,
                    f"W1 geodesic error too large for {path_name} theta={theta}: got {res.distance:.5f} ({rel_err:.2%})",
                )
                dists.append(res.distance)
            spread = (max(dists) - min(dists)) / (sum(dists) / len(dists))
            max_anisotropy = max(max_anisotropy, spread)
            self.assertLess(
                spread,
                0.02,
                f"W1 azimuthal anisotropy too high at theta={theta}: {spread:.3%} (dists={dists})",
            )

        # 3. Metric axioms on L2: zero self-distance, symmetry, triangle inequality, physical scaling.
        solver_l2 = BeckmannW1Solver(self.fv[2], self.centers_l2, units="unit-sphere")
        areas2 = self.fv[2].output_areas
        pa = np.array([1.0, 0.0, 0.0])
        pb = _geodesic_point(pa, np.array([0.0, 1.0, 0.0]), 0.7)
        pc = _geodesic_point(pa, np.array([0.0, 0.4, 0.9]), 1.3)
        mu_a = _gaussian_blob(self.centers_l2, areas2, pa, sigma=0.18)
        mu_b = _gaussian_blob(self.centers_l2, areas2, pb, sigma=0.18)
        mu_c = _gaussian_blob(self.centers_l2, areas2, pc, sigma=0.18)

        res_self = solver_l2.solve(mu_a, mu_a)
        self.assertEqual(res_self.distance, 0.0)
        self.assertEqual(res_self.iterations, 0)

        res_ab = solver_l2.solve(mu_a, mu_b, tol=1e-4, max_iter=4000)
        res_ba = solver_l2.solve(mu_b, mu_a, tol=1e-4, max_iter=4000)
        self.assertAlmostEqual(res_ab.distance, res_ba.distance, delta=1e-6)

        res_bc = solver_l2.solve(mu_b, mu_c, tol=1e-4, max_iter=4000)
        res_ac = solver_l2.solve(mu_a, mu_c, tol=1e-4, max_iter=4000)
        self.assertLessEqual(res_ac.distance, res_ab.distance + res_bc.distance + 1e-3)

        # Physical Earth-radius scaling.
        solver_phys = BeckmannW1Solver(self.fv[2], self.centers_l2, units="physical")
        res_phys = solver_phys.solve(mu_a, mu_b, tol=1e-4, max_iter=4000)
        self.assertAlmostEqual(
            res_phys.distance,
            res_ab.distance * self.fv[2].radius_meters,
            delta=1e-6 * self.fv[2].radius_meters,
        )

        # Direct AmrFiniteVolumeTopology compatibility (centers=None uses amr.sites automatically!).
        fv2 = self.fv[2]
        n2 = fv2.output_count
        deg2 = fv2.topology.degrees.astype(np.int64)
        off2 = np.zeros(n2 + 1, dtype=np.int64)
        np.cumsum(deg2, out=off2[1:])
        act2 = fv2.active
        amr_doc = {
            "schema": AMR_SCHEMA,
            "sites": self.centers_l2.tolist(),
            "cellLevels": [2] * n2,
            "areas": fv2.output_areas.tolist(),
            "offsets": off2.tolist(),
            "neighbors": fv2.topology.indices[:, 1:][act2].astype(int).tolist(),
            "edgeDistances": fv2.edge_distances[act2].tolist(),
            "dualLengths": fv2.dual_lengths[act2].tolist(),
            "conductances": fv2.conductances[act2].tolist(),
            "radiusMeters": fv2.radius_meters,
            "maxStableUnitStep": fv2.max_stable_unit_step,
            "ltsTiers": [0] * n2,
            "lawsonFlips": 0,
            "minDelaunayMargin": 0.1,
        }
        amr_topo = AmrFiniteVolumeTopology.from_document(amr_doc)
        solver_amr_w1 = BeckmannW1Solver(amr_topo)
        res_amr_w1 = solver_amr_w1.solve(mu_a, mu_b, tol=1e-4, max_iter=4000)
        self.assertAlmostEqual(res_amr_w1.distance, res_ab.distance, delta=1e-10)
        solver_amr_w2 = BenamouBrenierW2Solver(amr_topo, multigrid=self.mg_l2, num_time_steps=16)
        res_amr_w2 = solver_amr_w2.solve(mu_a, mu_b, max_iter=200, tol=2e-4)
        self.assertLess(abs(res_amr_w2.distance - 0.7) / 0.7, 0.05)
        self.assertLess(res_amr_w2.mass_error, 1e-10)

        # 4. Strict validation: reject negative, NaN, zero-mass, bad shape, bool scalars/arrays.
        bad_neg = mu_a.copy()
        bad_neg[0] = -1e-4
        with self.assertRaises(ValueError):
            solver_l2.solve(bad_neg, mu_b)
        bad_nan = mu_a.copy()
        bad_nan[1] = float("nan")
        with self.assertRaises(ValueError):
            solver_l2.solve(bad_nan, mu_b)
        with self.assertRaises(ValueError):
            solver_l2.solve(np.zeros_like(mu_a), mu_b)
        with self.assertRaises(ValueError):
            solver_l2.solve(mu_a[:-1], mu_b)
        with self.assertRaises(ValueError):
            solver_l2.solve(mu_a, mu_b, max_iter=True)
        with self.assertRaises(ValueError):
            solver_l2.solve(mu_a, mu_b, tol=False)
        with self.assertRaises(ValueError):
            solver_l2.solve(np.ones(solver_l2.n, dtype=bool), mu_b)

        print(
            f"[W1] L3 max geodesic rel_err={max_rel_err:.2%}, "
            f"max azimuthal anisotropy={max_anisotropy:.2%}"
        )

    # ------------------------------------------------------------------
    # Test 3: Dynamic W2 Benamou-Brenier on L2 & L3 with Multigrid
    # ------------------------------------------------------------------

    def test_03_benamou_brenier_w2_multigrid_accuracy_conservation_and_double_penalty(self):
        rng = np.random.default_rng(77)

        # 1. Pure-NumPy DCT-II / IDCT-II exactness for even and odd K.
        for k_len in (1, 2, 3, 4, 7, 16, 17):
            x = rng.normal(size=(k_len, 5))
            m = np.arange(k_len)[:, None]
            k = np.arange(k_len)[None, :]
            mat = np.cos(math.pi * m * (k + 0.5) / k_len)
            mat[0] *= math.sqrt(1.0 / k_len)
            mat[1:] *= math.sqrt(2.0 / k_len)
            self.assertLess(float(np.max(np.abs(_dct2_numpy(x) - mat @ x))), 1e-13)
            self.assertLess(float(np.max(np.abs(_idct2_numpy(_dct2_numpy(x)) - x))), 1e-13)

        # 2. Vectorized depressed-cubic perspective prox exact KKT check + rho <= 0 branch.
        ra = rng.normal(size=500)
        rb = rng.normal(size=500)
        pr, pm = _prox_perspective_numpy(ra, rb, 0.8)
        self.assertTrue(np.all(np.isfinite(pr)) and np.all(np.isfinite(pm)))
        self.assertTrue(np.all(pr >= 0.0))
        nz = pr > 1e-12
        self.assertLess(float(np.max(np.abs(0.8 * pm[nz] / pr[nz] + pm[nz] - rb[nz]))), 1e-13)
        self.assertLess(
            float(np.max(np.abs(-0.8 * pm[nz] ** 2 / (2.0 * pr[nz] ** 2) + pr[nz] - ra[nz]))),
            1e-13,
        )
        pr_neg, pm_neg = _prox_perspective_numpy(np.array([-2.0, -0.5]), np.array([0.0, 0.1]), 1.0)
        np.testing.assert_array_equal(pr_neg, np.zeros(2))
        np.testing.assert_array_equal(pm_neg, np.zeros(2))

        # 3. Verify Voronoi-Delaunay isotropic kinetic energy identity on L2 & L3.
        solver_l2 = BenamouBrenierW2Solver(self.fv[2], multigrid=self.mg_l2, num_time_steps=16)
        solver_l3 = BenamouBrenierW2Solver(self.fv[3], multigrid=self.mg_l3, num_time_steps=16)
        a_vec = np.array([0.4, -0.7, 0.5])
        exact_ke = (8.0 * math.pi / 3.0) * float(np.dot(a_vec, a_vec))
        for centers, slv, max_err in ((self.centers_l2, solver_l2, 2e-3), (self.centers_l3, solver_l3, 5e-4)):
            mid = centers[slv.u_idx] + centers[slv.v_idx]
            mid /= np.linalg.norm(mid, axis=1, keepdims=True)
            t_uv = centers[slv.v_idx] - centers[slv.u_idx]
            t_uv -= np.sum(t_uv * mid, axis=1, keepdims=True) * mid
            t_uv /= np.linalg.norm(t_uv, axis=1, keepdims=True)
            v_mid = a_vec[None, :] - (mid @ a_vec)[:, None] * mid
            m_e = np.sum(v_mid * t_uv, axis=1)
            disc_ke = float(np.sum(slv.edge_weights * (m_e ** 2)))
            self.assertLess(abs(disc_ke - exact_ke) / exact_ke, max_err)

        # 4. Dynamic W2 monotonic linear distance vs separation theta on L2 and L3,
        #    contrasted against the double-penalty RMSE plateau!
        areas2 = self.fv[2].output_areas
        areas3 = self.fv[3].output_areas
        p0 = np.array([1.0, 0.0, 0.0])
        tdir = np.array([0.0, 1.0, 0.0])
        thetas = (0.3, 0.7, 1.2, 2.0)

        w2_l2_vals = []
        rmse_l2_vals = []
        mu0_l2 = _gaussian_blob(self.centers_l2, areas2, p0, sigma=0.20)
        for theta in thetas:
            p1 = _geodesic_point(p0, tdir, theta)
            nu_l2 = _gaussian_blob(self.centers_l2, areas2, p1, sigma=0.20)
            res = solver_l2.solve(mu0_l2, nu_l2, max_iter=300, tol=1e-4)
            self.assertIsNotNone(res.trajectory)
            self.assertIsNotNone(res.momentum)
            self.assertEqual(res.trajectory.shape, (17, solver_l2.n))
            self.assertEqual(res.momentum.shape, (16, solver_l2.num_edges))
            # Exact mass conservation (< 1e-10) and non-negativity at every time slice!
            self.assertLess(res.mass_error, 1e-10)
            self.assertGreaterEqual(float(np.min(res.trajectory)), 0.0)
            rel_err = abs(res.distance - theta) / theta
            self.assertLess(rel_err, 0.06, f"L2 W2 theta={theta}: got {res.distance:.5f} ({rel_err:.2%})")
            w2_l2_vals.append(res.distance)
            rmse_l2_vals.append(_weighted_rmse(areas2, mu0_l2, nu_l2))

        # Strictly monotonically increasing W2 with linear growth, while RMSE plateaus once blobs separate!
        for i in range(len(w2_l2_vals) - 1):
            self.assertGreater(w2_l2_vals[i + 1], w2_l2_vals[i] + 0.25)
        rmse_plateau_change = abs(rmse_l2_vals[3] - rmse_l2_vals[2]) / rmse_l2_vals[2]
        w2_far_growth = (w2_l2_vals[3] - w2_l2_vals[2]) / w2_l2_vals[2]
        self.assertLess(rmse_plateau_change, 0.02, "RMSE should plateau for well-separated blobs")
        self.assertGreater(w2_far_growth, 0.50, "W2 must continue growing linearly with geodesic separation")

        # Verify L3 with ConservativeMultigrid on theta = 0.7 and 1.2!
        mu0_l3 = _gaussian_blob(self.centers_l3, areas3, p0, sigma=0.16)
        w2_l3_report = []
        for theta in (0.7, 1.2):
            p1 = _geodesic_point(p0, tdir, theta)
            nu_l3 = _gaussian_blob(self.centers_l3, areas3, p1, sigma=0.16)
            res3 = solver_l3.solve(mu0_l3, nu_l3, max_iter=260, tol=2e-4)
            self.assertLess(res3.mass_error, 1e-10)
            self.assertGreaterEqual(float(np.min(res3.trajectory)), 0.0)
            rel_err3 = abs(res3.distance - theta) / theta
            self.assertLess(rel_err3, 0.05, f"L3 W2 theta={theta}: got {res3.distance:.5f} ({rel_err3:.2%})")
            w2_l3_report.append((theta, res3.distance, rel_err3))

        # 5. Zero self-distance, symmetry, SparseFiniteVolumeLevel, and Jacobi-PCG (multigrid=None) parity!
        res_zero = solver_l2.solve(mu0_l2, mu0_l2)
        self.assertEqual(res_zero.distance, 0.0)
        self.assertEqual(res_zero.iterations, 0)

        nu_07 = _gaussian_blob(self.centers_l2, areas2, _geodesic_point(p0, tdir, 0.7), sigma=0.20)
        res_sym = solver_l2.solve(nu_07, mu0_l2, max_iter=300, tol=1e-4)
        self.assertAlmostEqual(res_sym.distance, w2_l2_vals[1], delta=1e-3)

        solver_pcg = BenamouBrenierW2Solver(self.fv[2], multigrid=None, num_time_steps=16)
        res_pcg = solver_pcg.solve(mu0_l2, nu_07, max_iter=300, tol=1e-4)
        self.assertAlmostEqual(res_pcg.distance, w2_l2_vals[1], delta=2e-3)
        self.assertLess(res_pcg.mass_error, 1e-10)

        lvl2 = SparseFiniteVolumeLevel.from_metric(self.fv[2], units="unit-sphere")
        solver_lvl = BenamouBrenierW2Solver(lvl2, multigrid=self.mg_l2, num_time_steps=16)
        res_lvl = solver_lvl.solve(mu0_l2, nu_07, max_iter=300, tol=1e-4)
        self.assertAlmostEqual(res_lvl.distance, w2_l2_vals[1], delta=1e-2)

        # Reject bool num_time_steps.
        with self.assertRaises(ValueError):
            BenamouBrenierW2Solver(self.fv[2], num_time_steps=True)

        print(
            "[W2] L2 dists="
            + ", ".join(f"{t:.1f}->{d:.4f}({(d-t)/t:+.2%})" for t, d in zip(thetas, w2_l2_vals))
            + f" | RMSE plateau change(1.2->2.0)={rmse_plateau_change:.2%}"
            + " | L3="
            + ", ".join(f"{t:.1f}->{d:.4f}({e:.2%})" for t, d, e in w2_l3_report)
        )

    # ------------------------------------------------------------------
    # Test 4: Wasserstein Barycenter sharpness & OTDA interpolation
    # ------------------------------------------------------------------

    def test_04_wasserstein_barycenter_sharpness_and_otda_analysis(self):
        solver = BenamouBrenierW2Solver(self.fv[2], multigrid=self.mg_l2, num_time_steps=16)
        areas = self.fv[2].output_areas
        centers = self.centers_l2

        # Two displaced tropical-cyclone-like Gaussian storm cores separated by 1.0 rad.
        p0 = _geodesic_point(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), -0.5)
        p1 = _geodesic_point(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), +0.5)
        p_mid = np.array([1.0, 0.0, 0.0])
        storm_a = _gaussian_blob(centers, areas, p0, sigma=0.18)
        storm_b = _gaussian_blob(centers, areas, p1, sigma=0.18)

        euclid_mean = 0.5 * (storm_a + storm_b)
        w2_bary, bary_info = spherical_wasserstein_barycenter(
            solver, [storm_a, storm_b], max_iter=300, tol=1e-4, return_info=True
        )

        # Exact mass conservation & non-negativity.
        self.assertLess(bary_info["mass_error"], 1e-10)
        self.assertGreaterEqual(float(np.min(w2_bary)), 0.0)

        # Sharpness & unimodality vs bimodal smeared Euclidean mean!
        # At midpoint p_mid, Euclidean mean has a deep trough while W2 barycenter peaks sharply!
        mid_cell = int(np.argmin(_spherical_angle(centers, p_mid[None, :])))
        peak_euclid = float(np.max(euclid_mean))
        peak_bary = float(np.max(w2_bary))
        val_mid_euclid = float(euclid_mean[mid_cell])
        val_mid_bary = float(w2_bary[mid_cell])

        self.assertGreater(peak_bary, 1.35 * peak_euclid, f"Barycenter peak {peak_bary:.3f} not much sharper than Euclidean {peak_euclid:.3f}")
        self.assertGreater(val_mid_bary, 3.0 * val_mid_euclid, f"Barycenter midpoint {val_mid_bary:.3f} should dominate bimodal Euclidean trough {val_mid_euclid:.3f}")

        # Centroid and peak of W2 barycenter must lie right at the geodesic midpoint p_mid!
        bary_peak_pt = centers[int(np.argmax(w2_bary))]
        self.assertLess(float(_spherical_angle(bary_peak_pt, p_mid)), 0.15)

        # 3-member spherical ensemble star-graph barycenter!
        p_tri_0 = _geodesic_point(p_mid, np.array([0.0, 1.0, 0.0]), 0.45)
        p_tri_1 = _geodesic_point(p_mid, np.array([0.0, -0.5, math.sqrt(3.0) / 2.0]), 0.45)
        p_tri_2 = _geodesic_point(p_mid, np.array([0.0, -0.5, -math.sqrt(3.0) / 2.0]), 0.45)
        e3 = [_gaussian_blob(centers, areas, pt, sigma=0.20) for pt in (p_tri_0, p_tri_1, p_tri_2)]
        euclid_3 = (e3[0] + e3[1] + e3[2]) / 3.0
        bary_3, info_3 = spherical_wasserstein_barycenter(solver, e3, max_iter=220, tol=2e-4, return_info=True)
        self.assertLess(info_3["mass_error"], 1e-10)
        self.assertGreaterEqual(float(np.min(bary_3)), 0.0)
        self.assertGreater(float(np.max(bary_3)), 1.3 * float(np.max(euclid_3)))
        self.assertLess(float(_spherical_angle(centers[int(np.argmax(bary_3))], p_mid)), 0.18)

        # OTDA analysis at weight = 0.25 and weight = 0.50!
        for w_otda in (0.25, 0.5):
            diag = otda_analysis(solver, storm_a, storm_b, weight=w_otda, max_iter=300, tol=1e-4)
            ana = diag["analysis"]
            self.assertLess(diag["mass_error"], 1e-10)
            self.assertGreaterEqual(float(np.min(ana)), 0.0)
            self.assertAlmostEqual(
                diag["background_to_analysis_distance"] + diag["analysis_to_observation_distance"],
                diag["w2_distance"],
                places=12,
            )
            expected_pt = _geodesic_point(p0, np.array([0.0, 1.0, 0.0]), w_otda * 1.0)
            ana_centroid = _spherical_centroid(centers, areas, ana)
            ang_err = float(_spherical_angle(ana_centroid, expected_pt))
            self.assertLess(ang_err, 0.06, f"OTDA centroid error at weight={w_otda}: {ang_err:.4f} rad")

        # Reject bool weight in otda_analysis.
        with self.assertRaises(ValueError):
            otda_analysis(solver, storm_a, storm_b, weight=True)

        print(
            f"[Barycenter] 2-storm peak ratio W2/Euclid={peak_bary / peak_euclid:.2f}x, "
            f"midpoint ratio={val_mid_bary / max(val_mid_euclid, 1e-12):.2f}x | "
            f"3-storm peak ratio={float(np.max(bary_3)) / float(np.max(euclid_3)):.2f}x"
        )

    # ------------------------------------------------------------------
    # Test 5: PyTorch CUDA TorchBeckmannW1 & TorchBenamouBrenierW2 parity
    # ------------------------------------------------------------------

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_05_torch_cuda_w1_and_w2_parity_conservation_and_device_transitions(self):
        dev = self.device
        areas2 = self.fv[2].output_areas
        p0 = np.array([1.0, 0.0, 0.0])
        p1 = _geodesic_point(p0, np.array([0.0, 1.0, 0.0]), 0.8)
        mu = _gaussian_blob(self.centers_l2, areas2, p0, sigma=0.20)
        nu = _gaussian_blob(self.centers_l2, areas2, p1, sigma=0.20)

        # Ensure PyTorch beta CSR UserWarning is cleanly suppressed!
        host_w1 = BeckmannW1Solver(self.fv[2], self.centers_l2, units="unit-sphere")
        host_w2 = BenamouBrenierW2Solver(self.fv[2], multigrid=self.mg_l2, num_time_steps=16)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gpu_w1 = TorchBeckmannW1(host_w1, device=dev, dtype=torch.float64)
            gpu_w2 = TorchBenamouBrenierW2(host_w2, device=dev, dtype=torch.float64)
            csr_warns = [w for w in caught if "Sparse CSR tensor support is in beta state" in str(w.message)]
            self.assertEqual(len(csr_warns), 0, f"Unexpected beta CSR warnings: {csr_warns}")

        # 1. TorchBeckmannW1 FP64 parity with host BeckmannW1Solver.
        res_w1_host = host_w1.solve(mu, nu, max_iter=2000, tol=1e-4)
        res_w1_gpu = gpu_w1.solve(
            torch.as_tensor(mu, device=dev, dtype=torch.float64),
            torch.as_tensor(nu, device=dev, dtype=torch.float64),
            max_iter=2000,
            tol=1e-4,
        )
        w1_rel_diff = abs(res_w1_gpu.distance - res_w1_host.distance) / res_w1_host.distance
        self.assertLess(w1_rel_diff, 1e-8, f"TorchBeckmannW1 parity mismatch: {w1_rel_diff:.3e}")
        self.assertLess(res_w1_gpu.mass_error, 1e-12)

        # Device / dtype transitions on TorchBeckmannW1.
        gpu_w1.cpu().float()
        self.assertEqual(gpu_w1.device, torch.device("cpu"))
        self.assertEqual(gpu_w1.dtype, torch.float32)
        res_w1_f32 = gpu_w1.solve(mu, nu, max_iter=1500, tol=1e-3)
        self.assertLess(abs(res_w1_f32.distance - res_w1_host.distance) / res_w1_host.distance, 1e-2)
        gpu_w1.to(device=dev, dtype=torch.float64)

        # 2. TorchBenamouBrenierW2 FP64 parity with host BenamouBrenierW2Solver + conservation!
        res_w2_host = host_w2.solve(mu, nu, max_iter=240, tol=1e-4)
        res_w2_gpu = gpu_w2.solve(
            torch.as_tensor(mu, device=dev, dtype=torch.float64),
            torch.as_tensor(nu, device=dev, dtype=torch.float64),
            max_iter=240,
            tol=1e-4,
        )
        w2_rel_diff = abs(res_w2_gpu.distance - res_w2_host.distance) / res_w2_host.distance
        self.assertLess(w2_rel_diff, 1e-7, f"TorchBenamouBrenierW2 parity mismatch: {w2_rel_diff:.3e}")
        self.assertLess(res_w2_gpu.mass_error, 1e-10)
        self.assertGreaterEqual(float(np.min(res_w2_gpu.trajectory)), 0.0)
        np.testing.assert_allclose(res_w2_gpu.trajectory, res_w2_host.trajectory, atol=1e-6, rtol=1e-6)

        # Device / dtype transitions on TorchBenamouBrenierW2 (including CPU fallback & FP32).
        gpu_w2.cpu().float()
        self.assertEqual(gpu_w2.device, torch.device("cpu"))
        self.assertEqual(gpu_w2.dtype, torch.float32)
        res_w2_f32 = gpu_w2.solve(mu, nu, max_iter=200, tol=1e-3)
        self.assertLess(abs(res_w2_f32.distance - res_w2_host.distance) / res_w2_host.distance, 1e-2)
        self.assertLess(res_w2_f32.mass_error, 1e-5)

        # Also test TorchBenamouBrenierW2 with multigrid=None (GPU Jacobi-PCG fallback) + OTDA!
        host_w2_pcg = BenamouBrenierW2Solver(self.fv[2], multigrid=None, num_time_steps=16)
        gpu_w2_pcg = TorchBenamouBrenierW2(host_w2_pcg, device=dev, dtype=torch.float64)
        otda_gpu = otda_analysis(gpu_w2_pcg, mu, nu, weight=0.5, max_iter=240, tol=1e-4)
        self.assertLess(otda_gpu["mass_error"], 1e-10)
        self.assertLess(abs(otda_gpu["w2_distance"] - res_w2_host.distance) / res_w2_host.distance, 5e-3)

        print(
            f"[CUDA dev={dev}] W1 parity rel_diff={w1_rel_diff:.2e} | "
            f"W2 parity rel_diff={w2_rel_diff:.2e}, mass_err={res_w2_gpu.mass_error:.2e}"
        )

    # ------------------------------------------------------------------
    # Test 6: Deep-review regression suite (potential, 4:1 stability,
    #         tiny-RHS PCG, physical kinetic energy, CUDA barycenter, .to())
    # ------------------------------------------------------------------

    def test_06_deep_review_regressions(self):
        rng = np.random.default_rng(1234)
        areas1 = self.fv[1].output_areas
        centers1 = self.centers_l1
        areas2 = self.fv[2].output_areas
        p0 = np.array([1.0, 0.0, 0.0])
        p1 = _geodesic_point(p0, np.array([0.0, 1.0, 0.0]), 0.8)
        p2 = _geodesic_point(p0, np.array([0.0, 0.0, 1.0]), 0.8)
        mu = _gaussian_blob(centers1, areas1, p0, sigma=0.25)
        nu = _gaussian_blob(centers1, areas1, p1, sigma=0.25)
        eta = _gaussian_blob(centers1, areas1, p2, sigma=0.25)

        # 1. O(1) Kantorovich/HJB potential optimality (grad(potential) ≈ m/rho) + physical R^2 scaling.
        solver_unit = BenamouBrenierW2Solver(self.fv[1], multigrid=self.mg_l1, num_time_steps=16, units="unit-sphere")
        res_unit = solver_unit.solve(mu, nu, max_iter=300, tol=1e-4)
        assert res_unit.potential is not None and res_unit.trajectory is not None and res_unit.momentum is not None
        self.assertEqual(res_unit.potential.shape, (16, solver_unit.n))
        self.assertTrue(np.isfinite(res_unit.potential).all())
        max_phi = float(np.max(np.abs(res_unit.potential)))
        self.assertGreater(max_phi, 0.1, f"W2 potential collapsed instead of O(1): max|phi|={max_phi:.3e}")

        r_edge = 0.25 * (
            res_unit.trajectory[:-1, solver_unit.u_idx]
            + res_unit.trajectory[1:, solver_unit.u_idx]
            + res_unit.trajectory[:-1, solver_unit.v_idx]
            + res_unit.trajectory[1:, solver_unit.v_idx]
        )
        active_edges = r_edge > 0.1 * float(np.max(r_edge))
        g_phi = solver_unit.gradient(res_unit.potential)
        v_edge = res_unit.momentum[active_edges] / r_edge[active_edges]
        g_act = g_phi[active_edges]
        w_act = np.broadcast_to(solver_unit.edge_weights[None, :], r_edge.shape)[active_edges] * r_edge[active_edges]
        opt_rel_err = math.sqrt(
            float(np.sum(w_act * (g_act - v_edge) ** 2)) / max(float(np.sum(w_act * (v_edge ** 2))), 1e-30)
        )
        self.assertLess(opt_rel_err, 1e-2, f"grad(potential) disagrees with m/rho: rel_err={opt_rel_err:.3e}")

        # Physical units: potential scales as R^2 and kinetic_energy == squared_distance (norm & unnorm).
        solver_phys = BenamouBrenierW2Solver(self.fv[1], multigrid=self.mg_l1, num_time_steps=16, units="physical")
        res_phys = solver_phys.solve(mu, nu, max_iter=300, tol=1e-4)
        assert res_phys.potential is not None and res_phys.trajectory is not None and res_phys.momentum is not None
        r_sq = self.fv[1].radius_meters ** 2
        np.testing.assert_allclose(res_phys.potential, res_unit.potential * r_sq, rtol=1e-6, atol=1e-6 * r_sq)
        ke_phys = solver_phys.kinetic_energy(res_phys.trajectory, res_phys.momentum)
        self.assertLess(
            abs(ke_phys - res_phys.squared_distance) / res_phys.squared_distance,
            2e-2,
            f"Physical kinetic_energy={ke_phys:.6e} != squared_distance={res_phys.squared_distance:.6e}",
        )
        res_phys_unnorm = solver_phys.solve(2.5 * mu, 2.5 * nu, max_iter=300, tol=1e-4, normalize=False)
        assert res_phys_unnorm.trajectory is not None and res_phys_unnorm.momentum is not None
        ke_unnorm = solver_phys.kinetic_energy(res_phys_unnorm.trajectory, res_phys_unnorm.momentum)
        self.assertLess(
            abs(ke_unnorm - res_phys_unnorm.squared_distance) / res_phys_unnorm.squared_distance,
            2e-2,
        )

        # kinetic_energy strict shape/type validation & return_fields bool validation.
        with self.assertRaises(ValueError):
            solver_phys.kinetic_energy(np.zeros((1, solver_phys.n)), np.zeros((0, solver_phys.num_edges)))
        with self.assertRaises(ValueError):
            solver_phys.kinetic_energy(res_phys.trajectory[:-1], res_phys.momentum)
        with self.assertRaises(ValueError):
            solver_phys.kinetic_energy(np.ones_like(res_phys.trajectory, dtype=bool), res_phys.momentum)
        with self.assertRaises(ValueError):
            solver_unit.solve(mu, nu, return_fields=1)
        w1_l1 = BeckmannW1Solver(self.fv[1], centers1)
        with self.assertRaises(ValueError):
            w1_l1.solve(mu, nu, return_fields=0)

        # 2. Non-uniform 4:1 SparseFiniteVolumeLevel PDHG stability + empty CSR row guard.
        lvl_base = SparseFiniteVolumeLevel.from_metric(self.fv[1], units="unit-sphere")
        scale_4to1 = np.where(centers1[:, 0] > 0.0, 4.0, 1.0)
        areas_4to1 = lvl_base.areas * scale_4to1
        areas_4to1 *= (4.0 * math.pi) / float(np.sum(areas_4to1))
        lvl_4to1 = SparseFiniteVolumeLevel(
            areas_4to1,
            lvl_base.offsets.copy(),
            lvl_base.indices.copy(),
            lvl_base.conductances.copy(),
            radius=1.0,
        )
        solver_4to1 = BenamouBrenierW2Solver(lvl_4to1, multigrid=None, num_time_steps=12)
        self.assertGreater(
            solver_4to1._op_norm_sq,
            3.0,
            f"Expected 4:1 mesh _op_norm_sq > 3.0, got {solver_4to1._op_norm_sq:.3f}",
        )
        mu_4to1 = _gaussian_blob(centers1, areas_4to1, np.array([-0.5, 0.8660254, 0.0]), sigma=0.28)
        nu_4to1 = _gaussian_blob(centers1, areas_4to1, np.array([0.5, 0.8660254, 0.0]), sigma=0.28)
        eta_4to1 = _gaussian_blob(centers1, areas_4to1, np.array([0.0, 0.8660254, 0.5]), sigma=0.28)
        res_4to1 = solver_4to1.solve(mu_4to1, nu_4to1, max_iter=240, tol=2e-4)
        self.assertTrue(math.isfinite(res_4to1.distance) and res_4to1.distance > 0.0)
        self.assertLess(res_4to1.mass_error, 1e-10)
        assert res_4to1.trajectory is not None
        self.assertGreaterEqual(float(np.min(res_4to1.trajectory)), 0.0)
        bary_4to1, info_4to1 = spherical_wasserstein_barycenter(
            solver_4to1, [mu_4to1, nu_4to1, eta_4to1], max_iter=120, tol=5e-4, return_info=True
        )
        self.assertTrue(np.isfinite(bary_4to1).all())
        self.assertGreaterEqual(float(np.min(bary_4to1)), 0.0)
        self.assertLess(info_4to1["mass_error"], 1e-10)

        # Reject isolated (zero-degree) CSR row in SparseFiniteVolumeLevel.
        bad_offsets = np.array([0, 1, 2, 2], dtype=np.int64)
        bad_indices = np.array([1, 0], dtype=np.int64)
        bad_conds = np.array([1.0, 1.0], dtype=np.float64)
        bad_lvl = SparseFiniteVolumeLevel(np.ones(3, dtype=np.float64), bad_offsets, bad_indices, bad_conds)
        with self.assertRaises(ValueError):
            BenamouBrenierW2Solver(bad_lvl, num_time_steps=4)

        # 3. Tiny 1e-13 perturbation Jacobi-PCG (no freeze on absolute 1e-30 floors).
        solver_pcg = BenamouBrenierW2Solver(self.fv[2], multigrid=None, num_time_steps=8)
        rhs_tiny = 1e-13 * rng.normal(size=(solver_pcg.n, 8))
        rhs_tiny[:, 0] -= float(np.dot(areas2, rhs_tiny[:, 0])) / float(np.sum(areas2))
        u_tiny = solver_pcg._solve_helmholtz_batch(
            rhs_tiny, solver_pcg._dct_eigenvalues, tol=1e-11, pcg_max_iter=400
        )
        self.assertGreater(float(np.linalg.norm(u_tiny)), 0.0)
        res_tiny = rhs_tiny - (
            solver_pcg._dct_eigenvalues[None, :] * u_tiny - solver_pcg._unit_level.laplacian(u_tiny)
        )
        rel_res_tiny = float(np.linalg.norm(res_tiny)) / float(np.linalg.norm(rhs_tiny))
        self.assertLess(rel_res_tiny, 1e-9, f"Host PCG froze on 1e-13 RHS: rel_res={rel_res_tiny:.3e}")

        # 4. Zero-weight pruning and identical-density short-circuit in spherical_wasserstein_barycenter.
        bary_2 = spherical_wasserstein_barycenter(solver_unit, [mu, nu], weights=[0.5, 0.5], max_iter=200, tol=2e-4)
        bary_pruned = spherical_wasserstein_barycenter(
            solver_unit, [mu, eta, nu], weights=[0.5, 0.0, 0.5], max_iter=200, tol=2e-4
        )
        np.testing.assert_allclose(bary_pruned, bary_2, atol=1e-12, rtol=1e-12)
        bary_one, info_one = spherical_wasserstein_barycenter(
            solver_unit, [mu, eta, nu], weights=[0.0, 1.0, 0.0], return_info=True
        )
        self.assertEqual(info_one["iterations"], 0)
        np.testing.assert_allclose(bary_one, eta, atol=1e-14, rtol=1e-14)
        bary_same, info_same = spherical_wasserstein_barycenter(
            solver_unit, [mu, mu, mu], return_info=True
        )
        self.assertEqual(info_same["iterations"], 0)
        self.assertEqual(info_same["barycenter_objective"], 0.0)
        np.testing.assert_allclose(bary_same, mu, atol=1e-14, rtol=1e-14)

        # 5. PyTorch / CUDA regressions: potential parity, 4:1 GPU stability, CUDA requires_grad
        #    barycenter + 2D tensor, tiny 1e-13 GPU PCG, positional .to(torch.float32), FP32 prox.
        if HAS_TORCH:
            dev = self.device
            gpu_w1 = TorchBeckmannW1(w1_l1, device=dev, dtype=torch.float64)
            gpu_w2 = TorchBenamouBrenierW2(solver_unit, device=dev, dtype=torch.float64)

            with self.assertRaises(ValueError):
                gpu_w1.solve(mu, nu, return_fields=1)
            with self.assertRaises(ValueError):
                gpu_w2.solve(mu, nu, return_fields=0)

            res_gpu = gpu_w2.solve(mu, nu, max_iter=300, tol=1e-4)
            assert res_gpu.potential is not None
            self.assertGreater(float(np.max(np.abs(res_gpu.potential))), 0.1)
            np.testing.assert_allclose(res_gpu.potential, res_unit.potential, atol=1e-5, rtol=1e-5)

            # Non-uniform 4:1 GPU stability.
            gpu_4to1 = TorchBenamouBrenierW2(solver_4to1, device=dev, dtype=torch.float64)
            res_gpu_4to1 = gpu_4to1.solve(mu_4to1, nu_4to1, max_iter=240, tol=2e-4)
            self.assertLess(abs(res_gpu_4to1.distance - res_4to1.distance) / res_4to1.distance, 1e-6)
            self.assertLess(res_gpu_4to1.mass_error, 1e-10)

            # CUDA / requires_grad tensors (1D list with zero-weight pruning + 2D [M, N] tensor).
            t_mu = torch.tensor(mu, device=dev, dtype=torch.float64, requires_grad=True)
            t_nu = torch.tensor(nu, device=dev, dtype=torch.float64, requires_grad=True)
            t_eta = torch.tensor(eta, device=dev, dtype=torch.float64, requires_grad=True)
            t_w = torch.tensor([0.5, 0.0, 0.5], device=dev, dtype=torch.float64, requires_grad=True)
            bary_cuda_list, info_cuda_list = spherical_wasserstein_barycenter(
                gpu_w2, [t_mu, t_eta, t_nu], weights=t_w, max_iter=200, tol=2e-4, return_info=True
            )
            self.assertLess(info_cuda_list["mass_error"], 1e-10)
            np.testing.assert_allclose(bary_cuda_list, bary_2, atol=1e-5, rtol=1e-5)

            t_stack2 = torch.stack((t_mu, t_nu), dim=0)
            bary_cuda_2d, info_cuda_2d = spherical_wasserstein_barycenter(
                gpu_w2, t_stack2, max_iter=200, tol=2e-4, return_info=True
            )
            self.assertLess(info_cuda_2d["mass_error"], 1e-10)
            np.testing.assert_allclose(bary_cuda_2d, bary_2, atol=1e-5, rtol=1e-5)

            # Tiny 1e-13 perturbation GPU Jacobi-PCG.
            gpu_pcg = TorchBenamouBrenierW2(solver_pcg, device=dev, dtype=torch.float64)
            rhs_tiny_t = torch.as_tensor(rhs_tiny, device=dev, dtype=torch.float64)
            u_tiny_t = gpu_pcg._solve_helmholtz_batch(
                rhs_tiny_t, gpu_pcg.dct_eigenvalues, all_zero=False, tol=1e-11, pcg_max_iter=400
            )
            u_tiny_gpu = u_tiny_t.detach().cpu().numpy()
            res_tiny_gpu = rhs_tiny - (
                solver_pcg._dct_eigenvalues[None, :] * u_tiny_gpu - solver_pcg._unit_level.laplacian(u_tiny_gpu)
            )
            rel_res_gpu = float(np.linalg.norm(res_tiny_gpu)) / float(np.linalg.norm(rhs_tiny))
            self.assertLess(rel_res_gpu, 1e-9, f"GPU PCG froze on 1e-13 RHS: rel_res={rel_res_gpu:.3e}")

            # Positional .to(torch.float32) / .to(torch.float64) preserving current device.
            orig_dev1 = gpu_w1.device
            orig_dev2 = gpu_w2.device
            gpu_w1.to(torch.float32)
            gpu_w2.to(torch.float32)
            self.assertEqual(gpu_w1.device, orig_dev1)
            self.assertEqual(gpu_w1.dtype, torch.float32)
            self.assertEqual(gpu_w2.device, orig_dev2)
            self.assertEqual(gpu_w2.dtype, torch.float32)
            gpu_w1.to(torch.float64)
            gpu_w2.to(torch.float64)
            self.assertEqual(gpu_w1.dtype, torch.float64)
            self.assertEqual(gpu_w2.dtype, torch.float64)

            # FP32 perspective prox must have zero dead zone for small b = 1e-7.
            a_f32 = torch.tensor([1.0, 0.5], device=dev, dtype=torch.float32)
            b_f32 = torch.tensor([1e-7, -2e-7], device=dev, dtype=torch.float32)
            gamma_f32 = 0.25
            pr_f32, pm_f32 = _prox_perspective_torch(a_f32, b_f32, gamma_f32)
            expected_m = (a_f32 * b_f32) / (a_f32 + gamma_f32)
            self.assertTrue(bool((pm_f32 != 0.0).all().item()))
            torch.testing.assert_close(pm_f32, expected_m, rtol=1e-5, atol=0.0)

        print(
            f"[Regressions] max|phi|={max_phi:.3f}, grad_opt_rel_err={opt_rel_err:.2e}, "
            f"4:1_op_norm_sq={solver_4to1._op_norm_sq:.2f}, tiny_pcg_rel_res={rel_res_tiny:.2e}"
        )

    # ------------------------------------------------------------------
    # Test 7: Direct DecComplex bridge for Beckmann W1 & Benamou-Brenier W2
    # ------------------------------------------------------------------

    def test_07_dec_complex_w1_and_w2_direct_bridge(self):
        # Build strictly Delaunay subdivided icosahedron DecComplex (V=642, E=1920, F=1280).
        phi_g = (1.0 + math.sqrt(5.0)) / 2.0
        verts = np.array(
            [
                [-1, phi_g, 0],
                [1, phi_g, 0],
                [-1, -phi_g, 0],
                [1, -phi_g, 0],
                [0, -1, phi_g],
                [0, 1, phi_g],
                [0, -1, -phi_g],
                [0, 1, -phi_g],
                [phi_g, 0, -1],
                [phi_g, 0, 1],
                [-phi_g, 0, -1],
                [-phi_g, 0, 1],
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
        for _ in range(3):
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

        dec = DecComplex.from_primal_delaunay(verts, faces, radius_meters=6_371_007.180_918_474)
        self.assertEqual(dec.vertex_count, 642)

        p0 = np.array([1.0, 0.0, 0.0])
        p1 = _geodesic_point(p0, np.array([0.0, 1.0, 0.0]), 0.8)
        mu = _gaussian_blob(dec.sites, dec.star0, p0, sigma=0.18)
        nu = _gaussian_blob(dec.sites, dec.star0, p1, sigma=0.18)

        # BeckmannW1Solver(dec) defaults centers to dec.sites automatically!
        w1 = BeckmannW1Solver(dec)
        np.testing.assert_allclose(w1.centers, dec.sites, atol=0.0, rtol=0.0)
        res_w1 = w1.solve(mu, nu, max_iter=3500, tol=2e-4)
        self.assertLess(abs(res_w1.distance - 0.8) / 0.8, 0.04)
        self.assertLess(res_w1.mass_error, 1e-13)

        # BenamouBrenierW2Solver(dec) directly constructs from DecComplex edges & to_sparse_level!
        w2 = BenamouBrenierW2Solver(dec, num_time_steps=12)
        res_w2 = w2.solve(mu, nu, max_iter=260, tol=2e-4)
        self.assertLess(abs(res_w2.distance - 0.8) / 0.8, 0.05)
        self.assertLess(res_w2.mass_error, 1e-13)
        assert res_w2.trajectory is not None
        self.assertGreaterEqual(float(np.min(res_w2.trajectory)), 0.0)

        # Physical Earth-radius scaling directly on DecComplex.
        w1_phys = BeckmannW1Solver(dec, units="physical")
        res_w1_phys = w1_phys.solve(mu, nu, max_iter=3500, tol=2e-4)
        self.assertAlmostEqual(
            res_w1_phys.distance,
            res_w1.distance * dec.radius_meters,
            delta=1e-6 * dec.radius_meters,
        )

    # ------------------------------------------------------------------
    # Test 8+: W1 on grid-scale structure (OT-01): edge constraints |phi_j - phi_i| <= d_ij
    # ------------------------------------------------------------------

    def test_08_w1_point_masses_bounded_by_cell_graph_and_geodesic(self):
        fv1 = self.fv[1]
        areas1 = fv1.output_areas
        solver = BeckmannW1Solver(fv1, self.centers_l1)
        sp = _graph_shortest_paths(fv1, self.centers_l1)
        for i, j in _W1_L1_POINT_PAIRS:
            res = solver.solve(_point_mass(solver.n, areas1, i), _point_mass(solver.n, areas1, j))
            geo = float(_spherical_angle(self.centers_l1[i], self.centers_l1[j]))
            self.assertLessEqual(res.distance, 1.01 * sp[i, j], f"({i},{j}) W1={res.distance:.5f} > 1.01 * SP={sp[i, j]:.5f}")
            self.assertGreaterEqual(res.distance, 0.85 * geo, f"({i},{j}) W1={res.distance:.5f} < 0.85 * geo={geo:.5f}")
            self.assertLessEqual(res.distance, math.pi * (1.0 + 1e-3))
            self.assertLess(res.mass_error, 1e-12)
            self.assertIsNotNone(res.edge_flux)
            self.assertEqual(res.edge_flux.shape, (solver.num_edges,))

    def test_09_w1_l3_narrow_blobs_match_graph_min_cost_flow(self):
        fv3 = self.fv[3]
        centers = self.centers_l3
        areas3 = fv3.output_areas
        solver = BeckmannW1Solver(fv3, centers)
        h = math.sqrt(4.0 * math.pi / solver.n)
        p0 = np.array([1.0, 0.0, 0.0])
        p1 = _geodesic_point(p0, np.array([0.0, 1.0, 0.0]), 0.7)
        for width in (1.5, 1.0, 0.75, 0.5, 0.0):
            if width > 0.0:
                mu = _gaussian_blob(centers, areas3, p0, sigma=width * h)
                nu = _gaussian_blob(centers, areas3, p1, sigma=width * h)
            else:
                mu = _point_mass(solver.n, areas3, int(np.argmin(_spherical_angle(centers, p0[None, :]))))
                nu = _point_mass(solver.n, areas3, int(np.argmin(_spherical_angle(centers, p1[None, :]))))
            res = solver.solve(mu, nu)
            lp = _graph_min_cost_flow(fv3, centers, areas3 * mu - areas3 * nu)
            rel = res.distance / lp - 1.0
            self.assertLess(abs(rel), 0.06, f"width={width} cells: W1={res.distance:.5f} vs graph LP={lp:.5f} ({rel:+.2%})")
            self.assertLessEqual(rel, 0.01, f"width={width} cells: W1={res.distance:.5f} above graph LP={lp:.5f} ({rel:+.2%})")
            self.assertLessEqual(res.distance, math.pi * (1.0 + 1e-3))

    def test_10_w1_stacked_operator_kernel_is_constants(self):
        centers = {0: self.centers_l0, 1: self.centers_l1, 2: self.centers_l2, 3: self.centers_l3}
        for lvl in (0, 1, 2, 3):
            solver = BeckmannW1Solver(self.fv[lvl], centers[lvl])
            n = solver.n
            rows = np.repeat(np.arange(n), np.diff(solver._g_offsets))
            g1 = np.zeros((n, n))
            g2 = np.zeros((n, n))
            np.add.at(g1, (rows, solver._g_cols), solver._g1_vals)
            np.add.at(g2, (rows, solver._g_cols), solver._g2_vals)
            e_mat = np.zeros((solver.num_edges, n))
            k = np.arange(solver.num_edges)
            e_mat[k, solver.edge_u] = -solver._inv_edge_lengths
            e_mat[k, solver.edge_v] = solver._inv_edge_lengths
            ones = np.ones(n)
            np.testing.assert_allclose(e_mat @ ones, 0.0, atol=1e-12)
            np.testing.assert_allclose(solver.edge_gradient(ones), 0.0, atol=1e-12)
            # Dense SVD of the stacked operator (G1; G2; E): exactly one null direction (the constants).
            sv_stack = np.linalg.svd(np.vstack((g1, g2, e_mat)), compute_uv=False)
            null_stack = int(np.sum(sv_stack <= 1e-10 * sv_stack[0]))
            self.assertEqual(null_stack, 1, f"L{lvl}: stacked operator kernel dim {null_stack}")
            self.assertGreater(sv_stack[-2], 1e-2 * sv_stack[0], f"L{lvl}: near-null mode {sv_stack[-2] / sv_stack[0]:.2e}")
            if lvl == 0:
                # The cell block alone has spurious oscillatory null modes (the OT-01 defect).
                sv_cell = np.linalg.svd(np.vstack((g1, g2)), compute_uv=False)
                self.assertGreater(int(np.sum(sv_cell <= 1e-10 * sv_cell[0])), 1)

            # Step sizes from the stacked norm: tau * sigma * ||K||^2 < 1 in the M -> (M, W) metric.
            sq_a = np.sqrt(solver.areas)
            sq_w = np.sqrt(solver.edge_weights)
            k_weighted = np.vstack((sq_a[:, None] * g1, sq_a[:, None] * g2, sq_w[:, None] * e_mat)) / sq_a[None, :]
            true_norm = float(np.linalg.svd(k_weighted, compute_uv=False)[0])
            self.assertLess(0.98 * (true_norm / solver.operator_norm) ** 2, 1.0)
            self.assertGreaterEqual(solver.operator_norm, true_norm)

    def test_11_w1_unit_mass_never_exceeds_pi(self):
        rng = np.random.default_rng(11)
        for lvl, centers in ((1, self.centers_l1), (2, self.centers_l2)):
            fv = self.fv[lvl]
            areas = fv.output_areas
            solver = BeckmannW1Solver(fv, centers)
            cases = [(rng.random(solver.n) ** 8, rng.random(solver.n) ** 8) for _ in range(2)]
            far = int(np.argmin(np.abs(_spherical_angle(centers, centers[50][None, :]) - 2.6)))
            cases += [(_point_mass(solver.n, areas, 50), _point_mass(solver.n, areas, far))]
            cases += [(_point_mass(solver.n, areas, 50), np.ones(solver.n))]
            for mu, nu in cases:
                res = solver.solve(mu, nu)
                self.assertLessEqual(res.distance, math.pi * (1.0 + 1e-3), f"L{lvl}: W1={res.distance:.5f} > pi")

    def test_11b_w1_antipodal_point_masses_stay_within_one_percent_of_pi(self):
        # The exact distance between antipodal point masses is pi. The cell + edge
        # discretization caps W1 by the cell-graph distance (3.339 here), not by pi, so the
        # converged discrete optimum sits slightly above: 3.1623 on L1 (+0.66 %), about +0.8 %
        # on L2 and +0.4 % on L3. This is discretization error; bound it at 1 %.
        areas1 = self.fv[1].output_areas
        solver = BeckmannW1Solver(self.fv[1], self.centers_l1)
        res = solver.solve(_point_mass(solver.n, areas1, 0), _point_mass(solver.n, areas1, 3))
        self.assertLessEqual(res.distance, math.pi * 1.01)
        self.assertGreaterEqual(res.distance, math.pi * 0.97)

    def test_12_w1_edge_constraints_false_reproduces_cell_only_solver(self):
        # Reference values produced by the unmodified cell-only module (before OT-01).
        # edge_constraints=False reproduced them bit for bit on the machine that recorded
        # them; the tolerances below allow for rounding differences between platforms.
        p0 = np.array([1.0, 0.0, 0.0])
        areas2 = self.fv[2].output_areas
        solver_l2 = BeckmannW1Solver(self.fv[2], self.centers_l2, edge_constraints=False)
        mu_a = _gaussian_blob(self.centers_l2, areas2, p0, sigma=0.18)
        mu_b = _gaussian_blob(self.centers_l2, areas2, _geodesic_point(p0, np.array([0.0, 1.0, 0.0]), 0.7), sigma=0.18)
        res_ab = solver_l2.solve(mu_a, mu_b, tol=1e-4, max_iter=4000)
        mu = _gaussian_blob(self.centers_l2, areas2, p0, sigma=0.20)
        nu = _gaussian_blob(self.centers_l2, areas2, _geodesic_point(p0, np.array([0.0, 1.0, 0.0]), 0.8), sigma=0.20)
        res_t5 = solver_l2.solve(mu, nu, max_iter=2000, tol=1e-4)
        areas3 = self.fv[3].output_areas
        solver_l3 = BeckmannW1Solver(self.fv[3], self.centers_l3, edge_constraints=False)
        d0 = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
        d1 = _geodesic_point(d0, np.array([-1.0, 2.0, -1.0]) / math.sqrt(6.0), 2.0)
        res_l3 = solver_l3.solve(
            _gaussian_blob(self.centers_l3, areas3, d0, sigma=0.12),
            _gaussian_blob(self.centers_l3, areas3, d1, sigma=0.12),
            max_iter=3500,
            tol=5e-4,
        )
        for res, ref_hex, ref_iters in (
            (res_ab, "0x1.636727426f6b4p-1", 4000),
            (res_t5, "0x1.921496e0c57c0p-1", 2000),
            (res_l3, "0x1.f9e5e1c5fca0cp+0", 2400),
        ):
            ref = float.fromhex(ref_hex)
            self.assertAlmostEqual(res.distance, ref, delta=1e-9 * abs(ref))
            self.assertLessEqual(abs(res.iterations - ref_iters), 200)
            self.assertIsNone(res.edge_flux)
        with self.assertRaises(ValueError):
            BeckmannW1Solver(self.fv[2], self.centers_l2, edge_constraints=1)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_13_torch_w1_edge_constraints_cpu(self):
        fv1 = self.fv[1]
        areas1 = fv1.output_areas
        host = BeckmannW1Solver(fv1, self.centers_l1)
        gpu = TorchBeckmannW1(host, device="cpu", dtype=torch.float64)
        sp = _graph_shortest_paths(fv1, self.centers_l1)
        for i, j in _W1_L1_POINT_PAIRS:
            mu = _point_mass(host.n, areas1, i)
            nu = _point_mass(host.n, areas1, j)
            res = gpu.solve(torch.as_tensor(mu), torch.as_tensor(nu))
            geo = float(_spherical_angle(self.centers_l1[i], self.centers_l1[j]))
            self.assertLessEqual(res.distance, 1.01 * sp[i, j])
            self.assertGreaterEqual(res.distance, 0.85 * geo)
            self.assertLessEqual(res.distance, math.pi * (1.0 + 1e-3))
            res_host = host.solve(mu, nu)
            self.assertLess(abs(res.distance - res_host.distance) / res_host.distance, 1e-8)
            np.testing.assert_allclose(res.edge_flux, res_host.edge_flux, atol=1e-8)

        # Cell-only path on Torch still matches the cell-only host solver.
        host_cell = BeckmannW1Solver(fv1, self.centers_l1, edge_constraints=False)
        gpu_cell = TorchBeckmannW1(host_cell, device="cpu", dtype=torch.float64)
        p0 = np.array([1.0, 0.0, 0.0])
        mu = _gaussian_blob(self.centers_l1, areas1, p0, sigma=0.3)
        nu = _gaussian_blob(self.centers_l1, areas1, _geodesic_point(p0, np.array([0.0, 1.0, 0.0]), 0.9), sigma=0.3)
        r_host = host_cell.solve(mu, nu, max_iter=1500)
        r_gpu = gpu_cell.solve(mu, nu, max_iter=1500)
        self.assertLess(abs(r_gpu.distance - r_host.distance) / r_host.distance, 1e-8)
        self.assertIsNone(r_gpu.edge_flux)

        # .to() round trip keeps the edge block usable in float32.
        gpu.float()
        res32 = gpu.solve(mu, nu, max_iter=1500, tol=1e-3)
        self.assertLess(abs(res32.distance - host.solve(mu, nu, max_iter=1500, tol=1e-3).distance), 1e-2)

    # ------------------------------------------------------------------
    # Test 14: convergence flag and iteration-cap warning (OT-02)
    # ------------------------------------------------------------------

    def _no_runtime_warning(self, fn):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = fn()
        self.assertEqual([w for w in caught if issubclass(w.category, RuntimeWarning)], [])
        return out

    def test_14_converged_flag_and_iteration_cap_warning(self):
        areas1 = self.fv[1].output_areas
        centers1 = self.centers_l1
        p0 = np.array([1.0, 0.0, 0.0])
        mu = _gaussian_blob(centers1, areas1, p0, sigma=0.25)
        nu = _gaussian_blob(centers1, areas1, _geodesic_point(p0, np.array([0.0, 1.0, 0.0]), 0.8), sigma=0.25)
        eta = _gaussian_blob(centers1, areas1, _geodesic_point(p0, np.array([0.0, 0.0, 1.0]), 0.8), sigma=0.25)

        # Positional construction with the original nine fields still works.
        legacy = OptimalTransportResult(1.0, 1.0, 3, 0.0, 0.0, 0.0, None, None, None)
        self.assertFalse(legacy.converged)

        # W1: capped run warns and reports converged=False; converged run is silent.
        w1 = BeckmannW1Solver(self.fv[1], centers1)
        with self.assertWarns(RuntimeWarning):
            capped = w1.solve(mu, nu, max_iter=20)
        self.assertFalse(capped.converged)
        self.assertEqual(capped.iterations, 20)
        ok = self._no_runtime_warning(
            lambda: w1.solve(_point_mass(w1.n, areas1, 49), _point_mass(w1.n, areas1, 69))
        )
        self.assertTrue(ok.converged)
        self.assertTrue(w1.solve(mu, mu).converged)

        # W2: capped run warns; the identical-input shortcut is converged.
        w2 = BenamouBrenierW2Solver(self.fv[1], multigrid=self.mg_l1, num_time_steps=8)
        with self.assertWarns(RuntimeWarning):
            capped2 = w2.solve(mu, nu, max_iter=5)
        self.assertFalse(capped2.converged)
        self.assertTrue(w2.solve(mu, mu).converged)

        # Star barycentre (M >= 3) and two-member barycentre expose `converged` in info.
        with self.assertWarns(RuntimeWarning):
            _, info3 = spherical_wasserstein_barycenter(w2, [mu, nu, eta], max_iter=10, return_info=True)
        self.assertFalse(info3["converged"])
        with self.assertWarns(RuntimeWarning):
            _, info2 = spherical_wasserstein_barycenter(w2, [mu, nu], max_iter=5, return_info=True)
        self.assertFalse(info2["converged"])
        _, info1 = spherical_wasserstein_barycenter(w2, [mu], return_info=True)
        self.assertTrue(info1["converged"])

        if HAS_TORCH:
            t1 = TorchBeckmannW1(w1, device="cpu", dtype=torch.float64)
            with self.assertWarns(RuntimeWarning):
                self.assertFalse(t1.solve(mu, nu, max_iter=20).converged)
            ok_t = self._no_runtime_warning(
                lambda: t1.solve(_point_mass(w1.n, areas1, 49), _point_mass(w1.n, areas1, 69))
            )
            self.assertTrue(ok_t.converged)
            t2 = TorchBenamouBrenierW2(w2, device="cpu", dtype=torch.float64)
            with self.assertWarns(RuntimeWarning):
                self.assertFalse(t2.solve(mu, nu, max_iter=5).converged)

    def test_15_barycenter_and_otda_outputs_are_unit_mass_normalized(self):
        # Inputs with total mass 2.5: the barycentre and the normalize=True OTDA analysis are
        # returned at unit mass (the docstrings state this; inputs are normalized first).
        areas1 = self.fv[1].output_areas
        centers1 = self.centers_l1
        p0 = np.array([1.0, 0.0, 0.0])
        mu = 2.5 * _gaussian_blob(centers1, areas1, p0, sigma=0.25)
        nu = 2.5 * _gaussian_blob(centers1, areas1, _geodesic_point(p0, np.array([0.0, 1.0, 0.0]), 0.8), sigma=0.25)
        eta = 2.5 * _gaussian_blob(centers1, areas1, _geodesic_point(p0, np.array([0.0, 0.0, 1.0]), 0.8), sigma=0.25)
        w2 = BenamouBrenierW2Solver(self.fv[1], multigrid=self.mg_l1, num_time_steps=8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for members in ([mu], [mu, nu], [mu, nu, eta]):
                bary = spherical_wasserstein_barycenter(w2, members, max_iter=40)
                self.assertAlmostEqual(float(areas1 @ bary), 1.0, places=10)
            ana = otda_analysis(w2, mu, nu, 0.5, max_iter=40)
            self.assertAlmostEqual(float(areas1 @ ana["analysis"]), 1.0, places=10)
            ana_raw = otda_analysis(w2, mu, nu, 0.5, max_iter=40, normalize=False)
            self.assertAlmostEqual(float(areas1 @ ana_raw["analysis"]), 2.5, places=8)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_16_torch_cuda_request_without_cuda_warns_on_cpu_fallback(self):
        from unittest import mock

        host = BeckmannW1Solver(self.fv[1], self.centers_l1)
        with mock.patch("torch.cuda.is_available", return_value=False):
            with self.assertWarns(RuntimeWarning):
                gpu = TorchBeckmannW1(host, device="cuda", dtype=torch.float64)
        self.assertEqual(gpu.device, torch.device("cpu"))
        # An explicit CPU request stays silent.
        self._no_runtime_warning(lambda: TorchBeckmannW1(host, device="cpu", dtype=torch.float64))


if __name__ == "__main__":
    unittest.main(verbosity=2)
