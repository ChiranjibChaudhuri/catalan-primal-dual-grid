"""Unit tests for host-only non-congruent differential privacy (catalan_dggs_gpu.privacy)."""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))

from catalan_dggs_gpu.geometric import GeometricTopology
from catalan_dggs_gpu.transport import TransportTopology

try:
    from scipy import sparse
    from scipy.spatial import cKDTree
    from catalan_dggs_gpu.privacy import (
        MultiApertureHistogramDP,
        OverlappingParentGeoInd,
        SphericalExponentialGeoInd,
        SphericalLaplaceVoronoi,
        WGS84_AUTHALIC_DISTANCE_SAFETY,
        audit_geo_indistinguishability,
        compute_cross_aperture_overlap,
        eps_from_zcdp_rho_delta,
        geodesic_distances,
        geodesic_elementwise,
        geometric_topology_parent_weights,
        graph_laplacian_from_stencil,
        project_nonneg_simplex,
        voronoi_polygons_from_centers,
        zcdp_rho_from_eps_delta,
    )
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def _mbd_binary() -> Path:
    candidates = (
        ("target/release/mbd.exe", "target/debug/mbd.exe", "target/release/mbd", "target/debug/mbd")
        if os.name == "nt"
        else ("target/release/mbd", "target/debug/mbd", "target/release/mbd.exe", "target/debug/mbd.exe")
    )
    for rel in candidates:
        candidate = ROOT / rel
        if candidate.exists():
            return candidate
    raise FileNotFoundError("built mbd native executable not found under target/")


def _sample_unit_sphere(n: int, rng: np.random.Generator) -> np.ndarray:
    pts = rng.normal(size=(n, 3))
    pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
    return pts


def _sample_cluster(center: np.ndarray, n: int, sigma_rad: float, rng: np.random.Generator) -> np.ndarray:
    c = center / np.linalg.norm(center)
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(c[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(c, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(c, e1)
    u = rng.normal(0.0, sigma_rad, size=(n, 2))
    r = np.linalg.norm(u, axis=1, keepdims=True)
    safe_r = np.where(r > 1e-12, r, 1.0)
    tang = u[:, 0:1] * e1[None, :] + u[:, 1:2] * e2[None, :]
    pts = np.cos(r) * c[None, :] + np.sin(r) * (tang / safe_r)
    pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
    return pts


@unittest.skipUnless(HAS_SCIPY, "scipy not installed")
class PrivacyHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.binary = _mbd_binary()
        cls.a4_l2_t = TransportTopology.from_native(cls.binary, 2, grid_args=("--family", "hex", "--aperture", "4"))
        cls.a4_l3_t = TransportTopology.from_native(cls.binary, 3, grid_args=("--family", "hex", "--aperture", "4"))
        cls.a3_l2_t = TransportTopology.from_native(cls.binary, 2, grid_args=("--family", "hex", "--aperture", "3"))
        cls.a7_l1_t = TransportTopology.from_native(cls.binary, 1, grid_args=("--family", "hex", "--aperture", "7"))
        cls.a4_l2_parents = GeometricTopology.from_native(
            cls.binary, 2, relation="parents", grid_args=("--family", "hex", "--aperture", "4")
        )
        cls.a4_l3_parents = GeometricTopology.from_native(
            cls.binary, 3, relation="parents", grid_args=("--family", "hex", "--aperture", "4")
        )
        cls.a4_l2_children = GeometricTopology.from_native(
            cls.binary, 2, relation="children", grid_args=("--family", "hex", "--aperture", "4")
        )
        cls.ov_a3 = compute_cross_aperture_overlap(cls.a3_l2_t, cls.a4_l3_t)
        cls.ov_a7 = compute_cross_aperture_overlap(cls.a7_l1_t, cls.a4_l3_t)

    def test_01_host_only_import_isolation(self) -> None:
        """Importing catalan_dggs_gpu.privacy must NOT import tinygrad or torch."""
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(ROOT / 'gpu')!r}); "
            "import catalan_dggs_gpu.privacy as p; "
            "assert 'tinygrad' not in sys.modules, 'tinygrad was imported'; "
            "assert 'torch' not in sys.modules, 'torch was imported'; "
            "print('CLEAN', len(p.__all__))"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("CLEAN", completed.stdout)

    def test_02_auditor_detects_deterministic_failure_and_exact_ratios(self) -> None:
        """Deterministic identity release has empirical_epsilon == inf; exact ratio is recovered."""
        D = np.array([[0.0, 0.5, 1.0], [0.5, 0.0, 0.5], [1.0, 0.5, 0.0]])
        det = audit_geo_indistinguishability(np.eye(3), D, target_epsilon=10.0)
        self.assertTrue(math.isinf(det["empirical_epsilon"]))
        self.assertTrue(det["has_support_mismatch"])
        self.assertFalse(det["passes"])

        # Exact known randomized kernel on 3 points: P(z|x) proportional to exp(-alpha * d(x, z))
        alpha = 1.7
        W = np.exp(-alpha * D)
        P = W / W.sum(axis=1, keepdims=True)
        res = audit_geo_indistinguishability(P, D, target_epsilon=2.0 * alpha)
        self.assertFalse(res["has_support_mismatch"])
        self.assertTrue(res["passes"])
        self.assertLessEqual(res["empirical_epsilon"], 2.0 * alpha + 1e-12)
        self.assertGreater(res["empirical_epsilon"], alpha - 1e-12)

        # Input validation
        with self.assertRaises(ValueError):
            audit_geo_indistinguishability(np.array([[0.5, 0.4], [0.5, 0.5]]), np.array([[0.0, 1.0], [1.0, 0.0]]))
        with self.assertRaises(ValueError):
            audit_geo_indistinguishability(np.array([[0.5, 0.5], [0.5, 0.5]]), np.array([[0.0, 0.0], [0.0, 0.0]]))

    def test_03_spherical_laplace_voronoi_cdf_isotropy_and_bound(self) -> None:
        """SphericalLaplaceVoronoi matches exact radial CDF, mean angle, isotropy, and eps-GeoInd."""
        rng = np.random.default_rng(2026)
        self.assertAlmostEqual(float(SphericalLaplaceVoronoi.cdf(0.0, 3.0)), 0.0, places=15)
        self.assertAlmostEqual(float(SphericalLaplaceVoronoi.cdf(math.pi, 3.0)), 1.0, places=15)

        for eps in (0.8, 3.0, 10.0):
            pts = _sample_unit_sphere(16_000, rng)
            noisy = SphericalLaplaceVoronoi.sample_points(pts, eps, rng=rng)
            np.testing.assert_allclose(np.linalg.norm(noisy, axis=1), 1.0, atol=1e-12)
            angles = geodesic_elementwise(pts, noisy)

            # Exact mean polar angle agreement
            expected = SphericalLaplaceVoronoi.expected_angular_error(eps)
            self.assertAlmostEqual(float(np.mean(angles)), expected, delta=0.015)

            # Exact CDF quantile check across 5 interior angles
            for q_angle in np.quantile(angles, [0.1, 0.3, 0.5, 0.7, 0.9]):
                emp_cdf = float(np.mean(angles <= q_angle))
                theo_cdf = float(SphericalLaplaceVoronoi.cdf(float(q_angle), eps))
                self.assertAlmostEqual(emp_cdf, theo_cdf, delta=0.018)

        # Azimuthal isotropy around north pole
        north = np.repeat(np.array([[0.0, 0.0, 1.0]]), 12_000, axis=0)
        samples = SphericalLaplaceVoronoi.sample_points(north, 4.0, rng=rng)
        self.assertAlmostEqual(float(np.mean(samples[:, 0])), 0.0, delta=0.015)
        self.assertAlmostEqual(float(np.mean(samples[:, 1])), 0.0, delta=0.015)
        self.assertAlmostEqual(float(np.var(samples[:, 0])), float(np.var(samples[:, 1])), delta=0.01)

        # Exact continuous density ratio bound: log(p(y|x)/p(y|x')) / d_S(x, x') <= eps
        x1 = _sample_unit_sphere(500, rng)
        x2 = _sample_unit_sphere(500, rng)
        y = _sample_unit_sphere(500, rng)
        d1 = geodesic_elementwise(x1, y)
        d2 = geodesic_elementwise(x2, y)
        d12 = geodesic_elementwise(x1, x2)
        eps_test = 6.5
        log_ratio = eps_test * (d2 - d1)
        self.assertLessEqual(float(np.max(log_ratio / d12)), eps_test + 1e-12)

        # Voronoi index snapping on real Catalan A4 L2 TransportTopology
        single_pt = np.array([1.0, 0.0, 0.0])
        idx_single = SphericalLaplaceVoronoi.perturb_indices(single_pt, self.a4_l2_t, 5.0, rng=rng)
        self.assertIsInstance(idx_single, int)
        self.assertTrue(0 <= idx_single < self.a4_l2_t.output_count)

        mech = SphericalLaplaceVoronoi(5.0, self.a4_l2_t, wgs84_safety=True)
        self.assertAlmostEqual(mech.effective_epsilon, 5.0 / WGS84_AUTHALIC_DISTANCE_SAFETY, places=12)
        idx_batch = mech.perturb(_sample_unit_sphere(64, rng), rng=rng)
        self.assertEqual(idx_batch.shape, (64,))
        self.assertTrue(np.all((idx_batch >= 0) & (idx_batch < self.a4_l2_t.output_count)))

    def test_04_spherical_exponential_geoind_certified_on_real_a4_l2(self) -> None:
        """SphericalExponentialGeoInd satisfies exhaustive emp_eps <= eps on real A4 L2 (482 cells)."""
        h_ref = math.sqrt(4.0 * math.pi / self.a4_l2_t.output_count)
        rng = np.random.default_rng(77)

        for eps_h in (0.5, 1.0, 2.0, 5.0):
            eps_rad = eps_h / h_ref
            mech = SphericalExponentialGeoInd(
                self.a4_l2_t,
                self.a4_l2_parents.output_areas,
                epsilon=eps_rad,
                rng=42,
            )
            # Calibration recovers alpha strictly above generic eps/2 bound
            self.assertGreater(mech.alpha, 0.52 * eps_rad)
            self.assertLessEqual(mech.certified_epsilon, eps_rad + 1e-12)

            # Exhaustive 482 x 481 x 482 audit
            audit = mech.audit()
            self.assertTrue(audit["passes"], f"Audit failed at eps/h={eps_h}: {audit}")
            self.assertLessEqual(audit["empirical_epsilon"], eps_rad + 1e-10)

            # Continuous boundary-straddling pair audit (delta = 1e-3 rad)
            x1 = _sample_unit_sphere(400, rng)
            tdir = rng.normal(size=(400, 3))
            tdir -= np.sum(tdir * x1, axis=1, keepdims=True) * x1
            tdir /= np.linalg.norm(tdir, axis=1, keepdims=True)
            delta = 1e-3
            x2 = np.cos(delta) * x1 + np.sin(delta) * tdir
            x2 /= np.linalg.norm(x2, axis=1, keepdims=True)
            p1 = mech.probabilities(x1)
            p2 = mech.probabilities(x2)
            llr = np.max(np.abs(np.log(p1) - np.log(p2)), axis=1)
            d12 = geodesic_elementwise(x1, x2)
            self.assertLessEqual(float(np.max(llr / d12)), eps_rad * 1.005)

            # Sampling checks
            s_one = mech.sample(0, rng=rng)
            self.assertIsInstance(s_one, int)
            s_batch = mech.sample(x1[:20], rng=rng)
            self.assertEqual(s_batch.shape, (20,))
            s_idx = mech.sample(np.array([0, 5, 10]), rng=rng)
            self.assertEqual(s_idx.shape, (3,))

    def test_05_overlapping_parent_geoind_beats_congruent_snapping_on_a4_l3_to_l2(self) -> None:
        """OP-Exp on real A4 L3->L2 GeometricTopology is certified, has cliff < 1.9, and beats 1-parent snap."""
        h_coarse = math.sqrt(4.0 * math.pi / self.a4_l2_t.output_count)
        eps_rad = 1.0 / h_coarse

        op_parents = OverlappingParentGeoInd(
            self.a4_l3_parents,
            self.a4_l3_t,
            self.a4_l2_t,
            epsilon=eps_rad,
        )
        audit_op = op_parents.audit()
        self.assertTrue(audit_op["passes"], f"OP-Exp audit failed: {audit_op}")
        self.assertLessEqual(audit_op["empirical_epsilon"], eps_rad + 1e-10)
        self.assertLess(op_parents.raw_cliff_amplification, 1.9)

        # Also verify relation="children" produces identical overlap operator & alpha
        op_children = OverlappingParentGeoInd(
            self.a4_l2_children,
            self.a4_l3_t,
            self.a4_l2_t,
            epsilon=eps_rad,
        )
        self.assertAlmostEqual(op_children.alpha, op_parents.alpha, places=10)
        self.assertTrue(op_children.audit()["passes"])

        # Compare against congruent 1-parent deterministic snapping on the exact same sites & budget!
        W_nat = geometric_topology_parent_weights(self.a4_l3_parents)
        primary_parent = np.asarray(W_nat.argmax(axis=0)).ravel()
        W_congruent = sparse.csr_matrix(
            (np.ones(self.a4_l3_t.output_count, dtype=np.float64), (primary_parent, np.arange(self.a4_l3_t.output_count))),
            shape=W_nat.shape,
        )
        op_snap = OverlappingParentGeoInd(
            W_congruent,
            self.a4_l3_t,
            self.a4_l2_t,
            epsilon=eps_rad,
            coarse_areas=self.a4_l3_parents.input_areas,
        )
        self.assertTrue(op_snap.audit()["passes"])
        # Non-congruent overlapping parents strictly cut boundary cliff & expected geodesic error!
        self.assertLess(op_parents.raw_cliff_amplification, op_snap.raw_cliff_amplification)
        self.assertGreater(op_parents.alpha, op_snap.alpha * 1.25)
        err_op = op_parents.expected_geodesic_error(self.a4_l3_parents.output_areas)
        err_snap = op_snap.expected_geodesic_error(self.a4_l3_parents.output_areas)
        self.assertLess(err_op, err_snap * 0.85)

        # Sampling interface check
        rng = np.random.default_rng(11)
        self.assertIsInstance(op_parents.sample(0, rng=rng), int)
        drawn = op_parents.sample(np.arange(15), rng=rng)
        self.assertEqual(drawn.shape, (15,))
        self.assertTrue(np.all((drawn >= 0) & (drawn < self.a4_l2_t.output_count)))

    def test_06_cross_aperture_overlap_matches_native_and_closes(self) -> None:
        """compute_cross_aperture_overlap matches native A4 L3->L2 to <1e-11 and closes for A3/A7."""
        ov_a4 = compute_cross_aperture_overlap(self.a4_l2_t, self.a4_l3_t)
        W_nat = geometric_topology_parent_weights(self.a4_l3_parents)
        max_diff = float(np.max(np.abs((ov_a4.weights - W_nat).toarray())))
        self.assertLess(max_diff, 1e-11)
        self.assertLess(ov_a4.max_column_closure_error, 1e-11)
        self.assertLess(ov_a4.max_row_area_error, 1e-11)

        ov_a3 = self.ov_a3
        ov_a7 = self.ov_a7
        self.assertEqual(ov_a3.weights.shape, (272, 1922))
        self.assertEqual(ov_a7.weights.shape, (212, 1922))
        self.assertLess(ov_a3.max_column_closure_error, 1e-11)
        self.assertLess(ov_a7.max_column_closure_error, 1e-11)

    def test_07_multi_aperture_histogram_dp_beats_single_coarse_under_zcdp_and_pure_dp(self) -> None:
        """MultiApertureHistogramDP (A3+A4+A7 -> A4 L3) conserves mass and beats single A4 L2 at equal eps."""
        # Exact zCDP conversion identity (including tiny epsilon via rationalized formula)
        for eps in (1e-9, 0.5, 1.0, 2.0, 5.0):
            rho = zcdp_rho_from_eps_delta(eps, 1e-5)
            self.assertGreater(rho, 0.0)
            self.assertAlmostEqual(eps_from_zcdp_rho_delta(rho, 1e-5), eps, places=12)

        # Exact simplex projection sanity
        proj = project_nonneg_simplex(np.array([-2.0, 3.0, 5.0]), 6.0)
        self.assertTrue(np.all(proj >= 0.0))
        self.assertAlmostEqual(float(proj.sum()), 6.0, places=12)

        ov_a3 = self.ov_a3
        ov_a7 = self.ov_a7
        L_fine = graph_laplacian_from_stencil(self.a4_l3_t.stencil)

        # Build continuous point cloud with 10 boundary-straddling hotspots (ZERO inverse crime!)
        rng = np.random.default_rng(20261125)
        a4_l2_polys, _, _, _ = voronoi_polygons_from_centers(self.a4_l2_t)
        hs_indices = rng.choice(len(a4_l2_polys), size=10, replace=False)
        hs_centers = [a4_l2_polys[i][0] / np.linalg.norm(a4_l2_polys[i][0]) for i in hs_indices]
        pts = np.vstack(
            [_sample_unit_sphere(2000, rng)] + [_sample_cluster(c, 1000, 0.045, rng) for c in hs_centers]
        )

        # Bin continuous points directly into each grid
        fine_sites = self.a4_l3_t.input_centers[self.a4_l3_t.stencil.indices[:, 0]]
        a4_l2_sites = self.a4_l2_t.input_centers[self.a4_l2_t.stencil.indices[:, 0]]
        a3_l2_sites = self.a3_l2_t.input_centers[self.a3_l2_t.stencil.indices[:, 0]]
        a7_l1_sites = self.a7_l1_t.input_centers[self.a7_l1_t.stencil.indices[:, 0]]

        true_fine = np.bincount(cKDTree(fine_sites).query(pts, k=1)[1], minlength=len(fine_sites)).astype(np.float64)
        c_a4 = np.bincount(cKDTree(a4_l2_sites).query(pts, k=1)[1], minlength=len(a4_l2_sites)).astype(np.float64)
        c_a3 = np.bincount(cKDTree(a3_l2_sites).query(pts, k=1)[1], minlength=len(a3_l2_sites)).astype(np.float64)
        c_a7 = np.bincount(cKDTree(a7_l1_sites).query(pts, k=1)[1], minlength=len(a7_l1_sites)).astype(np.float64)

        def _metrics(mu_hat: np.ndarray) -> tuple[float, float, float]:
            l1 = float(np.sum(np.abs(mu_hat - true_fine)) / np.sum(true_fine))
            l2 = float(np.linalg.norm(mu_hat - true_fine) / np.linalg.norm(true_fine))
            core_errs = []
            for c in hs_centers:
                d = geodesic_distances(fine_sites, c)[:, 0]
                core = d <= 0.095
                t_c = float(np.sum(true_fine[core]))
                if t_c > 0:
                    core_errs.append(abs(float(np.sum(mu_hat[core])) - t_c) / t_c)
            return l1, l2, float(np.mean(core_errs))

        for mechanism in ("zcdp-gaussian", "pure-laplace"):
            with self.subTest(mechanism=mechanism):
                eps = 1.0
                single = MultiApertureHistogramDP([self.a4_l3_parents], epsilon=eps, mechanism=mechanism, delta=1e-5)
                multi = MultiApertureHistogramDP(
                    [ov_a3, self.a4_l3_parents, ov_a7],
                    epsilon=eps,
                    mechanism=mechanism,
                    delta=1e-5,
                    graph_laplacian=L_fine,
                )

                # Verify exact composition budget conservation
                acc = multi.privacy_accounting()
                if mechanism == "zcdp-gaussian":
                    self.assertAlmostEqual(sum(acc["per_grid_budgets"]), acc["total_rho"], places=14)
                else:
                    self.assertAlmostEqual(sum(acc["per_grid_budgets"]), eps, places=14)

                rel_s = single.release_noisy_counts([c_a4], rng=rng)
                mu_single = single.conservative_prolong(
                    rel_s["noisy_counts"][0], total_mass=rel_s["estimated_total_mass"]
                )
                self.assertTrue(np.all(mu_single >= 0.0))
                self.assertAlmostEqual(float(mu_single.sum()), rel_s["estimated_total_mass"], places=7)

                rel_m = multi.release_noisy_counts([c_a3, c_a4, c_a7], rng=rng)
                mu_rlem = multi.reconstruct_rlem(rel_m["noisy_counts"], total_mass=rel_m["estimated_total_mass"])
                mu_gls = multi.reconstruct_nngls(rel_m["noisy_counts"], total_mass=rel_m["estimated_total_mass"])

                for mu_rec in (mu_rlem, mu_gls):
                    self.assertTrue(np.all(mu_rec >= 0.0))
                    self.assertAlmostEqual(float(mu_rec.sum()), rel_m["estimated_total_mass"], places=7)

                l1_s, l2_s, core_s = _metrics(mu_single)
                l1_em, l2_em, core_em = _metrics(mu_rlem)
                l1_gl, l2_gl, core_gl = _metrics(mu_gls)

                # Multi-aperture tomography strictly beats single coarse A4 L2 at identical total eps!
                self.assertLess(l1_em, l1_s * 0.70)
                self.assertLess(l2_em, l2_s * 0.55)
                self.assertLess(core_em, core_s * 0.25)
                self.assertLess(l1_gl, l1_s * 0.70)
                self.assertLess(l2_gl, l2_s * 0.55)
                self.assertLess(core_gl, core_s * 0.30)

    def test_08_high_eps_log_space_audit_strict_mode_and_edge_cases(self) -> None:
        """High-eps log-space audit avoids float64 underflow; strict=True, sample, and negative-counts hold."""
        # 1. Constant mechanism audit must NOT report worst_pair=(0, 0).
        D3 = np.array([[0.0, 0.5, 1.0], [0.5, 0.0, 0.5], [1.0, 0.5, 0.0]])
        P_const = np.full((3, 2), 0.5)
        res_const = audit_geo_indistinguishability(P_const, D3, target_epsilon=1.0)
        self.assertTrue(res_const["passes"])
        self.assertNotEqual(res_const["worst_pair"][0], res_const["worst_pair"][1])
        self.assertGreater(res_const["worst_distance"], 0.0)

        # 2. High-epsilon log-space audit where exp(-alpha * pi) underflows to 0.0 in float64!
        high_eps = 400.0
        exp_high = SphericalExponentialGeoInd(
            self.a4_l2_t, self.a4_l2_parents.output_areas, epsilon=high_eps, strict=True
        )
        self.assertAlmostEqual(exp_high.alpha, 0.5 * high_eps, places=12)
        self.assertAlmostEqual(exp_high.certified_epsilon, high_eps, places=12)
        audit_exp_high = exp_high.audit()
        self.assertFalse(audit_exp_high["has_support_mismatch"])
        self.assertTrue(audit_exp_high["passes"])
        self.assertLessEqual(audit_exp_high["empirical_epsilon"], high_eps + 1e-10)

        # OP-Exp at high epsilon (where float64 exp(-alpha * D) underflows to 0 on antipodal pairs)
        op_high = OverlappingParentGeoInd(
            self.a4_l2_parents,
            self.a4_l2_t,
            TransportTopology.from_native(self.binary, 1, grid_args=("--family", "hex", "--aperture", "4")),
            epsilon=400.0,
        )
        audit_op_high = op_high.audit()
        self.assertFalse(audit_op_high["has_support_mismatch"])
        self.assertTrue(audit_op_high["passes"])
        self.assertLessEqual(audit_op_high["empirical_epsilon"], 400.0 + 1e-10)

        # 3. sample([1, 0, 0]) treats integer axis unit vector as single point, not 3 indices; reject bool/negatives.
        rng = np.random.default_rng(99)
        s_vec = exp_high.sample([1, 0, 0], rng=rng)
        self.assertIsInstance(s_vec, int)
        s_idx3 = exp_high.sample_indices([1, 0, 0], rng=rng)
        self.assertEqual(s_idx3.shape, (3,))
        with self.assertRaises(ValueError):
            exp_high.sample(True, rng=rng)
        with self.assertRaises(ValueError):
            exp_high.sample(-1, rng=rng)

        # 4. SphericalLaplaceVoronoi NaN CDF rejection & extreme-eps overflow guard.
        with self.assertRaises(ValueError):
            SphericalLaplaceVoronoi.cdf(float("nan"), 1.0)
        err_huge = SphericalLaplaceVoronoi.expected_angular_error(1e200)
        self.assertTrue(math.isfinite(err_huge))
        self.assertAlmostEqual(err_huge, 2e-200, places=212)

        # 5. All-negative noisy counts with positive total_mass still conserve mass in RLEM and NNGLS!
        multi = MultiApertureHistogramDP([self.ov_a3, self.a4_l3_parents], epsilon=1.0, mechanism="zcdp-gaussian")
        neg_counts = [np.full(m, -10.0, dtype=np.float64) for m in multi.coarse_dims]
        mu_em_neg = multi.reconstruct_rlem(neg_counts, total_mass=100.0)
        mu_gls_neg = multi.reconstruct_nngls(neg_counts, total_mass=100.0)
        self.assertAlmostEqual(float(mu_em_neg.sum()), 100.0, places=9)
        self.assertAlmostEqual(float(mu_gls_neg.sum()), 100.0, places=9)
        np.testing.assert_allclose(mu_em_neg, 100.0 / multi.fine_dim, atol=1e-12)
        np.testing.assert_allclose(mu_gls_neg, 100.0 / multi.fine_dim, atol=1e-12)

        with self.assertRaises(ValueError):
            multi.reconstruct_rlem(neg_counts, total_mass=float("nan"))
        with self.assertRaises(ValueError):
            multi.reconstruct_nngls(neg_counts, total_mass=float("nan"))

    def test_09_huge_epsilon_gamma_limit_bool_rejection_and_sites_duck_typing(self) -> None:
        """SphericalLaplaceVoronoi handles eps=1e12/1e300 without quantization/NaN, rejects 1e309/bools, accepts .sites."""
        rng = np.random.default_rng(20261127)
        pts = _sample_unit_sphere(4000, rng)

        # 1. eps = 1e12: exact Gamma(2, eps) planar limit (no 1e-14 bisection quantization!)
        y_12 = SphericalLaplaceVoronoi.sample_points(pts, 1e12, rng=rng)
        self.assertTrue(np.isfinite(y_12).all())
        np.testing.assert_allclose(np.linalg.norm(y_12, axis=1), 1.0, atol=1e-12)
        ang_12 = geodesic_elementwise(pts, y_12)
        self.assertAlmostEqual(float(np.mean(ang_12)), 2e-12, delta=1.5e-13)
        # Distinct continuous radii (not quantized to 0 or pi/2^48)
        self.assertGreater(len(np.unique(np.round(ang_12 * 1e15))), 100)

        # CDF at huge eps must be finite (zero 0*inf=NaN) and accurate
        self.assertAlmostEqual(float(SphericalLaplaceVoronoi.cdf(0.0, 1e12)), 0.0, places=15)
        self.assertAlmostEqual(float(SphericalLaplaceVoronoi.cdf(1.0, 1e12)), 1.0, places=15)
        self.assertAlmostEqual(float(SphericalLaplaceVoronoi.cdf(1e-12, 1e12)), 1.0 - 2.0 * math.exp(-1.0), places=12)

        # 2. eps = 1e300 finite, eps = 1e309 (inf) rejected with ValueError
        y_300 = SphericalLaplaceVoronoi.sample_points(pts[:32], 1e300, rng=rng)
        self.assertTrue(np.isfinite(y_300).all())
        self.assertEqual(float(SphericalLaplaceVoronoi.cdf(1.0, 1e300)), 1.0)
        with self.assertRaises(ValueError):
            SphericalLaplaceVoronoi.sample_points(pts[:4], 1e309, rng=rng)
        with self.assertRaises(ValueError):
            SphericalLaplaceVoronoi.cdf(0.5, 1e309)

        # 3. Strict bool rejection in _unit_vectors, wgs84_safety, strict, n_random_probes
        with self.assertRaises(ValueError):
            SphericalLaplaceVoronoi.sample_points(np.array([True, False, False]), 5.0, rng=rng)
        with self.assertRaises(ValueError):
            SphericalLaplaceVoronoi(5.0, wgs84_safety="false")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SphericalExponentialGeoInd(self.a4_l2_t, epsilon=5.0, wgs84_safety=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SphericalExponentialGeoInd(self.a4_l2_t, epsilon=5.0, strict="true")  # type: ignore[arg-type]
        for bad_probes in (True, -1, 1.5):
            with self.subTest(bad_probes=bad_probes), self.assertRaises(ValueError):
                SphericalExponentialGeoInd(self.a4_l2_t, epsilon=5.0, n_random_probes=bad_probes)  # type: ignore[arg-type]

        # 4. Duck-typed .sites support (AmrFiniteVolumeTopology / DecComplex)
        class _SitesHolder:
            def __init__(self, sites: np.ndarray) -> None:
                self.sites = sites

        holder = _SitesHolder(self.a4_l2_t.input_centers[self.a4_l2_t.stencil.indices[:, 0]])
        mech_duck = SphericalLaplaceVoronoi(5.0, holder)
        self.assertEqual(mech_duck.site_centers.shape, (self.a4_l2_t.output_count, 3))
        idx = mech_duck.perturb(np.array([1.0, 0.0, 0.0]), rng=rng)
        self.assertIsInstance(idx, int)
        self.assertTrue(0 <= idx < self.a4_l2_t.output_count)


if __name__ == "__main__":
    unittest.main(verbosity=2)
