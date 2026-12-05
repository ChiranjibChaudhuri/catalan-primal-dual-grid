"""Host + PyTorch CUDA verification tests for `catalan_dggs_gpu.amr`."""
from __future__ import annotations

import copy
import gzip
import io
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np

try:
    from scipy.spatial import ConvexHull
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))

from catalan_dggs_gpu.amr import (
    SCHEMA,
    AmrFiniteVolumeTopology,
    _spherical_polygon_area_3d,
    build_amr_multigrid,
    build_amr_transfer,
)
from catalan_dggs_gpu.multigrid import ConservativeMultigrid, SparseFiniteVolumeLevel

try:
    import torch
    from catalan_dggs_gpu.amr import TorchAmrFiniteVolumeOperator
    from catalan_dggs_gpu.torch_ops import TorchConservativeMultigrid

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
    raise FileNotFoundError("mbd binary not found; build with `cargo build --release --bin mbd`")


def _load_native_sites(mbd: Path, level: int) -> np.ndarray:
    cmd = [
        str(mbd),
        "--family",
        "hex",
        "--aperture",
        "4",
        "--surface",
        "sphere",
        "--radius",
        "1",
        "transport-stencil",
        str(level),
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    return np.asarray(json.loads(res.stdout)["inputCenters"], dtype=np.float64)


def _sph_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2.0 * np.arctan2(np.linalg.norm(b - a, axis=-1), np.linalg.norm(b + a, axis=-1))


def _signed_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    num = np.einsum("...i,...i->...", a, np.cross(b, c))
    den = (
        1.0
        + np.einsum("...i,...i->...", a, b)
        + np.einsum("...i,...i->...", b, c)
        + np.einsum("...i,...i->...", c, a)
    )
    return 2.0 * np.arctan2(num, den)


def _build_amr_document_from_sites(
    sites: np.ndarray,
    cell_levels: np.ndarray,
    *,
    radius_meters: float = 6_371_007.180_918_474,
    lawson_flips: int = 0,
) -> dict:
    """Build a valid `catalan-amr-finite-volume-v1` document from Delaunay primal sites."""
    pts = sites / np.linalg.norm(sites, axis=1, keepdims=True)
    hull = ConvexHull(pts)
    faces = hull.simplices.astype(np.int64).copy()
    a, b, c = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    flip = np.einsum("ij,ij->i", a, np.cross(b, c)) < 0.0
    faces[flip, 1], faces[flip, 2] = faces[flip, 2].copy(), faces[flip, 1].copy()

    # Tangent-frame circumcenters
    a, b, c = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    u, v = b - a, c - a
    e = u - a * np.einsum("ij,ij->i", a, u)[:, None]
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    f = np.cross(a, e)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    u1, u2 = np.einsum("ij,ij->i", u, e), np.einsum("ij,ij->i", u, f)
    v1, v2 = np.einsum("ij,ij->i", v, e), np.einsum("ij,ij->i", v, f)
    det = u1 * v2 - u2 * v1
    r, s = 0.5 * np.einsum("ij,ij->i", u, u), 0.5 * np.einsum("ij,ij->i", v, v)
    cc = a + ((r * v2 - s * u2) / det)[:, None] * e + ((u1 * s - v1 * r) / det)[:, None] * f
    cc /= np.linalg.norm(cc, axis=1, keepdims=True)

    n = len(pts)
    dir_edge: dict[tuple[int, int], int] = {}
    start_face = np.full(n, -1, dtype=np.int64)
    for fi, (i0, i1, i2) in enumerate(faces.tolist()):
        dir_edge[(i0, i1)] = fi
        dir_edge[(i1, i2)] = fi
        dir_edge[(i2, i0)] = fi
        for vv in (i0, i1, i2):
            if start_face[vv] < 0:
                start_face[vv] = fi

    # Strict Delaunay margin
    min_margin = float("inf")
    for fi, (i0, i1, i2) in enumerate(faces.tolist()):
        c_f = cc[fi]
        r2 = float(np.sum((c_f - pts[i0]) ** 2))
        for uu, vv in ((i0, i1), (i1, i2), (i2, i0)):
            gj = dir_edge[(vv, uu)]
            opp = next(x for x in faces[gj].tolist() if x != uu and x != vv)
            o2 = float(np.sum((c_f - pts[opp]) ** 2))
            min_margin = min(min_margin, (o2 - r2) / (o2 + r2))

    areas = np.empty(n, dtype=np.float64)
    offsets = [0]
    neighbors: list[int] = []
    degrees: list[int] = []
    dists: list[float] = []
    lens: list[float] = []
    conds: list[float] = []
    edge_cache: dict[tuple[int, int], tuple[float, float, float]] = {}

    for i in range(n):
        f0 = int(start_face[i])
        fc = f0
        ring_idx = []
        nbr_ring = []
        while True:
            t0, t1, t2 = faces[fc].tolist()
            if t0 == i:
                nxt_v = t2
            elif t1 == i:
                nxt_v = t0
            else:
                nxt_v = t1
            ring_idx.append(fc)
            nbr_ring.append(nxt_v)
            fc = dir_edge[(i, nxt_v)]
            if fc == f0:
                break
        ring = cc[ring_idx]
        areas[i] = float(np.sum(_signed_area(np.broadcast_to(pts[i], ring.shape), ring, np.roll(ring, -1, axis=0))))
        deg = len(nbr_ring)
        degrees.append(deg)
        for k in range(deg):
            j = nbr_ring[k]
            p0, p1 = ring[k], ring[(k + 1) % deg]
            key = (min(i, j), max(i, j))
            if key not in edge_cache:
                d_ij = float(_sph_angle(pts[key[0]], pts[key[1]]))
                l_ij = float(_sph_angle(p0, p1))
                edge_cache[key] = (d_ij, l_ij, l_ij / d_ij)
            d_ij, l_ij, c_ij = edge_cache[key]
            neighbors.append(j)
            dists.append(d_ij)
            lens.append(l_ij)
            conds.append(c_ij)
        offsets.append(len(neighbors))

    offsets_arr = np.asarray(offsets, dtype=np.int64)
    conds_arr = np.asarray(conds, dtype=np.float64)
    row_sums = np.add.reduceat(conds_arr, offsets_arr[:-1])
    tau = areas / row_sums
    max_step = float(np.min(tau))
    ratio = max(float(np.max(tau)) / max_step, 1.0)
    max_tier = min(int(math.floor(math.log2(ratio))), 12)
    dt_coarse = max_step * (2**max_tier)
    tiers = np.zeros(n, dtype=np.int32)
    for i in range(n):
        k = 0
        while k < max_tier and (dt_coarse / (2**k)) > tau[i]:
            k += 1
        tiers[i] = k
    # Smooth tiers: |tier[i] - tier[j]| <= 1
    nbrs_arr = np.asarray(neighbors, dtype=np.int64)
    for _ in range(max_tier + 1):
        changed = False
        for i in range(n):
            for j in nbrs_arr[offsets_arr[i] : offsets_arr[i + 1]]:
                if tiers[i] > tiers[j] + 1:
                    tiers[j] = tiers[i] - 1
                    changed = True
        if not changed:
            break

    return {
        "schema": SCHEMA,
        "sites": pts.tolist(),
        "cellLevels": cell_levels.astype(int).tolist(),
        "areas": areas.tolist(),
        "offsets": offsets,
        "neighbors": neighbors,
        "degrees": degrees,
        "edgeDistances": dists,
        "dualLengths": lens,
        "conductances": conds,
        "radiusMeters": radius_meters,
        "maxStableUnitStep": max_step,
        "ltsTiers": tiers.tolist(),
        "lawsonFlips": lawson_flips,
        "minDelaunayMargin": min_margin,
        "units": {
            "areas": "steradians",
            "edgeDistances": "radians",
            "dualLengths": "radians",
            "conductances": "dimensionless",
        },
    }


def _build_red_green_sites(sites_by_l: dict[int, np.ndarray], center: np.ndarray, r_l3: float, r_l4: float | None):
    """Build 2:1 vertex-graded red-green nested A4 site set on L2..L3 or L2..L4."""
    fine_l = 4 if r_l4 is not None else 3
    faces = {}
    edge_mid = {}
    face_ch = {}
    face_par = {}
    for l in range(2, fine_l + 1):
        pts = sites_by_l[l]
        h = ConvexHull(pts)
        f = h.simplices.astype(np.int64).copy()
        a, b, c = pts[f[:, 0]], pts[f[:, 1]], pts[f[:, 2]]
        fl = np.einsum("ij,ij->i", a, np.cross(b, c)) < 0.0
        f[fl, 1], f[fl, 2] = f[fl, 2].copy(), f[fl, 1].copy()
        faces[l] = f
    for l in range(2, fine_l):
        n_old = len(sites_by_l[l])
        new_pts = sites_by_l[l + 1][n_old:]
        elist = sorted({(int(min(u, v)), int(max(u, v))) for tri in faces[l] for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))})
        mids = np.array([sites_by_l[l][u] + sites_by_l[l][v] for u, v in elist])
        mids /= np.linalg.norm(mids, axis=1, keepdims=True)
        best = np.argmax(mids @ new_pts.T, axis=1)
        em = {e: int(n_old + b) for e, b in zip(elist, best)}
        edge_mid[l] = em
        fmap = {tuple(sorted(tri.tolist())): idx for idx, tri in enumerate(faces[l + 1])}
        ch = np.empty((len(faces[l]), 4), dtype=np.int64)
        par = np.empty(len(faces[l + 1]), dtype=np.int64)
        for fi, (a, b, c) in enumerate(faces[l].tolist()):
            mab = em[(min(a, b), max(a, b))]
            mbc = em[(min(b, c), max(b, c))]
            mca = em[(min(c, a), max(c, a))]
            for k, tri in enumerate([(a, mab, mca), (mab, b, mbc), (mca, mbc, c), (mab, mbc, mca)]):
                cj = fmap[tuple(sorted(tri))]
                ch[fi, k] = cj
                par[cj] = fi
        face_ch[l] = ch
        face_par[l + 1] = par

    nbrs = {}
    v2f = {}
    for l in range(2, fine_l):
        fl = faces[l]
        e2f = {}
        nb = np.full((len(fl), 3), -1, dtype=np.int64)
        vf: dict[int, list[int]] = {}
        for fi, (a, b, c) in enumerate(fl.tolist()):
            for v in (a, b, c):
                vf.setdefault(v, []).append(fi)
            for slot, (u, v) in enumerate(((b, c), (c, a), (a, b))):
                if (v, u) in e2f:
                    gj, gs = e2f[(v, u)]
                    nb[fi, slot] = gj
                    nb[gj, gs] = fi
                else:
                    e2f[(u, v)] = (fi, slot)
        nbrs[l] = nb
        v2f[l] = vf

    red: dict[int, set[int]] = {l: set() for l in range(2, fine_l)}
    for l in range(2, fine_l):
        fl = faces[l]
        sl = sites_by_l[l]
        cen = sl[fl[:, 0]] + sl[fl[:, 1]] + sl[fl[:, 2]]
        cen /= np.linalg.norm(cen, axis=1, keepdims=True)
        ang = _sph_angle(cen, center[None, :])
        req = np.where((r_l4 is not None) & (ang < (r_l4 or 0.0)), 4, np.where(ang < r_l3, 3, 2))
        red[l].update(np.flatnonzero(req > l).tolist())

    while True:
        changed = False
        for l in range(fine_l - 1, 2, -1):
            add_p = set()
            for fi in red[l]:
                add_p.add(int(face_par[l][fi]))
                for v in faces[l][fi].tolist():
                    for gj in v2f[l][v]:
                        add_p.add(int(face_par[l][gj]))
            before = len(red[l - 1])
            red[l - 1].update(add_p)
            if len(red[l - 1]) > before:
                changed = True
        for l in range(2, fine_l):
            act = range(len(faces[l])) if l == 2 else [int(c) for pf in red[l - 1] for c in face_ch[l - 1][pf]]
            prom = [fi for fi in act if fi not in red[l] and sum(1 for g in nbrs[l][fi] if int(g) in red[l]) >= 2]
            if prom:
                red[l].update(prom)
                changed = True
        if not changed:
            break

    used: set[int] = set(range(len(sites_by_l[2])))
    for l in range(2, fine_l):
        for fi in red[l]:
            a, b, c = faces[l][fi].tolist()
            for u, v in ((a, b), (b, c), (c, a)):
                used.add(edge_mid[l][(min(u, v), max(u, v))])
    used_sorted = sorted(used)
    pts = sites_by_l[fine_l][used_sorted]
    levels = np.array(
        [next(l for l in range(2, fine_l + 1) if g < len(sites_by_l[l])) for g in used_sorted],
        dtype=np.int32,
    )
    return pts, levels


@unittest.skipUnless(HAS_SCIPY, "scipy not installed")
class TestAmrGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mbd = _find_mbd()
        cls.sites_by_l = {l: _load_native_sites(cls.mbd, l) for l in (2, 3, 4)}
        lat, lon = math.radians(25.0), math.radians(40.0)
        cls.center = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])

        pts_fine, lvls_fine = _build_red_green_sites(cls.sites_by_l, cls.center, r_l3=0.66, r_l4=0.44)
        pts_mid, lvls_mid = _build_red_green_sites(cls.sites_by_l, cls.center, r_l3=0.66, r_l4=None)

        cls.doc_amr_fine = _build_amr_document_from_sites(pts_fine, lvls_fine, lawson_flips=10)
        cls.doc_amr_mid = _build_amr_document_from_sites(pts_mid, lvls_mid, lawson_flips=2)
        cls.doc_uni_l2 = _build_amr_document_from_sites(
            cls.sites_by_l[2], np.full(len(cls.sites_by_l[2]), 2, dtype=np.int32)
        )

        cls.topo_fine = AmrFiniteVolumeTopology.from_document(cls.doc_amr_fine)
        cls.topo_mid = AmrFiniteVolumeTopology.from_document(cls.doc_amr_mid)
        cls.topo_l2 = AmrFiniteVolumeTopology.from_document(cls.doc_uni_l2)
        cls.device = "cuda" if CUDA_AVAILABLE else "cpu"

    def test_host_only_import_isolation(self):
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(ROOT / 'gpu')!r}); "
            "from catalan_dggs_gpu.amr import AmrFiniteVolumeTopology, build_amr_transfer, build_amr_multigrid; "
            "assert 'torch' not in sys.modules, 'torch leaked on host import'; "
            "assert 'tinygrad' not in sys.modules, 'tinygrad leaked on host import'"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_topology_validation_and_npz_json_roundtrip(self):
        topo = self.topo_fine
        self.assertLess(topo.cell_count, 1200)
        self.assertGreaterEqual(topo.max_degree, 7)
        self.assertAlmostEqual(float(topo.areas.sum()), 4.0 * math.pi, places=11)

        with tempfile.TemporaryDirectory(prefix="catalan-amr-") as tmp:
            json_path = Path(tmp) / "amr.json"
            json_path.write_text(json.dumps(topo.to_document()), encoding="utf-8")
            reloaded_json = AmrFiniteVolumeTopology.from_json(json_path)
            np.testing.assert_allclose(reloaded_json.areas, topo.areas, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(reloaded_json.conductances, topo.conductances, atol=0.0, rtol=0.0)

            npz_path = Path(tmp) / "amr.npz"
            topo.save(npz_path)
            reloaded_npz = AmrFiniteVolumeTopology.load(npz_path)
            np.testing.assert_array_equal(reloaded_npz.offsets, topo.offsets)
            np.testing.assert_array_equal(reloaded_npz.neighbors, topo.neighbors)
            np.testing.assert_allclose(reloaded_npz.conductances, topo.conductances, atol=0.0, rtol=0.0)

            # Enforce allocation caps on cached load.
            with self.assertRaises(ValueError):
                AmrFiniteVolumeTopology.load(npz_path, max_cells=100)

        # Reject tampered schema, asymmetric conductance, and bad area closure.
        bad_schema = dict(self.doc_amr_fine, schema="wrong-schema")
        with self.assertRaises(ValueError):
            AmrFiniteVolumeTopology.from_document(bad_schema)

        bad_cond = json.loads(json.dumps(self.doc_amr_fine))
        bad_cond["conductances"][0] *= 1.1
        with self.assertRaises(ValueError):
            AmrFiniteVolumeTopology.from_document(bad_cond)

        bad_area = json.loads(json.dumps(self.doc_amr_fine))
        bad_area["areas"][0] *= 1.5
        with self.assertRaises(ValueError):
            AmrFiniteVolumeTopology.from_document(bad_area)

        # Accept optional maxOrthogonalityError >= 0 and reject negative/NaN values.
        with_orth = json.loads(json.dumps(self.doc_amr_fine))
        with_orth["maxOrthogonalityError"] = 1e-14
        topo_orth = AmrFiniteVolumeTopology.from_document(with_orth)
        self.assertAlmostEqual(topo_orth.max_orthogonality_error, 1e-14, places=18)
        with_orth["maxOrthogonalityError"] = -1e-6
        with self.assertRaises(ValueError):
            AmrFiniteVolumeTopology.from_document(with_orth)

        # Reject tampered edgeDistances even if conductances are rescaled consistently.
        bad_dist = json.loads(json.dumps(self.doc_amr_fine))
        bad_dist["edgeDistances"] = [d * 1.05 for d in bad_dist["edgeDistances"]]
        bad_dist["conductances"] = [l / d for l, d in zip(bad_dist["dualLengths"], bad_dist["edgeDistances"])]
        with self.assertRaises(ValueError):
            AmrFiniteVolumeTopology.from_document(bad_dist)

        # Reject uint8 degree wrap: CSR degree 260 wraps to 4 in uint8 and must NOT pass!
        bad_wrap = json.loads(json.dumps(self.doc_uni_l2))
        n_l2 = len(bad_wrap["areas"])
        orig_deg0 = bad_wrap["offsets"][1] - bad_wrap["offsets"][0]
        extra = 260 - orig_deg0
        bad_wrap["offsets"] = [0] + [off + extra for off in bad_wrap["offsets"][1:]]
        bad_wrap["neighbors"] = bad_wrap["neighbors"][:orig_deg0] + [1] * extra + bad_wrap["neighbors"][orig_deg0:]
        bad_wrap["edgeDistances"] = bad_wrap["edgeDistances"][:orig_deg0] + [0.1] * extra + bad_wrap["edgeDistances"][orig_deg0:]
        bad_wrap["dualLengths"] = bad_wrap["dualLengths"][:orig_deg0] + [0.1] * extra + bad_wrap["dualLengths"][orig_deg0:]
        bad_wrap["conductances"] = bad_wrap["conductances"][:orig_deg0] + [1.0] * extra + bad_wrap["conductances"][orig_deg0:]
        bad_wrap.pop("degrees", None)
        with self.assertRaises(ValueError):
            AmrFiniteVolumeTopology.from_document(bad_wrap)

        # Reject signed int8 ltsTiers in cached NPZ archive.
        with tempfile.TemporaryDirectory(prefix="catalan-amr-badcache-") as tmp:
            bad_npz = Path(tmp) / "bad_lts.npz"
            meta = {
                "schema": SCHEMA,
                "cellCount": topo.cell_count,
                "edgeCount": topo.edge_count,
                "radiusMeters": topo.radius_meters,
                "maxStableUnitStep": topo.max_stable_unit_step,
                "lawsonFlips": topo.lawson_flips,
                "minDelaunayMargin": topo.min_delaunay_margin,
            }
            np.savez_compressed(
                bad_npz,
                metadata=np.array(json.dumps(meta)),
                sites=topo.sites,
                cellLevels=topo.cell_levels,
                areas=topo.areas,
                offsets=topo.offsets,
                neighbors=topo.neighbors,
                edgeDistances=topo.edge_distances,
                dualLengths=topo.dual_lengths,
                conductances=topo.conductances,
                ltsTiers=topo.lts_tiers.astype(np.int8),
            )
            with self.assertRaises(ValueError):
                AmrFiniteVolumeTopology.load(bad_npz)

            # Reject duplicate ZIP members in cached NPZ archive.
            good_npz = Path(tmp) / "good.npz"
            dup_npz = Path(tmp) / "dup.npz"
            topo.save(good_npz)
            with zipfile.ZipFile(good_npz, "r") as zin, zipfile.ZipFile(dup_npz, "w") as zout:
                for info in zin.infolist():
                    zout.writestr(info.filename, zin.read(info.filename))
                zout.writestr("areas.npy", zin.read("areas.npy"))
            with self.assertRaises(ValueError):
                AmrFiniteVolumeTopology.load(dup_npz)

        # Verify MAX_LTS_TIER is aligned to 12 (tier 13 rejected).
        from catalan_dggs_gpu.amr import MAX_LTS_TIER
        self.assertEqual(MAX_LTS_TIER, 12)
        bad_tier = json.loads(json.dumps(self.doc_uni_l2))
        bad_tier["ltsTiers"] = [13] * len(bad_tier["ltsTiers"])
        with self.assertRaises(ValueError):
            AmrFiniteVolumeTopology.from_document(bad_tier)

    def test_four_cell_spherical_tetrahedron_overlap_conservation(self):
        """Exact 3D spherical polygon clipping must close even for 4-cell spherical tetrahedra."""
        tet1 = np.array(
            [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
            dtype=np.float64,
        )
        tet1 /= np.linalg.norm(tet1, axis=1, keepdims=True)
        # Rotate tet1 by a nontrivial 3D SO(3) rotation so cells straddle broadly across hemispheres.
        ang = 0.73
        rot = np.array(
            [
                [math.cos(ang), -math.sin(ang), 0.0],
                [math.sin(ang), math.cos(ang), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        ang2 = 0.41
        rot2 = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(ang2), -math.sin(ang2)],
                [0.0, math.sin(ang2), math.cos(ang2)],
            ],
            dtype=np.float64,
        )
        tet2 = (rot2 @ rot @ tet1.T).T
        lvls = np.zeros(4, dtype=np.int32)
        topo_a = AmrFiniteVolumeTopology.from_document(_build_amr_document_from_sites(tet1, lvls))
        topo_b = AmrFiniteVolumeTopology.from_document(_build_amr_document_from_sites(tet2, lvls))
        self.assertEqual(topo_a.cell_count, 4)
        self.assertEqual(int(np.min(topo_a.degrees)), 3)

        tr = build_amr_transfer(topo_a, topo_b)
        rng = np.random.default_rng(19)
        ub = rng.normal(size=4)
        ua = tr.restrict(ub)
        # Exact global mass conservation and adjoint identity.
        self.assertAlmostEqual(float(np.dot(topo_a.areas, ua)), float(np.dot(topo_b.areas, ub)), places=12)
        ca = rng.normal(size=4)
        self.assertAlmostEqual(
            float(np.dot(topo_a.areas * ua, ca)),
            float(np.dot(topo_b.areas * ub, tr.prolong(ca))),
            places=12,
        )

    def test_multigrid_host_and_cuda_vcycle_convergence(self):
        # Verify SparseFiniteVolumeLevel bridge & exact M_c R == (M_f P)^T adjointness.
        lvl = self.topo_fine.to_sparse_level("unit-sphere")
        self.assertIsInstance(lvl, SparseFiniteVolumeLevel)
        tr_01 = build_amr_transfer(self.topo_mid, self.topo_fine)
        tr_12 = build_amr_transfer(self.topo_l2, self.topo_mid)

        # Exact mass adjoint check: <R f, c>_{M_c} == <f, P c>_{M_f}.
        rng = np.random.default_rng(7)
        uf = rng.normal(size=self.topo_fine.cell_count)
        uc = rng.normal(size=self.topo_mid.cell_count)
        lhs = float(np.dot(self.topo_mid.areas * tr_01.restrict(uf), uc))
        rhs = float(np.dot(self.topo_fine.areas * uf, tr_01.prolong(uc)))
        self.assertAlmostEqual(lhs, rhs, places=12)

        mg = build_amr_multigrid(
            self.topo_fine,
            [self.topo_mid, self.topo_l2],
            transfers=[tr_01, tr_12],
            units="unit-sphere",
            galerkin=True,
        )
        self.assertIsInstance(mg, ConservativeMultigrid)

        th = _sph_angle(self.topo_fine.sites, self.center[None, :])
        b = 1.0 + np.exp(-0.5 * (th / 0.14) ** 2)
        u_host, info_host = mg.solve(b, alpha=1.0, beta=0.05, tol=1e-10, max_cycles=30)
        self.assertLessEqual(info_host["relative_residual"], 1e-10)
        self.assertLessEqual(info_host["cycles"], 15)
        # Exact implicit mass conservation: sum A_i u_i == sum A_i b_i.
        m_in = float(np.dot(self.topo_fine.areas, b))
        m_out = float(np.dot(self.topo_fine.areas, u_host))
        self.assertLess(abs(m_out - m_in) / abs(m_in), 1e-12)

        if HAS_TORCH:
            gpu_mg = TorchConservativeMultigrid(mg, device=self.device, dtype=torch.float64)
            u_gpu, info_gpu = gpu_mg.solve(
                torch.as_tensor(b, device=self.device, dtype=torch.float64),
                alpha=1.0,
                beta=0.05,
                tol=1e-10,
                max_cycles=30,
            )
            self.assertEqual(info_gpu["cycles"], info_host["cycles"])
            self.assertLessEqual(info_gpu["relative_residual"], 1e-10)
            np.testing.assert_allclose(u_gpu.cpu().numpy(), u_host, atol=1e-10, rtol=1e-10)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_cuda_amr_operator_conservation_energy_lts_autograd_and_cuda_graph(self):
        dev = self.device
        torch.manual_seed(0)
        for dt_type, mass_tol, energy_tol in ((torch.float64, 1e-13, 1e-12), (torch.float32, 1e-5, 1e-5)):
            op = TorchAmrFiniteVolumeOperator(
                self.topo_fine,
                units="physical",
                device=dev,
                dtype=dt_type,
            )
            self.assertIsInstance(op, torch.nn.Module)
            u0 = torch.randn(4, self.topo_fine.cell_count, 3, device=dev, dtype=dt_type) + 2.0
            areas = op.areas[None, :, None]

            # 1. Constant kernel L 1 == 0.
            ones = torch.ones(1, self.topo_fine.cell_count, 1, device=dev, dtype=dt_type)
            self.assertLess(float(op.laplacian(ones).abs().max().item()), 1e-11 if dt_type == torch.float64 else 1e-5)

            # 2. Zero integral of Laplacian & negative semi-definite Dirichlet energy.
            lap = op.laplacian(u0)
            integral = (areas * lap).sum(dim=1)
            scale = (areas * lap.abs()).sum(dim=1).clamp_min(1e-30)
            self.assertLess(float((integral.abs() / scale).max().item()), mass_tol)
            energy = (areas * u0 * lap).sum(dim=1)
            self.assertLessEqual(float(energy.max().item()), energy_tol)

            # 3. Explicit CFL diffusion step mass conservation.
            u1 = op.diffuse(u0, 0.5 * op.max_stable_step)
            m0 = (areas * u0).sum(dim=1)
            m1 = (areas * u1).sum(dim=1)
            self.assertLess(float(((m1 - m0).abs() / m0.abs()).max().item()), mass_tol)

            # 4. Conservative LTS step mass conservation (multi-tier sub-cycling!).
            u_lts = op.lts_step(u0, 4.0 * op.max_stable_step, cfl_safety=0.7)
            m_lts = (areas * u_lts).sum(dim=1)
            self.assertLess(float(((m_lts - m0).abs() / m0.abs()).max().item()), mass_tol)

        # 4b. FP16 physical-units LTS must remain completely finite (no NaN/Inf from 1/(A*R^2) underflow)!
        op16 = TorchAmrFiniteVolumeOperator(
            self.topo_fine,
            units="physical",
            device=dev,
            dtype=torch.float16,
        )
        u16 = (torch.randn(2, self.topo_fine.cell_count, 2, device=dev, dtype=torch.float32) + 2.0).to(torch.float16)
        u16_lts = op16.lts_step(u16, 4.0 * op16.max_stable_step, cfl_safety=0.7)
        self.assertTrue(torch.isfinite(u16_lts).all(), "FP16 physical-units lts_step produced NaN/Inf")
        areas16 = op16.areas.float()[None, :, None]
        m16_0 = (areas16 * u16.float()).sum(dim=1)
        m16_1 = (areas16 * u16_lts.float()).sum(dim=1)
        self.assertLess(float(((m16_1 - m16_0).abs() / m16_0.abs()).max().item()), 1e-2)

        # Reject bool dt/macro_dt/cfl_safety and wrong dtype/device.
        with self.assertRaises(ValueError):
            op16.diffuse(u16, True)
        with self.assertRaises(ValueError):
            op16.lts_step(u16, True)
        with self.assertRaises(ValueError):
            op16.lts_step(u16, op16.max_stable_step, cfl_safety=True)
        with self.assertRaises(ValueError):
            op16.lts_step(u16.float(), op16.max_stable_step)
        # Huge macro_dt causing inf req must raise ValueError (never OverflowError).
        with self.assertRaises(ValueError):
            op16.lts_step(u16, 1e308)
        # Non-floating dtypes must be rejected.
        for bad_dt in (torch.int64, torch.bool):
            with self.assertRaises(ValueError):
                TorchAmrFiniteVolumeOperator(self.topo_fine, device=dev, dtype=bad_dt)

        # 5. Autograd verification on laplacian, diffuse, and lts_step (FP64 finite-diff check).
        op64 = TorchAmrFiniteVolumeOperator(self.topo_fine, units="unit-sphere", device=dev, dtype=torch.float64)
        x = torch.randn(2, self.topo_fine.cell_count, 2, device=dev, dtype=torch.float64, requires_grad=True)
        w = torch.randn_like(x)
        loss = (op64.lts_step(op64.diffuse(x, 0.4 * op64.max_stable_step), 2.0 * op64.max_stable_step) * w).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        # Directional derivative finite-difference verification.
        d = torch.randn_like(x)
        eps = 1e-6
        with torch.no_grad():
            f_plus = (op64.lts_step(op64.diffuse(x + eps * d, 0.4 * op64.max_stable_step), 2.0 * op64.max_stable_step) * w).sum()
            f_minus = (op64.lts_step(op64.diffuse(x - eps * d, 0.4 * op64.max_stable_step), 2.0 * op64.max_stable_step) * w).sum()
        fd = float(((f_plus - f_minus) / (2.0 * eps)).item())
        ad = float((x.grad * d).sum().item())
        self.assertAlmostEqual(ad, fd, delta=1e-6 * max(abs(ad), 1.0))

        # 6. Live CUDA Graph capture & replay for BOTH diffuse and lts_step!
        if CUDA_AVAILABLE:
            torch.cuda.synchronize()
            op_g = TorchAmrFiniteVolumeOperator(self.topo_fine, units="unit-sphere", device="cuda", dtype=torch.float32)
            static_x = torch.randn(4, self.topo_fine.cell_count, 8, device="cuda", dtype=torch.float32)
            dt_d = 0.5 * op_g.max_stable_step
            dt_l = 3.0 * op_g.max_stable_step
            ref_y = op_g.lts_step(op_g.diffuse(static_x, dt_d), dt_l).clone()
            for _ in range(3):
                _ = op_g.lts_step(op_g.diffuse(static_x, dt_d), dt_l)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_y = op_g.lts_step(op_g.diffuse(static_x, dt_d), dt_l)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(static_y, ref_y, atol=1e-5, rtol=1e-5)


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load_fixture(name: str) -> dict:
    """Load a gzipped `catalan-amr-finite-volume-v1` document exported by the Rust library."""
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as fh:
        return json.load(fh)


class TestAmrRustDocuments(unittest.TestCase):
    """Rust-exported AMR documents (review findings DEC-02, AMR-01, AMR-02)."""

    @classmethod
    def setUpClass(cls):
        cls.doc = _load_fixture("rust_amr_sc_uni2.json.gz")
        cls.topo = AmrFiniteVolumeTopology.from_document(cls.doc)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_amr_operator_deepcopy_pickle_and_torch_save(self):
        op = TorchAmrFiniteVolumeOperator(self.topo, units="unit-sphere", device="cpu", dtype=torch.float64)
        x = torch.randn(2, self.topo.cell_count, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
        dt = 0.5 * op.max_stable_step
        ref = (op.laplacian(x), op.diffuse(x, dt), op.lts_step(x, 4.0 * op.max_stable_step))

        def torch_round_trip(m):
            buf = io.BytesIO()
            torch.save(m, buf)
            buf.seek(0)
            return torch.load(buf, weights_only=False)

        for twin in (copy.deepcopy(op), pickle.loads(pickle.dumps(op)), torch_round_trip(op)):
            self.assertIs(type(twin), type(op))
            got = (twin.laplacian(x), twin.diffuse(x, dt), twin.lts_step(x, 4.0 * op.max_stable_step))
            for g, w in zip(got, ref):
                torch.testing.assert_close(g, w, rtol=0.0, atol=0.0)

    def test_declared_max_stable_step_is_usable_on_host_and_torch(self):
        declared = self.doc["maxStableUnitStep"]
        # Python's own summation order lands one ulp below the Rust value for this document.
        row_sums = np.add.reduceat(self.topo.conductances, self.topo.offsets[:-1])
        self.assertLess(float(np.min(self.topo.areas / row_sums)), declared)
        u = np.random.default_rng(4).normal(size=self.topo.cell_count)
        out = self.topo.diffuse(u, declared)
        self.assertEqual(self.topo.max_stable_unit_step, declared)
        self.assertAlmostEqual(float(np.dot(self.topo.areas, out)), float(np.dot(self.topo.areas, u)), places=12)
        with self.assertRaises(ValueError):
            self.topo.diffuse(u, declared * (1.0 + 1e-12))
        if HAS_TORCH:
            op = TorchAmrFiniteVolumeOperator(self.topo, units="unit-sphere", device="cpu", dtype=torch.float64)
            op.diffuse(torch.as_tensor(u)[None, :, None], declared)

    def test_rust_document_geometry_matches_voronoi_polygons(self):
        AmrFiniteVolumeTopology.from_document(self.doc, strict=True)
        polys = self.topo.voronoi_polygons()
        areas = np.array([_spherical_polygon_area_3d(p) for p in polys])
        perimeters = np.array([float(np.sum(_sph_angle(p, np.roll(p, -1, axis=0)))) for p in polys])
        np.testing.assert_allclose(areas, self.topo.areas, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(
            perimeters, np.add.reduceat(self.topo.dual_lengths, self.topo.offsets[:-1]), rtol=1e-12, atol=0.0
        )

    @staticmethod
    def _with_consistent_step(d: dict) -> None:
        row_sums = np.add.reduceat(np.asarray(d["conductances"]), np.asarray(d["offsets"][:-1]))
        d["maxStableUnitStep"] = float(np.min(np.asarray(d["areas"]) / row_sums))

    def test_strict_validation_rejects_geometry_inconsistent_with_sites(self):
        n = self.topo.cell_count
        tau = self.topo.areas / np.add.reduceat(self.topo.conductances, self.topo.offsets[:-1])
        a, b = (int(k) for k in np.argsort(tau)[-2:])

        def move_area(d):
            delta = 0.4 * d["areas"][a]
            d["areas"][a] -= delta
            d["areas"][b] += delta
            self._with_consistent_step(d)

        def permute_areas(d):
            perm = np.random.default_rng(3).permutation(n)
            d["areas"] = [d["areas"][int(k)] for k in perm]
            self._with_consistent_step(d)

        def scale_one_face(d):
            off, nb = d["offsets"], d["neighbors"]
            k = off[a]
            j = nb[k]
            kk = off[j] + nb[off[j] : off[j + 1]].index(a)
            for q in (k, kk):
                d["dualLengths"][q] *= 3.0
                d["conductances"][q] = d["dualLengths"][q] / d["edgeDistances"][q]
            self._with_consistent_step(d)

        def scale_all_faces(d):
            d["dualLengths"] = [2.0 * x for x in d["dualLengths"]]
            d["conductances"] = [l / r for l, r in zip(d["dualLengths"], d["edgeDistances"])]
            self._with_consistent_step(d)

        cases = {
            "40% of one cell's area moved to another": (move_area, "area"),
            "areas permuted between cells": (permute_areas, "area"),
            "one face's dual length x3 in both directions": (scale_one_face, "dualLengths"),
            "all dual lengths x2": (scale_all_faces, "dualLengths"),
        }
        for label, (fn, pattern) in cases.items():
            with self.subTest(corruption=label):
                doc = copy.deepcopy(self.doc)
                fn(doc)
                with self.assertRaisesRegex(ValueError, pattern):
                    AmrFiniteVolumeTopology.from_document(doc)
                # strict=False keeps the previous checks only (positivity, closure, reciprocity, ...).
                AmrFiniteVolumeTopology.from_document(doc, strict=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
