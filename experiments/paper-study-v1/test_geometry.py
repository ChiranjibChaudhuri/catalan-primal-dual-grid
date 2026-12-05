"""Tests exercise geometry on hand-checkable spherical fixtures and real H3."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

SPEC = importlib.util.spec_from_file_location("geometry", Path(__file__).with_name("geometry.py"))
geometry = importlib.util.module_from_spec(SPEC) if SPEC and SPEC.loader and Path(SPEC.origin).exists() else None
if geometry is not None:
    SPEC.loader.exec_module(geometry)


class GeometryTests(unittest.TestCase):
    def test_direct_integer_barycentric_grid_merges_shared_octahedron_edges(self):
        self.assertTrue(hasattr(geometry, "direct_class_i_sites"), "direct class-I enumeration is missing")
        vertices = np.concatenate((np.eye(3),-np.eye(3)))
        faces = [[i,j,k] for i in (0,3) for j in (1,4) for k in (2,5)]
        points = geometry.direct_class_i_sites(vertices, faces, 2)
        self.assertEqual(points.shape,(18,3))
        np.testing.assert_allclose(np.linalg.norm(points,axis=1),1,atol=1e-15)
        self.assertLess(np.linalg.norm(points-np.asarray([1,1,0])/np.sqrt(2),axis=1).min(),1e-15)
        self.assertEqual(len(np.unique(points,axis=0)),18)

    def test_base_map_constants_match_orthogonal_octahedron_face(self):
        result = geometry.base_constants(np.eye(3),[[0,1,2]])
        self.assertAlmostEqual(result["c"],np.sqrt(2/3),places=14)
        self.assertAlmostEqual(result["C"],np.sqrt(6),places=14)

    def test_octahedral_voronoi_has_equal_areas_and_known_covering_radius(self):
        self.assertIsNotNone(geometry, "the geometry analysis helper is missing")
        sites = np.concatenate((np.eye(3), -np.eye(3)))
        result = geometry.site_geometry(sites)
        np.testing.assert_allclose(result["areas"], 2*np.pi/3, atol=2e-14)
        self.assertAlmostEqual(result["minimum_nearest_separation_radians"], np.pi/2, places=13)
        self.assertAlmostEqual(result["covering_radius_radians"], np.arccos(1/np.sqrt(3)), places=13)

    def test_h3_resolution_one_export_has_exact_population_and_padding(self):
        self.assertIsNotNone(geometry, "the geometry analysis helper is missing")
        raw = geometry.h3_grid(1)
        self.assertEqual(len(raw["centers"]), 842)
        indices, degree = np.asarray(raw["indices"]), np.asarray(raw["degrees"])
        np.testing.assert_array_equal(indices[:,0], np.arange(842))
        self.assertEqual(np.sum(degree == 5), 12)
        np.testing.assert_array_equal(indices[degree == 5,6], np.flatnonzero(degree == 5))
        self.assertAlmostEqual(sum(raw["native_areas"]), 4*np.pi, places=10)

    def test_npz_is_pickle_free_and_keeps_true_site_area_separate(self):
        self.assertIsNotNone(geometry, "the geometry analysis helper is missing")
        raw = geometry.h3_grid(0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"fixture.npz"
            record = geometry.analyze_and_save(raw, path)
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(data["centers"].shape, (122,3))
                self.assertEqual(data["indices"].shape, (122,7))
                self.assertEqual(data["degrees"].dtype, np.dtype("uint8"))
                self.assertEqual(data["cell_ids"].dtype.kind, "U")
                self.assertEqual(json.loads(data["metadata"].item())["area_semantics"], "nearest-generator spherical Voronoi steradians")
                self.assertAlmostEqual(float(data["areas"].sum()), 4*np.pi, places=10)
            self.assertGreater(record["native_true_area_agreement"]["max_absolute_difference_steradians"], 1e-6)


if __name__ == "__main__":
    unittest.main()
