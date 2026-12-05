"""Protocol invariants; run with python -m unittest discover -s this-directory."""
import importlib
import os
from pathlib import Path
import sys
import unittest
import numpy as np
try:
    from numcodecs import Blosc, get_codec
except ImportError:
    Blosc = None

try:
    a = importlib.import_module("application_data")
except ModuleNotFoundError:
    a = None


class ApplicationDataTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(a, "application helpers must implement the frozen protocol")

    def test_bilinear_periodic_longitude_and_latitude_clamp(self):
        plan = a.bilinear_plan(np.array([0., 90., 180., 270.]), np.array([30., -30.]),
                               np.array([315., 45., 0.]), np.array([0., 90., -90.]))
        field = np.array([[0., 6.], [12., 18.], [24., 30.], [36., 42.]])
        np.testing.assert_allclose(a.interpolate(field, plan), [21., 6., 6.])

    def test_hidden_labels_cannot_change_features(self):
        plan = a.bilinear_plan(np.array([0., 180.]), np.array([-30., 30.]),
                               np.array([90., 270.]), np.array([0., 0.]))
        observed = np.array([[True, False], [False, True]])
        x = np.array([[1., 9.], [99., 3.]])
        y = np.array([[1., -900.], [-999., 3.]])
        xyz = np.array([[1., 0., 0.], [0., 1., 0.]])
        actual = a.node_features(x, observed, plan, xyz, 0., 1.)
        np.testing.assert_allclose(actual, a.node_features(y, observed, plan, xyz, 0., 1.))
        np.testing.assert_allclose(actual[:, :2], [[2., .5], [2., .5]])

    def test_fully_missing_stencil_has_zero_temperature(self):
        plan = (np.array([[0, 1, 2, 3]]), np.full((1, 4), .25))
        x = a.node_features(np.full((2, 2), 280.), np.zeros((2, 2), bool), plan,
                            np.array([[1., 0., 0.]]), 270., 10.)
        np.testing.assert_array_equal(x, [[0., 0., 1., 0., 0.]])

    def test_mask_exact_half_and_date_reproducibility(self):
        mask = a.physical_mask("2020-01-01", (64, 32))
        self.assertEqual(mask.sum(), 1024)
        np.testing.assert_array_equal(mask, a.physical_mask("2020-01-01", (64, 32)))
        self.assertFalse(np.array_equal(mask, a.physical_mask("2020-01-08", (64, 32))))
        expected = np.zeros(8, bool)
        expected[np.random.Generator(np.random.PCG64(1729)).permutation(8)[:4]] = True
        np.testing.assert_array_equal(a.physical_mask("1970-01-01", (2, 4)).ravel(), expected)

    def test_spatial_buffer_excludes_exactly_three_hops(self):
        # A seven-node path; reserved node zero removes nodes 0..3.
        indices = np.array([[max(0, i-1), min(6, i+1)] for i in range(7)])
        np.testing.assert_array_equal(a.buffered_training_mask(indices, np.full(7, 2),
                                      np.array([10., 200., 210., 220., 230., 240., 250.]),
                                      hops=3, center_first=False), [False]*4 + [True]*3)

    def test_region_half_open_boundaries(self):
        train, val, test = a.regions(np.array([-1., 0., 59.9, 60., 120., 179.9, 180., 360.]))
        np.testing.assert_array_equal(test, [False, True, True, False, False, False, False, True])
        np.testing.assert_array_equal(val, [False, False, False, False, True, True, False, False])
        self.assertTrue(np.all(train | val | test))
        self.assertFalse(np.any(train & (val | test)))

    def test_normalization_ignores_hidden_and_held_out_labels(self):
        x = np.array([[[2., 100.], [4., 200.], [999., 999.]]])
        mask = np.array([[[True, False], [True, False], [True, True]]])
        mean, std, count = a.normalization(x, mask, np.array([200., 250., 20.]))
        self.assertEqual((mean, std, count), (3., 1., 2))

    @unittest.skipIf(Blosc is None, "codec dependency belongs to host preparation environment")
    def test_codec_respects_metadata_order_and_rejects_truncation(self):
        data = np.array([[1., 2.], [3., 4.]], dtype="<f4")
        meta = dict(zarr_format=2, chunks=[2, 2], dtype="<f4", order="F", filters=None,
                    compressor=Blosc(cname="lz4", clevel=5, shuffle=1).get_config())
        payload = get_codec(meta["compressor"]).encode(data.tobytes(order="F"))
        np.testing.assert_array_equal(a.decode_chunk(payload, meta), data)
        with self.assertRaises(ValueError):
            a.decode_chunk(Blosc().encode(b"bad"), meta)

    @unittest.skipIf(importlib.util.find_spec("scipy") is None, "spatial dependency belongs to host preparation environment")
    def test_evaluation_exact_coincidence_and_inverse_squared_chord(self):
        nodes = np.array([[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.]])
        plan = a.evaluation_plan(nodes, nodes[:1])
        np.testing.assert_allclose(a.interpolate(np.array([7., 999., -999.]), plan), [7.])
        query = np.array([[0., -1., 0.]])
        plan = a.evaluation_plan(nodes, query)
        # Chord distances sqrt(2),2,sqrt(2) give normalized weights .4,.2,.4.
        np.testing.assert_allclose(a.interpolate(np.array([0., 10., 0.]), plan), [2.])

    def test_score_uses_only_hidden_region_and_cosine_weights(self):
        score = a.weighted_rmse(np.array([[1., 3., 100.]]), np.zeros((1, 3)),
                                np.array([[True, True, False]]), np.array([1., .5, 1.]))
        self.assertAlmostEqual(score, np.sqrt(11./3.))

    def test_weekly_schedule_restarts_each_year_and_is_midnight(self):
        dates = a.weekly_dates()
        self.assertEqual(len(dates), 265)
        self.assertEqual(str(dates[0]), "2016-01-01")
        self.assertEqual(str(dates[53]), "2017-01-01")
        self.assertEqual(str(dates[-1]), "2020-12-30")

    def test_epoch_selection_preserves_earliest_minimum_and_rejects_nonfinite(self):
        self.assertEqual(a.selected_epoch([4., 2., 2., 3.]), 1)
        with self.assertRaises(ValueError):
            a.selected_epoch([4., float("nan")])

    def test_batched_source_reconstruction_keeps_frames_and_node_order(self):
        nodes = np.array([[1., 3., 5.], [10., 30., 50.]])
        indices = np.array([[2, 0, 1], [0, 1, 2]])
        weights = np.array([[1., 0., 0.], [.25, .5, .25]])
        np.testing.assert_array_equal(a.reconstruct_source(nodes, indices, weights), [[5., 3.], [50., 30.]])

    def test_physical_receptive_fields_count_graph_ball_and_geodesic_radius(self):
        angle = np.arange(7)*np.pi/12
        centers = np.column_stack([np.cos(angle), np.sin(angle), np.zeros(7)])
        indices = np.array([[max(0, i-1), min(6, i+1)] for i in range(7)])
        counts, radii = a.receptive_fields(indices, np.full(7, 2), centers, hops=3, center_first=False)
        np.testing.assert_array_equal(counts, [4, 5, 6, 7, 6, 5, 4])
        np.testing.assert_allclose(radii, np.pi/4, atol=1e-14)


@unittest.skipUnless(os.environ.get("PAPER_STUDY_GPU_TESTS") == "1", "explicit CUDA regression")
class ChainedGradientTests(unittest.TestCase):
    def test_between_fit_cache_release_preserves_live_parameters_and_prediction(self):
        trainer = importlib.import_module("train_application")
        self.assertTrue(hasattr(trainer, "release_unused_device_cache"),
                        "independent fits must release unused allocator buffers")
        from tinygrad import Tensor, Device
        x = Tensor(np.arange(32, dtype=np.float32).reshape(8, 4), device="CUDA").realize()
        parameter = Tensor(np.arange(4, dtype=np.float32), device="CUDA").realize()
        before = parameter.numpy().copy()
        prediction = (x*parameter).numpy()
        temporary = Tensor(np.ones(1024*1024, dtype=np.float32), device="CUDA").realize()
        del temporary
        trainer.release_unused_device_cache(Device["CUDA"])
        self.assertTrue(all(not buffers for buffers in Device["CUDA"].allocator.cache.values()))
        np.testing.assert_array_equal(parameter.numpy(), before)
        np.testing.assert_array_equal((x*parameter).numpy(), prediction)

    def test_backward_before_scalar_read_updates_all_chained_parameters(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"gpu"))
        from tinygrad import Tensor
        from tinygrad.helpers import Context
        from tinygrad.nn.optim import SGD
        from catalan_dggs_gpu import Stencil, HexConv
        stencil = Stencil.from_document(dict(schema="catalan-hex-stencil-v1",
            layout="center-plus-native-neighbor-slots-v1", configuration="0"*64, level=0,
            inputRanks=[str(i) for i in range(6)], outputRanks=[str(i) for i in range(6)],
            indices=[[i]+[j for j in range(6) if j != i]+[0] for i in range(6)], degrees=[5]*6))
        layers = [HexConv(stencil, c, d, seed=11+i) for i, (c, d) in enumerate(zip((5,12,12),(12,12,1)))]
        params = [p for layer in layers for p in layer.parameters()]
        before = [p.numpy().copy() for p in params]
        optimizer = SGD(params, lr=.03)
        x = Tensor(np.random.default_rng(1729).normal(size=(1,6,5)).astype(np.float32), device="CUDA").realize()
        with Context(TRAINING=1):
            loss = layers[2](layers[1](layers[0](x).relu()).relu()).square().mean()
            value = a.backward_loss_value(loss)
            self.assertTrue(np.isfinite(value))
            for param in params:
                self.assertIsNotNone(param.grad)
                self.assertTrue(np.isfinite(param.grad.numpy()).all())
            optimizer.step()
        for old, param in zip(before, params):
            self.assertFalse(np.array_equal(old, param.numpy()))


if __name__ == "__main__":
    unittest.main()
