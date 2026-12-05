import copy
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import numpy as np
from tinygrad import Tensor, Device, dtypes
from tinygrad.helpers import Context, GlobalCounters
from tinygrad.nn.optim import SGD
from catalan_dggs_gpu import Stencil, HexConv, HexDepthwiseConv, autotune
from catalan_dggs_gpu.reference import reference_forward
from catalan_dggs_gpu.benchmark import run_case

ROOT = Path(__file__).resolve().parents[2]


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


BINARY = _find_mbd()
LEGACY_HEX = ("--family", "hex", "--aperture", "3", "--base", "icosahedron", "--hex-geometry", "interpolating")


def oracle(s, x, w, bias, mode, depthwise=False):
    x,w = x.astype(np.float64),w.astype(np.float64)
    result = np.zeros((x.shape[0],s.output_count,w.shape[-1]),dtype=np.float64)
    for i,(row,degree) in enumerate(zip(s.indices,s.degrees)):
        degree = int(degree)
        if mode == "isotropic":
            features = [x[:,row[0],:],sum(x[:,j,:] for j in row[1:degree+1])/degree]
        else:
            features = [x[:,j,:] for j in row[:degree+1]]
        for k,feature in enumerate(features):
            result[:,i,:] += feature*w[k] if depthwise else feature@w[k]
    return result if bias is None else result+bias


class ConvolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Device["CUDA"].synchronize()  # fail explicitly if no real CUDA runtime
        cls.document = json.loads(subprocess.check_output([str(BINARY),*LEGACY_HEX,"stencil","1"]))
        cls.stencil = Stencil.from_document(cls.document)

    def layer(self, *, mode="isotropic", depthwise=False, dtype="float32", stencil=None):
        s = stencil or self.stencil
        cls = HexDepthwiseConv if depthwise else HexConv
        return cls(s,3,mode=mode,dtype=dtype) if depthwise else cls(s,3,5,mode=mode,dtype=dtype)

    def test_forward_matches_independent_oracle_for_modes_precisions_and_batches(self):
        for mode in ["isotropic","directional"]:
            for dtype in ["float32","float16"]:
                for depthwise in [False,True]:
                    with self.subTest(mode=mode,dtype=dtype,depthwise=depthwise):
                        layer = self.layer(mode=mode,depthwise=depthwise,dtype=dtype)
                        x = np.random.default_rng(5).normal(size=(2,32,3)).astype(dtype)
                        w,b = layer.weight.numpy(),layer.bias.numpy()
                        expected = oracle(self.stencil,x,w,b,mode,depthwise)
                        for strategy in (["fused"] if depthwise else ["packed","split"]):
                            actual = layer(Tensor(x,device="CUDA"),strategy=strategy)
                            self.assertEqual(actual.dtype,dtypes.float32)
                            np.testing.assert_allclose(actual.numpy(),expected,atol=0.012 if dtype=="float16" else 3e-5,rtol=0.012 if dtype=="float16" else 3e-5)

    def test_numpy_reference_matches_independent_loop_definition_and_row_selection(self):
        x = np.random.default_rng(7).normal(size=(2,32,3)).astype(np.float32)
        for mode in ["isotropic","directional"]:
            for depthwise in [False,True]:
                layer = self.layer(mode=mode,depthwise=depthwise)
                w,b = layer.weight.numpy(),layer.bias.numpy()
                expected = oracle(self.stencil,x,w,b,mode,depthwise)
                actual = reference_forward(self.stencil,x,w,b,mode=mode,depthwise=depthwise,output_rows=[0,12,31])
                np.testing.assert_allclose(actual,expected[:,[0,12,31]],atol=1e-12,rtol=1e-12)

    def test_isotropic_constants_and_neighbor_permutations_treat_pentagons_consistently(self):
        layer = self.layer()
        layer.weight = Tensor(np.ones((2,3,5),dtype=np.float32),device="CUDA").realize()
        layer.bias = Tensor.zeros(5,device="CUDA").realize()
        x = np.ones((2,32,3),dtype=np.float32)
        np.testing.assert_allclose(layer(Tensor(x,device="CUDA")).numpy(),6,atol=1e-6)
        document = copy.deepcopy(self.document)
        for row,degree in zip(document["indices"],document["degrees"]):
            row[1:degree+1] = list(reversed(row[1:degree+1]))
        permuted = self.layer(stencil=Stencil.from_document(document))
        permuted.weight,permuted.bias = layer.weight,layer.bias
        random = np.random.default_rng(17).normal(size=(2,32,3)).astype(np.float32)
        np.testing.assert_allclose(layer(Tensor(random,device="CUDA")).numpy(),permuted(Tensor(random,device="CUDA")).numpy(),atol=3e-6)

    def test_directional_mode_has_explicit_local_slot_semantics(self):
        document = copy.deepcopy(self.document)
        degree = document["degrees"][0]
        document["indices"][0][1:degree+1] = list(reversed(document["indices"][0][1:degree+1]))
        first = self.layer(mode="directional")
        second = self.layer(mode="directional",stencil=Stencil.from_document(document))
        second.weight,second.bias = first.weight,first.bias
        x = np.random.default_rng(3).normal(size=(1,32,3)).astype(np.float32)
        self.assertGreater(np.max(np.abs(first(Tensor(x,device="CUDA")).numpy()[:,0]-second(Tensor(x,device="CUDA")).numpy()[:,0])),1e-4)

    def test_pentagon_padding_does_not_leak_unused_nan(self):
        # One patch row: five valid neighbors and an unused input containing NaN.
        document = dict(schema="catalan-hex-stencil-v1",layout="center-plus-native-neighbor-slots-v1",configuration="0"*64,
                        level=0,inputRanks=[str(i) for i in range(7)],outputRanks=["0"],indices=[[0,1,2,3,4,5,6]],degrees=[5])
        stencil = Stencil.from_document(document)
        x = np.ones((1,7,3),dtype=np.float32); x[:,6,:]=np.nan
        for mode in ["isotropic","directional"]:
            for depthwise in [False,True]:
                layer = self.layer(mode=mode,depthwise=depthwise,stencil=stencil)
                self.assertTrue(np.isfinite(layer(Tensor(x,device="CUDA")).numpy()).all())

    def test_patch_outputs_match_corresponding_whole_level_outputs(self):
        ranks = [0,21]
        ids = [json.loads(subprocess.check_output([str(BINARY),*LEGACY_HEX,"numeric-id",str(12+r)]))["zoneId"] for r in ranks]
        patch = Stencil.from_native(BINARY,1,grid_args=LEGACY_HEX,zones=ids)
        x = np.random.default_rng(13).normal(size=(2,32,3)).astype(np.float32)
        for mode in ["isotropic","directional"]:
            full_layer = self.layer(mode=mode)
            patch_layer = self.layer(mode=mode,stencil=patch)
            patch_layer.weight,patch_layer.bias = full_layer.weight,full_layer.bias
            expected = full_layer(Tensor(x,device="CUDA")).numpy()[:,ranks,:]
            actual = patch_layer(Tensor(x[:,list(patch.input_ranks),:],device="CUDA")).numpy()
            np.testing.assert_allclose(actual,expected,atol=3e-5,rtol=3e-5)

    def test_input_weight_and_bias_gradients_match_independent_scatter_oracle(self):
        s = Stencil.from_native(BINARY,0,grid_args=LEGACY_HEX)
        rng = np.random.default_rng(29)
        for mode in ["isotropic","directional"]:
            for depthwise in [False,True]:
                with self.subTest(mode=mode,depthwise=depthwise):
                    layer = self.layer(mode=mode,depthwise=depthwise,stencil=s)
                    x = rng.normal(size=(2,12,3)).astype(np.float32)
                    w = layer.weight.numpy().astype(np.float64)
                    g = rng.normal(size=(2,12,w.shape[-1])).astype(np.float32)
                    tx = Tensor(x,device="CUDA").realize()
                    out = layer(tx)
                    gradients = out.gradient(tx,layer.weight,layer.bias,gradient=Tensor(g,device="CUDA"))
                    dx,dw = np.zeros_like(x,dtype=np.float64),np.zeros_like(w)
                    for i,(row,degree) in enumerate(zip(s.indices,s.degrees)):
                        degree = int(degree)
                        for k,j in enumerate(row[:degree+1]):
                            slot = 0 if k==0 else (1 if mode=="isotropic" else k)
                            scale = 1/degree if mode=="isotropic" and k else 1
                            if depthwise:
                                dx[:,j,:] += g[:,i,:]*w[slot]*scale
                                dw[slot] += (x[:,j,:]*g[:,i,:]*scale).sum(axis=0)
                            else:
                                dx[:,j,:] += (g[:,i,:]@w[slot].T)*scale
                                dw[slot] += x[:,j,:].T@g[:,i,:]*scale
                    for actual,expected in zip(gradients,[dx,dw,g.sum(axis=(0,1))]):
                        np.testing.assert_allclose(actual.numpy(),expected,atol=5e-5,rtol=5e-5)

    def test_training_step_reduces_loss_using_normal_tinygrad_optimizer(self):
        layer = self.layer()
        x = Tensor(np.random.default_rng(31).normal(size=(1,32,3)).astype(np.float32),device="CUDA").realize()
        optimizer = SGD(layer.parameters(),lr=0.02)
        with Context(TRAINING=1):
            before = layer(x).square().mean().item()
            optimizer.zero_grad(); layer(x).square().mean().backward(); optimizer.step()
            after = layer(x).square().mean().item()
        self.assertLess(after,before)
        self.assertTrue(all(p.is_param for p in layer.parameters()))

    def test_patch_adjoint_preserves_unused_input_zeros_and_mixed_precision_gradients(self):
        document=copy.deepcopy(self.document)
        document["indices"]=document["indices"][:1]
        document["degrees"]=document["degrees"][:1]
        document["outputRanks"]=["0"]
        # This synthetic sparse-adjoint fixture deliberately keeps unused
        # inputs. Its old whole-grid certificate must not survive cropping.
        with self.assertRaises(ValueError):Stencil.from_document(document)
        document.pop("support")
        s=Stencil.from_document(document)  # includes unused inputs deliberately
        rng=np.random.default_rng(43)
        for mode in ["isotropic","directional"]:
            for dtype in ["float32","float16"]:
                for depthwise in [False,True]:
                    layer=self.layer(mode=mode,dtype=dtype,depthwise=depthwise,stencil=s)
                    x=rng.normal(size=(1,32,3)).astype(dtype)
                    w=layer.weight.numpy().astype(np.float64)
                    g=rng.normal(size=(1,1,w.shape[-1])).astype(np.float32)
                    tx=Tensor(x,device="CUDA").realize()
                    grads=layer(tx).gradient(tx,layer.weight,layer.bias,gradient=Tensor(g,device="CUDA"))
                    dx,dw=np.zeros_like(x,dtype=np.float64),np.zeros_like(w)
                    degree=int(s.degrees[0])
                    for k,j in enumerate(s.indices[0,:degree+1]):
                        slot=0 if k==0 else (1 if mode=="isotropic" else k)
                        scale=1/degree if mode=="isotropic" and k else 1
                        if depthwise:
                            dx[:,j,:]+=g[:,0,:]*w[slot]*scale
                            dw[slot]+=(x[:,j,:]*g[:,0,:]*scale).sum(axis=0)
                        else:
                            dx[:,j,:]+=(g[:,0,:]@w[slot].T)*scale
                            dw[slot]+=x[:,j,:].T@g[:,0,:]*scale
                    tolerance=0.015 if dtype=="float16" else 5e-5
                    for actual,expected in zip(grads,[dx,dw,g.sum(axis=(0,1))]):
                        np.testing.assert_allclose(actual.numpy(),expected,atol=tolerance,rtol=tolerance)
                    unused=np.flatnonzero(~s.reverse_mask.any(axis=1))
                    np.testing.assert_array_equal(grads[0].numpy()[:,unused,:],0)

    def test_jit_replay_uses_changed_inputs_and_fixed_shape_contract(self):
        layer = self.layer(mode="directional")
        runner = layer.compiled()
        rng = np.random.default_rng(37)
        for i in range(5):
            x = (rng.normal(size=(2,32,3))+i).astype(np.float32)
            expected = oracle(self.stencil,x,layer.weight.numpy(),layer.bias.numpy(),"directional")
            np.testing.assert_allclose(runner(Tensor(x,device="CUDA").realize()).numpy(),expected,atol=5e-5,rtol=5e-5)
        with self.assertRaises(ValueError):
            runner(Tensor.zeros(1,32,3,device="CUDA"))

    def test_autotune_selects_measured_correct_strategy(self):
        layer = self.layer()
        x = Tensor(np.random.default_rng(41).normal(size=(1,32,3)).astype(np.float32),device="CUDA").realize()
        runner = autotune(layer,x,iterations=3)
        self.assertIn(runner.strategy,["packed","split"])
        self.assertEqual(set(runner.tuning["median_ms"]),{"packed","split"})
        self.assertTrue(all(t>0 for t in runner.tuning["median_ms"].values()))
        np.testing.assert_allclose(runner(x).numpy(),layer(x).numpy(),atol=3e-5,rtol=3e-5)
        with self.assertRaises(ValueError):
            autotune(layer,x,iterations=0)

    def test_benchmark_validates_timed_replays_rather_than_fresh_runners(self):
        original=HexConv.compiled

        class CorruptedReplay:
            # Simulate a replay/compiler fault using real CUDA outputs. A new
            # runner's first call is correct; only warmed execution is wrong.
            def __init__(self, base):
                self.base,self.strategy,self.calls=base,base.strategy,0
                self.tuning=None
            def __call__(self, x):
                self.calls+=1
                value=self.base(x)
                return (value+10).realize() if self.calls>3 else value

        def corrupted(layer,strategy=None):
            return CorruptedReplay(original(layer,strategy))

        with patch.object(HexConv,"compiled",corrupted):
            with self.assertRaises(AssertionError):
                run_case(BINARY,level=0,channels=3,out_channels=5,iterations=1)

    def test_feature_adjoint_lowering_avoids_quadratic_reduction(self):
        s=Stencil.from_native(BINARY,5,grid_args=["--family","hex","--aperture","3","--base","paper","--refinements","0","--hex-geometry","interpolating"])
        layer=HexConv(s,3,5)
        x=Tensor(np.random.default_rng(101).normal(size=(1,s.input_count,3)).astype(np.float32),device="CUDA").realize()
        gradient=layer(x).sum().gradient(x)[0]
        GlobalCounters.reset()
        with Context(BEAM=0):
            gradient.realize()
            Device["CUDA"].synchronize()
        # A generous linear-work budget on pinned tinygrad's compiled operation
        # estimate, rather than a flaky wall-time assertion.
        self.assertLess(GlobalCounters.global_ops,s.input_count*3*400)

    def test_invalid_shapes_types_devices_modes_and_channels_are_rejected(self):
        layer = self.layer()
        for tensor in [Tensor.zeros(32,3,device="CUDA"),Tensor.zeros(1,31,3,device="CUDA"),Tensor.zeros(1,32,4,device="CUDA"),
                       Tensor.zeros(1,32,3,device="CUDA",dtype=dtypes.int32),Tensor.zeros(1,32,3,device="CPU")]:
            with self.assertRaises((ValueError,TypeError)):
                layer(tensor)
        for kwargs in [dict(mode="global-compass"),dict(dtype="float64")]:
            with self.assertRaises((ValueError,TypeError)):
                HexConv(self.stencil,3,5,**kwargs)
        with self.assertRaises(ValueError):
            HexConv(self.stencil,0,5)
        with self.assertRaises(ValueError):
            layer(Tensor.zeros(1,32,3,device="CUDA"),strategy="unknown")


if __name__ == "__main__":
    unittest.main()
