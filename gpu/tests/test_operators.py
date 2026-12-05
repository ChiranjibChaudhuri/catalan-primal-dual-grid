import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from tinygrad import Tensor, Device, dtypes
from tinygrad.helpers import Context, GlobalCounters
from catalan_dggs_gpu import SparseTopology, Stencil, TopologyReduce, CrossLevelConv, HexGraphOperator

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


def oracle(topology, x, reduction, upstream=None):
    result = np.zeros((x.shape[0],topology.output_count,x.shape[-1]),dtype=np.float64)
    dx = np.zeros(x.shape,dtype=np.float64)
    for i,(start,end) in enumerate(zip(topology.offsets,topology.offsets[1:])):
        row = topology.csr_indices[start:end]
        values = x[:,row,:].astype(np.float64)
        if reduction == "mean":
            result[:,i,:] = values.sum(axis=1)/len(row)
        elif reduction == "sum":
            result[:,i,:] = values.sum(axis=1)
        else:
            result[:,i,:] = values.max(axis=1)
        if upstream is not None:
            for k,j in enumerate(row):
                factor = 1/len(row) if reduction=="mean" else 1
                if reduction=="max":
                    ties = values == result[:,i:i+1,:]
                    factor = ties[:,k,:]/ties.sum(axis=1)
                dx[:,j,:] += upstream[:,i,:]*factor
    return result,dx


class OperatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Device["CUDA"].synchronize()
        cls.parents = SparseTopology.from_native(BINARY,1,relation="parents",grid_args=LEGACY_HEX)
        cls.children = SparseTopology.from_native(BINARY,0,relation="children",grid_args=LEGACY_HEX)
        cls.stencil = Stencil.from_native(BINARY,1,grid_args=LEGACY_HEX)

    def test_reductions_forward_and_backward_for_directions_precisions_and_batches(self):
        for topology in [self.parents,self.children]:
            for dtype in ["float32","float16"]:
                for reduction in ["mean","sum","max"]:
                    with self.subTest(relation=topology.relation,dtype=dtype,reduction=reduction):
                        rng = np.random.default_rng(41)
                        x = rng.normal(size=(2,topology.input_count,3)).astype(dtype)
                        g = rng.normal(size=(2,topology.output_count,3)).astype(np.float32)
                        expected,dx = oracle(topology,x,reduction,g)
                        layer = TopologyReduce(topology,3,reduction=reduction,dtype=dtype)
                        tx = Tensor(x,device="CUDA")
                        actual = layer(tx)
                        self.assertEqual(actual.dtype,dtypes.float32)
                        np.testing.assert_allclose(actual.numpy(),expected,atol=2e-5,rtol=2e-5)
                        gradient = (actual*Tensor(g,device="CUDA")).sum().gradient(tx)[0].numpy()
                        np.testing.assert_allclose(gradient,dx,atol=0.004 if dtype=="float16" else 3e-5,rtol=0.004 if dtype=="float16" else 3e-5)

    def test_all_apertures_grouped_powers_and_triangle_forward(self):
        for args in [("--family","triangle","--base","icosahedron")]+[("--family","hex","--aperture",str(a),"--base","icosahedron","--hex-geometry","interpolating") for a in [3,4,7,13,9,16,49,169]]:
            for level,relation in [(1,"parents"),(0,"children")]:
                s = SparseTopology.from_native(BINARY,level,relation=relation,grid_args=args)
                x = np.random.default_rng(9).normal(size=(1,s.input_count,2)).astype(np.float32)
                expected,_ = oracle(s,x,"mean")
                np.testing.assert_allclose(TopologyReduce(s,2)(Tensor(x,device="CUDA")).numpy(),expected,atol=3e-6,rtol=3e-6)

    def test_cross_level_convolution_forward_parameter_and_input_gradients(self):
        for topology in [self.parents,self.children]:
            for dtype in ["float32","float16"]:
                for reduction in ["mean","sum"]:
                    with self.subTest(relation=topology.relation,dtype=dtype,reduction=reduction):
                        rng = np.random.default_rng(77)
                        x = rng.normal(size=(2,topology.input_count,3)).astype(dtype)
                        g = rng.normal(size=(2,topology.output_count,4)).astype(np.float32)
                        layer = CrossLevelConv(topology,3,4,reduction=reduction,dtype=dtype)
                        w,b = layer.weight.numpy(),layer.bias.numpy()
                        agg,_ = oracle(topology,x,reduction)
                        rounded = agg.astype(dtype).astype(np.float64)
                        expected = rounded@w.astype(np.float64)+b
                        tx = Tensor(x,device="CUDA")
                        actual = layer(tx)
                        gradients = (actual*Tensor(g,device="CUDA")).sum().gradient(tx,layer.weight,layer.bias)
                        # Build the derivative before materializing forward:
                        # tinygrad 0.14 can prune a realized GEMM's inputs.
                        forward_tol = 0.004 if dtype=="float16" else 4e-5
                        np.testing.assert_allclose(actual.numpy(),expected,atol=forward_tol,rtol=forward_tol)
                        _,dx = oracle(topology,x,reduction,g.astype(np.float64)@w.astype(np.float64).T)
                        dw = np.einsum("bni,bno->io",rounded,g.astype(np.float64))
                        db = g.astype(np.float64).sum(axis=(0,1))
                        tol = 0.025 if dtype=="float16" else 7e-5
                        for tensor,expected_grad in zip(gradients,[dx,dw,db]):
                            np.testing.assert_allclose(tensor.numpy(),expected_grad,atol=tol,rtol=tol)

    def test_constants_and_max_ties(self):
        for s in [self.parents,self.children]:
            x = np.ones((1,s.input_count,2),dtype=np.float32)
            for reduction in ["mean","max"]:
                layer = TopologyReduce(s,2,reduction=reduction)
                tx = Tensor(x,device="CUDA")
                y = layer(tx)
                np.testing.assert_array_equal(y.numpy(),1)
                _,dx = oracle(s,x,reduction,np.ones(y.shape))
                np.testing.assert_allclose(y.sum().gradient(tx)[0].numpy(),dx,atol=1e-6)

    def test_padding_masks_unused_nonfinite_input_and_zero_adjoint(self):
        doc = dict(schema="catalan-hierarchy-stencil-v1",layout="csr-input-rows-v1",configuration="0"*64,
            relation="parents",inputLevel=0,outputLevel=1,inputRanks=["0","1","2","3"],
            outputRanks=["10","11"],offsets=[0,1,3],indices=[1,1,2])
        s = SparseTopology.from_document(doc)
        x = np.array([[[np.nan],[2],[4],[np.inf]]],dtype=np.float32)
        for reduction,expected in [("mean",[2,3]),("sum",[2,6]),("max",[2,4])]:
            layer = TopologyReduce(s,1,reduction=reduction)
            tx = Tensor(x,device="CUDA")
            y = layer(tx)
            np.testing.assert_allclose(y.numpy().reshape(-1),expected)
            dx = y.sum().gradient(tx)[0].numpy()
            np.testing.assert_array_equal(dx[:,[0,3],:],0)
            self.assertTrue(np.isfinite(dx).all())

    def test_graph_operators_constants_extrema_and_independent_gradients(self):
        s = self.stencil
        x = np.random.default_rng(3).normal(size=(2,s.input_count,3)).astype(np.float32)
        topology = SparseTopology.from_stencil(s)
        mean,_ = oracle(topology,x,"mean")
        center_indices = s.indices[:,0]
        center = x[:,center_indices,:]
        upstream = np.random.default_rng(4).normal(size=mean.shape).astype(np.float32)
        for operation in ["mean","sum","max","laplacian","diffusion"]:
            layer = HexGraphOperator(s,3,operation=operation,tau=0.3)
            tx = Tensor(x,device="CUDA")
            y = layer(tx)
            if operation in ("mean","sum","max"):
                expected,dx = oracle(topology,x,operation,upstream)
            else:
                expected = mean-center if operation=="laplacian" else 0.7*center+0.3*mean
                _,dx = oracle(topology,x,"mean",upstream*(1 if operation=="laplacian" else 0.3))
                for i,j in enumerate(center_indices): dx[:,j,:] += upstream[:,i,:]*(-1 if operation=="laplacian" else 0.7)
            np.testing.assert_allclose(y.numpy(),expected,atol=2e-6,rtol=2e-6)
            np.testing.assert_allclose((y*Tensor(upstream,device="CUDA")).sum().gradient(tx)[0].numpy(),dx,atol=4e-6,rtol=4e-6)
            if operation=="diffusion":
                self.assertGreaterEqual(float(y.min().item()),float(x.min())-1e-6)
                self.assertLessEqual(float(y.max().item()),float(x.max())+1e-6)
            constant = layer(Tensor.ones(1,s.input_count,3,device="CUDA")).numpy()
            if operation=="laplacian": np.testing.assert_allclose(constant,0,atol=1e-7)
            elif operation!="sum": np.testing.assert_allclose(constant,1,atol=1e-7)

    def test_patch_outputs_and_input_gradients_agree_with_global_restriction(self):
        import subprocess
        ids = json.loads(subprocess.check_output([str(BINARY),*LEGACY_HEX,"list","1"]))
        # CLI list is a plain ID array.
        patch = SparseTopology.from_native(BINARY,1,relation="parents",grid_args=LEGACY_HEX,zones=[ids[0],ids[-1]])
        x = np.random.default_rng(4).normal(size=(1,self.parents.input_count,2)).astype(np.float32)
        full = TopologyReduce(self.parents,2)(Tensor(x,device="CUDA")).numpy()
        rows = list(patch.output_ranks)
        px = x[:,list(patch.input_ranks),:]
        np.testing.assert_allclose(TopologyReduce(patch,2)(Tensor(px,device="CUDA")).numpy(),full[:,rows,:],atol=1e-6)
        upstream = np.random.default_rng(11).normal(size=(1,patch.output_count,2)).astype(np.float32)
        global_upstream = np.zeros((1,self.parents.output_count,2),dtype=np.float32)
        global_upstream[:,rows,:] = upstream
        _,expected_dx = oracle(self.parents,x,"mean",global_upstream)
        tx = Tensor(px,device="CUDA")
        dx = TopologyReduce(patch,2)(tx).gradient(tx,gradient=Tensor(upstream,device="CUDA"))[0].numpy()
        np.testing.assert_allclose(dx,expected_dx[:,list(patch.input_ranks),:],atol=1e-6)
        graph_patch = Stencil.from_native(BINARY,1,grid_args=LEGACY_HEX,zones=[ids[0],ids[-1]])
        gx = np.random.default_rng(5).normal(size=(1,self.stencil.input_count,2)).astype(np.float32)
        global_y = HexGraphOperator(self.stencil,2)(Tensor(gx,device="CUDA")).numpy()
        local_y = HexGraphOperator(graph_patch,2)(Tensor(gx[:,list(graph_patch.input_ranks),:],device="CUDA")).numpy()
        np.testing.assert_allclose(local_y,global_y[:,list(graph_patch.output_ranks),:],atol=1e-6)

    def test_shared_hierarchy_adjoint_lowering_has_linear_work_budget(self):
        s=SparseTopology.from_native(BINARY,4,relation="children",
            grid_args=("--family","hex","--aperture","3","--base","paper","--refinements","0","--hex-geometry","interpolating"))
        layer=CrossLevelConv(s,3,5)
        x=Tensor(np.random.default_rng(9).normal(size=(1,s.input_count,3)).astype(np.float32),device="CUDA").realize()
        gradient=layer(x).square().sum().gradient(x)[0]
        GlobalCounters.reset()
        with Context(BEAM=0):
            gradient.realize()
            Device["CUDA"].synchronize()
        self.assertLess(GlobalCounters.global_ops,len(s.csr_indices)*3*500)
        self.assertGreater(float(abs(gradient.numpy()).max()),0)

    def test_jit_replay_changed_inputs_and_parameters_and_contract_rejections(self):
        s = self.children
        layer = CrossLevelConv(s,2,3)
        runner = layer.compiled()
        for value in [1,2,3,4]:
            x = np.full((1,s.input_count,2),value,dtype=np.float32)
            actual = runner(Tensor(x,device="CUDA")).numpy()
            agg,_ = oracle(s,x,"mean")
            np.testing.assert_allclose(actual,agg@layer.weight.numpy()+layer.bias.numpy(),atol=1e-6)
        layer.weight.assign(layer.weight+0.25).realize()
        layer.bias.assign(layer.bias+1).realize()
        np.testing.assert_allclose(runner(Tensor(x,device="CUDA")).numpy(),agg@layer.weight.numpy()+layer.bias.numpy(),atol=2e-6)
        layer.weight = Tensor.zeros(2,3,device="CUDA").realize()
        with self.assertRaises(ValueError): runner(Tensor(x,device="CUDA"))
        with self.assertRaises(ValueError): TopologyReduce(s,0)
        with self.assertRaises(ValueError): TopologyReduce(s,2,reduction="median")
        with self.assertRaises(ValueError): CrossLevelConv(s,2,3,reduction="max")
        with self.assertRaises(ValueError): HexGraphOperator(self.stencil,2,operation="diffusion",tau=1.1)
        with self.assertRaises(ValueError): HexGraphOperator(self.stencil,2,operation="diffusion",tau=np.nan)
        with self.assertRaises(ValueError): TopologyReduce(s,2)(Tensor.zeros(1,s.input_count+1,2,device="CUDA"))

    def test_operator_benchmark_validates_the_actual_timed_replay(self):
        from catalan_dggs_gpu.operator_benchmark import run_case
        original=CrossLevelConv.compiled
        class Corrupt:
            def __init__(self,runner): self.runner,self.calls,self.strategy=runner,0,runner.strategy
            def __call__(self,x):
                self.calls+=1
                y=self.runner(x)
                return (y+10).realize() if self.calls>3 else y
        with patch.object(CrossLevelConv,"compiled",lambda layer,strategy=None:Corrupt(original(layer,strategy))):
            with self.assertRaises(AssertionError): run_case(BINARY,kind="restriction",level=0,channels=2,iterations=1)
