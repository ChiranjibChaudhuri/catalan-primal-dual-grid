import os
from pathlib import Path
import unittest

import numpy as np
from tinygrad import Tensor, Device, dtypes
from tinygrad.helpers import Context
from tinygrad.nn.optim import SGD
from catalan_dggs_gpu import Stencil, SparseTopology, PolynomialHexConv, HierarchyResidual

ROOT=Path(__file__).resolve().parents[2]


def _find_mbd():
    candidates=(
        ("target/release/mbd.exe","target/debug/mbd.exe","target/release/mbd","target/debug/mbd")
        if os.name=="nt"
        else ("target/release/mbd","target/debug/mbd","target/release/mbd.exe","target/debug/mbd.exe")
    )
    for rel in candidates:
        p=ROOT/rel
        if p.exists():return p
    raise FileNotFoundError("mbd binary not found; build with `cargo build --release --bin mbd`")


BINARY=_find_mbd()
LEGACY_HEX=("--family","hex","--aperture","3","--base","icosahedron","--hex-geometry","interpolating")


def propagation(s,x):
    output=np.zeros((x.shape[0],s.output_count,x.shape[-1]),dtype=np.float64)
    for i,(row,d) in enumerate(zip(s.indices,s.degrees)):
        for j in row[1:int(d)+1]: output[:,i,:]+=x[:,j,:]/int(d)
    return output


def transpose_propagation(s,g):
    out=np.zeros((g.shape[0],s.input_count,g.shape[-1]),dtype=np.float64)
    for i,(row,d) in enumerate(zip(s.indices,s.degrees)):
        for j in row[1:int(d)+1]: out[:,j,:]+=g[:,i,:]/int(d)
    return out


class MultiscaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Device["CUDA"].synchronize()
        cls.s=Stencil.from_native(BINARY,1,grid_args=LEGACY_HEX)

    def test_polynomial_forward_and_gradients_match_independent_recurrence(self):
        for dtype in ["float32","float16"]:
            for strategy in ["packed","split"]:
                with self.subTest(dtype=dtype,strategy=strategy):
                    layer=PolynomialHexConv(self.s,2,3,order=3,dtype=dtype)
                    rng=np.random.default_rng(76)
                    x=rng.normal(size=(2,self.s.input_count,2)).astype(dtype)
                    g=rng.normal(size=(2,self.s.output_count,3)).astype(np.float32)
                    w,b=layer.weight.numpy().astype(np.float64),layer.bias.numpy()
                    powers=[x.astype(np.float64)]
                    for _ in range(3): powers.append(propagation(self.s,powers[-1]))
                    expected=sum(p.astype(dtype).astype(np.float64)@wk for p,wk in zip(powers,w))+b
                    dw=np.stack([np.einsum("bni,bno->io",p.astype(dtype).astype(np.float64),g) for p in powers])
                    dx=np.zeros(x.shape,dtype=np.float64)
                    for k,wk in enumerate(w):
                        part=g.astype(np.float64)@wk.T
                        for _ in range(k): part=transpose_propagation(self.s,part)
                        dx+=part
                    tx=Tensor(x,device="CUDA")
                    actual=layer(tx,strategy=strategy)
                    gradients=actual.gradient(tx,layer.weight,layer.bias,gradient=Tensor(g,device="CUDA"))
                    tol=0.015 if dtype=="float16" else 5e-5
                    np.testing.assert_allclose(actual.numpy(),expected,atol=tol,rtol=tol)
                    for tensor,target in zip(gradients,[dx,dw,g.sum(axis=(0,1))]):
                        np.testing.assert_allclose(tensor.numpy(),target,atol=tol,rtol=tol)

    def test_polynomial_constants_zero_order_and_changed_input_jit(self):
        for order in [0,2]:
            layer=PolynomialHexConv(self.s,2,3,order=order)
            runner=layer.compiled()
            for value in [1,2,3,4]:
                x=Tensor.full((1,self.s.input_count,2),value,device="CUDA",dtype=dtypes.float32).realize()
                expected=np.full((1,self.s.output_count,2),value)@layer.weight.numpy().sum(axis=0)+layer.bias.numpy()
                np.testing.assert_allclose(runner(x).numpy(),expected,atol=2e-6)
            layer.weight.assign(layer.weight+0.1).realize()
            expected=np.full((1,self.s.output_count,2),value)@layer.weight.numpy().sum(axis=0)+layer.bias.numpy()
            np.testing.assert_allclose(runner(x).numpy(),expected,atol=2e-6)

    def test_polynomial_rejects_open_patch_and_invalid_order(self):
        import json,subprocess
        ids=json.loads(subprocess.check_output([str(BINARY),*LEGACY_HEX,"list","1"]))
        patch=Stencil.from_native(BINARY,1,grid_args=LEGACY_HEX,zones=[ids[0]])
        with self.assertRaises(ValueError): PolynomialHexConv(patch,2,3)
        for order in [-1,9,True]:
            with self.assertRaises(ValueError): PolynomialHexConv(self.s,2,3,order=order)

    def test_residual_reconstruction_and_identity_gradient_for_shared_hierarchies(self):
        for aperture in [3,4,7,13,9]:
            args=("--family","hex","--aperture",str(aperture),"--base","icosahedron","--hex-geometry","interpolating")
            r=SparseTopology.from_native(BINARY,0,relation="children",grid_args=args)
            p=SparseTopology.from_native(BINARY,1,relation="parents",grid_args=args)
            layer=HierarchyResidual(r,p,2)
            x=np.random.default_rng(5).normal(size=(2,r.input_count,2)).astype(np.float32)
            tx=Tensor(x,device="CUDA")
            low,detail=layer.analysis(tx)
            reconstructed=layer.reconstruct(low,detail)
            grad=reconstructed.sum().gradient(tx)[0]
            np.testing.assert_allclose(reconstructed.numpy(),x,atol=3e-7,rtol=3e-7)
            np.testing.assert_allclose(grad.numpy(),1,atol=3e-6)

    def test_residual_rejects_mismatched_grids_domains_and_edge_sets(self):
        r=SparseTopology.from_native(BINARY,0,relation="children",grid_args=LEGACY_HEX)
        p=SparseTopology.from_native(BINARY,1,relation="parents",grid_args=LEGACY_HEX)
        foreign=SparseTopology.from_native(BINARY,1,relation="parents",grid_args=("--family","hex","--aperture","4","--base","icosahedron","--hex-geometry","interpolating"))
        with self.assertRaises(ValueError): HierarchyResidual(r,foreign,2)
        with self.assertRaises(ValueError): HierarchyResidual(p,r,2)
        d=dict(schema=p.schema,layout="csr-input-rows-v1",configuration=p.configuration,relation=p.relation,
            inputLevel=p.input_level,outputLevel=p.output_level,inputRanks=[str(x) for x in p.input_ranks],
            outputRanks=[str(x) for x in p.output_ranks],offsets=p.offsets.tolist(),indices=p.csr_indices.tolist())
        d["indices"][0]=(d["indices"][0]+1)%p.input_count
        with self.assertRaises(ValueError): HierarchyResidual(r,SparseTopology.from_document(d),2)

    def test_polynomial_sgd_reduces_loss(self):
        layer=PolynomialHexConv(self.s,2,3,order=2)
        x=Tensor(np.random.default_rng(3).normal(size=(1,self.s.input_count,2)).astype(np.float32),device="CUDA").realize()
        optimizer=SGD(layer.parameters(),lr=0.03)
        with Context(TRAINING=1):
            before=layer(x).square().mean().item()
            for _ in range(3):
                optimizer.zero_grad(); layer(x).square().mean().backward(); optimizer.step()
            after=layer(x).square().mean().item()
        self.assertLess(after,before)
