"""Verify/time one larger FP32 forward+first-order-gradient graph on CUDA."""
from pathlib import Path
import json
import numpy as np
from tinygrad import Device, Tensor, TinyJit
from catalan_dggs_gpu import Stencil, HexConv
from catalan_dggs_gpu.execution import measure

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def main():
    native=ROOT/"target/release/mbd.exe"
    s=Stencil.from_native(native,6,grid_args=["--family","hex","--base","paper","--refinements","0","--hex-geometry","intrinsic"])
    layer=HexConv(s,8,8,device="CUDA",mode="isotropic")
    host=np.random.default_rng(97).normal(size=(1,s.input_count,8)).astype(np.float32)
    x=Tensor(host,device="CUDA").realize()

    def forward_and_gradients(value):
        result=layer(value).sum()
        dx,dw,db=result.gradient(value,layer.weight,layer.bias)
        Tensor.realize(dx,dw,db)
        return dx,dw,db

    graph=TinyJit(forward_and_gradients)
    class GradientReplay:
        def __call__(self,value):
            self.outputs=graph(value)
            return self.outputs[0]
    runner=GradientReplay()
    timing=measure(runner,x,iterations=20,warmup=5)
    runner(x).realize()
    actual=np.concatenate([g.numpy().reshape(-1) for g in runner.outputs])
    w=layer.weight.numpy().astype(np.float64)
    dx=np.zeros_like(host,dtype=np.float64)
    center=w[0].sum(axis=1)
    neighbor=w[1].sum(axis=1)
    for k in range(7):
        valid=s.mask[:,k]
        destinations=s.indices[valid,k]
        terms=np.broadcast_to(center,(valid.sum(),8)) if k==0 else neighbor[None,:]/s.degrees[valid,None]
        np.add.at(dx[0],destinations,terms)
    center_features=host[:,s.indices[:,0],:].astype(np.float64)
    mean=sum(host[:,s.indices[:,k],:].astype(np.float64)*s.mask[None,:,k,None] for k in range(1,7))/s.degrees[None,:,None]
    dw=np.stack((center_features.sum(axis=(0,1)),mean.sum(axis=(0,1))))[:,:,None]*np.ones((1,1,8))
    db=np.full(8,s.output_count,dtype=np.float64)
    expected=np.concatenate((dx.reshape(-1),dw.reshape(-1),db))
    np.testing.assert_allclose(actual,expected,atol=0.003,rtol=0.0002)
    Device["CUDA"].synchronize()
    report={"all_passed":True,"device":"CUDA","mode":"isotropic","dtype":"float32",
            "cells":s.output_count,"channels":8,"batch":1,
            "scope":"fixed-parameter forward plus input/weight/bias gradients of output sum; separate GPU outputs; explicit TinyJit; no optimizer update",
            "timing":timing,"maximum_absolute_error":float(np.max(np.abs(actual-expected))),
            "reverse_shape":list(s.reverse_indices.shape)}
    (HERE/"backward-check.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
