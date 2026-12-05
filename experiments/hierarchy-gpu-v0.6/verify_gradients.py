"""Larger first-order CUDA replay and full independent scatter/recurrence checks."""
import json
from pathlib import Path
import numpy as np
from tinygrad import Device,Tensor,TinyJit
from tinygrad.helpers import Context
from catalan_dggs_gpu import SparseTopology,Stencil,CrossLevelConv,PolynomialHexConv
from catalan_dggs_gpu.execution import measure
from catalan_dggs_gpu.reference_operators import reference_reduce,reference_graph

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
FLAGS=["--family","hex","--base","paper","--refinements","0","--hex-geometry","intrinsic"]


def check(layer,host,expected):
    x=Tensor(host,device="CUDA").realize()
    def step(value):
        grads=layer(value).sum().gradient(value,*layer.parameters())
        Tensor.realize(*grads)
        return tuple(grads)
    graph=TinyJit(step)
    class Replay:
        def __call__(self,value):
            self.outputs=graph(value)
            return self.outputs[0]
    runner=Replay()
    with Context(BEAM=0):
        timing=measure(runner,x,iterations=20,warmup=5)
        runner(x).realize()
        errors=[]
        for output,target in zip(runner.outputs,expected):
            actual=output.numpy()
            np.testing.assert_allclose(actual,target,atol=0.003,rtol=0.0002)
            errors.append(float(np.max(np.abs(actual-target))))
    Device["CUDA"].synchronize()
    return {"input_shape":list(host.shape),"all_passed":True,"timing":timing,
        "maximum_absolute_errors_dx_dw_db":errors,
        "scope":"fixed-parameter forward plus DX/DW/DB of output sum, separate GPU outputs, warmed explicit TinyJit, no optimizer update"}


def main():
    topology=SparseTopology.from_native(ROOT/"target/debug/mbd.exe",2,relation="children",grid_args=FLAGS+["--aperture","9"])
    layer=CrossLevelConv(topology,8,8)
    host=np.random.default_rng(101).normal(size=(1,topology.input_count,8)).astype(np.float32)
    weight=layer.weight.numpy().astype(np.float64)
    dx=np.zeros(host.shape,dtype=np.float64)
    for i,(a,b) in enumerate(zip(topology.offsets,topology.offsets[1:])):
        for j in topology.csr_indices[a:b]: dx[:,j,:]+=weight.sum(axis=1)/(b-a)
    aggregate=reference_reduce(topology,host)
    dw=np.repeat(aggregate.sum(axis=(0,1))[:,None],8,axis=1)
    db=np.full(8,topology.output_count,dtype=np.float64)
    reports={"aperture9_restriction":check(layer,host,[dx,dw,db])}

    s=Stencil.from_native(ROOT/"target/debug/mbd.exe",5,grid_args=FLAGS)
    layer=PolynomialHexConv(s,4,4,order=3)
    host=np.random.default_rng(102).normal(size=(1,s.input_count,4)).astype(np.float32)
    weights=layer.weight.numpy().astype(np.float64)
    powers=[host.astype(np.float64)]
    for _ in range(3): powers.append(reference_graph(s,powers[-1]))
    dw=np.stack([np.repeat(p.sum(axis=(0,1))[:,None],4,axis=1) for p in powers])
    dx=np.zeros(host.shape,dtype=np.float64)
    for k,w in enumerate(weights):
        part=np.broadcast_to(w.sum(axis=1),host.shape).copy()
        for _ in range(k):
            previous=part; part=np.zeros(host.shape,dtype=np.float64)
            for i,(row,d) in enumerate(zip(s.indices,s.degrees)):
                for j in row[1:int(d)+1]: part[:,j,:]+=previous[:,i,:]/int(d)
        dx+=part
    db=np.full(4,s.output_count,dtype=np.float64)
    reports["aperture3_polynomial_order3"]=check(layer,host,[dx,dw,db])
    report={"device":"CUDA","dtype":"float32","beam":0,"all_passed":True,"cases":reports}
    (HERE/"gradient-checks.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__": main()
