"""Reproducible synchronized hierarchy/graph/multihop tinygrad CUDA timing."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from tinygrad import Device,Tensor
from tinygrad.helpers import Context
from . import Stencil,SparseTopology,TopologyReduce,CrossLevelConv,HexGraphOperator,PolynomialHexConv,autotune
from .reference_operators import reference_reduce,reference_graph,reference_polynomial


def run_case(native,*,kind="restriction",level=4,aperture=3,channels=16,out_channels=16,
             dtype="float32",order=2,iterations=30,warmup=5,beam=0,seed=23):
    if type(beam) is not int or beam<0: raise ValueError("BEAM must be nonnegative")
    flags=["--family","hex","--aperture",str(aperture),"--base","paper","--refinements","0",
           "--hex-geometry","intrinsic","--max-zones","1000000","--max-visits","7000000"]
    start=time.perf_counter()
    if kind in ("restriction","prolongation","pool-max"):
        topology=SparseTopology.from_native(native,level,relation="parents" if kind=="prolongation" else "children",grid_args=flags)
        stencil=None
    else:
        stencil=Stencil.from_native(native,level,grid_args=flags)
        topology=SparseTopology.from_stencil(stencil,include_center=True)
    topology_seconds=time.perf_counter()-start
    start=time.perf_counter()
    if kind in ("restriction","prolongation"):
        layer=CrossLevelConv(topology,channels,out_channels,dtype=dtype,seed=seed)
    elif kind=="pool-max": layer=TopologyReduce(topology,channels,reduction="max",dtype=dtype)
    elif kind=="polynomial": layer=PolynomialHexConv(stencil,channels,out_channels,order=order,dtype=dtype,seed=seed)
    elif kind in ("laplacian","diffusion"): layer=HexGraphOperator(stencil,channels,operation=kind,dtype=dtype)
    else: raise ValueError("invalid benchmark kind")
    host=np.random.default_rng(seed).normal(size=(1,topology.input_count,channels)).astype(dtype)
    x=Tensor(host,device="CUDA").realize()
    Device["CUDA"].synchronize()
    upload_seconds=time.perf_counter()-start
    weight=layer.weight.numpy() if hasattr(layer,"weight") else None
    bias=None if not hasattr(layer,"bias") or layer.bias is None else layer.bias.numpy()
    def expected(values):
        if kind in ("restriction","prolongation"):
            return reference_reduce(topology,values).astype(dtype).astype(np.float64)@weight.astype(np.float64)+bias
        if kind=="pool-max": return reference_reduce(topology,values,"max")
        if kind=="polynomial": return reference_polynomial(stencil,values,weight,bias)
        return reference_graph(stencil,values,kind)
    target=expected(host)
    errors={}
    start=time.perf_counter()
    with Context(BEAM=beam):
        runner=autotune(layer,x,iterations=iterations,warmup=warmup)
        compile_tune_seconds=time.perf_counter()-start
        changed=(host.astype(np.float64)*0.7+0.125).astype(dtype)
        changed_x=Tensor(changed,device="CUDA").realize()
        changed_target=expected(changed)
        for strategy,candidate in runner.candidates.items():
            error=[]
            for features,oracle in [(x,target),(changed_x,changed_target)]:
                actual=candidate(features).numpy()
                np.testing.assert_allclose(actual,oracle,atol=0.02 if dtype=="float16" else 3e-4,rtol=0.02 if dtype=="float16" else 3e-4)
                error.append(float(np.max(np.abs(actual-oracle))))
            errors[strategy]={"original":error[0],"changed_input":error[1]}
    try:
        hardware=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version,compute_cap","--format=csv,noheader"],text=True).strip()
    except (FileNotFoundError,subprocess.CalledProcessError): hardware=None
    root=Path(__file__).resolve().parents[2]
    sources={}
    for relative in ["src/native/hierarchy.rs","src/bin/mbd.rs",*[f"gpu/catalan_dggs_gpu/{p}.py" for p in
                     ("topology","operators","multiscale","execution","reference_operators","operator_benchmark")]]:
        sources[relative]=hashlib.sha256((root/relative).read_bytes()).hexdigest()
    e=len(topology.csr_indices)
    return {"stage":"hierarchy-gpu-v0.6","kind":kind,"level":level,"aperture":aperture,"order":order if kind=="polynomial" else None,
        "device":layer.device,"renderer":type(Device["CUDA"].renderer).__name__,"nvidia_smi":hardware,
        "python":platform.python_version(),"platform":platform.platform(),"tinygrad":importlib.metadata.version("tinygrad"),"numpy":np.__version__,
        "configuration":topology.configuration,"input_level":topology.input_level,"output_level":topology.output_level,
        "input_cells":topology.input_count,"output_cells":topology.output_count,"input_channels":channels,"output_channels":layer.out_channels,
        "dtype":dtype,"accumulation_output":"float32","seed":seed,"beam":beam,
        "topology":{"edges":e,"min_degree":int(topology.degrees.min()),"max_degree":int(topology.degrees.max()),
            "mean_degree":float(topology.degrees.mean()),"reverse_max_degree":int(topology.reverse_mask.sum(axis=1).max()),
            "forward_padding_ratio":topology.indices.size/e,"reverse_padding_ratio":topology.reverse_indices.size/e},
        "setup":{"topology_seconds":topology_seconds,"upload_seconds":upload_seconds,"compile_warmup_tune_seconds":compile_tune_seconds},
        "timing_scope":"synchronized host wall time for uploaded fixed-shape warmed TinyJit; excludes topology, transfers, compilation, oracles",
        "tuning":runner.tuning,"oracle":{"all_passed":True,"rows":topology.output_count,"execution":"actual retained timed runner; original and changed input replay","maximum_absolute_error":errors},
        "source_sha256":sources}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native",required=True)
    p.add_argument("--kind",choices=["restriction","prolongation","pool-max","polynomial","laplacian","diffusion"],default="restriction")
    for name,default in [("level",4),("aperture",3),("channels",16),("out-channels",16),("order",2),("iterations",30),("warmup",5),("beam",0)]:
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--dtype",choices=["float32","float16"],default="float32")
    p.add_argument("--output",type=Path)
    args=vars(p.parse_args()); output=args.pop("output")
    report=run_case(**args)
    if output:
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        print(json.dumps({"output":str(output),"median_ms":report["tuning"]["median_ms"],"oracle":report["oracle"]}))
    else: print(json.dumps(report,indent=2))


if __name__=="__main__": main()
