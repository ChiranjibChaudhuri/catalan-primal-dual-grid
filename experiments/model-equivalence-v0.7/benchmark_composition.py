"""Faithful ordered-kernel bundle benchmark, with independent pinned CPU oracles.

This is not a model benchmark: no encoder, attention, readout or JEPA training.
The PyTorch oracle runs in a separate existing Python environment; nothing is
installed. All source verification, topology, transfers and oracle work occur
outside synchronized timings of the exact retained TinyJit execution.
"""
import argparse
import importlib.metadata
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def measure_validated_runner(runner,cases,*,synchronize,iterations=30,warmup=5):
    """Time one retained runner, then certify that runner on all supplied cases."""
    if type(iterations) is not int or iterations<1 or type(warmup) is not int or warmup<5 or not cases:
        raise ValueError("positive iterations, at least five warmups and oracle cases required")
    x,visibility,_=cases[0]
    for _ in range(warmup):
        for output in runner(x,visibility): output.realize()
    synchronize()
    samples=[]
    for _ in range(iterations):
        start=time.perf_counter_ns()
        for output in runner(x,visibility): output.realize()
        synchronize()
        samples.append((time.perf_counter_ns()-start)/1e6)
    errors=[]
    # Validate the same captured execution, including changed input values and
    # masks. Calling a fresh eager bundle here would not certify timed replay.
    for x,visibility,expected in cases:
        actual=runner(x,visibility)
        if len(actual)!=len(expected): raise AssertionError("bundle output count differs from oracle")
        checked=[]
        for output,want in zip(actual,expected):
            value=output.numpy()
            if not np.isfinite(value).all(): raise AssertionError("nonfinite bundle output")
            np.testing.assert_allclose(value,want,atol=3e-5,rtol=3e-5)
            checked.append(float(np.max(np.abs(value-want))))
        errors.append(checked)
    return dict(median_ms=statistics.median(samples),minimum_ms=min(samples),maximum_ms=max(samples),samples_ms=samples,
                warmup=warmup,iterations=iterations,oracle_max_absolute_errors=errors)


def source_oracle(input_path,output_path):
    """Execute only the actual pinned source with CPU PyTorch, never tinygrad."""
    import torch
    from types import SimpleNamespace
    from reference_fixture import verified_source,parent_reference,SNAPSHOT
    manifest=verified_source()
    sys.path.insert(0,str(SNAPSHOT))
    from dggs_jepa.ordered_filter import DihedralNeighborFilter,OrderedChildFilter
    from dggs_jepa.graph_ops import ordered_land_messages
    from dggs_jepa.aggregation import mix_parent_prefixes
    downward,row_normalize=parent_reference()
    torch.set_num_threads(1)
    with np.load(input_path,allow_pickle=False) as data,torch.no_grad():
        channels=int(data["channels"])
        child=OrderedChildFilter(channels,channels).cpu()
        neighbor=DihedralNeighborFilter(channels).cpu()
        child.center.weight.copy_(torch.tensor(data["center_weight"].T))
        child.center.bias.copy_(torch.tensor(data["center_bias"]))
        child.side.weight.copy_(torch.tensor(data["side_weight"].T))
        child.side.bias.copy_(torch.tensor(data["side_bias"]))
        neighbor.filter.weight.copy_(torch.tensor(np.concatenate(data["neighbor_weight"],axis=0).T))
        projections=[torch.nn.Linear(channels,channels,bias=False).cpu() for _ in data["parent_weight"]]
        for projection,weight in zip(projections,data["parent_weight"]): projection.weight.copy_(torch.tensor(weight.T))
        child_indices=data["child_indices"]
        child_degrees=data["child_degrees"]
        graph_indices=data["graph_indices"]
        graph_degrees=data["graph_degrees"]
        incidence=torch.tensor(data["incidence"],dtype=torch.float32)
        slots=torch.tensor(np.where(data["parent_mask"],data["parent_indices"],-1),dtype=torch.long)
        proxy=SimpleNamespace(parent_slots=slots,parent_filters=projections)
        results={}
        for case in range(int(data["case_count"])):
            tx=torch.tensor(data[f"x_{case}"],dtype=torch.float32)
            visible=torch.tensor(data[f"visibility_{case}"],dtype=torch.bool)
            coarse_batch,fine_batch=[],[]
            for batch in range(tx.shape[0]):
                up=torch.empty((len(child_degrees),channels))
                for degree in np.unique(child_degrees):
                    rows=np.flatnonzero(child_degrees==degree)
                    indices=torch.tensor(child_indices[rows,:degree],dtype=torch.long)
                    valid=visible[batch,indices]
                    overlap=incidence[torch.tensor(rows)[:,None],indices]
                    messages=ordered_land_messages(tx[batch],indices,overlap,valid)
                    up[rows]=child(messages[:,0],messages[:,1:],torch.ones_like(overlap[:,1:]),valid[:,1:])
                adjacent=torch.empty((len(graph_degrees),channels))
                for degree in np.unique(graph_degrees):
                    rows=np.flatnonzero(graph_degrees==degree)
                    indices=torch.tensor(graph_indices[rows,1:degree+1],dtype=torch.long)
                    adjacent[rows]=neighbor(tx[batch,indices],visible[batch,indices])
                down=downward(proxy,incidence,up)
                prefix=row_normalize(incidence.T)@up
                # Independent entire-prefix check using the actual NumPy
                # primitive, outside all measured execution.
                for row in range(incidence.shape[1]):
                    keep=incidence[:,row]>0
                    np.testing.assert_allclose(prefix[row].numpy(),
                        mix_parent_prefixes(up[keep].numpy(),incidence[keep,row].numpy()),atol=3e-5,rtol=3e-5)
                coarse_batch.append(up.numpy())
                fine_batch.append(torch.cat((adjacent,down,prefix),dim=-1).numpy())
            results[f"coarse_{case}"]=np.stack(coarse_batch)
            results[f"fine_{case}"]=np.stack(fine_batch)
        results["provenance"]=np.array(json.dumps(dict(commit=manifest["commit"],verified_git_blobs=len(manifest["files"]),
            torch=torch.__version__,device="cpu",source="actual ordered filters, ordered_land_messages, pilot ordered-parent AST branch, row_normalize, mix_parent_prefixes")))
        np.savez_compressed(output_path,**results)


def run_case(native,*,reference_python="python",device="CUDA",batch=1,iterations=30,warmup=5,seed=20261030):
    from tinygrad import Tensor,TinyJit,Device
    from catalan_dggs_gpu import GeometricTopology,OrderedGeometry,Stencil
    from catalan_dggs_gpu.model_ops import OrderedChildConv,OrderedParentConv,DihedralNeighborConv,ParentPrefixMixture
    if type(batch) is not int or batch<1: raise ValueError("positive batch required")
    channels=16
    flags=("--family","hex","--aperture","3","--base","paper","--refinements","0","--hex-geometry","intrinsic",
           "--max-zones","1000000","--max-visits","7000000")
    start=time.perf_counter()
    children=OrderedGeometry.from_geometric(GeometricTopology.from_native(native,3,relation="children",grid_args=flags))
    parents=OrderedGeometry.from_geometric(GeometricTopology.from_native(native,4,relation="parents",grid_args=flags))
    graph=Stencil.from_native(native,4,grid_args=flags)
    if (children.output_count,children.input_count)!=(812,2432):
        raise ValueError("benchmark requires native A3 paper-base-0 coarse L3 (812) and fine L4 (2432)")
    if not (children.output_ranks==parents.input_ranks and children.input_ranks==parents.output_ranks==graph.input_ranks==graph.output_ranks):
        raise ValueError("whole-level bundle ranks do not align")
    topology_seconds=time.perf_counter()-start
    start=time.perf_counter()
    up=OrderedChildConv(children,channels,device=device,seed=seed)
    down=OrderedParentConv(parents,channels,device=device,seed=seed+1)
    neighbor=DihedralNeighborConv(graph,channels,device=device,seed=seed+2)
    prefix=ParentPrefixMixture(parents,channels,device=device)
    # Include nonzero biases, so unavailable coarse rows test the actual filter
    # contract rather than a special zero-initialized case.
    up.center_bias.assign(Tensor(np.linspace(-.03,.04,channels,dtype=np.float32),device=up.device)).realize()
    up.side_bias.assign(Tensor(np.linspace(.02,-.01,channels,dtype=np.float32),device=up.device)).realize()
    incidence=np.zeros((812,2432),dtype=np.float32)
    for row,(a,b) in enumerate(zip(children.offsets,children.offsets[1:])):
        incidence[row,children.csr_indices[a:b]]=children.overlap_areas[a:b]
    for row,(a,b) in enumerate(zip(parents.offsets,parents.offsets[1:])):
        np.testing.assert_allclose(incidence[parents.csr_indices[a:b],row],parents.overlap_areas[a:b],atol=0,rtol=2e-7)
    rng=np.random.default_rng(seed)
    payload=dict(channels=np.array(channels),case_count=np.array(3),incidence=incidence,
        child_indices=children.indices,child_degrees=children.degrees,parent_indices=parents.indices,parent_mask=parents.mask,
        graph_indices=graph.indices,graph_degrees=graph.degrees,neighbor_weight=neighbor.weight.numpy(),parent_weight=down.weight.numpy(),
        center_weight=up.center_weight.numpy(),center_bias=up.center_bias.numpy(),side_weight=up.side_weight.numpy(),side_bias=up.side_bias.numpy())
    uploaded=[]
    for case in range(3):
        host=rng.normal(size=(batch,2432,channels)).astype(np.float32)
        visible=rng.random((batch,2432))>(.2 if case==0 else .5)
        if case==2: visible[:]=False
        host[~visible]=np.nan
        payload[f"x_{case}"],payload[f"visibility_{case}"]=host,visible
        uploaded.append((Tensor(host,device=up.device).realize(),Tensor(visible,device=up.device).realize()))
    Device[up.device].synchronize()
    upload_seconds=time.perf_counter()-start
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ordered-bundle-oracle-") as folder:
        source_path,oracle_path=Path(folder)/"inputs.npz",Path(folder)/"oracle.npz"
        np.savez_compressed(source_path,**payload)
        completed=subprocess.run([str(reference_python),str(Path(__file__).resolve()),"--oracle-input",str(source_path),"--oracle-output",str(oracle_path)],
                                 capture_output=True,text=True,timeout=300)
        if completed.returncode:
            raise RuntimeError("existing reference Python CPU oracle failed (PyTorch required): "+completed.stderr.strip())
        with np.load(oracle_path,allow_pickle=False) as expected:
            cases=[(x,v,(expected[f"coarse_{case}"].copy(),expected[f"fine_{case}"].copy())) for case,(x,v) in enumerate(uploaded)]
            provenance=json.loads(expected["provenance"].item())
    oracle_seconds=time.perf_counter()-start

    def bundle(x,visibility):
        coarse=up(x,visibility)
        adjacent=neighbor(x,visibility)
        learned_down=down(coarse)
        entire_prefix=prefix(coarse)
        return coarse.realize(),adjacent.cat(learned_down,entire_prefix,dim=-1).realize()

    retained_runner=TinyJit(bundle)
    measurement=measure_validated_runner(retained_runner,cases,synchronize=Device[up.device].synchronize,iterations=iterations,warmup=warmup)
    renderer=Device[up.device].renderer
    hardware={}
    if up.device.split(':')[0]=='CUDA':
        captured=subprocess.run(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],
                                capture_output=True,text=True,timeout=10,check=True)
        hardware=dict(query="nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader",
                      devices=captured.stdout.strip().splitlines())
    return dict(scope="ordered kernel bundle only; no encoder, attention, readout, JEPA training or whole-model claim",
        composition="coarse=OrderedChildConv(fine,visibility); fine_concat=concat(DihedralNeighborConv(fine,visibility),OrderedParentConv(coarse),ParentPrefixMixture(coarse))",
        outputs=dict(coarse=[batch,812,16],fine_concat=[batch,2432,48]),
        prefix="entire coarse code, fixed parent-area mixture, parameter-free; every finite coarse output is available",
        grid=dict(configuration=graph.configuration,aperture=3,geometry="intrinsic",base="paper",refinements=0,coarse_level=3,fine_level=4),
        dtype="float32",channels=channels,device=up.device,renderer=type(renderer).__name__,architecture=renderer.target.arch,
        hardware=hardware,benchmark_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        tinygrad=importlib.metadata.version("tinygrad"),numpy=np.__version__,python=platform.python_version(),platform=platform.platform(),seed=seed,
        setup=dict(topology_seconds=topology_seconds,layer_upload_seconds=upload_seconds,independent_cpu_oracle_seconds=oracle_seconds),
        timing_scope="synchronized host wall time for exact retained warmed TinyJit; excludes topology, uploads, CPU oracle and compilation",
        measurement=measurement,oracle=dict(**provenance,outputs="all coarse coordinates and all neighbor/down/prefix coordinates",cases=["initial","changed features and Boolean visibility","all-hidden fine inputs"],
                                           execution="exact retained timed runner replays, validated outside timing",atol=3e-5,rtol=3e-5,all_passed=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",type=Path)
    parser.add_argument("--reference-python",default="python",help="existing interpreter with CPU PyTorch; installs nothing")
    parser.add_argument("--device",default="CUDA")
    parser.add_argument("--batch",type=int,default=1)
    parser.add_argument("--iterations",type=int,default=30)
    parser.add_argument("--warmup",type=int,default=5)
    parser.add_argument("--seed",type=int,default=20261030)
    parser.add_argument("--output",type=Path,default=HERE/"composition-benchmark.json")
    parser.add_argument("--oracle-input",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--oracle-output",type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.oracle_input is not None:
        if args.oracle_output is None: parser.error("oracle output required")
        source_oracle(args.oracle_input,args.oracle_output)
        return
    if args.native is None: parser.error("--native is required")
    report=run_case(args.native,reference_python=args.reference_python,device=args.device,batch=args.batch,iterations=args.iterations,warmup=args.warmup,seed=args.seed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(dict(output=str(args.output),median_ms=report["measurement"]["median_ms"],oracle=report["oracle"]),indent=2))


if __name__=="__main__": main()
