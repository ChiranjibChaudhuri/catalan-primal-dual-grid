"""Reproducible matched native-default sparse CUDA benchmark.

Prepare uses CPU/native tools only. Run is deliberately gated by an explicit
--exclusive-gpu-window flag controlled by the coordinating agent/operator.
"""
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'gpu'))
WARMUP=5
SAMPLES=20
LR=1e-4


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    paths=['experiments/gpu-matched-v1/benchmark.py','experiments/gpu-matched-v1/torch_reference.py',
        'experiments/gpu-matched-v1/PROTOCOL.md','gpu/catalan_dggs_gpu/model_ops.py',
        'gpu/catalan_dggs_gpu/operators.py','gpu/catalan_dggs_gpu/physics.py',
        'gpu/catalan_dggs_gpu/provider.py','gpu/catalan_dggs_gpu/topology.py']
    return dict(utc=datetime.now(timezone.utc).isoformat(),python=sys.version,executable=sys.executable,
        platform=platform.platform(),numpy=np.__version__,torch=importlib.metadata.version('torch'),
        cpu_affinity_policy='not explicitly bound; inherited operating-system affinity',
        gpu_clock_policy='not locked; nvidia-smi snapshots retained for each operator',
        tinygrad=importlib.metadata.version('tinygrad'),source_sha256={p:digest(ROOT/p) for p in paths})


def host_topology(folder):
    from catalan_dggs_gpu import ProviderPatch,FiniteVolumeTopology
    return ProviderPatch.load(folder/'provider.json'),FiniteVolumeTopology.load(folder/'metric.npz')


def torch_function(p,metric,op,channels,device,params):
    import torch
    from torch_reference import OrderedReference,mean_reference,laplacian_reference
    ref=OrderedReference(p.children,p.parents,p.neighbors,device=device)
    select_child=torch.tensor(p.select_children.csr_indices.copy(),device=device,dtype=torch.long)
    select_neighbor=torch.tensor(p.select_neighbors.csr_indices.copy(),device=device,dtype=torch.long)
    if op=='composition':
        def call(x,v):
            coarse=ref.child(x[:,select_child],v[:,select_child],params[:4])
            return ref.parent(coarse,None,params[4:5])+ref.prefix(coarse,None,[])+ref.neighbor(x[:,select_neighbor],v[:,select_neighbor],params[5:6])
    elif op=='neighbor':
        def call(x,v):return ref.neighbor(x[:,select_neighbor],v[:,select_neighbor],params)
    elif op=='mean':
        t=ref.tables['neighbor']
        def call(x,v):return mean_reference(torch.where(v[:,:,None],x,0.)[:,select_neighbor],t['indices'],t['mask'],t['degrees'])
    else:
        dtype=torch.float64 if op=='laplacian64' else torch.float32
        radius=metric.radius_meters if op=='laplacian64' else 1.
        coef=np.zeros_like(metric.conductances)
        coef[metric.active]=(metric.conductances/metric.output_areas[:,None])[metric.active]/(radius*radius)
        indices=torch.tensor(metric.topology.indices.copy().astype(np.int64),device=device)
        width=indices.shape[1]-1
        active=torch.tensor(metric.active[:,:width].copy(),device=device)
        coefficient=torch.tensor(coef[:,:width],device=device,dtype=dtype)
        metric_select=torch.tensor([p.fine_input_ranks.index(rank) for rank in metric.input_ranks],device=device,dtype=torch.long)
        def call(x,v):return laplacian_reference(x[:,metric_select],v[:,metric_select],indices,active,coefficient)
    return call


def parameters(channels,op,rng):
    def w(shape):return rng.normal(0,.3/np.sqrt(channels),shape).astype(np.float32)
    if op=='neighbor':return [w((2,channels,channels))]
    if op=='composition':return [w((channels,channels)),np.linspace(-.03,.04,channels,dtype=np.float32),
        w((3*channels,channels)),np.linspace(.02,-.01,channels,dtype=np.float32),
        w((4,channels,channels)),w((2,channels,channels))]
    return []


def prepare(args):
    """Export immutable CPU caches and independent CPU PyTorch oracle arrays."""
    import torch
    from catalan_dggs_gpu import ProviderPatch,FiniteVolumeTopology
    torch.set_num_threads(1)
    destination=HERE/'cases';destination.mkdir(exist_ok=True)
    snapshot_path=HERE/'configuration.json'
    if not snapshot_path.exists():
        result=subprocess.run([str(args.native),'configuration-snapshot'],capture_output=True,check=True,timeout=120)
        snapshot=json.loads(result.stdout);write_json(snapshot_path,snapshot)
    snapshot=json.loads(snapshot_path.read_text())
    assert snapshot['hexGeometry']=='slice-dice-primal-v1' and snapshot['family']=={'kind':'hexagon4'}
    assert len(snapshot['mesh']['vertices'])==32
    config=snapshot['configurationId']
    for level in args.levels:
        whole=destination/f'whole-l{level}'
        whole.mkdir(exist_ok=True)
        if not (whole/'provider.json').exists():
            start=time.perf_counter();p=ProviderPatch.from_native(args.native,snapshot,level)
            provider_seconds=time.perf_counter()-start;p.save(whole/'provider.json')
            start=time.perf_counter();m=FiniteVolumeTopology.from_native(args.native,level,grid_args=('--snapshot',str(snapshot_path)))
            metric_seconds=time.perf_counter()-start;m.save(whole/'metric.npz')
            write_json(whole/'setup.json',dict(native_sha256=digest(args.native),configuration=config,
                provider_export_seconds=provider_seconds,metric_export_seconds=metric_seconds))
        p,m=host_topology(whole)
        assert len(p.fine_output_ids)==30*4**level+2
        variants=[(whole,p,m)]
        if level==4:
            patch=destination/'patch128-l4';patch.mkdir(exist_ok=True)
            if not (patch/'provider.json').exists():
                chosen=[0];seen={0};queue=[0]
                while queue and len(chosen)<128:
                    row=queue.pop(0)
                    for col in p.neighbors.indices[row,1:int(p.neighbors.degrees[row])+1]:
                        rank=int(p.neighbors.input_ranks[int(col)])
                        if rank not in seen:seen.add(rank);queue.append(rank);chosen.append(rank)
                        if len(chosen)>=128:break
                zones=[f'mbd1.{config}.h4.4.{rank}' for rank in sorted(chosen)]
                start=time.perf_counter();pp=ProviderPatch.from_native(args.native,snapshot,level,zones=zones)
                ps=time.perf_counter()-start;pp.save(patch/'provider.json')
                start=time.perf_counter();mm=FiniteVolumeTopology.from_native(args.native,level,grid_args=('--snapshot',str(snapshot_path)),zones=zones)
                ms=time.perf_counter()-start;mm.save(patch/'metric.npz')
                write_json(patch/'setup.json',dict(native_sha256=digest(args.native),configuration=config,
                    provider_export_seconds=ps,metric_export_seconds=ms,selection='BFS native neighbor graph starting rank 0, first 128; sorted ranks'))
            pp,mm=host_topology(patch);variants.append((patch,pp,mm))
        for folder,p,m in variants:
            for channels in ([16,64] if (level==3 or folder.name.startswith('patch')) else [16]):
                for op in ('mean','neighbor','composition','laplacian')+ (('laplacian64',) if channels==16 else ()):
                    target=folder/f'{op}-c{channels}.npz'
                    if target.exists():continue
                    rng=np.random.default_rng(20261030+level*100+channels)
                    arrays=parameters(channels,op,rng)
                    payload={f'p{i}':a for i,a in enumerate(arrays)}
                    dtype=np.float64 if op=='laplacian64' else np.float32
                    for case in range(3):
                        full=rng.normal(size=(1,30*4**level+2,channels)).astype(dtype)
                        visible=rng.random(full.shape[:2])>(.2 if case==0 else .5)
                        if case==2:visible[:]=False
                        full[~visible]=np.nan
                        start=time.perf_counter_ns()
                        x=full[:,p.fine_input_ranks,:].copy();v=visible[:,p.fine_input_ranks].copy()
                        payload[f'halo_host_gather_ns{case}']=np.array(time.perf_counter_ns()-start)
                        upstream=rng.normal(size=(1,len(p.fine_output_ids),channels)).astype(dtype)
                        tx=torch.tensor(x,requires_grad=True);tv=torch.tensor(v)
                        tp=[torch.tensor(a,requires_grad=True) for a in arrays]
                        f=torch_function(p,m,op,channels,'cpu',tp)
                        y=f(tx,tv);g=torch.autograd.grad(y,[tx]+tp,torch.tensor(upstream))
                        payload.update({f'x{case}':x,f'v{case}':v,f'up{case}':upstream,f'y{case}':y.detach().numpy()})
                        for i,gradient in enumerate(g):payload[f'g{case}_{i}']=gradient.numpy()
                    np.savez_compressed(target,**payload)
                    print(f'prepared {target.relative_to(HERE)}',flush=True)
            write_json(folder/'manifest.json',dict(configuration=config,fine_level=level,coarse_level=level-1,
                output_cells=len(p.fine_output_ids),input_cells=len(p.fine_input_ids),coarse_cells=len(p.coarse_ids),
                halo_cells=len(p.fine_halo_ids),provider_sha256=digest(folder/'provider.json'),metric_sha256=digest(folder/'metric.npz')))
    write_json(HERE/'prepare-environment.json',environment())


def tinygrad_function(p,metric,op,channels,device,arrays):
    from tinygrad import Tensor
    from catalan_dggs_gpu import (FeatureGather,OrderedChildConv,OrderedParentConv,
        DihedralNeighborConv,ParentPrefixMixture,HexGraphOperator,FiniteVolumeOperator)
    dtype='float64' if op=='laplacian64' else 'float32'
    child_select=FeatureGather(p.select_children,channels,device=device,dtype=dtype)
    neighbor_select=FeatureGather(p.select_neighbors,channels,device=device,dtype=dtype)
    def assign(layer,names,values):
        for name,value in zip(names,values):getattr(layer,name).assign(Tensor(value,device=device)).realize()
    if op in ('neighbor','composition'):
        neighbor=DihedralNeighborConv(p.neighbors,channels,device=device)
        assign(neighbor,['weight'],arrays[-1:])
        ni=Tensor(p.select_neighbors.csr_indices.copy(),device=device).realize()
    if op=='composition':
        child=OrderedChildConv(p.children,channels,device=device)
        parent=OrderedParentConv(p.parents,channels,max_slots=4,device=device)
        prefix=ParentPrefixMixture(p.parents,channels,device=device)
        ci=Tensor(p.select_children.csr_indices.copy(),device=device).realize()
        assign(child,['center_weight','center_bias','side_weight','side_bias'],arrays[:4])
        assign(parent,['weight'],arrays[4:5])
        params=child.parameters()+parent.parameters()+neighbor.parameters()
        def call(x,v):
            coarse=child(child_select(x),v[:,ci])
            return parent(coarse)+prefix(coarse)+neighbor(neighbor_select(x),v[:,ni])
    elif op=='neighbor':
        params=neighbor.parameters()
        def call(x,v):return neighbor(neighbor_select(x),v[:,ni])
    elif op=='mean':
        mean=HexGraphOperator(p.neighbors,channels,operation='mean',device=device)
        params=[]
        def call(x,v):return mean(neighbor_select(v[:,:,None].where(x,0.)))
    else:
        from catalan_dggs_gpu import SparseTopology
        selection=SparseTopology.from_selection(p.configuration,p.fine_level,p.fine_input_ranks,metric.input_ranks)
        gather=FeatureGather(selection,channels,device=device,dtype=dtype)
        mi=Tensor(selection.csr_indices.copy(),device=device).realize()
        layer=FiniteVolumeOperator(metric,channels,device=device,dtype=dtype,units='physical' if op=='laplacian64' else 'unit-sphere')
        params=[]
        def call(x,v):return layer(gather(x),v[:,mi])
    return call,params


def compare(actual,expected,*,double=False):
    a=np.asarray(actual)
    if not np.isfinite(a).all():raise AssertionError('nonfinite actual result')
    atol,rtol=(1e-20,2e-11) if double else (3e-5,3e-5)
    np.testing.assert_allclose(a,expected,atol=atol,rtol=rtol,equal_nan=False)
    delta=np.abs(a-expected)
    return dict(max_absolute=float(np.max(delta)),max_scaled=float(np.max(delta/(atol+rtol*np.abs(expected)))))


def torch_vjp_bundle(f,x,v,up,params):
    import torch
    output=f(x,v)
    return [output,*torch.autograd.grad(output,[x]+params,up)]


def tinygrad_vjp_bundle(f,x,v,up,params):
    from tinygrad import Tensor
    output=f(x,v)
    gradients=output.gradient(x,*params,gradient=up)
    result=(output,*gradients)
    Tensor.realize(*result)
    return result


def measure(runner,sync,event_timer=None):
    for _ in range(WARMUP):runner()
    sync();samples=[]
    for _ in range(SAMPLES):
        start=time.perf_counter_ns();runner();sync();samples.append((time.perf_counter_ns()-start)/1e6)
    result=dict(warmup=WARMUP,samples_ms=samples,median_ms=statistics.median(samples),minimum_ms=min(samples),maximum_ms=max(samples))
    if event_timer is not None:
        events=[event_timer(runner) for _ in range(SAMPLES)]
        result['cuda_event']=dict(samples_ms=events,median_ms=statistics.median(events),minimum_ms=min(events),maximum_ms=max(events),
            scope='separate 20 device event samples after host-wall samples, same retained runner')
    return result


def hardware():
    result={}
    for name,query in [('status',['--query-gpu=name,driver_version,pstate,clocks.current.sm,clocks.current.memory,power.draw,power.limit,memory.total','--format=csv,noheader']),
                       ('processes',['--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'])]:
        run=subprocess.run(['nvidia-smi',*query],capture_output=True,text=True,timeout=15)
        result[name]=dict(returncode=run.returncode,stdout=run.stdout.strip(),stderr=run.stderr.strip())
    return result


def run(args):
    if not args.exclusive_gpu_window:raise SystemExit('CUDA execution requires the coordinator-approved --exclusive-gpu-window flag')
    folder=HERE/'cases'/args.case
    p,m=host_topology(folder)
    source=folder/f'{args.op}-c{args.channels}.npz'
    d=np.load(source,allow_pickle=False)
    arrays=[d[f'p{i}'].copy() for i in range(6) if f'p{i}' in d]
    report=dict(environment=environment(),engine=args.engine,case=args.case,op=args.op,channels=args.channels,
        session=args.session,fixture_sha256=digest(source),topology=json.loads((folder/'manifest.json').read_text()),
        scopes=dict(forward='forward only',vjp='forward plus VJP for x and all learned parameters',
            update='SGD parameter update only with matched precomputed gradients, lr=1e-4'),hardware_before=hardware())
    report['host_bytes']=dict(features=d['x0'].nbytes,visibility=d['v0'].nbytes,upstream=d['up0'].nbytes,
        learned_parameters=sum(a.nbytes for a in arrays),provider_cache=(folder/'provider.json').stat().st_size,
        metric_cache=(folder/'metric.npz').stat().st_size,
        note='host array/storage bytes; not a device peak allocation estimate')
    report['halo_host_gather_ns']=[int(d[f'halo_host_gather_ns{i}']) for i in range(3)]
    report['capture_scope']=('CUDA graph capture call including one execution, after side-stream warmup' if args.engine=='torch'
        else 'first three TinyJit calls, including tracing, compilation, capture and execution; not pure compiler time')
    try:
        if args.engine=='torch':report.update(run_torch(p,m,d,arrays,args))
        else:report.update(run_tinygrad(p,m,d,arrays,args))
        report['passed']=True
    except Exception:
        report['passed']=False;report['failure']=traceback.format_exc()
    report['hardware_after']=hardware()
    output=HERE/'results'/f'{args.case}-{args.op}-c{args.channels}-{args.engine}-s{args.session}.json'
    write_json(output,report)
    print(json.dumps(dict(output=str(output),passed=report['passed'],failure=report.get('failure'),timings=report.get('timings')),indent=2),flush=True)
    return 0 if report['passed'] else 1


def run_torch(p,m,d,arrays,args):
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    sync=torch.cuda.synchronize
    begin_event,end_event=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    def event_timer(fn):
        begin_event.record();fn();end_event.record();end_event.synchronize()
        return begin_event.elapsed_time(end_event)
    torch.cuda.reset_peak_memory_stats()
    before=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
    start=time.perf_counter()
    params=[torch.tensor(a,device='cuda',requires_grad=True) for a in arrays]
    f=torch_function(p,m,args.op,args.channels,'cuda',params)
    x=torch.tensor(d['x0'],device='cuda',requires_grad=True);v=torch.tensor(d['v0'],device='cuda');up=torch.tensor(d['up0'],device='cuda')
    sync();upload=time.perf_counter()-start
    def forward():return [f(x,v)]
    def vjp():return torch_vjp_bundle(f,x,v,up,params)
    checks={}
    for case in range(3):
        with torch.no_grad():x.copy_(torch.tensor(d[f'x{case}'],device='cuda'));v.copy_(torch.tensor(d[f'v{case}'],device='cuda'));up.copy_(torch.tensor(d[f'up{case}'],device='cuda'))
        checks[f'case{case}']=[compare(forward()[0].detach().cpu().numpy(),d[f'y{case}'],double=args.op=='laplacian64')]
        for i,g in enumerate(vjp()[1:]):checks[f'case{case}'].append(compare(g.detach().cpu().numpy(),d[f'g{case}_{i}'],double=args.op=='laplacian64'))
        np.testing.assert_array_equal(vjp()[1].detach().cpu().numpy()[~d[f'v{case}']],0)
    with torch.no_grad():x.copy_(torch.tensor(d['x0'],device='cuda'));v.copy_(torch.tensor(d['v0'],device='cuda'));up.copy_(torch.tensor(d['up0'],device='cuda'))
    functions={'forward':forward,'vjp':vjp}
    gradients=[torch.tensor(d[f'g0_{i+1}'],device='cuda') for i in range(len(params))]
    if params:
        def update():
            with torch.no_grad():
                for p,g in zip(params,gradients):p.add_(g,alpha=-LR)
            return params
        for i,value in enumerate(update()):compare(value.detach().cpu().numpy(),arrays[i]-LR*d[f'g0_{i+1}'])
        with torch.no_grad():
            for a,b in zip(params,arrays):a.copy_(torch.tensor(b,device='cuda'))
        functions['update']=update
    timings={};captures={};post={}
    for name,fn in functions.items():
        # Eager measures actual PyTorch GPU operations including Python launch.
        timings[name+'_eager']=measure(fn,sync,event_timer)
        with torch.no_grad():
            for a,b in zip(params,arrays):a.copy_(torch.tensor(b,device='cuda'))
        try:
            side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(WARMUP):fn()
            torch.cuda.current_stream().wait_stream(side);sync()
            with torch.no_grad():
                for a,b in zip(params,arrays):a.copy_(torch.tensor(b,device='cuda'))
            graph=torch.cuda.CUDAGraph();start=time.perf_counter()
            with torch.cuda.graph(graph):outputs=fn()
            sync();captures[name]=dict(seconds=time.perf_counter()-start,passed=True)
            timings[name+'_cuda_graph']=measure(graph.replay,sync,event_timer)
            if name!='update':
                for case in (1,2,0):
                    with torch.no_grad():x.copy_(torch.tensor(d[f'x{case}'],device='cuda'));v.copy_(torch.tensor(d[f'v{case}'],device='cuda'));up.copy_(torch.tensor(d[f'up{case}'],device='cuda'))
                    graph.replay();sync()
                    wants=[d[f'y{case}']] if name=='forward' else [d[f'y{case}']]+[d[f'g{case}_{i}'] for i in range(len(params)+1)]
                    post[f'{name}_case{case}']=[compare(a.detach().cpu().numpy(),b,double=args.op=='laplacian64') for a,b in zip(outputs,wants)]
            else:
                with torch.no_grad():
                    for a,b in zip(params,arrays):a.copy_(torch.tensor(b,device='cuda'))
                graph.replay();sync()
                post['update']=[compare(a.detach().cpu().numpy(),b-LR*d[f'g0_{i+1}']) for i,(a,b) in enumerate(zip(params,arrays))]
            del graph,outputs
        except Exception:captures[name]=dict(passed=False,failure=traceback.format_exc())
        with torch.no_grad():
            for a,b in zip(params,arrays):a.copy_(torch.tensor(b,device='cuda'))
    return dict(upload_seconds=upload,checks_before_timing=checks,capture=captures,checks_retained_runner=post,timings=timings,
        memory=dict(metric='PyTorch CUDA caching allocator; distinct from tinygrad GlobalCounters',before=before,
            allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
            scope='operator segment in isolated engine/case/session process including setup, correctness, eager and captured replay; reset peak and baseline per segment'),
        torch_device=torch.cuda.get_device_name(),tf32=False)


def run_tinygrad(p,m,d,arrays,args):
    from tinygrad import Tensor,TinyJit,Device
    from tinygrad.helpers import GlobalCounters
    from tinygrad.runtime.ops_cuda import cu_time_execution
    sync=Device['CUDA'].synchronize
    before=GlobalCounters.mem_used;start=time.perf_counter()
    f,params=tinygrad_function(p,m,args.op,args.channels,'CUDA',arrays)
    x=Tensor(d['x0'].copy(),device='CUDA').realize();v=Tensor(d['v0'].copy(),device='CUDA').realize();up=Tensor(d['up0'].copy(),device='CUDA').realize()
    sync();upload=time.perf_counter()-start
    def load(case):
        x.assign(Tensor(d[f'x{case}'].copy(),device='CUDA')).realize()
        v.assign(Tensor(d[f'v{case}'].copy(),device='CUDA')).realize()
        up.assign(Tensor(d[f'up{case}'].copy(),device='CUDA')).realize();sync()
    def forward(x,v,up):return f(x,v).realize()
    def vjp(x,v,up):return tinygrad_vjp_bundle(f,x,v,up,params)
    checks={}
    for case in range(3):
        load(case);checks[f'case{case}']=[compare(forward(x,v,up).numpy(),d[f'y{case}'],double=args.op=='laplacian64')]
        gradients=vjp(x,v,up)[1:]
        for i,g in enumerate(gradients):checks[f'case{case}'].append(compare(g.numpy(),d[f'g{case}_{i}'],double=args.op=='laplacian64'))
        np.testing.assert_array_equal(gradients[0].numpy()[~d[f'v{case}']],0)
    load(0);functions={'forward':forward,'vjp':vjp}
    gradients=[Tensor(d[f'g0_{i+1}'].copy(),device='CUDA').realize() for i in range(len(params))]
    if params:
        def update(x,v,up):
            result=tuple(p.assign(p-LR*g) for p,g in zip(params,gradients))
            Tensor.realize(*result)
            return result
        for i,a in enumerate(update(x,v,up)):compare(a.numpy(),arrays[i]-LR*d[f'g0_{i+1}'])
        for a,b in zip(params,arrays):a.assign(Tensor(b,device='CUDA')).realize()
        functions['update']=update
    timings={};captures={};post={}
    for name,fn in functions.items():
        jit=TinyJit(fn);start=time.perf_counter()
        for _ in range(3):jit(x,v,up)
        sync();captures[name]=dict(seconds=time.perf_counter()-start,passed=True)
        for a,b in zip(params,arrays):a.assign(Tensor(b,device='CUDA')).realize()
        timings[name+'_tinyjit']=measure(lambda:jit(x,v,up),sync,lambda fn:cu_time_execution(fn,enable=True)*1000.)
        if name!='update':
            for case in (1,2,0):
                load(case);outputs=jit(x,v,up)
                outputs=[outputs] if name=='forward' else list(outputs)
                wants=[d[f'y{case}']] if name=='forward' else [d[f'y{case}']]+[d[f'g{case}_{i}'] for i in range(len(params)+1)]
                post[f'{name}_case{case}']=[compare(a.numpy(),b,double=args.op=='laplacian64') for a,b in zip(outputs,wants)]
        else:
            for a,b in zip(params,arrays):a.assign(Tensor(b,device='CUDA')).realize()
            outputs=jit(x,v,up)
            post['update']=[compare(a.numpy(),b-LR*d[f'g0_{i+1}']) for i,(a,b) in enumerate(zip(outputs,arrays))]
        for a,b in zip(params,arrays):a.assign(Tensor(b,device='CUDA')).realize()
    return dict(upload_seconds=upload,checks_before_timing=checks,capture=captures,checks_retained_runner=post,timings=timings,
        memory=dict(metric='tinygrad GlobalCounters current live buffer bytes; not allocator peak/reserved bytes',before=before,after=GlobalCounters.mem_used),
        renderer=str(Device['CUDA'].renderer.target))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='stage',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--native',type=Path,required=True);prep.add_argument('--levels',type=int,nargs='+',default=[2,3,4])
    execute=sub.add_parser('run');execute.add_argument('--exclusive-gpu-window',action='store_true')
    execute.add_argument('--engine',choices=['torch','tinygrad'],required=True);execute.add_argument('--case',required=True)
    execute.add_argument('--op',choices=['mean','neighbor','composition','laplacian','laplacian64'],required=True)
    execute.add_argument('--channels',type=int,default=16);execute.add_argument('--session',type=int,default=1)
    batch=sub.add_parser('batch');batch.add_argument('--exclusive-gpu-window',action='store_true',required=True)
    batch.add_argument('--engine',choices=['torch','tinygrad'],required=True);batch.add_argument('--case',required=True)
    batch.add_argument('--session',type=int,default=1);batch.add_argument('--ops',nargs='+',default=['mean','neighbor','composition','laplacian','laplacian64'])
    args=parser.parse_args()
    if args.stage=='prepare':prepare(args);return 0
    if args.stage=='batch':
        failed=False
        for channels in ([16,64] if args.case in ('whole-l3','patch128-l4') else [16]):
            for op in args.ops:
                if not (HERE/'cases'/args.case/f'{op}-c{channels}.npz').exists():continue
                failed=bool(run(SimpleNamespace(**{**vars(args),'channels':channels,'op':op}))) or failed
                gc.collect()
                if args.engine=='torch':
                    import torch
                    torch.cuda.empty_cache()
                else:
                    from tinygrad import Device
                    Device['CUDA'].allocator.free_cache()
        return int(failed)
    return run(args)


if __name__=='__main__':sys.exit(main())
