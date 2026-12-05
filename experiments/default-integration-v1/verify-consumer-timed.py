"""Bounded existing-model verification; never opens source rasters or trains a product."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from dggs_jepa.catalan_provider import NativeCatalan
from dggs_jepa.catalan_model import CatalanPilotModel
from dggs_jepa.pilot_model import set_residual_scale,enable_lifting_readout,enable_direct_coarse,normalize_readout
from dggs_jepa.losses import sigreg
from dggs_jepa.ema import update_teacher


def error(a,b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return float((a-b).detach().abs().max())


def verify(provider,device,partial):
    torch.manual_seed(681)
    # Two selected native targets also satisfy the existing SIGReg N>=2 rule.
    zones=[f'mbd1.{provider.configuration}.h4.3.{rank}' for rank in (0,12)] if partial else None
    graph=provider.graph(3 if partial else 1,zones,residual_support=True)
    models=[]
    for backend in ('torch','tinygrad'):
        model=CatalanPilotModel(graph,3,8,2,4,backend=backend)
        normalize_readout(model);set_residual_scale(model,torch.tensor([.5,1.,2.]))
        enable_lifting_readout(model,protected_dims=2);enable_direct_coarse(model)
        models.append(model.to(device))
    models[1].load_state_dict(models[0].state_dict())
    values=torch.randn(len(graph.fine_input_ids),3,device=device)
    visible=torch.arange(len(values),device=device)%3!=0
    present=torch.ones_like(values,dtype=torch.bool);present[::4,1]=False
    valid=visible[:,None]&present
    inputs=[values.clone().requires_grad_() for _ in models]
    outputs=[m(torch.where(valid,x,float('nan')),visible,present,return_hierarchy=True) for m,x in zip(models,inputs)]
    checks={key:error(outputs[0][key],outputs[1][key]) for key in outputs[0]}
    for key in outputs[0]:torch.testing.assert_close(outputs[0][key],outputs[1][key],atol=5e-5,rtol=5e-5)
    gradient=torch.randn_like(outputs[0]['embedding'])
    for result in outputs:result['embedding'].backward(gradient)
    checks['input_gradient']=error(inputs[0].grad,inputs[1].grad)
    torch.testing.assert_close(inputs[0].grad,inputs[1].grad,atol=5e-5,rtol=5e-5)
    parameter_errors={}
    for (name,p),(other,q) in zip(models[0].named_parameters(),models[1].named_parameters()):
        assert name==other and (p.grad is None)==(q.grad is None),name
        if p.grad is not None:
            torch.testing.assert_close(p.grad,q.grad,atol=5e-5,rtol=5e-5)
            parameter_errors[name]=error(p.grad,q.grad)
    assert all(torch.count_nonzero(x.grad[~valid])==0 for x in inputs)
    student=models[1];teacher=copy.deepcopy(models[0])
    # Cached runtime layer objects are not part of weights/checkpoints.
    optimizer=torch.optim.AdamW(student.parameters(),lr=1e-3)
    result=student(torch.where(valid,values,float('nan')),visible,present,return_hierarchy=True)
    target=teacher(values,torch.ones_like(visible),present,return_hierarchy=True)['fine'].detach()
    directions=torch.randn(8,4,device=device)
    loss=(student.predictor(result['fine'])-target).square().mean()+.01*sigreg(result['embedding'],directions)
    optimizer.zero_grad();loss.backward();optimizer.step();update_teacher(teacher,student,.9)
    assert torch.isfinite(loss) and all(torch.isfinite(p).all() for p in student.parameters())
    # Both measured backends start from the identical updated parameter state.
    models[0].load_state_dict(student.state_dict())
    initial=copy.deepcopy(student.state_dict())
    timings=[]
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    # Actual public consumer path, including bridge copies/synchronization.
    for backend,model in zip(('torch','tinygrad'),models):
        for scope in ('forward','forward_backward','adamw_update'):
            model.load_state_dict(initial)
            opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
            def run():
                model.zero_grad(set_to_none=True)
                if scope=='forward':
                    with torch.no_grad():model(values,visible,present,return_hierarchy=True)
                else:
                    out=model(values,visible,present,return_hierarchy=True)['embedding']
                    out.square().mean().backward()
                    if scope=='adamw_update':opt.step()
            for _ in range(2):run();sync()
            samples=[]
            for _ in range(5):
                sync();start=time.perf_counter_ns();run();sync();samples.append((time.perf_counter_ns()-start)/1e6)
            timings.append({'backend':backend,'scope':scope,'samples_ms':samples,'median_ms':statistics.median(samples)})
    return {'configuration':graph.configuration,'fine_inputs':len(graph.fine_input_ids),'fine_outputs':len(graph.fine_output_ids),
            'coarse_tokens':len(graph.coarse_ids),'extra_residual_closure':partial,'forward_and_dx_max_errors':checks,
            'parameter_gradient_max_errors':parameter_errors,'loss_after_native_model_composition':float(loss.detach()),
            'hidden_gradients_exactly_zero':True,'adamw_ema_step_passed':True,'timings':timings}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,required=True);parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu');parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    tinygrad_version=importlib.metadata.version('tinygrad')
    if tinygrad_version!='0.14.0':raise ValueError('verification requires tinygrad==0.14.0')
    provider=NativeCatalan(args.native,args.snapshot)
    result={'schema':'catalan-consumer-integration-v1','device':args.device,'python':platform.python_version(),
            'torch':torch.__version__,'tinygrad':tinygrad_version,'numpy':__import__('numpy').__version__,
            'gpu_name':torch.cuda.get_device_name() if args.device=='cuda' else None,
            'torch_cuda':torch.version.cuda,'float32_matmul_precision':torch.get_float32_matmul_precision(),
            'native_sha256':hashlib.sha256(args.native.read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'snapshot_sha256':hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),
            'scope':'bounded existing pilot on deterministic synthetic features; no raster extraction or scientific accuracy claim',
            'timing_scope':'synchronized host wall, eager public model including bridge copies; two warmups/five trials; no_grad forward, square-mean loss plus backward, or that loss/backward plus AdamW; optimizer construction excluded',
            'cases':[verify(provider,args.device,partial) for partial in (False,True)]}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'cases':len(result['cases']),'passed':True}))


if __name__=='__main__':main()
