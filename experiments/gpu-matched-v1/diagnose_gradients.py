"""Post-matrix diagnostics only; never changes the frozen timing gate.

Compare the same frozen FP32 arrays/upstream against FP64 exact-erf equations,
FP64 independently transcribed tinygrad-0.14 polynomial-erf equations, and an
explicit NumPy neighbor-weight derivative. No timing acceptance is implied.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from benchmark import HERE,ROOT,host_topology,torch_function,tinygrad_function
from torch_reference import OrderedReference


def polynomial_gelu(x):
    u=x/math.sqrt(2.);t=1./(1.+.3275911*u.abs())
    polynomial=((((1.061405429*t-1.453152027)*t+1.421413741)*t-.284496736)*t+.254829592)
    erf=u.sign()*(1.-t*polynomial*(-u.square()).exp())
    return .5*x*(1.+erf)


class DoubleReference(OrderedReference):
    def messages(self,name,x,visible,slot_mask=None,*,area=True):
        t=self.tables[name]
        valid=t['mask'][None].expand(x.shape[0],-1,-1)
        if visible is not None:valid=valid & visible[:,t['indices']]
        if slot_mask is not None:valid=valid & slot_mask
        safe=torch.where(valid[:,:,:,None],x[:,t['indices']],0.)
        coefficient=t['weights'].to(x.dtype)[None] if area else torch.ones((),dtype=x.dtype,device=x.device)
        weights=torch.where(valid,coefficient,0.)
        total=weights.sum(2,keepdim=True)
        return safe*(weights/torch.where(total>0,total,1.))[:,:,:,None]


class PolynomialReference(DoubleReference):
    def neighbor(self,x,visible,params,slot_mask=None):
        ring=self.messages('neighbor',x,visible,slot_mask,area=False)
        prev,nxt,mask=self.adjacent(ring,self.tables['neighbor']['degrees'])
        return torch.where(mask,polynomial_gelu(ring@params[0][0]+(prev+nxt)@params[0][1]),0.).sum(2)

    def child(self,x,visible,params,slot_mask=None):
        cw,cb,sw,sb=params;msg=self.messages('child',x,visible,slot_mask)
        y=msg[:,:,0]@cw+cb
        if msg.shape[2]==1:return y
        sides=msg[:,:,1:];prev,nxt,mask=self.adjacent(sides,self.tables['child']['degrees']-1)
        return y+torch.where(mask,polynomial_gelu(torch.cat((prev,sides,nxt),-1)@sw+sb),0.).sum(2)


def double_function(p,m,op,channels,params,polynomial=False):
    ref=(PolynomialReference if polynomial else DoubleReference)(p.children,p.parents,p.neighbors,device='cpu')
    ci=torch.tensor(p.select_children.csr_indices.copy().astype(np.int64))
    ni=torch.tensor(p.select_neighbors.csr_indices.copy().astype(np.int64))
    if op=='neighbor':return lambda x,v:ref.neighbor(x[:,ni],v[:,ni],params)
    if op=='composition':
        def call(x,v):
            coarse=ref.child(x[:,ci],v[:,ci],params[:4])
            return ref.parent(coarse,None,params[4:5])+ref.prefix(coarse,None,[])+ref.neighbor(x[:,ni],v[:,ni],params[5:6])
        return call
    return torch_function(p,m,op,channels,'cpu',params)


def numpy_neighbor_weight(p,x,visible,weight,upstream,*,polynomial=False):
    """Explicit analytic shared-weight gradient, independently of autograd."""
    graph=p.neighbors
    x=x[:,p.select_neighbors.csr_indices,:].astype(np.float64)
    visible=visible[:,p.select_neighbors.csr_indices]
    indices=graph.indices[:,1:]
    width=indices.shape[1]
    ring_mask=np.arange(width)[None,:]<graph.degrees[:,None]
    valid=ring_mask[None]&visible[:,indices]
    count=valid.sum(2,keepdims=True)
    ring=np.where(valid[:,:,:,None],x[:,indices],0.)/np.maximum(count,1)[:,:,:,None]
    previous=np.zeros_like(ring);following=np.zeros_like(ring)
    for row,degree in enumerate(graph.degrees):
        previous[:,row,:degree]=np.roll(ring[:,row,:degree],1,axis=1)
        following[:,row,:degree]=np.roll(ring[:,row,:degree],-1,axis=1)
    z=ring@weight[0].astype(np.float64)+(previous+following)@weight[1].astype(np.float64)
    if polynomial:
        u=z/math.sqrt(2.);a=np.abs(u);t=1./(1.+.3275911*a)
        coefficients=np.array([0.,.254829592,-.284496736,1.421413741,-1.453152027,1.061405429])
        q=np.polynomial.polynomial.polyval(t,coefficients)
        dq=np.polynomial.polynomial.polyval(t,np.arange(1,6)*coefficients[1:])
        exponential=np.exp(-u*u)
        erf=np.sign(u)*(1.-q*exponential)
        derivative_erf=exponential*(2*a*q+.3275911*t*t*dq)
        derivative=.5*(1.+erf)+.5*z*derivative_erf/math.sqrt(2.)
    else:
        erf=np.vectorize(math.erf,otypes=[np.float64])(z/math.sqrt(2.))
        derivative=.5*(1.+erf)+z*np.exp(-.5*z*z)/math.sqrt(2*math.pi)
    dz=upstream.astype(np.float64)[:,:,None,:]*derivative*ring_mask[None,:,:,None]
    flat=dz.reshape(-1,dz.shape[-1])
    return np.stack((ring.reshape(-1,ring.shape[-1]).T@flat,(previous+following).reshape(-1,ring.shape[-1]).T@flat))


def errors(actual,want):
    delta=np.asarray(actual,dtype=np.float64)-np.asarray(want,dtype=np.float64)
    return dict(max_absolute=float(np.max(np.abs(delta))),l2_relative=float(np.linalg.norm(delta)/max(np.linalg.norm(want),1e-30)),
        max_normalized_by_global_scale=float(np.max(np.abs(delta))/max(np.max(np.abs(want)),1e-30)),
        strict_rev2_violations=int(np.count_nonzero(np.abs(delta)>3e-5+3e-5*np.abs(want))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',required=True);parser.add_argument('--op',required=True)
    parser.add_argument('--channels',type=int,required=True);parser.add_argument('--engine',choices=['torch','tinygrad'],required=True)
    parser.add_argument('--exclusive-gpu-window',action='store_true',required=True)
    args=parser.parse_args();torch.set_num_threads(1)
    folder=HERE/'cases'/args.case;p,m=host_topology(folder)
    source=folder/f'{args.op}-c{args.channels}.npz';d=np.load(source,allow_pickle=False)
    arrays=[d[f'p{i}'].copy() for i in range(6) if f'p{i}' in d]
    result=dict(case=args.case,op=args.op,channels=args.channels,engine=args.engine,
        fixture_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),cases=[],scope='diagnostic only; frozen gate not relaxed; no timings')
    raw={}
    if args.engine=='tinygrad':
        from tinygrad import Tensor
        f,gparams=tinygrad_function(p,m,args.op,args.channels,'CUDA',arrays)
    else:
        torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
        gparams=[torch.tensor(a,device='cuda',requires_grad=True) for a in arrays]
        f=torch_function(p,m,args.op,args.channels,'cuda',gparams)
    for case in range(3):
        doubles=[]
        for polynomial in (False,True):
            params=[torch.tensor(a.astype(np.float64),requires_grad=True) for a in arrays]
            dx=torch.tensor(d[f'x{case}'].astype(np.float64),requires_grad=True)
            forward=double_function(p,m,args.op,args.channels,params,polynomial)
            y=forward(dx,torch.tensor(d[f'v{case}']))
            gradients=torch.autograd.grad(y,[dx]+params,torch.tensor(d[f'up{case}'].astype(np.float64)))
            doubles.append([g.detach().numpy() for g in gradients])
        exact,poly=doubles
        if args.engine=='tinygrad':
            gx=Tensor(d[f'x{case}'].copy(),device='CUDA');gv=Tensor(d[f'v{case}'].copy(),device='CUDA')
            gradients=f(gx,gv).gradient(gx,*gparams,gradient=Tensor(d[f'up{case}'].copy(),device='CUDA'))
            actual=[g.numpy() for g in gradients]
        else:
            gx=torch.tensor(d[f'x{case}'],device='cuda',requires_grad=True);gv=torch.tensor(d[f'v{case}'],device='cuda')
            actual=[g.detach().cpu().numpy() for g in torch.autograd.grad(f(gx,gv),[gx]+gparams,torch.tensor(d[f'up{case}'],device='cuda'))]
        row=dict(case=case,derivatives=[])
        for i,(gpu,ex,po) in enumerate(zip(actual,exact,poly)):
            cpu=d[f'g{case}_{i}']
            row['derivatives'].append(dict(index=i,shape=list(gpu.shape),gpu_vs_exact_fp64=errors(gpu,ex),gpu_vs_polynomial_fp64=errors(gpu,po),
                original_cpu_fp32_vs_exact_fp64=errors(cpu,ex),polynomial_vs_exact_fp64=errors(po,ex),gpu_vs_original_cpu_fp32=errors(gpu,cpu)))
            if i>0:
                for prefix,a in [('gpu',gpu),('exact64',ex),('polynomial64',po),('cpu32',cpu)]:raw[f'{prefix}_case{case}_g{i}']=a
        if args.op in ('neighbor','composition'):
            index=1 if args.op=='neighbor' else 6
            for polynomial in (False,True):
                wanted=poly[index] if polynomial else exact[index]
                explicit=numpy_neighbor_weight(p,d[f'x{case}'],d[f'v{case}'],arrays[-1],d[f'up{case}'],polynomial=polynomial)
                row['numpy_polynomial' if polynomial else 'numpy_exact']=errors(explicit,wanted)
                np.testing.assert_allclose(explicit,wanted,atol=2e-10,rtol=2e-10)
        result['cases'].append(row)
    target=HERE/'diagnostics'/f'{args.case}-{args.op}-c{args.channels}-{args.engine}'
    target.parent.mkdir(exist_ok=True)
    np.savez_compressed(str(target)+'.npz',**raw)
    result['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    Path(str(target)+'.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(output=str(target)+'.json',case_count=len(result['cases'])),indent=2))


if __name__=='__main__':main()
