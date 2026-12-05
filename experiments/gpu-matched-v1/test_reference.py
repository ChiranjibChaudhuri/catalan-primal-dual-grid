"""CPU checks for the independent GPU reference; no CUDA initialization."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'gpu'))
sys.path.insert(0,str(ROOT/'gpu/tests'))


class ReferenceTests(unittest.TestCase):
    def test_vjp_bundle_retains_forward_and_every_derivative(self):
        import torch
        from tinygrad import Tensor
        from benchmark import torch_vjp_bundle,tinygrad_vjp_bundle
        x=np.array([[[2.,3.]]],np.float32);w=np.array([4.,5.],np.float32)
        tx=torch.tensor(x,requires_grad=True);tw=torch.tensor(w,requires_grad=True)
        torch_values=torch_vjp_bundle(lambda x,v:x*tw,tx,None,torch.ones_like(tx),[tw])
        gx=Tensor(x,device='CPU');gw=Tensor(w,device='CPU')
        tiny_values=tinygrad_vjp_bundle(lambda x,v:x*gw,gx,None,Tensor(np.ones_like(x),device='CPU'),[gw])
        for values in (torch_values,tiny_values):self.assertEqual(len(values),3)
        for actual,want in zip(torch_values,(x*w,np.broadcast_to(w,x.shape),x.sum((0,1)))):
            np.testing.assert_array_equal(actual.detach().numpy(),want)
        for actual,want in zip(tiny_values,(x*w,np.broadcast_to(w,x.shape),x.sum((0,1)))):
            np.testing.assert_array_equal(actual.numpy(),want)

    def test_all_sixteen_actual_source_forward_and_gradient_cases(self):
        import torch
        from torch_reference import OrderedReference
        from test_model_ops import make_topologies
        torch.set_num_threads(1)
        errors={}
        with np.load(ROOT/'experiments/model-equivalence-v0.7/model-reference.npz',allow_pickle=False) as d:
            child,parent,graph=make_topologies(d)
            ref=OrderedReference(child,parent,graph,device='cpu')
            for mode in ('visible','hidden_nan','all_hidden','slot_hidden'):
                for op in ('neighbor','child','parent','prefix'):
                    key=f'{op}_{mode}'
                    x=torch.tensor(d[key+'_x'],requires_grad=True)
                    v=torch.tensor(d[key+'_visibility'])
                    s=torch.tensor(d[key+'_slot_mask'])
                    arrays={'neighbor':[d['neighbor_weight']],
                        'child':[d[n] for n in ('center_weight','center_bias','side_weight','side_bias')],
                        'parent':[d['parent_weight']], 'prefix':[]}[op]
                    p=[torch.tensor(a,requires_grad=True) for a in arrays]
                    y=getattr(ref,op)(x,v,p,s)
                    grads=torch.autograd.grad(y,[x]+p,torch.tensor(d[key+'_up']))
                    names=('_dw',) if op in ('neighbor','parent') else tuple('_d'+n for n in ('center_weight','center_bias','side_weight','side_bias')) if op=='child' else ()
                    wants=[d[key+'_dx']]+[d[key+n] for n in names]
                    np.testing.assert_allclose(y.detach().numpy(),d[key+'_y'],atol=3e-5,rtol=3e-5)
                    errors[key]={'forward':float(np.max(np.abs(y.detach().numpy()-d[key+'_y']))),'gradients':[]}
                    for actual,want in zip(grads,wants):
                        a=actual.numpy()
                        self.assertTrue(np.isfinite(a).all(),key)
                        np.testing.assert_allclose(a,want,atol=3e-5,rtol=3e-5)
                        errors[key]['gradients'].append(float(np.max(np.abs(a-want))))
                    np.testing.assert_array_equal(grads[0].numpy()[~d[key+'_visibility']],0)
        self.assertEqual(len(errors),16)
        (Path(__file__).resolve().parent/'reference-fixture-check.json').write_text(json.dumps(errors,indent=2)+'\n')


if __name__=='__main__':unittest.main(verbosity=2)
