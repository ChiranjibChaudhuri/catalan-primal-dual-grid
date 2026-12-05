import sys, json, subprocess, copy
from pathlib import Path
import numpy as np
from tinygrad import Tensor, Device
from catalan_dggs_gpu import Stencil, HexConv, HexDepthwiseConv
from catalan_dggs_gpu.reference import reference_forward
root=Path.cwd()
doc=json.loads(subprocess.check_output([str(root/'target/debug/mbd.exe'),'--family','hex','stencil','1']))
s=Stencil.from_document(doc)
rng=np.random.default_rng(123)
for dtype in ['float32','float16']:
 for mode in ['isotropic','directional']:
  for dw in [False,True]:
   for strat in (['fused'] if dw else ['packed','split']):
    layer=HexDepthwiseConv(s,3,mode=mode,dtype=dtype) if dw else HexConv(s,3,5,mode=mode,dtype=dtype)
    run=layer.compiled(strat)
    host=rng.normal(size=(2,32,3)).astype(dtype)
    x=Tensor(host,device='CUDA').realize()
    for _ in range(4): run(x).realize()
    w=(layer.weight.numpy()*2+0.5).astype(dtype)
    b=layer.bias.numpy()+0.75
    layer.weight.assign(Tensor(w,device='CUDA')).realize()
    layer.bias.assign(Tensor(b,device='CUDA')).realize()
    host2=(host+0.3).astype(dtype)
    y=run(Tensor(host2,device='CUDA').realize()).numpy()
    exp=reference_forward(s,host2,w,b,mode=mode,depthwise=dw)
    err=np.max(np.abs(y-exp))
    print('mutation',dtype,mode,dw,strat,float(err),flush=True)
    np.testing.assert_allclose(y,exp,atol=.02 if dtype=='float16' else 1e-4,rtol=.02 if dtype=='float16' else 1e-4)
# Padded NaN and unused-input gradient exactly zero under every strategy.
pdoc=dict(schema='catalan-hex-stencil-v1',layout='center-plus-native-neighbor-slots-v1',configuration='0'*64,level=0,inputRanks=[str(i) for i in range(8)],outputRanks=['0'],indices=[[0,1,2,3,4,5,6]],degrees=[5])
ps=Stencil.from_document(pdoc)
for dtype in ['float32','float16']:
 for mode in ['isotropic','directional']:
  for dw in [False,True]:
   layer=HexDepthwiseConv(ps,3,mode=mode,dtype=dtype) if dw else HexConv(ps,3,5,mode=mode,dtype=dtype)
   host=np.ones((2,8,3),dtype=dtype);host[:,6,:]=np.nan;host[:,7,:]=np.inf
   x=Tensor(host,device='CUDA').realize()
   for strat in layer.strategies:
    y=layer(x,strategy=strat)
    dx,dwgt=y.sum().gradient(x,layer.weight)
    assert np.isfinite(y.numpy()).all()
    assert np.isfinite(dwgt.numpy()).all()
    np.testing.assert_array_equal(dx.numpy()[:,6:,:],0)
print('ALL PROBES PASS',flush=True)
