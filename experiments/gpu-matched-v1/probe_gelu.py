"""Check the pinned numerical erf/GELU formula and its zero derivatives."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from tinygrad import Tensor
import tinygrad.mixin.elementwise as elementwise

HERE=Path(__file__).resolve().parent
xs=np.array([-6.,-3.,-1.,-.1,-1e-7,0.,1e-7,.1,1.,3.,6.],np.float64)
x=Tensor(xs,device='CPU')
y=x.gelu(approximate='none');dy=y.gradient(x,gradient=Tensor(np.ones_like(xs),device='CPU'))[0]
erf=x.erf();derf=erf.gradient(x,gradient=Tensor(np.ones_like(xs),device='CPU'))[0]
Tensor.realize(y,dy,erf,derf)
tx=torch.tensor(xs,requires_grad=True);ty=torch.nn.functional.gelu(tx,approximate='none')
td=torch.autograd.grad(ty,tx,torch.ones_like(tx))[0]
rows=[dict(x=float(a),tinygrad_gelu=float(b),fp64_erf_form_gelu=float(c),tinygrad_gelu_vjp=float(d),
    fp64_erf_form_vjp=float(e),tinygrad_erf_vjp=float(f),ideal_erf_derivative=2/math.sqrt(math.pi)*math.exp(-a*a))
    for a,b,c,d,e,f in zip(xs,y.numpy(),ty.detach().numpy(),dy.numpy(),td.numpy(),derf.numpy())]
assert rows[5]['tinygrad_gelu_vjp']==.5
assert rows[5]['tinygrad_erf_vjp']==0.
record=dict(device='CPU',dtype='float64',rows=rows,
    interpretation='Pinned polynomial-erf autodiff has zero erf derivative at0; the GELU derivative remains1/2 there because its erf-derivative term is multiplied by x. Mathematical ideal and numerical implementation are distinct.',
    dependency_source_sha256=hashlib.sha256(Path(elementwise.__file__).read_bytes()).hexdigest())
(HERE/'gelu-implementation-probe.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
