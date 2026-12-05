"""Cross-runtime first-order autograd, including realized-forward VJPs."""
import os
import numpy as np
import pytest
torch=pytest.importorskip('torch')
pytest.importorskip('tinygrad')
from catalan_dggs_gpu.torch_bridge import torch_apply,runtime_call


class Linear:
    def __init__(self):self.weight=None
    def __call__(self,x,visible):return (x@self.weight).gelu(approximate='none')


class Promoted:
    def __call__(self,x,visible):
        from tinygrad import dtypes
        return x.cast(dtypes.float32).square()


def test_bridge_numerically_casts_promoted_output_to_input_dtype():
    device=os.environ.get('BRIDGE_TEST_DEVICE','cpu')
    x=torch.tensor([[[.3,-.6,1.2]]],dtype=torch.float16,device=device,requires_grad=True)
    y=torch_apply(Promoted(),x)
    expected=x.float().square().half()
    assert y.dtype==x.dtype
    torch.testing.assert_close(y,expected,atol=1e-3,rtol=1e-3)
    actual=torch.autograd.grad(y,x,torch.ones_like(y))[0]
    target=torch.autograd.grad(expected,x,torch.ones_like(expected))[0]
    torch.testing.assert_close(actual,target,atol=1e-3,rtol=1e-3)


def test_bridge_realized_linear_forward_and_vjp():
    device=os.environ.get('BRIDGE_TEST_DEVICE','cpu')
    torch.set_num_threads(1);torch.manual_seed(9)
    x=torch.randn(1,13,3,device=device,requires_grad=True)
    w=torch.randn(3,4,device=device,requires_grad=True)
    a=torch.nn.functional.gelu(x@w,approximate='none');up=torch.randn_like(a)
    expected=torch.autograd.grad(a,(x,w),up)
    layer=Linear()
    b=torch_apply(layer,x,parameters=(w,),parameter_names=('weight',))
    actual=torch.autograd.grad(b,(x,w),up,retain_graph=True)
    torch.testing.assert_close(b,a,atol=3e-6,rtol=3e-6)
    for p,q in zip(actual,expected):torch.testing.assert_close(p,q,atol=3e-6,rtol=3e-6)
    repeated=torch.autograd.grad(b,(x,w),up*2)
    for p,q in zip(repeated,expected):torch.testing.assert_close(p,2*q,atol=6e-6,rtol=3e-6)
    with pytest.raises(ValueError,match='binding names/order must remain fixed'):torch_apply(layer,x)


def test_bridge_saved_parameter_version_is_checked():
    device=os.environ.get('BRIDGE_TEST_DEVICE','cpu')
    x=torch.ones(1,2,3,device=device,requires_grad=True)
    w=torch.ones(3,2,device=device,requires_grad=True)
    y=torch_apply(Linear(),x,parameters=(w,),parameter_names=('weight',))
    with torch.no_grad():w.add_(1)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):y.sum().backward()


@pytest.mark.parametrize('kind',['neighbor','child','parent','prefix'])
def test_bridge_ordered_operator_matches_independent_torch(kind):
    from pathlib import Path
    from test_model_ops import make_layers
    root=Path(__file__).resolve().parents[2]
    names={'neighbor':('weight',),'child':('center_weight','center_bias','side_weight','side_bias'),
           'parent':('weight',),'prefix':()}[kind]
    labels={'neighbor':('dw',),'child':('dcenter_weight','dcenter_bias','dside_weight','dside_bias'),
            'parent':('dw',),'prefix':()}[kind]
    device=os.environ.get('BRIDGE_TEST_DEVICE','cpu')
    with np.load(root/'experiments/model-equivalence-v0.7/model-reference.npz',allow_pickle=False) as data:
        layer=runtime_call(make_layers,data)[kind]
        parameters=tuple(torch.tensor(runtime_call(lambda name=name:getattr(layer,name).numpy()),device=device,requires_grad=True) for name in names)
        key=kind+'_hidden_nan'
        x=torch.tensor(data[key+'_x'],device=device,requires_grad=True)
        visible=torch.tensor(data[key+'_visibility'],device=device)
        y=torch_apply(layer,x,visible,parameters=parameters,parameter_names=names)
        actual=torch.autograd.grad(y,(x,*parameters),torch.tensor(data[key+'_up'],device=device))
        np.testing.assert_allclose(y.detach().cpu().numpy(),data[key+'_y'],atol=3e-5,rtol=3e-5)
        for value,label in zip(actual,('dx',*labels)):
            np.testing.assert_allclose(value.cpu().numpy(),data[key+'_'+label],atol=3e-5,rtol=3e-5)
