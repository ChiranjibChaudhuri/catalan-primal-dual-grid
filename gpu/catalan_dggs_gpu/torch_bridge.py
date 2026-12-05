"""First-order PyTorch autograd adapter for optional tinygrad operators.

CPU tensors borrow live host storage. CUDA tensors use explicit device-to-device
copies between PyTorch's primary context and tinygrad's private context, with
synchronization and caller-context restoration. There is no host feature copy
on CUDA and no mutation of installed runtimes or global context configuration.
Copy/synchronization costs must be included in consumer performance results.
"""
import ctypes
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import inspect
import threading
import os
import torch
from torch.autograd.function import once_differentiable

_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='catalan-tinygrad')
_owner=threading.local()
_process=os.getpid()


def runtime_call(function,*args,**kwargs):
    """Run all tinygrad construction/compute on its single owning thread.

    tinygrad 0.14's process-global SQLite compiler cache is thread-affine. A
    consumer process must initialize/use tinygrad through this function rather
    than mixing a separate main-thread tinygrad runtime with the adapter.
    """
    if os.getpid()!=_process:raise RuntimeError('initialize the tinygrad bridge in a fresh spawned process, not a forked runtime')
    if getattr(_owner,'active',False):return function(*args,**kwargs)
    def invoke():
        _owner.active=True
        return function(*args,**kwargs)
    return _executor.submit(invoke).result()


def _types():
    from tinygrad import dtypes
    return {torch.float16:dtypes.float16,torch.bfloat16:dtypes.bfloat16,
            torch.float32:dtypes.float32,torch.float64:dtypes.float64,torch.bool:dtypes.bool}


@contextmanager
def _context(device):
    if device.type!='cuda':
        yield
        return
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    saved=cuda.CUcontext();check(cuda.cuCtxGetCurrent(ctypes.byref(saved)))
    try:yield
    finally:check(cuda.cuCtxSetCurrent(saved))


def _pointer_context(pointer):
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    context=cuda.CUcontext()
    check(cuda.cuPointerGetAttribute(ctypes.byref(context),cuda.CU_POINTER_ATTRIBUTE_CONTEXT,cuda.CUdeviceptr(pointer)))
    return context


@contextmanager
def _torch_primary(device):
    """Torch allocations/copies must run in its primary context, even mid-call."""
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    saved=cuda.CUcontext();primary=cuda.CUcontext();ordinal=device.index or 0
    check(cuda.cuCtxGetCurrent(ctypes.byref(saved)))
    check(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(primary),ordinal))
    try:
        check(cuda.cuCtxSetCurrent(primary))
        yield
    finally:
        check(cuda.cuCtxSetCurrent(saved))
        check(cuda.cuDevicePrimaryCtxRelease_v2(ordinal))


def _from_torch(value,keep):
    from tinygrad import Tensor,Device
    if not isinstance(value,torch.Tensor) or value.dtype not in _types() or value.device.type not in ('cpu','cuda'):
        raise ValueError('unsupported bridge device/dtype')
    dtype=_types()[value.dtype]
    if value.device.type=='cpu':
        source=value.detach().contiguous();keep.append(source)
        if source.numel()==0:return Tensor.empty(*source.shape,device='CPU',dtype=dtype)
        return Tensor.from_blob(source.data_ptr(),tuple(source.shape),device='CPU',dtype=dtype)
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    with _torch_primary(value.device):
        source=value.detach().contiguous();keep.append(source)
        torch.cuda.synchronize(source.device)
    device='CUDA' if (source.device.index or 0)==0 else f'CUDA:{source.device.index}'
    result=Tensor.empty(*source.shape,device=device,dtype=dtype).realize()
    if source.numel()==0:return result
    # EMPTY realization alone is allocation-free in tinygrad 0.14.
    buffer=result.uop.buffer.ensure_allocated()
    # Cached allocations do not set a current context. Torch's backward may
    # enter on another thread whose current driver context is null.
    check(cuda.cuCtxSetCurrent(Device[device].context))
    check(cuda.cuMemcpyPeer(buffer._buf,Device[device].context,
        cuda.CUdeviceptr(source.data_ptr()),_pointer_context(source.data_ptr()),source.numel()*source.element_size()))
    return result


def _to_torch(value,device,dtype):
    from tinygrad import Device,dtypes as tg_dtypes
    # The adapter's output/gradient contract uses the destination Torch dtype.
    # Reductions may promote FP16 to FP32: cast numerically before copying,
    # never reinterpret a promoted allocation using a smaller byte count.
    value=value.cast(_types()[dtype]).contiguous().realize()
    if device.type=='cpu':
        if value.numel()==0:return torch.empty(tuple(value.shape),device=device,dtype=dtype)
        if dtype==torch.bfloat16:
            return torch.from_numpy(value.cast(tg_dtypes.float32).numpy().copy()).to(dtype=dtype)
        return torch.from_numpy(value.numpy().copy()).to(dtype=dtype)
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    # Allocate in the original PyTorch primary context, not the private one
    # left current by tinygrad realization.
    ordinal=device.index or 0
    primary=cuda.CUcontext()
    check(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(primary),ordinal))
    try:
        check(cuda.cuCtxSetCurrent(primary))
        result=torch.empty(tuple(value.shape),device=device,dtype=dtype)
        if result.numel()==0:return result
        Device[value.device].synchronize()
        check(cuda.cuMemcpyPeer(cuda.CUdeviceptr(result.data_ptr()),_pointer_context(result.data_ptr()),
            value.uop.buffer._buf,Device[value.device].context,result.numel()*result.element_size()))
        return result
    finally:check(cuda.cuDevicePrimaryCtxRelease_v2(ordinal))


class _TinygradFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx,layer,names,x,visible,*parameters):
        if not isinstance(x,torch.Tensor):raise TypeError('bridge input must be a torch.Tensor')
        if any(not isinstance(p,torch.Tensor) for p in parameters):raise TypeError('bridge parameters must be torch.Tensor')
        if (len(names)!=len(parameters) or any(type(name) is not str or not name or name.startswith('_') for name in names)
                or len(set(names))!=len(names) or any(not hasattr(layer,name) for name in names)):raise ValueError('invalid parameter binding')
        if visible is not None and (not isinstance(visible,torch.Tensor) or visible.dtype!=torch.bool):raise ValueError('boolean visibility required')
        if any(p.device!=x.device for p in parameters) or visible is not None and visible.device!=x.device:
            raise ValueError('all bridge tensors must share a device')
        ctx.device=x.device;ctx.dtype=x.dtype
        ctx.layer,ctx.names,ctx.has_visible=layer,tuple(names),visible is not None
        ctx.save_for_backward(x,*(() if visible is None else (visible,)),*parameters)
        return runtime_call(_forward,ctx,layer,names,x,visible,parameters)

    @staticmethod
    @once_differentiable
    def backward(ctx,upstream):
        # Access saved tensors on Torch's autograd thread to check versions.
        return runtime_call(_backward,ctx,upstream,ctx.saved_tensors)


def _accepts_two_positional(layer):
    try:
        sig=inspect.signature(layer)
    except (TypeError,ValueError):
        return False
    positional=0
    for param in sig.parameters.values():
        if param.kind==inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY,inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional+=1
    return positional>=2


def _call_layer(layer,tx,tv):
    if tv is not None:return layer(tx,tv)
    return layer(tx,None) if _accepts_two_positional(layer) else layer(tx)


def _forward(ctx,layer,names,x,visible,parameters):
    from tinygrad import Tensor as TinyTensor
    names_tuple=tuple(names)
    previous=getattr(layer,'_torch_binding_names',None)
    if previous is not None and previous!=names_tuple:raise ValueError('bridge parameter binding names/order must remain fixed')
    layer_params=layer.parameters() if callable(getattr(layer,'parameters',None)) else None
    for name in names_tuple:
        current=getattr(layer,name)
        if layer_params is not None:
            if not isinstance(current,TinyTensor) or not any(current is param for param in layer_params):
                raise ValueError(f'bridge parameter {name!r} is not a Tensor parameter of layer')
        elif current is not None and not isinstance(current,TinyTensor):
            raise ValueError(f'bridge parameter {name!r} must be a Tensor parameter or None')
    keep=[]
    with _context(x.device):
        tx=_from_torch(x,keep)
        tv=None if visible is None else _from_torch(visible,keep)
        tp=tuple(_from_torch(p,keep) for p in parameters)
        layer._torch_binding_names=names_tuple
        for name,p in zip(names_tuple,tp):setattr(layer,name,p)
        layer._torch_parameter_storage=dict(zip(names_tuple,keep[-len(tp):])) if tp else {}
        y=_call_layer(layer,tx,tv)
        ctx.parameter_dtypes=tuple(p.dtype for p in parameters)
        return _to_torch(y,x.device,x.dtype)

def _backward(ctx,upstream,saved):
    keep=[]
    with _context(ctx.device):
        # tinygrad 0.14 realization can prune the original graph (including
        # custom gather/GEMM paths). Rebuild from version-checked saved Torch
        # tensors and construct every VJP before realizing any new output.
        x=saved[0];offset=2 if ctx.has_visible else 1
        tx=_from_torch(x,keep)
        tv=_from_torch(saved[1],keep) if ctx.has_visible else None
        tp=tuple(_from_torch(p,keep) for p in saved[offset:])
        for name,p in zip(ctx.names,tp):setattr(ctx.layer,name,p)
        ctx.layer._torch_parameter_storage=dict(zip(ctx.names,keep[-len(tp):])) if tp else {}
        y=_call_layer(ctx.layer,tx,tv)
        tg=_from_torch(upstream,keep)
        gradients=y.gradient(tx,*tp,gradient=tg)
        converted=[None if g is None else _to_torch(g,ctx.device,dtype)
                   for g,dtype in zip(gradients,(ctx.dtype,*ctx.parameter_dtypes))]
        return None,None,converted[0],None,*converted[1:]


def torch_apply(layer,x,visibility=None,*,parameters=(),parameter_names=()):
    """Apply a fixed sparse layer with explicit live PyTorch parameter bindings.

    Features include a batch dimension. Only first derivatives are supported;
    this adapter intentionally does not advertise higher-order differentiation.
    Construct tinygrad layers with runtime_call before using this adapter. The
    process's tinygrad runtime must be owned by that worker (including cache
    initialization); use a separate consumer process from unrelated tinygrad
    main-thread programs. Installed runtimes/configuration are never patched.
    A layer's explicit parameter binding names/order must remain fixed.
    """
    return _TinygradFunction.apply(layer,tuple(parameter_names),x,visibility,*parameters)
