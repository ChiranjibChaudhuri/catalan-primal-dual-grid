"""SO(2) tangent spin-k (spin=0..16) convolution; this is not an SO(3) CNN."""
import math
import numpy as np
from tinygrad import Tensor,TinyJit,dtypes
from .operators import TopologyReduce
from .topology import SparseTopology
from .stencil import _integer
from .transport import TransportTopology

class GaugeVectorConv(TopologyReduce):
    """Shared complex channel mixing of self and visible transported mean.

    Input [batch,input_cells,channels,2]. Boolean spatial or vector-channel
    visibility always shares both components. Output and accumulation use FP32.
    A positive optional gate_eps applies y/(1+sqrt(||y||^2+eps)) per vector.
    """
    def __init__(self,transport,in_channels,out_channels,*,device='CUDA',seed=0,gate_eps=None,spin=1):
        if not isinstance(transport,TransportTopology):raise TypeError('validated TransportTopology required')
        transport.validate_integrity()
        _integer(in_channels,1,2**30-1,'input vector channels');_integer(out_channels,1,2**30-1,'output vector channels')
        spin=_integer(spin,0,16,'spin weight')
        if gate_eps is not None and (type(gate_eps) not in (float,int) or not math.isfinite(gate_eps)
                or not float(np.finfo(np.float32).tiny)<=gate_eps<=float(np.finfo(np.float32).max)):
            raise ValueError('gate epsilon must be positive normal finite FP32')
        if gate_eps is not None:gate_eps=float(np.float32(gate_eps))
        super().__init__(SparseTopology.from_stencil(transport.stencil,include_center=True),2*in_channels,reduction='sum',device=device)
        self.transport=transport;self.stencil=transport.stencil;self.in_channels=in_channels;self.out_channels=out_channels;self.gate_eps=gate_eps;self.spin=spin
        width=self.topology.indices.shape[1]-1
        rotations=transport.rotations if spin==1 else transport.spin_rotations(spin)
        self._rotations=Tensor(rotations[:,:width].astype(np.float32),device=self.device).is_param_(False).realize()
        self._neighbor_mask=Tensor(self.topology.mask[:,1:].copy(),device=self.device).is_param_(False).realize()
        rng=np.random.default_rng(seed);shape=(2,in_channels,out_channels)
        self.weight_real=Tensor((rng.normal(size=shape)/np.sqrt(2*in_channels)).astype(np.float32),device=self.device).realize()
        self.weight_imag=Tensor((rng.normal(size=shape)/np.sqrt(2*in_channels)).astype(np.float32),device=self.device).realize()
    def parameters(self):return [self.weight_real,self.weight_imag]
    def _validate(self,x):
        self.transport.validate_integrity()
        if not isinstance(x,Tensor) or x.ndim!=4 or x.shape[0]<=0 or x.shape[1:]!=(self.stencil.input_count,self.in_channels,2):
            raise ValueError('vectors must have shape [batch,input_cells,in_channels,2]')
        if x.dtype!=dtypes.float32 or x.device!=self.device:raise ValueError('vectors must be FP32 on the layer device')
        if x.shape[0]*self.stencil.input_count>2**31-1:raise ValueError('batched local index domain exceeds int32')
        if any(p.shape!=(2,self.in_channels,self.out_channels) or p.dtype!=dtypes.float32 or p.device!=self.device for p in self.parameters()):
            raise ValueError('invalid complex mixing parameter shape/dtype/device')
    def __call__(self,x,visibility=None,*,strategy=None):
        self._validate(x)
        if strategy not in (None,'fused'):raise ValueError('strategy must be fused')
        batch,ni,channels,_=x.shape;no=self.stencil.output_count;width=self.topology.indices.shape[1]-1
        if visibility is None:visible=Tensor.ones(batch,ni,channels,device=self.device,dtype=dtypes.bool)
        else:
            if not isinstance(visibility,Tensor) or visibility.dtype!=dtypes.bool or visibility.device!=self.device or visibility.shape not in ((batch,ni),(batch,ni,channels)):
                raise ValueError('visibility must be bool [batch,input_cells] or [batch,input_cells,channels]')
            visible=visibility.reshape(batch,ni,1).expand(batch,ni,channels) if visibility.ndim==2 else visibility
        # Select hidden NaNs out before gathering, transport products or norms.
        safe=visible.reshape(batch,ni,channels,1).where(x,0.)
        samples=self._gather(safe.reshape(batch,ni,channels*2)).reshape(batch,no,width+1,channels,2)
        center=samples[:,:,0]
        observed=visible[:,self._indices][:,:,1:]
        valid=observed & self._neighbor_mask.reshape(1,no,width,1)
        neighbor=valid.reshape(batch,no,width,channels,1).where(samples[:,:,1:],0.)
        rotation=self._rotations.reshape(1,no,width,1,2,2)
        u=rotation[:,:,:,:,0,0]*neighbor[...,0]+rotation[:,:,:,:,0,1]*neighbor[...,1]
        v=rotation[:,:,:,:,1,0]*neighbor[...,0]+rotation[:,:,:,:,1,1]*neighbor[...,1]
        transported=Tensor.stack(u,v,dim=-1)
        count=valid.sum(axis=2).cast(dtypes.float32)
        mean=transported.sum(axis=2,dtype=dtypes.float32)/(count>0).where(count,1).reshape(batch,no,channels,1)
        features=Tensor.stack(center,mean,dim=2)
        real=features[...,0].reshape(batch*no,2*channels).contiguous()
        imag=features[...,1].reshape(batch*no,2*channels).contiguous()
        a=self.weight_real.reshape(2*channels,self.out_channels);b=self.weight_imag.reshape(2*channels,self.out_channels)
        out_real=real.matmul(a,dtype=dtypes.float32)-imag.matmul(b,dtype=dtypes.float32)
        out_imag=imag.matmul(a,dtype=dtypes.float32)+real.matmul(b,dtype=dtypes.float32)
        result=Tensor.stack(out_real,out_imag,dim=-1).reshape(batch,no,self.out_channels,2)
        if self.gate_eps is not None:
            min_scale=max(1.0,math.sqrt(self.gate_eps))
            scale=result.abs().max(axis=-1,keepdim=True).maximum(min_scale).detach()
            scaled=(result/scale).contiguous()
            eps_scaled=(math.sqrt(self.gate_eps)/scale).contiguous()
            denom=(1.0/scale)+((scaled*scaled).sum(axis=-1,keepdim=True)+eps_scaled*eps_scaled).sqrt()
            result=scaled/denom
        return result
    def compiled(self,strategy=None):
        if strategy not in (None,'fused'):raise ValueError('strategy must be fused')
        return _GaugeRunner(self)

class _GaugeRunner:
    """Output lifetime: from the second call on, TinyJit replay returns the same output buffer
    every time and the next call overwrites it. Copy a result (for example `.numpy()` or
    `.clone().realize()`) before calling again if you keep it."""
    def __init__(self,layer):
        self.layer=layer;self._parameters=tuple(layer.parameters());self._signature=None
        self._jit=TinyJit(lambda x,m:layer(x,m).realize())
    def __call__(self,x,visibility=None):
        self.layer._validate(x)
        if visibility is not None:
            batch,ni,channels,_=x.shape
            if (not isinstance(visibility,Tensor) or visibility.dtype!=dtypes.bool
                    or visibility.device!=self.layer.device or visibility.shape not in ((batch,ni),(batch,ni,channels))):
                raise ValueError('visibility must be bool [batch,input_cells] or [batch,input_cells,channels]')
        if tuple(map(id,self._parameters))!=tuple(map(id,self.layer.parameters())):raise ValueError('parameter objects changed; construct a new runner')
        signature=(x.shape,x.dtype,x.device,None if visibility is None else (visibility.shape,visibility.dtype,visibility.device),self.layer.gate_eps)
        if self._signature is not None and signature!=self._signature:raise ValueError('JIT vector/mask signature changed')
        out=self._jit(x,visibility)
        self._signature=signature
        return out
