"""Fixed geometric-area aggregation with safe dynamic visibility and sparse VJP."""
import numpy as np
from tinygrad import Tensor,TinyJit,dtypes
from .geometric import GeometricTopology
from .operators import TopologyReduce


def _reciprocal_gradient(gradient,call):
    # The first argument is scratch output, the second the actual input.
    # Reuse the forward reciprocal, so the VJP contains no backend reciprocal.
    value=Tensor(call.src[1].after(call))
    return None,(-Tensor(gradient)*value*value).uop


def _reciprocal(x):
    """FP64 CUDA reciprocal local to this library, with an ordinary exact VJP.

    tinygrad 0.14's PTX renderer emits invalid `rcp.approx.f64` (the driver
    requires `.ftz` for that approximate instruction). A small explicit PTX
    kernel uses correctly rounded `rcp.rn.f64`, including gradual underflow.
    No renderer maps, installed files or device configuration are changed.
    Other devices and precisions keep tinygrad's ordinary reciprocal path.
    """
    if x.dtype!=dtypes.float64 or not isinstance(x.device,str) or x.device.split(':')[0]!='CUDA':
        return x.reciprocal()
    count=x.numel()
    if type(count) is not int or not 0<count<2**32:
        raise ValueError('FP64 CUDA reciprocal requires a fixed flattened length in 1..2**32-1')
    from tinygrad import Device
    from tinygrad.uop.ops import UOp,Ops,KernelInfo,ProgramInfo
    from tinygrad.runtime.support.compiler_cuda import PTXCompiler
    target=Device[x.device].renderer.target
    source=""".version VERSION
.target TARGET
.address_size 64
.visible .entry geometric_f64_reciprocal(.param .u64 output, .param .u64 input)
{
 .reg .pred p;
 .reg .u32 block, lane, index;
 .reg .u64 outptr, inptr, offset;
 .reg .f64 value;
 ld.param.u64 outptr, [output];
 ld.param.u64 inptr, [input];
 mov.u32 block, %ctaid.x;
 mov.u32 lane, %tid.x;
 mad.lo.u32 index, block, 128, lane;
 setp.ge.u32 p, index, COUNT;
 @p bra done;
 mul.wide.u32 offset, index, 8;
 add.u64 inptr, inptr, offset;
 add.u64 outptr, outptr, offset;
 ld.global.f64 value, [inptr];
 rcp.rn.f64 value, value;
 st.global.f64 [outptr], value;
done:
 ret;
}
""".replace('COUNT',str(count))
    binary=PTXCompiler(target.arch).compile_cached(source)
    def kernel(output,values):
        outparam,inparam=output.buf_uop,values.buf_uop
        sink=UOp.sink(outparam.index(0).store(inparam.index(0).load()),arg=KernelInfo(name='geometric_f64_reciprocal'))
        return UOp(Ops.PROGRAM,src=(sink,UOp(Ops.LINEAR,src=(outparam,inparam)),
                   UOp(Ops.SOURCE,arg=source),UOp(Ops.BINARY,arg=binary)),
                   arg=ProgramInfo(name='geometric_f64_reciprocal',global_size=((count+127)//128,1,1),
                                   local_size=(128,1,1),globals=(0,1),outs=(0,),ins=(1,),target=target))
    output=Tensor.empty(*x.shape,device=x.device,dtype=dtypes.float64)
    return output.custom_kernel(x.contiguous(),fxn=kernel,grad_fxn=_reciprocal_gradient)[0]


class GeometricReduce(TopologyReduce):
    """Area-weighted transfer. Available normalization excludes hidden values.

    output_area normalization divides by physical output cell area instead;
    full-domain fully visible reciprocal maps are conservative/mass adjoint
    up to the geometric/F32 numerical tolerances. Missing data changes that
    conservation property. Fixed weights are not learned parameters.
    """
    def __init__(self,topology,channels,*,normalization="available",device="CUDA",dtype="float32"):
        if not isinstance(topology,GeometricTopology): raise TypeError("GeometricTopology required")
        if normalization not in ("available","output_area"): raise ValueError("invalid area normalization")
        double=dtype in ("float64",dtypes.float64)
        super().__init__(topology,channels,device=device,dtype="float32" if double else dtype)
        if double: self.dtype=dtypes.float64
        self._accumulator=dtypes.float64 if double else dtypes.float32
        self.normalization=normalization
        weights=topology.weights.copy()
        if double:
            weights=np.zeros(topology.indices.shape,dtype=np.float64)
            for i,(a,b) in enumerate(zip(topology.offsets,topology.offsets[1:])):
                weights[i,:b-a]=topology.overlap_areas[a:b]/topology.output_areas[i]
        self._weights=Tensor(weights,device=self.device).is_param_(False).realize()

    def _gather_gradient(self,gradient,call):
        source=call.src[1]
        batch,inputs,channels=source.shape
        no,width=self.topology.indices.shape
        reverse,mask=Tensor(call.src[3]),Tensor(call.src[4])
        upstream=Tensor(gradient).reshape(batch,no*width,channels).contiguous()
        values=mask.reshape(1,inputs,-1,1).where(upstream[:,reverse,:],0)
        dx=values.sum(axis=2,dtype=self._accumulator).cast(source.dtype)
        return (dx.uop,None,None,None)

    def _validate_visibility(self,x,visibility):
        self._validate(x)
        if visibility is not None and (not isinstance(visibility,Tensor) or visibility.shape not in (x.shape[:2],x.shape) or
                                      visibility.dtype!=dtypes.bool or visibility.device!=self.device):
            raise ValueError("visibility must be bool [batch,input_cells] or [batch,input_cells,channels] on layer device")

    def with_support(self,x,visibility=None,*,strategy=None):
        self._validate_visibility(x,visibility)
        if strategy not in (None,"fused"): raise ValueError("strategy must be fused")
        batch=x.shape[0]
        if visibility is not None and visibility.ndim==3:
            valid=self._mask.reshape(1,self.topology.output_count,-1,1) & visibility[:,self._indices,:]
            weights=valid.where(self._weights.reshape(1,self.topology.output_count,-1,1),0)
            samples=valid.where(self._gather(x).cast(self._accumulator),0)
            numerator=(samples*weights).sum(axis=2,dtype=self._accumulator)
            support=weights.sum(axis=2,dtype=self._accumulator)
            if self.normalization=="available":
                return numerator*_reciprocal((support>0).where(support,1)),support
            return numerator,support
        valid=self._mask.reshape(1,self.topology.output_count,-1)
        if visibility is not None:
            valid=valid & visibility[:,self._indices]
        weights=valid.where(self._weights.reshape(1,self.topology.output_count,-1),0)
        samples=valid.reshape(valid.shape[0],self.topology.output_count,-1,1).where(self._gather(x).cast(self._accumulator),0)
        numerator=(samples*weights.reshape(weights.shape[0],self.topology.output_count,-1,1)).sum(axis=2,dtype=self._accumulator)
        support=weights.sum(axis=2,dtype=self._accumulator)
        if visibility is None:
            if self.normalization=="available":
                inv_support=_reciprocal((support>0).where(support,1)).reshape(1,self.topology.output_count,1)
                return numerator*inv_support,support.expand(batch,self.topology.output_count)
            return numerator,support.expand(batch,self.topology.output_count)
        if self.normalization=="available":
            denominator=(support>0).where(support,1).reshape(batch,self.topology.output_count,1)
            return numerator*_reciprocal(denominator),support
        return numerator,support

    def __call__(self,x,visibility=None,*,strategy=None):
        return self.with_support(x,visibility,strategy=strategy)[0]

    def compiled(self,strategy=None):
        if strategy not in (None,"fused"): raise ValueError("strategy must be fused")
        return _GeometricReplay(self)


class _GeometricReplay:
    """Output lifetime: from the second call on, TinyJit replay returns the same output buffer
    every time and the next call overwrites it. Copy a result (for example `.numpy()` or
    `.clone().realize()`) before calling again if you keep it."""
    def __init__(self,layer):
        self.layer=layer
        self.signature=None
        self.normalization=layer.normalization
        self._parameters=tuple(layer.parameters())
        self._masked=TinyJit(lambda x,v:layer(x,v).realize())
        self._unmasked=TinyJit(lambda x:layer(x).realize())

    def __call__(self,x,visibility=None):
        self.layer._validate_visibility(x,visibility)
        current=tuple(self.layer.parameters())
        if self.layer.normalization!=self.normalization or len(current)!=len(self._parameters) or any(a is not b for a,b in zip(current,self._parameters)):
            raise ValueError("layer configuration or parameter objects changed; rebuild geometric replay")
        signature=(x.shape,x.dtype,x.device,None if visibility is None else (visibility.shape,visibility.dtype,visibility.device))
        if self.signature is None: self.signature=signature
        elif self.signature!=signature: raise ValueError("geometric replay requires fixed input/visibility signatures")
        return self._unmasked(x) if visibility is None else self._masked(x,visibility)
