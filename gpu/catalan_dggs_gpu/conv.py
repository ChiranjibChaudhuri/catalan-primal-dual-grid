"""Tinygrad scalar-feature hex/pentagon operators."""
import numpy as np
from tinygrad import Tensor, dtypes
from .stencil import Stencil, _integer


class _HexOperator:
    def _setup(self, stencil, in_channels, out_channels, mode, device, dtype, bias, seed, depthwise):
        if not isinstance(stencil, Stencil):
            raise TypeError("a validated Stencil is required")
        _integer(in_channels, 1, 2**31-1, "input channels")
        _integer(out_channels, 1, 2**31-1, "output channels")
        if mode not in ("isotropic", "directional"):
            raise ValueError("mode must be isotropic or directional")
        if dtype in ("float32", dtypes.float32):
            self.dtype, host_dtype = dtypes.float32, np.float32
        elif dtype in ("float16", dtypes.float16):
            self.dtype, host_dtype = dtypes.float16, np.float16
        else:
            raise ValueError("only float32 and float16 are supported")
        self.stencil, self.mode = stencil, mode
        self.in_channels, self.out_channels = in_channels, out_channels
        self.depthwise = depthwise
        self.strategies = ("fused",) if depthwise else ("packed", "split")
        self.slots = 2 if mode == "isotropic" else 7
        self._indices = Tensor(stencil.indices.copy(),device=device).is_param_(False).realize()
        self.device = self._indices.device
        self._mask = Tensor(stencil.mask.copy(),device=self.device).is_param_(False).realize()
        self._degrees = Tensor(stencil.degrees.astype(np.float32),device=self.device).is_param_(False).realize()
        self._reverse_indices = Tensor(stencil.reverse_indices.copy(),device=self.device).is_param_(False).realize()
        self._reverse_mask = Tensor(stencil.reverse_mask.copy(),device=self.device).is_param_(False).realize()
        self._gather_gradient_fn = self._gather_gradient
        shape = (self.slots,in_channels) if depthwise else (self.slots,in_channels,out_channels)
        values = (np.random.default_rng(seed).standard_normal(shape)/np.sqrt(self.slots*in_channels)).astype(host_dtype)
        self.weight = Tensor(values,device=self.device).realize()
        self.bias = Tensor.zeros(out_channels,device=self.device,dtype=dtypes.float32).realize() if bias else None

    def _inference_configuration(self):
        return (self.stencil,self.mode,self.in_channels,self.out_channels,self.depthwise,self.slots,self.dtype,self.device)

    def _validate(self, x):
        if not isinstance(x, Tensor):
            raise TypeError("input must be a tinygrad Tensor")
        if x.ndim != 3 or x.shape[0] <= 0 or x.shape[1:] != (self.stencil.input_count,self.in_channels):
            raise ValueError("features must have shape [batch,input_cells,in_channels]")
        if x.dtype != self.dtype or x.device != self.device:
            raise ValueError("input dtype/device must match the layer")
        if x.shape[0]*self.stencil.input_count > 2**31-1:
            raise ValueError("batched local index domain exceeds int32")
        expected = (self.slots,self.in_channels) if self.depthwise else (self.slots,self.in_channels,self.out_channels)
        if self.weight.shape != expected or self.weight.dtype != self.dtype or self.weight.device != self.device:
            raise ValueError("invalid layer weight shape/dtype/device")
        if self.bias is not None and (self.bias.shape != (self.out_channels,) or self.bias.dtype != dtypes.float32 or self.bias.device != self.device):
            raise ValueError("bias must be float32 [out_channels] on the layer device")

    def _features(self, x):
        # Keep an explicit sparse adjoint instead of differentiating a generic
        # one-hot/scatter representation. Both directions use bounded gathers.
        body = x.as_param(0)[:,self._indices.as_param(1),:]
        samples = x.call(self._indices,self._reverse_indices,self._reverse_mask,
                         fxn=body,grad_fxn=self._gather_gradient_fn)
        samples = self._mask.reshape(1,self.stencil.output_count,7,1).where(samples,0)
        if self.mode == "directional":
            return samples
        center = samples[:,:,0,:].cast(dtypes.float32)
        mean = samples[:,:,1:,:].sum(axis=2,dtype=dtypes.float32)/self._degrees.reshape(1,-1,1)
        return Tensor.stack(center,mean,dim=2)

    def _gather_gradient(self, gradient, call):
        source = call.src[1]
        batch,inputs,channels = source.shape
        reverse = Tensor(call.src[3])
        valid = Tensor(call.src[4]).reshape(1,inputs,7,1)
        # Give indexed lowering a real source buffer. Fusing a computed
        # upstream expression into one-hot indexing can retain a quadratic
        # reduction in tinygrad 0.14 despite bounded reverse references.
        upstream = Tensor(gradient).reshape(batch,self.stencil.output_count*7,channels).contiguous()
        contributions = valid.where(upstream[:,reverse,:],0)
        dx = contributions.sum(axis=2,dtype=dtypes.float32).cast(source.dtype)
        return (dx.uop,None,None,None)

    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])

    def compiled(self, strategy=None):
        """Fixed-shape inference runner; training uses the differentiable call."""
        from .execution import InferenceRunner
        return InferenceRunner(self,strategy or self.strategies[0])


class HexConv(_HexOperator):
    """Shared channel-mixing first-ring convolution on actual native neighbors.

    Isotropic uses center and degree-normalized neighbor mean. Directional
    weights use native local slots, without global rotation-equivariance claims.
    FP16 isotropic means are rounded to FP16 before channel-mixing GEMM.
    """
    def __init__(self, stencil, in_channels, out_channels, *, mode="isotropic", device="CUDA", dtype="float32", bias=True, seed=0):
        self._setup(stencil,in_channels,out_channels,mode,device,dtype,bias,seed,False)

    def __call__(self, x, *, strategy=None):
        self._validate(x)
        strategy = strategy or "packed"
        if strategy not in self.strategies:
            raise ValueError("strategy must be packed or split")
        batch, output = x.shape[0], self.stencil.output_count
        features = self._features(x).cast(self.dtype)
        if strategy == "packed":
            matrix = features.reshape(batch*output,self.slots*self.in_channels).contiguous()
            result = matrix.matmul(self.weight.reshape(self.slots*self.in_channels,self.out_channels),dtype=dtypes.float32)
        else:
            terms = [features[:,:,k,:].reshape(batch*output,self.in_channels).matmul(self.weight[k],dtype=dtypes.float32)
                     for k in range(self.slots)]
            result = sum(terms[1:],terms[0])
        result = result.reshape(batch,output,self.out_channels)
        return result if self.bias is None else result+self.bias


class HexDepthwiseConv(_HexOperator):
    """Per-channel first-ring convolution, with FP32 multiply/reduce."""
    def __init__(self, stencil, channels, *, mode="isotropic", device="CUDA", dtype="float32", bias=True, seed=0):
        self._setup(stencil,channels,channels,mode,device,dtype,bias,seed,True)

    def __call__(self, x, *, strategy=None):
        self._validate(x)
        if strategy not in (None,"fused"):
            raise ValueError("depthwise strategy must be fused")
        features = self._features(x).cast(dtypes.float32)
        result = (features*self.weight.cast(dtypes.float32).reshape(1,1,self.slots,self.in_channels)).sum(axis=2,dtype=dtypes.float32)
        return result if self.bias is None else result+self.bias
