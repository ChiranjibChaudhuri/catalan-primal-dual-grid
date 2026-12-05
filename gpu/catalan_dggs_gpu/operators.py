"""Differentiable heterogeneous graph and refinement operators for tinygrad 0.14."""
import math
import numpy as np
from tinygrad import Tensor, dtypes
from .topology import SparseTopology
from .stencil import Stencil, _integer


class TopologyReduce:
    """Aggregate each sparse related-input row; outputs/reductions are FP32."""
    strategies = ("fused",)

    def __init__(self, topology, channels, *, reduction="mean", device="CUDA", dtype="float32"):
        if not isinstance(topology,SparseTopology): raise TypeError("validated SparseTopology required")
        _integer(channels,1,2**31-1,"channels")
        if reduction not in ("mean","sum","max"): raise ValueError("reduction must be mean, sum or max")
        if dtype in ("float32",dtypes.float32): self.dtype = dtypes.float32
        elif dtype in ("float16",dtypes.float16): self.dtype = dtypes.float16
        else: raise ValueError("only float32/float16 are supported")
        self.topology, self.reduction = topology,reduction
        self.in_channels = self.out_channels = channels
        self._indices = Tensor(topology.indices.copy(),device=device).is_param_(False).realize()
        self.device = self._indices.device
        self._mask = Tensor(topology.mask.copy(),device=self.device).is_param_(False).realize()
        self._degrees = Tensor(topology.degrees.astype(np.float32),device=self.device).is_param_(False).realize()
        self._reverse = Tensor(topology.reverse_indices.copy(),device=self.device).is_param_(False).realize()
        self._reverse_mask = Tensor(topology.reverse_mask.copy(),device=self.device).is_param_(False).realize()
        self._gradient = self._gather_gradient

    def _validate(self,x):
        if not isinstance(x,Tensor): raise TypeError("input must be a tinygrad Tensor")
        if x.ndim != 3 or x.shape[0] <= 0 or x.shape[1:] != (self.topology.input_count,self.in_channels):
            raise ValueError("features must have shape [batch,input_cells,channels]")
        if x.dtype != self.dtype or x.device != self.device: raise ValueError("input dtype/device mismatch")
        if x.shape[0]*self.topology.input_count > 2**31-1:
            raise ValueError("batched input indices exceed int32")

    def _gather(self,x):
        body = x.as_param(0)[:,self._indices.as_param(1),:]
        return x.call(self._indices,self._reverse,self._reverse_mask,fxn=body,grad_fxn=self._gradient)

    def _gather_gradient(self,gradient,call):
        source = call.src[1]
        batch,inputs,channels = source.shape
        no,width = self.topology.indices.shape
        reverse,mask = Tensor(call.src[3]),Tensor(call.src[4])
        upstream = Tensor(gradient).reshape(batch,no*width,channels).contiguous()
        values = mask.reshape(1,inputs,-1,1).where(upstream[:,reverse,:],0)
        dx = values.sum(axis=2,dtype=dtypes.float64 if source.dtype==dtypes.float64 else dtypes.float32).cast(source.dtype)
        return (dx.uop,None,None,None)

    def _reduce(self,samples,mask,degrees):
        valid = mask.reshape(1,self.topology.output_count,-1,1)
        if self.reduction == "max": return valid.where(samples,float("-inf")).max(axis=2)
        total = valid.where(samples,0).sum(axis=2,dtype=dtypes.float32)
        return total/degrees.reshape(1,-1,1) if self.reduction == "mean" else total

    def __call__(self,x,*,strategy=None):
        self._validate(x)
        if strategy not in (None,"fused"): raise ValueError("strategy must be fused")
        return self._reduce(self._gather(x).cast(dtypes.float32),self._mask,self._degrees)

    def parameters(self): return []

    def _inference_configuration(self):
        return (self.topology,self.reduction,self.in_channels,self.out_channels,self.dtype,self.device)

    def compiled(self,strategy=None):
        from .execution import InferenceRunner
        return InferenceRunner(self,strategy or "fused")


class FeatureGather(TopologyReduce):
    """Exact feature-domain selection, preserving FP16/FP32/FP64 storage.

    A physical FP64 covariate stream must not pass through an FP32 mean/sum
    merely to align cell IDs. The backward uses the same bounded reverse map.
    """
    def __init__(self,topology,channels,*,device="CUDA",dtype="float32"):
        if not isinstance(topology,SparseTopology) or topology.relation!="selection":
            raise ValueError("a rank-domain selection topology is required")
        double=dtype in ("float64",dtypes.float64)
        super().__init__(topology,channels,reduction="sum",device=device,dtype="float32" if double else dtype)
        if double:self.dtype=dtypes.float64

    def __call__(self,x,*,strategy=None):
        self._validate(x)
        if strategy not in (None,"fused"):raise ValueError("strategy must be fused")
        return self._gather(x)[:,:,0,:]


class CrossLevelConv(TopologyReduce):
    """Mean/sum bipartite message passing followed by shared channel mixing.

    Use a parents topology for prolongation and a children topology for
    restriction. Logical incidence alone is not a conservative area remap.
    """
    def __init__(self,topology,in_channels,out_channels,*,reduction="mean",device="CUDA",dtype="float32",bias=True,seed=0):
        if not isinstance(topology,SparseTopology) or topology.relation not in ("parents","children"):
            raise ValueError("a hierarchy topology is required")
        if reduction not in ("mean","sum"): raise ValueError("convolution reduction must be mean or sum")
        _integer(out_channels,1,2**31-1,"output channels")
        super().__init__(topology,in_channels,reduction=reduction,device=device,dtype=dtype)
        self.out_channels = out_channels
        host_dtype = np.float16 if self.dtype==dtypes.float16 else np.float32
        weights = (np.random.default_rng(seed).normal(size=(in_channels,out_channels))/np.sqrt(in_channels)).astype(host_dtype)
        self.weight = Tensor(weights,device=self.device).realize()
        self.bias = Tensor.zeros(out_channels,device=self.device,dtype=dtypes.float32).realize() if bias else None

    def _validate(self,x):
        super()._validate(x)
        if self.weight.shape != (self.in_channels,self.out_channels) or self.weight.dtype != self.dtype or self.weight.device != self.device:
            raise ValueError("invalid weight shape/dtype/device")
        if self.bias is not None and (self.bias.shape != (self.out_channels,) or self.bias.dtype != dtypes.float32 or self.bias.device != self.device):
            raise ValueError("bias must be FP32 [out_channels] on layer device")

    def __call__(self,x,*,strategy=None):
        features = super().__call__(x,strategy=strategy).cast(self.dtype)
        batch,no = x.shape[0],self.topology.output_count
        result = features.reshape(batch*no,self.in_channels).contiguous().matmul(self.weight,dtype=dtypes.float32)
        result = result.reshape(batch,no,self.out_channels)
        return result if self.bias is None else result+self.bias

    def parameters(self): return [self.weight]+([] if self.bias is None else [self.bias])


class HexGraphOperator(TopologyReduce):
    """Neighbor reductions, normalized graph Laplacian, or convex diffusion."""
    def __init__(self,stencil,channels,*,operation="laplacian",tau=0.5,device="CUDA",dtype="float32"):
        if not isinstance(stencil,Stencil): raise TypeError("validated hex Stencil required")
        if operation not in ("mean","sum","max","laplacian","diffusion"):
            raise ValueError("invalid graph operation")
        if type(tau) not in (int,float) or not math.isfinite(tau) or not 0 <= tau <= 1:
            raise ValueError("diffusion tau must be finite and in [0,1]")
        topology = SparseTopology.from_stencil(stencil,include_center=True)
        super().__init__(topology,channels,reduction=operation if operation in ("mean","sum","max") else "mean",device=device,dtype=dtype)
        self.operation,self.tau = operation,float(tau)
        mask = topology.mask.copy(); mask[:,0] = False
        self._neighbor_mask = Tensor(mask,device=self.device).is_param_(False).realize()
        self._neighbor_degrees = Tensor(stencil.degrees.astype(np.float32),device=self.device).is_param_(False).realize()

    def _inference_configuration(self):
        return (*super()._inference_configuration(),self.operation,self.tau)

    def __call__(self,x,*,strategy=None):
        self._validate(x)
        if strategy not in (None,"fused"): raise ValueError("strategy must be fused")
        samples = self._gather(x).cast(dtypes.float32)
        aggregate = self._reduce(samples,self._neighbor_mask,self._neighbor_degrees)
        if self.operation == "laplacian": return aggregate-samples[:,:,0,:]
        if self.operation == "diffusion": return (1-self.tau)*samples[:,:,0,:]+self.tau*aggregate
        return aggregate
