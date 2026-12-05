"""Multihop filters and redundant coarse/detail reconstruction on native graphs."""
import numpy as np
from tinygrad import Tensor, dtypes
from .stencil import Stencil, _integer
from .topology import SparseTopology
from .operators import TopologyReduce, HexGraphOperator


class PolynomialHexConv:
    """Learned graph polynomial sum_k (P**k X) W_k, P=neighbor mean.

    Recurrence uses FP32, with per-power features rounded to model precision
    before GEMM. A closed, identically ordered input/output domain is required.
    """
    strategies = ("packed","split")

    def __init__(self,stencil,in_channels,out_channels,*,order=2,device="CUDA",dtype="float32",bias=True,seed=0):
        if not isinstance(stencil,Stencil): raise TypeError("validated Stencil required")
        _integer(order,0,8,"polynomial order")
        _integer(in_channels,1,2**31-1,"input channels")
        _integer(out_channels,1,2**31-1,"output channels")
        if stencil.input_ranks != stencil.output_ranks or not np.array_equal(stencil.indices[:,0],np.arange(stencil.input_count)):
            raise ValueError("multihop propagation requires a closed identical input/output domain")
        if dtype in ("float32",dtypes.float32): self.dtype,host_dtype = dtypes.float32,np.float32
        elif dtype in ("float16",dtypes.float16): self.dtype,host_dtype = dtypes.float16,np.float16
        else: raise ValueError("only float32/float16 are supported")
        self.stencil,self.order = stencil,order
        self.in_channels,self.out_channels = in_channels,out_channels
        self._propagate = HexGraphOperator(stencil,in_channels,operation="mean",device=device,dtype="float32")
        self.device = self._propagate.device
        values = (np.random.default_rng(seed).normal(size=(order+1,in_channels,out_channels))/np.sqrt((order+1)*in_channels)).astype(host_dtype)
        self.weight = Tensor(values,device=self.device).realize()
        self.bias = Tensor.zeros(out_channels,device=self.device,dtype=dtypes.float32).realize() if bias else None

    def _inference_configuration(self):
        return (self.stencil,self.order,self.in_channels,self.out_channels,self.dtype,self.device,
                self._propagate._inference_configuration())

    def _validate(self,x):
        if not isinstance(x,Tensor): raise TypeError("input must be a tinygrad Tensor")
        if x.ndim != 3 or x.shape[0] <= 0 or x.shape[1:] != (self.stencil.input_count,self.in_channels):
            raise ValueError("features must have shape [batch,input_cells,in_channels]")
        if x.dtype != self.dtype or x.device != self.device: raise ValueError("input dtype/device mismatch")
        if x.shape[0]*self.stencil.input_count > 2**31-1: raise ValueError("batched indices exceed int32")
        if self.weight.shape != (self.order+1,self.in_channels,self.out_channels) or self.weight.dtype != self.dtype or self.weight.device != self.device:
            raise ValueError("invalid weight shape/dtype/device")
        if self.bias is not None and (self.bias.shape != (self.out_channels,) or self.bias.dtype != dtypes.float32 or self.bias.device != self.device):
            raise ValueError("bias must be FP32 [out_channels] on layer device")

    def __call__(self,x,*,strategy=None):
        self._validate(x)
        strategy = strategy or "packed"
        if strategy not in self.strategies: raise ValueError("strategy must be packed or split")
        batch,n = x.shape[:2]
        powers = [x.cast(dtypes.float32)]
        for _ in range(self.order):
            # A materialized boundary keeps every propagation step bounded,
            # rather than expanding the preceding gather inside its successor.
            powers.append(self._propagate(powers[-1]).contiguous())
        if strategy == "packed":
            features = Tensor.stack(*powers,dim=2).cast(self.dtype).reshape(batch*n,(self.order+1)*self.in_channels).contiguous()
            result = features.matmul(self.weight.reshape((self.order+1)*self.in_channels,self.out_channels),dtype=dtypes.float32)
        else:
            terms = [p.cast(self.dtype).reshape(batch*n,self.in_channels).contiguous().matmul(self.weight[k],dtype=dtypes.float32)
                     for k,p in enumerate(powers)]
            result = sum(terms[1:],terms[0])
        result = result.reshape(batch,n,self.out_channels)
        return result if self.bias is None else result+self.bias

    def parameters(self): return [self.weight]+([] if self.bias is None else [self.bias])

    def compiled(self,strategy=None):
        from .execution import InferenceRunner
        return InferenceRunner(self,strategy or "packed")


class HierarchyResidual:
    """Redundant FP32 coarse/detail analysis with algebraic reconstruction.

    low=R(x); detail=x-P(low); reconstruct=P(low)+detail. This retains a full
    fine-resolution residual, not an orthogonal/critically sampled Haar basis.
    """
    def __init__(self,children_topology,parents_topology,channels,*,device="CUDA"):
        r,p = children_topology,parents_topology
        if not isinstance(r,SparseTopology) or not isinstance(p,SparseTopology):
            raise TypeError("validated hierarchy topologies required")
        if (r.relation,p.relation) != ("children","parents") or r.configuration != p.configuration:
            raise ValueError("matching children/parents grid required")
        if (r.input_level,r.output_level) != (p.output_level,p.input_level) or r.input_ranks != p.output_ranks or r.output_ranks != p.input_ranks:
            raise ValueError("coarse/fine levels and ordered domains must match")
        nf = r.input_count
        # Encode compact coarse/fine pairs in uint64. Each dimension fits
        # int32, so the pair encoding fits uint64 without float conversion.
        re = np.repeat(np.arange(r.output_count,dtype=np.uint64),r.degrees)*nf+r.csr_indices.astype(np.uint64)
        pe = p.csr_indices.astype(np.uint64)*nf+np.repeat(np.arange(p.output_count,dtype=np.uint64),p.degrees)
        if len(re) != len(pe) or not np.array_equal(np.sort(re),np.sort(pe)):
            raise ValueError("hierarchy edge sets must be reciprocal")
        self.restriction = TopologyReduce(r,channels,device=device)
        self.prolongation = TopologyReduce(p,channels,device=device)

    def analysis(self,x):
        low = self.restriction(x)
        return low,x-self.prolongation(low)

    def reconstruct(self,low,detail):
        self.restriction._validate(detail)
        self.prolongation._validate(low)
        if low.shape[0] != detail.shape[0]: raise ValueError("batch mismatch")
        return self.prolongation(low)+detail

    def parameters(self): return []
