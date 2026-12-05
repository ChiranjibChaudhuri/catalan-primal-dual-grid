"""Exact consumer-model compositions of bounded sparse gather and shared GEMMs.

These implement the pinned dggs-embedding ordered filters, rather than the
different affine mean-message HexConv operator. All arithmetic after gathering
is FP32, including erf-form GELU (`accurate_gelu`) before pooling, which uses
a piecewise 15-term Maclaurin series (|t| <= 1.5) and Abramowitz & Stegun
7.1.26 (|t| > 1.5) to avoid tinygrad 0.14's ~5e-5 `gelu(approximate='none')`
erf polynomial drift while preserving smooth exact VJPs. FP16 storage is
optional.
"""
import math
import numpy as np
from tinygrad import Tensor, TinyJit, dtypes
from .operators import TopologyReduce
from .ordered_topology import OrderedGeometry
from .stencil import Stencil, _integer
from .topology import SparseTopology

# Exact Maclaurin coefficients of erf(t) / t for |t| <= 1.5 (15 terms, max error < 5e-8)
# paired with Abramowitz & Stegun 7.1.26 for |t| > 1.5 (max error < 1.5e-7).
# Avoids tinygrad 0.14's ~5e-5 erf polynomial drift while remaining C^1 smooth at t=0
# and backend-independent across CPU/CUDA/Metal.
_ERF_SMALL_COEFFS = tuple(
    (2.0 / math.sqrt(math.pi)) * ((-1.0) ** k) / (math.factorial(k) * (2 * k + 1))
    for k in range(15)
)


def accurate_gelu(x: Tensor) -> Tensor:
    """IEEE-accurate FP32 GELU(x) = 0.5*x*(1 + erf(x/sqrt(2))) with smooth exact VJP."""
    t = x * (1.0 / math.sqrt(2.0))
    # Clamp t before squaring so huge |x| never overflows t*t in FP32
    # (for |t| >= 10, erfc(10) < 2e-45 so erf(t) == sign(t) exactly in FP32).
    t_c = t.clip(-10.0, 10.0)
    t2 = t_c * t_c
    # Clamp t2 on the small branch so huge |x| never overflows the degree-29 polynomial
    # before `where` selects the asymptotic branch (zero NaN gradient leakage).
    t2_small = t2.minimum(2.25)
    poly = _ERF_SMALL_COEFFS[-1]
    for c in reversed(_ERF_SMALL_COEFFS[:-1]):
        poly = poly * t2_small + c
    erf_small = t_c * poly
    # Clamp |t| >= 1.5 on the asymptotic branch so abs(0) kink never enters its VJP.
    abs_t = t_c.abs().maximum(1.5)
    u = 1.0 / (1.0 + 0.3275911 * abs_t)
    tail_poly = ((((1.061405429 * u - 1.453152027) * u + 1.421413741) * u - 0.284496736) * u + 0.254829592) * u
    exp_neg = (-t2.minimum(80.0)).exp()
    sign_t = (t >= 0).where(1.0, -1.0)
    erf_large = sign_t * (1.0 - tail_poly * exp_neg)
    erf_val = (t2 <= 2.25).where(erf_small, erf_large)
    return 0.5 * x * (1.0 + erf_val)


class _OrderedBase(TopologyReduce):
    def _validate_call(self, x, visibility, slot_mask):
        self._validate(x)
        for mask, shape, name in ((visibility, x.shape[:2], "visibility"),
                                 (slot_mask, (x.shape[0], *self.topology.indices.shape), "slot_mask")):
            if mask is not None and (not isinstance(mask, Tensor) or mask.shape != shape or
                                     mask.dtype != dtypes.bool or mask.device != self.device):
                raise ValueError(f"{name} must be bool {shape} on layer device")
        for parameter, shape in self._parameter_shapes():
            if not isinstance(parameter, Tensor) or parameter.shape != shape or parameter.dtype != dtypes.float32 or parameter.device != self.device:
                raise ValueError("model parameters must have the declared FP32 shape/device")

    def _parameter_shapes(self): return []

    def _messages(self, x, visibility, slot_mask, *, area):
        batch, no, width = x.shape[0], *self.topology.indices.shape
        valid = self._mask.reshape(1,no,width).expand(batch,no,width)
        if visibility is not None: valid = valid & visibility[:, self._indices]
        if slot_mask is not None: valid = valid & slot_mask
        # Select before arithmetic: hidden NaN/Inf never enters a multiplication
        # or GEMM, and its input gradient is identically zero.
        safe = valid.reshape(batch,no,width,1).where(self._gather(x).cast(dtypes.float32),0)
        weights = valid.where(self._areas.reshape(1,no,width) if area else 1.,0)
        total = weights.sum(axis=2,dtype=dtypes.float32)
        denominator = (total>0).where(total,1).reshape(batch,no,1,1)
        return safe*(weights.reshape(batch,no,width,1)/denominator)

    def _init_areas(self):
        # Relative output-area weights have exactly the same row normalization
        # as the original intersection areas and avoid tiny spherical areas.
        self._areas=Tensor(self.topology.weights.copy(),device=self.device).is_param_(False).realize()

    def _init_ring(self, degrees, width):
        positions=np.arange(width)[None,:]
        self._ring_mask=Tensor(positions<degrees[:,None],device=self.device).is_param_(False).realize()
        self._last_mask=Tensor(positions==degrees[:,None]-1,device=self.device).is_param_(False).realize()
        self._first_mask=Tensor(positions==0,device=self.device).is_param_(False).realize()

    def _adjacent(self, ring):
        batch,no,width,channels=ring.shape
        last=self._last_mask.reshape(1,no,width,1)
        first=self._first_mask.reshape(1,1,width,1)
        final=last.where(ring,0).sum(axis=2,keepdim=True)
        previous=first.where(final,ring.roll(1,dims=2))
        following=last.where(ring[:,:,:1,:],ring.roll(-1,dims=2))
        return previous,following

    def _linear(self, features, weight):
        return features.reshape(-1,features.shape[-1]).contiguous().matmul(weight,dtype=dtypes.float32).reshape(*features.shape[:-1],self.out_channels)

    def compiled(self, strategy=None):
        if strategy not in (None,"fused"): raise ValueError("strategy must be fused")
        return _ModelReplay(self)


class DihedralNeighborConv(_OrderedBase):
    """Two tied matrices on each true pentagon/hexagon neighbor ring.

    GELU(m_i W_self + (m_prev + m_next) W_adjacent) is evaluated at
    each position before summing. m excludes hidden values and divides by the
    available neighbor count. There are no expanded independent slot weights.
    """
    def __init__(self, stencil, in_channels, out_channels=None, *, device="CUDA", dtype="float32", seed=0):
        if not isinstance(stencil,Stencil): raise TypeError("validated Stencil required")
        out_channels=in_channels if out_channels is None else out_channels
        _integer(out_channels,1,2**31-1,"output channels")
        super().__init__(SparseTopology.from_stencil(stencil),in_channels,device=device,dtype=dtype)
        self.out_channels=out_channels
        self.weight=Tensor((np.random.default_rng(seed).normal(size=(2,in_channels,out_channels))/np.sqrt(2*in_channels)).astype(np.float32),device=self.device).realize()
        self._init_ring(self.topology.degrees,self.topology.indices.shape[1])

    def _parameter_shapes(self): return [(self.weight,(2,self.in_channels,self.out_channels))]
    def parameters(self): return [self.weight]

    def __call__(self,x,visibility=None,*,slot_mask=None,strategy=None):
        self._validate_call(x,visibility,slot_mask)
        if strategy not in (None,"fused"): raise ValueError("strategy must be fused")
        ring=self._messages(x,visibility,slot_mask,area=False)
        previous,following=self._adjacent(ring)
        activation=accurate_gelu(self._linear(ring,self.weight[0])+self._linear(previous+following,self.weight[1]))
        return self._ring_mask.reshape(1,*self.topology.indices.shape,1).where(activation,0).sum(axis=2,dtype=dtypes.float32)


class OrderedChildConv(_OrderedBase):
    """Center projection plus shared cyclic three-tap GELU side messages.

    The center participates in visible-area normalization. Actual side count
    determines both cyclic wraps and bias multiplicity, including when every
    input is hidden. Missing visibility never removes a ring position.
    """
    def __init__(self,topology,in_channels,out_channels=None,*,device="CUDA",dtype="float32",seed=0):
        if not isinstance(topology,OrderedGeometry) or topology.relation!="children":
            raise TypeError("OrderedGeometry children required")
        out_channels=in_channels if out_channels is None else out_channels
        _integer(out_channels,1,2**31-1,"output channels")
        super().__init__(topology,in_channels,device=device,dtype=dtype)
        self.out_channels=out_channels
        rng=np.random.default_rng(seed)
        self.center_weight=Tensor((rng.normal(size=(in_channels,out_channels))/np.sqrt(in_channels)).astype(np.float32),device=self.device).realize()
        self.center_bias=Tensor.zeros(out_channels,device=self.device,dtype=dtypes.float32).realize()
        self.side_weight=Tensor((rng.normal(size=(3*in_channels,out_channels))/np.sqrt(3*in_channels)).astype(np.float32),device=self.device).realize()
        self.side_bias=Tensor.zeros(out_channels,device=self.device,dtype=dtypes.float32).realize()
        self._init_areas()
        self._init_ring(topology.degrees-1,max(0,topology.indices.shape[1]-1))

    def _parameter_shapes(self):
        return [(self.center_weight,(self.in_channels,self.out_channels)),(self.center_bias,(self.out_channels,)),
                (self.side_weight,(3*self.in_channels,self.out_channels)),(self.side_bias,(self.out_channels,))]
    def parameters(self): return [self.center_weight,self.center_bias,self.side_weight,self.side_bias]

    def __call__(self,x,visibility=None,*,slot_mask=None,strategy=None):
        self._validate_call(x,visibility,slot_mask)
        if strategy not in (None,"fused"): raise ValueError("strategy must be fused")
        messages=self._messages(x,visibility,slot_mask,area=True)
        result=self._linear(messages[:,:,0,:],self.center_weight)+self.center_bias
        if messages.shape[2]==1: return result
        sides=messages[:,:,1:,:]
        previous,following=self._adjacent(sides)
        triples=previous.cat(sides,following,dim=-1)
        activation=accurate_gelu(self._linear(triples,self.side_weight)+self.side_bias)
        return result+self._ring_mask.reshape(1,*self._ring_mask.shape,1).where(activation,0).sum(axis=2,dtype=dtypes.float32)


class OrderedParentConv(_OrderedBase):
    """Sum normalized area times a globally shared, bias-free projection per slot."""
    def __init__(self,topology,in_channels,out_channels=None,*,max_slots=None,device="CUDA",dtype="float32",seed=0):
        if not isinstance(topology,OrderedGeometry) or topology.relation!="parents":
            raise TypeError("OrderedGeometry parents required")
        out_channels=in_channels if out_channels is None else out_channels
        _integer(out_channels,1,2**31-1,"output channels")
        width=topology.indices.shape[1]
        self.max_slots=width if max_slots is None else _integer(max_slots,1,2**31-1,"parent parameter slots")
        if self.max_slots<width: raise ValueError("parent parameter slots cannot omit geometric parents")
        super().__init__(topology,in_channels,device=device,dtype=dtype)
        self.out_channels=out_channels
        self.weight=Tensor((np.random.default_rng(seed).normal(size=(self.max_slots,in_channels,out_channels))/np.sqrt(in_channels)).astype(np.float32),device=self.device).realize()
        self._init_areas()

    def _parameter_shapes(self): return [(self.weight,(self.max_slots,self.in_channels,self.out_channels))]
    def parameters(self): return [self.weight]

    def __call__(self,x,visibility=None,*,slot_mask=None,strategy=None):
        self._validate_call(x,visibility,slot_mask)
        if strategy not in (None,"fused"): raise ValueError("strategy must be fused")
        messages=self._messages(x,visibility,slot_mask,area=True)
        return Tensor.stack(*[self._linear(messages[:,:,k,:],self.weight[k]) for k in range(messages.shape[2])],dim=2).sum(axis=2,dtype=dtypes.float32)


class ParentPrefixMixture(_OrderedBase):
    """Parameter-free same-parent area mixture of the complete parent prefix.

    This stays separate from learned downward convolutions: no projection,
    bias, coordinate-wise reweighting, or truncation is applied to the prefix.
    """
    def __init__(self,topology,in_channels,out_channels=None,*,device="CUDA",dtype="float32"):
        if not isinstance(topology,OrderedGeometry) or topology.relation!="parents":
            raise TypeError("OrderedGeometry parents required")
        if out_channels is not None:
            _integer(out_channels,1,2**31-1,"output channels")
            if out_channels!=in_channels: raise ValueError("parameter-free prefix mixture preserves the entire input width")
        super().__init__(topology,in_channels,device=device,dtype=dtype)
        self._init_areas()

    def __call__(self,x,visibility=None,*,slot_mask=None,strategy=None):
        self._validate_call(x,visibility,slot_mask)
        if strategy not in (None,"fused"): raise ValueError("strategy must be fused")
        return self._messages(x,visibility,slot_mask,area=True).sum(axis=2,dtype=dtypes.float32)


class _ModelReplay:
    """Output lifetime: from the second call on, TinyJit replay returns the same output buffer
    every time and the next call overwrites it. Copy a result (for example `.numpy()` or
    `.clone().realize()`) before calling again if you keep it."""
    def __init__(self,layer):
        self.layer,self.signature=layer,None
        self.parameters=tuple(layer.parameters())
        self._jit=TinyJit(lambda x,visibility,slot_mask:layer(x,visibility,slot_mask=slot_mask).realize())

    def __call__(self,x,visibility=None,*,slot_mask=None):
        self.layer._validate_call(x,visibility,slot_mask)
        current=tuple(self.layer.parameters())
        if len(current)!=len(self.parameters) or any(a is not b for a,b in zip(self.parameters,current)):
            raise ValueError("model replay parameters cannot be replaced; assign into existing tensors")
        signature=tuple(None if a is None else (a.shape,a.dtype,a.device) for a in (x,visibility,slot_mask))
        if self.signature is None: self.signature=signature
        elif self.signature!=signature: raise ValueError("model replay requires fixed input/mask signatures")
        return self._jit(x,visibility,slot_mask)
