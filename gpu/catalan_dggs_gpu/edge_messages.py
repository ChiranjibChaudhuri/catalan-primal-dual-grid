"""Shared nonlinear edge messages on actual degree-five/six native rows."""
import numpy as np
from tinygrad import Tensor,TinyJit,dtypes
from .model_ops import accurate_gelu
from .operators import TopologyReduce
from .topology import SparseTopology
from .stencil import Stencil,_integer


class EdgeMessageMLP(TopologyReduce):
    """Two shared affine maps with erf-form GELU (`accurate_gelu`), then edge sum/mean.

    Uses the piecewise Maclaurin + Abramowitz & Stegun 7.1.26 erf-form GELU
    (`accurate_gelu`) with < 2e-7 FP32 error vs IEEE `erff` and smooth exact VJP.

    Inputs are `[center, neighbor, optional static edge covariates]`. An edge
    exists only when both observations and its optional slot gate are visible.
    Hidden values are removed before all arithmetic. The inherited gather's
    custom VJP accumulates input derivatives using bounded reverse incidence.
    This is a scalar-feature message block, without a gauge-equivariance claim.
    """
    def __init__(self,stencil,in_channels,out_channels,*,hidden_channels=None,edge_features=None,
                 reduction='mean',device='CUDA',seed=0):
        if not isinstance(stencil,Stencil):raise TypeError('validated Stencil required')
        if reduction not in ('sum','mean'):raise ValueError('edge pooling must be sum or mean')
        out_channels=_integer(out_channels,1,2**31-1,'output channels')
        hidden_channels=out_channels if hidden_channels is None else _integer(hidden_channels,1,2**31-1,'hidden channels')
        super().__init__(SparseTopology.from_stencil(stencil,include_center=True),in_channels,reduction='sum',device=device)
        self.stencil,self.out_channels,self.hidden_channels,self.edge_reduction=stencil,out_channels,hidden_channels,reduction
        no,width=stencil.output_count,self.topology.indices.shape[1]-1
        features=np.zeros((no,width,0),np.float32) if edge_features is None else np.asarray(edge_features)
        if features.dtype.kind not in 'fiu' or features.ndim!=3 or features.shape[:2]!=(no,width):
            raise ValueError('static edge features must be finite [output_cells,edge_width,features]')
        try:
            features_f64=features.astype(np.float64,copy=False)
        except (ValueError,TypeError,OverflowError) as exc:
            raise ValueError('static edge features must be finite [output_cells,edge_width,features]') from exc
        if not np.isfinite(features_f64).all():
            raise ValueError('static edge features must be finite [output_cells,edge_width,features]')
        with np.errstate(over='ignore',invalid='ignore'):
            stored_features=features_f64.astype(np.float32)
        if not np.isfinite(stored_features).all():raise ValueError('static edge features must remain finite in float32 storage')
        self.edge_channels=features.shape[2]
        self._edge_features=Tensor(stored_features,device=self.device).is_param_(False).realize()
        self._edge_mask=Tensor(self.topology.mask[:,1:].copy(),device=self.device).is_param_(False).realize()
        rng=np.random.default_rng(seed);width_in=2*in_channels+self.edge_channels
        self.input_weight=Tensor((rng.normal(size=(width_in,hidden_channels))/np.sqrt(width_in)).astype(np.float32),device=self.device).realize()
        self.input_bias=Tensor.zeros(hidden_channels,device=self.device).realize()
        self.output_weight=Tensor((rng.normal(size=(hidden_channels,out_channels))/np.sqrt(hidden_channels)).astype(np.float32),device=self.device).realize()
        self.output_bias=Tensor.zeros(out_channels,device=self.device).realize()

    def parameters(self):return [self.input_weight,self.input_bias,self.output_weight,self.output_bias]

    def compiled(self,strategy=None):
        if strategy not in (None,'fused'):raise ValueError('edge MLP strategy must be fused')
        return _EdgeReplay(self)

    def __call__(self,x,visibility=None,*,slot_mask=None):
        self._validate(x)
        batch,no,width=x.shape[0],self.stencil.output_count,self.topology.indices.shape[1]-1
        if visibility is not None and (not isinstance(visibility,Tensor) or visibility.shape!=x.shape[:2]
                or visibility.dtype!=dtypes.bool or visibility.device!=self.device):
            raise ValueError('visibility must be bool [batch,input_cells] on the layer device')
        if slot_mask is not None and (not isinstance(slot_mask,Tensor) or slot_mask.shape!=(batch,no,width)
                or slot_mask.dtype!=dtypes.bool or slot_mask.device!=self.device):
            raise ValueError('slot mask must be bool [batch,output_cells,edge_width] on the layer device')
        expected=[(2*self.in_channels+self.edge_channels,self.hidden_channels),(self.hidden_channels,),
                  (self.hidden_channels,self.out_channels),(self.out_channels,)]
        if any(p.shape!=shape or p.dtype!=dtypes.float32 or p.device!=self.device for p,shape in zip(self.parameters(),expected)):
            raise ValueError('edge MLP parameter shape/dtype/device mismatch')
        valid=self._edge_mask.reshape(1,no,width).expand(batch,no,width)
        if visibility is not None:
            observed=visibility[:,self._indices]
            valid=valid & observed[:,:,1:] & observed[:,:,:1]
        if slot_mask is not None:valid=valid & slot_mask
        active=valid.reshape(batch,no,width,1)
        gathered=self._gather(x)
        center=active.where(gathered[:,:,:1,:].expand(batch,no,width,self.in_channels),0.)
        neighbor=active.where(gathered[:,:,1:,:],0.)
        z=center.cat(neighbor,dim=-1)
        if self.edge_channels:z=z.cat(active.where(self._edge_features.reshape(1,no,width,self.edge_channels),0.),dim=-1)
        hidden=accurate_gelu(z.reshape(-1,z.shape[-1]).contiguous().matmul(self.input_weight,dtype=dtypes.float32)+self.input_bias)
        values=(hidden.matmul(self.output_weight,dtype=dtypes.float32)+self.output_bias).reshape(batch,no,width,self.out_channels)
        total=active.where(values,0.).sum(axis=2,dtype=dtypes.float32)
        if self.edge_reduction=='sum':return total
        count=valid.sum(axis=2).cast(dtypes.float32)
        return total/(count>0).where(count,1).reshape(batch,no,1)


class _EdgeReplay:
    """Output lifetime: from the second call on, TinyJit replay returns the same output buffer
    every time and the next call overwrites it. Copy a result (for example `.numpy()` or
    `.clone().realize()`) before calling again if you keep it."""
    def __init__(self,layer):
        self.layer,self.signature=layer,None
        self.parameters=tuple(layer.parameters())
        self._jit=TinyJit(lambda x,v,s:layer(x,v,slot_mask=s).realize())

    def __call__(self,x,visibility=None,*,slot_mask=None):
        self.layer._validate(x)
        current=self.layer.parameters()
        if len(current)!=len(self.parameters) or any(a is not b for a,b in zip(current,self.parameters)):
            raise ValueError('edge replay parameters cannot be replaced; assign into existing tensors')
        no,width=self.layer.stencil.output_count,self.layer.topology.indices.shape[1]-1
        for mask,shape in ((visibility,x.shape[:2]),(slot_mask,(x.shape[0],no,width))):
            if mask is not None and (not isinstance(mask,Tensor) or mask.shape!=shape or mask.dtype!=dtypes.bool or mask.device!=x.device):
                raise ValueError('edge replay mask shape/dtype/device mismatch')
        signature=tuple(None if t is None else (t.shape,t.dtype,t.device) for t in (x,visibility,slot_mask))
        if self.signature is None:self.signature=signature
        elif self.signature!=signature:raise ValueError('edge replay requires fixed input/mask signatures')
        return self._jit(x,visibility,slot_mask)
