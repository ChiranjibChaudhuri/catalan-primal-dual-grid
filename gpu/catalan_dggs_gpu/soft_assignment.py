"""Differentiable spherical scatter with explicit fixed, bounded candidates."""
import math
import numpy as np
from tinygrad import Tensor,dtypes
from .stencil import _integer


class FixedCandidateAssignment:
    """Compact spherical weights and sum/weighted-mean scatter.

    Candidate IDs are local cell indices `[points,candidates]`, with -1 padding.
    They remain fixed for every call/replay. Points are normalized to the unit
    sphere; the compact C1 kernel is `(1-chord_distance²/radius_chord²)_+²`.
    Each visible point normalizes weights over its supplied candidates. No
    derivative through candidate discovery or support changes is claimed.
    Normalization is differentiable while its total weight remains positive;
    no continuity/derivative claim applies where the last positive candidate
    leaves support. Supplied candidates do not certify global spherical cover.
    Visible positions/features must be finite. Directions with norm at most
    1e-12 are assigned zero support and zero point/value derivatives; no
    derivative across this discrete validity threshold is claimed.
    Scatter uses bounded cell-to-point-slot reverse tables, with a direct
    custom adjoint rather than a dense one-hot point/cell incidence matrix.
    """
    def __init__(self,cell_centers,candidate_ids,*,angular_radius,device='CUDA',max_padded_samples=14_000_000):
        maximum=_integer(max_padded_samples,1,2**31-1,'padded candidate cap')
        centers=np.asarray(cell_centers);ids=np.asarray(candidate_ids)
        if centers.dtype.kind not in 'fiu' or centers.ndim!=2 or centers.shape[1]!=3 or not 1<=len(centers)<=maximum:
            raise ValueError('cell centers must be finite [cells,3] unit vectors')
        centers=centers.astype(np.float64,copy=False)
        if not np.isfinite(centers).all():
            raise ValueError('cell centers must be finite [cells,3] unit vectors')
        if not np.allclose(np.linalg.norm(centers,axis=1),1.,atol=1e-7,rtol=1e-7):raise ValueError('cell centers must be unit vectors')
        if ids.ndim!=2 or 0 in ids.shape or ids.size>maximum or ids.dtype.kind not in 'iu':
            raise ValueError('candidate IDs must be a bounded nonempty integer matrix')
        if np.any(ids<-1) or np.any(ids>=len(centers)):raise ValueError('candidate index outside local cell domain')
        if any(not np.any(row>=0) or len(set(row[row>=0].tolist()))!=np.count_nonzero(row>=0) for row in ids):
            raise ValueError('each point needs nonempty unique candidates')
        if type(angular_radius) not in (int,float) or not math.isfinite(angular_radius) or not 0<angular_radius<math.pi:
            raise ValueError('angular radius must be finite and strictly between zero and pi')
        radius_squared=4.0*math.sin(0.5*angular_radius)**2
        if np.float32(radius_squared)<=0:raise ValueError('angular support is unresolved in float32')
        mask=ids>=0;safe=np.where(mask,ids,0).astype(np.int32)
        counts=np.bincount(ids[mask].astype(np.int64),minlength=len(centers));width=max(1,int(counts.max()))
        if len(centers)*width>maximum:raise ValueError('padded reverse candidates exceed allocation cap')
        reverse=np.zeros((len(centers),width),np.int32);positions=np.zeros(ids.size,np.int32);used=np.zeros(len(centers),np.int32)
        for flat,cell in enumerate(ids.ravel()):
            if cell>=0:
                reverse[cell,used[cell]]=flat;positions[flat]=int(cell)*width+used[cell];used[cell]+=1
        reverse_mask=np.arange(width)[None,:]<counts[:,None]
        self.point_count,self.candidate_count=ids.shape;self.cell_count=len(centers);self.reverse_width=width
        self.angular_radius=float(angular_radius);self.radius_chord_squared=float(np.float32(radius_squared))
        self.candidate_ids=ids.astype(np.int32).copy();self.candidate_ids.setflags(write=False)
        self._centers=Tensor(centers.astype(np.float32)[safe],device=device).is_param_(False).realize();self.device=self._centers.device
        self._mask=Tensor(mask,device=self.device).is_param_(False).realize()
        self._reverse=Tensor(reverse,device=self.device).is_param_(False).realize()
        self._reverse_mask=Tensor(reverse_mask,device=self.device).is_param_(False).realize()
        self._positions=Tensor(positions,device=self.device).is_param_(False).realize()
        self._flat_mask=Tensor(mask.reshape(-1),device=self.device).is_param_(False).realize()
        self._adjoint=self._scatter_gradient

    def _validate(self,points,visibility):
        if not isinstance(points,Tensor) or points.ndim!=3 or points.shape[0]<=0 or points.shape[1:]!=(self.point_count,3):
            raise ValueError('points must have shape [batch,points,3]')
        if points.dtype!=dtypes.float32 or points.device!=self.device:raise ValueError('points must be float32 on layer device')
        if points.shape[0]*max(self.point_count*self.candidate_count,self.cell_count*self.reverse_width)>2**31-1:
            raise ValueError('batched candidate index domain exceeds int32')
        if visibility is not None and (not isinstance(visibility,Tensor) or visibility.shape!=points.shape[:2]
                or visibility.dtype!=dtypes.bool or visibility.device!=self.device):raise ValueError('visibility must be bool [batch,points] on layer device')

    def weights(self,points,visibility=None):
        """Return `[batch,points,candidates]` normalized compact weights."""
        self._validate(points,visibility)
        batch=points.shape[0]
        valid=self._mask.reshape(1,self.point_count,self.candidate_count).expand(batch,self.point_count,self.candidate_count)
        safe=points
        if visibility is not None:
            valid=valid & visibility[:,:,None]
            fallback=Tensor([1.,0.,0.],device=self.device).reshape(1,1,3)
            safe=visibility[:,:,None].where(points,fallback)
        # Scale before squaring: finite FP32 coordinates can overflow their
        # squared norm. The scale cancels in unit normalization, so detaching
        # it preserves the derivative while avoiding an overflowing scale VJP.
        scale=safe.abs().max(axis=-1,keepdim=True).maximum(1e-12).detach()
        # Materialize the scaled values so algebraic rewrites cannot turn
        # their squared norm back into an overflowing unscaled sum of squares.
        scaled=(safe/scale).contiguous()
        norm_squared=(scaled*scaled).sum(axis=-1,keepdim=True)
        direction_valid=norm_squared>(1e-12/scale)**2
        valid=valid & direction_valid
        # Clamp before sqrt so a zero direction cannot create a 0*Inf VJP.
        norm=norm_squared.maximum(1e-24).sqrt()
        unit=scaled/norm
        difference=unit[:,:,None,:]-self._centers.reshape(1,self.point_count,self.candidate_count,3)
        squared=(difference*difference).sum(axis=-1)
        raw=valid.where((1.-squared/self.radius_chord_squared).maximum(0.)**2,0.)
        total=raw.sum(axis=-1,keepdim=True)
        return raw/(total>0).where(total,1.)

    def _scatter_gradient(self,gradient,call):
        source=call.src[1];batch,_,channels=source.shape
        upstream=Tensor(gradient).reshape(batch,-1,channels).contiguous()
        positions,mask=Tensor(call.src[3]),Tensor(call.src[4])
        dx=mask.reshape(1,-1,1).where(upstream[:,positions,:],0.)
        return (dx.uop,None,None,None)

    def _scatter(self,values):
        batch,_,_,channels=values.shape
        flat=values.reshape(batch,self.point_count*self.candidate_count,channels).contiguous()
        body=flat.as_param(0)[:,self._reverse.as_param(1),:]
        gathered=flat.call(self._reverse,self._positions,self._flat_mask,fxn=body,grad_fxn=self._adjoint)
        return self._reverse_mask.reshape(1,self.cell_count,-1,1).where(gathered,0.).sum(axis=2,dtype=dtypes.float32)

    def scatter(self,points,features,visibility=None,*,reduction='mean'):
        """Scatter safe point values by normalized support weights to all cells."""
        self._validate(points,visibility)
        if reduction not in ('sum','mean'):raise ValueError('scatter reduction must be sum or mean')
        if not isinstance(features,Tensor) or features.ndim!=3 or features.shape[:2]!=points.shape[:2] or features.shape[2]<=0:
            raise ValueError('features must have shape [batch,points,channels]')
        if features.dtype!=dtypes.float32 or features.device!=self.device:raise ValueError('features must be float32 on layer device')
        weights=self.weights(points,visibility)
        # Unassigned/hidden values cannot enter multiplication, even when NaN.
        active=weights>0
        safe=active[:,:,:,None].where(features[:,:,None,:],0.)
        result=self._scatter(safe*weights[:,:,:,None])
        if reduction=='sum':return result
        total=self._scatter(weights[:,:,:,None])
        return result/(total>0).where(total,1.)

    def __call__(self,points,features,visibility=None,*,reduction='mean'):
        return self.scatter(points,features,visibility,reduction=reduction)

    def parameters(self):return []
