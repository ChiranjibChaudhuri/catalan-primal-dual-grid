"""Positive two-point native-dual finite volumes with bounded sparse adjoints.

Mass/energy identities apply to a complete reciprocal domain (or the visible
subdomain with pairwise edge gates). General divergence fluxes must be
antisymmetric on reciprocal edges for a global mass claim. These are graph
finite-volume identities, not universal spherical Laplace convergence claims.
"""
import math
import numpy as np
from tinygrad import Tensor, TinyJit, dtypes
from .metric import FiniteVolumeTopology
from .operators import TopologyReduce
from .topology import SparseTopology


class FiniteVolumeOperator(TopologyReduce):
    """Outward edge gradient, flux divergence, diffusion and their exact VJPs.

    Hidden values are selected out before subtraction/multiplication. Both
    endpoint observations must be visible; there is no available-area renormalization.
    Unit-sphere lengths/areas become physical lengths/areas through R and R².
    """
    def __init__(self,metric,channels,*,device='CUDA',dtype='float32',units='unit-sphere'):
        if not isinstance(metric,FiniteVolumeTopology):raise TypeError('validated FiniteVolumeTopology required')
        if dtype in ('float64',dtypes.float64):host_dtype=np.float64;selected=dtypes.float64
        elif dtype in ('float32',dtypes.float32):host_dtype=np.float32;selected=dtypes.float32
        else:raise ValueError('finite volume supports float32 or float64')
        if units not in ('unit-sphere','physical'):raise ValueError('invalid finite-volume units')
        metric.topology.require_complete_support()
        stable=metric.max_stable_step(units)
        radius=metric.radius_meters if units=='physical' else 1.
        active=metric.active
        # Form every coefficient directly from the binary64 metric, then cast
        # once for the requested execution precision. Factor out mean cell area
        # from the Laplacian stencil so inner reductions sum dimensionless O(1)
        # weights before applying the global 1/(mean_area * R^2) scale.
        gradient=np.zeros(active.shape,dtype=np.float64)
        divergence=np.zeros_like(gradient)
        laplacian_norm=np.zeros_like(gradient)
        areas=np.broadcast_to(metric.output_areas[:,None],active.shape)
        mean_area=float(np.mean(metric.output_areas))
        laplacian_scale_f64=1./(mean_area*radius*radius)
        with np.errstate(over='ignore',under='ignore',invalid='ignore',divide='ignore'):
            gradient[active]=1./metric.edge_distances[active]/radius
            divergence[active]=metric.dual_lengths[active]/areas[active]/radius
            laplacian_norm[active]=metric.conductances[active]*(mean_area/areas[active])
            coefficients=[array.astype(host_dtype) for array in (gradient,divergence,laplacian_norm)]
            laplacian_scale=host_dtype(laplacian_scale_f64)
        if (any(not np.isfinite(array).all() or np.any(array[active]<=0) for array in coefficients)
                or not np.isfinite(laplacian_scale) or laplacian_scale<=0):
            raise ValueError('requested precision/units cannot resolve finite-volume coefficients')
        topology=SparseTopology.from_stencil(metric.topology,include_center=True)
        super().__init__(topology,channels,device=device,dtype='float32')
        self.metric,self.units=metric,units
        self.dtype=self._accumulator=selected
        self.max_stable_step=stable
        self._mean_area_r2=mean_area*radius*radius
        self._laplacian_scale=float(laplacian_scale)
        self._edge_width=topology.indices.shape[1]-1
        self._edge_mask=Tensor(active[:,:self._edge_width].copy(),device=self.device).is_param_(False).realize()
        self._flux_mask=Tensor(active.copy(),device=self.device).is_param_(False).realize()
        self._gradient_coefficient=Tensor(coefficients[0][:,:self._edge_width].copy(),device=self.device).is_param_(False).realize()
        self._divergence_coefficient=Tensor(coefficients[1],device=self.device).is_param_(False).realize()
        self._laplacian_coefficient=Tensor(coefficients[2][:,:self._edge_width].copy(),device=self.device).is_param_(False).realize()

    def _validate_visibility(self,x,visibility):
        self._validate(x)
        if visibility is not None and (not isinstance(visibility,Tensor) or visibility.shape not in (x.shape[:2],x.shape)
                or visibility.dtype!=dtypes.bool or visibility.device!=self.device):
            raise ValueError('visibility must be bool [batch,input_cells] or [batch,input_cells,channels] on layer device')

    def _components(self,x,visibility):
        self._validate_visibility(x,visibility)
        batch,no,width=x.shape[0],self.metric.output_count,self._edge_width
        samples=self._gather(x)
        center=samples[:,:,0,:]
        valid=self._edge_mask.reshape(1,no,width,1)
        if visibility is not None:
            visible=visibility[:,self._indices] if visibility.ndim==2 else visibility[:,self._indices,:]
            if visibility.ndim==2:
                center_visible=visible[:,:,0].reshape(batch,no,1)
                pair=(visible[:,:,1:] & visible[:,:,:1]).reshape(batch,no,width,1)
            else:
                center_visible=visible[:,:,0,:]
                pair=visible[:,:,1:,:] & visible[:,:,:1,:]
            valid=valid & pair
            safe_center=center_visible.where(center,0)
        else:safe_center=center
        # Select both operands before arithmetic, so hidden NaN/Inf has no
        # forward contribution and exactly zero input derivative.
        difference=valid.where(samples[:,:,1:,:],0)-valid.where(center.reshape(batch,no,1,self.in_channels),0)
        return difference,safe_center

    def edge_gradient(self,x,visibility=None):
        difference,_=self._components(x,visibility)
        value=difference*self._gradient_coefficient.reshape(1,self.metric.output_count,self._edge_width,1)
        # All-pentagon levels have five actual edge columns in the sparse
        # gather; the public flux interface always has six with zero padding.
        return value if self._edge_width==6 else value.pad((None,None,(0,6-self._edge_width),None))

    def divergence(self,flux):
        if not isinstance(flux,Tensor):raise TypeError('flux must be a tinygrad Tensor')
        if flux.ndim!=4 or flux.shape[0]<=0 or flux.shape[1:]!=(self.metric.output_count,6,self.in_channels):
            raise ValueError('flux must have shape [batch,output_cells,6,channels]')
        if flux.dtype!=self.dtype or flux.device!=self.device:raise ValueError('flux dtype/device mismatch')
        valid=self._flux_mask.reshape(1,self.metric.output_count,6,1)
        safe=valid.where(flux,0)
        return (safe*self._divergence_coefficient.reshape(1,self.metric.output_count,6,1)).sum(axis=2,dtype=self._accumulator)

    def laplacian(self,x,visibility=None,*,strategy=None):
        if strategy not in (None,'fused'):raise ValueError('finite-volume strategy must be fused')
        difference,_=self._components(x,visibility)
        norm_sum=(difference*self._laplacian_coefficient.reshape(1,self.metric.output_count,self._edge_width,1)).sum(axis=2,dtype=self._accumulator)
        return norm_sum*self._laplacian_scale

    def __call__(self,x,visibility=None,*,strategy=None):
        return self.laplacian(x,visibility,strategy=strategy)

    def _validate_dt(self,dt):
        if type(dt) not in (int,float) or dt<0 or dt>self.max_stable_step or not math.isfinite(dt):
            raise ValueError('diffusion step must be finite, nonnegative and at most the declared CFL bound')
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):
            host_dtype=np.float64 if self.dtype==dtypes.float64 else np.float32
            execution_step=host_dtype(dt)
        # Nearest F32 can round a valid endpoint slightly beyond CFL. Use the
        # adjacent representable value toward zero in that one-sided case.
        if np.isfinite(execution_step) and float(execution_step)>self.max_stable_step:
            execution_step=np.nextafter(execution_step,host_dtype(0))
        if not np.isfinite(execution_step) or dt>0 and execution_step<=0:
            raise ValueError('diffusion step is not representable in the execution precision')
        return float(execution_step)

    def diffuse(self,x,dt,visibility=None):
        """Advance with an execution-precision step bounded by CFL.

        A cast crossing the CFL endpoint is rounded toward zero. Positive
        steps casting to zero or infinity are rejected; exact zero is valid.
        """
        dt=self._validate_dt(dt)
        difference,center=self._components(x,visibility)
        host_dtype=np.float64 if self.dtype==dtypes.float64 else np.float32
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):
            alpha_val=host_dtype(dt/self._mean_area_r2)
        if np.isfinite(alpha_val) and float(alpha_val)*self._mean_area_r2>dt:
            alpha_val=np.nextafter(alpha_val,host_dtype(0))
        if not np.isfinite(alpha_val) or (dt>0 and alpha_val<=0):
            raise ValueError('diffusion alpha is not representable in the execution precision')
        alpha=float(alpha_val)
        norm_sum=(difference*self._laplacian_coefficient.reshape(1,self.metric.output_count,self._edge_width,1)).sum(axis=2,dtype=self._accumulator)
        return center+alpha*norm_sum

    def compiled(self,strategy=None,*,dt=None):
        if strategy not in (None,'fused'):raise ValueError('finite-volume strategy must be fused')
        if dt is not None:dt=self._validate_dt(dt)
        return _FiniteVolumeReplay(self,dt)


class _FiniteVolumeReplay:
    def __init__(self,layer,dt):
        self.layer,self.dt=layer,dt
        self.signature=None
        self._configuration=(layer.metric,layer.units,layer.dtype)
        operation=lambda x,v:layer(x,v) if dt is None else layer.diffuse(x,dt,v)
        self._masked=TinyJit(lambda x,v:operation(x,v).realize())
        self._unmasked=TinyJit(lambda x:operation(x,None).realize())

    def __call__(self,x,visibility=None):
        self.layer._validate_visibility(x,visibility)
        if (self.layer.metric,self.layer.units,self.layer.dtype)!=self._configuration:
            raise ValueError('finite-volume configuration changed; rebuild replay')
        signature=(x.shape,x.dtype,x.device,None if visibility is None else (visibility.shape,visibility.dtype,visibility.device))
        if self.signature is None:self.signature=signature
        elif self.signature!=signature:raise ValueError('finite-volume replay requires fixed feature/visibility signatures')
        return self._unmasked(x) if visibility is None else self._masked(x,visibility)
