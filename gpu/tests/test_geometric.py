import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from catalan_dggs_gpu import GeometricTopology

ROOT=Path(__file__).resolve().parents[2]


def _find_mbd():
    candidates=(
        ("target/release/mbd.exe","target/debug/mbd.exe","target/release/mbd","target/debug/mbd")
        if os.name=="nt"
        else ("target/release/mbd","target/debug/mbd","target/release/mbd.exe","target/debug/mbd.exe")
    )
    for rel in candidates:
        p=ROOT/rel
        if p.exists():return p
    raise FileNotFoundError("mbd binary not found; build with `cargo build --release --bin mbd`")


BINARY=_find_mbd()


def document():
    # Physical coarse areas [2,2], fine areas [1,1,2], shared third fine cell.
    return dict(schema="catalan-geometric-hierarchy-v1",layout="csr-input-rows-v1",configuration="0"*64,
        relation="children",inputLevel=1,outputLevel=0,inputRanks=["0","1","2"],outputRanks=["0","1"],
        offsets=[0,2,4],indices=[0,2,1,2],overlapAreas=[1.,1.,1.,1.],inputAreas=[1.,1.,2.],outputAreas=[2.,2.],
        areaUnits="steradians",relativeOverlapThreshold=2048*np.finfo(float).eps,relativeClosureTolerance=2e-9)


def physical_oracle(topology,features,visibility,upstream,normalization):
    """Independent scalar physical-area arithmetic, using NumPy's widest float."""
    expected=np.zeros((features.shape[0],topology.output_count,features.shape[-1]),dtype=np.longdouble)
    support=np.zeros_like(expected)
    gradient=np.zeros(features.shape,dtype=np.longdouble)
    available=visibility if visibility.ndim==3 else np.broadcast_to(visibility[:,:,None],features.shape)
    for row,(start,end) in enumerate(zip(topology.offsets,topology.offsets[1:])):
        for batch in range(features.shape[0]):
            for channel in range(features.shape[-1]):
                edges=[(int(j),np.longdouble(area)) for j,area in zip(topology.csr_indices[start:end],topology.overlap_areas[start:end]) if available[batch,j,channel]]
                total=sum((area for _,area in edges),np.longdouble(0))
                support[batch,row,channel]=total/np.longdouble(topology.output_areas[row])
                denominator=total if normalization=='available' else np.longdouble(topology.output_areas[row])
                if denominator:
                    for j,area in edges:
                        expected[batch,row,channel]+=np.longdouble(features[batch,j,channel])*area/denominator
                        gradient[batch,j,channel]+=np.longdouble(upstream[batch,row,channel])*area/denominator
    return expected.astype(np.float64),support.astype(np.float64),gradient.astype(np.float64)


class GeometricHostTests(unittest.TestCase):
    def test_oversized_json_integer_areas_raise_value_error(self):
        # OPS-01: a JSON integer too large for a double must not escape as OverflowError.
        for field in ("overlapAreas","inputAreas","outputAreas"):
            d=document();d[field][0]=10**400
            with self.subTest(field=field),self.assertRaises(ValueError):GeometricTopology.from_document(d)

    def test_fp64_reciprocal_rejects_invalid_flattened_lengths_before_device_access(self):
        from tinygrad import Tensor,Device,dtypes
        from tinygrad.uop.ops import UOp
        from unittest.mock import patch
        from catalan_dggs_gpu.weighted import _reciprocal
        # Tensor.empty builds only lazy metadata here. The boundary mock makes
        # any device lookup fail, so this test cannot allocate or launch CUDA.
        with patch.object(type(Device),'__getitem__',side_effect=AssertionError('unexpected device access')):
            for count in (0,2**32,UOp.variable('reciprocal_length',1,8)):
                with self.subTest(count=str(count)):
                    value=Tensor.empty(count,device='CUDA',dtype=dtypes.float64)
                    with self.assertRaises(ValueError): _reciprocal(value)

    def test_double_precision_physical_stream_keeps_double_precision(self):
        from tinygrad import Tensor,dtypes
        from catalan_dggs_gpu import GeometricReduce
        s=GeometricTopology.from_document(document())
        layer=GeometricReduce(s,1,dtype="float64",device="CPU")
        x=Tensor(np.array([[[1e15],[1e15-2],[1e15+1]]],dtype=np.float64),device="CPU")
        y=layer(x)
        dx=y.sum().gradient(x)[0]
        self.assertEqual(y.dtype,dtypes.float64)
        np.testing.assert_array_equal(y.numpy(),[[[1e15+.5],[1e15-.5]]])
        np.testing.assert_array_equal(dx.numpy(),[[[.5],[.5],[1]]])

    def test_fixed_weights_and_cache_are_exact_and_checked(self):
        s=GeometricTopology.from_document(document())
        np.testing.assert_array_equal(s.weights,[[.5,.5],[.5,.5]])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"areas.npz"; s.save(path)
            r=GeometricTopology.load(path)
            np.testing.assert_array_equal(r.overlap_areas,s.overlap_areas)
            np.testing.assert_array_equal(r.input_areas,s.input_areas)
        for key,value in [("overlapAreas",[0,1,1,1]),("overlapAreas",[1,1,np.nan,1]),
                          ("outputAreas",[2,3]),("inputAreas",[.1,1,2]),
                          ("areaUnits","m2"),("relativeClosureTolerance",1.0)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                GeometricTopology.from_document(dict(document(),**{key:value}))

    def test_native_bridge_has_complete_geometric_rows_in_both_directions(self):
        r=GeometricTopology.from_native(BINARY,0,relation="children",grid_args=("--family","hex","--aperture","7","--base","icosahedron","--hex-geometry","interpolating"))
        p=GeometricTopology.from_native(BINARY,1,relation="parents",grid_args=("--family","hex","--aperture","7","--base","icosahedron","--hex-geometry","interpolating"))
        self.assertTrue(np.any(p.degrees>1))
        for s in [r,p]:
            np.testing.assert_allclose(s.weights.sum(axis=1),1,atol=2e-7)
            self.assertEqual(len(s.cyclic_inputs),s.output_count)
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/"ordered.npz";s.save(path);restored=GeometricTopology.load(path)
                self.assertEqual(restored.central_inputs,s.central_inputs)
                self.assertEqual(restored.cyclic_inputs,s.cyclic_inputs)


class GeometricCudaTests(unittest.TestCase):
    def test_fp64_native_nonuniform_areas_masks_shared_vjp_and_replay(self):
        from tinygrad import Tensor,dtypes
        from catalan_dggs_gpu import GeometricReduce
        rng=np.random.default_rng(845)
        for relation,level in (('children',0),('parents',1)):
            topology=GeometricTopology.from_native(BINARY,level,relation=relation,grid_args=('--family','hex','--aperture','3','--base','icosahedron','--hex-geometry','interpolating'))
            self.assertGreater(np.ptp(topology.weights[topology.mask]),.01)
            for normalization in ('available','output_area'):
                for per_channel in (False,True):
                    with self.subTest(relation=relation,normalization=normalization,per_channel=per_channel):
                        layer=GeometricReduce(topology,2,dtype='float64',normalization=normalization)
                        runner=layer.compiled()
                        for iteration in range(4):
                            values=rng.normal(size=(2,topology.input_count,2)).astype(np.float64)
                            values[:,:,0]=1e15+.125*rng.integers(-8,9,size=(2,topology.input_count))
                            mask=rng.random(values.shape if per_channel else values.shape[:2])>.35
                            if per_channel: mask[1,:,0]=False
                            else: mask[1,:]=False
                            valid=mask if per_channel else np.broadcast_to(mask[:,:,None],values.shape)
                            values[~valid]=np.nan
                            upstream=rng.normal(size=(2,topology.output_count,2)).astype(np.float64)
                            expected,support,gradient=physical_oracle(topology,values,mask,upstream,normalization)
                            x=Tensor(values,device='CUDA').realize();visibility=Tensor(mask,device='CUDA').realize()
                            y,s=layer.with_support(x,visibility)
                            if iteration==0:
                                dx=y.gradient(x,gradient=Tensor(upstream,device='CUDA'))[0]
                                np.testing.assert_allclose(dx.numpy(),gradient,atol=3e-14,rtol=3e-14)
                            self.assertEqual(y.dtype,dtypes.float64)
                            np.testing.assert_allclose(s.numpy(),support if per_channel else support[:,:,0],atol=3e-15,rtol=3e-15)
                            for actual in (y.numpy(),runner(x,visibility).numpy()):
                                self.assertTrue(np.isfinite(actual).all())
                                np.testing.assert_allclose(actual[:,:,0],expected[:,:,0],atol=.5,rtol=0)
                                np.testing.assert_allclose(actual[:,:,1],expected[:,:,1],atol=3e-14,rtol=3e-14)

    def test_local_fp64_reciprocal_has_double_precision_vjp_without_renderer_mutation(self):
        from tinygrad import Tensor,Device
        from tinygrad.renderer.ptx import PTXRenderer
        from catalan_dggs_gpu.weighted import _reciprocal
        renderer=Device['CUDA'].renderer
        class_operations=PTXRenderer.code_for_op
        instance_operations=renderer.code_for_op
        values=np.array([.3,.7,1.3,2.,1e-100,1e100],dtype=np.float64)
        x=Tensor(values,device='CUDA')
        y=_reciprocal(x)
        dx=y.sum().gradient(x)[0]
        np.testing.assert_allclose(y.numpy(),1/values,atol=0,rtol=2e-15)
        np.testing.assert_allclose(dx.numpy(),-1/(values*values),atol=0,rtol=2e-15)
        self.assertIs(PTXRenderer.code_for_op,class_operations)
        self.assertIs(renderer.code_for_op,instance_operations)

    def test_fp64_gpu_physical_values_masks_and_shared_gradient(self):
        from tinygrad import Tensor,dtypes
        from catalan_dggs_gpu import GeometricReduce
        layer=GeometricReduce(GeometricTopology.from_document(document()),2,dtype="float64")
        x=Tensor(np.array([[[1e15,np.nan],[1e15-2,4],[1e15+1,8]]],dtype=np.float64),device="CUDA")
        visible=Tensor(np.array([[[True,False],[True,True],[True,True]]]),device="CUDA")
        y,support=layer.with_support(x,visible)
        dx=y.sum().gradient(x)[0]
        self.assertEqual(y.dtype,dtypes.float64)
        np.testing.assert_array_equal(y.numpy(),[[[1e15+.5,8],[1e15-.5,6]]])
        np.testing.assert_array_equal(support.numpy(),[[[1,.5],[1,1]]])
        np.testing.assert_array_equal(dx.numpy(),[[[.5,0],[.5,.5],[1,1.5]]])

    def test_variable_visibility_renormalizes_each_channel(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu import GeometricReduce
        s=GeometricTopology.from_document(document())
        layer=GeometricReduce(s,2)
        x=Tensor(np.array([[[np.nan,2],[4,np.inf],[6,8]]],dtype=np.float32),device="CUDA")
        v=Tensor(np.array([[[False,True],[True,False],[True,True]]]),device="CUDA")
        y,support=layer.with_support(x,v)
        dx=y.sum().gradient(x)[0]
        np.testing.assert_allclose(y.numpy(),[[[6,5],[5,8]]])
        np.testing.assert_allclose(support.numpy(),[[[.5,1],[1,.5]]])
        np.testing.assert_allclose(dx.numpy(),[[[0,.5],[.5,0],[1.5,1.5]]])

    def test_masked_weighted_forward_and_shared_gradient_for_both_precisions(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu import GeometricReduce
        for dtype in ["float32","float16"]:
            s=GeometricTopology.from_document(document())
            layer=GeometricReduce(s,2,dtype=dtype)
            x=np.array([[[np.nan,np.inf],[2,4],[6,8]],[[9,8],[2,1],[5,4]]],dtype=dtype)
            visible=np.array([[False,True,True],[False,False,False]])
            tx=Tensor(x,device="CUDA")
            y,support=layer.with_support(tx,Tensor(visible,device="CUDA"))
            grad=y.sum().gradient(tx)[0]
            np.testing.assert_allclose(y.numpy(),[[[6,8],[4,6]],[[0,0],[0,0]]])
            np.testing.assert_allclose(support.numpy(),[[.5,1],[0,0]])
            np.testing.assert_allclose(grad.numpy(),[[[0,0],[.5,.5],[1.5,1.5]],[[0,0],[0,0],[0,0]]])

    def test_physical_output_area_normalization_and_dynamic_replay(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu import GeometricReduce
        s=GeometricTopology.from_document(document())
        x=Tensor(np.array([[[1],[2],[3]]],dtype=np.float32),device="CUDA").realize()
        physical=GeometricReduce(s,1,normalization="output_area")
        np.testing.assert_allclose(physical(x).numpy(),[[[2],[2.5]]])
        visible=Tensor(np.array([[False,True,True]]),device="CUDA")
        np.testing.assert_allclose(physical(x,visible).numpy(),[[[1.5],[2.5]]])
        layer=GeometricReduce(s,1); runner=layer.compiled()
        for mask in [[True,True,True],[False,True,True],[True,True,False],[False,False,False],[True,False,True]]:
            v=Tensor(np.array([mask]),device="CUDA").realize()
            actual=runner(x,v).numpy()
            expected=[]
            for i,(a,b) in enumerate(zip(s.offsets,s.offsets[1:])):
                value=weight=0.
                for j,area in zip(s.csr_indices[a:b],s.overlap_areas[a:b]):
                    if mask[j]: value+=area*x.numpy()[0,j,0]; weight+=area
                expected.append(value/weight if weight else 0)
            np.testing.assert_allclose(actual.reshape(-1),expected)
        with self.assertRaises(ValueError): layer(x,Tensor.ones(1,3,device="CUDA"))
