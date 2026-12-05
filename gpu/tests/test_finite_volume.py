"""Independent host/matrix and device checks for positive native finite volumes."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BINARY=ROOT/'target/debug'/('mbd.exe' if os.name=='nt' else 'mbd')
SAMPLE=ROOT/'experiments/finite-volume-v0.8/sample-pentagon-patch.json'
DEVICE=os.environ.get('FV_TEST_DEVICE','CPU')
ERRORS={}


def native(level=1,aperture=4,zones=None):
    from catalan_dggs_gpu.metric import FiniteVolumeTopology
    return FiniteVolumeTopology.from_native(BINARY,level,grid_args=('--family','hex','--aperture',str(aperture),'--base','icosahedron','--hex-geometry','interpolating'),zones=zones)


def matrices(metric, visibility=None, batch=1, channels=1, physical=False):
    """Literal scalar two-point graph formula, independent of device tables."""
    result=np.zeros((batch,channels,metric.output_count,metric.input_count),dtype=np.longdouble)
    available=np.ones((batch,metric.input_count,channels),dtype=bool) if visibility is None else np.asarray(visibility)
    if available.ndim==2: available=np.broadcast_to(available[:,:,None],(batch,metric.input_count,channels))
    for i,(row,degree) in enumerate(zip(metric.topology.indices,metric.topology.degrees)):
        center=int(row[0])
        for slot in range(int(degree)):
            neighbor=int(row[slot+1])
            coefficient=np.longdouble(metric.dual_lengths[i,slot])/np.longdouble(metric.edge_distances[i,slot])/np.longdouble(metric.output_areas[i])
            if physical: coefficient/=np.longdouble(metric.radius_meters)**2
            for b in range(batch):
                for c in range(channels):
                    if available[b,center,c] and available[b,neighbor,c]:
                        result[b,c,i,neighbor]+=coefficient
                        result[b,c,i,center]-=coefficient
    return result


def oracle(metric, values, visibility=None, physical=False):
    matrix=matrices(metric,visibility,values.shape[0],values.shape[2],physical)
    safe=np.where(np.isfinite(values),values,0).astype(np.longdouble)
    return np.einsum('bcij,bjc->bic',matrix,safe).astype(values.dtype),matrix


class FiniteVolumeHostTests(unittest.TestCase):
    def test_native_metric_loader_api_is_available(self):
        self.assertIsNotNone(importlib.util.find_spec('catalan_dggs_gpu.metric'),'validated native finite-volume interchange is missing')
        from catalan_dggs_gpu.metric import FiniteVolumeTopology
        metric=FiniteVolumeTopology.from_document(json.loads(SAMPLE.read_text()))
        self.assertAlmostEqual(metric.max_stable_unit_step,.3177633233963157,places=15)

    def test_sample_and_cache_preserve_float64_geometry_without_gpu_import(self):
        from catalan_dggs_gpu.metric import FiniteVolumeTopology
        document=json.loads(SAMPLE.read_text())
        metric=FiniteVolumeTopology.from_document(document)
        self.assertEqual((metric.input_count,metric.output_count),(6,1))
        self.assertEqual(metric.topology.degrees.tolist(),[5])
        self.assertEqual(metric.conductances.dtype,np.float64)
        self.assertFalse(metric.conductances.flags.writeable)
        self.assertEqual(metric.conductances[0,5],0)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'metric.npz';metric.save(path)
            restored=FiniteVolumeTopology.load(path)
            self.assertEqual(restored.to_document(),metric.to_document())
            with np.load(path,allow_pickle=False) as archive:
                arrays={key:archive[key] for key in archive.files}
                self.assertTrue(all(value.dtype.kind!='O' for value in arrays.values()))
            arrays['conductances']=arrays['conductances'].copy();arrays['conductances'][0,0]*=2
            np.savez(path,**arrays)
            with self.assertRaises(ValueError): FiniteVolumeTopology.load(path)
            metric.save(path)
            with np.load(path,allow_pickle=False) as archive:arrays={key:archive[key] for key in archive.files}
            arrays['edgeDistances']=arrays['edgeDistances'].astype(np.float32)
            np.savez(path,**arrays)
            with self.assertRaises(ValueError):FiniteVolumeTopology.load(path)
            metric.save(path)
            with self.assertRaises(ValueError):FiniteVolumeTopology.load(path,max_metric_values=24)
            with np.load(path,allow_pickle=False) as archive:arrays={key:archive[key] for key in archive.files}
            arrays['edgeDistances']=np.zeros((100,6),dtype=np.float64)
            np.savez(path,**arrays)
            with self.assertRaises(ValueError):FiniteVolumeTopology.load(path)
        code='import sys;from catalan_dggs_gpu.metric import FiniteVolumeTopology;assert "tinygrad" not in sys.modules'
        subprocess.run([sys.executable,'-c',code],check=True)

    def test_corrupt_weights_padding_identity_units_and_support_are_rejected(self):
        from catalan_dggs_gpu.metric import FiniteVolumeTopology
        source=json.loads(SAMPLE.read_text())
        mutations=[]
        for field,value in [('schema','future'),('configuration','1'*64),('level',True),
                            ('radiusMeters',0),('maxStableUnitStep',100.),('geometryScope','all-level-proof')]:
            d=copy.deepcopy(source);d[field]=value;mutations.append(d)
        for field in ('inputAreas','outputAreas','edgeDistances','dualLengths','conductances'):
            for value in (0.,-1.,float('nan'),True):
                d=copy.deepcopy(source)
                if isinstance(d[field][0],list): d[field][0][0]=value
                else:d[field][0]=value
                mutations.append(d)
        for field in ('edgeDistances','dualLengths','conductances'):
            d=copy.deepcopy(source);d[field][0][5]=1.;mutations.append(d)
        d=copy.deepcopy(source);d['units']['areas']='m2';mutations.append(d)
        d=copy.deepcopy(source);d['sharedVertexMatching']['relativeTolerance']=1.;mutations.append(d)
        d=copy.deepcopy(source);d['topology'].pop('support');mutations.append(d)
        d=copy.deepcopy(source);d['topology']['support'].update(complete=False,rowComplete=[False]);mutations.append(d)
        for i,d in enumerate(mutations):
            with self.subTest(i=i),self.assertRaises(ValueError):FiniteVolumeTopology.from_document(d)
        for limits in (dict(max_input_cells=5),dict(max_output_cells=0),dict(max_samples=6),dict(max_metric_values=24)):
            with self.assertRaises(ValueError):FiniteVolumeTopology.from_document(source,**limits)

    def test_oversized_json_integers_raise_value_error(self):
        # OPS-01: a JSON integer too large for a double must not escape as OverflowError.
        from catalan_dggs_gpu.metric import FiniteVolumeTopology
        source=json.loads(SAMPLE.read_text())
        for field in ('radiusMeters','maxStableUnitStep','inputAreas','outputAreas','edgeDistances','dualLengths','conductances'):
            d=copy.deepcopy(source)
            if not isinstance(d[field],list):d[field]=10**400
            elif isinstance(d[field][0],list):d[field][0][0]=10**400
            else:d[field][0]=10**400
            with self.subTest(field=field),self.assertRaises(ValueError):FiniteVolumeTopology.from_document(d)

    def test_full_metric_reciprocity_areas_cfl_and_patch_rows(self):
        from catalan_dggs_gpu.metric import FiniteVolumeTopology
        for aperture in (3,4,7,13):
            full=native(aperture=aperture)
            self.assertAlmostEqual(float(full.input_areas.sum()),4*np.pi,places=11)
            np.testing.assert_array_equal(full.input_areas,full.output_areas)
            self.assertAlmostEqual(full.max_stable_unit_step,float(np.min(full.output_areas/full.conductances.sum(axis=1))),places=15)
            selected=[full.topology.support.output_ids[i] for i in (0,full.output_count-1)]
            patch=native(aperture=aperture,zones=selected)
            np.testing.assert_array_equal(patch.conductances,full.conductances[[0,-1]])
            for field in ('edge_distances','dual_lengths','output_areas'):
                np.testing.assert_array_equal(getattr(patch,field),getattr(full,field)[[0,-1]])
            d=full.to_document();d['conductances'][0][0]*=1.1
            with self.assertRaises(ValueError):FiniteVolumeTopology.from_document(d)
            d=full.to_document();d['inputAreas'][0]*=1.1;d['outputAreas'][0]*=1.1
            with self.assertRaises(ValueError):FiniteVolumeTopology.from_document(d)

    def test_independent_matrix_has_constants_mass_adjoint_energy_and_cfl(self):
        metric=native();matrix=matrices(metric)[0,0]
        area=metric.input_areas.astype(np.longdouble)
        x=np.sin(np.arange(metric.input_count)*.31).astype(np.longdouble)
        y=np.cos(np.arange(metric.input_count)*.27).astype(np.longdouble)
        np.testing.assert_allclose(matrix.sum(axis=1),0,atol=1e-14)
        self.assertLess(abs(float(area@(matrix@x))),1e-13)
        self.assertLess(abs(float((area*x)@(matrix@y)-(area*y)@(matrix@x))),1e-13)
        self.assertLess(float((area*x)@(matrix@x)),0)
        advanced=x+metric.max_stable_unit_step*(matrix@x)
        self.assertGreaterEqual(float(advanced.min()),float(x.min())-1e-14)
        self.assertLessEqual(float(advanced.max()),float(x.max())+1e-14)


class FiniteVolumeTensorTests(unittest.TestCase):
    def test_diffusion_rejects_steps_unrepresentable_in_execution_precision(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu.metric import FiniteVolumeTopology
        from catalan_dggs_gpu.physics import FiniteVolumeOperator
        metric=FiniteVolumeTopology.from_native(BINARY,0,grid_args=('--family','hex','--aperture','3','--base','icosahedron','--hex-geometry','interpolating','--surface','sphere','--radius','1e22'))
        layer=FiniteVolumeOperator(metric,1,device=DEVICE,dtype='float32',units='physical')
        x=Tensor(np.eye(metric.input_count,dtype=np.float32)[:1,:,None],device=DEVICE)
        for step in (.5*layer.max_stable_step,1e-100):
            with self.subTest(step=step),self.assertRaises(ValueError):layer.diffuse(x,step)
        # The guard applies to execution precision, not an arbitrary global
        # cutoff: binary64 can represent the same large physical step.
        double=FiniteVolumeOperator(metric,1,device=DEVICE,dtype='float64',units='physical')
        y=double.diffuse(Tensor(x.numpy().astype(np.float64),device=DEVICE),.5*double.max_stable_step)
        self.assertTrue(np.isfinite(y.numpy()).all())
        regular=FiniteVolumeOperator(native(level=0),1,device=DEVICE,dtype='float32')
        # This native CFL endpoint rounds upward under nearest binary32.
        self.assertGreater(float(np.float32(regular.max_stable_step)),regular.max_stable_step)
        replay=regular.compiled(dt=regular.max_stable_step)
        self.assertLessEqual(replay.dt,regular.max_stable_step)
        self.assertGreater(replay.dt,0)
        self.assertTrue(np.isfinite(replay(x).numpy()).all())

    def test_laplacian_forward_and_transpose_gradient_match_independent_matrices(self):
        self.assertIsNotNone(importlib.util.find_spec('catalan_dggs_gpu.physics'),'physical finite-volume operators are missing')
        from tinygrad import Tensor
        from catalan_dggs_gpu.physics import FiniteVolumeOperator
        metric=native();rng=np.random.default_rng(238)
        for dtype,tolerance in [('float32',2e-5),('float64',3e-13)]:
            layer=FiniteVolumeOperator(metric,2,device=DEVICE,dtype=dtype)
            for per_channel in (False,True):
                values=rng.normal(size=(2,metric.input_count,2)).astype(dtype)
                visible=rng.random(values.shape if per_channel else values.shape[:2])>.25
                broadcast=visible if per_channel else np.broadcast_to(visible[:,:,None],values.shape)
                values[~broadcast]=np.nan
                expected,matrix=oracle(metric,values,visible)
                upstream=rng.normal(size=expected.shape).astype(dtype)
                x=Tensor(values,device=DEVICE);mask=Tensor(visible,device=DEVICE)
                actual=layer(x,mask);dx=actual.gradient(x,gradient=Tensor(upstream,device=DEVICE))[0].numpy()
                expected_dx=np.einsum('bcij,bic->bjc',matrix,upstream.astype(np.longdouble)).astype(dtype)
                np.testing.assert_allclose(actual.numpy(),expected,atol=tolerance,rtol=tolerance)
                np.testing.assert_allclose(dx,expected_dx,atol=tolerance,rtol=tolerance)
                self.assertTrue(np.isfinite(actual.numpy()).all())
                np.testing.assert_array_equal(dx[~broadcast],0)
                ERRORS[f'{DEVICE}-{dtype}-laplacian-{per_channel}']=float(np.max(np.abs(actual.numpy()-expected)))
                ERRORS[f'{DEVICE}-{dtype}-laplacian-dx-{per_channel}']=float(np.max(np.abs(dx-expected_dx)))

    def test_edge_gradient_divergence_and_both_adjoints_handle_pentagon_padding(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu.physics import FiniteVolumeOperator
        from catalan_dggs_gpu.metric import FiniteVolumeTopology
        metric=FiniteVolumeTopology.from_document(json.loads(SAMPLE.read_text()));rng=np.random.default_rng(39)
        for dtype,tolerance in [('float32',2e-6),('float64',3e-14)]:
            layer=FiniteVolumeOperator(metric,2,device=DEVICE,dtype=dtype)
            values=rng.normal(size=(2,metric.input_count,2)).astype(dtype)
            x=Tensor(values,device=DEVICE);gradient=layer.edge_gradient(x)
            expected=np.zeros((2,1,6,2),dtype=dtype);dx=np.zeros_like(values)
            upstream=rng.normal(size=expected.shape).astype(dtype)
            for slot in range(5):
                neighbor=metric.topology.indices[0,slot+1];center=metric.topology.indices[0,0]
                expected[:,0,slot]=(values[:,neighbor]-values[:,center])/metric.edge_distances[0,slot]
                dx[:,neighbor]+=upstream[:,0,slot]/metric.edge_distances[0,slot]
                dx[:,center]-=upstream[:,0,slot]/metric.edge_distances[0,slot]
            np.testing.assert_allclose(gradient.numpy(),expected,atol=tolerance,rtol=tolerance)
            np.testing.assert_allclose(gradient.gradient(x,gradient=Tensor(upstream,device=DEVICE))[0].numpy(),dx,atol=tolerance,rtol=tolerance)
            np.testing.assert_allclose(layer.divergence(gradient).numpy(),layer(x).numpy(),atol=tolerance,rtol=tolerance)
            flux=rng.normal(size=expected.shape).astype(dtype);flux[:,:,5,:]=np.nan
            tf=Tensor(flux,device=DEVICE);divergence=layer.divergence(tf)
            safe=flux.copy();safe[:,:,5,:]=0
            coefficient=metric.dual_lengths/metric.output_areas[:,None]
            np.testing.assert_allclose(divergence.numpy(),(safe*coefficient[None,:,:,None]).sum(axis=2),atol=tolerance,rtol=tolerance)
            expected_df=np.broadcast_to(coefficient[None,:,:,None],flux.shape)
            np.testing.assert_allclose(divergence.sum().gradient(tf)[0].numpy(),expected_df,atol=tolerance,rtol=tolerance)

    def test_full_grid_masked_mass_energy_cfl_and_physical_units(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu.physics import FiniteVolumeOperator
        metric=native();rng=np.random.default_rng(441)
        for dtype,tolerance in [('float32',3e-6),('float64',3e-14)]:
            layer=FiniteVolumeOperator(metric,1,device=DEVICE,dtype=dtype)
            values=rng.normal(size=(1,metric.input_count,1)).astype(dtype)
            visible=rng.random(values.shape[:2])>.25
            hidden=values.copy();hidden[~visible]=np.nan
            x=Tensor(hidden,device=DEVICE);mask=Tensor(visible,device=DEVICE)
            laplacian=layer(x,mask).numpy()
            self.assertLess(abs(float(np.sum(laplacian[0,:,0]*metric.output_areas))),tolerance*10)
            np.testing.assert_array_equal(laplacian[0,~visible[0],0],0)
            advanced=layer.diffuse(x,metric.max_stable_unit_step,mask).numpy()
            np.testing.assert_array_equal(advanced[0,~visible[0],0],0)
            self.assertGreaterEqual(float(advanced[0,visible[0],0].min()),float(values[0,visible[0],0].min())-tolerance)
            self.assertLessEqual(float(advanced[0,visible[0],0].max()),float(values[0,visible[0],0].max())+tolerance)
            full=Tensor(values,device=DEVICE)
            constant=Tensor(np.ones_like(values),device=DEVICE)
            np.testing.assert_array_equal(layer(constant).numpy(),0)
            y=layer(full).numpy()[0,:,0]
            energy=float(np.sum(values[0,:,0]*y*metric.output_areas))
            self.assertLess(energy,0)
            expected_energy=0.
            edge_values=layer.edge_gradient(full).numpy()
            positions={rank:i for i,rank in enumerate(metric.output_ranks)}
            for i,(row,degree) in enumerate(zip(metric.topology.indices,metric.topology.degrees)):
                for slot in range(int(degree)):
                    neighbor=int(row[slot+1]);difference=float(values[0,neighbor,0]-values[0,int(row[0]),0])
                    expected_energy-=.5*metric.conductances[i,slot]*difference*difference
                    other=positions[metric.input_ranks[neighbor]]
                    reverse=next(k for k in range(int(metric.topology.degrees[other])) if metric.topology.indices[other,k+1]==row[0])
                    np.testing.assert_array_equal(edge_values[:,i,slot],-edge_values[:,other,reverse])
            self.assertLess(abs(energy-expected_energy),tolerance*max(1,abs(expected_energy))*4)
            divgrad=layer.divergence(layer.edge_gradient(full)).numpy()
            np.testing.assert_allclose(divgrad,layer(full).numpy(),atol=tolerance*10,rtol=tolerance*10)
            self.assertLess(abs(float(np.sum(divgrad[0,:,0]*metric.output_areas))),tolerance*10)
            physical=FiniteVolumeOperator(metric,1,device=DEVICE,dtype=dtype,units='physical')
            np.testing.assert_allclose(physical(full).numpy(),layer(full).numpy()/metric.radius_meters**2,atol=0,rtol=tolerance*4)
            np.testing.assert_allclose(physical.diffuse(full,metric.max_stable_unit_step*metric.radius_meters**2).numpy(),layer.diffuse(full,metric.max_stable_unit_step).numpy(),atol=tolerance,rtol=tolerance)
            for bad in (-1,True,float('nan'),metric.max_stable_unit_step*1.001):
                with self.assertRaises(ValueError):layer.diffuse(full,bad)
            all_hidden=Tensor(np.zeros_like(visible),device=DEVICE)
            np.testing.assert_array_equal(layer.diffuse(x,0,all_hidden).numpy(),0)

    def test_patch_rows_and_shared_input_gradients_match_full_grid(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu.physics import FiniteVolumeOperator
        full=native();ids=full.topology.support.output_ids
        patch=native(zones=[ids[0],ids[-1]])
        inputs=np.array([full.input_ranks.index(rank) for rank in patch.input_ranks]);rows=np.array([0,full.output_count-1])
        rng=np.random.default_rng(293)
        for dtype,tolerance in [('float32',1e-5),('float64',1e-13)]:
            f=FiniteVolumeOperator(full,2,device=DEVICE,dtype=dtype);p=FiniteVolumeOperator(patch,2,device=DEVICE,dtype=dtype)
            values=rng.normal(size=(1,full.input_count,2)).astype(dtype)
            up=rng.normal(size=(1,2,2)).astype(dtype);full_up=np.zeros((1,full.output_count,2),dtype=dtype);full_up[:,rows]=up
            x=Tensor(values,device=DEVICE);px=Tensor(values[:,inputs],device=DEVICE)
            fy=f(x);py=p(px)
            np.testing.assert_allclose(py.numpy(),fy.numpy()[:,rows],atol=tolerance,rtol=tolerance)
            fdx=fy.gradient(x,gradient=Tensor(full_up,device=DEVICE))[0].numpy()
            pdx=py.gradient(px,gradient=Tensor(up,device=DEVICE))[0].numpy()
            np.testing.assert_allclose(pdx,fdx[:,inputs],atol=tolerance,rtol=tolerance)

    def test_fixed_signature_replay_tracks_changed_features_and_visibility(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu.physics import FiniteVolumeOperator
        metric=native();rng=np.random.default_rng(86)
        for dtype,tolerance in [('float32',3e-5),('float64',4e-13)]:
            layer=FiniteVolumeOperator(metric,2,device=DEVICE,dtype=dtype)
            for dt in (None,.5*metric.max_stable_unit_step):
                replay=layer.compiled(dt=dt)
                for iteration in range(4):
                    values=rng.normal(size=(1,metric.input_count,2)).astype(dtype)
                    visible=rng.random(values.shape)>.3;values[~visible]=np.nan
                    expected,_=oracle(metric,values,visible)
                    if dt is not None:
                        centers=metric.topology.indices[:,0]
                        expected=np.where(visible[:,centers],values[:,centers],0)+dt*expected
                    x=Tensor(values,device=DEVICE).realize();mask=Tensor(visible,device=DEVICE).realize()
                    np.testing.assert_allclose(replay(x,mask).numpy(),expected,atol=tolerance,rtol=tolerance)
                with self.assertRaises(ValueError):replay(x)


if __name__=='__main__':unittest.main()
