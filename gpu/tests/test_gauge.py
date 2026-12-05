"""Actual native transport, gauge covariance, independent VJPs and masked replay."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from tinygrad import Tensor,TinyJit

ROOT=Path(__file__).resolve().parents[2]
DEVICE=os.environ.get('OPTIONAL_TEST_DEVICE','CPU')

class GaugeTests(unittest.TestCase):
    def test_transport_module_exists(self):
        self.assertIsNotNone(importlib.util.find_spec('catalan_dggs_gpu.transport'),'checked transport host module required')
    def topology(self):
        from catalan_dggs_gpu.transport import TransportTopology
        return TransportTopology.from_document(json.loads((ROOT/'experiments/gauge-transport-v1/default-l1.json').read_text()))
    def test_oversized_json_integers_raise_value_error(self):
        # OPS-01: a JSON integer too large for a double must not escape as OverflowError.
        from catalan_dggs_gpu.transport import TransportTopology
        doc=self.topology().to_document()
        for name in ['inputCenters','inputFrames','rotations']:
            bad=copy.deepcopy(doc)
            if name=='inputCenters':bad[name][0][0]=10**400
            elif name=='inputFrames':bad[name][0][0][0]=10**400
            else:bad[name][0][0][0][0]=10**400
            with self.subTest(name=name),self.assertRaises(ValueError):TransportTopology.from_document(bad)
    def test_actual_native_transport_cache_validation_and_regauge(self):
        from catalan_dggs_gpu.transport import TransportTopology
        t=self.topology();doc=t.to_document()
        self.assertEqual(t.stencil.input_count,122);self.assertIn(5,t.stencil.degrees);self.assertIn(6,t.stencil.degrees)
        theta=np.random.default_rng(8).normal(size=t.stencil.input_count)
        r=t.regauge(theta);self.assertNotEqual(t.frame_identity,r.frame_identity)
        self.assertEqual(t.stencil.configuration,r.stencil.configuration)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'transport.npz';r.save(path);rr=TransportTopology.load(path)
            np.testing.assert_array_equal(rr.rotations,r.rotations)
        for name in ['inputCenters','inputFrames','rotations']:
            bad=copy.deepcopy(doc)
            if name=='inputCenters':bad[name][0][0]+=.01
            elif name=='inputFrames':bad[name][0][0][0]+=.01
            else:bad[name][0][0][0][0]+=.01
            with self.assertRaises(ValueError):TransportTopology.from_document(bad)
        with self.assertRaises(ValueError):TransportTopology.from_document(doc,max_input_cells=1)
        with self.assertRaises(ValueError):TransportTopology.from_document(doc,max_transport_values=1)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'small-cap.npz';t.save(path)
            with self.assertRaises(ValueError):TransportTopology.load(path,max_cache_bytes=64)
        t.rotations.setflags(write=True);t.rotations[0,0,0,0]+=.01
        with self.assertRaises(ValueError):t.validate_integrity()
    def oracle(self,t,x,a,b,visible,eps):
        out=np.zeros((x.shape[0],t.stencil.output_count,a.shape[-1],2))
        for batch in range(x.shape[0]):
            for i,(row,degree) in enumerate(zip(t.stencil.indices,t.stencil.degrees)):
                for channel in range(a.shape[1]):
                    values=[]
                    for k in range(int(degree)):
                        j=row[k+1]
                        if visible[batch,j,channel]:values.append(t.rotations[i,k]@x[batch,j,channel])
                    mean=np.mean(values,axis=0) if values else np.zeros(2)
                    center=x[batch,row[0],channel] if visible[batch,row[0],channel] else np.zeros(2)
                    for slot,z in enumerate([center,mean]):
                        out[batch,i]+=a[slot,channel,:,None]*z+b[slot,channel,:,None]*np.array([-z[1],z[0]])
        if eps is not None:out/=1+np.sqrt(np.sum(out*out,axis=-1,keepdims=True)+eps)
        return out
    def test_native_gauge_covariance_forward_dx_and_parameter_gradients(self):
        from catalan_dggs_gpu.gauge import GaugeVectorConv
        t=self.topology();rng=np.random.default_rng(13);theta=rng.normal(size=t.stencil.input_count);r=t.regauge(theta)
        x=rng.normal(size=(1,t.stencil.input_count,2,2)).astype(np.float32)
        up=rng.normal(size=(1,t.stencil.output_count,3,2)).astype(np.float32)
        visible=rng.random(x.shape[:-1])>.15;x[~visible]=np.nan
        def rotate(values,angles):
            c=np.cos(angles);s=np.sin(angles)
            return np.stack((c[None,:,None]*values[...,0]+s[None,:,None]*values[...,1],-s[None,:,None]*values[...,0]+c[None,:,None]*values[...,1]),axis=-1).astype(np.float32)
        for eps in [None,.01]:
            layer=GaugeVectorConv(t,2,3,device=DEVICE,seed=5,gate_eps=eps)
            rotated=GaugeVectorConv(r,2,3,device=DEVICE,seed=5,gate_eps=eps)
            tx=Tensor(x,device=DEVICE);rx=Tensor(rotate(x,theta),device=DEVICE)
            mask=Tensor(visible,device=DEVICE)
            y=layer(tx,mask);ry=rotated(rx,mask)
            outtheta=theta[t.stencil.indices[:,0]]
            # Build VJPs before realization, which may prune tinygrad's graph.
            grads=y.gradient(tx,*layer.parameters(),gradient=Tensor(up,device=DEVICE))
            rgrads=ry.gradient(rx,*rotated.parameters(),gradient=Tensor(rotate(up,outtheta),device=DEVICE))
            expected=self.oracle(t,x,layer.weight_real.numpy(),layer.weight_imag.numpy(),visible,eps)
            np.testing.assert_allclose(y.numpy(),expected,atol=3e-6,rtol=3e-6)
            np.testing.assert_allclose(ry.numpy(),rotate(y.numpy(),outtheta),atol=4e-6,rtol=4e-6)
            for g in grads:self.assertGreater(float(np.abs(g.numpy()).max()),1e-4)
            np.testing.assert_allclose(rgrads[0].numpy(),rotate(grads[0].numpy(),theta),atol=1e-5,rtol=1e-5)
            np.testing.assert_array_equal(grads[0].numpy()[~visible],0)
            for a,b in zip(grads[1:],rgrads[1:]):np.testing.assert_allclose(a.numpy(),b.numpy(),atol=2e-5,rtol=1e-5)
    def test_gauge_finite_differences_hidden_nan_and_jit(self):
        from catalan_dggs_gpu.gauge import GaugeVectorConv
        t=self.topology();layer=GaugeVectorConv(t,1,1,device=DEVICE,seed=6,gate_eps=.03);rng=np.random.default_rng(5)
        x=rng.normal(size=(1,t.stencil.input_count,1,2)).astype(np.float32);visible=np.ones(x.shape[:-1],bool);visible[:,::7]=False;x[~visible]=np.nan
        up=rng.normal(size=(1,t.stencil.output_count,1,2)).astype(np.float32)
        tx=Tensor(x,device=DEVICE);mask=Tensor(visible,device=DEVICE);y=layer(tx,mask)
        grads=y.gradient(tx,*layer.parameters(),gradient=Tensor(up,device=DEVICE))
        weights=[p.numpy() for p in layer.parameters()]
        for target,indices in [(0,[(0,1,0,0),(0,2,0,1)]),(1,[(0,0,0),(1,0,0)]),(2,[(0,0,0),(1,0,0)])]:
            array=([x]+weights)[target]
            for index in indices:
                plus=array.copy();minus=array.copy();plus[index]+=.001;minus[index]-=.001
                wp=weights.copy();wm=weights.copy()
                if target==0:xp,xm=plus,minus
                else:xp=xm=x;wp[target-1]=plus;wm[target-1]=minus
                expected=np.sum((self.oracle(t,xp,*wp,visible,.03)-self.oracle(t,xm,*wm,visible,.03))*up)/.002
                self.assertAlmostEqual(float(grads[target].numpy()[index]),expected,delta=.002)
        hidden=Tensor(np.full_like(x,np.nan),device=DEVICE);none=Tensor(np.zeros_like(visible),device=DEVICE)
        yh=layer(hidden,none);hidden_grads=yh.sum().gradient(hidden,*layer.parameters())
        np.testing.assert_array_equal(yh.numpy(),0)
        for g in hidden_grads:np.testing.assert_array_equal(g.numpy(),0)
        run=TinyJit(lambda x,m:layer(x,m).realize())
        for seed in range(4):
            z=np.random.default_rng(seed).normal(size=x.shape).astype(np.float32)
            a=Tensor(z,device=DEVICE).realize();m=Tensor(visible,device=DEVICE).realize()
            np.testing.assert_allclose(run(a,m).numpy(),layer(a,m).numpy(),atol=4e-6,rtol=4e-6)
        with self.assertRaises(ValueError):GaugeVectorConv(t,1,1,device=DEVICE,gate_eps=0)
        with self.assertRaises(ValueError):GaugeVectorConv(t,1,1,device=DEVICE,gate_eps=1e-50)
        with self.assertRaises(ValueError):GaugeVectorConv(t,1,1,device=DEVICE,gate_eps=1e40)

if __name__=='__main__':unittest.main()
