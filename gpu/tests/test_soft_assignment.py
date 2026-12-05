"""Fixed candidate spherical assignment/scatter and independent derivatives."""
import importlib.util
import os
import unittest
import numpy as np
from tinygrad import Tensor,TinyJit

DEVICE=os.environ.get('OPTIONAL_TEST_DEVICE','CPU')


class SoftAssignmentTests(unittest.TestCase):
    def test_large_finite_directions_preserve_weights_and_scaled_gradients(self):
        from catalan_dggs_gpu.soft_assignment import FixedCandidateAssignment
        centers,ids,points,_=self.fixture()
        layer=FixedCandidateAssignment(centers,ids,angular_radius=.9,device=DEVICE)
        probe=Tensor(np.arange(9,dtype=np.float32).reshape(1,3,3),device=DEVICE)
        original=Tensor(points,device=DEVICE)
        weights=layer.weights(original)
        derivative=(weights*probe).sum().gradient(original)[0]
        expected_weights,expected_gradient=weights.numpy(),derivative.numpy()
        for scale in (1e20,1e38):
            with self.subTest(scale=scale):
                p=Tensor(points*np.float32(scale),device=DEVICE)
                actual=layer.weights(p)
                gradient=(actual*probe).sum().gradient(p)[0]
                np.testing.assert_allclose(actual.numpy(),expected_weights,atol=2e-6,rtol=2e-6)
                if scale==1e20:
                    np.testing.assert_allclose(gradient.numpy()*scale,expected_gradient,atol=3e-6,rtol=3e-5)

    def test_zero_and_tiny_point_directions_have_zero_support_and_derivatives(self):
        from catalan_dggs_gpu.soft_assignment import FixedCandidateAssignment
        centers,ids,points,features=self.fixture()
        layer=FixedCandidateAssignment(centers,ids,angular_radius=1.8,device=DEVICE)
        points[:]=0.;points[:,1,0]=1e-13
        p,f=Tensor(points,device=DEVICE),Tensor(features,device=DEVICE)
        y=layer.scatter(p,f);gradients=y.sum().gradient(p,f)
        np.testing.assert_array_equal(layer.weights(p).numpy(),0)
        np.testing.assert_array_equal(y.numpy(),0)
        for derivative in gradients:
            self.assertTrue(np.isfinite(derivative.numpy()).all())
            np.testing.assert_array_equal(derivative.numpy(),0)

    def fixture(self):
        angle=np.array([-.45,0.,.4,.85])
        centers=np.stack((np.cos(angle),np.sin(angle),np.zeros(4)),1)
        candidates=np.array([[0,1,2],[1,2,3],[0,1,-1]],np.int32)
        points=np.array([[[.98,.1,.02],[.85,.5,-.03],[.99,-.06,.01]]],np.float32)
        features=np.array([[[1.,3.],[-2.,.7],[.3,-1.]]],np.float32)
        return centers,candidates,points,features

    def test_assignment_scatter_and_all_feature_point_gradients(self):
        self.assertIsNotNone(importlib.util.find_spec('catalan_dggs_gpu.soft_assignment'),'fixed-support assignment implementation required')
        from catalan_dggs_gpu.soft_assignment import FixedCandidateAssignment
        centers,ids,points,features=self.fixture()
        layer=FixedCandidateAssignment(centers,ids,angular_radius=.9,device=DEVICE)
        upstream=np.random.default_rng(88).normal(size=(1,4,2)).astype(np.float32)
        def oracle(p,f,mode):
            p=p/np.linalg.norm(p,axis=-1,keepdims=True)
            weights=np.zeros((1,3,3))
            for j,row in enumerate(ids):
                for k,cell in enumerate(row):
                    if cell>=0:
                        d2=np.sum((p[0,j]-centers[cell])**2)
                        weights[0,j,k]=max(0,1-d2/(2-2*np.cos(.9)))**2
                weights[0,j]/=max(weights[0,j].sum(),1e-30)
            out=np.zeros((1,4,2));mass=np.zeros((1,4,1))
            for j,row in enumerate(ids):
                for k,cell in enumerate(row):
                    if cell>=0:out[:,cell]+=weights[:,j,k,None]*f[:,j];mass[:,cell]+=weights[:,j,k,None]
            return (out/np.where(mass>0,mass,1) if mode=='mean' else out),weights
        for reduction in ('sum','mean'):
            p,f=Tensor(points,device=DEVICE),Tensor(features,device=DEVICE)
            y=layer.scatter(p,f,reduction=reduction)
            grads=y.gradient(p,f,gradient=Tensor(upstream,device=DEVICE))
            expected,weights=oracle(points,features,reduction)
            np.testing.assert_allclose(y.numpy(),expected,atol=3e-6,rtol=3e-6)
            np.testing.assert_allclose(layer.weights(p).numpy(),weights,atol=3e-6,rtol=3e-6)
            for target,a in enumerate((points,features)):
                wanted=np.zeros_like(a)
                for index in np.ndindex(a.shape):
                    plus=a.copy();minus=a.copy();plus[index]+=.001;minus[index]-=.001
                    yp=oracle(plus,features,reduction)[0] if target==0 else oracle(points,plus,reduction)[0]
                    ym=oracle(minus,features,reduction)[0] if target==0 else oracle(points,minus,reduction)[0]
                    wanted[index]=np.sum((yp-ym)*upstream)/.002
                np.testing.assert_allclose(grads[target].numpy(),wanted,atol=5e-4,rtol=3e-3)
            if reduction=='sum':np.testing.assert_allclose(y.numpy().sum(1),features.sum(1),atol=2e-6)

    def test_hidden_nan_out_of_support_and_replay(self):
        from catalan_dggs_gpu.soft_assignment import FixedCandidateAssignment
        centers,ids,points,features=self.fixture()
        layer=FixedCandidateAssignment(centers,ids,angular_radius=.2,device=DEVICE)
        points[:,1]=[-1,0,0];points[:,2]=np.nan;features[:,2]=np.nan
        visible=np.array([[True,True,False]])
        p,f,v=Tensor(points,device=DEVICE),Tensor(features,device=DEVICE),Tensor(visible,device=DEVICE)
        y=layer.scatter(p,f,v);g=y.sum().gradient(p,f)
        self.assertTrue(np.isfinite(y.numpy()).all())
        np.testing.assert_array_equal(layer.weights(p,v).numpy()[:,1:],0)
        for derivative in g:
            self.assertTrue(np.isfinite(derivative.numpy()).all())
            np.testing.assert_array_equal(derivative.numpy()[:,1:],0)
        run=TinyJit(lambda p,f,v:layer.scatter(p,f,v).realize())
        for value in (0.,.02,-.03,.04,.01):
            changed=points.copy();changed[:,0,1]+=value
            pp,ff,vv=Tensor(changed,device=DEVICE).realize(),Tensor(features,device=DEVICE).realize(),Tensor(visible,device=DEVICE).realize()
            np.testing.assert_allclose(run(pp,ff,vv).numpy(),layer.scatter(pp,ff,vv).numpy(),atol=3e-6,rtol=3e-6)

    def test_candidate_validation_and_allocation_bounds(self):
        from catalan_dggs_gpu.soft_assignment import FixedCandidateAssignment
        centers,ids,_,_=self.fixture()
        for candidates in (np.array([[0,0]]),np.array([[-1,-1]]),np.array([[4]]),np.array([[.5]])):
            with self.subTest(ids=candidates),self.assertRaises(ValueError):FixedCandidateAssignment(centers,candidates,angular_radius=.5,device=DEVICE)
        with self.assertRaises(ValueError):FixedCandidateAssignment(centers,ids,angular_radius=.5,max_padded_samples=3,device=DEVICE)


if __name__=='__main__':unittest.main()
