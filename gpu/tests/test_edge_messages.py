"""Independent edge-MLP equations, mask safety, gradients and replay."""
import importlib.util
import os
import unittest
import numpy as np
from tinygrad import Tensor,TinyJit
from catalan_dggs_gpu import Stencil

DEVICE=os.environ.get('OPTIONAL_TEST_DEVICE','CPU')


def graph():
    return Stencil.from_document(dict(schema='catalan-hex-stencil-v1',layout='center-plus-native-neighbor-slots-v1',
        configuration='a'*64,level=1,inputRanks=[str(i) for i in range(8)],outputRanks=['0','1'],
        indices=[[0,1,2,3,4,5,0],[1,0,3,4,5,6,7]],degrees=[5,6]))


class EdgeMessageTests(unittest.TestCase):
    def test_static_features_cannot_overflow_float32_storage(self):
        from catalan_dggs_gpu.edge_messages import EdgeMessageMLP
        with self.assertRaises(ValueError):
            EdgeMessageMLP(graph(),2,2,edge_features=np.full((2,6,1),1e300,np.float64),device=DEVICE)

    def test_masked_nonlinear_shared_message_gradients_match_finite_differences(self):
        self.assertIsNotNone(importlib.util.find_spec('catalan_dggs_gpu.edge_messages'),'edge-message implementation required')
        from catalan_dggs_gpu.edge_messages import EdgeMessageMLP
        s=graph();rng=np.random.default_rng(360)
        edge=rng.normal(size=(2,6,2)).astype(np.float32)
        layer=EdgeMessageMLP(s,2,3,hidden_channels=4,edge_features=edge,reduction='mean',device=DEVICE,seed=13)
        x=rng.normal(size=(2,8,2)).astype(np.float32);visible=np.ones((2,8),bool);visible[0,2]=False
        x[~visible]=np.nan
        slots=rng.random((2,2,6))>.25;slots[1,0]=False
        tx=Tensor(x,device=DEVICE);v=Tensor(visible,device=DEVICE);sm=Tensor(slots,device=DEVICE)
        up=rng.normal(size=(2,2,3)).astype(np.float32)
        y=layer(tx,v,slot_mask=sm)
        grads=y.gradient(tx,*layer.parameters(),gradient=Tensor(up,device=DEVICE))
        arrays=[p.numpy() for p in layer.parameters()]
        def oracle(features,weights):
            from math import erf,sqrt
            w1,b1,w2,b2=weights;out=np.zeros((2,2,3))
            for b in range(2):
                for i,(row,degree) in enumerate(zip(s.indices,s.degrees)):
                    count=0
                    for k in range(degree):
                        j=row[k+1]
                        if not (visible[b,row[0]] and visible[b,j] and slots[b,i,k]):continue
                        z=np.concatenate((features[b,row[0]],features[b,j],edge[i,k]))
                        h=z@w1+b1;h=.5*h*(1+np.vectorize(erf)(h/sqrt(2)))
                        out[b,i]+=h@w2+b2;count+=1
                    out[b,i]/=max(count,1)
            return out
        np.testing.assert_allclose(y.numpy(),oracle(x,arrays),atol=3e-6,rtol=3e-6)
        for target,a in enumerate([x]+arrays):
            expected=np.zeros_like(a)
            for index in np.ndindex(a.shape):
                if target==0 and not visible[index[:2]]:continue
                plus=a.copy();minus=a.copy();plus[index]+=.001;minus[index]-=.001
                if target==0:yp,ym=oracle(plus,arrays),oracle(minus,arrays)
                else:
                    wp=arrays.copy();wm=arrays.copy();wp[target-1]=plus;wm[target-1]=minus
                    yp,ym=oracle(x,wp),oracle(x,wm)
                expected[index]=np.sum((yp-ym)*up)/.002
            actual=grads[target].numpy()
            self.assertTrue(np.isfinite(actual).all())
            np.testing.assert_allclose(actual,expected,atol=8e-4,rtol=3e-3)
        np.testing.assert_array_equal(grads[0].numpy()[~visible],0)
        np.testing.assert_array_equal(y.numpy()[1,0],0)

    def test_all_hidden_sum_and_changing_compiled_replay(self):
        from catalan_dggs_gpu.edge_messages import EdgeMessageMLP
        layer=EdgeMessageMLP(graph(),2,2,hidden_channels=3,reduction='sum',device=DEVICE,seed=5)
        x=Tensor(np.full((1,8,2),np.nan,np.float32),device=DEVICE)
        v=Tensor(np.zeros((1,8),bool),device=DEVICE)
        y=layer(x,v);g=y.sum().gradient(x,*layer.parameters())
        np.testing.assert_array_equal(y.numpy(),0)
        for derivative in g:np.testing.assert_array_equal(derivative.numpy(),0)
        run=TinyJit(lambda x,v:layer(x,v).realize())
        for seed in range(5):
            host=np.random.default_rng(seed).normal(size=(1,8,2)).astype(np.float32)
            mask=np.random.default_rng(seed+20).random((1,8))>.2
            host[~mask]=np.nan
            tx,tv=Tensor(host,device=DEVICE).realize(),Tensor(mask,device=DEVICE).realize()
            np.testing.assert_allclose(run(tx,tv).numpy(),layer(tx,tv).numpy(),atol=3e-6,rtol=3e-6)

    def test_public_compiled_api_accepts_masks_and_rejects_replaced_parameters(self):
        from catalan_dggs_gpu.edge_messages import EdgeMessageMLP
        layer=EdgeMessageMLP(graph(),2,2,hidden_channels=3,device=DEVICE,seed=4)
        runner=layer.compiled()
        for seed in range(4):
            rng=np.random.default_rng(seed)
            x=Tensor(rng.normal(size=(1,8,2)).astype(np.float32),device=DEVICE).realize()
            v=Tensor(rng.random((1,8))>.2,device=DEVICE).realize()
            np.testing.assert_allclose(runner(x,v).numpy(),layer(x,v).numpy(),atol=3e-6,rtol=3e-6)
        layer.input_weight=Tensor(layer.input_weight.numpy(),device=DEVICE).realize()
        with self.assertRaises(ValueError):runner(x,v)


if __name__=='__main__':unittest.main()
