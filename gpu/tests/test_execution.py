"""Fixed inference replay must reject changes to captured operator settings."""
import os
import unittest
import numpy as np
from tinygrad import Tensor
from catalan_dggs_gpu import Stencil, SparseTopology, TopologyReduce, HexGraphOperator, HexConv

DEVICE=os.environ.get('OPTIONAL_TEST_DEVICE','CPU')


class ExecutionTests(unittest.TestCase):
    def stencil(self):
        return Stencil.from_document(dict(schema='catalan-hex-stencil-v1',
            layout='center-plus-native-neighbor-slots-v1',configuration='0'*64,
            level=0,inputRanks=[str(i) for i in range(6)],outputRanks=['0'],
            indices=[[0,1,2,3,4,5,0]],degrees=[5]))

    def features(self):
        return Tensor(np.arange(6,dtype=np.float32).reshape(1,6,1),device=DEVICE).realize()

    def test_graph_replay_rejects_changed_tau_or_operation(self):
        for name,value in [('tau',1.),('operation','laplacian')]:
            with self.subTest(setting=name):
                layer=HexGraphOperator(self.stencil(),1,operation='diffusion',tau=0.,device=DEVICE)
                replay=layer.compiled()
                for _ in range(3):
                    np.testing.assert_array_equal(replay(self.features()).numpy(),[[[0.]]])
                setattr(layer,name,value)
                with self.assertRaises(ValueError):replay(self.features())
                # Rebuilding explicitly captures the new eager behavior.
                np.testing.assert_allclose(layer.compiled()(self.features()).numpy(),[[[3.]]])

    def test_reduction_replay_rejects_changed_reduction(self):
        layer=TopologyReduce(SparseTopology.from_stencil(self.stencil()),1,device=DEVICE)
        replay=layer.compiled()
        for _ in range(3):
            np.testing.assert_allclose(replay(self.features()).numpy(),[[[3.]]])
        layer.reduction='sum'
        with self.assertRaises(ValueError):replay(self.features())
        np.testing.assert_allclose(layer.compiled()(self.features()).numpy(),[[[15.]]])

    def test_convolution_replay_rejects_changed_mode(self):
        layer=HexConv(self.stencil(),1,1,device=DEVICE)
        replay=layer.compiled()
        for _ in range(3):replay(self.features()).numpy()
        layer.mode='directional'
        with self.assertRaises(ValueError):replay(self.features())


if __name__=='__main__':unittest.main()
