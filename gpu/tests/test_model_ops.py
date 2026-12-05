"""Actual pinned PyTorch consumer outputs and first-order gradients, no torch dependency."""
import json
import os
import importlib.util
from pathlib import Path
import unittest
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
FIXTURE=ROOT/"experiments/model-equivalence-v0.7/model-reference.npz"
DEVICE=os.environ.get("MODEL_TEST_DEVICE","CPU")


def make_topologies(data):
    from catalan_dggs_gpu.geometric import GeometricTopology
    from catalan_dggs_gpu.ordered_topology import OrderedGeometry
    from catalan_dggs_gpu.stencil import Stencil
    child=OrderedGeometry.from_geometric(GeometricTopology.from_document(json.loads(data["child_document"].item())),
        central_inputs=data["central_inputs"].tolist(),cyclic_inputs=json.loads(data["cyclic_inputs"].item()))
    parent=OrderedGeometry.from_geometric(GeometricTopology.from_document(json.loads(data["parent_document"].item())),
        central_inputs=json.loads(data["parent_centers"].item()),cyclic_inputs=json.loads(data["parent_rings"].item()))
    return child,parent,Stencil.from_document(json.loads(data["graph_document"].item()))


def make_layers(data):
    from tinygrad import Tensor
    from catalan_dggs_gpu.model_ops import DihedralNeighborConv,OrderedChildConv,OrderedParentConv,ParentPrefixMixture
    child,parent,graph=make_topologies(data)
    layers=dict(neighbor=DihedralNeighborConv(graph,3,device=DEVICE),
                child=OrderedChildConv(child,3,2,device=DEVICE),
                parent=OrderedParentConv(parent,3,2,device=DEVICE),
                prefix=ParentPrefixMixture(parent,3,device=DEVICE))
    for name,attrs in [("neighbor",["weight"]),("child",["center_weight","center_bias","side_weight","side_bias"]),("parent",["weight"])]:
        for attr in attrs:
            source=name+"_weight" if name!="child" else attr
            setattr(layers[name],attr,Tensor(data[source],device=DEVICE).realize())
    return layers


def fixture_checks():
    from tinygrad import Tensor
    errors={}
    with np.load(FIXTURE,allow_pickle=False) as data:
        layers=make_layers(data)
        for op,layer in layers.items():
            for mode in ("visible","hidden_nan","all_hidden","slot_hidden"):
                key=op+"_"+mode
                x=Tensor(data[key+"_x"],device=DEVICE)
                visible=Tensor(data[key+"_visibility"],device=DEVICE)
                slot_mask=Tensor(data[key+"_slot_mask"],device=DEVICE) if mode=="slot_hidden" else None
                y=layer(x,visible,slot_mask=slot_mask)
                gradients=y.gradient(x,*layer.parameters(),gradient=Tensor(data[key+"_up"],device=DEVICE))
                labels=["dx"]+({"neighbor":["dw"],"child":["dcenter_weight","dcenter_bias","dside_weight","dside_bias"],"parent":["dw"],"prefix":[]}[op])
                checked={}
                for label,actual in [("y",y),*zip(labels,gradients)]:
                    actual=actual.numpy(); expected=data[key+"_"+label]
                    assert np.isfinite(actual).all(),(key,label)
                    np.testing.assert_allclose(actual,expected,atol=3e-5,rtol=3e-5,err_msg=key+" "+label)
                    checked[label]=float(np.max(np.abs(actual-expected)))
                errors[key]=checked
    return errors


class ConsumerModelTests(unittest.TestCase):
    def test_ordered_factories_always_apply_center_cyclic_permutation(self):
        from catalan_dggs_gpu import GeometricTopology, OrderedGeometry
        with np.load(FIXTURE,allow_pickle=False) as data:
            document=json.loads(data["child_document"].item())
            document.update(centralInputs=data["central_inputs"].tolist(),
                            cyclicInputs=json.loads(data["cyclic_inputs"].item()),
                            cyclicOrder="central-first-ccw-min-rank-v1")
        expected=OrderedGeometry.from_geometric(GeometricTopology.from_document(document))
        direct=OrderedGeometry.from_document(document)
        np.testing.assert_array_equal(direct.csr_indices,expected.csr_indices)
        np.testing.assert_array_equal(direct.weights,expected.weights)
        with tempfile.TemporaryDirectory() as folder:
            cache=Path(folder)/"ordered.npz"
            expected.save(cache)
            restored=OrderedGeometry.load(cache)
            np.testing.assert_array_equal(restored.csr_indices,expected.csr_indices)
            np.testing.assert_array_equal(restored.reverse_indices,expected.reverse_indices)
            path=Path(folder)/"geometry.json"
            path.write_text(json.dumps(document),encoding="utf-8")
            np.testing.assert_array_equal(OrderedGeometry.from_json(path).indices,expected.indices)
        native=ROOT/"target/debug"/("mbd.exe" if os.name=="nt" else "mbd")
        raw=GeometricTopology.from_native(native,0,relation="children")
        from_native=OrderedGeometry.from_native(native,0,relation="children")
        np.testing.assert_array_equal(from_native.indices,OrderedGeometry.from_geometric(raw).indices)

    def test_bundle_benchmark_rejects_corrupted_retained_replay(self):
        from tinygrad import Tensor,TinyJit,Device
        spec=importlib.util.spec_from_file_location("composition_benchmark",FIXTURE.parent/"benchmark_composition.py")
        benchmark=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(benchmark)
        # Use a real CPU TinyJit and deliberately corrupt the execution after
        # warmup/timing. A fresh eager oracle would miss this replay defect.
        replay=TinyJit(lambda x,mask:(mask[:,:,None].where(x,0).sum(axis=1).realize(),x.square().realize()))
        x=Tensor(np.array([[[1.],[2.]]],dtype=np.float32),device="CPU").realize()
        mask=Tensor(np.array([[True,False]]),device="CPU").realize()
        expected=(np.array([[1.]],dtype=np.float32),np.array([[[1.],[4.]]],dtype=np.float32))
        calls=[0]
        def corrupted(*args):
            calls[0]+=1
            outputs=replay(*args)
            return (outputs[0]+1,outputs[1]) if calls[0]>6 else outputs
        with self.assertRaises(AssertionError):
            benchmark.measure_validated_runner(corrupted,[(x,mask,expected)],synchronize=Device["CPU"].synchronize,iterations=1,warmup=5)
        changed_x=Tensor(np.array([[[4.],[7.]]],dtype=np.float32),device="CPU").realize()
        changed_mask=Tensor(np.array([[False,True]]),device="CPU").realize()
        changed_expected=(np.array([[7.]],dtype=np.float32),np.array([[[16.],[49.]]],dtype=np.float32))
        cases=[(x,mask,expected),(changed_x,changed_mask,changed_expected)]
        report=benchmark.measure_validated_runner(replay,cases,synchronize=Device["CPU"].synchronize,iterations=1,warmup=5)
        self.assertEqual(report["oracle_max_absolute_errors"],[[0.,0.],[0.,0.]])
        def stale(*_): return replay(x,mask)
        with self.assertRaises(AssertionError):
            benchmark.measure_validated_runner(stale,cases,synchronize=Device["CPU"].synchronize,iterations=1,warmup=5)

    def test_hierarchy_constructors_default_to_input_width(self):
        from catalan_dggs_gpu.model_ops import OrderedChildConv,OrderedParentConv,ParentPrefixMixture
        with np.load(FIXTURE,allow_pickle=False) as data:
            child,parent,_=make_topologies(data)
        for cls,topology in ((OrderedChildConv,child),(OrderedParentConv,parent)):
            layer=cls(topology,3,device=DEVICE)
            self.assertEqual(layer.out_channels,3)
        self.assertEqual(ParentPrefixMixture(parent,in_channels=3,out_channels=3,device=DEVICE).out_channels,3)
        with self.assertRaises(ValueError): ParentPrefixMixture(parent,3,2,device=DEVICE)

    def test_compiled_slot_mask_without_visibility_selects_out_nonfinite_inputs(self):
        from tinygrad import Tensor
        with np.load(FIXTURE,allow_pickle=False) as data:
            layers=make_layers(data)
        for name,layer in layers.items():
            with self.subTest(operator=name):
                runner=layer.compiled()
                x=Tensor(np.full((2,layer.topology.input_count,3),np.nan,dtype=np.float32),device=DEVICE).realize()
                mask=Tensor(np.zeros((2,*layer.topology.indices.shape),dtype=bool),device=DEVICE).realize()
                for _ in range(3):
                    actual=runner(x,slot_mask=mask).numpy()
                    expected=layer(x,slot_mask=mask).numpy()
                    self.assertTrue(np.isfinite(actual).all())
                    np.testing.assert_allclose(actual,expected,atol=3e-5,rtol=3e-5)

    def test_public_implementations_exist(self):
        import importlib.util
        self.assertIsNotNone(importlib.util.find_spec("catalan_dggs_gpu.model_ops"),"exact consumer model compositions are missing")

    def test_pinned_pytorch_forward_input_and_shared_parameter_gradients(self):
        self.assertEqual(len(fixture_checks()),16)

    def test_ordering_requires_explicit_metadata_and_rejects_missing_edges(self):
        from catalan_dggs_gpu.geometric import GeometricTopology
        from catalan_dggs_gpu.ordered_topology import OrderedGeometry
        with np.load(FIXTURE,allow_pickle=False) as data:
            source=json.loads(data["child_document"].item())
            topology=GeometricTopology.from_document(source)
            with self.assertRaises(ValueError): OrderedGeometry.from_geometric(topology)
            rings=json.loads(data["cyclic_inputs"].item())
            rings[0]=rings[0][:-1]
            with self.assertRaises(ValueError):
                OrderedGeometry.from_geometric(topology,central_inputs=[0,1,2,3],cyclic_inputs=rings)

    def test_all_hidden_child_preserves_bias_once_per_actual_side(self):
        from tinygrad import Tensor
        from math import erf,sqrt
        with np.load(FIXTURE,allow_pickle=False) as data:
            layer=make_layers(data)["child"]
            center=data["center_bias"]
            side=data["side_bias"]
        expected=center[None,:]+np.array([5,6,8,2])[:,None]*np.array([.5*b*(1+erf(b/sqrt(2))) for b in side])[None,:]
        x=Tensor(np.full((1,layer.topology.input_count,3),np.nan,dtype=np.float32),device=DEVICE)
        visibility=Tensor(np.zeros((1,layer.topology.input_count),dtype=bool),device=DEVICE)
        np.testing.assert_allclose(layer(x,visibility).numpy()[0],expected,atol=3e-6,rtol=3e-6)

    def test_prefix_preserves_entire_width_without_parameters(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu.model_ops import ParentPrefixMixture
        with np.load(FIXTURE,allow_pickle=False) as data:
            _,parent,_=make_topologies(data)
        layer=ParentPrefixMixture(parent,7,device=DEVICE)
        x=np.arange(28,dtype=np.float32).reshape(1,4,7)
        expected=np.empty((1,19,7),dtype=np.float32)
        for i,(a,b) in enumerate(zip(parent.offsets,parent.offsets[1:])):
            expected[:,i,:]=np.average(x[:,parent.csr_indices[a:b],:],axis=1,weights=parent.overlap_areas[a:b])
        self.assertEqual(layer.parameters(),[])
        np.testing.assert_allclose(layer(Tensor(x,device=DEVICE)).numpy(),expected,atol=4e-6,rtol=4e-6)

    def test_replay_tracks_changed_features_masks_and_assigned_parameters_and_guards_signatures(self):
        from tinygrad import Tensor
        rng=np.random.default_rng(62)
        with np.load(FIXTURE,allow_pickle=False) as data:
            layers=make_layers(data)
        for name,layer in layers.items():
            with self.subTest(operator=name):
                runner=layer.compiled()
                for iteration in range(5):
                    x=Tensor(rng.normal(size=(2,layer.topology.input_count,3)).astype(np.float32),device=DEVICE).realize()
                    visibility=Tensor(rng.random((2,layer.topology.input_count))>.3,device=DEVICE).realize()
                    slots=Tensor(rng.random((2,*layer.topology.indices.shape))>.4,device=DEVICE).realize()
                    if iteration>=3:
                        for parameter in layer.parameters(): parameter.assign(parameter+.07).realize()
                    expected=layer(x,visibility,slot_mask=slots).numpy()
                    np.testing.assert_allclose(runner(x,visibility,slot_mask=slots).numpy(),expected,atol=3e-5,rtol=3e-5)
                with self.assertRaises(ValueError): runner(x,visibility)
                with self.assertRaises(ValueError): runner(x[:1],visibility[:1],slot_mask=slots[:1])
                if name!="prefix":
                    attr="center_weight" if name=="child" else "weight"
                    setattr(layer,attr,Tensor(getattr(layer,attr).numpy(),device=DEVICE).realize())
                    with self.assertRaises(ValueError): runner(x,visibility,slot_mask=slots)

    def test_ordered_geometry_keeps_all_inputs_and_their_actual_areas(self):
        with np.load(FIXTURE,allow_pickle=False) as data:
            child,parent,_=make_topologies(data)
            np.testing.assert_array_equal(child.degrees,[6,7,9,3])
            self.assertEqual(parent.indices.shape[1],4)
            np.testing.assert_array_equal(child.indices[:,0],[0,1,2,3])
            for topology,key in [(child,"child_document"),(parent,"parent_document")]:
                source=json.loads(data[key].item())
                for i,(a,b) in enumerate(zip(topology.offsets,topology.offsets[1:])):
                    sa,sb=source["offsets"][i:i+2]
                    expected=dict(zip(source["indices"][sa:sb],source["overlapAreas"][sa:sb]))
                    self.assertEqual(dict(zip(topology.csr_indices[a:b],topology.overlap_areas[a:b])),expected)


if __name__=="__main__": unittest.main()
