"""Snapshot-backed consumer topology, complete halos and sparse domain alignment."""
import copy
import hashlib
import json
import os
import struct
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch as mock_patch
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BINARY=ROOT/'target/debug'/('mbd.exe' if os.name=='nt' else 'mbd')
SNAPSHOT=ROOT/'tests/fixtures/configuration-intrinsic-k0.json'


class DomainSelectionTests(unittest.TestCase):
    def test_feature_gather_preserves_fp64_physical_covariates(self):
        import catalan_dggs_gpu
        self.assertTrue(hasattr(catalan_dggs_gpu,'FeatureGather'),'precision-preserving domain gather required')
        from tinygrad import Tensor,dtypes
        s=catalan_dggs_gpu.SparseTopology.from_selection('a'*64,3,[2,4,8,12],[4,12])
        values=np.array([[[np.nan],[1e15+.125],[np.nan],[1e15-.25]]],dtype=np.float64)
        device=os.environ.get('PROVIDER_TEST_DEVICE','CPU')
        layer=catalan_dggs_gpu.FeatureGather(s,1,dtype='float64',device=device)
        x=Tensor(values,device=device);y=layer(x)
        dx=y.sum().gradient(x)[0]
        self.assertEqual(y.dtype,dtypes.float64)
        np.testing.assert_array_equal(y.numpy(),values[:,[1,3]])
        np.testing.assert_array_equal(dx.numpy(),[[[0],[1],[0],[1]]])
        runner=layer.compiled()
        for offset in (0.,1.,-2.,4.):
            v=Tensor(values+offset,device=device).realize()
            np.testing.assert_array_equal(runner(v).numpy(),(values+offset)[:,[1,3]])

    def test_exact_rank_domain_selection_and_cache(self):
        from catalan_dggs_gpu import SparseTopology
        self.assertTrue(callable(getattr(SparseTopology,'from_selection',None)), 'rank-domain selection factory required')
        s=SparseTopology.from_selection('a'*64,3,[2,4,8,12],[4,12])
        np.testing.assert_array_equal(s.indices,[[1],[3]])
        self.assertEqual(s.relation,'selection')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'selection.npz';s.save(path)
            restored=SparseTopology.load(path)
            np.testing.assert_array_equal(restored.reverse_mask,s.reverse_mask)
        for outputs in ([9],[4,4],[12,4],[]):
            with self.subTest(outputs=outputs),self.assertRaises(ValueError):
                SparseTopology.from_selection('a'*64,3,[2,4,8,12],outputs)

    def test_selection_uses_bounded_reverse_gradient(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu import SparseTopology,TopologyReduce
        s=SparseTopology.from_selection('a'*64,3,[2,4,8,12],[4,12])
        layer=TopologyReduce(s,2,reduction='sum',device='CPU')
        x=Tensor(np.arange(8,dtype=np.float32).reshape(1,4,2),device='CPU')
        y=layer(x)
        np.testing.assert_array_equal(y.numpy(),[[[2,3],[6,7]]])
        np.testing.assert_array_equal(y.sum().gradient(x)[0].numpy(),[[[0,0],[1,1],[0,0],[1,1]]])


class ProviderPatchTests(unittest.TestCase):
    def test_cross_document_physical_areas_overlaps_and_neighbor_order_must_agree(self):
        from catalan_dggs_gpu import ProviderPatch
        config=json.loads(SNAPSHOT.read_text(encoding='utf-8'))['configurationId']
        patch=ProviderPatch.from_native(BINARY,SNAPSHOT,1,zones=[f'mbd1.{config}.h.1.{r}' for r in (0,12)])
        scaled=patch.to_document()
        for name in ('inputAreas','outputAreas','overlapAreas'):
            scaled['children'][name]=[v*.5 for v in scaled['children'][name]]
        with self.subTest(case='same-cell-masses'),self.assertRaises(ValueError):ProviderPatch.from_document(scaled)
        asymmetric=patch.to_document()
        asymmetric['children']['overlapAreas'][0]*=1+1e-10
        with self.subTest(case='reciprocal-overlap'),self.assertRaises(ValueError):ProviderPatch.from_document(asymmetric)
        unordered=patch.to_document();unordered['neighbors']['neighborOrder']='reversed-noncyclic-v999'
        with self.subTest(case='neighbor-order'),self.assertRaises(ValueError):ProviderPatch.from_document(unordered)
        with mock_patch('catalan_dggs_gpu.provider.subprocess.run') as native_call:
            with self.assertRaises(ValueError):ProviderPatch.from_native(BINARY,SNAPSHOT,1,max_faces=1)
            native_call.assert_not_called()

    def test_unhashable_family_kind_raises_value_error(self):
        from catalan_dggs_gpu.provider import snapshot_identity
        frozen=json.loads(SNAPSHOT.read_text(encoding='utf-8'))
        for kind in (['hexagon'],{'a':1}):
            bad=copy.deepcopy(frozen);bad['family']=dict(kind=kind)
            with self.subTest(kind=kind),self.assertRaises(ValueError):snapshot_identity(bad)

    def test_grouped_configuration_and_levels_obey_native_index_domain(self):
        from catalan_dggs_gpu import ProviderPatch
        from catalan_dggs_gpu.provider import snapshot_identity
        frozen=json.loads(SNAPSHOT.read_text(encoding='utf-8'))
        config=frozen['configurationId']
        patch=ProviderPatch.from_native(BINARY,SNAPSHOT,1,zones=[f'mbd1.{config}.h.1.{r}' for r in (0,12)])
        def fingerprint(snapshot,code,extra=b''):
            # Independent public native-v1 serialization, including face order.
            mesh=snapshot['mesh']
            body=b'samavati-mbd/native-id/1/centroid-a3/1'+bytes([code])+extra+b'\x01'
            body+=bytes.fromhex(snapshot['surface']['radiusBits'])[::-1]+struct.pack('<QQ',len(mesh['vertices']),len(mesh['faces']))
            body+=b''.join(bytes.fromhex(v)[::-1] for row in mesh['vertices'] for v in row)
            body+=b''.join(struct.pack('<I',v) for row in mesh['faces'] for v in row)
            return hashlib.sha256(b'catalan-dggs/intrinsic-equilateral-gnomonic/1'+hashlib.sha256(body).hexdigest().encode()).hexdigest()
        impossible=copy.deepcopy(frozen);impossible['family']=dict(kind='hex-power',aperture=13,steps=30)
        impossible['configurationId']=fingerprint(impossible,4,bytes([13,30]))
        with self.subTest(case='grouped-configuration-overflow'),self.assertRaises(ValueError):snapshot_identity(impossible)
        def retarget(family,code,extra,tag,level):
            doc=patch.to_document();snapshot=doc['snapshot'];snapshot['family']=family
            identity=fingerprint(snapshot,code,extra);snapshot['configurationId']=identity
            for name in ('neighbors','parents','children'):
                table=doc[name];table['configuration']=identity
                if name=='neighbors':table['level']=level
                else:
                    table['inputLevel']=level-1 if name=='parents' else level
                    table['outputLevel']=level if name=='parents' else level-1
                for key in ('requiredInputIds','outputIds','haloIds'):
                    table['support'][key]=[f'mbd1.{identity}.{tag}.{level if i.split(".")[3]=="1" else level-1}.{i.split(".")[4]}'
                                           for i in table['support'][key]]
            return doc
        for doc in (retarget(dict(kind='hex-power',aperture=3,steps=2),4,bytes([3,2]),'hp',16),
                    retarget(dict(kind='hexagon13'),5,b'','h13',20)):
            with self.subTest(family=doc['snapshot']['family']),self.assertRaises(ValueError):ProviderPatch.from_document(doc)

    def test_provider_limits_cover_all_exported_tables(self):
        from catalan_dggs_gpu import ProviderPatch
        config=json.loads(SNAPSHOT.read_text(encoding='utf-8'))['configurationId']
        patch=ProviderPatch.from_native(BINARY,SNAPSHOT,1,zones=[f'mbd1.{config}.h.1.{r}' for r in (0,12)])
        document=patch.to_document()
        limits=dict(max_input_cells=1000,max_output_cells=1000,max_samples=10000,
                    max_edges=10000,max_padded_samples=10000,max_vertices=1000,max_faces=1000)
        self.assertEqual(ProviderPatch.from_document(document,**limits).fine_input_ids,patch.fine_input_ids)
        for name in limits:
            with self.subTest(cap=name),self.assertRaises(ValueError):
                ProviderPatch.from_document(document,**(limits|{name:1}))
        malformed=copy.deepcopy(document)
        malformed['snapshot']['mesh']['faces'][0][0]=[]
        with self.assertRaises(ValueError):ProviderPatch.from_document(malformed)

    def test_patch_whole_kernel_composition_and_shared_gradients(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu import (ProviderPatch,FeatureGather,OrderedChildConv,OrderedParentConv,
                                      DihedralNeighborConv,ParentPrefixMixture)
        config=json.loads(SNAPSHOT.read_text(encoding='utf-8'))['configurationId']
        whole=ProviderPatch.from_native(BINARY,SNAPSHOT,1)
        patch=ProviderPatch.from_native(BINARY,SNAPSHOT,1,zones=[f'mbd1.{config}.h.1.{r}' for r in (0,12)])
        device=os.environ.get('PROVIDER_TEST_DEVICE','CPU');channels=3
        def layers(p):
            return [OrderedChildConv(p.children,channels,device=device,seed=4),
                    OrderedParentConv(p.parents,channels,max_slots=4,device=device,seed=5),
                    DihedralNeighborConv(p.neighbors,channels,device=device,seed=6),
                    ParentPrefixMixture(p.parents,channels,device=device),
                    FeatureGather(p.select_children,channels,device=device),
                    FeatureGather(p.select_neighbors,channels,device=device)]
        def forward(p,ops,x,visible):
            up,down,neighbor,prefix,select_child,select_neighbor=ops
            child_mask=visible[:,Tensor(p.select_children.csr_indices.copy(),device=visible.device)]
            neighbor_mask=visible[:,Tensor(p.select_neighbors.csr_indices.copy(),device=visible.device)]
            coarse=up(select_child(x),child_mask)
            return down(coarse)+prefix(coarse)+neighbor(select_neighbor(x),neighbor_mask)
        wops,pops=layers(whole),layers(patch)
        wparams=[p for layer in wops for p in layer.parameters()]
        pparams=[p for layer in pops for p in layer.parameters()]
        for left,right in zip(wparams,pparams):right.assign(left).realize()
        rng=np.random.default_rng(437)
        positions=np.array([whole.fine_input_ids.index(i) for i in patch.fine_input_ids])
        rows=np.array([whole.fine_output_ids.index(i) for i in patch.fine_output_ids])
        for all_hidden in (False,True):
            values=rng.normal(size=(2,len(whole.fine_input_ids),channels)).astype(np.float32)
            visible=rng.random(values.shape[:2])>.3
            if all_hidden:visible[:]=False
            values[~visible]=np.nan
            wx=Tensor(values,device=device);px=Tensor(values[:,positions,:],device=device)
            wy=forward(whole,wops,wx,Tensor(visible,device=device))
            py=forward(patch,pops,px,Tensor(visible[:,positions],device=device))
            up=rng.normal(size=(2,len(rows),channels)).astype(np.float32)
            full_up=np.zeros(wy.shape,dtype=np.float32);full_up[:,rows,:]=up
            wg=wy.gradient(wx,*wparams,gradient=Tensor(full_up,device=device))
            pg=py.gradient(px,*pparams,gradient=Tensor(up,device=device))
            np.testing.assert_allclose(py.numpy(),wy.numpy()[:,rows,:],atol=3e-5,rtol=3e-5)
            expected=wg[0].numpy()
            np.testing.assert_allclose(pg[0].numpy(),expected[:,positions,:],atol=3e-5,rtol=3e-5)
            outside=np.ones(expected.shape[1],dtype=bool);outside[positions]=False
            np.testing.assert_array_equal(expected[:,outside,:],0)
            for left,right in zip(wg[1:],pg[1:]):np.testing.assert_allclose(left.numpy(),right.numpy(),atol=3e-5,rtol=3e-5)

    def test_shared_parent_parameter_capacity_survives_small_patches(self):
        import inspect
        from catalan_dggs_gpu import ProviderPatch,OrderedParentConv
        self.assertIn('max_slots',inspect.signature(OrderedParentConv).parameters)
        config=json.loads(SNAPSHOT.read_text(encoding='utf-8'))['configurationId']
        patch=ProviderPatch.from_native(BINARY,SNAPSHOT,1,zones=[f'mbd1.{config}.h.1.0'])
        layer=OrderedParentConv(patch.parents,3,max_slots=4,device='CPU')
        self.assertEqual(layer.weight.shape,(4,3,3))
        from tinygrad import Tensor
        x=Tensor(np.ones((1,len(patch.coarse_ids),3),dtype=np.float32),device='CPU')
        y=layer(x)
        dw=y.sum().gradient(layer.weight)[0].numpy()
        self.assertTrue(np.all(dw[patch.parents.indices.shape[1]:]==0))
        with self.assertRaises(ValueError):OrderedParentConv(patch.parents,3,max_slots=0,device='CPU')

    def test_snapshot_backed_dependency_closure_and_cache(self):
        import catalan_dggs_gpu
        self.assertTrue(hasattr(catalan_dggs_gpu,'ProviderPatch'),'snapshot-backed provider patch required')
        cls=catalan_dggs_gpu.ProviderPatch
        snapshot=json.loads(SNAPSHOT.read_text(encoding='utf-8'))
        config=snapshot['configurationId']
        outputs=[f'mbd1.{config}.h.1.{r}' for r in [0,12]]
        patch=cls.from_native(BINARY,SNAPSHOT,1,zones=outputs)
        self.assertEqual(patch.fine_output_ids,tuple(outputs))
        self.assertEqual(patch.parents.execution_order,'parent-rank-v1')
        self.assertEqual(patch.coarse_ids,patch.children.require_complete_support().output_ids)
        required=set(patch.children.require_complete_support().required_input_ids)|set(patch.neighbors.require_complete_support().required_input_ids)
        self.assertEqual(set(patch.fine_input_ids),required)
        self.assertEqual(set(patch.fine_halo_ids),required-set(outputs))
        for topology,selection in ((patch.children,patch.select_children),(patch.neighbors,patch.select_neighbors)):
            selected=tuple(patch.fine_input_ids[j] for j in selection.csr_indices)
            self.assertEqual(selected,topology.require_complete_support().required_input_ids)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'provider.json';patch.save(path);restored=cls.load(path)
            self.assertEqual(restored.fine_input_ids,patch.fine_input_ids)
            np.testing.assert_array_equal(restored.parents.indices,patch.parents.indices)
            cache=json.loads(path.read_text(encoding='utf-8'));cache['document']['snapshot']['configurationId']='0'*64
            path.write_text(json.dumps(cache),encoding='utf-8')
            with self.assertRaises(ValueError):cls.load(path)
        documents=patch.to_document()
        documents['parents']['support']['rowComplete'][0]=False
        with self.assertRaises(ValueError):cls.from_document(documents)


if __name__=='__main__':unittest.main()
