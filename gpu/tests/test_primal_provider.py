"""Host interchange for the original-root slice-and-dice metric policy."""
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BINARY=Path(os.environ.get('PRIMAL_TEST_BINARY',ROOT/'target/debug'/('mbd.exe' if os.name=='nt' else 'mbd')))
DEVICE=os.environ.get('PRIMAL_TEST_DEVICE','CPU')
FIXTURE=ROOT/'tests/fixtures/configuration-intrinsic-k0.json'


def independent_identity(snapshot):
    """Public native-v1 byte serialization, independent of provider code."""
    family=snapshot['family'];kind=family['kind']
    codes={'hexagon':1,'hexagon4':2,'hexagon7':3,'hexagon13':5,'hex-power':4}
    body=b'samavati-mbd/native-id/1/centroid-a3/1'+bytes([codes[kind]])
    if kind=='hex-power':body+=bytes([family['aperture'],family['steps']])
    body+=bytes([{'sphere':0,'wgs84-authalic':1}[snapshot['surface']['kind']]])
    body+=bytes.fromhex(snapshot['surface']['radiusBits'])[::-1]
    mesh=snapshot['mesh']
    body+=struct.pack('<QQ',len(mesh['vertices']),len(mesh['faces']))
    body+=b''.join(bytes.fromhex(value)[::-1] for row in mesh['vertices'] for value in row)
    body+=b''.join(struct.pack('<I',value) for row in mesh['faces'] for value in row)
    legacy=hashlib.sha256(body).hexdigest()
    return hashlib.sha256(b'catalan-dggs/slice-dice-primal/1'+legacy.encode('ascii')).hexdigest()


class PrimalSnapshotIdentityTests(unittest.TestCase):
    def test_host_recomputes_versioned_policy_identity_for_each_hex_family(self):
        from catalan_dggs_gpu.provider import snapshot_identity
        for family,tag,ratio in ((dict(kind='hexagon'),'h',3),
                                 (dict(kind='hexagon4'),'h4',4),
                                 (dict(kind='hexagon7'),'h7',7),
                                 (dict(kind='hexagon13'),'h13',13),
                                 (dict(kind='hex-power',aperture=4,steps=2),'hp',16)):
            snapshot=json.loads(FIXTURE.read_text(encoding='utf-8'))
            snapshot.update(family=family,hexGeometry='slice-dice-primal-v1')
            snapshot['configurationId']=independent_identity(snapshot)
            with self.subTest(family=family):
                self.assertEqual(snapshot_identity(snapshot),(snapshot['configurationId'],tag,ratio,32))
                for geometry in ('interpolating-v1','intrinsic-equilateral-gnomonic-v1','slice-dice-primal-v2'):
                    changed=copy.deepcopy(snapshot);changed['hexGeometry']=geometry
                    with self.assertRaises(ValueError):snapshot_identity(changed)


class PrimalNativeProviderTests(unittest.TestCase):
    def native_snapshot(self):
        result=subprocess.run([str(BINARY),'configuration-snapshot'],capture_output=True,timeout=120)
        self.assertEqual(result.returncode,0,result.stderr.decode('utf-8',errors='replace'))
        snapshot=json.loads(result.stdout)
        self.assertEqual(snapshot['hexGeometry'],'slice-dice-primal-v1')
        self.assertEqual(snapshot['family'],dict(kind='hexagon4'))
        self.assertEqual(len(snapshot['mesh']['vertices']),32)
        self.assertEqual(len(snapshot['mesh']['faces']),60)
        self.assertEqual(snapshot['configurationId'],independent_identity(snapshot))
        return snapshot

    def test_native_snapshot_patch_and_cache_preserve_identity_and_physical_areas(self):
        from catalan_dggs_gpu import ProviderPatch
        from catalan_dggs_gpu.provider import snapshot_identity
        snapshot=self.native_snapshot();config=snapshot['configurationId']
        self.assertEqual(snapshot_identity(snapshot),(config,'h4',4,32))
        whole=ProviderPatch.from_native(BINARY,snapshot,1)
        outputs=[f'mbd1.{config}.h4.1.{rank}' for rank in (0,12,121)]
        selected=ProviderPatch.from_native(BINARY,snapshot,1,zones=outputs)
        self.assertEqual(selected.fine_output_ids,tuple(outputs))
        self.assertEqual(len(whole.fine_output_ids),122)
        self.assertEqual(len(whole.coarse_ids),32)
        for table in (whole.parents,whole.children):
            self.assertAlmostEqual(float(table.input_areas.sum()),4*np.pi,places=11)
            self.assertAlmostEqual(float(table.output_areas.sum()),4*np.pi,places=11)
            np.testing.assert_allclose(np.add.reduceat(table.overlap_areas,table.offsets[:-1]),table.output_areas,rtol=2e-9,atol=0)
        for table_name in ('neighbors','parents','children'):
            full=getattr(whole,table_name);part=getattr(selected,table_name)
            self.assertEqual(part.configuration,config)
            self.assertTrue(part.require_complete_support().complete)
            if table_name!='neighbors':
                positions=[full.output_ranks.index(rank) for rank in part.output_ranks]
                np.testing.assert_array_equal(part.output_areas,full.output_areas[positions])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'primal.json';selected.save(path);restored=ProviderPatch.load(path)
            self.assertEqual(restored.to_document(),selected.to_document())
            np.testing.assert_array_equal(restored.parents.overlap_areas,selected.parents.overlap_areas)
            # Re-signing a modified cache must not bypass native identity checks.
            envelope=json.loads(path.read_text(encoding='utf-8'))
            envelope['document']['snapshot']['hexGeometry']='interpolating-v1'
            canonical=json.dumps(envelope['document'],sort_keys=True,separators=(',',':'),allow_nan=False)
            envelope['sha256']=hashlib.sha256(canonical.encode()).hexdigest()
            path.write_text(json.dumps(envelope),encoding='utf-8')
            with self.assertRaises(ValueError):ProviderPatch.load(path)

    def test_native_primal_areas_support_masked_transfers_and_gradients(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu import GeometricReduce,ProviderPatch
        snapshot=self.native_snapshot();config=snapshot['configurationId']
        patch=ProviderPatch.from_native(BINARY,snapshot,1,zones=[f'mbd1.{config}.h4.1.{rank}' for rank in (0,12,121)])
        rng=np.random.default_rng(20261030)
        for topology in (patch.children,patch.parents):
            for normalization in ('available','output_area'):
                with self.subTest(relation=topology.relation,normalization=normalization):
                    values=rng.normal(size=(2,topology.input_count,2)).astype(np.float64)
                    visible=rng.random(values.shape)>.35;visible[1,:,0]=False
                    values[~visible]=np.nan
                    upstream=rng.normal(size=(2,topology.output_count,2))
                    expected=np.zeros((2,topology.output_count,2),dtype=np.longdouble)
                    support=np.zeros_like(expected);gradient=np.zeros_like(values,dtype=np.longdouble)
                    for row,(start,end) in enumerate(zip(topology.offsets,topology.offsets[1:])):
                        for batch in range(2):
                            for channel in range(2):
                                edges=[(int(j),np.longdouble(area)) for j,area in zip(topology.csr_indices[start:end],topology.overlap_areas[start:end]) if visible[batch,j,channel]]
                                total=sum((area for _,area in edges),np.longdouble(0))
                                support[batch,row,channel]=total/np.longdouble(topology.output_areas[row])
                                denominator=total if normalization=='available' else np.longdouble(topology.output_areas[row])
                                if denominator:
                                    for j,area in edges:
                                        expected[batch,row,channel]+=np.longdouble(values[batch,j,channel])*area/denominator
                                        gradient[batch,j,channel]+=np.longdouble(upstream[batch,row,channel])*area/denominator
                    layer=GeometricReduce(topology,2,dtype='float64',normalization=normalization,device=DEVICE)
                    x=Tensor(values,device=DEVICE);mask=Tensor(visible,device=DEVICE)
                    y,actual_support=layer.with_support(x,mask)
                    dx=y.gradient(x,gradient=Tensor(upstream,device=DEVICE))[0]
                    np.testing.assert_allclose(y.numpy(),expected.astype(np.float64),atol=2e-14,rtol=2e-14)
                    np.testing.assert_allclose(actual_support.numpy(),support.astype(np.float64),atol=2e-14,rtol=2e-14)
                    np.testing.assert_allclose(dx.numpy(),gradient.astype(np.float64),atol=2e-14,rtol=2e-14)

    def test_default_patch_ordered_composition_matches_whole_outputs_and_shared_gradients(self):
        from tinygrad import Tensor
        from catalan_dggs_gpu import (ProviderPatch,FeatureGather,OrderedChildConv,OrderedParentConv,
                                     DihedralNeighborConv,ParentPrefixMixture)
        snapshot=self.native_snapshot();config=snapshot['configurationId']
        whole=ProviderPatch.from_native(BINARY,snapshot,1)
        patch=ProviderPatch.from_native(BINARY,snapshot,1,zones=[f'mbd1.{config}.h4.1.{rank}' for rank in (0,12,121)])
        channels=3
        def layers(p):
            return [OrderedChildConv(p.children,channels,device=DEVICE,seed=41),
                    OrderedParentConv(p.parents,channels,max_slots=4,device=DEVICE,seed=42),
                    DihedralNeighborConv(p.neighbors,channels,device=DEVICE,seed=43),
                    ParentPrefixMixture(p.parents,channels,device=DEVICE),
                    FeatureGather(p.select_children,channels,device=DEVICE),
                    FeatureGather(p.select_neighbors,channels,device=DEVICE)]
        def forward(p,ops,x,visible):
            up,down,neighbor,prefix,select_child,select_neighbor=ops
            child_mask=visible[:,Tensor(p.select_children.csr_indices.copy(),device=DEVICE)]
            neighbor_mask=visible[:,Tensor(p.select_neighbors.csr_indices.copy(),device=DEVICE)]
            coarse=up(select_child(x),child_mask)
            return down(coarse)+prefix(coarse)+neighbor(select_neighbor(x),neighbor_mask)
        wops,pops=layers(whole),layers(patch)
        wparams=[parameter for layer in wops for parameter in layer.parameters()]
        pparams=[parameter for layer in pops for parameter in layer.parameters()]
        self.assertEqual([parameter.shape for parameter in wparams],[parameter.shape for parameter in pparams])
        for source,target in zip(wparams,pparams):target.assign(source).realize()
        rng=np.random.default_rng(20261031)
        positions=np.array([whole.fine_input_ids.index(text) for text in patch.fine_input_ids])
        rows=np.array([whole.fine_output_ids.index(text) for text in patch.fine_output_ids])
        for all_hidden in (False,True):
            with self.subTest(all_hidden=all_hidden,device=DEVICE):
                values=rng.normal(size=(2,len(whole.fine_input_ids),channels)).astype(np.float32)
                visible=rng.random(values.shape[:2])>.3
                if all_hidden:visible[:]=False
                values[~visible]=np.nan
                wx=Tensor(values,device=DEVICE);px=Tensor(values[:,positions,:],device=DEVICE)
                wy=forward(whole,wops,wx,Tensor(visible,device=DEVICE))
                py=forward(patch,pops,px,Tensor(visible[:,positions],device=DEVICE))
                upstream=rng.normal(size=(2,len(rows),channels)).astype(np.float32)
                full_upstream=np.zeros(wy.shape,dtype=np.float32);full_upstream[:,rows,:]=upstream
                wg=wy.gradient(wx,*wparams,gradient=Tensor(full_upstream,device=DEVICE))
                pg=py.gradient(px,*pparams,gradient=Tensor(upstream,device=DEVICE))
                self.assertTrue(np.isfinite(wy.numpy()).all())
                self.assertTrue(np.isfinite(py.numpy()).all())
                for derivative in (*wg,*pg):self.assertTrue(np.isfinite(derivative.numpy()).all())
                np.testing.assert_allclose(py.numpy(),wy.numpy()[:,rows,:],atol=3e-5,rtol=3e-5,equal_nan=False)
                expected=wg[0].numpy()
                np.testing.assert_array_equal(expected[~visible],0)
                np.testing.assert_array_equal(pg[0].numpy()[~visible[:,positions]],0)
                np.testing.assert_allclose(pg[0].numpy(),expected[:,positions,:],atol=3e-5,rtol=3e-5,equal_nan=False)
                outside=np.ones(expected.shape[1],dtype=bool);outside[positions]=False
                np.testing.assert_array_equal(expected[:,outside,:],0)
                for full,selected in zip(wg[1:],pg[1:]):
                    np.testing.assert_allclose(full.numpy(),selected.numpy(),atol=3e-5,rtol=3e-5,equal_nan=False)


if __name__=='__main__':unittest.main()
