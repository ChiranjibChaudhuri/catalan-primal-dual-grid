"""Host-only checks for geometry/topology support and execution ordering."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from catalan_dggs_gpu import GeometricTopology, OrderedGeometry, Stencil

ROOT = Path(__file__).resolve().parents[2]


def _find_mbd() -> Path:
    candidates = (
        ("target/release/mbd.exe", "target/debug/mbd.exe", "target/release/mbd", "target/debug/mbd")
        if os.name == "nt"
        else ("target/release/mbd", "target/debug/mbd", "target/release/mbd.exe", "target/debug/mbd.exe")
    )
    for rel in candidates:
        p = ROOT / rel
        if p.exists():
            return p
    raise FileNotFoundError("mbd binary not found; build with `cargo build --release --bin mbd`")


BINARY = _find_mbd()
LEGACY_HEX = ("--family", "hex", "--aperture", "3", "--base", "icosahedron", "--hex-geometry", "interpolating")


def zone(level, rank, family="h", configuration="0"*64):
    return f"mbd1.{configuration}.{family}.{level}.{rank}"


def support(inputs, outputs, il, ol, scope):
    required = [zone(il, rank) for rank in inputs]
    output = [zone(ol, rank) for rank in outputs]
    return dict(schema="catalan-stencil-support-v1", scope=scope, complete=True,
                rowComplete=[True]*len(outputs), requiredInputIds=required,
                outputIds=output, haloIds=[text for text in required if text not in output],
                inputDomainComplete=False, outputDomainComplete=False)


def graph_document():
    return dict(schema="catalan-hex-stencil-v1", layout="center-plus-native-neighbor-slots-v1",
                configuration="0"*64, level=0, inputRanks=[str(i) for i in range(6)], outputRanks=["0"],
                indices=[[0,1,2,3,4,5,0]], degrees=[5],
                support=support(range(6),[0],0,0,"topological-one-ring"))


def parent_document():
    metadata = support([2,7,11],[5],0,1,"geometric-relative-closure")
    metadata.update(outputCoverageFractions=[1.],inputCoverageFractions=[.25,.5,.75],
                    inputComplete=[False,False,False],coverageTolerance=2e-9)
    return dict(schema="catalan-geometric-hierarchy-v1",layout="csr-input-rows-v1",configuration="0"*64,
                relation="parents",inputLevel=0,outputLevel=1,inputRanks=["2","7","11"],outputRanks=["5"],
                offsets=[0,3],indices=[0,1,2],overlapAreas=[.5,1.,1.5],inputAreas=[2.,2.,2.],outputAreas=[3.],
                areaUnits="steradians",relativeOverlapThreshold=2048*np.finfo(float).eps,relativeClosureTolerance=2e-9,
                centralInputs=[1],cyclicInputs=[[2,0]],cyclicOrder="central-first-ccw-min-rank-v1",
                parentInputs=[[0,1,2]],parentOrder="ascending-global-rank-v1",support=metadata)


class SupportHostTests(unittest.TestCase):
    def test_graph_support_is_checked_and_is_not_observation_visibility(self):
        topology = Stencil.from_document(graph_document())
        self.assertIsNotNone(getattr(topology,"support",None),"native completeness metadata was dropped")
        metadata = topology.require_complete_support()
        self.assertTrue(metadata.complete)
        self.assertEqual(metadata.scope,"topological-one-ring")
        self.assertEqual(metadata.family,"h")
        self.assertEqual(metadata.required_input_ids,tuple(zone(0,i) for i in range(6)))
        self.assertEqual(metadata.halo_ids,tuple(zone(0,i) for i in range(1,6)))
        document = metadata.to_document()
        document["requiredInputIds"].clear()
        self.assertEqual(len(metadata.required_input_ids),6)
        with self.assertRaises((AttributeError,TypeError)):
            metadata.complete = False

    def test_legacy_support_is_unknown_and_incomplete_claims_cannot_be_required(self):
        for factory,document in [(Stencil,graph_document()),(GeometricTopology,parent_document())]:
            document.pop("support")
            topology = factory.from_document(document)
            self.assertIsNone(topology.support)
            with self.assertRaises(ValueError): topology.require_complete_support()
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/"legacy.npz";topology.save(path)
                self.assertIsNone(factory.load(path).support)
        document=graph_document()
        document["support"].update(complete=False,rowComplete=[False])
        topology=Stencil.from_document(document)
        with self.assertRaises(ValueError): topology.require_complete_support()

    def test_graph_metadata_rejects_foreign_or_noncanonical_ids_and_bad_flags(self):
        mutations=[]
        for field,value in [("schema","future"),("scope","geometric-relative-closure"),("complete",1),
                            ("rowComplete",[1]),("rowComplete",[]),("complete",False),
                            ("inputDomainComplete",1),("outputDomainComplete","false"),
                            ("haloIds",[]),("outputIds",[zone(1,0)]),
                            ("requiredInputIds",[zone(0,i,"h4") if i==1 else zone(0,i) for i in range(6)])]:
            changed=graph_document();changed["support"][field]=value;mutations.append(changed)
        for text in [zone(0,1,configuration="1"*64),zone(0,"01"),zone(0,2),zone(31,1),zone(0,1,family="unknown")]:
            changed=graph_document();changed["support"]["requiredInputIds"][1]=text;mutations.append(changed)
        for i,changed in enumerate(mutations):
            with self.subTest(i=i),self.assertRaises(ValueError): Stencil.from_document(changed)

    def test_geometric_partial_input_coverage_is_valid_complete_output_support(self):
        topology=GeometricTopology.from_document(parent_document())
        self.assertIsNotNone(getattr(topology,"support",None),"geometric closure metadata was dropped")
        metadata=topology.require_complete_support()
        self.assertEqual(metadata.input_complete,(False,False,False))
        self.assertEqual(metadata.input_coverage_fractions,(.25,.5,.75))
        self.assertEqual(metadata.output_coverage_fractions,(1.,))
        self.assertEqual(metadata.halo_ids,metadata.required_input_ids)
        self.assertFalse(metadata.output_domain_complete)
        self.assertEqual(topology.parent_inputs,((0,1,2),))

    def test_geometric_metadata_checks_actual_csr_area_fractions_and_shapes(self):
        for field,value in [("inputCoverageFractions",[.25,.5,.5]),("outputCoverageFractions",[.9]),
                            ("inputCoverageFractions",[True,.5,.75]),("outputCoverageFractions",[float("nan")]),
                            ("inputComplete",[False,False,True]),("inputComplete",[0,0,0]),
                            ("coverageTolerance",1.),("inputDomainComplete",True),("outputDomainComplete",True)]:
            changed=parent_document();changed["support"][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError): GeometricTopology.from_document(changed)
        changed=parent_document();changed["support"]["extra"]=False
        with self.assertRaises(ValueError): GeometricTopology.from_document(changed)

    def test_parent_rank_execution_preserves_distinct_physical_roles(self):
        topology=GeometricTopology.from_document(parent_document())
        self.assertEqual(getattr(topology,"parent_inputs",None),((0,1,2),))
        cyclic=OrderedGeometry.from_geometric(topology)
        rank=OrderedGeometry.from_geometric(topology,parent_order="rank")
        np.testing.assert_array_equal(cyclic.csr_indices,[1,2,0])
        np.testing.assert_array_equal(rank.csr_indices,[0,1,2])
        np.testing.assert_array_equal(rank.overlap_areas,[.5,1.,1.5])
        self.assertEqual(rank.central_inputs,(1,))
        self.assertEqual(rank.cyclic_inputs,((2,0),))
        self.assertEqual(rank.execution_order,"parent-rank-v1")
        self.assertEqual(cyclic.execution_order,"central-cyclic-v1")
        self.assertIs(rank.support,topology.support)
        self.assertEqual(rank.require_complete_support().to_document(),topology.support.to_document())
        for order in ["unknown",True]:
            with self.assertRaises(ValueError): OrderedGeometry.from_geometric(topology,parent_order=order)
        changed=parent_document();changed.update(relation="children",inputLevel=1,outputLevel=0)
        for field in ["support","parentInputs","parentOrder"]: changed.pop(field)
        with self.assertRaises(ValueError): OrderedGeometry.from_geometric(GeometricTopology.from_document(changed),parent_order="rank")

    def test_parent_order_must_exactly_match_rows_and_global_rank(self):
        for field,value in [("parentOrder","unknown"),("parentInputs",[[2,1,0]]),
                            ("parentInputs",[[0,1,1]]),("parentInputs",[[0,1]]),
                            ("parentInputs",[[True,1,2]]),("executionOrder","unknown")]:
            changed=parent_document();changed[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError): GeometricTopology.from_document(changed)

    def test_json_npz_and_ordered_factories_preserve_support_and_execution_order(self):
        document=parent_document();document["executionOrder"]="parent-rank-v1"
        topology=OrderedGeometry.from_document(document)
        with tempfile.TemporaryDirectory() as folder:
            for factory,value in [(OrderedGeometry,topology),(GeometricTopology,GeometricTopology.from_document(parent_document())),(Stencil,Stencil.from_document(graph_document()))]:
                path=Path(folder)/(factory.__name__+".npz");value.save(path)
                restored=factory.load(path)
                self.assertEqual(restored.support.to_document(),value.support.to_document())
                np.testing.assert_array_equal(restored.indices,value.indices)
                with np.load(path,allow_pickle=False) as archive:
                    self.assertTrue(all(archive[key].dtype.kind!="O" for key in archive.files))
                if factory is OrderedGeometry:
                    self.assertEqual(restored.execution_order,"parent-rank-v1")
                    self.assertEqual(restored.central_inputs,topology.central_inputs)
                    self.assertEqual(restored.cyclic_inputs,topology.cyclic_inputs)
                    self.assertEqual(restored.parent_inputs,topology.parent_inputs)
            jsonpath=Path(folder)/"parent.json";jsonpath.write_text(json.dumps(document))
            restored=OrderedGeometry.from_json(jsonpath)
            self.assertEqual(restored.execution_order,"parent-rank-v1")
            np.testing.assert_array_equal(restored.csr_indices,[0,1,2])

    def test_npz_revalidates_support_and_parent_metadata_without_pickle(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"parents.npz"
            GeometricTopology.from_document(parent_document()).save(path)
            with np.load(path,allow_pickle=False) as archive:
                original={key:archive[key] for key in archive.files}
            changed=copy.deepcopy(parent_document()["support"])
            changed["inputCoverageFractions"][0]=.5
            for field,value in [("support",np.array(json.dumps(changed))),
                                ("parentInputs",np.array("[[2,1,0]]")),
                                ("executionOrder",np.array("unknown")),
                                ("support",np.array([object()],dtype=object))]:
                arrays=dict(original);arrays[field]=value;np.savez(path,**arrays)
                with self.subTest(field=field),self.assertRaises(ValueError): GeometricTopology.load(path)
            graph=Path(folder)/"graph.npz";Stencil.from_document(graph_document()).save(graph)
            with np.load(graph,allow_pickle=False) as archive:
                arrays={key:archive[key] for key in archive.files}
            changed=graph_document()["support"];changed["requiredInputIds"][0]=zone(0,5)
            arrays["support"]=np.array(json.dumps(changed));np.savez(graph,**arrays)
            with self.assertRaises(ValueError): Stencil.load(graph)

    def test_native_support_and_full_or_patch_column_claims(self):
        graph=Stencil.from_native(BINARY,1,grid_args=LEGACY_HEX)
        self.assertTrue(graph.require_complete_support().output_domain_complete)
        for relation,level in [("parents",1),("children",0)]:
            topology=GeometricTopology.from_native(BINARY,level,relation=relation,grid_args=LEGACY_HEX)
            metadata=topology.require_complete_support()
            self.assertTrue(all(metadata.input_complete))
            patch=GeometricTopology.from_native(BINARY,level,relation=relation,grid_args=LEGACY_HEX,zones=[metadata.output_ids[0]])
            self.assertTrue(patch.require_complete_support().complete)
            self.assertFalse(patch.support.output_domain_complete)
            self.assertTrue(any(not value for value in patch.support.input_complete))
        parent=OrderedGeometry.from_native(BINARY,1,relation="parents",grid_args=LEGACY_HEX)
        self.assertEqual(parent.execution_order,"central-cyclic-v1")
        rank=OrderedGeometry.from_geometric(parent,parent_order="rank")
        for row,(a,b) in enumerate(zip(rank.offsets,rank.offsets[1:])):
            self.assertEqual(tuple(rank.csr_indices[a:b]),rank.parent_inputs[row])

    def test_support_import_and_validation_do_not_import_tinygrad(self):
        command="import sys;from catalan_dggs_gpu.support import SupportMetadata;from catalan_dggs_gpu import GeometricTopology,OrderedGeometry,Stencil;assert 'tinygrad' not in sys.modules"
        result=subprocess.run([sys.executable,"-c",command],capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr.decode(errors="replace"))

    def test_geometric_cyclic_order_roundtrip_and_duplicate_zip_rejection(self):
        # 1. Plain GeometricTopology without cyclic metadata preserves cyclic_order=None
        plain_doc = parent_document()
        for k in ("centralInputs", "cyclicInputs", "cyclicOrder", "parentInputs", "parentOrder"):
            plain_doc.pop(k)
        plain = GeometricTopology.from_document(plain_doc)
        self.assertIsNone(plain.cyclic_order)
        with tempfile.TemporaryDirectory() as folder:
            p_plain = Path(folder) / "plain.npz"
            plain.save(p_plain)
            with zipfile.ZipFile(p_plain, "r") as zf:
                self.assertNotIn("cyclicOrder.npy", zf.namelist())
            restored_plain = GeometricTopology.load(p_plain)
            self.assertIsNone(restored_plain.cyclic_order)
            self.assertIsNone(restored_plain.central_inputs)
            self.assertIsNone(restored_plain.cyclic_inputs)

            # 2. OrderedGeometry with explicit cyclic inputs preserves "explicit-cyclic-inputs-v1"
            explicit = OrderedGeometry.from_geometric(plain, central_inputs=[1], cyclic_inputs=[[2, 0]])
            self.assertEqual(explicit.cyclic_order, "explicit-cyclic-inputs-v1")
            p_exp = Path(folder) / "explicit.npz"
            explicit.save(p_exp)
            restored_exp = OrderedGeometry.load(p_exp)
            self.assertEqual(restored_exp.cyclic_order, "explicit-cyclic-inputs-v1")
            self.assertEqual(restored_exp.central_inputs, (1,))
            self.assertEqual(restored_exp.cyclic_inputs, ((2, 0),))

            # 3. Duplicate ZIP member is rejected with ValueError
            p_dup = Path(folder) / "dup.npz"
            with zipfile.ZipFile(p_plain, "r") as zin, zipfile.ZipFile(p_dup, "w") as zout:
                for info in zin.infolist():
                    zout.writestr(info.filename, zin.read(info.filename))
                zout.writestr("overlapAreas.npy", zin.read("overlapAreas.npy"))
            with self.assertRaises(ValueError):
                GeometricTopology.load(p_dup)


if __name__=="__main__": unittest.main()
