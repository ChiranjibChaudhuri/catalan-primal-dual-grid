"""Validated fixed spherical-intersection areas; no GPU runtime import."""
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from ._npz import read_safe_npz
from .topology import SparseTopology, SCHEMA, LAYOUT
from .stencil import _integer
from .support import SupportMetadata

GEOMETRIC_SCHEMA="catalan-geometric-hierarchy-v1"
AREA_THRESHOLD=2048*np.finfo(np.float64).eps
AREA_TOLERANCE=2e-9


def _areas(values,n,name):
    if not isinstance(values,list) or len(values)!=n:
        raise ValueError(f"invalid {name} count")
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) for v in values):
        raise ValueError(f"{name} must be numbers")
    try:a=np.asarray(values,dtype=np.float64)
    except OverflowError:raise ValueError(f"{name} must be finite positive steradians") from None
    if not np.isfinite(a).all() or np.any(a<=0) or np.any(a>4*np.pi):
        raise ValueError(f"{name} must be finite positive steradians")
    return a


class GeometricTopology(SparseTopology):
    @classmethod
    def from_document(cls,document,**limits):
        if not isinstance(document,dict) or document.get("schema")!=GEOMETRIC_SCHEMA or document.get("areaUnits")!="steradians":
            raise ValueError("unsupported geometric schema/area units")
        if document.get("relativeOverlapThreshold")!=AREA_THRESHOLD or document.get("relativeClosureTolerance")!=AREA_TOLERANCE:
            raise ValueError("unsupported overlap numerical contract")
        base_document=dict(document,schema=SCHEMA)
        # Geometric support includes physical areas unavailable to the generic
        # CSR loader; validate it after all geometric arrays have been checked.
        base_document.pop("support",None)
        result=super().from_document(base_document,**limits)
        result.schema=GEOMETRIC_SCHEMA
        result.overlap_areas=_areas(document.get("overlapAreas"),len(result.csr_indices),"overlap areas")
        result.input_areas=_areas(document.get("inputAreas"),result.input_count,"input areas")
        result.output_areas=_areas(document.get("outputAreas"),result.output_count,"output areas")
        total=np.add.reduceat(result.overlap_areas,result.offsets[:-1])
        if np.any(np.abs(total/result.output_areas-1)>AREA_TOLERANCE):
            raise ValueError("incomplete geometric row coverage")
        incoming=np.bincount(result.csr_indices,weights=result.overlap_areas,minlength=result.input_count)
        if np.any(incoming/result.input_areas>1+AREA_TOLERANCE):
            raise ValueError("geometric columns exceed input cell area")
        result.weights=np.zeros_like(result.indices,dtype=np.float32)
        for i,(a,b) in enumerate(zip(result.offsets,result.offsets[1:])):
            if np.any(result.overlap_areas[a:b]/result.input_areas[result.csr_indices[a:b]]>1+AREA_TOLERANCE):
                raise ValueError("overlap exceeds input area")
            result.weights[i,:b-a]=result.overlap_areas[a:b]/result.output_areas[i]
        for a in [result.overlap_areas,result.input_areas,result.output_areas,result.weights]: a.setflags(write=False)
        central,cyclic=document.get("centralInputs"),document.get("cyclicInputs")
        result.central_inputs=result.cyclic_inputs=result.cyclic_order=None
        if central is not None or cyclic is not None:
            if document.get("cyclicOrder") not in ("central-first-ccw-min-rank-v1","explicit-cyclic-inputs-v1") or not isinstance(central,list) or not isinstance(cyclic,list) or len(central)!=result.output_count or len(cyclic)!=result.output_count:
                raise ValueError("invalid ordered geometry metadata")
            checked=[]
            for i,(c,row) in enumerate(zip(central,cyclic)):
                if c is not None: _integer(c,0,result.input_count-1,"central input")
                if not isinstance(row,list): raise ValueError("invalid cyclic row")
                for j in row: _integer(j,0,result.input_count-1,"cyclic input")
                ordered=([c] if c is not None else [])+row
                native=result.csr_indices[result.offsets[i]:result.offsets[i+1]].tolist()
                if len(set(ordered))!=len(ordered) or set(ordered)!=set(native):
                    raise ValueError("cyclic/central rows must exactly partition each geometric row")
                checked.append(tuple(row))
            result.central_inputs,result.cyclic_inputs=tuple(central),tuple(checked)
            result.cyclic_order=document["cyclicOrder"]
        result.parent_inputs=result.parent_order=None
        if document.get("parentInputs") is not None or document.get("parentOrder") is not None:
            parents=document.get("parentInputs")
            if result.relation!="parents" or document.get("parentOrder")!="ascending-global-rank-v1" or not isinstance(parents,list) or len(parents)!=result.output_count:
                raise ValueError("invalid canonical parent order metadata")
            checked=[]
            for i,row in enumerate(parents):
                if not isinstance(row,list): raise ValueError("invalid parent input row")
                for j in row: _integer(j,0,result.input_count-1,"parent input")
                source=result.csr_indices[result.offsets[i]:result.offsets[i+1]].tolist()
                canonical=sorted(source,key=lambda j:result.input_ranks[j])
                if row!=canonical:
                    raise ValueError("parent inputs must exactly match each row in ascending global rank")
                checked.append(tuple(row))
            result.parent_inputs=tuple(checked)
            result.parent_order=document["parentOrder"]
        result.execution_order=document.get("executionOrder")
        if "executionOrder" in document and (result.execution_order not in ("central-cyclic-v1","parent-rank-v1") or result.execution_order=="parent-rank-v1" and result.relation!="parents"):
            raise ValueError("invalid geometry execution order")
        result.support=None if document.get("support") is None else SupportMetadata.from_document(document["support"],result)
        return result

    def require_complete_support(self):
        if self.support is None:
            raise ValueError("legacy geometry has unknown output support")
        return self.support.require_complete()

    @classmethod
    def from_native(cls,executable,level,*,relation,grid_args=("--family","hex"),zones=None,**limits):
        _integer(level,0,30,"level")
        if relation not in ("parents","children"): raise ValueError("invalid geometric relation")
        command=[str(Path(executable).resolve(strict=True)),*grid_args,"geometric-stencil",str(level),"--relation",relation]
        with tempfile.TemporaryDirectory(prefix="catalan-geometric-") as folder:
            if zones is not None:
                selection=Path(folder)/"zones.json"
                selection.write_text(json.dumps(list(zones)),encoding="utf-8")
                command += ["--zones",str(selection)]
            completed=subprocess.run(command,capture_output=True,timeout=120)
            if completed.returncode:
                raise ValueError(f"native geometric stencil failed: {completed.stderr.decode('utf-8',errors='replace').strip()}")
            return cls.from_document(json.loads(completed.stdout),**limits)

    def save(self,path):
        payload=dict(schema=np.array(GEOMETRIC_SCHEMA),layout=np.array(LAYOUT),
            configuration=np.array(self.configuration),relation=np.array(self.relation),inputLevel=np.array(self.input_level),
            outputLevel=np.array(self.output_level),inputRanks=np.array([str(x) for x in self.input_ranks]),
            outputRanks=np.array([str(x) for x in self.output_ranks]),offsets=self.offsets,indices=self.csr_indices,
            overlapAreas=self.overlap_areas,inputAreas=self.input_areas,outputAreas=self.output_areas,
            areaUnits=np.array("steradians"),relativeOverlapThreshold=np.array(AREA_THRESHOLD),relativeClosureTolerance=np.array(AREA_TOLERANCE),
            support=np.array(json.dumps(None if self.support is None else self.support.to_document())))
        if self.central_inputs is not None or self.cyclic_inputs is not None or self.cyclic_order is not None:
            payload.update(
                centralInputs=np.array(json.dumps(self.central_inputs)),
                cyclicInputs=np.array(json.dumps(self.cyclic_inputs)),
                cyclicOrder=np.array(self.cyclic_order if self.cyclic_order is not None else ""),
            )
        if self.parent_inputs is not None:
            payload.update(parentInputs=np.array(json.dumps(self.parent_inputs)),parentOrder=np.array(self.parent_order))
        if self.execution_order is not None:
            payload["executionOrder"]=np.array(self.execution_order)
        with Path(path).open("wb") as destination:
            np.savez_compressed(destination,**payload)

    @classmethod
    def load(cls,path,**limits):
        max_in=_integer(limits.get("max_input_cells",1_000_000),1,2**31-1,"input cap")
        max_out=_integer(limits.get("max_output_cells",1_000_000),1,2**31-1,"output cap")
        max_edges=_integer(limits.get("max_edges",7_000_000),1,2**31-1,"edge cap")
        _integer(limits.get("max_padded_samples",14_000_000),1,2**31-1,"padded sample cap")
        max_meta=min(2**31-1,max(4_194_304,1536*(max_in+max_out+max_edges)))
        required=(
            "schema","layout","configuration","relation","inputLevel","outputLevel",
            "inputRanks","outputRanks","offsets","indices","overlapAreas","inputAreas","outputAreas",
            "areaUnits","relativeOverlapThreshold","relativeClosureTolerance",
        )
        optional=("centralInputs","cyclicInputs","cyclicOrder","parentInputs","parentOrder","support","executionOrder")
        specs={
            "schema":{"shape":(),"kinds":"U","max_itemsize":4096,"max_bytes":4096},
            "layout":{"shape":(),"kinds":"U","max_itemsize":4096,"max_bytes":4096},
            "configuration":{"shape":(),"kinds":"U","max_itemsize":4096,"max_bytes":4096},
            "relation":{"shape":(),"kinds":"U","max_itemsize":4096,"max_bytes":4096},
            "areaUnits":{"shape":(),"kinds":"U","max_itemsize":4096,"max_bytes":4096},
            "cyclicOrder":{"shape":(),"kinds":"U","max_itemsize":4096,"max_bytes":4096},
            "parentOrder":{"shape":(),"kinds":"U","max_itemsize":4096,"max_bytes":4096},
            "executionOrder":{"shape":(),"kinds":"U","max_itemsize":4096,"max_bytes":4096},
            "inputLevel":{"shape":(),"kinds":"iu","itemsize":(1,2,4,8),"max_bytes":4096},
            "outputLevel":{"shape":(),"kinds":"iu","itemsize":(1,2,4,8),"max_bytes":4096},
            "relativeOverlapThreshold":{"shape":(),"kinds":"f","itemsize":(4,8),"max_bytes":4096},
            "relativeClosureTolerance":{"shape":(),"kinds":"f","itemsize":(4,8),"max_bytes":4096},
            "inputRanks":{"ndim":1,"shape_check":lambda s:1<=s[0]<=max_in,"kinds":"U","max_itemsize":256,"max_bytes":max_in*256+65_536},
            "outputRanks":{"ndim":1,"shape_check":lambda s:1<=s[0]<=max_out,"kinds":"U","max_itemsize":256,"max_bytes":max_out*256+65_536},
            "offsets":{"ndim":1,"shape_check":lambda s:2<=s[0]<=max_out+1,"kinds":"iu","itemsize":(1,2,4,8),"max_bytes":(max_out+1)*8+65_536},
            "indices":{"ndim":1,"shape_check":lambda s:1<=s[0]<=max_edges,"kinds":"iu","itemsize":(1,2,4,8),"max_bytes":max_edges*8+65_536},
            "overlapAreas":{"ndim":1,"shape_check":lambda s:1<=s[0]<=max_edges,"kinds":"f","itemsize":8,"max_bytes":max_edges*8+65_536},
            "inputAreas":{"ndim":1,"shape_check":lambda s:1<=s[0]<=max_in,"kinds":"f","itemsize":8,"max_bytes":max_in*8+65_536},
            "outputAreas":{"ndim":1,"shape_check":lambda s:1<=s[0]<=max_out,"kinds":"f","itemsize":8,"max_bytes":max_out*8+65_536},
            "centralInputs":{"shape":(),"kinds":"U","max_itemsize":max_meta,"max_bytes":max_meta},
            "cyclicInputs":{"shape":(),"kinds":"U","max_itemsize":max_meta,"max_bytes":max_meta},
            "parentInputs":{"shape":(),"kinds":"U","max_itemsize":max_meta,"max_bytes":max_meta},
            "support":{"shape":(),"kinds":"U","max_itemsize":max_meta,"max_bytes":max_meta},
        }
        data=read_safe_npz(
            path,
            expected_members={k+".npy" for k in required},
            optional_members={k+".npy" for k in optional},
            array_specs=specs,
            max_metadata_bytes=max_meta,
        )
        d={k:data[k].tolist() for k in required}
        cyclic_present={"centralInputs","cyclicInputs","cyclicOrder"} & set(data)
        if cyclic_present:
            if cyclic_present!={"centralInputs","cyclicInputs","cyclicOrder"}:
                raise ValueError("incomplete cyclic cache metadata")
            try:
                central_val=json.loads(data["centralInputs"].item())
                cyclic_val=json.loads(data["cyclicInputs"].item())
            except (ValueError,TypeError) as exc:
                raise ValueError("invalid cached cyclic metadata JSON") from exc
            order_val=data["cyclicOrder"].item()
            if central_val is not None or cyclic_val is not None:
                d.update(centralInputs=central_val,cyclicInputs=cyclic_val,cyclicOrder=order_val)
        parent_present={"parentInputs","parentOrder"} & set(data)
        if parent_present:
            if parent_present!={"parentInputs","parentOrder"}:
                raise ValueError("incomplete parent cache metadata")
            try:
                parent_val=json.loads(data["parentInputs"].item())
            except (ValueError,TypeError) as exc:
                raise ValueError("invalid cached parent metadata JSON") from exc
            d.update(parentInputs=parent_val,parentOrder=data["parentOrder"].item())
        if "support" in data:
            try:
                d["support"]=json.loads(data["support"].item())
            except (ValueError,TypeError) as exc:
                raise ValueError("invalid cached support metadata JSON") from exc
        if "executionOrder" in data:
            d["executionOrder"]=data["executionOrder"].item()
        return cls.from_document(d,**limits)
