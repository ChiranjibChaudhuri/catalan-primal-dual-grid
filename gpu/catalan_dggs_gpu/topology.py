"""Exact sparse topology interchange and bounded GPU execution tables (host only)."""
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from ._npz import read_safe_npz
from .stencil import Stencil, _integer, _ranks

SCHEMA = "catalan-hierarchy-stencil-v1"
GRAPH_SCHEMA = "catalan-sparse-topology-v1"
LAYOUT = "csr-input-rows-v1"


class SparseTopology:
    def __init__(self):
        raise TypeError("use SparseTopology factories")

    @property
    def input_count(self): return len(self.input_ranks)

    @property
    def output_count(self): return len(self.output_ranks)

    @classmethod
    def from_document(cls, document, *, max_input_cells=1_000_000,
                      max_output_cells=1_000_000, max_edges=7_000_000,
                      max_padded_samples=14_000_000):
        for value, name in [(max_input_cells,"input cap"), (max_output_cells,"output cap"),
                            (max_edges,"edge cap"), (max_padded_samples,"padded sample cap")]:
            _integer(value, 1, 2**31-1, name)
        if not isinstance(document, dict) or document.get("layout") != LAYOUT:
            raise ValueError("unsupported sparse layout")
        schema, relation = document.get("schema"), document.get("relation")
        valid = (schema == SCHEMA and relation in ("parents","children")) or (
                 schema == GRAPH_SCHEMA and relation in ("neighbors","center-neighbors","selection"))
        if not valid: raise ValueError("unsupported sparse schema/relation")
        configuration = document.get("configuration")
        if not isinstance(configuration,str) or re.fullmatch("[0-9a-f]{64}",configuration) is None:
            raise ValueError("invalid grid configuration")
        il = _integer(document.get("inputLevel"),0,30,"input level")
        ol = _integer(document.get("outputLevel"),0,30,"output level")
        if il != ol + ({"parents":-1,"children":1}.get(relation,0)):
            raise ValueError("inconsistent relation levels")
        inputs = _ranks(document.get("inputRanks"),max_input_cells,"input ranks")
        outputs = _ranks(document.get("outputRanks"),max_output_cells,"output ranks")
        if tuple(sorted(inputs)) != inputs or tuple(sorted(outputs)) != outputs:
            raise ValueError("ranks must be sorted")
        offsets, edges = document.get("offsets"), document.get("indices")
        if not isinstance(offsets,list) or len(offsets) != len(outputs)+1:
            raise ValueError("CSR offset count mismatch")
        if not isinstance(edges,list) or not 1 <= len(edges) <= max_edges:
            raise ValueError("invalid or over-budget edge count")
        for v in offsets: _integer(v,0,len(edges),"offset")
        for v in edges: _integer(v,0,len(inputs)-1,"input index")
        if offsets[0] != 0 or offsets[-1] != len(edges) or any(b<=a for a,b in zip(offsets,offsets[1:])):
            raise ValueError("nonempty CSR rows must partition all edges")
        degrees = np.diff(np.array(offsets,dtype=np.int32))
        counts = np.bincount(edges,minlength=len(inputs))
        width, reverse_width = int(degrees.max()), max(1,int(counts.max()))
        # Budget both rectangular tables before either is allocated. There is
        # no assumed topological degree, including for grouped apertures.
        if len(outputs)*width > max_padded_samples or len(inputs)*reverse_width > max_padded_samples:
            raise ValueError("padded forward/reverse tables exceed allocation cap")
        if len(outputs)*width > 2**31-1:
            raise ValueError("flattened gather index exceeds int32")
        positions = {r:i for i,r in enumerate(inputs)}
        rows = []
        for i,(a,b) in enumerate(zip(offsets,offsets[1:])):
            row = edges[a:b]
            if len(set(row)) != len(row): raise ValueError("duplicate relationship in row")
            if relation == "selection" and (len(row)!=1 or inputs[row[0]]!=outputs[i]):
                raise ValueError("selection rows must preserve the exact global rank")
            if relation in ("neighbors","center-neighbors"):
                center = positions.get(outputs[i])
                has_center = relation == "center-neighbors"
                if center is None or (has_center and row[0] != center) or (not has_center and center in row):
                    raise ValueError("invalid graph center")
                if len(row)-int(has_center) not in (5,6): raise ValueError("invalid hex graph degree")
                if has_center and center in row[1:]: raise ValueError("duplicate graph center")
            rows.append(row)
        if relation in ("neighbors","center-neighbors"):
            selected = {positions[r]:i for i,r in enumerate(outputs)}
            adjacency = [set(row[int(relation=="center-neighbors"):]) for row in rows]
            for i, row in enumerate(adjacency):
                center = positions[outputs[i]]
                if any(center not in adjacency[selected[j]] for j in row if j in selected):
                    raise ValueError("nonreciprocal graph adjacency")
        indices = np.zeros((len(outputs),width),dtype=np.int32)
        reverse = np.zeros((len(inputs),reverse_width),dtype=np.int32)
        used = np.zeros(len(inputs),dtype=np.int32)
        for i,row in enumerate(rows):
            indices[i,:len(row)] = row
            for k,j in enumerate(row):
                reverse[j,used[j]] = i*width+k
                used[j] += 1
        result = cls.__new__(cls)
        result.schema, result.configuration, result.relation = schema,configuration,relation
        result.input_level, result.output_level = il,ol
        result.input_ranks, result.output_ranks = inputs,outputs
        result.offsets, result.csr_indices = np.array(offsets,dtype=np.int32),np.array(edges,dtype=np.int32)
        result.indices, result.degrees = indices,degrees
        result.mask = np.arange(width)[None,:]<degrees[:,None]
        result.reverse_indices = reverse
        result.reverse_mask = np.arange(reverse_width)[None,:]<used[:,None]
        for a in [result.offsets,result.csr_indices,result.indices,result.degrees,result.mask,reverse,result.reverse_mask]:
            a.setflags(write=False)
        return result

    @classmethod
    def from_selection(cls,configuration,level,input_ranks,output_ranks,**limits):
        """Align two sorted rank domains through the ordinary bounded sparse VJP."""
        if not isinstance(input_ranks,(list,tuple)) or not isinstance(output_ranks,(list,tuple)):
            raise ValueError("selection rank domains must be lists or tuples")
        if len(input_ranks)>limits.get("max_input_cells",1_000_000) or len(output_ranks)>limits.get("max_output_cells",1_000_000):
            raise ValueError("selection rank domain exceeds budget")
        inputs=[str(r) for r in input_ranks]; outputs=[str(r) for r in output_ranks]
        positions={r:i for i,r in enumerate(inputs)}
        try: indices=[positions[r] for r in outputs]
        except KeyError as error: raise ValueError("selected ranks are not in the source domain") from error
        return cls.from_document(dict(schema=GRAPH_SCHEMA,layout=LAYOUT,configuration=configuration,
            relation="selection",inputLevel=level,outputLevel=level,inputRanks=inputs,outputRanks=outputs,
            offsets=list(range(len(outputs)+1)),indices=indices),**limits)

    @classmethod
    def from_stencil(cls, stencil, *, include_center=False, **limits):
        if not isinstance(stencil,Stencil): raise TypeError("validated Stencil required")
        if type(include_center) is not bool: raise ValueError("include_center must be bool")
        offsets,indices = [0],[]
        for row,degree in zip(stencil.indices,stencil.degrees):
            indices.extend(int(x) for x in row[0 if include_center else 1:int(degree)+1])
            offsets.append(len(indices))
        return cls.from_document(dict(schema=GRAPH_SCHEMA,layout=LAYOUT,
            configuration=stencil.configuration,relation="center-neighbors" if include_center else "neighbors",
            inputLevel=stencil.level,outputLevel=stencil.level,
            inputRanks=[str(x) for x in stencil.input_ranks],outputRanks=[str(x) for x in stencil.output_ranks],
            offsets=offsets,indices=indices),**limits)

    @classmethod
    def from_json(cls,path,**limits):
        return cls.from_document(json.loads(Path(path).read_text(encoding="utf-8")),**limits)

    @classmethod
    def from_native(cls, executable, level, *, relation, grid_args=("--family","hex"), zones=None, **limits):
        _integer(level,0,30,"level")
        if relation not in ("parents","children"): raise ValueError("invalid hierarchy relation")
        command = [str(Path(executable).resolve(strict=True)),*grid_args,"hierarchy-stencil",str(level),"--relation",relation]
        with tempfile.TemporaryDirectory(prefix="catalan-hierarchy-") as folder:
            if zones is not None:
                path = Path(folder)/"zones.json"
                path.write_text(json.dumps(list(zones)),encoding="utf-8")
                command += ["--zones",str(path)]
            result = subprocess.run(command,capture_output=True,timeout=120)
            if result.returncode:
                raise ValueError(f"native hierarchy failed: {result.stderr.decode('utf-8',errors='replace').strip()}")
            return cls.from_document(json.loads(result.stdout),**limits)

    def save(self,path):
        with Path(path).open("wb") as destination:
            np.savez_compressed(destination,schema=np.array(self.schema),layout=np.array(LAYOUT),
                configuration=np.array(self.configuration),relation=np.array(self.relation),
                inputLevel=np.array(self.input_level),outputLevel=np.array(self.output_level),
                inputRanks=np.array([str(x) for x in self.input_ranks]),
                outputRanks=np.array([str(x) for x in self.output_ranks]),
                offsets=self.offsets,indices=self.csr_indices)

    @classmethod
    def load(cls,path,**limits):
        max_in=_integer(limits.get("max_input_cells",1_000_000),1,2**31-1,"input cap")
        max_out=_integer(limits.get("max_output_cells",1_000_000),1,2**31-1,"output cap")
        max_edges=_integer(limits.get("max_edges",7_000_000),1,2**31-1,"edge cap")
        _integer(limits.get("max_padded_samples",14_000_000),1,2**31-1,"padded sample cap")
        keys=("schema","layout","configuration","relation",
              "inputLevel","outputLevel","inputRanks","outputRanks","offsets","indices")
        specs={
            "schema":{"shape":(),"kinds":"U","max_itemsize":4096,"max_bytes":4096},
            "layout":{"shape":(),"kinds":"U","max_itemsize":4096,"max_bytes":4096},
            "configuration":{"shape":(),"kinds":"U","max_itemsize":4096,"max_bytes":4096},
            "relation":{"shape":(),"kinds":"U","max_itemsize":4096,"max_bytes":4096},
            "inputLevel":{"shape":(),"kinds":"iu","itemsize":(1,2,4,8),"max_bytes":4096},
            "outputLevel":{"shape":(),"kinds":"iu","itemsize":(1,2,4,8),"max_bytes":4096},
            "inputRanks":{"ndim":1,"shape_check":lambda s:1<=s[0]<=max_in,"kinds":"U","max_itemsize":256,"max_bytes":max_in*256+65_536},
            "outputRanks":{"ndim":1,"shape_check":lambda s:1<=s[0]<=max_out,"kinds":"U","max_itemsize":256,"max_bytes":max_out*256+65_536},
            "offsets":{"ndim":1,"shape_check":lambda s:2<=s[0]<=max_out+1,"kinds":"iu","itemsize":(1,2,4,8),"max_bytes":(max_out+1)*8+65_536},
            "indices":{"ndim":1,"shape_check":lambda s:1<=s[0]<=max_edges,"kinds":"iu","itemsize":(1,2,4,8),"max_bytes":max_edges*8+65_536},
        }
        data=read_safe_npz(path,expected_members={k+".npy" for k in keys},array_specs=specs)
        document={k:data[k].tolist() for k in keys}
        return cls.from_document(document,**limits)
