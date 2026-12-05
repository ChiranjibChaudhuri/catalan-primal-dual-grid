"""Generate/check portable fixtures against the pinned, unmodified consumer source.

Generate with a Python that has PyTorch; check with the tinygrad environment.
The private snapshot stays in target/research and is never copied into this file.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
COMMIT = "7b39b8c2131088859f466b3ca9a9cfcbdd6653f2"
SNAPSHOT = ROOT / "target/research/dggs-embedding-7b39b8c"


def geometry_document():
    centers = [0, 1, 2, 3]
    rings = [[4, 5, 6, 7, 8], [4, 9, 10, 11, 12, 13],
             [4, 6, 10, 12, 14, 15, 16, 17], [4, 18]]
    rng = np.random.default_rng(736)
    incidence = np.zeros((4, 19), dtype=np.float64)
    for i, ring in enumerate(rings):
        incidence[i, [centers[i]] + ring] = rng.uniform(.04, .13, len(ring) + 1)
    def document(matrix, relation):
        offsets, indices, areas = [0], [], []
        for row in matrix:
            # Deliberately not cyclic or center-first: the ordered adapter must
            # permute areas with their inputs rather than infer a ring from IDs.
            columns = np.flatnonzero(row)[::-1]
            indices.extend(columns.tolist()); areas.extend(row[columns].tolist())
            offsets.append(len(indices))
        return dict(schema="catalan-geometric-hierarchy-v1", layout="csr-input-rows-v1",
                    configuration="e" * 64, relation=relation,
                    inputLevel=1 if relation == "children" else 0,
                    outputLevel=0 if relation == "children" else 1,
                    inputRanks=[str(i) for i in range(matrix.shape[1])],
                    outputRanks=[str(i) for i in range(matrix.shape[0])],
                    offsets=offsets, indices=indices, overlapAreas=areas,
                    inputAreas=matrix.sum(0).tolist(), outputAreas=matrix.sum(1).tolist(),
                    areaUnits="steradians", relativeOverlapThreshold=2048*np.finfo(float).eps,
                    relativeClosureTolerance=2e-9)
    parent_centers = [i if i < 4 else None for i in range(19)]
    parent_rings = [[int(j) for j in np.flatnonzero(incidence[:, i])[::-1]
                     if j != parent_centers[i]] for i in range(19)]
    return document(incidence, "children"), centers, rings, document(incidence.T, "parents"), parent_centers, parent_rings


def verified_source():
    manifest = json.loads((SNAPSHOT / "snapshot-manifest.json").read_text())
    if manifest["commit"] != COMMIT: raise ValueError("wrong reference commit")
    for item in manifest["files"]:
        data = (SNAPSHOT / item["path"]).read_bytes()
        blob = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        if hashlib.sha256(data).hexdigest() != item["sha256"] or blob != item["github_blob_sha1"]:
            raise ValueError(f"unverified reference file: {item['path']}")
    return manifest


def parent_reference():
    """Execute the actual ordered-parent branch extracted from forward's AST.

    The partial pinned snapshot omits attention_benchmark.py. AST extraction
    avoids stubbing or replacing that unrelated attention dependency.
    """
    import torch
    tree = ast.parse((SNAPSHOT / "dggs_jepa/pilot_model.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "OrderedPilotModel")
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    branch = next(n for n in forward.body if isinstance(n, ast.If) and
                  isinstance(n.test, ast.Call) and n.test.func.id == "hasattr" and
                  isinstance(n.test.args[1], ast.Constant) and n.test.args[1].value == "parent_slots")
    norm = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "row_normalize")
    function = ast.parse("def ordered_parent(self, incidence, parents):\n    pass\n").body[0]
    function.body = [branch, ast.Return(value=ast.Name(id="down", ctx=ast.Load()))]
    module = ast.fix_missing_locations(ast.Module(body=[norm, function], type_ignores=[]))
    namespace = {"torch": torch}
    exec(compile(module, str(SNAPSHOT / "dggs_jepa/pilot_model.py"), "exec"), namespace)
    return namespace["ordered_parent"], namespace["row_normalize"]


def generate():
    import torch
    from types import SimpleNamespace
    manifest = verified_source()
    sys.path.insert(0, str(SNAPSHOT))
    from dggs_jepa.ordered_filter import DihedralNeighborFilter, OrderedChildFilter
    from dggs_jepa.graph_ops import ordered_land_messages
    from dggs_jepa.aggregation import mix_parent_prefixes
    downward, row_normalize = parent_reference()
    rng = np.random.default_rng(20261030)
    child, centers, rings, parent, pcenters, prings = geometry_document()
    graph = dict(schema="catalan-hex-stencil-v1", layout="center-plus-native-neighbor-slots-v1",
                 configuration="e"*64, level=1, inputRanks=[str(i) for i in range(8)],
                 outputRanks=["0", "1"], indices=[[0,1,2,3,4,5,0], [1,0,3,4,5,6,7]], degrees=[5,6])
    result = {"child_document":np.array(json.dumps(child)), "parent_document":np.array(json.dumps(parent)),
              "central_inputs":np.array(centers), "cyclic_inputs":np.array(json.dumps(rings)),
              "parent_centers":np.array(json.dumps(pcenters)), "parent_rings":np.array(json.dumps(prings)),
              "graph_document":np.array(json.dumps(graph))}
    neighbor = DihedralNeighborFilter(3)
    child_filter = OrderedChildFilter(3, 2)
    nw = rng.normal(0, .3, (2,3,3)).astype("float32")
    cw = rng.normal(0, .3, (3,2)).astype("float32")
    cb = np.array([.13, -.21],dtype="float32")
    sw = rng.normal(0, .3, (9,2)).astype("float32")
    sb = np.array([.17, -.09],dtype="float32")
    pw = rng.normal(0, .3, (4,3,2)).astype("float32")
    with torch.no_grad():
        neighbor.filter.weight.copy_(torch.tensor(np.concatenate(nw,axis=0).T))
        child_filter.center.weight.copy_(torch.tensor(cw.T)); child_filter.center.bias.copy_(torch.tensor(cb))
        child_filter.side.weight.copy_(torch.tensor(sw.T)); child_filter.side.bias.copy_(torch.tensor(sb))
    projections = [torch.nn.Linear(3,2,bias=False) for _ in range(4)]
    for k,projection in enumerate(projections): projection.weight.data.copy_(torch.tensor(pw[k].T))
    result.update(neighbor_weight=nw, center_weight=cw, center_bias=cb, side_weight=sw, side_bias=sb, parent_weight=pw)
    incidence = torch.zeros(4,19)
    for i,(a,b) in enumerate(zip(child["offsets"],child["offsets"][1:])):
        incidence[i,child["indices"][a:b]]=torch.tensor(child["overlapAreas"][a:b])
    pslots = torch.full((19,4),-1,dtype=torch.long)
    for i,(center,ring) in enumerate(zip(pcenters,prings)):
        row = ([] if center is None else [center])+ring
        pslots[i,:len(row)] = torch.tensor(row)
    proxy = SimpleNamespace(parent_slots=pslots,parent_filters=projections)
    for mode in ("visible", "hidden_nan", "all_hidden", "slot_hidden"):
        for op,ninputs,noutputs,cout in [("neighbor",8,2,3),("child",19,4,2),("parent",4,19,2),("prefix",4,19,3)]:
            key = op+"_"+mode
            x = rng.normal(size=(2,ninputs,3)).astype("float32")
            mask = np.ones((2,ninputs),dtype=bool)
            if mode == "hidden_nan": mask[0,::3]=False; mask[1,1::2]=False
            if mode == "all_hidden": mask[:]=False
            x[~mask]=np.nan
            tx = torch.tensor(x,requires_grad=True)
            up = rng.normal(size=(2,noutputs,cout)).astype("float32")
            maxslots={"neighbor":6,"child":9,"parent":4,"prefix":4}[op]
            slot_mask=rng.random((2,noutputs,maxslots))>.35 if mode=="slot_hidden" else np.ones((2,noutputs,maxslots),dtype=bool)
            if mode=="slot_hidden": slot_mask[:,0,:]=False
            params = []
            if op == "neighbor":
                values=[]
                for i,(row,degree) in enumerate(zip(graph["indices"],graph["degrees"])):
                    slots=torch.tensor(row[1:degree+1])
                    values.append(neighbor(tx[:,slots],torch.tensor(mask[:,slots]&slot_mask[:,i,:degree])))
                y=torch.stack(values,dim=1)
                params=[neighbor.filter.weight]
            elif op == "child":
                values=[]
                for i,(center,ring) in enumerate(zip(centers,rings)):
                    slots=torch.tensor([[center]+ring])
                    overlap=incidence[i,slots]
                    batch=[]
                    for k in range(2):
                        valid=torch.tensor(mask[k])[slots]&torch.tensor(slot_mask[k,i,:len(ring)+1])[None,:]
                        messages=ordered_land_messages(tx[k],slots,overlap,valid)
                        batch.append(child_filter(messages[:,0],messages[:,1:],torch.ones_like(overlap[:,1:]),valid[:,1:])[0])
                    values.append(torch.stack(batch))
                y=torch.stack(values,dim=1)
                params=[child_filter.center.weight,child_filter.center.bias,child_filter.side.weight,child_filter.side.bias]
            else:
                # Visibility extension: remove hidden parent rows from the fixed
                # incidence before running the original parent branch/prefix.
                safe=torch.where(torch.tensor(mask)[:,:,None],tx,0)
                values=[]
                for k in range(2):
                    available=incidence*torch.tensor(mask[k])[:,None]
                    # Per-edge visibility extends the original source by
                    # selecting fixed incidences before its normalization.
                    for i,(center,ring) in enumerate(zip(pcenters,prings)):
                        row=([] if center is None else [center])+ring
                        available[row,i]*=torch.tensor(slot_mask[k,i,:len(row)])
                    values.append(downward(proxy,available,safe[k]) if op=="parent" else row_normalize(available.T)@safe[k])
                    if op=="prefix" and mode=="visible":
                        for i in range(19):
                            keep=incidence[:,i]>0
                            np.testing.assert_allclose(values[-1][i].detach().numpy(),
                                mix_parent_prefixes(x[k,keep],incidence[keep,i].numpy()),atol=2e-7,rtol=2e-7)
                y=torch.stack(values)
                params=[p.weight for p in projections] if op=="parent" else []
            grads=torch.autograd.grad((y*torch.tensor(up)).sum(),[tx]+params)
            result.update({key+"_x":x,key+"_visibility":mask,key+"_slot_mask":slot_mask,key+"_up":up,key+"_y":y.detach().numpy(),key+"_dx":grads[0].numpy()})
            if op=="neighbor": result[key+"_dw"]=np.stack(np.split(grads[1].numpy().T,2,axis=0))
            if op=="child":
                for name,g in zip(("center_weight","center_bias","side_weight","side_bias"),grads[1:]):
                    result[key+"_d"+name]=g.numpy().T if g.ndim==2 else g.numpy()
            if op=="parent": result[key+"_dw"]=np.stack([g.numpy().T for g in grads[1:]])
    np.savez_compressed(HERE/"model-reference.npz",**result)
    provenance=dict(repository=manifest["repository"],commit=COMMIT,verified_git_blobs=len(manifest["files"]),
                    sources=manifest["files"],torch_version=torch.__version__,seed=20261030,
                    fixture_sha256=hashlib.sha256((HERE/"model-reference.npz").read_bytes()).hexdigest(),
                    downward_execution="actual OrderedPilotModel.forward parent branch extracted by AST",
                    prefix_execution="actual row_normalize(incidence.T) @ coarse, independently checked with mix_parent_prefixes",
                    extensions=["batch dimension", "actual variable degree per row", "optional parent visibility", "per-edge slot visibility before normalization"])
    (HERE/"source-reference.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print("Saved pinned PyTorch forward/input/parameter-gradient fixtures")


def check(device):
    sys.path.insert(0,str(ROOT/"gpu/tests"))
    import test_model_ops
    test_model_ops.DEVICE=device
    errors=test_model_ops.fixture_checks()
    report=dict(source_commit=COMMIT,device=device,dtype="float32",atol=3e-5,rtol=3e-5,
                learned_parameter_contract="neighbor two tied matrices; child shared center/three-tap matrices and biases; parent shared slot projections; prefix none",
                cases=errors,performance="correctness only; no timing claims")
    (HERE/"parity-results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["generate","check"])
    parser.add_argument("--device",default="CPU")
    args=parser.parse_args()
    generate() if args.stage=="generate" else check(args.device)
