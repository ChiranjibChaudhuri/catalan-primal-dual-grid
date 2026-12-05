"""Small snapshot-backed handoff; no training pipeline or external data required."""
import argparse
import json
import numpy as np
from tinygrad import Tensor
from catalan_dggs_gpu import (ProviderPatch, FeatureGather, OrderedChildConv,
    OrderedParentConv, DihedralNeighborConv, ParentPrefixMixture)
from catalan_dggs_gpu.provider import snapshot_identity


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe',required=True)
    parser.add_argument('--snapshot',required=True)
    parser.add_argument('--level',type=int,default=1)
    parser.add_argument('--device',default='CUDA')
    parser.add_argument('--parent-capacity',type=int,default=4)
    args=parser.parse_args()
    with open(args.snapshot,encoding='utf-8-sig') as source:snapshot=json.load(source)
    config,tag,_,_=snapshot_identity(snapshot)
    core=[f'mbd1.{config}.{tag}.{args.level}.{rank}' for rank in (0,12)]
    patch=ProviderPatch.from_native(args.exe,snapshot,args.level,zones=core)
    channels=4
    select_child=FeatureGather(patch.select_children,channels,device=args.device)
    select_neighbor=FeatureGather(patch.select_neighbors,channels,device=args.device)
    up=OrderedChildConv(patch.children,channels,device=args.device)
    down=OrderedParentConv(patch.parents,channels,max_slots=args.parent_capacity,device=args.device)
    neighbor=DihedralNeighborConv(patch.neighbors,channels,device=args.device)
    prefix=ParentPrefixMixture(patch.parents,channels,device=args.device)
    # Replace this demonstration data with features in exactly fine_input_ids order.
    values=np.random.default_rng(17).normal(size=(1,len(patch.fine_input_ids),channels)).astype(np.float32)
    x=Tensor(values,device=args.device)
    coarse=up(select_child(x))
    y=down(coarse)+prefix(coarse)+neighbor(select_neighbor(x))
    dx=y.sum().gradient(x)[0]
    print(json.dumps(dict(configuration=patch.configuration,coreCells=len(core),
        fineInputs=len(patch.fine_input_ids),fineHalo=len(patch.fine_halo_ids),
        coarseCells=len(patch.coarse_ids),outputShape=y.shape,
        finiteOutputs=bool(np.isfinite(y.numpy()).all()),finiteInputGradients=bool(np.isfinite(dx.numpy()).all()))))


if __name__=='__main__':main()
