"""Train one native hex layer, then build and validate a GPU inference runner."""
import argparse
import json
from pathlib import Path

import numpy as np
from tinygrad import Device, Tensor
from tinygrad.helpers import Context
from tinygrad.nn.optim import SGD
from catalan_dggs_gpu import Stencil, HexConv, autotune
from catalan_dggs_gpu.reference import reference_forward


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--device",default="CUDA")
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    stencil = Stencil.from_native(args.native,3,grid_args=["--family","hex","--base","paper","--refinements","0","--hex-geometry","intrinsic"])
    host = np.random.default_rng(73).normal(size=(2,stencil.input_count,8)).astype(np.float32)
    layer = HexConv(stencil,8,4,mode="isotropic",device=args.device)
    x = Tensor(host,device=args.device).realize()
    optimizer = SGD(layer.parameters(),lr=0.03)
    losses = []
    with Context(TRAINING=1):
        for _ in range(4):
            optimizer.zero_grad()
            loss = layer(x).square().mean()
            losses.append(float(loss.item()))
            loss.backward()
            optimizer.step()
        losses.append(float(layer(x).square().mean().item()))
    assert losses[-1] < losses[0]
    # Create inference replay after training; keep these parameter objects fixed.
    runner = autotune(layer,x,iterations=5)
    actual = runner(x).numpy()
    expected = reference_forward(stencil,host,layer.weight.numpy(),layer.bias.numpy(),mode="isotropic")
    np.testing.assert_allclose(actual,expected,atol=2e-4,rtol=2e-4)
    Device[x.device].synchronize()
    report = {"device":x.device,"cells":stencil.output_count,"pentagons":int(np.count_nonzero(stencil.degrees==5)),
              "losses":losses,"selected_strategy":runner.strategy,"median_ms":runner.tuning["median_ms"],
              "maximum_absolute_error":float(np.max(np.abs(actual-expected))),"all_passed":True}
    text = json.dumps(report,indent=2)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text,encoding="utf-8")
    print(text,end="")


if __name__ == "__main__":
    main()
