# GPU hexagon/pentagon convolution with tinygrad, version 0.5

This optional Python package applies local scalar-feature convolution to the
native DGGS graph. The Rust geometry and identifiers remain unchanged.
Supported graphs include aperture 3/4/7/13 and valid grouped powers. Twelve
pentagons have degree five; other cells have degree six. No planar image
approximation, duplicated pentagon neighbor or dense adjacency matrix is used.

## Discrete operators and orientation

Let X have shape [B,Ni,Ci], O be selected output vertices, d_i be five or six,
and N(i) be actual same-level edge neighbors. Channel-mixing isotropic output is

```text
Y[b,i,:] = X[b,i,:] W[0,:,:]
           + (sum(j in N(i)) X[b,j,:] / d_i) W[1,:,:] + bias.
```

This is invariant to neighbor-list permutations. For constant feature vectors
x, every output is `x(W0+W1)+bias`, including pentagons. It is a degree-normalized
graph operator, not an area-weighted surface integral; measured area variation
does not disappear. This is not a bandlimited spherical or SO(3) convolution.

Directional output is `sum(k=0..d_i) X[b,index[i,k],:] W[k,:,:]+bias`, with
column zero the center. Columns 1..d_i follow native integer neighbor order;
pentagon padding is masked to zero. Those local slots are not a globally
continuous tangent frame, a compass bearing or polygon-edge index. Directional
weights depend on that frame choice and are not claimed rotation/gauge
equivariant. Isotropic is the coordinate-independent default. A gauge-aware
vector/steerable construction would require additional transport conventions.

`HexDepthwiseConv` replaces each channel-mixing matrix by a per-channel scalar
weight. It keeps channel count and uses no GEMM. All operators have an optional
FP32 bias and expose normal tinygrad parameter tensors through `parameters()`.

## Native stencils and patches

`NativeGrid::hex_stencil(level,outputs)` returns `HexStencil`: sorted global
input/output dense ranks, seven local indices per output, and degrees.
`outputs=None` uses a complete level; a selected patch adds every needed input
neighbor. Whole-level indices are direct dense ranks. Patch inputs are the
sorted union of centers and neighbors, remapped to compact local indices.
Topology construction evaluates no spherical metrics and needs no refined
mesh or globe allocation for a small high-level patch.

Native/CLI preflight requires both output and input counts within `max_zones`,
seven output slots per row within `max_visits`, and local/flattened stencil
indices fitting signed int32. Empty/duplicate/mixed-level/foreign-family
selections fail. `stencil LEVEL --zones FILE` uses the existing ID/configuration
parser; an invalid command cannot overwrite an output file.

The Python loader checks the schema/layout, configuration syntax, canonical
u128 decimal rank strings, uniqueness, center correspondence, degrees, local
bounds, active-neighbor uniqueness, reciprocal rows where available, and
bounded input fan-in. Partial stencils cannot certify unobserved geometry.
Global ranks are never converted through floating point. They remain host
integers/strings; GPU kernels use compact int32 indices. NPZ caches use
non-object arrays and `allow_pickle=False`, with validation reapplied on load.

Default Python caps are one million input/output cells and seven million
stencil samples, further restricted by int32 flattened positions. Parsing
JSON/NPZ and host tables needs memory for that input; caps are not a streaming
decoder or a process-wide memory/VRAM limit. GPU activation and parameter
allocation also depend on batch/channel sizes and the selected runtime.

Feature rows must follow `input_ranks`, and outputs follow `output_ranks`.
A complete one-hop input halo makes single-layer patch and whole-level outputs
agree. Multiple layers require the halo for their total receptive field;
feeding only a cropped first-layer output into another patch layer is not
automatically equivalent to global execution.

## Forward, backward and precision

Stencil tables upload once per layer and remain on device. Forward uses
indexed gather, explicit padding selection and reduction. Packed channel
mixing makes a B*No*K*Ci feature matrix then one GEMM, with K=2 for isotropic
and K=7 for directional. Isotropic reduces neighbors before packing. The split
strategy computes separate slot GEMMs and sums them, providing a useful
alternative when the smaller matrices schedule better. No B*No*K*Ci*Co
elementwise product is materialized. Tinygrad chooses GPU kernels/schedules.

Input/weight dtypes are FP32 or FP16. Reductions, GEMM accumulation, bias and
output use FP32. In FP16 isotropic channel mixing, neighbor means are rounded
to FP16 before GEMM. Depthwise multiplication/reduction uses FP32 after the
input/weight casts. Tests compare mixed-precision behavior with a higher
precision oracle within measured tolerances; bitwise equality is not promised.
The numerical operator contract assumes finite parameter values. Nonfinite
weights can propagate even through a zero padded feature; protecting unused
nonfinite input values does not mask invalid model parameters.

The gather has an explicit first-order derivative through pinned tinygrad's
`Tensor.call` hook. The host stencil builds at most seven incoming references
per input (center plus up to six neighboring outputs). Each reference stores
an active flattened output-slot position. If G is the gathered feature
gradient:

```text
dX[b,j,c] = sum(q in reverse[j]) G[b,flat_slot[q],c].
```

Backward therefore pulls a bounded list and reduces it in FP32, rather than
relying on a generic scatter/one-hot transpose. Padded slots are excluded;
unused input rows receive exact zeros. This is the discrete transpose of the
forward gather, verified against an independent scatter-add calculation on
whole levels and patches. First-order input/weight/bias gradients and normal
SGD are tested. Higher-order derivatives/performance are not certified.
The upstream gradient has an explicit contiguous buffer boundary before the
reverse gather. On pinned tinygrad 0.14, fusing this computed source into
indexing could otherwise retain a quadratic reduction despite bounded host
lists. A compiled-operation-budget regression exercises linear gather lowering.
The larger gradient diagnostic retains separate input/weight/bias GPU outputs;
concatenating unlike reductions can change the scheduler and distort timings.

## JIT and measured optimization

`compiled()` returns fixed-shape inference replay using TinyJit. The wrapper
checks shape, dtype, device and parameter-object identity on every call.
Keep parameter objects fixed; create inference runners after training or
replacing parameters. Training uses ordinary differentiable `layer(x)`;
backward is not implicitly placed inside the inference JIT.

`autotune(layer,example)` warms each candidate for at least three calls,
synchronizes, measures repeated execution, records median/min/max samples,
and returns the measured winner. Stencil creation, host transfers, compilation,
oracle evaluation and tuning itself are outside steady-state timing. Timings
include Python dispatch and device synchronization; they are not isolated
CUDA kernel/event timings or peak hardware throughput. Benchmark order,
workload, compiler settings and GPU conditions can affect the selected winner.
Use `BEAM` through the benchmark's explicit option to measure compiler search;
there is no promise that a particular schedule uses tensor cores.

The package pins tinygrad 0.14.0 because derivative/runtime APIs are evolving.
See the official [tensor operations](https://docs.tinygrad.org/tensor/ops/),
[runtime choices](https://docs.tinygrad.org/runtime/) and
[TinyJit guidance](https://docs.tinygrad.org/).

## Usage and evidence

Installation, example code and CLI invocations are in [gpu/README.md](../gpu/README.md).
`gpu/examples/train_and_infer.py` performs normal SGD then verifies a compiled
inference result against NumPy. `python -m catalan_dggs_gpu.benchmark` captures
device/version/shape/dtype, cold setup, warmed strategy timings and independent
oracle checks outside timing. Tests use an independent loop/scatter oracle;
the benchmark's vectorized NumPy oracle is separately checked against it.

Executed tests, numerical/performance evidence and reproducible packaging are
recorded in [the version-0.5 record](../experiments/gpu-convolution-v0.5/README.md)
and [work ledger](PROGRESS_0_5.md). Prior versioned archives and their results
remain frozen and refer to their own source revisions.
