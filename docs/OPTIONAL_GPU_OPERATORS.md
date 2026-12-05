# Optional sparse operators

These use the same validated native hexagon/pentagon support as the ordered
hierarchy operators. Their outputs and neural arithmetic are FP32. They do not
change the grid, configuration fingerprints or fixed geometric area weights.

`EdgeMessageMLP(stencil, in_channels, out_channels, hidden_channels=...,
edge_features=..., reduction="mean", device="CUDA")` evaluates a shared
two-layer MLP on each observed center/neighbor pair, with erf-form GELU between
the affine maps. Both endpoints and the optional edge slot must be visible.
Masks select hidden values out before arithmetic; an empty row returns zero.
The alternative reduction is `sum`. Static edge covariates have shape
`[outputs, 6, features]`, using the native cyclic slots and masked pentagon
padding. These scalar-feature messages have no frame-equivariance claim.
The pinned tinygrad runtime implements its erf with a polynomial approximation;
its floating-point outputs/derivatives are not bit-identical to PyTorch's erf.
Large shared-gradient sums also depend on accumulation order. The matched
benchmark records strict pointwise precision-gate failures and independent
FP64 diagnostics rather than advertising universal numerical equality.

`FixedCandidateAssignment(centers, candidate_ids, angular_radius=...,
device="CUDA")` accepts unit cell centers and a fixed bounded matrix of local
candidate indices (`-1` padding). `weights(points, visibility)` returns compact
chord-distance weights, normalized per point over the supplied candidates.
`scatter(points, features, visibility, reduction="mean")` returns a weighted
cell mean; `sum` conserves the sum of values from points with positive support.
Candidate discovery is separate. Supplied candidates do not certify global
coverage, and gradients do not pass through discrete candidate changes.
Normalized weights are differentiable where positive support remains; there
is no continuity claim where the final candidate leaves support.

[`GaugeVectorConv`](GAUGE_TRANSPORT.md) transports tangent two-component vectors
along shortest great-circle edges, then applies shared complex channel mixing.
Its contract is covariance under independent SO(2) tangent-frame changes.
Spatial or whole-vector-channel masks share both components. A nonlinear norm
gate is available; arbitrary component-wise activations would break that
contract. The native export and host cache carry a frame identity separate
from the geometry identity.

All sparse adjoints accumulate shared input contributions through bounded
reverse incidence. Public compiled runners require fixed signatures and
parameter objects; update parameter values in place. Construct a fresh ordinary
forward for training and build VJPs before realizing its output: tinygrad 0.14
can prune a realized graph.

## Existing PyTorch model integration

`catalan_dggs_gpu.torch_bridge.torch_apply` is an optional first-order autograd
adapter. Explicitly supplied live Torch parameters are rebound to the tinygrad
layer; Torch retains optimizer and checkpoint ownership. The adapter rebuilds
the tinygrad forward in backward before constructing VJPs, and uses Torch's
version-checked saved tensors. Higher-order derivatives are unsupported.

CPU tensors borrow live host storage and returned tensors own their copies.
CUDA tensors are copied device-to-device between PyTorch's primary context and
tinygrad's private context, with synchronization and caller-context restoration.
There is no CUDA host feature copy or patch to an installed runtime. Outputs use
the input Torch dtype; promoted reductions are numerically cast before copying.
These copies, recomputation and synchronization are real costs and belong in
consumer timing. A layer's binding names/order stay fixed, and borrowed CPU
parameter storage remains pinned by name. Temporary storage is local to each
call, including repeated first-order VJPs with a retained Torch graph.
Layer construction, forward and backward run on one dedicated runtime worker:
use `runtime_call(lambda: OrderedChildConv(...))` to construct bridge layers.
The consumer process must initialize/use tinygrad through that worker; a
separate main-thread tinygrad runtime has a conflicting thread-affine compiler
cache in version 0.14. Run the consumer in a fresh process and use spawn rather
than inheriting an initialized runtime through fork. The adapter does not patch
tinygrad's SQLite connection or global compilation settings.

The sibling `dggs-embedding` provider integrates these ordered kernels with its
existing variable encoder, attention, JEPA/SIGReg loss, optimizer and EMA. A
cropped residual path requests an extra geometric support closure, and coarse
attention operates over the explicitly exported coarse token domain. Local
coarse attention is not claimed equivalent to global coarse attention.

Current evidence is under `experiments/gpu-matched-v1`,
`experiments/gauge-transport-v1` and the sibling consumer integration report.
Precision gates, rejected measurements and scope limitations remain part of
those records.
