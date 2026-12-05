# Heterogeneous hierarchy and multiscale GPU operators

These optional tinygrad operators extend the same-level convolution described
in [GPU_HEX_CONVOLUTION.md](GPU_HEX_CONVOLUTION.md). The native Rust grid,
configuration identity, geometry and zone IDs retain their existing contracts.
This is feature work for the 0.6 stage; the frozen 0.5 release archive remains
unchanged. Dependencies stay pinned to tinygrad 0.14.0 and NumPy 2.2.6.

## Exact native hierarchy export

```text
mbd --family hex --aperture 3 hierarchy-stencil 4 --relation children -o restrict.json
mbd --family hex --aperture 3 hierarchy-stencil 5 --relation parents -o prolong.json
```

The positional level is the **output** level. A children row reads the next
finer level; a parents row reads the preceding coarse level. `--zones FILE`
selects output IDs and automatically includes their entire related input
union. The Rust API is `NativeGrid::hierarchy_stencil(level, relation, outputs)`
with `HierarchyRelation::Children` or `Parents`.

JSON uses `catalan-hierarchy-stencil-v1` / `csr-input-rows-v1`, exact decimal
u128 `inputRanks`/`outputRanks`, input/output levels, relation, configuration,
CSR `offsets`, and compact integer `indices`. Rows and rank domains use sorted
native ranks. No primary-parent reduction is applied: aperture 3/4 preserve
multiple incident parents and shared children. The implemented aperture 7/13
hierarchies use one parent. Grouped powers compose the native relationships
with deduplication. Triangular hierarchy export is also supported.

The logical relationships do not assert geometric polygon containment or
equal-area cells. Bounds reject zero-level parents, children beyond the
index domain, empty or duplicate selections, wrong levels/families, oversized
input/output domains and excessive edges. Existing intermediate native
hierarchy query limits also apply. A small high-level patch does not require
allocating a refined mesh or evaluating metrics.

`SparseTopology` validates JSON/NPZ on the host without importing tinygrad.
Factories are `from_document`, `from_json`, `from_native`, and `load`; `save`
writes pickle-free NPZ. The CSR is canonical interchange. GPU tables pad to
the observed maximum row degree; the reverse table pads to its independently
observed maximum fan-in. No constant seven-child assumption is made.
Before padded allocation, both products must fit `max_padded_samples`
(default 14,000,000). Input/output caps default to 1,000,000 each; edges to
7,000,000; local/flattened indices fit signed int32. These are table bounds,
not a process-wide memory/VRAM limit or a streaming JSON decoder.

## Cross-level convolution and pooling

For actual related-input row A_i and d_i=|A_i|:

```text
mean(X)_i = sum(j in A_i) X_j / d_i
sum(X)_i  = sum(j in A_i) X_j
max(X)_i  = channelwise max(j in A_i) X_j
CrossLevelConv(X)_i = aggregate(X)_i W + bias
```

`TopologyReduce` supports mean/sum/max; `CrossLevelConv` supports mean/sum.
Parents produces coarse-to-fine prolongation; children produces fine-to-coarse
restriction. Mean transfer preserves constant fields even with heterogeneous
degrees. The two means are generally neither inverses nor Euclidean adjoints.
They are not area-conservative resampling. Each operator's derivative is its
own exact discrete transpose (subject to floating point). Max ties share the
gradient equally among maximizing related inputs.

```python
from catalan_dggs_gpu import SparseTopology, TopologyReduce, CrossLevelConv
from tinygrad import Tensor

native = "target/debug/mbd.exe"
children = SparseTopology.from_native(native, 3, relation="children")
parents = SparseTopology.from_native(native, 4, relation="parents")
fine = Tensor.randn(2, children.input_count, 16, device="CUDA")
coarse = TopologyReduce(children, 16)(fine)
fine_lowpass = TopologyReduce(parents, 16)(coarse)
learned_restriction = CrossLevelConv(children, 16, 32)
features = learned_restriction(fine)
```

Feature rows must match each topology's input ranks, and output rows follow
its output ranks. For patches, connect operators only after checking that the
output domain of one matches the complete input domain of the next. A cropped
output domain does not acquire additional halos implicitly.

## Same-level graph operators

`HexGraphOperator(stencil, channels, operation=..., tau=0.5)` supports actual
neighbor mean/sum/max, `laplacian`, and `diffusion`. With P the degree-normalized
neighbor average:

```text
L X = P X - X
D_tau X = (1-tau) X + tau P X,  0 <= tau <= 1
```

L annihilates constants. D is a convex graph averaging step and preserves
constants and global feature extrema bounds for finite inputs. On a complete
undirected graph its stationary weighting is graph degree, not spherical
cell area. This L is a normalized graph Laplacian with the diffusion sign;
it does not claim a metric Laplace-Beltrami discretization. A single step
supports patches with a complete native one-hop halo.

## Multihop polynomial convolution

`PolynomialHexConv(stencil, in_channels, out_channels, order=2)` implements

```text
H_0 = X; H_(k+1) = P H_k
Y = sum(k=0..order) H_k W_k + bias
```

The order is an integer from zero through eight. P recurrence runs in FP32;
per-power features round to the model precision before GEMM. Packed inference
stacks the power features for a single GEMM; split inference uses a GEMM per
power. `autotune` measures those alternatives. Explicit intermediate buffers
prevent recursive gather expansion. Its receptive field is `order` graph
hops. Input and output domains must be identical and closed; ordinary cropped
patches fail rather than silently losing the multihop halo. No dense graph
matrix, eigendecomposition, exact heat-semigroup or global rotation/gauge
equivariance is implied by this polynomial graph filter.

## Coarse/detail residual reconstruction

```python
from catalan_dggs_gpu import HierarchyResidual
transform = HierarchyResidual(children, parents, 16)
low, detail = transform.analysis(fine)  # FP32 only
restored = transform.reconstruct(low, detail)
```

If R is mean restriction and P mean prolongation:

```text
low = R X
detail = X - P low
reconstruct(low, detail) = P low + detail
```

The class checks configuration, adjacent levels, ordered rank domains and
reciprocal bipartite edge sets before uploading operators. Reconstruction is
an algebraic identity up to floating point regardless of overlapping children.
It stores a **full fine-resolution residual** in addition to the coarse band;
it is redundant, not a critically sampled or orthogonal Haar wavelet transform.
Discarding detail produces a lossy low-pass reconstruction.

## Precision, training and inference

All feature operators accept [batch,input_cells,channels]. Reductions and
outputs are FP32; input/model precision is FP32 or FP16. CrossLevelConv and
PolynomialHexConv expose ordinary tinygrad weights/bias via `parameters()`.
FP16 features/products can round even though accumulation is FP32; tests and
evidence use appropriate numerical tolerances. Finite active inputs/model
parameters are assumed. Padding selects zero or minus infinity before the
appropriate reduction; unused nonfinite inputs do not leak into results and
unused input gradients are exactly zero.

First-order gather differentiation uses bounded reverse-reference reduction,
with a contiguous upstream source boundary as required by pinned tinygrad's
index lowering. Higher derivatives are not certified. **Construct derivatives
before materializing a GEMM forward result**: tinygrad 0.14 may prune realized
intermediate computation. For training, compute a fresh loss then backward
inside `Context(TRAINING=1)`, as the tested SGD examples do. A forward value
already obtained via `.numpy()`/`.item()` is for reporting; recompute the
forward for subsequent differentiation.

`compiled()` on TopologyReduce, CrossLevelConv, HexGraphOperator and
PolynomialHexConv uses the existing fixed-shape inference runner. It validates
shape/dtype/device and parameter-object identity on replay. In-place weight
updates are tested; replacing parameter objects requires a new runner.
HierarchyResidual is a composition of differentiable analysis/reconstruction
operations; no separate compiled transform API is provided.

## Related local work and evidence

The [sibling implementation inventory](SIBLING_DEEP_LEARNING_IDEAS.md) records
what was adapted and what needs its own geometry/validation work. No sibling
runtime or PyTorch dependency is introduced.

Reproduce with `python -m unittest discover -s gpu/tests` in the optional GPU
environment and `cargo test --all-features`. For timing:

```text
python -m catalan_dggs_gpu.operator_benchmark --native target/debug/mbd.exe --kind restriction --level 4 --channels 16 --output result.json
```

Benchmarks synchronize actual CUDA execution after warmup. They retain and
validate each **actual timed runner**, on all output rows and changed inputs,
against independent host FP64 loops. Timings include host dispatch and device
synchronization and exclude topology, upload, compilation and oracle work.
Degree ranges and both padding ratios are recorded. Results belong to their
recorded workload, compiler and hardware; they imply no universal speedup.
