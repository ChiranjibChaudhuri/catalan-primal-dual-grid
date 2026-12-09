# Tinygrad GPU convolution for Catalan DGGS

The execution backend is **tinygrad**. Required Python dependencies are
tinygrad and NumPy; PyTorch is only an optional interoperability extra and
a benchmark/reference implementation. It is not needed for ordinary GPU
operators, autograd or inference replay.

Native CLI exports now use the [single-level Catalan primal/dual default](https://github.com/ChiranjibChaudhuri/catalan-primal-dual-grid/blob/main/docs/PRIMAL_DUAL_DEFAULT.md).
Snapshot-backed caches retain their exact policy. Explicit historical grid
arguments remain available for reproducing old experiments.

For the current embedding integration use the
[provider handoff guide](https://github.com/ChiranjibChaudhuri/catalan-primal-dual-grid/blob/main/docs/EMBEDDING_PROVIDER.md) and
[`examples/provider_patch.py`](examples/provider_patch.py). It assembles complete
fine/coarse dependency domains and exposes precision-preserving `FeatureGather`.
[Finite-volume operators](https://github.com/ChiranjibChaudhuri/catalan-primal-dual-grid/blob/main/docs/FINITE_VOLUME.md) add geometry-derived gradient,
divergence, Laplacian and bounded diffusion with FP32/FP64 sparse adjoints.

Optional version-0.5 package for scalar features on this grid's actual
hexagon/pentagon adjacency. It supports FP32/FP16 channel mixing, depthwise
operators, ordinary tinygrad autograd and fixed-shape inference replay.
The Rust core exports integer topology and retains its existing geometry/IDs.

The package also includes exact heterogeneous hierarchy
topology, cross-level convolution, mean/sum/max pooling, graph Laplacian and
diffusion, multihop polynomial convolution, and redundant coarse/detail
reconstruction. See [the hierarchy/operator guide](https://github.com/ChiranjibChaudhuri/catalan-primal-dual-grid/blob/main/docs/GPU_HIERARCHY_OPERATORS.md)
and [sibling deep-learning ideas](https://github.com/ChiranjibChaudhuri/catalan-primal-dual-grid/blob/main/docs/SIBLING_DEEP_LEARNING_IDEAS.md).

The package also provides [geometric hierarchy transfer](https://github.com/ChiranjibChaudhuri/catalan-primal-dual-grid/blob/main/docs/GEOMETRIC_HIERARCHY.md):
fixed complete intersection-area weights, safe cell/per-variable visibility,
FP64 physical aggregation, and ordered child/parent kernels. The exact-erf
GELU neighbor/child filters and parameter-free entire-prefix mixture are
checked against the pinned embedding repository's actual PyTorch operations.
See [equivalence evidence](https://github.com/ChiranjibChaudhuri/catalan-primal-dual-grid/blob/main/experiments/model-equivalence-v0.7/NOTES.md)
for formulas, gradient errors, exceptional-topology extensions and limitations.

The package reads grid topology from the `mbd` command-line tool, so build or
install that first. From the package registries:

```text
pip install catalan-dggs-gpu      # extras: [torch], [privacy], [all]
cargo install catalan-dggs        # puts mbd on PATH (crates.io release pending;
                                  # until then build mbd from a clone as below)
```

Pass the path of `mbd` (for example `shutil.which("mbd")`) where the examples
below use `target/release/mbd.exe`.

Or from a clone of the repository, into an isolated environment:

```powershell
cargo build --locked --release --bin mbd
python -m venv target/tinygrad-venv
target/tinygrad-venv/Scripts/python -m pip install -e gpu
```

This pins tinygrad 0.14.0 and NumPy 2.2.6. CUDA is the default device; other
tinygrad devices can be selected explicitly where supported. This repository
tests actual CUDA, not a silent CPU substitute. No GPU driver is installed by
the package. See tinygrad's [runtime documentation](https://docs.tinygrad.org/runtime/).

```python
from catalan_dggs_gpu import Stencil, HexConv, HexDepthwiseConv, autotune
from tinygrad import Tensor

s = Stencil.from_native("target/release/mbd.exe", 4,
    grid_args=["--family", "hex", "--base", "paper", "--refinements", "0",
               "--hex-geometry", "intrinsic"])
s.save("stencil.npz")  # reusable host cache; no pickle, exact global rank strings
x = Tensor.randn(2, s.input_count, 32, device="CUDA")
conv = HexConv(s, 32, 64, mode="isotropic", dtype="float32", device="CUDA")
y = conv(x)            # [batch, output cells, output channels], FP32 output
loss = y.square().mean()
loss.backward()         # train with conv.parameters() and normal tinygrad optimizer
runner = autotune(conv, x.realize())  # compile/warm/time packed vs split
y = runner(x)           # fixed-shape inference; keep parameter objects fixed
```

`Stencil.from_json` loads native JSON. `Stencil.load` loads its NPZ cache.
For a patch, pass `zones=[...]` to `from_native`; the native builder returns
sorted output ranks and the complete one-hop input halo. Feature row i must
refer to `s.input_ranks[i]`; output row i refers to `s.output_ranks[i]`.
Supplying a complete halo makes patch outputs match whole-level outputs.
Stacking layers on cropped data needs the halo for each layer's receptive field.

Native export alone:

```text
mbd --family hex --hex-geometry intrinsic stencil 5 -o stencil.json
mbd --family hex --hex-geometry intrinsic stencil 20 --zones zones.json -o patch.json
```

For ordinary neural layers, **isotropic** is the coordinate-independent
default: `center @ W0 + neighbor_mean @ W1 + bias`. Mean normalization uses
five neighbors at pentagons and six at hexagons. `mode="directional"` uses
seven native local slots with zero-masked pentagon padding. Those slots are
not globally aligned compass directions, and directional mode is not claimed
rotation/gauge equivariant. These are local graph convolutions on the sphere,
not equal-area finite-volume integrals or bandlimited SO(3) convolutions.

`HexDepthwiseConv(s, channels, ...)` applies one scalar weight per channel
and center/neighbor slot, without channel-mixing GEMM. Both modes use FP32
accumulation/output. In FP16 isotropic channel mixing, the computed neighbor
mean is rounded to FP16 before GEMM. Padding selects zero instead of multiplying
by zero, preventing unused NaN values from entering the operator.

The packed strategy builds a bounded neighborhood matrix then runs one GEMM;
the split baseline sums separate slot GEMMs. Isotropic packing reduces the
neighborhood to just center and mean first. Stencil indices/masks stay on GPU
between calls, and TinyJit replays warmed inference. Autotuning selects measured
strategies for the exact shape/device; it makes no universal speed guarantee.
Feature gradients use bounded reverse adjacency gathers and FP32 reduction;
they do not rely on a generic scatter transpose. The pinned tinygrad derivative
hook is tested for first-order gradients on whole levels and patches.
Do not reuse an inference runner with changed shapes or replaced parameter
objects. Changing captured operator settings (such as convolution mode,
reduction, graph operation or diffusion tau) also requires a new runner;
replay rejects these changes. Training/backward uses the ordinary
differentiable forward path. A runner's output is owned by the replay: from
the second call on, every call returns the same output buffer and the next call
overwrites it, so copy a result you keep (`.numpy()` or `.clone().realize()`;
`.contiguous()` is not a copy) before calling the runner again.

Run the example and benchmark from the crate root:

```powershell
target/tinygrad-venv/Scripts/python gpu/examples/train_and_infer.py --native target/release/mbd.exe
target/tinygrad-venv/Scripts/python -m catalan_dggs_gpu.benchmark --native target/release/mbd.exe --level 6 --channels 32 --out-channels 32 --dtype float16 --output experiments/gpu-convolution-v0.5/example-benchmark.json
```

Benchmarks synchronize GPU work and time warmed JIT execution with uploaded
inputs. Topology, host transfers and compilation are reported separately;
NumPy oracle checks run outside timed regions. Measurements include Python
dispatch plus synchronization, not isolated CUDA event/kernel-only timings.
The [technical contract](https://github.com/ChiranjibChaudhuri/catalan-primal-dual-grid/blob/main/docs/GPU_HEX_CONVOLUTION.md),
[work ledger](https://github.com/ChiranjibChaudhuri/catalan-primal-dual-grid/blob/main/docs/PROGRESS_0_5.md) and
[verification record](https://github.com/ChiranjibChaudhuri/catalan-primal-dual-grid/blob/main/experiments/gpu-convolution-v0.5/README.md) document
mathematics, resource limits, executed tests and measured performance.

Additional shared edge messages, bounded differentiable point scatter, tangent
vector transport, and the optional Torch autograd adapter are described in
[optional operators](https://github.com/ChiranjibChaudhuri/catalan-primal-dual-grid/blob/main/docs/OPTIONAL_GPU_OPERATORS.md). Public imports are
lazy so loading a provider or transport cache does not initialize tinygrad,
Torch or CUDA.

### Extended Modules (`multigrid`, `amr`, `dec`, `optimal_transport`, `attention`, `codec`, `interop`, `privacy`, `torch_ops`)

- **`catalan_dggs_gpu.multigrid`** (host-only, NumPy): exact mass-adjoint
  `TransferPair` (`M_c R = (M_f P)^T`), `GalerkinCoarsener`, V-cycle
  `ConservativeMultigrid` (pure Poisson, `alpha=0`, requires a zero-mean
  right-hand side, raises `ValueError` otherwise, and returns zero-mean `u`;
  damped-Jacobi `omega` must stay below about 1.24 on hex4 hierarchies),
  area-orthogonal `ConservativeWavelet`, and
  2nd-order slope-limited `second_order_conservative_remap`.
- **`catalan_dggs_gpu.amr`** (host-only core + lazy `TorchAmrFiniteVolumeOperator`):
  validates `catalan-amr-finite-volume-v1` variable-valence CSR spherical AMR
  meshes (`AmrFiniteVolumeTopology`), builds exact 3D spherical overlap
  `AmrTransferPair` / `build_amr_multigrid`, and lazily exposes the PyTorch
  CUDA/CPU `TorchAmrFiniteVolumeOperator` (including conservative edge-tiered
  Local Time Stepping).
- **`catalan_dggs_gpu.dec`** (host-only `DecComplex` + lazy PyTorch CUDA
  `TorchDecOperator` & `TorchTopologicalNeuralOperator`): validates
  `catalan-dec-complex-v1` primal-dual simplicial/cellular cochain complexes
  ($d_1 d_0 = 0$, positive diagonal Hodge stars $\star_0, \star_1, \star_2$,
  skew-symmetric TRiSK weights), spherical Helmholtz-Hodge decomposition,
  differentiable $O(1)$-memory implicit-adjoint divergence-free projection,
  and the full differentiable nonlinear rotating TRiSK shallow-water solver
  (`trisk_step_rk4`, `trisk_diagnostics`, `williamson2_state`, and
  `to_sparse_level()`).
- **`catalan_dggs_gpu.optimal_transport`** (host-only NumPy + lazy PyTorch CUDA
  `TorchBeckmannW1` & `TorchBenamouBrenierW2`): isotropic spherical Beckmann $W_1$
  optimal transport (cell least-squares gradient constraint plus, by default,
  edge constraints $|\phi_j - \phi_i| \le d_{ij}$ on neighbouring cells, so point
  masses and sub-cell blobs stay at most the cell-graph transport cost;
  `edge_constraints=False` reproduces the earlier cell-only results exactly),
  dynamic Benamou-Brenier $W_2$ (FFT-based DCT-II $\times$
  batched `ConservativeMultigrid`), `spherical_wasserstein_barycenter`, and
  `otda_analysis` (every result, and the barycentre info, reports `converged`;
  a solve that stops at `max_iter` emits a `RuntimeWarning`) — accepting `FiniteVolumeTopology`, `AmrFiniteVolumeTopology`,
  `SparseFiniteVolumeLevel`, and `DecComplex` directly.
- **`catalan_dggs_gpu.attention`** (host-only `SphericalAttentionGeometry` &
  `ConservativeAmrTokenizer` + lazy PyTorch CUDA `TorchS2GaugeRoPEAttention` &
  `TorchAmrViTBlock`): spin-$k$ geodesic parallel-transport $S^2$-Gauge-RoPE
  spherical attention (including `SphericalAttentionGeometry.from_dec`) and
  wavelet-driven conservative multi-resolution AMR-ViT tokenization. The
  attention geometry is derived from `geom` and is not saved in
  `state_dict()`; geometry buffers in older checkpoints are ignored on load
  with a warning.
- **`catalan_dggs_gpu.codec`** (host-only, NumPy + stdlib `zlib`):
  `ConservationWaveletCodec` (including `from_amr_hierarchy`) implementing
  `CATWSHZ1` Zarr-V3-compatible progressive spherical wavelet shards with
  SHA-256 cell-ordering digests guaranteeing exact coarse-cell integral
  conservation and hard $L_\infty$ error bounds. `CATWSHZ1` (zlib blocks and
  a JSON manifest) is a separate format from the Rust codec's `CATWSHD1`;
  neither parser accepts the other's shards, so use the native bridge below
  to read or write `CATWSHD1`. The "lossless" mode (`abs_tol=None`) stores
  the coefficients exactly; reconstruction is accurate to rounding (about
  1e-16 to 1e-15 of max|u|), not bit-identical.
- **Bridge additions** (methods of `CatalanNativeBridge`, each available when
  the loaded library exports its symbols): `cover_polygon`, `trace_path`,
  `cover_cap` (polygon, path and metric-disk covering); `set_num_threads`,
  `num_threads` (bulk calls use several threads for large batches;
  `CATALAN_NUM_THREADS` sets the default); `wgs84_inverse`, `wgs84_direct`
  (ellipsoidal geodesics); `dec_complex_document`, `amr_mesh_document`,
  `swath_cover_document` (documents that load directly in `DecComplex` and
  `AmrFiniteVolumeTopology`); and `cached_geodetic_latlon_remapper` (rows in
  equal steps of geodetic latitude). `TorchConservativeMultigrid` follows the
  NumPy solver's pure-Poisson contract: with `alpha = 0` a right-hand side
  with non-zero area-weighted mean is rejected, and the solution has zero
  mean.
- **`catalan_dggs_gpu.interop`** (host-only, NumPy + stdlib `ctypes`):
  zero-subprocess `CatalanNativeBridge` (loading `crates/catalan-dggs-ffi`
  `cdylib`, including `SmoothCatalan` bulk lookup/centers/areas,
  `CachedLatLonRemapper`, `spacetime_decode_batch`, and native Rust
  `CATWSHD1` wavelet shard encode/decode), `ConservativeRemapOperator` for
  `catalan-cross-dggs-remap-v1` JSON documents, `xdggs`-compatible
  `CatalanGridInfo` (`slice-dice` and `smooth-catalan`), and injection-safe
  `DuckDBParquetSpacetimeHelper` for 128-bit `SpacetimeKey` range pruning.
- **`catalan_dggs_gpu.privacy`** (host-only, optional extra
  `pip install -e gpu[privacy]` requiring `scipy>=1.11`): spherical
  $\varepsilon$-Geo-Indistinguishability (`SphericalLaplaceVoronoi`,
  `SphericalExponentialGeoInd`, `OverlappingParentGeoInd`), exact all-pairs
  `audit_geo_indistinguishability`, and multi-aperture DP spatial histograms
  (`MultiApertureHistogramDP`).
- **`catalan_dggs_gpu.torch_ops`** (optional extra
  `pip install -e gpu[torch]` or `pip install -e gpu[all]`): native PyTorch
  CUDA/CPU sparse modules (`TorchHexConv`, `TorchGeometricReduce`,
  `TorchFiniteVolumeOperator`, `TorchGaugeVectorConv` for `spin=0..16`, and
  `TorchConservativeMultigrid`).
