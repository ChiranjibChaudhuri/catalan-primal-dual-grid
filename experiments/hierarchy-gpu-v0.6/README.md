# Hierarchy and multiscale GPU stage verification

Source is in the feature/hierarchy-gpu-kernels development branch. The stage
adds native sparse hierarchy export and optional tinygrad operators without
changing geometry/IDs or frozen release archives. It is not a new tagged
release. [Operator theory/API](../../docs/GPU_HIERARCHY_OPERATORS.md),
[sibling ideas](../../docs/SIBLING_DEEP_LEARNING_IDEAS.md),
[implementation ledger](../../docs/PROGRESS_0_6.md).

## Executed validation

- 160 routine all-feature Rust tests plus one doctest passed. The separate
  larger release stress test was run explicitly and also passed.
- Native tests exhaust small-level exact rows, reciprocity, patches and
  boundaries for triangle, apertures 3/4/7/13 and their squares. High-level
  integer-only patches include aperture-4 global ranks above 2^53.
- 44 Python host/CUDA test methods passed. Subcases cover heterogeneous forward
  and reverse degrees, both precision/direction choices, independent FP64
  loop/scatter derivatives, max ties, unused nonfinite inputs, exact zero
  unused gradients, patch/global correspondence, parameter/input mutations,
  fixed-shape JIT, polynomial packed/split recurrence, SGD and reconstructible
  residuals. A compiled-operation budget checks a larger hierarchy adjoint.
- cargo fmt --check and strict all-target/all-feature Clippy passed.
- Independent whole-branch review found no Critical/Important issue. Additional
  order-8 FP32/FP16 polynomial/replay probes and high-level native sparse ranks
  above 2^64 passed. One nonblocking adapter limitation remains: permuted
  legacy Stencil rank domains must be canonicalized to the new sorted order;
  native exports already supply sorted domains.
- Nine warmed CUDA inference cases below validated **all output rows** of
  each actual timed candidate, with both original and changed inputs.
- Two larger explicit-JIT gradient diagnostics checked all DX/DW/DB entries
  against independent FP64 scatter/recurrence calculations. See
  [gradient-checks.json](gradient-checks.json) for timings and errors.

Logs are in ../../docs/validation/native_0_6_*.txt. CUDA was explicitly selected
on NVIDIA RTX A2000 8GB Laptop GPU, driver 573.57, Windows 11, Python 3.13.5,
tinygrad 0.14.0 and NumPy 2.2.6. Raw records include platform, renderer, config,
seed, shape and source SHA-256 values. No CPU fallback or another GPU/backend
is certified by these runs.

## Inference measurements

Each matrix case uses batch one, BEAM=0, five warmups and 30 synchronized
host-wall repetitions after topology construction, transfers and compilation.
The selected strategy is based on measured median. Raw files preserve every
sample and both polynomial strategy results. No baseline speedup claim.

| Operation | Aperture | Input / output cells | Channels in/out | Precision | Selected median ms |
| --- | --- | --- | --- | --- | ---: |
| Restriction convolution | 3 | 21,872 / 7,292 | 32 / 32 | FP32 | 0.20170 |
| Prolongation convolution | 3 | 7,292 / 21,872 | 32 / 32 | FP16 | 0.19340 |
| Child max pooling | 4 | 30,722 / 7,682 | 16 / 16 | FP32 | 0.19935 |
| Graph Laplacian | 3 | 21,872 / 21,872 | 32 / 32 | FP32 | 0.47225 |
| Graph diffusion, initial run | 7 | 72,032 / 72,032 | 16 / 16 | FP16 | 10.54315 |
| Polynomial, order 3, packed | 3 | 7,292 / 7,292 | 16 / 16 | FP16 | 0.93700 |
| Restriction convolution | 9 | 21,872 / 2,432 | 16 / 16 | FP32 | 0.34005 |
| Prolongation convolution | 49 | 1,472 / 72,032 | 16 / 16 | FP32 | 2.09720 |
| Polynomial, order 2, split | 4 | 7,682 / 7,682 | 16 / 16 | FP32 | 0.80445 |

The aperture-9 restriction rows have degree 26..31 with reverse fan-in up to
four; aperture-49 prolongation rows have degree one with reverse fan-in up to
49. This exercises genuine heterogeneity beyond the old seven-slot stencil.
Both rectangular padding ratios are reported rather than assuming no padding.

Diffusion's [isolated repeat](diffusion-repeat.json) measured **0.60285 ms**
with all-row original/changed-input oracle checks passing. A separate CUDA
profile reported 27,948,416 compiled operations, 74,264,992 estimated memory
bytes and approximately 0.487 ms device graph time for FP16. The profile's
device time has a different scope from synchronized host-wall time. No code
changed between the initial run and repeat. The cause of the large timing
variation was not isolated; both raw observations are retained and must not
be interpreted as an algorithmic speedup. Repeated workload/hardware-specific
measurements are necessary before selecting a deployment latency target.

## Reproduction

```powershell
cargo build --locked --bin mbd
cargo test --all-features
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
target/tinygrad-venv/Scripts/python -m unittest discover -s gpu/tests
target/tinygrad-venv/Scripts/python experiments/hierarchy-gpu-v0.6/run_matrix.py
target/tinygrad-venv/Scripts/python experiments/hierarchy-gpu-v0.6/verify_gradients.py
```

Install the optional environment as in [gpu/README.md](../../gpu/README.md).
Running these experiment scripts overwrites their current-stage records;
frozen v0.2-v0.5 archives remain untouched.

## Scope limits

Cross-level mean transfer is logical incidence averaging, not conservative
geometric remapping. Polynomial filtering is graph-local, with a closed-domain
requirement; it is not an exact spherical harmonic or gauge-equivariant
convolution. The residual transform retains a full fine detail field, so its
reconstruction identity does not imply orthogonal/critically sampled wavelets.
FP16 products can round with FP32 accumulation. Construct derivatives before
realizing GEMM outputs on pinned tinygrad. Higher derivatives, metric PDO/FV
bases, gauge transports, general edge MLPs and differentiable point rasterization
are outside this implemented stage.
