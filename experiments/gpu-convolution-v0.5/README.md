# Tinygrad GPU hex convolution verification, version 0.5.0

This record covers native hex/pentagon stencil export, Python validation/cache,
scalar-feature GPU convolution, explicit bounded gather adjoints, autograd and
measured fixed-shape JIT inference. The optional package is in `gpu/` and its
[technical contract](../../docs/GPU_HEX_CONVOLUTION.md) defines orientation,
precision, patch halos, finite-parameter assumptions and resource limits.

Local device: NVIDIA RTX A2000 8GB Laptop GPU, compute capability 8.6,
driver 573.57, Windows 11, CUDA toolkit 12.6. Python environment is isolated
under ignored `target/tinygrad-venv`; tinygrad 0.14.0 and NumPy 2.2.6 are pinned.
The runtime reports CUDA with PTXRenderer. Hardware-specific performance and
kernel schedules are measured, not generalized to other devices.

`run_benchmarks.py` runs eight cases in sequence, with thirty synchronized
samples per strategy and five warmup calls. Cases cover FP32/FP16, isotropic
and local directional channel mixing, depthwise kernels, multiple cell/channel
sizes and apertures 3/4/13. Every record checks the **retained actual warmed
timed candidates**, under the same BEAM context, against an independent
NumPy oracle on up to 128 output rows. Each candidate's raw timing samples,
median/min/max, setup times, versions, grid configuration and errors are saved.

Timing is host wall time including dispatch and synchronization, with inputs
already uploaded. Topology/transfer/compilation and oracle checks are excluded
from these execution samples and reported separately. These are single-machine
inference measurements, not CUDA-event kernel-only timings, peak throughput,
cross-framework comparisons or optimized large-workload backward benchmarks.
The initial `small-smoke.json` and `native_0_5_gpu_profile.txt` precede final
benchmark-validation changes and are diagnostic history only.

The Rust stencil tests compare integer neighbors, all primitive/grouped
apertures, pentagon counts, complete patch halos, maximum-level patches and
preflight/CLI failures. Python tests compare independent loop/scatter formulas,
FP32/FP16 modes/batches, constant/permutation properties, patch/full agreement,
masked NaN input, input/weight/bias gradients, unused input zeros, SGD, warmed
JIT changed inputs, cache corruption/limits and an actual replay-corruption
regression for the benchmark. Logs are `docs/validation/native_0_5_*.txt`.
Review/fix decisions and test counts are in [PROGRESS_0_5.md](../../docs/PROGRESS_0_5.md).

Reproduce from the crate root with Rust, Python 3.11+ and a working CUDA runtime:

```powershell
cargo build --locked --release --bin mbd
python -m venv target/tinygrad-venv
target/tinygrad-venv/Scripts/python -m pip install -e gpu
cargo test --locked --all-targets --all-features
cargo test --locked --doc
cargo test --locked --release --test stress -- --ignored
cargo fmt --check
cargo clippy --locked --all-targets --all-features -- -D warnings
target/tinygrad-venv/Scripts/python -m unittest discover -s gpu/tests -v
target/tinygrad-venv/Scripts/python gpu/examples/train_and_infer.py --native target/release/mbd.exe --output experiments/gpu-convolution-v0.5/training-example.json
target/tinygrad-venv/Scripts/python experiments/gpu-convolution-v0.5/run_benchmarks.py
target/tinygrad-venv/Scripts/python experiments/gpu-convolution-v0.5/package_release.py
```

The source/evidence bundle is `output/catalan_gpu_convolution_v0.5.0.zip` (historical release archive, not included in this repository), with
a neighboring SHA-256 file. Packaging hashes included files and verifies each
ZIP entry. Earlier version-0.2/0.3/0.4 archives remain separate and are checked
against frozen digests when present. No driver, virtual environment, native
build products or third-party source are bundled.

## Measured results

Final checks passed: **155 routine Rust tests, one doctest, one release stress test and 22 Python CUDA/host tests**, plus formatting and strict all-feature Clippy. The finite-parameter operator passed independent GPU review; the benchmark replay-validation issue and subsequent gradient-lowering regression were fixed.

| Case | Cells | Selected | Median ms by strategy |
|---|---:|---|---|
| isotropic-f32-a3-l6-c32 | 21,872 | split | packed: 0.7940, split: 0.6118 |
| isotropic-f16-a3-l6-c32 | 21,872 | split | packed: 0.4772, split: 0.4658 |
| directional-f32-a3-l6-c32 | 21,872 | packed | packed: 0.6921, split: 7.3096 |
| directional-f16-a3-l6-c32 | 21,872 | packed | packed: 0.4154, split: 3.1822 |
| depthwise-isotropic-f32-a3-l7-c32 | 65,612 | fused | fused: 1.2186 |
| depthwise-directional-f16-a3-l7-c32 | 65,612 | fused | fused: 1.8558 |
| directional-f16-a13-l3-c64 | 65,912 | packed | packed: 3.5799, split: 3.7750 |
| isotropic-f16-a4-l5-c64 | 30,722 | packed | packed: 1.4578, split: 1.6171 |

The packed FP16 directional case at 21,872 cells/32 channels measured 0.4154 ms versus 3.18215 ms split (7.66x in this workload). Isotropic cases can favor split; autotuning retains that choice rather than asserting one strategy always wins. Forward bodies were unchanged by the later adjoint-only lowering fix.

A separate fixed-parameter forward plus input/weight/bias gradient diagnostic at 21,872 cells, 8 channels and batch one measured 0.6472 ms. It passed an independent full-gradient oracle with maximum absolute error 0.0002091; it excludes optimizer updates. `verify_backward.py` reproduces it. The old concatenated-output diagnostic is retained as history, not a comparable speedup baseline.

The training example lowers loss over four SGD updates and verifies inference against NumPy. `fixtures` contains small JSON/NPZ records plus a maximum-level patch with rank above 2^53. `capture_stencils.py` regenerates them. Independent reviewer source is preserved under `review-probe`; the evidence probe now demonstrates retained timed runner identities, while nonfinite padded-weight lines document the finite-parameter limitation.
