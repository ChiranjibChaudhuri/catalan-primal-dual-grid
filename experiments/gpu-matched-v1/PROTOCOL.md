# Matched default GPU protocol, revision 1

Frozen before any CUDA execution or timing on 2026-10-30. This is a sparse-operator
comparison, not a real geospatial training or accuracy experiment.

* Geometry: exact native configuration snapshot; default original 32-site root,
  aperture 4, `slice-dice-primal-v1`. Whole fine L2/L3/L4 populations are
  482/1922/7682; provider composition uses the immediately preceding coarse level.
* Primary shapes: B1 C16 at whole L2 and L3, whole L4 if bounded setup completes;
  secondary shapes: deterministic 128-output L4 patch with complete provider
  halo, B1 C16 and C64, and whole L3 C64. Native export/cache load, metric setup,
  upload and host halo selection are measured separately from device execution.
* Primary operators: fixed-degree native neighbor mean; exact consumer ordered
  neighbor convolution; provider `down(child(x))+prefix(child(x))+neighbor(x)`;
  positive native finite-volume Laplacian. FP32 throughout main comparisons;
  exact-erf GELU before pooling. Separate FP64 physical-units Laplacian is
  attempted without promoting FP32 metric coefficients.
* Independent PyTorch equations are certified against the 16 existing actual
  pinned-source cases, including all input and learned parameter gradients.
  Native benchmark cases then match snapshot, ordered indices, masks, relative
  area weights, features, learned parameter arrays and upstream arrays exactly.
  Tolerances are FP32 atol/rtol 3e-5; FP64 physical atol 1e-20, rtol 2e-11.
  Maximum absolute and scaled errors are retained. Hidden NaN values are removed
  before arithmetic; hidden-input derivatives must be exactly zero.
* Correctness gates run BEFORE each timing: forward, input gradient, every
  parameter gradient, and one SGD update against the same arrays. Captured
  replay is checked again using changed features/visibility after timing.
* Primary execution modes: warmed tinygrad TinyJit, PyTorch CUDA graph replay;
  PyTorch eager CUDA is also retained as a separately labeled baseline. TF32 is
  disabled; no autocast, reduced precision or tensor-core precision override.
  Incompatible CUDA graph capture is retained as a failure and eager remains.
* Timed scopes: forward; forward plus a VJP with the fixed shared upstream
  (includes forward and all input/parameter gradients); plain SGD parameter
  update only with matched precomputed gradient arrays, lr=1e-4, no momentum or
  weight decay. Parameter-free operators have no update timing. This is not a
  complete optimizer/training step or backward-only comparison.
* Every retained runner receives five warmups and 20 synchronized host-wall
  samples per operation. Two fresh-process sessions run per case; backend order
  alternates by session. All samples, cold/capture costs and failures are saved.
  No outlier deletion. Medians/min/max and both sessions are reported.
* Timings require the root coordinator's exclusive GPU window. GPU model,
  driver, clocks, power and process information are captured with nvidia-smi.
  CPU is single-threaded in PyTorch; framework initialization is outside timings.
* Memory: PyTorch allocated/reserved/peak bytes and tinygrad GlobalCounters
  live bytes are distinct metrics, labeled with their own context. They are not
  interchangeable peak measurements. Input/output/topology host array byte counts
  are also reported; process contexts are isolated by engine where feasible.
* Harness/environment/source/topology hashes accompany results. Existing
  production environments and frozen research archives remain unchanged.

Any necessary change to this protocol is append-only, dated, and justified;
negative results and unsupported modes remain in the result records.

2026-10-30, before first CUDA execution: add 20 separate CUDA-event samples per
retained runner after host-wall samples. tinygrad uses its driver event helper;
PyTorch uses CUDA timing events. These supplement synchronized host-wall times;
they are not substituted for them. Event creation/capture is outside sampling.

2026-10-30, revision 2 after first preliminary L2/L3 records: require VJP runners
to return the forward output as well as every derivative. Gradient-only lazy
execution can prune the final forward output; that would not substantiate the
declared forward-plus-VJP scope. Preliminary revision-1 records are retained in
preliminary-v1-gradient-only and excluded from the final summary. All final
timings are rerun after the new forward-retention regression test passes.

2026-10-30, before final revision-2 timings: each fresh process now owns one
engine/case/session and runs all operator/channel variants sequentially. This
reduces repeated interpreter/runtime startup. Engines remain isolated. Garbage
collection and allocator cache release occur between operators; memory baselines
and PyTorch peaks are reset/reported per operator segment. Process-level caches
can still persist, so no pristine-context memory-peak equivalence is claimed.
CPU affinity and GPU clocks are inherited/unlocked; hardware snapshots are
retained. No clock locking or affinity binding is performed.

Post-matrix implementation clarification: the frozen term "exact-erf GELU"
denotes selection of the erf-form equation (`approximate='none'`) rather than
the tanh-form approximation. Pinned tinygrad 0.14 actually evaluates erf through
its A&S polynomial approximation and differentiates that expression. The FP64
diagnostic separates this approximation from floating-point accumulation; no
timing gate is relaxed. source-v2 preserves the exact original source/protocol
bytes used for all final revision-2 timing records.

## Reproduction and interpretation

From the repository root, use the isolated `target/gpu-matched-venv` interpreter
(Python3.13.5, system Torch2.10.0+cu128/NumPy2.3.5, separate tinygrad0.14.0 installed
with `--no-deps`). Production environments are not modified.

```
target/gpu-matched-venv/Scripts/python.exe experiments/gpu-matched-v1/test_reference.py
target/gpu-matched-venv/Scripts/python.exe experiments/gpu-matched-v1/benchmark.py prepare --native target/release/mbd.exe
target/gpu-matched-venv/Scripts/python.exe experiments/gpu-matched-v1/run_matrix.py --exclusive-gpu-window --resume
target/gpu-matched-venv/Scripts/python.exe experiments/gpu-matched-v1/summarize.py
target/gpu-matched-venv/Scripts/python.exe experiments/gpu-matched-v1/run_diagnostics.py
target/gpu-matched-venv/Scripts/python.exe experiments/gpu-matched-v1/summarize_diagnostics.py
```

The exclusive flag is an operator attestation; arrange a quiet CPU/GPU window
first. Resume preserves evaluated failures and skips completed groups. For a
new independent reproduction use a new output location/copy; do not overwrite
the retained research records.

Final rev2 evaluates112 operator records,98 pass and14 fail the frozen pointwise
gate. `summary.json` has complete-record coverage, an explicit all-checks flag,
every failure, and110 paired timing-scope rows. Failed cases have no timings.
The fourteen failures repeat seven engine/operator/shape combinations across
two sessions. Diagnostics explain observed precision differences; they do not
retroactively turn a frozen failure into a pass.

`upload_seconds` includes layer construction, topology constants, parameters,
features and masks; it is not a pure transfer-bandwidth measurement. Native
exports/cache setup are one-off observations in each case's setup.json. Host
halo gathers retain three setup observations. TinyJit cold capture includes
tracing/compilation/capture and execution; Torch capture occurs after side-stream
warmup. Neither cold cost is described as isolated compiler time.
Correctness executions and earlier processes can prime kernel/on-disk compiler
caches before capture, so these fields are first-runner/capture setup costs,
not isolated empty-cache NVRTC/Inductor compilation benchmarks.

Host-wall and separate CUDA-event results show substantial variation between
sessions. GPU clocks and CPU affinity were unlocked; this laptop/WDDM experiment
does not establish a general hardware throughput or framework winner. Memory
remains distinct per-framework context/allocator telemetry, not a comparable
shared peak metric.
