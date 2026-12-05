# Ordered consumer-model equivalence

Reference: private `ChiranjibChaudhuri/dggs-embedding` commit
`7b39b8c2131088859f466b3ca9a9cfcbdd6653f2`. The generator verifies all ten
snapshot files against both their Git blob SHA-1 and manifest SHA-256 before
executing the actual source. `source-reference.json` records those hashes,
PyTorch version, random seed, fixture checksum and explicit extensions.
The private source remains under `target/research`; no source checkout is
modified or copied into the public package.

`OrderedGeometry.from_geometric` takes native central/cyclic metadata, or
explicit `central_inputs` and `cyclic_inputs` for a fixture or another DGGS.
It permutes each area with its corresponding input, rebuilds reverse gathers,
and keeps every geometric edge. Rank sorting never supplies a cyclic order.
Children require a central child; parents permit no central parent and retain
the full supplied ring, including rows with four parent slots in this fixture.

All operators accept `[batch,input_cells,in_channels]`, optional Boolean
`visibility[batch,input_cells]` and `slot_mask[batch,output_cells,max_slots]`.
Masks select out hidden NaN/Inf before arithmetic. Missing slots are excluded
from normalization; hidden geometric slots retain their position in the ring.
FP32 accumulation and exact-erf GELU semantics are used; numerical equality is
checked within `atol=rtol=3e-5`, rather than bitwise equality.

- `DihedralNeighborConv(stencil,in_channels,out_channels=None,...)` uses only
  `weight[2,in_channels,out_channels]`: current and previous-plus-next matrices.
  Visible-count-normalized messages pass through two shared GEMMs, then GELU
  at each true five- or six-neighbor position before summing.
- `OrderedChildConv(ordered_children,in_channels,out_channels=None,...)` uses
  `center_weight`, `center_bias`, `side_weight[3*in_channels,out_channels]` and
  `side_bias`. Center and every actual side enter visible-area normalization.
  Every actual side receives GELU of its ordered previous/current/next triple.
  When all inputs are hidden, output is `center_bias + side_count*GELU(side_bias)`.
- `OrderedParentConv(ordered_parents,in_channels,out_channels=None,...)` uses
  `weight[max_slots,in_channels,out_channels]`, shared by slot across all rows.
  It sums visible-area-normalized, bias-free projected parent messages.
- `ParentPrefixMixture(ordered_parents,in_channels,out_channels=None,...)` has
  `parameters()==[]` and mixes the entire prefix with the same normalized
  parent areas. An explicit output width must equal the input width.

Each learned layer exposes ordinary tinygrad tensors through `parameters()`.
`layer.compiled()` supports fixed-shape inference with changing features,
visibility, per-edge masks and values assigned into existing parameter tensors.
Changed input/mask signatures and replacement parameter objects are rejected.
Training gradients use the ordinary differentiable forward path and bounded
reverse adjacency gather, including accumulation across shared edges.

## Independent fixtures and verification

`reference_fixture.py generate` uses actual `DihedralNeighborFilter`,
`OrderedChildFilter`, `ordered_land_messages` and `mix_parent_prefixes`.
For downward projection it executes the unmodified ordered-parent branch of
`OrderedPilotModel.forward` extracted via AST, avoiding the snapshot's missing
unrelated attention dependency. Prefixes execute its actual `row_normalize`
and are independently checked against `mix_parent_prefixes`.

The fixture contains sixteen operator/mask cases: four operators, each with
all-visible, hidden NaN, all-hidden and per-edge slot-hidden inputs. Every case
stores forward output, input gradient, and every learned weight/bias gradient.
Child rows have 5, 6, 8 and 2 actual sides; parent rows have variable length
through four slots; multiple outputs share inputs. Batch and per-edge masks,
variable row lengths and optional parent visibility are documented extensions
of the pinned regular-cell pilot, not claims that the full pilot supports
exceptional topology unchanged.

Observed RED before implementation for missing default output widths, compiled
slot masks without visibility, and the prefix constructor's common width API;
observed GREEN after each correction. The expanded nine-test suite passed on
CPU and actual CUDA. Tests also independently check all-hidden child bias
multiplicity, complete seven-coordinate prefixes, missing-order/edge rejection,
and changed inputs/masks/assigned parameters after JIT capture.

Reproduce with the pinned tinygrad 0.14.0 / NumPy 2.2.6 environment:

```powershell
python experiments/model-equivalence-v0.7/reference_fixture.py generate
$env:MODEL_TEST_DEVICE='CUDA'
target/tinygrad-venv/Scripts/python -m unittest discover -s gpu/tests -p test_model_ops.py -v
target/tinygrad-venv/Scripts/python experiments/model-equivalence-v0.7/reference_fixture.py check --device CUDA
```

Generation requires PyTorch; checking the portable NPZ does not. See
`parity-results.json` for errors per output/gradient. These are correctness
checks only: no throughput, memory-efficiency, full-model, private-consumer
adoption or production-training equivalence claim follows from them. No GPU
performance timings were run while the separate ERA5 application study was
paused for this explicitly coordinated correctness window.

## Prepared composition benchmark

`benchmark_composition.py` prepares a separate benchmark of the faithful kernel
bundle on native A3 intrinsic paper-base-0 coarse L3 (812 cells) and fine L4
(2432 cells), with 16 FP32 channels. It returns the coarse upward output and a
separate fine concatenation of neighbor, learned downward and entire-prefix
outputs. Every finite coarse output is available to the downward operations,
including the actual nonzero child biases for all-hidden fine inputs.

The existing global Python runs the independently verified actual-source
PyTorch CPU oracle in a subprocess. The same geometry and parameter values
are supplied in an NPZ outside timing; no installation or environment change
occurs. An alternate existing interpreter can be supplied with
`--reference-python`. The retained TinyJit runner receives five warmups and
thirty synchronized host timings, then that exact runner is checked on all
outputs with original, changed and all-hidden features/Boolean masks. CPU
regressions deliberately corrupt or stale the retained replay and verify that
the benchmark rejects it. The resulting ten-test model/benchmark suite passed
on CPU; the nine model tests had already passed on actual CUDA before the
application resumed. A CPU-only smoke check on the smaller portable
geometry executed the actual-source subprocess oracle and matched every
coarse/fine bundle coordinate for visible, hidden-NaN and all-hidden inputs.

```powershell
target/tinygrad-venv/Scripts/python experiments/model-equivalence-v0.7/benchmark_composition.py --native target/debug/mbd.exe --reference-python python --output experiments/model-equivalence-v0.7/composition-benchmark.json
```

The native GPU composition benchmark has now run in two fresh sessions on
RTX A2000 8GB Laptop GPU / driver573.57 / PTX sm_86, after the application
released the device. Both retained timed TinyJit runners pass all three
actual-source CPU oracle cases, including changed masks and all-hidden fine
inputs. Maximum bundle output error is7.16e-7. Each session has five warmups
and30 synchronized host timing samples, all retained:

| Session | Minimum (ms) | Median (ms) | Maximum (ms) |
|---|---:|---:|---:|
|1 |3.8706 |4.2086 |4.4167 |
|2 |2.0454 |2.0919 |2.4462 |

Use the JSON values as the authoritative samples. Session1's architecture
field was `unknown` because of an incorrect metadata attribute; it is preserved
as `composition-benchmark-session1.json`. Session2 uses the renderer target's
architecture and captures `nvidia-smi` hardware/driver metadata. The original
benchmark source SHA256 was
`5c160bd6bb71f801efaddd4024e570a294fbb912770edde6b52bb701b956708d`;
the second JSON records its actual source hash. Computation/oracle settings
did not change. The large between-session difference is retained, not explained
away or reduced to a best-case claim. Clocks/host scheduling were uncontrolled.
No matched PyTorch device timing, training throughput, stable production
latency or full-model speedup was measured.

## FP64 physical stream and final regression scope

`GeometricReduce(dtype="float64")` forms weights from original binary64 areas
and accumulates physical covariates/support in FP64, including per-variable
visibility and shared-input gradients. CUDA exposed a tinygrad0.14 PTX issue:
its generic reciprocal emits invalid `rcp.approx.f64`. Driver diagnostics require
the `.ftz` modifier for that approximate instruction. A library-local custom
PROGRAM uses correctly rounded `rcp.rn.f64` and an explicit first-order VJP.
It changes no installed backend, class map or device renderer, and does not
downcast support. The FP32/FP16/CPU paths retain the ordinary reciprocal.
The private helper rejects zero/symbolic or≥2**32 flattened lengths before
device access. See `fp64-diagnostics/` for exact PTX, driver logs and hashes.

The full package CUDA/host suite passed64 tests after the arithmetic fix.
One subsequent host-only regression checks the flattened-length guard. Native
nonuniform-area tests cover both hierarchy directions/normalizations, spatial
and per-channel masks, gradients, high-dynamic-range inputs and changing JIT
replays. These precision checks are separate from the sixteen consumer-model
FP32 reference cases and the inference-only composition timing.
