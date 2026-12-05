# GPU matched benchmark execution ledger

2026-10-30: Read default-completion masterplan and executing-plans/TDD skills.
Scope assigned by coordinator: benchmark artifacts only initially; no production
edits, commits, CUDA initialization or GPU timing without the exclusive window.

Protocol revision 1 frozen before CUDA execution. The isolated benchmark venv
uses Python 3.13.5, system PyTorch 2.10.0+cu128 / NumPy 2.3.5 and a separate
tinygrad 0.14.0 installation with `--no-deps`. Production venv untouched.

TDD: `test_reference.py` first failed because independent reference was missing.
After implementation a fixture-key lookup test error was corrected. All 16
actual-source forward/input/all-parameter-gradient cases then passed. Exact
errors are in reference-fixture-check.json.

Native CPU setup produced exact snapshot-backed default L2/L3/L4 provider and
finite-volume caches, and a contiguous 128-output BFS L4 patch. Independent CPU
PyTorch forward, input gradients and parameter gradients were saved before GPU
execution. Production snapshot/provider/kernel code was reused without edits.

Ruling: report forward+VJP and separately plain SGD update-only — retaining the
same measured mathematical work across frameworks is more useful than calling
an inclusive VJP measurement backward-only. Cost if wrong: it does not isolate
the cost of backward alone; that limit is explicit in protocol and outputs.

Ruling: two fresh-process sessions per engine/case and retained CUDA graph
results plus eager PyTorch — TinyJit replay has different launch behavior from
eager execution. Cost if wrong: CUDA graph availability may limit primary paired
results; every failure is retained, and eager timings remain separately labeled.

Revision 2 fairness correction: preliminary lazy VJP results returned derivatives
without the final forward result, allowing forward work to be pruned. Pause the
matrix, retain preliminary records as excluded evidence, add a RED→GREEN CPU
regression for forward+all-derivative output retention, and rerun the matrix.

Optional implementation authorization from coordinator: edge_messages.py and
soft_assignment.py plus their tests. Both began with observed missing-feature
RED failures (retained edge-red.txt and soft-red.txt). Edge CPU finite-difference
tests passed, then a public masked compiled-API regression exposed the inherited
generic runner mismatch. Dedicated fixed-signature replay fixed it; final edge
CPU suite passed 3/3 (edge-cpu-final.txt). Fixed-candidate assignment/scatter CPU
suite passed 3/3 (soft-cpu.txt), including all point/value finite differences,
mask safety, zero-support behavior, conservation, replay and allocation limits.
CUDA validation and independent branch review remain pending.

Actual optional CUDA verification subsequently passed all 6 tests in 23.76 s,
zero errors/failures/skips; exact validated hashes and device target are in
optional-cuda-validation.json. Broader project regression and review remain.

Rev2 timing contamination: root reported consumer CPU pytest unexpectedly
spawning 20 compiler workers at local 17:06:18; another worker reported imports.
Stop matrix, retain first whole-L3 tinygrad group under contended-v2, rerun it
after all compute is released. Whole-L2 groups finished by UTC 21:06:13 and are
unaffected. Neither preliminary-v1-gradient-only nor contended-v2 contributes to
the final summary. This is an exclusion for a known protocol violation, not
statistical outlier deletion.

Final matrix:112/112 records,98 passed/14 frozen pointwise gate failures,
110 paired scope rows. No timings for failed cases. All8 source hashes match
source-v2, all28 fixture hashes match, and358 measured scopes each retain20
host-wall plus20 event samples; artifact-verification.json is green.

Precision diagnostics: initial purported FP64 messages still normalized in
FP32; the independent NumPy derivative check exposed this diagnostic bug.
Preserve that attempt/source under diagnostic-normalizer-failed-v1. Corrected
DoubleReference promotes normalizers too; all7 unique failed-case diagnostic
processes then pass, and explicit NumPy shared-weight derivatives agree with
FP64 Torch within1.14e-13. Largest observed learned-derivative relative-L2 error
is1.19e-6, unit-sphere Laplacian about6.0–6.3e-8. These fresh eager diagnostics
support rounding/activation approximation as the discrepancy source for these
fixtures; they do not certify failed timed replay or relax the original gate.

Pinned tinygrad erf is a numerical polynomial. Its erf VJP at zero is zero;
actual FP64 probe confirms GELU VJP remains1/2 there. Clarify model_ops.py and
edge_messages.py documentation; preserve source-v2 byte-for-byte. No production
activation/reduction rewrite was made.

Independent root review requested two safety fixes: finite F64 static edge
features overflowing F32 storage, and zero/tiny spherical directions. Both
regressions were observed RED then GREEN (safety-red/green.txt). Edge features
now reject nonfinite post-cast storage. Directions with norm at most1e-12 have
zero support/point/value gradients; squared norm clamps before sqrt.

Final broad CUDA gate:113 passed across15 fresh module processes, including
the wrapper asserting7 isolated bridge checks. Latest gauge host-only warning
fix then passed4 CUDA tests with RuntimeWarning-as-error (cuda-gauge.log).
Final exact-source/reference contract run passed2 test methods, comprising all
16 actual-source forward/all-gradient fixtures plus forward-retaining VJP.
All own processes exited and GPU/CPU timing ownership returned to coordinator.
No commit/push made. Independent whole-branch review remains the coordinator's
final integration gate.
