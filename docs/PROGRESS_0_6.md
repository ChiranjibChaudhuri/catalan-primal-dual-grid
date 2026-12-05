# Hierarchy GPU stage ledger

Plan: docs/superpowers/plans/2026-10-30-hierarchy-gpu-kernels.md (internal planning note, not included in this repository)
Spec: docs/superpowers/specs/2026-10-30-hierarchy-gpu-kernels-design.md (internal planning note, not included in this repository)
Authorization: user says proceed with the listed parent/child export,
cross-level convolution, normalized pooling/prolongation and graph kernels.

Ruling: work in the requested catalan-dggs folder on a feature branch rather
than moving the project into a new worktree. Source tree was clean and main
matched GitHub before branch creation. No external publish is required here.

Preflight: native CSR schema feeds host SparseTopology; padded forward/reverse
tables feed the gather derivative. Degree limits are allocation limits, not
topological assumptions. Native grouped-power hierarchy queries already have
configured per-query bounds.

Full v0.5 verification was completed before the initial Git
import. No code/dependency changes occurred during that publication.

Builder check: nothing important left. Task 1 RED observed missing API errors.
The first test run exposed two incorrect test assumptions: primitive A7/A13
have one logical parent, while A3/A4 retain shared incident parents; A3's
30-level domain does not reach 2^53. Corrected assertions using native
max_parents and an explicit A4 large-rank check; native semantics unchanged.

Task 1 complete: five native hierarchy/CLI tests passed.
Task 2 complete: six host topology tests passed after observed missing-import
RED. Host loading remains independent of tinygrad runtime. Both padded
allocations have independent preflight tests, with unused input rows retained.
Task 3 RED observed missing-operator import. Implementing generic bounded
gather and first-order adjoint, mean/sum/max, channel mixing and graph kernels.

Task 3 investigation: forward-only and graph/reduction gradient tests passed;
the convolution test realized GEMM before constructing its derivative. A
four-case isolated probe showed correct nonzero DX before realization and
zero DX after realization, independent of input realization. This is pinned
tinygrad's graph-pruning behavior; build derivatives before realizing GEMM,
as existing v0.5 gradient tests do. FP16 GEMM also has expected product rounding;
use a measured mixed-precision tolerance rather than FP32 tolerances.

Task 3 complete: all original and new operator tests pass, including first-order
patch gradients, max ties, unused NaNs, replay mutation and a linear compiled
operation budget for the shared hierarchy adjoint.

Task 3b complete: six multiscale tests passed after observed missing-import
RED. FP32/FP16 polynomial forward/gradients for packed/split match independent
recurrences and scatter transposes; ordinary SGD reduces loss. Residual
reconstruction/identity gradient pass for A3/A4/A7/A13/A9, and mismatched grids,
domains and edge sets fail. One JIT test initially supplied an integer Tensor
via Tensor.full; fixed fixture to explicit FP32, preserving strict dtype checks.

Full CUDA/host suite: 44 tests passed. Full all-feature Rust tests and doctest
passed; cargo fmt --check and strict all-target/all-feature Clippy passed.
Task 4: recording larger warmed CUDA workloads and independent final review.

Task 4 evidence: all nine inference cases passed full-row actual timed replay
and changed-input FP64 checks. Separate large gradients passed: A9 restriction
21,872 input cells / eight channels, median 0.1914ms, max DX/DW/DB errors
5.586e-8 / 6.166e-6 / 0; A3 order-three polynomial 7,292 cells / four channels,
median 2.87665ms, errors 1.847e-7 / 1.660e-4 / 0. These are fixed-parameter
forward+gradient timings of output sum, not optimizer-update timings.

Timing investigation: A7 FP16 72,032-cell diffusion measured 10.54315ms in the
matrix and 0.60285ms in an isolated repeat without a source change. Device
profile showed linear 27,948,416 compiled ops and about 0.487ms graph time.
The cause of inter-run timing variation is not isolated; retain both records
and do not call this an algorithmic speedup. Separate timing scopes are explicit.

The larger release-mode stress test was also run explicitly and passed.
Fresh whole-branch review is underway; reviewer independently reproduced host,
native and additional noncontiguous/heterogeneous CUDA gradient checks so far.

Final review: base 947f92e..0415ef4; no Critical or Important findings. Fresh
reviewer reproduced six host and five native tests plus additional irregular
CSR, noncontiguous, tie/shared-edge/unused-NaN CUDA forwards/gradients. Order-8
polynomial packed/split FP32/FP16 forwards, DX/DW and changed-input/in-place-
weight JIT replay passed. Native probes included triangle rank
23058430092136939519 (>2^64) and high-level A243/A256/A343 patches.

Final: minor (deferred): adapting a valid legacy Stencil with permuted rank
domains fails SparseTopology's intentional sorted-domain requirement; native
exports are unaffected. Arbitrary legacy permutation adaptation and a more
explicit adapter-specific docstring remain future polish. Cost: callers of
that unusual adapter path must use canonical sorted native domains.

Final: Ruling: universal speedup/backend portability/higher-derivative claims
are outside the evidence — publish only workload-specific CUDA first-order
results — other devices, derivatives and workloads need separate validation.
Final: Ruling: broad training convergence is outside small SGD tests — claim
only tested gradients and decreasing example loss — real tasks require their
own model/data validation.
Final: Ruling: inter-run host timing variation is unresolved — retain both
diffusion records and separate device profile without claiming a code speedup
— deployment latency targets require repeated measurements in that environment.

Task 4 complete: nine inference cases, two large gradient diagnostics,
44 Python tests, 160 Rust tests, one doctest and explicit release stress pass;
format/strict Clippy pass. Benchmark source hashes match current kernel files.
Frozen release output files have no Git diff. Work remains committed on the
local feature/hierarchy-gpu-kernels branch for integration.
