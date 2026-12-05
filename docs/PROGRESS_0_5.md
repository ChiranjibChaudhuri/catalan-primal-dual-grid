# Version 0.5 ledger — tinygrad GPU hex convolution

Plan: docs/superpowers/plans/2026-10-30-tinygrad-hex-convolution.md (internal planning note, not included in this repository)
Spec: docs/superpowers/specs/2026-10-30-tinygrad-hex-convolution-design.md (internal planning note, not included in this repository)

Authorization: user requests optimized GPU hexagonal convolution and explicitly
selects tinygrad. Native grid geometry/IDs and catalan-dggs folder persist.
Optional Python code/dependencies stay under gpu/ and ignored target/venv.

Hardware: NVIDIA RTX A2000 8GB Laptop GPU, compute capability 8.6,
driver 573.57; CUDA toolkit 12.6 and Windows 11. tinygrad 0.14.0 + NumPy 2.2.6
installed into target/tinygrad-venv only. A real CUDA matrix multiplication
returned [[7,10],[15,22]], establishing runtime viability. Renderer reported
PTXRenderer; no unmeasured tensor-core or speedup claim.

Reference: official tinygrad repository/docs consulted; current master recorded
under ignored target/research/tinygrad. Implementation pins PyPI 0.14.0 rather
than chasing moving master APIs. All tests will record the installed version.

Pre-flight: Task 2 consumes Task 1 schema; Task 3 consumes validated Stencil
arrays. Local integer neighbor slots are not globally aligned tangent frames.
Isotropic degree normalization treats pentagons explicitly; directional mode
has only the documented local-slot semantics.

Builder check and task implementation pending. No Git metadata exists.

Builder check returned nothing important left; scheduling/backward memory
are experimental verification responsibilities. Task 1 RED: all five Rust
stencil/CLI tests failed against stubs/missing command. Implementing bounded
integer-only full/patch construction and CLI export next.

Task 1 complete: all five Rust tests passed. One test fixture initially violated
the preexisting max_visits>=max_zones configuration rule; corrected the fixture
to max_zones=max_visits=6 to exercise the intended seven-sample preflight.
Task 2 RED: loader/cache methods failed against explicit stubs. The first
bridge fixture tried metric point lookup with max_sites=1; corrected it to
integer-only numeric-ID resolution before testing stencil export.

Task 2 complete: all five loader/cache/native-bridge tests passed, including
max-level rank strings above 2^53 and pickle rejection. Task 3 RED: all ten
GPU operator test methods failed against missing-operator stubs, after CUDA
runtime initialization succeeded. Full missing-feature output saved in
docs/validation/native_0_5_gpu_red.txt.

Pinned tinygrad 0.14 uses is_param_ and Context(TRAINING=1), rather than old
requires_grad/Tensor.train APIs. Constants are explicitly marked nonparameters.
Layer parameters are normal tinygrad tensors, with FP32 bias/output.

Task 3 initial GPU suite passed all ten operator tests, then lazy host import
and an independent vectorized NumPy benchmark oracle were added with their
own observed RED/GREEN cycles. The combined 17-test Python suite passed.

Optimization refinement: tinygrad's public indexing expresses one-hot reductions
internally. Forward lowering was checked with a real CUDA profile; add an
explicit bounded transpose-gather derivative to avoid relying on generic
scatter lowering for feature gradients. Reverse-reference and excessive-fan-in
tests failed before implementation. The host validator now constructs at most
seven incoming references per input, and the pinned tinygrad Tensor.call
derivative hook performs a masked FP32 gather/reduce. Flat positions fit int32.

Bounded-adjoint GPU suite passed 19 tests, followed by a passing mixed-precision
patch gradient test with deliberately unused inputs. Reviewer GPU probes
passed all 12 dtype/mode/operator/strategy combinations with changed inputs and
in-place parameters, plus unused NaN/Inf input masking and zero gradients.

Final review Important: the benchmark validated fresh calls rather than the
actual timed replay. Regression benchmark_validates_timed_replays_rather_than_
fresh_runners simulates a real-CUDA replay-only corruption; it failed before
the fix (no assertion raised). Autotune now retains its timed candidates;
benchmark oracle checks replay each of those under the original BEAM context,
outside timing. No initial smoke timing will be used as final evidence.

Final: minor (deferred): nonfinite values in a directionally unused weight
slot can propagate through floating multiplication by zero. The intended
operator assumes finite parameters; that assumption is now explicit. Unused
nonfinite input values remain correctly masked. No hot-path finite scan added.

Final: Ruling: other GPU hardware/backends, higher-order derivatives and
tensor-core utilization are not claimed from this CUDA run; they require their
own verification. Mathematical backward uses bounded reverse lists, while
large-workload memory/scheduling behavior needs measured evidence.

## Final verification

All 155 routine Rust tests, one doctest and one release stress test passed;
formatting and strict all-target/all-feature Clippy passed. Final Python suite
passed all 22 methods after the lowering fix (including first-order patch
gradients for both precisions). The SGD example was rerun successfully.

Eight warmed real-CUDA inference cases passed actual timed-candidate replay
oracle checks. The directionally packed FP16 21,872-cell/32-channel median was
0.4154ms versus 3.18215ms split. Isotropic cases sometimes select split.
Forward kernels were unchanged by the adjoint-only lowering fix; inference
numbers are not claimed for other hardware/shapes or nonfinite parameters.

Gradient profiling found two issues and separated them: (1) computed upstream
fusion could retain a quadratic reverse indexing reduction, fixed by a
contiguous source boundary; the operation-budget regression failed before and
passed after; (2) concatenating unlike gradient tensors in the diagnostic
introduced an artificial fusion. Final diagnostic uses separate GPU outputs.
At 21,872 cells/8 channels, it measured 0.6472ms and matched the full independent
gradient oracle within 2.092e-4. It is not an optimizer-update timing. Old
concatenated-output timing is diagnostic history, not a speedup baseline.

Small cache/native fixtures regenerated, including a level-29 aperture-4 patch
with output rank 960767920505705814 and seven local inputs. GPU/environment
dependencies remain isolated; grid geometry and existing IDs are unchanged.

Packaging/frozen archive checks are performed by the version-0.5 package
runner. No Git/merge/publish operation is needed in this standalone directory.

Release complete: source/evidence archive built and all 303 entries verified.
All three frozen earlier archives matched their recorded SHA-256 digests.
Final source/data hashes and toolchain are in the version-0.5 source manifest;
the ZIP digest is in its neighboring sha256.txt file. Repacked with this final
completion record included. The finite-parameter minor is documented; no
Critical or Important review finding remains unresolved.

All 21 Python tests passed after the benchmark fix; the training example
decreased loss from 0.429497 to 0.387363 and matched NumPy within 2.960e-7.
Eight real CUDA inference benchmark cases passed exact timed-runner validation.

Additional performance investigation: tinygrad could fuse a computed upstream
gradient into reverse indexing and retain a quadratic reduction. The
compiled-operation-budget regression failed (23,203,168 >= 8,750,400).
Adding a contiguous upstream buffer made that regression pass. This changes
lowering, not the mathematical derivative. Separate DX/DW profiles showed
linear estimated work; concatenating unlike gradient outputs in the diagnostic
itself introduced another poor fusion. The final diagnostic retains separate
GPU outputs and concatenates only on the host for validation. Its 21,872-cell,
8-channel fixed-parameter forward+DX/DW/DB median is 0.6472ms with maximum
absolute gradient error 2.092e-4. It is not an optimizer-update benchmark.
The old ~44ms concatenated diagnostic is retained as diagnostic history and
is not a comparable operator speedup baseline.
