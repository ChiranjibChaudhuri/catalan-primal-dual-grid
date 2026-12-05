# Independent optional-operator and consumer-bridge source review

2026-10-30, theory/report worker, read-only review while final GPU timings
were pending. No CUDA/runtime initialization or timing was performed for
this review. This records AI source review, not external peer review.

Inspected native `transport.rs`; host transport validation/cache/regauging;
spin-one convolution; nonlinear edge messages; fixed-candidate spherical
assignment/scatter; first-order Torch bridge; their tests; and the sibling
consumer's provider/model/operator adapter and tests. Private consumer source
was read in place and is not copied into this report repository.

## Findings sent to the root implementer

1. CUDA bridge byte-copy dtype mismatch: the CPU result path numerically
   cast to the requested Torch dtype, but the CUDA path copied bytes according
   to that dtype from an uncast tinygrad value. A promoted FP32 output from
   FP16 input could therefore be truncated/reinterpreted. Root reports an
   explicit cast plus a promoted-output regression added; execution is
   deferred until the exclusive final matrix ends. Current FP32 pilot arrays
   do not trigger the mismatch.
2. Gauge test order: the covariance test realized both outputs before
   constructing VJPs, despite the diagnosed tinygrad 0.14 graph-pruning
   behavior. Root is moving VJP construction before realization and adding
   nonzero-gradient assertions. This strengthens the covariance test rather
   than supplying a new mathematical equivariance claim.
3. Consumer domain mapping: an intermediate model edit referenced new output
   and residual selectors before their buffers existed. Current source now
   explicitly maps execution and core neighbor/residual/parent output domains,
   uses core neighbor topology in both backends, and retains complete residual
   closure. Final whole/patch execution is still required.
4. Consumer checkpoint identity: execution-domain identity alone did not
   specify a selected core output order. Current source adds actual core fine
   outputs and execution outputs and stores core/execution graph documents
   with their digest and parent capacity. Regression verification is pending
   the coordinated test window.

Minor input-contract observations, reported without a claim of a failing
standard fixture: visible zero/nearzero assignment vectors use a norm clamp
and need explicit domain/fallback semantics; finite float64 static edge
features can overflow in the FP32 conversion unless checked after conversion.
Root owns disposition and verification.

## Structural checks with no blocking finding

- Edge visibility and slot gates select hidden features before affine
  arithmetic. Pooling masks learned biases on invalid edges. The inherited
  bounded gather adjoint sums every repeated center/neighbor occurrence.
- Fixed candidate IDs are immutable, bounded and unique per point. Normalized
  compact weights and the cell-to-point-slot table give the stated within-
  support derivatives and exact transpose incidence accumulation. Sum-mode
  conservation does not imply mean-mode conservation. Hidden/out-of-support
  feature values are selected out before multiplication.
- The native transport formula is the standard shorter-great-circle tangent
  parallel transport. Pair caching makes reciprocal matrices exact transposes.
  Frame/rank/configuration identities and factory seals bind the exported
  geometry; host checks enforce tangent orthonormal frames, SO(2), padding,
  reciprocal support and bounded cache expansion.
- Regauging rotates bases and coordinates consistently. Shared complex channel
  mixing commutes with SO(2); the norm-based positive-epsilon gate is equivariant.
  Visibility shares both tangent components. No global smooth frame, flat
  connection or SO(3) CNN claim follows.
- The bridge rebuilds a fresh tinygrad graph in backward from PyTorch's
  version-checked saved values and forms every VJP before realization. Saved
  tensors guard in-place changes; explicit first-order-only behavior and
  nonconcurrent rebinding are documented. CUDA context restoration and peer
  copies retain their actual synchronization/copy costs.

Final disposition after the timing window: current edge/assignment validation
passes four CUDA tests per family, including the new FP32-overflow and
zero-direction regressions. The earlier six-test record is retained as
earlier evidence. Four gauge tests pass on CPU and CUDA with VJPs built before
realization and explicit nonzero assertions; native transport passes four
Rust checks. The broad package gate records 113 outer outcomes across 15
isolated processes, with seven worker-owned bridge checks nested in its
wrapper. The final bounded whole/cropped model CUDA proof passes every used
parameter VJP at its declared tolerance and its AdamW/SIGReg/EMA composition.
Full consumer CUDA reports 134 passed and one skip; executed reports/logs
are retained in the integration artifacts. The final manifest pins private
consumer commit 816f8e157f4ce392ff6b5a50079b850df9d64c96 and current source
hashes; the additional five cold CPU-tinygrad/lazy-CUDA regressions and seven
current-release provider/model checks pass. These executed
checks resolve the earlier runtime-verification items. They do not relax
the separate 14 frozen large-shape numerical gate failures or establish
prediction quality.
