# Independent Torch bridge source review

Reviewed 2026-10-30: `gpu/catalan_dggs_gpu/torch_bridge.py`, the seven
`torch_bridge_checks.py` cases, isolated subprocess wrapper, and consumer
`CatalanOps` construction/copy behavior. Read-only audit; no new runtime
execution during the benchmark window. This is an independent agent review,
not external peer review or a formal memory-safety proof.

Inspected resolved bridge source SHA256:
`1908dd41bb9679bbb9fb1ebaa6d4ca5061d5c316b759dd43e600e3a63374c6ec`.

The single executor serializes construction, forward, parameter rebinding and
backward, including concurrent PyTorch autograd callbacks. Saved-tensor access
occurs before dispatch, retaining PyTorch version checks. Backward rebuilds the
tinygrad graph and constructs all VJPs before realization. The fork guard runs
before accessing the inherited executor. The isolated test subprocess avoids
mixing a main-thread tinygrad compiler/cache owner with the consumer worker.

CUDA source tensors are held while contiguous copies and explicit peer copies
complete. Primary-context allocation, pointer-context lookup, explicit private
buffer allocation, device synchronization and outer context restoration are
consistent by inspection. Promoted outputs are numerically cast before copying
the destination byte count. CPU outputs are copied into independent storage.
The seven checks cover FP16 promotion, realized-forward derivatives, saved
parameter version errors and four ordered sparse operators against retained
independent Torch references. Multi-GPU operation was not executed in this review.

Two lifetime findings were sent to the root for disposition:

1. `_torch_parameter_storage` replaces the entire pin tuple on each binding and
   clears it on a no-parameter call. A shared layer that first borrows CPU
   parameters and later binds only a subset can retain a tinygrad `from_blob`
   attribute whose original Torch owner is no longer pinned. Current consumer
   layers use fixed complete binding lists, but the public adapter permits this
   sequence. Keep owners by parameter name across partial rebindings, or enforce
   an immutable complete binding-name contract. A lifetime regression should
   exercise changed/subset bindings after releasing the earlier autograd graph.

2. `ctx.keep` grows on every retained-graph backward. It retains distinct upstream
   and contiguous Torch tensors until the forward graph is released. Each call
   has completed conversion before returning, and saved tensors already keep the
   original inputs alive, so per-call temporary pins or explicit cleanup can
   preserve storage lifetime without growth across `retain_graph=True` calls.

Root dispositions were subsequently inspected: a fixed parameter-name/order
contract is checked on the serialized worker before rebinding; named strong
pins retain all bound owners; per-call local pin lists replace `ctx.keep`.
Both findings are addressed in source. Existing linear checks now include a
second retained-graph VJP and changed-binding rejection.

The consumer's raw-area `_apply` change also retains original binary64 area
buffers before dtype transforms, then moves those original values to the new
device in binary64. Warmed model deepcopy excludes runtime layer caches.

No additional important context, numerical-cast, lifetime or callback-serialization
issue was found under the documented single-owner runtime contract. Runtime
verification must include the final fresh-process CPU/CUDA gates; this review
does not substitute for those results.
