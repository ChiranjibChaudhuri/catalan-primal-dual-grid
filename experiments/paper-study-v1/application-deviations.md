# Application execution notes

Recorded before restarting the first application fit on 2026-10-30.

No scientific protocol setting has changed. The first intrinsic/seed11 attempt
failed before its first optimizer step because the application read `loss.item()`
before `loss.backward()`. In tinygrad 0.14.0, materializing a chained `Tensor.call`
expression this way prunes earlier parameter nodes from automatic gradient
discovery. The one-, two-, and three-layer diagnostic retained under the ignored
`target/paper-study-cache` directory shows that the first layers receive no
automatic gradients after the scalar read, while explicit gradients remain
available. This limitation is also documented in the project's GPU hierarchy
operator documentation.

The application now backpropagates before reading the scalar loss. A small
three-layer CUDA regression requires finite gradients and optimizer updates for
every trainable parameter. The observed failed attempt remains in
`application-results.json`; the same grid and seed restart from their original
initialization. Architecture, batches, masks, splits, optimizer, learning rate,
epoch count, seeds, and selection rule are unchanged.

After the three intrinsic runs completed, the first legacy/seed11 attempt
failed after epoch1 with `CUDA_ERROR_INVALID_PTX` (CUDA status218). This failed
attempt and its completed epoch remain in the results. The retry starts the
same grid/seed from its original initialization. A diagnostic launcher under
the ignored cache captures the exact module bytes and CUDA driver's JIT error
log if module loading fails again. Capturing diagnostics changes no successful
kernel computation or scientific setting. Training wall times are diagnostic
elapsed times, not controlled performance measurements.

The unchanged diagnostic retry completed all three legacy fits, then failed
before H3/seed11 epoch1 with the same CUDA status218. The driver's stderr
reported `ptxas fatal: Memory allocation failure`; its exact 1,410-byte PTX
module is archived in `application-diagnostics/memory-failure-module.ptx`
(SHA256 `7611945279a06c5fade83ce2fd46af1f0148f2af2d884dc768df77d6357e1bfe`).
The process had previously been sampled at 8,028 MiB GPU memory use on the
8 GiB device; memory at the exact failure instant was not captured. A fresh
CUDA context loaded and executed those exact bytes successfully, producing
the expected reduction result exactly. This supports resource pressure rather
than malformed PTX, but does not isolate allocator retention from other driver
resource behavior. Captured failure metadata and fresh-context replay evidence
are retained beside the PTX, with no temperature data in those diagnostics.

A fresh process then completed all three H3 fits with the unchanged scientific
pipeline. All nine planned fits are complete and all three failed attempts are
retained. No cache database reset, model substitution, tuning, or numerical
pipeline change was used to obtain the completed results.

After these fits finished, the reproduction orchestrator was changed to
synchronize the device and free only unused allocator-cache buffers before
each independent fit. A CUDA regression confirms that live parameter values
and predictions remain exactly unchanged; the existing three-layer gradient
and SGD-update regression also passes. This resource housekeeping does not
change the architecture, numerical operations, random sequence, or protocol
settings. It was added after the reported fits; the exact trainer used for
those fits is archived as
`application-diagnostics/train_application.pre-cache-release.py`, and the
results distinguish executed-source hashes from current reproduction-source
hashes. No scientific rerun was needed for this post-run housekeeping change.
Final source bytes are recorded in the source manifest. Training elapsed times
remain uncontrolled diagnostics and are not operator performance measurements.
