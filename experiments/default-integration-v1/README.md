# Default native-provider integration evidence

`collect.py` collects executed native, bridge and private-consumer results.
`summary.json` pins source hashes, the exact default configuration and the
private consumer's full pytest-log hash. Private model/data sources and the
stored-geodata test log are referenced by hash, not copied into this repository.

`consumer-model-cuda.json` verifies the actual existing pilot with the native
provider in two bounded domains: the complete 122-cell level and a cropped
two-target level-3 graph with extended residual support. It compares outputs,
input derivatives and every used parameter derivative between Torch and the
tinygrad-backed Torch path, checks hidden derivatives, and executes the existing
SIGReg/predictor/AdamW/EMA composition on deterministic synthetic features.
Its public-model timings include runtime-worker dispatch, device copies,
synchronization and backward recomputation. They are separate from the
standalone matched-operator study and use only two warmups/five samples.

The runtime tests exposed real integration defects before acceptance:

- Differentiating a realized tinygrad graph lost gradient paths. Backward now
  reconstructs from version-checked saved Torch inputs before making VJPs.
- Promoted outputs required numerical dtype conversion before a CUDA byte copy.
- Empty tensors required actual allocation; cached allocations required an
  explicit driver context on a CUDA autograd thread.
- tinygrad's process-global compiler cache was thread-affine. One dedicated
  worker now owns construction, forward and backward, without runtime patches.
- Review found borrowed-parameter lifetime and repeated-VJP retention hazards.
  Binding names/order are fixed, parameter owners are pinned by name and
  temporary storage is local to each call.

Logs named `initial-worker` predate the final lifetime/retained-VJP guards and
serve as the successful intermediate CUDA proof. The final isolated bridge
suite and full consumer gate cover the final code. Failed attempts remain in
the evidence rather than being overwritten. This is bounded integration and
testing, not a trained global model, production raster extraction, or a claim
of downstream prediction accuracy.

The all-features native suite has 226 passing tests and one default-ignored
stress case. That stress case was also explicitly executed and passed on
65,612 cells and 30,000 sampled queries. The full private consumer CUDA suite
and a separate lazy-initialization CPU-tinygrad→Torch-CUDA regression are
recorded by their exact logs/hashes. After switching from the stress build
back to the normal release features, the binary hash changed; the current
release received a separate seven-test provider/model check. Timing records
retain the SHA of their historical executed binary. Rebuilding a binary is
not assumed to reproduce identical bytes.
