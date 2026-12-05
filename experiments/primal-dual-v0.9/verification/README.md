# Default-system integration checks

These records test the new public default in addition to the independent
geometry experiment in the parent directory. `default-configuration.json`
records its exact root mesh bits, versioned metric and stable configuration ID.

The complete native all-target/all-feature suite and strict Clippy cover the new
policy, factories, CLI selection, legacy recipe compatibility, exact snapshots,
all previous kernels and paper-reproduction checks. The release executable is
rebuilt and checked for its default count/CV, a complete new-default finite-volume
table and the unchanged historical interpolating-k2 fingerprint.

The full Python suite selects actual CUDA for the model, provider, finite-volume
and new-default kernels. Tests tied to historical coordinate/count fixtures now
name their historical recipe explicitly. Their numerical assertions and old
fixture data are unchanged.

Independent review strengthened the new ordered composition test with finite
outputs/all-gradients and exact zero hidden-input gradients. The full CUDA run
had already imported that test module, so its final four-test module was rerun
separately; both logs are retained. The extra assertions supplement the whole/
patch output, shared-feature and every learned-parameter gradient comparison.
Partial visibility, hidden NaNs, all-hidden rows and FP64 physical transfers are
included. The consumer training repository remains unchanged.

Reproduce from the repository root:

```powershell
cargo fmt --check
cargo test --all-targets --all-features
cargo clippy --all-targets --all-features -- -D warnings
cargo build --release --bin mbd
$env:PYTHONPATH='gpu'
$env:MODEL_TEST_DEVICE='CUDA'
$env:PROVIDER_TEST_DEVICE='CUDA'
$env:FV_TEST_DEVICE='CUDA'
$env:PRIMAL_TEST_DEVICE='CUDA'
target/tinygrad-venv/Scripts/python.exe -m unittest discover -s gpu/tests -p 'test_*.py' -v
target/tinygrad-venv/Scripts/python.exe -m unittest gpu.tests.test_primal_provider -v
python experiments/primal-dual-v0.9/verify_reference.py
```

Capture paths are specified in `../capture_verification.py`. That script checks
explicit success records and archives logs with source-at-capture hashes; it
does not run tests or establish execution from arbitrary claimed results.
New-policy native and host snapshot tests do not establish new-policy WASM or
Linux execution. The old three historical fixtures' WASM evidence remains
separate and unchanged.
