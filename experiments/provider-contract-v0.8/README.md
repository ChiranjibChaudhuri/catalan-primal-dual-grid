# Embedding provider contract and verification

This stage implements the five provider dependencies requested by the embedding
repository, then extends the native geometry/operator layer. Its training and
model pipeline is unchanged.

| Requirement | Implementation |
|---|---|
| Every geometric intersection and fixed area | Existing geometric CSR retained; complete fine/coarse patch dependency closure |
| Central/side, cyclic and stable parent order | Physical child roles and cyclic metadata retained; separate ascending-rank parent execution |
| Area/mask/gradient/prefix GPU mathematics | Existing source-verified kernels reused; exact domain gathers and fixed learned parent capacity |
| Complete support and halo IDs | Native factory provenance, output/column coverage and checked host metadata |
| Historical fingerprint compatibility | Exact-bit configuration snapshots; literal historical IDs replay in native Rust and WASM |

Read [the handoff guide](../../docs/EMBEDDING_PROVIDER.md) and
[stable ID scope](../../docs/STABLE_IDS.md). `identity/` contains reproducible
native/WASM drift and snapshot replay evidence. No Linux execution is claimed.

`verification/` contains captured test output and a source-at-capture manifest.
Final native checks use all targets and all features. The normally ignored
65,612-cell/30,000-lookup stress test was also run explicitly in release mode.
The full Python suite runs on the pinned tinygrad environment with actual CUDA
selected for the ordered model, provider composition and finite volumes.
Some host and CPU-specific cases intentionally remain CPU operations.

Reproduce from the repository root:

```powershell
cargo fmt --check
cargo test --all-targets --all-features
cargo clippy --all-targets --all-features -- -D warnings
cargo test --release --test stress -- --ignored
$env:PYTHONPATH='gpu'
$env:MODEL_TEST_DEVICE='CUDA'
$env:PROVIDER_TEST_DEVICE='CUDA'
$env:FV_TEST_DEVICE='CUDA'
target/tinygrad-venv/Scripts/python.exe -m unittest discover -s gpu/tests -p 'test_*.py' -v
python experiments/provider-contract-v0.8/identity/reproduce.py
```

Source-only host loading is also tested in subprocesses that assert tinygrad
has not been imported. The example `gpu/examples/provider_patch.py` was executed
on CPU with the intrinsic-k0 snapshot: two core cells, eleven fine inputs,
nine halo cells and two coarse cells; outputs and input gradients were finite.

Independent review found and closed:

- Parent/child documents could disagree on same-cell masses or reciprocal
  overlaps. Both now agree exactly over their common physical domains.
- Unsupported neighbor order could reach the cyclic kernel. Provider imports
  now require the native cyclic marker.
- Grouped aperture/level combinations could exceed native constructor or u64
  face domains. Host imports enforce those limits and core level<=30.
- Preliminary native exports did not honor custom snapshot caps. They now do
  so before spawning the executable.
- An extreme-radius FP32 diffusion timestep could overflow or underflow at cast.
  Its regression and one-sided CFL rounding are captured in the separate
  [finite-volume evidence](../finite-volume-v0.8/README.md).

`provider-review-red.txt` records seven failing adversarial checks before the
provider fixes, and `provider-review-green.txt` records their passing test groups.
`gpu-integration-red.txt` retains the first full-suite integration failure: a
synthetic cropped gradient fixture retained a stale whole-grid support claim.
The fixture now asserts its rejection, removes that certificate and runs the
original mixed-precision gradient check as an uncertified synthetic topology.
The final full-suite log records the integrated result.

Performance is a separate experiment: the
[IVEA3H comparison](../ivea3h-performance-v0.8/SUMMARY.md) retains all warmups,
samples, failures, policy-separated phases and source hashes. The
[finite-volume experiment](../finite-volume-v0.8/README.md) includes positive
geometry coefficients, analytical identities and measured harmonic errors.
Older versioned research archives are unchanged.
