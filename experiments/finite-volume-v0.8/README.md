Finite-volume geometry verification
===================================

This experiment measures the unit-sphere two-point finite-volume operator
`Lx_i = sum_j (dualLength_ij / centerDistance_ij) * (x_j - x_i) / area_i`
on native checked spherical duals. It compares native generator coordinate
samples `x`, `y`, and `z` with their spherical harmonic eigenvalue `-2`.

`y1-convergence.json` records area-weighted errors for aperture 4, levels 0–3,
for both supported metric policies. Rejected geometry is recorded as rejected;
no successful result is invented or replaced. Reported refinement orders are
measurements on these grids, not a guarantee for arbitrary meshes or levels.
The JSON records SHA256 values of the actual native source files and harness.

`sample-pentagon-patch.json` is a real one-output finite-volume document,
including native one-ring support. Active edge column `k` corresponds to
`topology.indices[i][k + 1]`; the unused pentagon column is zero. Areas are
steradians, lengths and center distances are radians, and `length/distance`
conductances are dimensionless. For a physical radius `R`, multiply the
unit-sphere operator by `1/R²`.

Shared dual vertices must match one-to-one within unit-chord tolerance
`256*epsilon + 1024*epsilon*centerDistanceRadians`, with exactly two vertices
adjacent in both polygon boundaries. Center and shared-edge distances must
exceed 32 times that tolerance. Ambiguous or unresolved pairs are rejected.
Native polygon checks remain responsible for local dual validity; these
exports do not claim a global or all-level Delaunay certificate.

Reproduce from the repository root:

```powershell
cargo run --release --manifest-path experiments/finite-volume-v0.8/Cargo.toml --target-dir target/finite-volume-measurement
```

Native invariant tests are in `tests/finite_volume.rs`: reciprocal edge bit
identity, positive active coefficients, zero pentagon padding, native area
agreement, constant preservation, mass conservation/adjointness, energy
dissipation, patch/full row identity, resource limits and invalid dual rejection.

`gpu-validation.json` and `gpu-cpu-validation.json` retain eleven tests on actual
CUDA sm_86 and CPU, with FP32 and FP64, raw logs and exact executed source hashes.
Independent long-double matrix references give CUDA maximum absolute errors
3.815e-6 (FP32) and 7.106e-15 (FP64) for the recorded forward/transposed cases.
Other checks cover flux adjoints, masks, physical scaling, patch equality and
changing-value/mask JIT replay. This measures correctness, not throughput.

```powershell
target/tinygrad-venv/Scripts/python.exe experiments/finite-volume-v0.8/gpu_validate.py --device CUDA
target/tinygrad-venv/Scripts/python.exe experiments/finite-volume-v0.8/gpu_validate.py --device CPU
```

Independent review found a finite but FP32-unrepresentable physical timestep at
radius1e22. The retained `gpu-dt-red.txt` records the regression before its fix;
positive underflow, overflow, FP64 control and CFL endpoint rounding are now
covered. See [the proofs and API contract](../../docs/FINITE_VOLUME.md).
