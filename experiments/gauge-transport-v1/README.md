# Tangent transport and spin-one verification

The implementation exports complete native one-rings with unit centers,
oriented tangent frames, shortest-great-circle transport matrices and a frame
identity distinct from the geometry configuration. Reciprocal slots use exact
transposes; pentagon padding is zero. `TransportTopology` validates geometry,
support, cache limits, integrity and frame changes. `GaugeVectorConv` combines
self and visible transported means with shared complex channel matrices and
an optional smooth scalar norm gate. The mathematical claim is local SO(2)
frame covariance, not an SO(3) CNN.

`default-l0.json` and `default-l1.json` are actual native CLI exports. The four
Rust integration tests passed on levels 0/1, including pentagons, hexagons,
poles, exact reciprocity, nonzero spherical triangle holonomy, bounded fine
halos, resource rejection and sealed geometry mutations. Native compile RED
and GREEN logs are retained. The root later reported its final native gate:
226 all-feature tests passed, one ignored, strict clippy and format checks green.
The root separately executed that ignored release stress check: one passed in
1.80 seconds, covering 65,612 cells and 30,000 point queries.

Host cache/regauge tests passed, including the byte-cap RED/GREEN cycle.
The initial CPU suite passed four tests; review then found that one covariance
test constructed VJPs after forward realization. The root corrected the test
ordering and added nonzero-gradient assertions. Final CPU/CUDA results must
come from the corrected tests and supersede that earlier coverage claim.
The corrected final CUDA suite passed 4/4 in 8.24 seconds; the actual retained log
is `raw/cuda-gauge.log`. It includes nonzero covariance derivatives, finite
differences, hidden-NaN masks and replay. The previous warning-producing run
remains in `raw/cuda-gauge-before-warning-fix.log`; the final run used runtime
warnings as errors and passed. The gate requires a positive normal finite FP32
epsilon, preventing underflow to zero. The GPU worker's broader fresh-process
gate passed 113 tests across 15 modules plus the seven nested bridge checks.

See [the API guide](../../docs/GAUGE_TRANSPORT.md),
[independent bridge review](BRIDGE_REVIEW.md), and the `raw/` logs. The review
identified parameter-owner lifetime and retained-graph pin accumulation issues
in the separate Torch adapter; the root's named pins, fixed-binding contract
and per-call temporary pins address both in source. Full consumer verification
is recorded separately in the sibling embedding repository.
