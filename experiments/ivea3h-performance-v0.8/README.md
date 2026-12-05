# IVEA3H/native geometry and topology experiment

Read [SUMMARY.md](SUMMARY.md) for the combined results, with the intrinsic
candidate and final quiet subset first. [FACE_CACHE_RESULTS.md](FACE_CACHE_RESULTS.md)
contains that candidate/cache section alone. `timing-summary.csv` contains
every timing group, including min/max and errors. `raw/` retains every
sample, warmup, error and source/runtime manifest.

All measurements are CPU and in-process. Native is optimized Rust; IVEA is
installed DGGAL 0.0.6 in the existing TerraCube Python 3.11 environment.
Direct CFFI buffers and the public wrapper are recorded separately. No
DGGAL dependency was added to the native package. Construction timings
create fresh grid objects after runtime/module setup; process import and
startup are excluded. Per-query timings never include native CLI startup.
The actual DGGAL `dgg.exe` CLI was found and its help inspected, but no CLI
performance ratios are presented.

The original [PROTOCOL.md](PROTOCOL.md) was locked before measurement.
[OPTIMIZATION_ADDENDUM.md](OPTIMIZATION_ADDENDUM.md) precedes inverse-authalic
optimization and the safe disk supplement. [FACE_CACHE_ADDENDUM.md](FACE_CACHE_ADDENDUM.md)
precedes intrinsic measurements/cache implementation. [QUIET_SUBSET_ADDENDUM.md](QUIET_SUBSET_ADDENDUM.md)
precedes the final controlled subset.

From the repository root, a new labeled native run uses:

```powershell
python experiments/ivea3h-performance-v0.8/run_native.py all my-intrinsic intrinsic
python experiments/ivea3h-performance-v0.8/run_native.py supplement my-intrinsic intrinsic
python experiments/ivea3h-performance-v0.8/run_native.py quiet my-quiet intrinsic
```

Use a fresh label to preserve earlier files. The runner builds release code
in `target/performance-check`, records source hashes before/after compilation
and after measurement, and rejects source changes during compilation.
`interpolating` is the other explicit metric argument. The private native
query cache is enabled by `HexQuery::new`; no benchmark-only production
toggle or runtime dependency exists.

The comparator's existing interpreter is:

```text
C:/Users/Chiranjib Chaudhuri/Documents/Chiranjib/TerraCube_DGGS/ivea3h_venv/Scripts/python.exe
```

Run `dggal_benchmark.py quiet` with it for the bounded low-level subset.
`run_dggal_bounded.py` runs the safe radius-three supplemental BFS with a
30-second process-tree timeout and a 256-zone visited cap. The original
IVEA fine-pentagon bbox process failed during enumeration without a timing
sample; its raw declaration and observed memory/exit data are retained in
`raw/dggal-pentagon-failure.json`. That unbounded bbox is excluded from the
current reproduction script. The ordinary/seam bboxes and whole levels
remain the original bounded successful workloads.

Historical native phase names:

| Files | Meaning |
|---|---|
| `native-whole`, `native-patch` | Original interpolating baseline |
| `native-authalic-all` | Inverse-authalic intermediate; support changes in progress |
| `native-final-all` | Authalic plus sealed support, before face cache, interpolating |
| `native-pre-cache-intrinsic-all` | Intrinsic before face cache |
| `native-cache-interpolating-all`, `native-cache-intrinsic-all` | Policy-separated after-cache complete runs |
| `native-quiet-*-quiet`, `dggal-quiet` | One final quiet subset |

The separate supplement files use the same phase names. Existing baseline
source copies are `geographic-baseline.rs` and `hex-metric-pre-cache.rs`;
they are historical artifacts and are not compiled into the supported crate.

To regenerate the reports from retained files:

```powershell
python experiments/ivea3h-performance-v0.8/summarize.py cache-interpolating
python experiments/ivea3h-performance-v0.8/summarize_cache.py
python experiments/ivea3h-performance-v0.8/check_patch_geometry.py
```

`output-invariance.json` compares the original interpolation stage with the
later same-policy stage. `cache-output-invariance.json` checks selected
ranks, unit-vector center/polygon summaries and point lookup checksums
before/after caching in both policies. Exact per-vertex/margin/area bits
are independently checked in the Rust unit suite.

Verification logs record full release tests (191 passed, one ignored), the
explicit ignored release stress test (passed), strict all-target clippy,
and the face-cache RED/GREEN cycle. Earlier failed lint/binding attempts
remain preserved. No commits, pushes, installation or GPU runs were made
by this experiment.
