# Default slice-and-dice CPU performance protocol v1

Prospectively frozen 2026-10-30 before timed runs. Correctness/discovery/build
executions are not timing evidence. Amendments must be separate dated files.

## Systems and estimands

The native default is original 32-site Catalan root, aperture 4,
`H_L=Dual(M_s(R_4^L(P)))`, WGS84 authalic sphere, release Rust, one public
level and no root offset. Compare whole A4 level 4 (7682 cells) with actual
DGGAL 0.0.6 IVEA3H level 6 (7292 cells). Native has 5.3483% more cells;
report both batch time and time per cell, with actual reference/mean areas.
A secondary direct slice-and-dice aperture-3 level-5 control has exactly
7292 cells, but is a different hierarchy and is never labeled the default.
The two systems do not have identical polygons or cell orientation.

Native in-process Instant timings exclude startup; DGGAL uses the existing
separate isolated Python 3.11 environment (path given by `DGGAL_PYTHON`). Its public wrappers and direct
CFFI reused buffers are separate measurements. Direct CFFI retains Python
loop/call overhead. Ratios describe observed API batches on this host,
not pure geometry kernels, GPU performance or universal speed.

## Operations

Separate fresh grid construction (runtime/import excluded), enumeration,
logical neighbors/parents/children, centers and polygons (unit vectors and
WGS84; fresh native query versus warmed reused query), fixed point lookup,
one-ring support construction and serialization. Two warmups and seven
retained samples per operation; preserve every sample and error. No subtraction
of binding overhead. Summaries use median/min/max and per-cell medians.
Lookup uses 64 LCG points, seed 20261030, state=1664525*state+1013904223
mod 2^32, lat=-70+140*u then lon=-180+360*u.

Geometric parent intersection, sealed complete support export from an already
built stencil, and build-plus-export are separate native measurements on the
first 32 rank-selected whole cells and each bounded fine patch. Logical DGGAL
parents/children are not an overlap-area comparator: geometric export is N/A.
The profiling diagnostic times repeated direct root slice-and-dice evaluation
and fresh/reused centers separately. Optimization may move validated root
constants to immutable precomputed frames only if measured evidence warrants
it, and must retain exact floating-point output, errors, IDs and snapshots.

## Fine bounded workloads

Native A4 level 12 has 503316482 cells and approximately 1.0134 km2 mean area;
IVEA level 16 approximately 1.185 km2, with population/area disclosed. Never
materialize a whole fine level. Radius-three neighbor BFS uses a strict
256-zone visited cap and process timeout of 30 seconds per fine case. Cases:
ordinary (43.65,-79.38), seam (0,180), IVEA pentagon
(58.39714590743127,-168.79999999999993), and each grid's own first pentagon.
The pentagon orientation differs and own-pentagon cases are explicitly separate.
No DGGAL fine-pentagon bounding-box enumeration is permitted: an old archived
attempt exhausted approximately 14 GB and supplies no successful timing.
Native uses A4 level 12 for fine work; A3 control is only whole level 5.
Fine lookup reuses the same 64 global coordinates (not restricted to the patch).

## Execution, provenance and correctness

Use target/default-perf-check; build before timing. ROOT grants an exclusive
quiet CPU window after all builds; no GPU activity or concurrent compiler/test
work during that window. Record host/OS/CPU, runtimes, git status, all source
SHA256 hashes before/after build and measurement, protocol hash, binary hash,
and quiet-window grant. Preserve baseline and failures under fresh labels;
refuse to overwrite result files. Exact correctness fingerprints cover all
whole-cell center and polygon f64 bits, areas, ordered neighbors, text IDs,
point lookup ranks and the selected fine patches. Run before/after optimization.
Historical analytic slice_dice_inverse semantics remain independently tested.

If an optimization is attempted, keep the original source copy, a prospective
addendum before optimized timings, focused equivalence tests and full suite
verification. Finite correctness checks do not prove global Delaunay validity.
Report failures and workload limits without omitting slow samples or replacing
unsuccessful cases. Archives under ivea3h-performance-v0.8 remain unchanged.
