# Intrinsic candidate and bounded face cache: pre-measurement addendum

Recorded before intrinsic candidate timing and before face-cache implementation.

The original protocol explicitly measured `interpolating` geometry. Its
baseline, authalic intermediate and `final` phase remain that policy. Native
intrinsic geometry is the main current candidate and must also be measured;
never attribute changing metric policy to an implementation speedup.

Pre-cache intrinsic: run the identical whole/patch and supplementary suites
with `MBD_BENCH_GEOMETRY=intrinsic`. Pre-cache interpolating results are the
existing `native-final-all.jsonl` and supplement. After cache, run both
policies separately under `cache-interpolating` and `cache-intrinsic` labels.
All phases retain source manifests, seven samples/two warmups, and failures.

Source profiling identifies repeated triangle circumcenter and three strict
Delaunay checks when each incident cell constructs its boundary. Proposed
optimization: bounded, per-query, immutable-grid face geometry cache keyed by
(level,face), storing the exact existing circumcenter and minimum strict
Delaunay margin. Preserve arithmetic order and rejection conditions. Cache
capacity is at most twice the existing site budget; saturation recomputes
uncached and introduces no new resource error. No full-level validity or
new metric domain is assumed.

Time-independent TDD: a second same-cell boundary in the same query performs
zero additional face computations when cache fits. Check cold/warm center,
boundary, margin and area bits against an uncached reference using unchanged
formula/order; include every aperture, level-dependent face keys, saturated
cache, small/zero budgets and error behavior. Run full tests/release checks.
Compare policy-identical pre/post timings and outputs. GPU remains unused.
