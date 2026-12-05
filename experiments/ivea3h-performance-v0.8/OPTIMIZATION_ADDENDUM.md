# Pre-optimization addendum

Recorded after baseline measurement and before optimized implementation.

Native whole and fine-patch baselines are preserved in `raw/native-whole.jsonl`
and `raw/native-patch.jsonl`, with source manifests. Historical geographic
implementation is retained as `geographic-baseline.rs`.

Profiling by independent operation found WGS84 conversion dominant. At 7292
cells, warm unit-vector centers took 0.490 ms versus 43.190 ms after WGS84
conversion; unit-vector polygons 58.816 ms versus converted polygons 459.353
ms. Source evaluation uses 60 inverse-authalic bisections per coordinate.
Proposed fix: safeguarded Newton inverse of the same stable forward mapping,
with analytic derivative and bracket fallback. Preserve E2, forward mapping,
coordinate contract, geometry and IDs. Verify against dense round trips,
historical bisection, exact/near poles and dateline axes. Test evaluation
counts independently of wall-clock noise. Reuse the original benchmark.

At 812 cells complete geometric support export measured 62.950 ms versus
29.361 ms core build. Root agent owns that separate optimization; preserve
the distinction and record both source changes in optimized provenance.

DGGAL 0.0.6 first-pentagon fine bbox enumeration did not return. The process
eventually exited with parent exit code 1 and empty stderr. During the failed
attempt its observed working set was 14,356,815,872 bytes and CPU time 99.98 s.
No valid timing sample was emitted for that operation; raw output ends at
the pentagon patch declaration. Do not rerun that unbounded enumeration.
Ordinary and seam bbox patches completed with 34 and 45 cells; native
counterparts completed with 29 and 38. Their partitions and actual areas
differ despite equal global populations.

Supplementary safe topology patch: same geographic seed coordinates in
both grids, radius=3 neighbor BFS with hard cap 256 visited zones. Use
Toronto, seam and the recorded IVEA3H first-pentagon center
(58.39714590743127,-168.79999999999993). Hard subprocess time limit 30 s.
This is a matched hop/coordinate workload; achieved counts and covered
physical areas differ. It is not a matched geographic partition. Keep
these supplementary rows separate from the original baseline protocol.
