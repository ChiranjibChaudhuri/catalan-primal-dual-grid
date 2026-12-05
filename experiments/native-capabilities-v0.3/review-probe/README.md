# Independent v0.3 centroid-guard review probe

This is sampled review evidence, not a complete level audit.

From the catalan-dggs repository root, run:

```powershell
cargo run --locked --quiet --manifest-path experiments/native-capabilities-v0.3/review-probe/Cargo.toml 2>&1 | Tee-Object -FilePath experiments/native-capabilities-v0.3/review-probe/probe_output.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

The final source uses the fallible first_moment API. The preserved successful run reports:

- 24 slender polygon cases rejected.
- Six axis-aligned regular tiny triangles accepted, through h=1e-160 (asserted in source).
- 3,200 native cell-metric query attempts succeeded with contained centroids.
- Zero geometry errors and zero metric failures.

The 3,200 attempts are 8 family configurations times 2 geometry-loop settings times 4 levels times 50 rank selections. They are not 3,200 unique zones: ranks can repeat on small levels, and Triangle is intentionally exercised twice because the two geometry-loop settings leave triangle geometry unchanged. Hex family configurations include apertures 3, 4, 7, 13 and grouped powers 3^2, 7^2, 13^2. Levels are 0, 1, 5, and the maximum supported level for the family. All grids use an icosahedral base and unit sphere.

Files: src/main.rs (probe), Cargo.toml/Cargo.lock (reproduction manifest/lock), probe_output.txt (captured output).
