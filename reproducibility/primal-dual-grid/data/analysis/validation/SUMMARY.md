# Complete-population validation for Paper A (2026-12-04)

## Reproduce (from the repo root)
```
cargo build --offline --release --manifest-path reproducibility/primal-dual-grid/data/analysis/validation/Cargo.toml --target-dir target/primal-reference-check
./target/primal-reference-check/release/catalan-primal-dual-reference.exe reproducibility/primal-dual-grid/data/analysis/validation/raw
python -I reproducibility/primal-dual-grid/data/analysis/validation/verify.py
```
- `raw/` (123 MB) is regenerable and gitignored. `results.json` holds the sha256 of every raw file, every script and the geometry sources.
- Exports take 2.4 s. Verification takes 90 s (Python 3.13, NumPy, SciPy 1.15.3).

## Independence
The independent reference shares no code with the Rust implementation:
- **Seed:** convex hulls of golden-ratio icosahedron vertices and normalized face centres.
- **Sites:** exact integer enumeration of the lattice α_a^{-w} Z[ω] in each counterclockwise face chart. No Rust masks or chart continuation are used.
- **Map:** 60-step bisection of the slice-and-dice area conditions. The Rust closed-form inverse is not used.
- **Cells:** SciPy `SphericalVoronoi`.

It is an extension of `experiments/primal-dual-v0.9`. That earlier experiment had an independent site reference for A4 only and stopped at A4 L4 and A3/A7/A13 L2.

## Results: 21 complete configurations, 258,192 zones
Configurations: A4 L0–6, A3 L0–5, A7 L0–3, A13 L0–3.

- **Counts:** 30a^w + 2 in every configuration.
- **Degrees:** exactly 12 pentagons, the rest hexagons. Native degrees equal the independent Voronoi degrees.
- **Adjacency:** 0 neighbor mismatches against the independent Voronoi adjacency.
- **Native area failures:** 0.
- **Sites:** independent and native sites agree to ≤ 6.08e-16 chord in all 21 configurations.
  - The **mirror** construction does *not* match for A7 and A13 (8.4e-3 to 1.1e-1). This confirms the chirality convention: counterclockwise faces seen from outside.
  - A3 and A4 are achiral, so both orientations match.
- **Areas:**
  - Max per-zone native vs independent-Voronoi area discrepancy: 4.86e-15 sr.
  - Independent area closure |Σ − 4π| ≤ 2.92e-12 sr.
- **Persistence:** retained sites are bit-identical across every successive level (max residual 0.0).

## Area variation is set by the 12 pentagons

Observed CV against the floor √(12/(N−12))·(1 − b_L), with b_L the mean normalized pentagon area. The ratio is 1.05–1.12 at every aperture and level ≥ 1.

| a | L | N | CV % | pentagon floor % | ratio | hexagon-only CV % | hex min / max | IPQ hex mean / min | IPQ pent | centroid offset / cap radius, mean / max |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 4 | 7,682 | 0.463054 | 0.432329 | 1.071 | 0.16597 | 0.9829 / 1.0048 | 0.8997 / 0.8941 | 0.8649 | 0.0030 / 0.0183 |
| 4 | 5 | 30,722 | 0.231897 | 0.216465 | 1.071 | 0.08319 | 0.9827 / 1.0046 | 0.8996 / 0.8938 | 0.8648 | 0.0016 / 0.0184 |
| 4 | 6 | 122,882 | 0.115992 | 0.108270 | 1.071 | 0.04162 | 0.9826 / 1.0045 | 0.8996 / 0.8934 | 0.8648 | 0.0008 / 0.0185 |
| 3 | 5 | 7,292 | 0.581914 | 0.553124 | 1.052 | 0.18088 | 0.9822 / 1.0065 | 0.9002 / 0.8955 | 0.8649 | 0.0035 / 0.0370 |
| 7 | 3 | 10,292 | 0.415250 | 0.383798 | 1.082 | 0.15860 | 0.9813 / 1.0045 | 0.8997 / 0.8942 | 0.8649 | 0.0026 / 0.0186 |
| 13 | 3 | 65,912 | 0.197563 | 0.176701 | 1.118 | 0.08837 | 0.9775 / 1.0087 | 0.8999 / 0.8945 | 0.8648 | 0.0012 / 0.0246 |

The full per-level table is in `results.json`.

- A4 CV halves exactly per level from L3 on: 0.920 → 0.463 → 0.232 → 0.116%.
- A4 pentagon area b_L: 0.890700 (L4) → 0.890494 (L5) → 0.890443 (L6), approaching the certified b_∞ ∈ [0.8904257, 0.8904258]. b_L4 matches the certified value exactly.
- A3 pentagon area alternates with level parity (≈0.864–0.866 at odd L, ≈0.891–0.898 at even L ≥ 2). The A3 lattice rotates by 30° per level.
- Hexagon-only CV is about 2.8× smaller than the full CV; all hexagons lie within [0.977, 1.009].
- The site–centroid offset is small: mean 0.08% of the equal-area cap radius at A4 L6, falling with level. The grid is close to centroidal without any Lloyd iteration. This is observed, not proved.

## Scope
These are floating-point (binary64) checks on finite domains. The all-level statements are Theorems 1–5 and the v2 certificate (`../recert/`). The pentagon floor is certified for A4 only (exact b_L); for A3, A7 and A13 the floor here uses the measured b_L.
