# Current finite-level comparison

All cells, including twelve pentagons. CV is population standard deviation divided by mean. Ratios use ideal area 4Ï€/N. Within each aperture and level, the two policies have identical counts.

| Aperture | Level | Cells | Policy | CV (%) | Minimum / ideal | Maximum / ideal |
|---|---:|---:|---|---:|---:|---:|
| 3 | 3 | 207,362 | legacy | 0.81994 | 0.5920450 | 1.0436496 |
| 3 | 3 | 207,362 | intrinsic | 0.54293 | 0.7769987 | 1.0338525 |
| 4 | 2 | 122,882 | legacy | 0.50868 | 0.8905545 | 1.0337202 |
| 4 | 2 | 122,882 | intrinsic | 0.50888 | 0.8903758 | 1.0337714 |
| 7 | 2 | 376,322 | legacy | 0.62519 | 0.7067913 | 1.0378328 |
| 7 | 2 | 376,322 | intrinsic | 0.56062 | 0.7861880 | 1.0338700 |
| 13 | 1 | 99,842 | legacy | 0.50129 | 0.8119638 | 1.0246264 |
| 13 | 1 | 99,842 | intrinsic | 0.50129 | 0.8119638 | 1.0246264 |

These levels are different between aperture families; the table is a paired policy comparison, not a claim of equal-resolution superiority between apertures.

# Deep paired samples

Three fixed seeds Ã— 2,000 IDs with replacement per population. These CVs and ranges are sample descriptions, not full-population bounds. Every query succeeded.

| Aperture | Level | Legacy sample CV (%) | Intrinsic sample CV (%) |
|---|---:|---:|---:|
| 3 | 4 | 0.78297 | 0.58590 |
| 3 | 6 | 0.84467 | 0.63856 |
| 3 | 8 | 0.84656 | 0.67907 |
| 4 | 4 | 0.61168 | 0.61219 |
| 4 | 6 | 0.61204 | 0.61257 |
| 4 | 8 | 0.60477 | 0.60505 |
| 7 | 4 | 0.80890 | 0.66481 |
| 7 | 6 | 0.62512 | 0.67137 |
| 7 | 8 | 0.79708 | 0.62424 |
| 13 | 4 | 0.60960 | 0.64336 |
| 13 | 6 | 0.68723 | 0.64681 |
| 13 | 8 | 0.65471 | 0.67776 |

# Validation coverage

- 174 complete configurations; 5,065,128 cell observations (including repeated level-zero grids).
- 78 complete intrinsic configurations; 2,294,976 intrinsic cell observations.
- 216,000 deeper sample observations across all three methods.
- 140,712 targeted inherited-lineage queries per method through level eight; final intrinsic errors: zero; rejected radius-calibration errors: 1,440.
- 36 independent SciPy/Qhull mesh matches; 682,902 independent cell-area comparisons.
- Largest independent relative area difference: 3.33e-11.
- Largest measured complete area closure error: 1.91e-12 steradians.

The accepted intrinsic method is not uniformly best in sample CV for every aperture/level. Its main demonstrated improvement is removal of the legacy exponential pentagon contraction and improved tested defect tails, while retaining analytical sparse geometry.
