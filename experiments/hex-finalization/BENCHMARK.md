# Local paired timing diagnostics

Median of three repeats on this workstation; 256 cold area queries or 64 cold point lookups per repeat. The base lookup is warmed before timing, so preprocessing is excluded. No CPU affinity or workload isolation was imposed. These numbers are descriptive local diagnostics, not an external implementation comparison.

| Aperture | Level | Policy | Area query (µs) | Point lookup (µs) | Mean evaluated sites / area |
|---|---:|---|---:|---:|---:|
| 3 | 2 | Interpolating | 7.00 | 11.83 | 23.4 |
| 3 | 6 | Interpolating | 27.57 | 41.40 | 40.5 |
| 3 | 8 | Interpolating | 31.80 | 51.47 | 48.0 |
| 3 | 2 | Intrinsic | 3.41 | 7.07 | 13.0 |
| 3 | 6 | Intrinsic | 10.49 | 29.44 | 13.0 |
| 3 | 8 | Intrinsic | 16.94 | 54.08 | 13.0 |
| 4 | 2 | Interpolating | 18.78 | 32.58 | 20.7 |
| 4 | 6 | Interpolating | 67.67 | 154.14 | 30.9 |
| 4 | 8 | Interpolating | 83.91 | 209.49 | 35.8 |
| 4 | 2 | Intrinsic | 13.11 | 25.46 | 13.0 |
| 4 | 6 | Intrinsic | 42.97 | 117.09 | 13.0 |
| 4 | 8 | Intrinsic | 61.93 | 177.32 | 13.0 |
| 7 | 2 | Interpolating | 7.90 | 13.58 | 23.5 |
| 7 | 6 | Interpolating | 23.31 | 43.79 | 39.7 |
| 7 | 8 | Interpolating | 27.28 | 64.32 | 47.4 |
| 7 | 2 | Intrinsic | 4.74 | 11.21 | 13.0 |
| 7 | 6 | Intrinsic | 10.31 | 37.33 | 13.0 |
| 7 | 8 | Intrinsic | 11.66 | 49.44 | 13.0 |
| 13 | 2 | Interpolating | 8.21 | 14.78 | 22.6 |
| 13 | 6 | Interpolating | 17.18 | 42.34 | 37.6 |
| 13 | 8 | Interpolating | 22.26 | 63.21 | 44.9 |
| 13 | 2 | Intrinsic | 4.98 | 13.21 | 13.0 |
| 13 | 6 | Intrinsic | 8.42 | 37.55 | 13.0 |
| 13 | 8 | Intrinsic | 9.75 | 55.93 | 13.0 |
