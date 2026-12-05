# Exact-real default-map certificate

The canonical pentakis seed is refined in its unit-equilateral abstract
metric and mapped once by the vertex-oriented slice-and-dice inverse.
The accompanying theory note (not included in this repository) proves face area
Jacobian, seam compatibility, global homeomorphism, uniform metric bounds,
and all-level noncollapse of true nearest-site Voronoi areas.

`certify.py` outward-rounds conservative closed-form constants; it never
substitutes sampled derivative maxima. It reuses the previously reviewed
standard-library Decimal interval primitives and recomputes all constants at
140 digits. Exact rational Machin and alternating cosine remainder bounds
control the transcendental values. Stored decimal endpoints are bounds, not
binary64 measurements.

```powershell
python experiments/default-theory-v1/certify.py
python experiments/default-theory-v1/certify.py --precision 140 --output experiments/default-theory-v1/map-constants-140.json
python experiments/default-theory-v1/check_current_masks.py
```

This certificate concerns exact canonical geometry. Native Gram checks have
a tolerance and do not establish exact congruence of arbitrary perturbed
inputs. Finite-precision query error, every-level native Delaunay validity,
equal-area Voronoi cells, and minimum achievable CV are not certified.
The old normalized-affine certificate applies to its historical geometry
policy and is preserved unchanged. The present constants are intentionally
loose noncollapse bounds and must not be interpreted as measured extrema.

A companion theory note (not included in this repository) proves that
ideal true-Voronoi population CV tends to zero. Constant-Jacobian local
lattice limits, seam-collar counting and the uniform area bounds supply the
argument. It gives no rate, extrema-to-one or native every-level theorem.
The root worker separately audited the full proof; the decision and scope
were recorded in an internal proof-review checklist (not included).

`MASK_SOURCE_REVIEW.md` reviews the complete change from the original mask
certificate's pinned commit to current Rust sources. A companion exact run
retains the frozen reconstruction and old pins, supplies reviewed current
pins, and records all 27 similarities, 243 adjacency cases and 243
birth-corner identities in `current-mask-certificate.json`.
