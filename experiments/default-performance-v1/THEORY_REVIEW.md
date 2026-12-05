# Independent proof and certificate audit

2026-10-30. Reviewed the current default slice-and-dice theory section,
experiments/default-theory-v1/certify.py, both 80/140-digit JSON outputs,
and the imported directed-Decimal interval primitives. Read-only review;
no large computation, numerical derivative sampling or benchmark execution.

No blocking mathematical error found in the exact-canonical D1–D4 claims.
Independently re-derived the constant area Jacobian 4*A0/sqrt(3), the radial
bound 2*tan(c/2), angular derivative bound and inverse singular-value lower
bound. Uniform radial convergence supplies apex continuity without assuming
apex differentiability. Apex-edge agreement follows the shared radial law;
opposite-edge agreement follows the canonical reflection and complement
under reversed edge orientation. Convex spherical roots and the face
homeomorphisms justify inverse path integration. The Voronoi separation/fill
caps and normalized L/U inequalities are valid, including upper-cap saturation.
The explicit distinction between true nearest-site cells and unproved
all-level native fixed-ring Delaunay polygons is retained appropriately.

Exact rational Machin remainders enclose pi; radical operations and Decimal
sqrt widened by adjacent decimals preserve outward bounds. Cosine endpoint
monotonicity and rational alternating remainders are valid. The fixed 32-term
cosine enclosure is wide enough mathematically at any requested precision;
at the recorded 80/140 digits, rounding dominates its small remainder.
Both stored JSON source hashes match current inputs, and every 140-digit
stored interval is contained in its 80-digit interval.

Important reproducibility finding: the preexisting local-lattice certificate
experiments/proofs/check_intrinsic_masks.py pins old hex_a3.rs and
hex_geometry.rs hashes. Prepared-frame private-field/init changes invalidate
those pins despite leaving masks and adjacency unchanged. Root and theory
worker were notified to review the narrow diff and refresh current pins or
create a current companion, then rerun the lattice certificate. This task
has not edited historical proof files or refreshed pins itself.

Minor wording: independent_precision_recomputation means the same algorithm
at higher precision; it is not an independent implementation of the formulas.
