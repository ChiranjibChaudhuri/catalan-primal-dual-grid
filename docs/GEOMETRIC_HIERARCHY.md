# Geometric hierarchy and model-equivalence requirements

The logical hierarchy API remains useful for index relationships. Area transfer
uses a distinct geometric API: `geometric-stencil L --relation parents|children`
or `NativeGrid::geometric_hierarchy_stencil`. Each output polygon is intersected
with every numerically resolved overlapping input cell at the adjacent level.
A connected convex-polygon flood includes complete input halos and can discover
several geometric parents even when the logical hierarchy has one parent.

Let A[c,f] be the fixed spherical area of coarse cell c intersected with fine
cell f. All exported areas use unit-sphere steradians. Both directions always
evaluate the same coarse-first clipping expression, so the corresponding f64
weights are identical. The CSR records A, full input/output areas, canonical
global ranks and compact local indices. Edges of area at most
2048*epsilon64*min(area_c,area_f) are treated as numerically unresolved contacts;
each row must close to its complete output area to relative tolerance2e-9.
These are checked f64 polygons, not exact-real intersection predicates.

For complete partitions in exact arithmetic, define

    R = diag(area_coarse)^(-1) A
    P = diag(area_fine)^(-1) A^T.

Then R1=1 and P1=1, area_coarse^T R = area_fine^T, and
diag(area_coarse) R = P^T diag(area_fine). Thus restriction preserves integrals
and P is R's adjoint under the respective area-weighted inner products. Jensen's
inequality also makes each mean transfer a contraction in its mass-weighted
L2 norm. None of these statements makes R/P inverses, an orthogonal wavelet
transform, or a proof that the native topological dual is globally Delaunay.
Finite arithmetic satisfies measured tolerances. Output patches have complete
rows but generally do not cover all inputs, so full-domain integral identities
must not be transferred to a cropped domain without its coverage accounting.

`GeometricTopology` validates the native JSON/pickle-free cache, row closure,
per-edge area bounds, column coverage, units, numerical contract and existing
forward/reverse allocation caps. `GeometricReduce` consumes that host object.
Its default available-data formula is

    Y_i = sum_j A_ij v_j X_j / sum_j A_ij v_j,

with zero when the denominator vanishes. Visibility is a boolean [batch,input]
tensor, or a [batch,input,channel] boolean mask for per-variable availability.
Each channel then has its own available-area denominator.
Hidden values are selected out before arithmetic, so hidden NaN/Inf
cannot contaminate outputs. `with_support` also returns the available fraction
sum_j A_ij v_j / full_output_area. Visible-source gradients accumulate over
every shared output using the bounded transpose gather. Visibility is fixed
for differentiation; no gradient through its discrete values is claimed.

`normalization="output_area"` instead divides by physical output area and
treats hidden contributions as zero. This is the fixed conservative operator
on fully visible complete grids. Renormalizing after missing observations
preserves constants over available data but does not preserve the original
full-field integral. Both meanings are explicit; they cannot be conflated.

## Reference-model composition and validation

The user additionally requires central-child and cyclic-slot ordering,
shared parameters, tied cyclic weights, **per-slot GELU before pooling** where
specified, and a separate **parameter-free parent-prefix mixture** for
Matryoshka exports. The reference is now pinned at
ChiranjibChaudhuri/dggs-embedding commit7b39b8c2131088859f466b3ca9a9cfcbdd6653f2;
ten Git source blobs were verified. The exact formulas and ordering were
ported from that source and checked against its actual PyTorch methods.
The user's reported ordered-filter error3.6e-7 is
reference context, not a new measurement of this branch.

`OrderedGeometry`, `DihedralNeighborConv`, `OrderedChildConv`,
`OrderedParentConv` and `ParentPrefixMixture` implement these operators.
Sixteen independent actual-source cases passed on CUDA, checking forward,
input gradients and every learned weight/bias gradient; maximum absolute
error1.91e-6, tolerance3e-5. Cases include variable ring sizes, hidden NaNs,
all-hidden bias behavior, per-edge masks and shared hierarchy inputs.
See [precise formulas, extensions and reproduction](../experiments/model-equivalence-v0.7/NOTES.md).

```python
from catalan_dggs_gpu import OrderedGeometry, OrderedChildConv
g = OrderedGeometry.from_native("target/release/mbd.exe", 3,
    relation="children", grid_args=["--family", "hex", "--hex-geometry", "intrinsic"])
layer = OrderedChildConv(g, 16, 32)
# x rows correspond exactly to g.input_ranks; visible is bool [batch,input].
y = layer(x, visible)
```

Every ordered factory (document, JSON, native and cache) applies the
central/cyclic permutation. An independent review reproduced a bypass in the
first implementation; the regression failed before the fix and now passes.
All geometric edges and their matching weights survive reordering.

`GeometricReduce(dtype="float64")` also supports a physical covariate stream:
weights are formed directly from binary64 areas and reductions/gradients use
FP64. Per-variable visibility can be applied before downstream preprocessing.
Neural model operators use FP32 accumulation; neither precision is an exact
real-arithmetic geometry claim.

The kernel bundle's composition speed is a separate benchmark. These are
tinygrad APIs, not an automatic PyTorch/autograd bridge or a port of the full
embedding model. The consumer repository remains unchanged. Its existing
three-parent/seven-child shapes need explicit adaptation for exceptional
geometric support. Current vanilla-HexConv paper application is a separate
controlled demonstration and cannot establish full consumer-model equivalence.
