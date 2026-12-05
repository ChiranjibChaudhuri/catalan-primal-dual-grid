# Algebraic contracts and numerical limits

These arguments justify the integer constructions. They do not constitute
a formal verification of the Rust program or its floating point predicates.

## BIM cells

Put r=2^w. A valid cell has 0<=a,b,c<r and sum 2r-2 or 2r-1. With
x=(1-alpha)r, y=(1-beta)r, z=(1-gamma)r, x+y+z=2r.
The sum of floors is 2r-2, 2r-1 or 2r. The last case is a lattice
vertex; decrementing a nonboundary coordinate selects an incident cell.
The paper's c-then-b choice is retained. On a base boundary, a floor value
r saturates to r-1, selecting the inside row. At a base corner both zero
barycentric components saturate, yielding the unique corner triangle.

For sum 2r-2 the local fractional coordinates sum to two, giving numerator
vertices

    (r-a, r-b-1, r-c-1),
    (r-a-1, r-b, r-c-1),
    (r-a-1, r-b-1, r-c).

For sum 2r-1 the fractional coordinates sum to one, giving

    (r-a-1, r-b, r-c),
    (r-a, r-b-1, r-c),
    (r-a, r-b, r-c-1).

The numerator sum is r, each component is nonnegative, the winding is
counter-clockwise, and every triangle has planar area 1/r² times its base
triangle. The rows enumerate r² cells. Exact rational inputs evaluate floor
using integer division with a u128 product; no trigonometry or rounding is
involved. Conversion of these binary-denominator vertices to f64 is exact
at the supported resolutions.

## Triangle hierarchy

Let d=2(a,b,c). For an aligned cell the children are d plus
(0,1,1), (1,0,1), (1,1,0), (1,1,1). For a reversed cell they are d plus
(1,0,0), (0,1,0), (0,0,1), (0,0,0). The resulting vertex sets are the
three corner triangles and central triangle of a midpoint split.
Their interiors are disjoint and their union is the parent. Every offset
component is zero or one, so componentwise division by two recovers the
parent exactly. No coordinate approximation is needed for these operations.

## Triangle neighbors

Aligned cells increment one coordinate; reversed cells decrement one.
The common vertices are unchanged in the lattice formulas. An increment
that would reach r crosses a base boundary. The opposite coordinate stays
r-1 in the target face; the remaining coordinates follow the two shared
global vertex IDs. This is a permutation of a,b,c. Reversing the traversal
applies its inverse, proving reciprocity, independently of a mesh's local
face numbering or vertex-frame rotation.

## Projection and lookup

For face normal n=(b-a)x(c-a), radial projection is
q=p (a.n)/(p.n), requiring p.n>0. The inverse direction is q/|q|.
Any line in the face and the origin determine a plane. Its intersection
with the unit sphere is a great circle, so planar cell sides project to
geodesic arcs.

For candidate insertion choose a unit cap center s and rho such that every
base vertex satisfies s.v>=cos(rho)>0. A face point is a normalized positive
linear combination of its vertices. Its dot product with s is at least
cos(rho), since the norm of the unnormalized convex combination is <=1.
Thus the cap contains the complete spherical triangle. Its latitude bounds
are latitude(s)+/-rho. If it misses both poles, its longitude half-width is
asin(sin(rho)/cos(latitude(s))). Pole-containing or broader faces receive
all longitudes. Intervals wrap across +/-pi. Bucket insertion uses these
bounds with padding, not samples of the face boundary. Tests require the
hash path itself to match exhaustive lookup with zero fallback use on the
specified fixtures, so fallback cannot conceal a failed test of insertion.

In f64 the vertex angle uses atan2(cross length, dot), rather than acos(dot),
which loses angular precision near one. Latitude uses atan2(z,hypot(x,y)).
Longitude bounds use the center's horizontal norm directly and inflate the
ratio before asin. Edge normals use a cross (b-a) for nearby endpoints and
a cross (b+a) for opposite endpoints. These equal a cross b algebraically
and avoid subtracting large nearly equal products for very short edges.
The tiny-face regression exercises bucket ties, arbitrary rigid rotation,
both polar neighborhoods and longitude wrap.

## Hex construction

See `HEX_A3.md` for face IDs, reciprocal slots, cell counts, shared parent
relationships and the twelve-defect argument. Exact topology is defined
independently of geometry. For geometric cells, validated strict Delaunay
convexity makes the circumcenters the spherical Voronoi corners. Their
five/six great-circle edges bound nearest-generator regions. Greedy distance
ascent on this convex-hull graph reaches a global maximum of p.v; fixed-peak
tolerance traversal resolves ties.

## Floating point limits

The sphere, input unit directions, normalization, barycentrics, circumcenters
and area evaluation use f64. Tolerances reject ill-conditioned degeneracies
and choose deterministic incident cells near boundaries. The validation
suite exercises these conventions, not exact real arithmetic. No universal
error bound for every admissible mesh is proved; in particular the geometric
interpretation of a nearly degenerate face can be less accurate than its
integer topology. The constructor rejects degenerate face normals, planes
at the origin, invalid embeddings and non-Delaunay hex realizations.

For tiny spherical triangles, the area determinant uses a.((b-a)x(c-a))
instead of a.(bxc), reducing cancellation. Area is in steradians; multiply
by sphere radius squared for physical units. The implementation does not
model an ellipsoid, exactly equal spherical areas or infinite precision.
