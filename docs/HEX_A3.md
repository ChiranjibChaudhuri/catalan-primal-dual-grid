# Aperture-3 hex contract and derivation

This is an extension with its own indexing and geometry. The 2024 MBD paper
specifies triangular cells. Prior work includes Mahdavi-Amiri, Harrison and
Samavati's hex connectivity maps (2014/2015), Vince's A3 indexing (2006), and
Kobbelt's sqrt(3) topology (2000). No novelty claim is made.

## Exact implicit topology

Start with a validated spherical triangular mesh whose vertex valences are
five or six. Each primal vertex represents a dual pentagonal/hexagonal cell.
One A3 step adds one vertex C_f per old triangular face and flips every old
edge. Old vertices remain. This uses the topology of sqrt(3) refinement;
Kobbelt's smoothing masks are not used.

Let an oriented old face f have vertices v_0,v_1,v_2. For each outgoing edge
(v_e,v_(e+1)), let g be the opposite face. New face 3f+e has vertices

    [v_e, C_g, C_f].

If g's reverse edge starts at j, the new neighbors opposite slots 0,1,2 are

    (3g+j, 0), (3h+k, 2), (3g+(j+1 mod 3), 1),

where h is across f's incoming edge at v_e and its reverse edge starts at k.
Each pair includes the reciprocal edge slot. Reducing f to floor(f/3) makes
neighbor lookup O(w), without allocating the refined mesh.

F_w = F_0 3^w, E_w = 3F_w/2, V_w = F_w/2 + 2.
Persistent vertex IDs retain all old IDs; C_f at step w has ID V_(w-1)+f.
A hex ID is (resolution, vertex ID), interpreted within one base mesh.
Old vertex valence is preserved; each inserted center has valence six.
Euler's formula gives sum(6-degree)=12, hence exactly twelve pentagons if
all degrees are five or six. There cannot be five pentagons under this
closed trivalent hex/pent spherical model.

## Hierarchy

A retained center has one incident coarse parent. A newly inserted face
center has three: the old face's three vertex cells. A coarse hex has its
retained center plus six shared children; a pentagon has five shared children.
Each new child occurs in exactly three such lists. These relationships are
topological incidence, not a claim of polygon containment. Aperture-3 hex
polygons do not form a congruent nested partition. A canonical owner may be
chosen as the minimum parent ID for storage, without implying area ownership.

## Metric realization and validation

Old unit directions are retained; each inserted direction is the normalized
sum of its three old face directions. This spherical interpolating centroid
rule is a project choice. Topological IDs and adjacency are integer-exact;
directions, circumcenters, area and point predicates are evaluated in f64.

The geometry realization materializes a requested level within an explicit
resource budget, validates its radial embedding, then checks every edge for
strict spherical Delaunay convexity. Non-Delaunay or degenerate realizations
are rejected. Validated levels use the spherical circumcentric/Voronoi dual:
five or six circumcenters define each polygon, with geodesic edges. This
geometric validity is not guaranteed for an arbitrary deformed input mesh.

Point lookup starts from the hash-located primal triangle and walks through
vertex neighbors to the closest generator. A Delaunay graph has no spurious
local distance minima. Ties use the lowest vertex ID within the floating
point tolerance. Tests compare results to exhaustive nearest-generator search.

Materialized metric storage is O(V_w); topology queries remain implicit.
This is a validated geometric reference for a hex MBD extension, not evidence
of the triangular paper's O(1) performance transferring to hex geometry.

## Primary sources

- https://doi.org/10.3390/ijgi13110373
- https://doi.org/10.1080/17538947.2014.927597
- https://doi.org/10.1016/j.jvcir.2006.04.003
- Kobbelt, sqrt(3)-subdivision: https://doi.org/10.1145/344779.344835

