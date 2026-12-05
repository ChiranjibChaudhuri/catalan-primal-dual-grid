# Literature review: MBD and aperture-3 hex DGGS

**Search date:** 2026-10-27. This is a targeted scan of the primary 2024 MBD
paper, the authors' 2025 patent application, GIV Group publications, and
literature on aperture-3 spherical hex grids. It is not a systematic review
or a complete citation-network analysis.

## Findings

1. **The 2024 MBD paper is specifically triangular.** It defines the BIM,
   piecewise projection, hash lookup, and cross-face triangular traversal for
   arbitrary watertight spherical triangular meshes. It says MBD could be
   extended to high-resolution hexagonal meshes, reuse the hash lookup, and
   revisit refinement and other operations. This is explicit future work, not
   a hex algorithm. [Wecker, Hall & Samavati (2024)](https://doi.org/10.3390/ijgi13110373).
2. **The authors' 2025 patent repeats hex meshes as an open extension, but
   does not supply a complete hex DGGS algorithm in the described section.**
   Its conclusion says the MBD hash lookup can directly support point-to-base
   cell lookup on a high-resolution hex mesh, while other operations remain
   open. A claim also lists triangle, quad, pentagon, or hexagon as possible
   base-mesh faces. This is relevant patent prior art and warrants a
   claim-by-claim patent review before commercial use or novelty/IP statements;
   it does not establish a complete aperture-3 hex hierarchy. The application
   was filed 2025-04-10 and published 2025-10-16; Wecker, Hall, and Samavati
   are listed as inventors. [US 2025/0322607 A1](https://patents.justia.com/patent/20250322607).
3. **Aperture-3 hex grids are established prior art.** Vince's A3 coordinates
   provide a polyhedral aperture-3 hex hierarchy and address indexing,
   neighbors, parents, and children. [Vince (2006)](https://doi.org/10.1016/j.jvcir.2006.04.003).
4. **The Samavati group has substantial prior hex-grid work.** This includes
   hexagonal connectivity maps on semiregular models (2014/2015), a 2019
   integer-based aperture-3 hex indexing system on a polyhedron, and a 2018
   discussion of A3H data organization. These precede MBD and establish that
   neither A3 indexing nor hex connectivity maps generally are novel.
   [Hexagonal connectivity maps (2014)](https://doi.org/10.1080/17538947.2014.927597),
   [Samavati & Mahdavi-Amiri (2019)](https://giv.cpsc.ucalgary.ca/publication/p3/),
   [Mahdavi-Amiri, Alderson & Samavati (2018)](https://giv.cpsc.ucalgary.ca/publication/j49/).
5. **Related icosahedral hex research continues.** For example, 2024 work
   addresses hexagonal centers, edges, vertices, and indexing in an icosahedral
   DGGS, and 2024 work maps between rhombic-triacontahedral and icosahedral
   hex DGGSs. Those are relevant prior art but are not, from the available
   descriptions, the MBD arbitrary-high-resolution-mesh extension.
   [Huang et al. (2024)](https://doi.org/10.1016/j.envsoft.2023.105922),
   [Mahdavi-Amiri et al. (2024)](https://doi.org/10.1080/17538947.2024.2324952).
6. **No public implementation of the precise MBD-plus-hex extension surfaced
   in this targeted search.** The MBD paper states the authors' reference
   implementation was not readily available. Lakin Wecker's public project
   description identifies `bg-core` as a production indexing library based on
   the MBD PhD research, but does not document a hex extension or expose its
   implementation for inspection. [bg-core project description](https://www.lakin.ca/projects/).

## Novelty boundary

An aperture-3 icosahedral grid implementation is not novel by itself. A
research contribution could lie in extending MBD's arbitrary HRP/hash/ACM
architecture to hexagonal base meshes, then proving topology and hierarchy
properties and measuring distortion and operation cost against prior hex ACM,
A3H, and current DGGS implementations. This implementation alone cannot
establish that contribution or support a novelty claim. A systematic
citation/patent/software search and comparison of exact algorithms would be
needed before making that claim.

## Consequence for this project

Keep the paper-faithful triangular MBD core as the reference implementation.
Treat aperture-3 hex support as a separate experimental design track. Do not
label a standard icosahedral A3 system as a novel MBD extension. Before coding
the hex subsystem, identify whether it targets (a) a standard icosahedral A3
grid, or (b) a new aperture-3 hierarchy over arbitrary high-resolution
hexagonal meshes; option (b) needs its own mathematical specification and
proof obligations.
