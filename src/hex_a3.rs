//! Implicit multi-aperture dual topology, with a validated spherical Voronoi realization.
//! See docs/HEX_A3.md for conventions, derivation, shared hierarchy and costs.
use crate::{
    Vec3,
    lookup::{FaceLocator, LookupError},
    mesh::{MeshError, TriMesh, signed_triangle_area},
    projection::{ProjectionError, inverse_project},
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, OnceLock};

#[path = "hex_geometry.rs"]
mod geometry;
pub use geometry::VERIFIED_A4_SLICE_DICE_LEVEL;
#[path = "hex_slice_dice.rs"]
mod slice_dice;

/// Metric policy; integer IDs and adjacency are independent of this choice.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum HexGeometry {
    /// Historical normalized weighted interpolation with retained old sites.
    #[default]
    Interpolating,
    /// Rejected experimental comparator: can become non-Delaunay at depth.
    /// Set newly born pentagon neighbors to an analytical target radius.
    /// Requires isolated regular fivefold base stars. This is not an
    /// equal-area guarantee for the remaining hexagonal cells.
    #[cfg(feature = "experimental-pentagon-calibration")]
    BalancedPentagons,
    /// Refine equilateral intrinsic charts, then map once to a base face.
    Intrinsic,
    /// Refine the original pentakis lattice and map each site with slice-and-dice.
    /// The public triangular refinement level is also the derived dual level.
    SliceDice,
    /// Refine the original pentakis lattice and map each site with the
    /// $I_h$-symmetric $C^1$-smoothed `SmoothCatalan` polynomial map.
    /// The public triangular refinement level is also the derived dual level.
    SmoothCatalan,
}

/// Supported regular hexagonal lattice refinement factors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Aperture {
    Three,
    Four,
    Seven,
    Thirteen,
}
impl Aperture {
    pub fn ratio(self) -> u64 {
        match self {
            Self::Three => 3,
            Self::Four => 4,
            Self::Seven => 7,
            Self::Thirteen => 13,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct HexCell {
    pub resolution: u8,
    pub vertex: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum HexError {
    #[error("hexagonal base mesh must have only degree-five/six vertices")]
    BaseValence,
    #[error("invalid cell, face or edge index")]
    InvalidIndex,
    #[error("resolution exceeds 30")]
    Resolution,
    #[error("requested realization exceeds its cell or index budget")]
    ResourceLimit,
    #[error("refined index domain exceeds u64 capacity")]
    IndexOverflow,
    #[error("metric realization is not strictly spherical Delaunay")]
    NotDelaunay,
    #[error("balanced pentagon geometry requires isolated regular fivefold base stars")]
    GeometryDomain,
    #[error("slice-and-dice primal geometry requires the unrefined congruent pentakis base")]
    SliceDiceDomain,
    #[error(transparent)]
    Mesh(#[from] MeshError),
    #[error(transparent)]
    Lookup(#[from] LookupError),
    #[error(transparent)]
    Projection(#[from] ProjectionError),
}

#[derive(Clone, Debug)]
pub struct HexA3 {
    base: TriMesh,
    base_locator: Arc<OnceLock<Result<FaceLocator, LookupError>>>,
    aperture: Aperture,
    face_counts: Arc<[u64; 31]>,
    base_edges: Vec<[(u64, usize); 3]>,
    base_edge_ids: Vec<[u64; 3]>,
    base_edge_vertices: Vec<[u64; 2]>,
    base_edge_starts: Vec<(u64, usize)>,
    starts: Vec<(u64, usize)>,
    geometry: HexGeometry,
    slice_frames: Option<Arc<Vec<slice_dice::SliceDiceFace>>>,
    smooth_frames: Option<Arc<[slice_dice::SmoothCatalanFace]>>,
    /// Highest level whose every face has been verified, offline and in
    /// binary64, to pass the strict local Delaunay test of
    /// `HexQuery::face_geometry` (see `VERIFIED_A4_SLICE_DICE_LEVEL`). Set only
    /// for the aperture-4 slice-and-dice grid on the canonical pentakis seed.
    verified_delaunay_level: Option<u8>,
    #[cfg(feature = "experimental-pentagon-calibration")]
    pentagons: Vec<u64>,
    #[cfg(feature = "experimental-pentagon-calibration")]
    calibration: Arc<[OnceLock<BTreeMap<u64, u64>>; 31]>,
}
const A13_WEIGHTS: [[u8; 3]; 6] = [
    [9, 1, 3],
    [5, 2, 6],
    [1, 3, 9],
    [6, 5, 2],
    [2, 6, 5],
    [3, 9, 1],
];
const A13_CENTER: [[usize; 3]; 4] = [[4, 1, 3], [2, 1, 4], [5, 4, 3], [0, 3, 1]];
const A13_PERM: [[usize; 6]; 3] = [[0, 1, 2, 3, 4, 5], [5, 3, 0, 4, 1, 2], [2, 4, 5, 1, 3, 0]];

fn a13_center_edge(a: usize, b: usize) -> Option<(usize, usize)> {
    for (face, v) in A13_CENTER.iter().enumerate() {
        for axis in 0..3 {
            let (x, y) = (v[(axis + 1) % 3], v[(axis + 2) % 3]);
            if (x == a && y == b) || (x == b && y == a) {
                return Some((face, axis));
            }
        }
    }
    None
}
impl HexA3 {
    pub fn new(base: TriMesh) -> Result<Self, HexError> {
        Self::with_aperture(base, Aperture::Three)
    }
    pub fn with_aperture(base: TriMesh, aperture: Aperture) -> Result<Self, HexError> {
        let mut starts = vec![(0, 0); base.vertices().len()];
        let mut degree = vec![0; starts.len()];
        for (f, v) in base.faces().iter().enumerate() {
            for (i, &vertex) in v.iter().enumerate() {
                degree[vertex as usize] += 1;
                starts[vertex as usize] = (f as u64, i);
            }
        }
        if degree.iter().any(|&n| n != 5 && n != 6) {
            return Err(HexError::BaseValence);
        }
        #[cfg(feature = "experimental-pentagon-calibration")]
        let pentagons = degree
            .iter()
            .enumerate()
            .filter_map(|(v, &n)| (n == 5).then_some(v as u64))
            .collect();
        let base_edges = base
            .neighbors()
            .iter()
            .enumerate()
            .map(|(f, ns)| {
                std::array::from_fn(|axis| {
                    let g = ns[axis].unwrap();
                    let target = base.neighbors()[g as usize]
                        .iter()
                        .position(|&n| n == Some(f as u32))
                        .unwrap();
                    (g as u64, target)
                })
            })
            .collect();
        let mut keys = BTreeSet::new();
        for f in base.faces() {
            for axis in 0..3 {
                let (a, b) = (f[(axis + 1) % 3], f[(axis + 2) % 3]);
                keys.insert((a.min(b), a.max(b)));
            }
        }
        let base_edge_vertices: Vec<_> = keys
            .into_iter()
            .map(|(a, b)| [u64::from(a), u64::from(b)])
            .collect();
        let edge_index: BTreeMap<_, _> = base_edge_vertices
            .iter()
            .enumerate()
            .map(|(i, &e)| (e, i as u64))
            .collect();
        let base_edge_ids = base
            .faces()
            .iter()
            .map(|f| {
                std::array::from_fn(|axis| {
                    let (a, b) = (u64::from(f[(axis + 1) % 3]), u64::from(f[(axis + 2) % 3]));
                    edge_index[&[a.min(b), a.max(b)]]
                })
            })
            .collect();
        let mut base_edge_starts = vec![(0, 0); base_edge_vertices.len()];
        for (f, ids) in base.faces().iter().enumerate() {
            for axis in 0..3 {
                let (a, b) = (
                    u64::from(ids[(axis + 1) % 3]),
                    u64::from(ids[(axis + 2) % 3]),
                );
                base_edge_starts[edge_index[&[a.min(b), a.max(b)]] as usize] = (f as u64, axis);
            }
        }
        let mut face_counts = [0u64; 31];
        let ratio = aperture.ratio();
        let mut nf = Some(base.faces().len() as u64);
        for slot in &mut face_counts {
            if let Some(count) = nf {
                *slot = count;
                nf = count.checked_mul(ratio);
            }
        }
        Ok(Self {
            base,
            base_locator: Arc::new(OnceLock::new()),
            aperture,
            face_counts: Arc::new(face_counts),
            base_edges,
            base_edge_ids,
            base_edge_vertices,
            base_edge_starts,
            starts,
            geometry: HexGeometry::Interpolating,
            slice_frames: None,
            smooth_frames: None,
            verified_delaunay_level: None,
            #[cfg(feature = "experimental-pentagon-calibration")]
            pentagons,
            #[cfg(feature = "experimental-pentagon-calibration")]
            calibration: Arc::new(std::array::from_fn(|_| OnceLock::new())),
        })
    }
    /// See the `verified_delaunay_level` field.
    pub fn verified_delaunay_level(&self) -> Option<u8> {
        self.verified_delaunay_level
    }
    pub fn aperture(&self) -> Aperture {
        self.aperture
    }
    /// Check all base edges for strict spherical Delaunay convexity, using
    /// stable local circumcenters and f64 predicates. This is a numerical
    /// validation, not a formal exact-arithmetic certificate.
    pub fn validate_base_delaunay(&self) -> Result<(), HexError> {
        use crate::hex_metric::circumcenter;
        for f in 0..self.base.faces().len() {
            let points = self.base.face_vertices(f as u32).unwrap();
            let center = circumcenter(points)?;
            let radius = (center - points[0]).length_squared();
            for axis in 0..3 {
                let (g, j) = self.base_edges[f][axis];
                let opposite = self.base.vertices()[self.base.faces()[g as usize][j] as usize];
                let other = (center - opposite).length_squared();
                if other - radius <= 256.0 * f64::EPSILON * (other + radius) {
                    return Err(HexError::NotDelaunay);
                }
            }
        }
        Ok(())
    }
    pub fn base(&self) -> &TriMesh {
        &self.base
    }
    pub(crate) fn locate_base_face(&self, point: Vec3) -> Result<u32, HexError> {
        let locator = self.base_locator.get_or_init(|| {
            let rows =
                (((self.base.faces().len() as f64).sqrt() * 2.0).ceil() as usize).clamp(4, 1414);
            FaceLocator::new(self.base.clone(), rows, rows * 2)
        });
        match locator {
            Ok(locator) => Ok(locator.locate(point)?.face),
            Err(error) => Err((*error).into()),
        }
    }
    pub fn face_count(&self, w: u8) -> Result<u64, HexError> {
        if w > 30 {
            return Err(HexError::Resolution);
        }
        let count = self.face_counts[w as usize];
        if count == 0 {
            Err(HexError::IndexOverflow)
        } else {
            Ok(count)
        }
    }
    pub fn cell_count(&self, w: u8) -> Result<u64, HexError> {
        Ok(self.face_count(w)? / 2 + 2)
    }
    fn check(&self, cell: HexCell) -> Result<(), HexError> {
        if cell.vertex >= self.cell_count(cell.resolution)? {
            return Err(HexError::InvalidIndex);
        }
        Ok(())
    }
    /// Neighbor face and reciprocal opposite-vertex slot; O(w), integer only.
    pub fn face_neighbor(&self, w: u8, f: u64, axis: usize) -> Result<(u64, usize), HexError> {
        if f >= self.face_count(w)? || axis >= 3 {
            return Err(HexError::InvalidIndex);
        }
        Ok(self.edge_unchecked(w, f, axis))
    }
    fn edge_unchecked(&self, w: u8, f: u64, axis: usize) -> (u64, usize) {
        #[cfg(test)]
        EDGE_QUERY_VISITS.with(|n| n.set(n.get() + 1));
        if w == 0 {
            return self.base_edges[f as usize][axis];
        }
        if self.aperture == Aperture::Thirteen {
            let parent = f / 13;
            let local = (f % 13) as usize;
            if local < 4 {
                let v = A13_CENTER[local];
                let (a, b) = (v[(axis + 1) % 3], v[(axis + 2) % 3]);
                for (other, vertices) in A13_CENTER.iter().enumerate() {
                    if other == local {
                        continue;
                    }
                    for k in 0..3 {
                        let (x, y) = (vertices[(k + 1) % 3], vertices[(k + 2) % 3]);
                        if (x == a && y == b) || (x == b && y == a) {
                            return (13 * parent + other as u64, k);
                        }
                    }
                }
                for (e, p) in A13_PERM.iter().enumerate() {
                    for (t, x, y) in [(1, p[0], p[3]), (2, p[3], p[5])] {
                        if (x == a && y == b) || (x == b && y == a) {
                            return (13 * parent + 4 + 3 * e as u64 + t, 1);
                        }
                    }
                }
                unreachable!("invalid aperture-13 center edge");
            }
            let e = (local - 4) / 3;
            let t = (local - 4) % 3;
            let across = || self.edge_unchecked(w - 1, parent, (e + 2) % 3);
            return match (t, axis) {
                (0, 0) => (13 * parent + 4 + 3 * e as u64 + 1, 2),
                (0, 1) => {
                    let (h, k) = self.edge_unchecked(w - 1, parent, (e + 1) % 3);
                    (13 * h + 4 + 3 * ((k + 1) % 3) as u64, 2)
                }
                (0, 2) => {
                    let (g, j) = across();
                    (13 * g + 4 + 3 * ((j + 2) % 3) as u64, 1)
                }
                (1, 0) => {
                    let (g, j) = across();
                    (13 * g + 4 + 3 * ((j + 1) % 3) as u64 + 2, 0)
                }
                (1, 1) => {
                    let (c, k) = a13_center_edge(A13_PERM[e][0], A13_PERM[e][3]).unwrap();
                    (13 * parent + c as u64, k)
                }
                (1, 2) => (13 * parent + 4 + 3 * e as u64, 0),
                (2, 0) => {
                    let (g, j) = across();
                    (13 * g + 4 + 3 * ((j + 1) % 3) as u64 + 1, 0)
                }
                (2, 1) => {
                    let (c, k) = a13_center_edge(A13_PERM[e][3], A13_PERM[e][5]).unwrap();
                    (13 * parent + c as u64, k)
                }
                (2, 2) => {
                    let (g, j) = across();
                    (13 * g + 4 + 3 * ((j + 1) % 3) as u64 + 2, 2)
                }
                _ => unreachable!(),
            };
        }
        if self.aperture == Aperture::Four {
            let parent = f / 4;
            let child = (f % 4) as usize;
            if child == 3 {
                let corner = (axis + 2) % 3;
                return (4 * parent + corner as u64, corner);
            }
            if axis == child {
                return (4 * parent + 3, (child + 1) % 3);
            }
            let (g, j) = self.edge_unchecked(w - 1, parent, axis);
            let corner = if child == (axis + 1) % 3 {
                (j + 2) % 3
            } else {
                (j + 1) % 3
            };
            return (4 * g + corner as u64, j);
        }
        if self.aperture == Aperture::Seven {
            let parent = f / 7;
            let local = (f % 7) as usize;
            if local == 6 {
                return (7 * parent + 2 * axis as u64 + 1, 1);
            }
            let e = local / 2;
            let across = || self.edge_unchecked(w - 1, parent, (e + 2) % 3);
            if local % 2 == 0 {
                return match axis {
                    0 => (7 * parent + 2 * e as u64 + 1, 2),
                    1 => {
                        let (h, k) = self.edge_unchecked(w - 1, parent, (e + 1) % 3);
                        (7 * h + 2 * ((k + 1) % 3) as u64, 2)
                    }
                    _ => {
                        let (g, j) = across();
                        (7 * g + 2 * ((j + 2) % 3) as u64, 1)
                    }
                };
            }
            return match axis {
                0 => {
                    let (g, j) = across();
                    (7 * g + 2 * ((j + 1) % 3) as u64 + 1, 0)
                }
                1 => (7 * parent + 6, e),
                _ => (7 * parent + 2 * e as u64, 0),
            };
        }
        let parent = f / 3;
        let e = (f % 3) as usize;
        if axis == 1 {
            let (h, a) = self.edge_unchecked(w - 1, parent, (e + 1) % 3);
            (3 * h + ((a + 1) % 3) as u64, 2)
        } else {
            let (g, a) = self.edge_unchecked(w - 1, parent, (e + 2) % 3);
            if axis == 0 {
                (3 * g + ((a + 1) % 3) as u64, 0)
            } else {
                (3 * g + ((a + 2) % 3) as u64, 1)
            }
        }
    }
    /// Persistent primal vertex IDs of an oriented face. No geometry allocated.
    pub fn face_vertices(&self, w: u8, f: u64) -> Result<[u64; 3], HexError> {
        if f >= self.face_count(w)? {
            return Err(HexError::InvalidIndex);
        }
        Ok(self.vertices_unchecked(w, f))
    }
    fn vertices_unchecked(&self, w: u8, f: u64) -> [u64; 3] {
        if w == 0 {
            return self.base.faces()[f as usize].map(u64::from);
        }
        if self.aperture == Aperture::Thirteen {
            let parent = f / 13;
            let local = (f % 13) as usize;
            let off = self.cell_count(w - 1).unwrap();
            if local < 4 {
                return A13_CENTER[local].map(|k| off + 6 * parent + k as u64);
            }
            let e = (local - 4) / 3;
            let t = (local - 4) % 3;
            let (g, j) = self.edge_unchecked(w - 1, parent, (e + 2) % 3);
            let fa = off + 6 * parent + A13_PERM[e][0] as u64;
            let fm = off + 6 * parent + A13_PERM[e][3] as u64;
            let fb = off + 6 * parent + A13_PERM[e][5] as u64;
            let ga = off + 6 * g + A13_PERM[(j + 1) % 3][5] as u64;
            let gm = off + 6 * g + A13_PERM[(j + 1) % 3][3] as u64;
            return match t {
                0 => [self.vertices_unchecked(w - 1, parent)[e], ga, fa],
                1 => [fa, ga, fm],
                _ => [fm, gm, fb],
            };
        }
        if self.aperture == Aperture::Four {
            return self.vertices_four(w, f);
        }
        if self.aperture == Aperture::Seven {
            let parent = f / 7;
            let local = (f % 7) as usize;
            let offset = self.cell_count(w - 1).unwrap();
            if local == 6 {
                return [
                    offset + 3 * parent,
                    offset + 3 * parent + 1,
                    offset + 3 * parent + 2,
                ];
            }
            let e = local / 2;
            let (g, j) = self.edge_unchecked(w - 1, parent, (e + 2) % 3);
            let fa = offset + 3 * parent + ((e + 1) % 3) as u64;
            let fb = offset + 3 * parent + ((e + 2) % 3) as u64;
            let ga = offset + 3 * g + j as u64;
            return if local % 2 == 0 {
                [self.vertices_unchecked(w - 1, parent)[e], ga, fa]
            } else {
                [fa, ga, fb]
            };
        }
        let parent = f / 3;
        let e = (f % 3) as usize;
        let old = self.vertices_unchecked(w - 1, parent);
        let (g, _) = self.edge_unchecked(w - 1, parent, (e + 2) % 3);
        let offset = self.cell_count(w - 1).unwrap();
        [old[e], offset + g, offset + parent]
    }
    #[inline]
    fn advance_vertices_four(&self, level: u8, child: usize, v: [u64; 3], e: [u64; 3]) -> [u64; 3] {
        let offset = self.face_counts[level as usize] / 2 + 2;
        let ab = offset + e[2];
        let bc = offset + e[0];
        let ca = offset + e[1];
        match child {
            0 => [v[0], ab, ca],
            1 => [ab, v[1], bc],
            2 => [ca, bc, v[2]],
            _ => [ab, bc, ca],
        }
    }
    #[inline]
    fn advance_four(
        &self,
        level: u8,
        parent: u64,
        child: usize,
        v: [u64; 3],
        e: [u64; 3],
    ) -> ([u64; 3], [u64; 3]) {
        let nv = self.advance_vertices_four(level, child, v, e);
        let ne = if child == 3 {
            [3 * parent + 2, 3 * parent, 3 * parent + 1]
        } else {
            let interior = 3 * self.face_counts[level as usize];
            std::array::from_fn(|axis| {
                if axis == child {
                    3 * parent + child as u64
                } else {
                    let a = v[(axis + 1) % 3];
                    let b = v[(axis + 2) % 3];
                    let side = u64::from(v[child] != a.min(b));
                    interior + 2 * e[axis] + side
                }
            })
        };
        (nv, ne)
    }
    fn vertices_four(&self, w: u8, f: u64) -> [u64; 3] {
        if w == 0 {
            return self.base.faces()[f as usize].map(u64::from);
        }
        let mut digits = [0u8; 30];
        let mut cur = f;
        for k in (0..w as usize).rev() {
            digits[k] = (cur & 3) as u8;
            cur >>= 2;
        }
        let mut parent = cur;
        let mut v = self.base.faces()[parent as usize].map(u64::from);
        let mut e = self.base_edge_ids[parent as usize];
        let last = (w - 1) as usize;
        for (level, &digit) in digits[..last].iter().enumerate() {
            (v, e) = self.advance_four(level as u8, parent, digit as usize, v, e);
            parent = (parent << 2) | u64::from(digit);
        }
        self.advance_vertices_four(w - 1, digits[last] as usize, v, e)
    }
    fn face_state_four(&self, w: u8, f: u64) -> ([u64; 3], [u64; 3]) {
        let mut digits = [0u8; 30];
        let mut cur = f;
        for k in (0..w as usize).rev() {
            digits[k] = (cur & 3) as u8;
            cur >>= 2;
        }
        let mut parent = cur;
        let mut v = self.base.faces()[parent as usize].map(u64::from);
        let mut e = self.base_edge_ids[parent as usize];
        for (level, &digit) in digits[..w as usize].iter().enumerate() {
            (v, e) = self.advance_four(level as u8, parent, digit as usize, v, e);
            parent = (parent << 2) | u64::from(digit);
        }
        (v, e)
    }
    fn edge_ends_four(&self, w: u8, mut edge: u64) -> [u64; 2] {
        let mut stack = [(0u64, 0usize); 30];
        let mut depth = 0usize;
        let mut cur_w = w;
        let mut ends = loop {
            if cur_w == 0 {
                break self.base_edge_vertices[edge as usize];
            }
            let interior = 3 * self.face_counts[(cur_w - 1) as usize];
            if edge < interior {
                let f = edge / 3;
                let axis = ((edge % 3) as usize + 1) % 3;
                let v = self.vertices_four(cur_w, 4 * f + 3);
                let mut out = [v[(axis + 1) % 3], v[(axis + 2) % 3]];
                out.sort_unstable();
                break out;
            }
            let oldedge = (edge - interior) / 2;
            let side = ((edge - interior) % 2) as usize;
            stack[depth] = (oldedge, side);
            depth += 1;
            edge = oldedge;
            cur_w -= 1;
        };
        for step in (0..depth).rev() {
            let (oldedge, side) = stack[step];
            let level = cur_w + (depth - 1 - step) as u8;
            let offset = self.face_counts[level as usize] / 2 + 2;
            ends = [ends[side], offset + oldedge];
            ends.sort_unstable();
        }
        ends
    }
    fn edge_start_four(&self, w: u8, mut edge: u64) -> (u64, usize) {
        let mut stack = [(0u64, 0usize); 30];
        let mut depth = 0usize;
        let mut cur_w = w;
        let (mut f, axis, mut v, mut e, mut ends) = loop {
            if cur_w == 0 {
                let (f, axis) = self.base_edge_starts[edge as usize];
                if depth == 0 {
                    return (f, axis);
                }
                let v = self.base.faces()[f as usize].map(u64::from);
                let e = self.base_edge_ids[f as usize];
                let ends = self.base_edge_vertices[edge as usize];
                break (f, axis, v, e, ends);
            }
            let interior = 3 * self.face_counts[(cur_w - 1) as usize];
            if edge < interior {
                let f = 4 * (edge / 3) + 3;
                let axis = ((edge % 3) as usize + 1) % 3;
                if depth == 0 {
                    return (f, axis);
                }
                let (v, e) = self.face_state_four(cur_w, f);
                let mut ends = [v[(axis + 1) % 3], v[(axis + 2) % 3]];
                ends.sort_unstable();
                break (f, axis, v, e, ends);
            }
            let oldedge = (edge - interior) / 2;
            let side = ((edge - interior) % 2) as usize;
            stack[depth] = (oldedge, side);
            depth += 1;
            edge = oldedge;
            cur_w -= 1;
        };
        for step in (0..depth).rev() {
            let (oldedge, side) = stack[step];
            let level = cur_w + (depth - 1 - step) as u8;
            let corner = v.iter().position(|&vert| vert == ends[side]).unwrap();
            if step > 0 {
                (v, e) = self.advance_four(level, f, corner, v, e);
                let offset = self.face_counts[level as usize] / 2 + 2;
                ends = [ends[side], offset + oldedge];
                ends.sort_unstable();
            }
            f = (f << 2) | corner as u64;
        }
        (f, axis)
    }
    pub(crate) fn birth_dependencies(
        &self,
        vertex: u64,
        born: u8,
    ) -> Result<Vec<(u64, f64)>, HexError> {
        let old = self.cell_count(born - 1)?;
        let local = vertex - old;
        Ok(match self.aperture {
            Aperture::Three => self
                .face_vertices(born - 1, local)?
                .into_iter()
                .map(|v| (v, 1.0))
                .collect(),
            Aperture::Four => self
                .edge_ends_four(born - 1, local)
                .into_iter()
                .map(|v| (v, 1.0))
                .collect(),
            Aperture::Seven => {
                let face = local / 3;
                let which = (local % 3) as usize;
                let weights = [[1., 2., 4.], [4., 1., 2.], [2., 4., 1.]][which];
                self.face_vertices(born - 1, face)?
                    .into_iter()
                    .zip(weights)
                    .collect()
            }
            Aperture::Thirteen => {
                let weights = A13_WEIGHTS[(local % 6) as usize];
                self.face_vertices(born - 1, local / 6)?
                    .into_iter()
                    .zip(weights.map(f64::from))
                    .collect()
            }
        })
    }
    fn start(&self, cell: HexCell) -> (u64, usize) {
        let (mut face, mut axis, mut born) = if cell.vertex < self.base.vertices().len() as u64 {
            let (f, i) = self.starts[cell.vertex as usize];
            (f, i, 0)
        } else {
            let k = (1..=cell.resolution)
                .find(|&k| cell.vertex < self.cell_count(k).unwrap())
                .unwrap();
            let local = cell.vertex - self.cell_count(k - 1).unwrap();
            match self.aperture {
                Aperture::Three => (3 * local, 2, k),
                Aperture::Four => {
                    let (f, axis) = self.edge_start_four(k - 1, local);
                    (4 * f + 3, (axis + 1) % 3, k)
                }
                Aperture::Seven => (7 * (local / 3) + 6, (local % 3) as usize, k),
                Aperture::Thirteen => {
                    let label = (local % 6) as usize;
                    let (f, axis) = A13_CENTER
                        .iter()
                        .enumerate()
                        .find_map(|(f, v)| v.iter().position(|&x| x == label).map(|axis| (f, axis)))
                        .unwrap();
                    (13 * (local / 6) + f as u64, axis, k)
                }
            }
        };
        while born < cell.resolution {
            match self.aperture {
                Aperture::Three => {
                    face = 3 * face + axis as u64;
                    axis = 0;
                }
                Aperture::Four => {
                    face = 4 * face + axis as u64;
                }
                Aperture::Seven => {
                    face = 7 * face + 2 * axis as u64;
                    axis = 0;
                }
                Aperture::Thirteen => {
                    face = 13 * face + 4 + 3 * axis as u64;
                    axis = 0;
                }
            }
            born += 1;
        }
        (face, axis)
    }
    pub(crate) fn fan(&self, cell: HexCell) -> Result<Vec<(u64, usize)>, HexError> {
        let (fan, len) = self.fan_ids(cell)?;
        Ok(fan[..len].to_vec())
    }
    /// `fan` in a fixed array (the first `len` entries are used), without
    /// allocating; same order and errors (a seventh face is accepted only if
    /// it closes the fan).
    pub(crate) fn fan_ids(&self, cell: HexCell) -> Result<([(u64, usize); 7], usize), HexError> {
        self.check(cell)?;
        let first = self.start(cell);
        let mut at = first;
        let mut fan = [(0, 0); 7];
        let mut len = 0;
        loop {
            fan[len] = at;
            len += 1;
            let (face, edge) = self.edge_unchecked(cell.resolution, at.0, (at.1 + 1) % 3);
            at = (face, (edge + 1) % 3);
            if at == first {
                return Ok((fan, len));
            }
            if len > 6 {
                return Err(HexError::InvalidIndex);
            }
        }
    }
    /// `neighbors` as vertex IDs in a fixed array (the first `len` entries are
    /// used), without allocating; same order.
    pub(crate) fn neighbor_ids(&self, cell: HexCell) -> Result<([u64; 6], usize), HexError> {
        self.check(cell)?;
        let w = cell.resolution;
        let first = self.start(cell);
        let mut at = first;
        let mut ids = [0u64; 6];
        let mut len = 0;
        loop {
            if len == 6 {
                return Err(HexError::InvalidIndex);
            }
            ids[len] = self.vertices_unchecked(w, at.0)[(at.1 + 1) % 3];
            len += 1;
            let (face, edge) = self.edge_unchecked(w, at.0, (at.1 + 1) % 3);
            at = (face, (edge + 1) % 3);
            if at == first {
                return Ok((ids, len));
            }
        }
    }
    pub fn neighbors(&self, cell: HexCell) -> Result<Vec<HexCell>, HexError> {
        Ok(self
            .fan(cell)?
            .into_iter()
            .map(|(f, i)| HexCell {
                resolution: cell.resolution,
                vertex: self.vertices_unchecked(cell.resolution, f)[(i + 1) % 3],
            })
            .collect())
    }
    /// Shared incident parents, not geometrically containing polygons.
    pub fn parents(&self, cell: HexCell) -> Result<Vec<HexCell>, HexError> {
        self.check(cell)?;
        if cell.resolution == 0 {
            return Ok(Vec::new());
        }
        let w = cell.resolution - 1;
        let offset = self.cell_count(w)?;
        let vertices = if cell.vertex < offset {
            vec![cell.vertex]
        } else if self.aperture == Aperture::Thirteen {
            let local = cell.vertex - offset;
            let parents = self.face_vertices(w, local / 6)?;
            vec![parents[[0, 2, 2, 0, 1, 1][(local % 6) as usize]]]
        } else if self.aperture == Aperture::Seven {
            let local = cell.vertex - offset;
            let parents = self.face_vertices(w, local / 3)?;
            vec![parents[((local % 3) as usize + 2) % 3]]
        } else {
            self.birth_dependencies(cell.vertex, cell.resolution)?
                .into_iter()
                .map(|(v, _)| v)
                .collect()
        };
        Ok(vertices
            .into_iter()
            .map(|vertex| HexCell {
                resolution: w,
                vertex,
            })
            .collect())
    }
    /// Retained center followed by shared face-center children in cyclic order.
    pub fn children(&self, cell: HexCell) -> Result<Vec<HexCell>, HexError> {
        self.check(cell)?;
        if cell.resolution == 30 {
            return Err(HexError::Resolution);
        }
        // A valid current level does not imply that its next face domain
        // fits u64, particularly for a high-resolution input base mesh.
        self.cell_count(cell.resolution + 1)?;
        let offset = self.cell_count(cell.resolution)?;
        let mut children = vec![HexCell {
            resolution: cell.resolution + 1,
            vertex: cell.vertex,
        }];
        for (f, axis) in self.fan(cell)? {
            match self.aperture {
                Aperture::Three => children.push(HexCell {
                    resolution: cell.resolution + 1,
                    vertex: offset + f,
                }),
                Aperture::Four => children.push(HexCell {
                    resolution: cell.resolution + 1,
                    vertex: offset + self.face_state_four(cell.resolution, f).1[(axis + 2) % 3],
                }),
                Aperture::Seven => children.push(HexCell {
                    resolution: cell.resolution + 1,
                    vertex: offset + 3 * f + ((axis + 1) % 3) as u64,
                }),
                Aperture::Thirteen => {
                    for label in [A13_PERM[axis][0], A13_PERM[axis][3]] {
                        children.push(HexCell {
                            resolution: cell.resolution + 1,
                            vertex: offset + 6 * f + label as u64,
                        });
                    }
                }
            }
        }
        Ok(children)
    }
    /// Build and validate a metric reference level. Storage is O(3^w), and
    /// max_cells is checked before allocating any level-dependent storage.
    pub fn materialize(&self, w: u8, max_cells: u64) -> Result<HexLevel, HexError> {
        let count = self.cell_count(w)?;
        let nf = self.face_count(w)?;
        let rows = ((nf as f64).sqrt() * 2.0).ceil().max(4.0) as usize;
        if count > max_cells
            || nf > u32::MAX as u64
            || count > usize::MAX as u64
            || rows
                .checked_mul(rows)
                .and_then(|n| n.checked_mul(2))
                .is_none_or(|n| n > 4_000_000)
        {
            return Err(HexError::ResourceLimit);
        }
        let mut vertices = self.base.vertices().to_vec();
        for k in 1..=w {
            let old = self.cell_count(k - 1)?;
            for vertex in old..self.cell_count(k)? {
                if matches!(
                    self.geometry,
                    HexGeometry::Intrinsic | HexGeometry::SliceDice | HexGeometry::SmoothCatalan
                ) {
                    vertices.push(self.intrinsic_site(vertex, k)?);
                    continue;
                }
                let dependencies = self.birth_dependencies(vertex, k)?;
                let point = dependencies
                    .into_iter()
                    .fold(Vec3::ZERO, |p, (id, w)| p + vertices[id as usize] * w);
                vertices.push(self.correct_birth_site(vertex, k, point.normalize())?);
            }
            debug_assert_eq!(vertices.len() as u64, self.cell_count(k)?);
        }
        let faces: Vec<_> = (0..nf)
            .map(|f| self.vertices_unchecked(w, f).map(|v| v as u32))
            .collect();
        let mesh = TriMesh::new(vertices, faces)?;
        let centers: Vec<_> = (0..nf)
            .map(|f| crate::hex_metric::circumcenter(mesh.face_vertices(f as u32).unwrap()))
            .collect::<Result<_, _>>()?;
        // On a closed radial sphere, strict local Delaunay convexity of
        // every edge makes this mesh the convex-hull triangulation.
        for f in 0..nf {
            let center = centers[f as usize];
            let a = mesh.vertices()[mesh.faces()[f as usize][0] as usize];
            let radius = (center - a).length_squared();
            for axis in 0..3 {
                let (g, j) = self.edge_unchecked(w, f, axis);
                let opposite = mesh.vertices()[mesh.faces()[g as usize][j] as usize];
                let distance = (center - opposite).length_squared();
                if distance - radius <= 256.0 * f64::EPSILON * (distance + radius) {
                    return Err(HexError::NotDelaunay);
                }
            }
        }
        let mut rings = Vec::with_capacity(count as usize);
        let mut adjacent = Vec::with_capacity(count as usize);
        for vertex in 0..count {
            let cell = HexCell {
                resolution: w,
                vertex,
            };
            let mut ring: Vec<_> = self
                .fan(cell)?
                .into_iter()
                .map(|(f, _)| f as usize)
                .collect();
            let p = mesh.vertices()[vertex as usize];
            let area: f64 = (0..ring.len())
                .map(|i| {
                    signed_triangle_area([p, centers[ring[i]], centers[ring[(i + 1) % ring.len()]]])
                })
                .sum();
            if area < 0.0 {
                ring.reverse();
            }
            rings.push(ring);
            adjacent.push(
                self.neighbors(cell)?
                    .into_iter()
                    .map(|c| c.vertex)
                    .collect::<Vec<_>>(),
            );
        }
        Ok(HexLevel {
            resolution: w,
            locator: FaceLocator::new(mesh, rows, rows * 2)?,
            corners: centers,
            rings,
            adjacent,
        })
    }
}

#[cfg(test)]
thread_local! {
    static EDGE_QUERY_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod complexity_regressions {
    use super::*;

    #[test]
    fn face_adjacency_follows_at_most_one_recursive_branch_per_level() {
        for (aperture, digit) in [
            (Aperture::Three, 2),
            (Aperture::Four, 1),
            (Aperture::Seven, 4),
            (Aperture::Thirteen, 10),
        ] {
            let g = HexA3::with_aperture(crate::polyhedra::icosahedron(), aperture).unwrap();
            let mut face = 0;
            for level in 0..=10 {
                if level > 0 {
                    face = face * aperture.ratio() + digit;
                }
                for axis in 0..3 {
                    EDGE_QUERY_VISITS.with(|n| n.set(0));
                    g.face_neighbor(level, face, axis).unwrap();
                    let visits = EDGE_QUERY_VISITS.with(|n| n.get());
                    assert!(
                        visits <= level as usize + 1,
                        "{aperture:?} level {level} axis {axis}: {visits} recursive visits"
                    );
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct HexLevel {
    resolution: u8,
    locator: FaceLocator,
    corners: Vec<Vec3>,
    rings: Vec<Vec<usize>>,
    adjacent: Vec<Vec<u64>>,
}
impl HexLevel {
    pub fn resolution(&self) -> u8 {
        self.resolution
    }
    pub fn cell_count(&self) -> u64 {
        self.rings.len() as u64
    }
    pub fn primal_mesh(&self) -> &TriMesh {
        self.locator.mesh()
    }
    fn check(&self, c: HexCell) -> Result<usize, HexError> {
        if c.resolution != self.resolution || c.vertex >= self.cell_count() {
            return Err(HexError::InvalidIndex);
        }
        Ok(c.vertex as usize)
    }
    pub fn center(&self, c: HexCell) -> Result<Vec3, HexError> {
        Ok(self.primal_mesh().vertices()[self.check(c)?])
    }
    pub fn boundary(&self, c: HexCell) -> Result<Vec<Vec3>, HexError> {
        Ok(self.rings[self.check(c)?]
            .iter()
            .map(|&i| self.corners[i])
            .collect())
    }
    pub fn area(&self, c: HexCell) -> Result<f64, HexError> {
        let p = self.center(c)?;
        let v = self.boundary(c)?;
        Ok((0..v.len())
            .map(|i| signed_triangle_area([p, v[i], v[(i + 1) % v.len()]]))
            .sum())
    }
    pub fn point_to_cell(&self, p: Vec3) -> Result<HexCell, HexError> {
        let p = inverse_project(p)?;
        let mesh = self.primal_mesh();
        let face = self.locator.locate(p)?.face;
        let mut v = mesh.faces()[face as usize][0] as u64;
        loop {
            let mut best = v;
            let mut score = (p - mesh.vertices()[v as usize]).length_squared();
            for &n in &self.adjacent[v as usize] {
                let next = (p - mesh.vertices()[n as usize]).length_squared();
                if next < score {
                    score = next;
                    best = n;
                }
            }
            if best == v {
                break;
            }
            v = best;
        }
        // Resolve all tied sites against a fixed peak, avoiding tolerance
        // chains that could make a greedy walk oscillate.
        let peak = (p - mesh.vertices()[v as usize]).length_squared();
        let tolerance = crate::hex_metric::tie_tolerance(peak);
        let mut seen = BTreeSet::from([v]);
        let mut pending = VecDeque::from([v]);
        while let Some(at) = pending.pop_front() {
            for &n in &self.adjacent[at as usize] {
                if ((p - mesh.vertices()[n as usize]).length_squared() - peak).abs() <= tolerance
                    && seen.insert(n)
                {
                    pending.push_back(n);
                }
            }
        }
        Ok(HexCell {
            resolution: self.resolution,
            vertex: *seen.first().unwrap(),
        })
    }
}
