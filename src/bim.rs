//! Symmetric three-coordinate Barycentric Indexing Method (BIM).
//!
//! The equations and boundary correction follow Wecker, Hall, and Samavati
//! (2024), §§3.5–3.7. `face` is the base-mesh face number `i_b`.
//!
//! Hierarchy and boundary points: for a point exactly on a lattice vertex, the
//! cell chosen at level `L + 1` is not guaranteed to be a child of the cell
//! chosen at level `L`, although both contain the point on their boundary. The
//! interior floor rule sends an edge point to the higher-index side, while the
//! §3.6 vertex correction adjusts a preferred coordinate, so a point that is an
//! edge midpoint at level `L` and a vertex at level `L + 1` can change sides.
//! This follows the source paper's rule; callers that need
//! `cell(p, L + 1).parent() == cell(p, L)` for such points must encode at the
//! finest level and take parents.

use crate::Vec3;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct BimCell {
    pub face: u32,
    pub resolution: u8,
    pub a: u32,
    pub b: u32,
    pub c: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum BimError {
    #[error("resolution {0} exceeds the maximum of 30")]
    ResolutionTooHigh(u8),
    #[error("invalid BIM cell index")]
    InvalidIndex,
    #[error("coordinates are not a finite barycentric triple")]
    InvalidBarycentric,
    #[error("base triangle must be nondegenerate, outward, and on the unit sphere")]
    InvalidBaseTriangle,
}

impl BimCell {
    /// Exact indexing for rational barycentric coordinates. u128 intermediate
    /// products support any u64 denominator without rounding or overflow.
    pub fn from_rational(
        face: u32,
        resolution: u8,
        numerators: [u64; 3],
        denominator: u64,
    ) -> Result<Self, BimError> {
        if resolution > 30 {
            return Err(BimError::ResolutionTooHigh(resolution));
        }
        if denominator == 0
            || numerators.iter().map(|&x| x as u128).sum::<u128>() != denominator as u128
        {
            return Err(BimError::InvalidBarycentric);
        }
        let r = 1u32 << resolution;
        let ix = numerators.map(|n| {
            ((((denominator - n) as u128 * r as u128) / denominator as u128) as u32).min(r - 1)
        });
        Self::finish(face, resolution, ix)
    }
    /// Encode continuous barycentric coordinates using paper Eq. (5) and §3.6.
    pub fn from_barycentric(face: u32, resolution: u8, bary: [f64; 3]) -> Result<Self, BimError> {
        if resolution > 30 {
            return Err(BimError::ResolutionTooHigh(resolution));
        }
        if bary
            .iter()
            .any(|x| !x.is_finite() || *x < -1e-12 || *x > 1.0 + 1e-12)
            || (bary.iter().sum::<f64>() - 1.0).abs() > 1e-10
        {
            return Err(BimError::InvalidBarycentric);
        }

        let r = 1u32 << resolution;
        // Clamp only values within the input validation tolerance. This avoids
        // assigning a floating-point -0 epsilon to an out-of-face cell.
        // A base-face edge belongs to this face's last row, not row r.
        // The paper's interior floor rule alone does not specify this case.
        let clamped = bary.map(|x| x.clamp(0.0, 1.0));
        let total = clamped.iter().sum::<f64>();
        let ix = clamped.map(|x| (((1.0 - x / total) * r as f64).floor() as u32).min(r - 1));
        Self::finish(face, resolution, ix)
    }

    fn finish(face: u32, resolution: u8, mut ix: [u32; 3]) -> Result<Self, BimError> {
        let r = 1u32 << resolution;
        let sum = ix.iter().map(|&v| v as u64).sum::<u64>();
        let lo = (2 * r - 2) as u64;
        let hi = (2 * r - 1) as u64;

        // Paper §3.6: vertex ties can put the sum outside the two valid bands.
        // Prefer the third component, switching to the second if the third is
        // 0 or r-1; fall back defensively to any in-bounds adjustable axis if
        // the preferred component is already at its face boundary.
        let preferred = if ix[2] == 0 || ix[2] == r - 1 { 1 } else { 2 };
        if sum > hi {
            let axis = if ix[preferred] > 0 {
                preferred
            } else {
                [2, 1, 0]
                    .into_iter()
                    .find(|&a| ix[a] > 0)
                    .ok_or(BimError::InvalidIndex)?
            };
            ix[axis] = ix[axis].checked_sub(1).ok_or(BimError::InvalidIndex)?;
        } else if sum < lo {
            let axis = if ix[preferred] < r - 1 {
                preferred
            } else {
                [2, 1, 0]
                    .into_iter()
                    .find(|&a| ix[a] < r - 1)
                    .ok_or(BimError::InvalidIndex)?
            };
            ix[axis] = ix[axis].checked_add(1).ok_or(BimError::InvalidIndex)?;
        }

        let cell = Self {
            face,
            resolution,
            a: ix[0],
            b: ix[1],
            c: ix[2],
        };
        if cell.is_valid() {
            Ok(cell)
        } else {
            Err(BimError::InvalidIndex)
        }
    }

    pub fn is_valid(self) -> bool {
        if self.resolution > 30 {
            return false;
        }
        let r = 1u64 << self.resolution;
        let sum = self.a as u64 + self.b as u64 + self.c as u64;
        (2 * r - 2..=2 * r - 1).contains(&sum)
            && [self.a, self.b, self.c].iter().all(|&x| (x as u64) < r)
    }

    /// Whether this subtriangle has the same orientation as its base triangle.
    /// The paper's resolution-1 indices show the three sum-`2r-2` corner cells
    /// aligned with the base face; sum-`2r-1` cells have opposite orientation.
    pub fn same_orientation(self) -> bool {
        self.is_valid() && (self.a as u64 + self.b as u64 + self.c as u64) % 2 == 0
    }

    /// Three counter-clockwise barycentric numerator triples, with denominator
    /// 2^resolution. This is the integer-lattice form of paper §3.7.
    pub fn lattice_vertices(self) -> Result<[[u32; 3]; 3], BimError> {
        if !self.is_valid() {
            return Err(BimError::InvalidIndex);
        }
        let r = 1u32 << self.resolution;
        let (a, b, c) = (self.a, self.b, self.c);
        let local = if self.same_orientation() {
            // floor-coordinate sum 2r-2: local (x,y,z) fractions sum to 2.
            [[a, b + 1, c + 1], [a + 1, b, c + 1], [a + 1, b + 1, c]]
        } else {
            // floor-coordinate sum 2r-1: local fractions sum to 1.
            [[a + 1, b, c], [a, b + 1, c], [a, b, c + 1]]
        };
        Ok(local.map(|[x, y, z]| [r - x, r - y, r - z]))
    }
    /// Binary lattice coordinates are exactly representable through level 30.
    pub fn planar_vertices(self) -> Result<[[f64; 3]; 3], BimError> {
        let r = (1u64 << self.resolution.min(30)) as f64;
        Ok(self.lattice_vertices()?.map(|v| v.map(|x| x as f64 / r)))
    }

    /// Analytically constructed spherical corners, evaluated in f64 under the
    /// paper's radial inverse projection. Planar edges become great circles.
    pub fn spherical_vertices(self, base: [Vec3; 3]) -> Result<[Vec3; 3], BimError> {
        let bary = self.planar_vertices()?;
        let [a, b, c] = base;
        let n = (b - a).cross(c - a);
        if base
            .iter()
            .any(|p| !p.is_finite() || (p.length() - 1.0).abs() > 1e-12)
            || n.length_squared() < 1e-28
            || n.dot(a) <= 1e-14 * n.length()
        {
            return Err(BimError::InvalidBaseTriangle);
        }
        Ok(bary.map(|w| (base[0] * w[0] + base[1] * w[1] + base[2] * w[2]).normalize()))
    }

    /// Parent index, paper §3.10: integer divide each coordinate by two.
    pub fn parent(self) -> Option<Self> {
        if self.resolution == 0 || !self.is_valid() {
            return None;
        }
        let p = Self {
            face: self.face,
            resolution: self.resolution - 1,
            a: self.a / 2,
            b: self.b / 2,
            c: self.c / 2,
        };
        p.is_valid().then_some(p)
    }

    /// Four children, calculated entirely with integer arithmetic.
    /// The three corner children precede the central child.
    pub fn children(self) -> Result<[Self; 4], BimError> {
        if !self.is_valid() || self.resolution >= 30 {
            return Err(BimError::InvalidIndex);
        }
        let offsets = if self.same_orientation() {
            [[0, 1, 1], [1, 0, 1], [1, 1, 0], [1, 1, 1]]
        } else {
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]
        };
        Ok(offsets.map(|[a, b, c]| Self {
            face: self.face,
            resolution: self.resolution + 1,
            a: 2 * self.a + a,
            b: 2 * self.b + b,
            c: 2 * self.c + c,
        }))
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn finish_defensively_selects_in_bounds_axis() {
        // r = 2, lo = 2, hi = 3. ix = [0, 1, 0] has sum = 1 < lo with ix[2] == 0
        // and preferred axis 1 already at r - 1 = 1; fallback must increment an
        // in-bounds axis instead of overflowing row r.
        let cell = BimCell::finish(0, 1, [0, 1, 0]).unwrap();
        assert!(cell.is_valid());
        assert_eq!([cell.a, cell.b, cell.c], [0, 1, 1]);

        // Paper §3.6 vertex tie still prefers axis 1 when ix[2] == r - 1 and ix[1] > 0.
        let tie = BimCell::finish(0, 2, [3, 2, 3]).unwrap();
        assert_eq!([tie.a, tie.b, tie.c], [3, 1, 3]);
    }
}
