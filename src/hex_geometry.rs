//! Optional defect-scale calibration, shared by sparse and full realization.
use super::*;

/// Every face of the aperture-4 slice-and-dice grid up to and including this
/// level passes the strict local Delaunay test of `HexQuery::face_geometry`
/// in binary64. Established by the exhaustive check
/// `hex_metric::verify_delaunay_level` (test `exhaustive_a4_slice_dice_delaunay`,
/// run with `--ignored`); point lookup skips the per-query re-check up to this
/// level. Raising it requires re-running that check at the new level.
pub const VERIFIED_A4_SLICE_DICE_LEVEL: u8 = 13;

impl HexA3 {
    pub(crate) fn intrinsic_site(&self, vertex: u64, born: u8) -> Result<Vec3, HexError> {
        let local = vertex - self.cell_count(born - 1)?;
        let (face, bary) = match self.aperture {
            Aperture::Three => (local, [1.0 / 3.0; 3]),
            Aperture::Four => {
                let (f, axis) = self.edge_start_four(born - 1, local);
                if self.geometry == HexGeometry::SliceDice {
                    let (face, bary) = four_dyadic_lift(f, axis, born - 1);
                    return self.slice_dice_face_point(face, bary);
                }
                let mut b = [0.5; 3];
                b[axis] = 0.0;
                (f, b)
            }
            Aperture::Seven => (
                local / 3,
                [
                    [1.0 / 7.0, 2.0 / 7.0, 4.0 / 7.0],
                    [4.0 / 7.0, 1.0 / 7.0, 2.0 / 7.0],
                    [2.0 / 7.0, 4.0 / 7.0, 1.0 / 7.0],
                ][(local % 3) as usize],
            ),
            Aperture::Thirteen => (
                local / 6,
                A13_WEIGHTS[(local % 6) as usize].map(|x| f64::from(x) / 13.0),
            ),
        };
        self.intrinsic_face_point(born - 1, face, bary)
    }

    pub(crate) fn intrinsic_face_point(
        &self,
        level: u8,
        mut face: u64,
        mut bary: [f64; 3],
    ) -> Result<Vec3, HexError> {
        let ratio = self.aperture.ratio();
        for parent_level in (0..level).rev() {
            let columns = intrinsic_columns(self.aperture, (face % ratio) as usize);
            bary = std::array::from_fn(|i| (0..3).map(|j| columns[j][i] * bary[j]).sum());
            face /= ratio;
            (face, bary) = self.fold_intrinsic(parent_level, face, bary)?;
        }
        let (face, bary) = self.fold_intrinsic(0, face, bary)?;
        match self.geometry {
            HexGeometry::SliceDice => return self.slice_dice_face_point(face, bary),
            HexGeometry::SmoothCatalan => return self.smooth_catalan_face_point(face, bary),
            _ => {}
        }
        let points = self
            .base
            .face_vertices(face as u32)
            .ok_or(HexError::InvalidIndex)?;
        Ok((0..3)
            .map(|i| points[i] * bary[i])
            .sum::<Vec3>()
            .normalize())
    }

    fn fold_intrinsic(
        &self,
        level: u8,
        mut face: u64,
        mut bary: [f64; 3],
    ) -> Result<(u64, [f64; 3]), HexError> {
        // Each child simplex crosses at most one parent edge. Reflect now,
        // before another lift can lose winding around a fivefold cone.
        for _ in 0..2 {
            let axis = (0..3).min_by(|&i, &j| bary[i].total_cmp(&bary[j])).unwrap();
            if bary[axis] >= -128.0 * f64::EPSILON {
                bary = bary.map(|x| x.max(0.0));
                let sum = bary.iter().sum::<f64>();
                return Ok((face, bary.map(|x| x / sum)));
            }
            let (other, j) = self.edge_unchecked(level, face, axis);
            let mut mapped = [0.0; 3];
            mapped[j] = -bary[axis];
            mapped[(j + 1) % 3] = bary[(axis + 2) % 3] + bary[axis];
            mapped[(j + 2) % 3] = bary[(axis + 1) % 3] + bary[axis];
            bary = mapped;
            face = other;
        }
        Err(HexError::GeometryDomain)
    }

    /// Direct O(w) planar barycentric warm-start for `SliceDice`, `SmoothCatalan`,
    /// and `Intrinsic` geometries across all supported apertures. Returns the three
    /// vertex IDs of the level-`w` primal triangle containing `point`, or `None` if
    /// `point` falls outside numerical tolerance of the base chart (caller falls
    /// back to coarse-to-fine descent).
    pub(crate) fn intrinsic_warm_start(
        &self,
        base_face: u32,
        point: Vec3,
        w: u8,
    ) -> Result<Option<[u64; 3]>, HexError> {
        let mut bary = match self.geometry {
            HexGeometry::SliceDice => {
                match self.slice_dice_face_bary(u64::from(base_face), point) {
                    Ok(b) => b,
                    Err(_) => return Ok(None),
                }
            }
            HexGeometry::SmoothCatalan => {
                match self.smooth_catalan_face_bary(u64::from(base_face), point) {
                    Ok(b) => b,
                    Err(_) => return Ok(None),
                }
            }
            HexGeometry::Intrinsic => {
                let [v0, v1, v2] = self
                    .base
                    .face_vertices(base_face)
                    .ok_or(HexError::InvalidIndex)?;
                let w0 = point.dot(v1.cross(v2));
                let w1 = point.dot(v2.cross(v0));
                let w2 = point.dot(v0.cross(v1));
                let sum = w0 + w1 + w2;
                if !sum.is_finite() || sum.abs() <= 1e-14 {
                    return Ok(None);
                }
                let raw = [w0 / sum, w1 / sum, w2 / sum];
                if raw.iter().any(|&x| !x.is_finite() || x < -1e-7) {
                    return Ok(None);
                }
                let clamped = raw.map(|x| x.max(0.0));
                let csum = clamped.iter().sum::<f64>();
                clamped.map(|x| x / csum)
            }
            _ => return Ok(None),
        };
        let mut face = u64::from(base_face);
        let ratio = self.aperture.ratio();
        for level in 0..w {
            match self.aperture {
                Aperture::Four => {
                    let (child, next) = if bary[0] >= 0.5 {
                        (0u64, [2.0 * bary[0] - 1.0, 2.0 * bary[1], 2.0 * bary[2]])
                    } else if bary[1] >= 0.5 {
                        (1u64, [2.0 * bary[0], 2.0 * bary[1] - 1.0, 2.0 * bary[2]])
                    } else if bary[2] >= 0.5 {
                        (2u64, [2.0 * bary[0], 2.0 * bary[1], 2.0 * bary[2] - 1.0])
                    } else {
                        (
                            3u64,
                            [
                                1.0 - 2.0 * bary[2],
                                1.0 - 2.0 * bary[0],
                                1.0 - 2.0 * bary[1],
                            ],
                        )
                    };
                    face = (face << 2) | child;
                    let clamped = next.map(|x| x.max(0.0));
                    let sum = clamped.iter().sum::<f64>();
                    bary = if sum > 0.0 {
                        clamped.map(|x| x / sum)
                    } else {
                        [1.0 / 3.0; 3]
                    };
                }
                Aperture::Three | Aperture::Seven | Aperture::Thirteen => {
                    let Some((next_face, next_bary)) =
                        self.descend_non_nested(level, face, bary, ratio)
                    else {
                        return Ok(None);
                    };
                    face = next_face;
                    bary = next_bary;
                }
            }
        }
        Ok(Some(self.face_vertices(w, face)?))
    }

    /// Lookup fast path for the aperture-4 slice-and-dice grid, for levels
    /// whose triangulation has been verified Delaunay (so the cell of `point`
    /// is the one of its nearest site and the lattice triangles are the
    /// Delaunay triangles). It reaches the same answer as the greedy walk of
    /// `HexQuery::point_to_cell` without its topology queries or site cache,
    /// or returns `None`, and the caller then runs that walk.
    ///
    /// Sites are evaluated from integer lattice coordinates in the base face:
    /// `U / 2^w` is the same exact dyadic barycentric vector as
    /// `four_dyadic_lift` gives for that vertex, so the sites are bit-identical
    /// to `intrinsic_site`. That holds only away from base-face edges, where
    /// a lattice point has one base face, so the path requires every
    /// coordinate of the chosen corner to be at least 2 (all six neighbours
    /// interior). Like the walk, it starts from the nearest corner of the
    /// level-`w` triangle containing `point`; it answers only if every one of
    /// the six neighbours of that corner is farther by more than the tie
    /// tolerance, where the walk stops at once and its tie search finds no
    /// other cell. Anything else (a closer neighbour, a near tie, a point
    /// near a base edge or outside the chart) is left to the walk.
    pub(crate) fn four_slice_dice_lookup(
        &self,
        base_face: u32,
        point: Vec3,
        w: u8,
    ) -> Result<Option<u64>, HexError> {
        if self.aperture != Aperture::Four || self.geometry != HexGeometry::SliceDice || w == 0 {
            return Ok(None);
        }
        let Ok(mut bary) = self.slice_dice_face_bary(u64::from(base_face), point) else {
            return Ok(None);
        };
        // Same descent as `intrinsic_warm_start`, also carrying the corners
        // in lattice units 2^-level.
        let mut face = u64::from(base_face);
        let mut corners: [[u64; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        let add = |a: [u64; 3], b: [u64; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
        for _ in 0..w {
            let [p0, p1, p2] = corners;
            let (child, next, nc) = if bary[0] >= 0.5 {
                let next = [2.0 * bary[0] - 1.0, 2.0 * bary[1], 2.0 * bary[2]];
                (0u64, next, [add(p0, p0), add(p0, p1), add(p0, p2)])
            } else if bary[1] >= 0.5 {
                let next = [2.0 * bary[0], 2.0 * bary[1] - 1.0, 2.0 * bary[2]];
                (1u64, next, [add(p0, p1), add(p1, p1), add(p1, p2)])
            } else if bary[2] >= 0.5 {
                let next = [2.0 * bary[0], 2.0 * bary[1], 2.0 * bary[2] - 1.0];
                (2u64, next, [add(p0, p2), add(p1, p2), add(p2, p2)])
            } else {
                let next = [
                    1.0 - 2.0 * bary[2],
                    1.0 - 2.0 * bary[0],
                    1.0 - 2.0 * bary[1],
                ];
                (3u64, next, [add(p0, p1), add(p1, p2), add(p0, p2)])
            };
            face = (face << 2) | child;
            corners = nc;
            let clamped = next.map(|x| x.max(0.0));
            let sum = clamped.iter().sum::<f64>();
            bary = if sum > 0.0 {
                clamped.map(|x| x / sum)
            } else {
                [1.0 / 3.0; 3]
            };
        }
        let scale = 0.5f64.powi(i32::from(w));
        let site = |u: [u64; 3]| {
            self.slice_dice_face_point(u64::from(base_face), u.map(|x| x as f64 * scale))
        };
        // The walk's start: the nearest corner, the first one on equality.
        let mut best = 0;
        let mut best_d = f64::INFINITY;
        let mut corner_d = [0.0; 3];
        for (k, &u) in corners.iter().enumerate() {
            if u.contains(&0) {
                return Ok(None);
            }
            let Ok(s) = site(u) else { return Ok(None) };
            corner_d[k] = (point - s).length_squared();
            if corner_d[k] < best_d {
                best_d = corner_d[k];
                best = k;
            }
        }
        let c = corners[best];
        if c.iter().any(|&x| x < 2) {
            return Ok(None);
        }
        let tolerance = crate::hex_metric::tie_tolerance(best_d);
        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    continue;
                }
                let mut u = c;
                u[i] += 1;
                u[j] -= 1;
                // The other two corners are neighbours too; reuse their distance.
                let d = match corners.iter().position(|&k| k == u) {
                    Some(k) => corner_d[k],
                    None => {
                        let Ok(s) = site(u) else { return Ok(None) };
                        (point - s).length_squared()
                    }
                };
                if d - best_d <= tolerance {
                    return Ok(None);
                }
            }
        }
        Ok(Some(self.face_vertices(w, face)?[best]))
    }

    fn descend_non_nested(
        &self,
        level: u8,
        face: u64,
        bary: [f64; 3],
        ratio: u64,
    ) -> Option<(u64, [f64; 3])> {
        let mut best: Option<(u64, [f64; 3], f64)> = None;
        let accept = |cand: [f64; 3]| -> [f64; 3] {
            let clamped = cand.map(|x| x.max(0.0));
            let sum = clamped.iter().sum::<f64>();
            if sum > 0.0 {
                clamped.map(|x| x / sum)
            } else {
                [1.0 / 3.0; 3]
            }
        };
        for local in 0..ratio as usize {
            let cand = invert_intrinsic(self.aperture, local, bary);
            let min_c = cand[0].min(cand[1]).min(cand[2]);
            if min_c >= -1e-12 {
                return Some((ratio * face + local as u64, accept(cand)));
            }
            if best.is_none_or(|(_, _, m)| min_c > m) {
                best = Some((ratio * face + local as u64, cand, min_c));
            }
        }
        let overhang = match self.aperture {
            Aperture::Three => 1.0 / 3.0 + 1e-7,
            Aperture::Seven => 1.0 / 7.0 + 1e-7,
            Aperture::Thirteen => 2.0 / 13.0 + 1e-7,
            Aperture::Four => 0.0,
        };
        for axis in 0..3 {
            if bary[axis] > overhang {
                continue;
            }
            let (g, j) = self.edge_unchecked(level, face, axis);
            let mut bg = [0.0; 3];
            bg[j] = -bary[axis];
            bg[(j + 1) % 3] = bary[(axis + 2) % 3] + bary[axis];
            bg[(j + 2) % 3] = bary[(axis + 1) % 3] + bary[axis];
            let eg = (j + 1) % 3;
            let locals: &[usize] = match self.aperture {
                Aperture::Three => &[eg],
                Aperture::Seven => &[2 * eg, 2 * eg + 1],
                Aperture::Thirteen => &[4 + 3 * eg, 4 + 3 * eg + 1, 4 + 3 * eg + 2],
                Aperture::Four => &[],
            };
            for &local in locals {
                let cand = invert_intrinsic(self.aperture, local, bg);
                let min_c = cand[0].min(cand[1]).min(cand[2]);
                if min_c >= -1e-12 {
                    return Some((ratio * g + local as u64, accept(cand)));
                }
                if best.is_none_or(|(_, _, m)| min_c > m) {
                    best = Some((ratio * g + local as u64, cand, min_c));
                }
            }
        }
        best.and_then(|(f, cand, min_c)| (min_c >= -1e-6).then(|| (f, accept(cand))))
    }
    pub fn geometry(&self) -> HexGeometry {
        self.geometry
    }

    pub fn with_geometry(mut self, geometry: HexGeometry) -> Result<Self, HexError> {
        self.slice_frames = if geometry == HexGeometry::SliceDice {
            Some(Arc::new(self.slice_dice_frames()?))
        } else {
            None
        };
        self.smooth_frames = if geometry == HexGeometry::SmoothCatalan {
            Some(self.smooth_catalan_frames()?)
        } else {
            None
        };
        #[cfg(feature = "experimental-pentagon-calibration")]
        if geometry == HexGeometry::BalancedPentagons {
            self.validate_regular_pentagons()?;
        }
        self.geometry = geometry;
        self.verified_delaunay_level = (geometry == HexGeometry::SliceDice
            && self.aperture == Aperture::Four
            && self.is_canonical_pentakis_base())
        .then_some(VERIFIED_A4_SLICE_DICE_LEVEL);
        Ok(self)
    }

    /// Bit-exact comparison with `analytic_base::pentakis_seed()`.
    fn is_canonical_pentakis_base(&self) -> bool {
        let Ok(seed) = crate::analytic_base::pentakis_seed() else {
            return false;
        };
        seed.faces() == self.base.faces()
            && seed.vertices().len() == self.base.vertices().len()
            && seed
                .vertices()
                .iter()
                .zip(self.base.vertices())
                .all(|(a, b)| a.to_array().map(f64::to_bits) == b.to_array().map(f64::to_bits))
    }

    #[cfg(feature = "experimental-pentagon-calibration")]
    fn validate_regular_pentagons(&self) -> Result<(), HexError> {
        if self.pentagons.len() != 12
            || self.base.faces().iter().any(|face| {
                face.iter()
                    .filter(|&&v| self.pentagons.contains(&u64::from(v)))
                    .count()
                    > 1
            })
        {
            return Err(HexError::GeometryDomain);
        }
        for &vertex in &self.pentagons {
            let center = self.base.vertices()[vertex as usize];
            let ring = self.neighbors(HexCell {
                resolution: 0,
                vertex,
            })?;
            let points: Vec<_> = ring
                .iter()
                .map(|v| self.base.vertices()[v.vertex as usize])
                .collect();
            let radii: Vec<_> = points
                .iter()
                .map(|&p| (p - center).length_squared())
                .collect();
            if radii[0] <= 0.0 || radii.iter().any(|&r| (r / radii[0] - 1.0).abs() > 1e-8) {
                return Err(HexError::GeometryDomain);
            }
            let tangents: Vec<_> = points
                .iter()
                .map(|&p| {
                    let d = p - center;
                    (d - center * center.dot(d)).normalize()
                })
                .collect();
            let x = tangents[0];
            let y = center.cross(x);
            let mut angles: Vec<_> = tangents.iter().map(|p| p.dot(y).atan2(p.dot(x))).collect();
            angles.sort_by(f64::total_cmp);
            for i in 0..5 {
                let gap = (angles[(i + 1) % 5] - angles[i]).rem_euclid(std::f64::consts::TAU);
                if (gap - std::f64::consts::TAU / 5.0).abs() > 1e-8 {
                    return Err(HexError::GeometryDomain);
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "experimental-pentagon-calibration")]
    fn calibration_at(&self, born: u8) -> Result<&BTreeMap<u64, u64>, HexError> {
        self.cell_count(born)?;
        let cache = &self.calibration[born as usize];
        if cache.get().is_none() {
            let old = self.cell_count(born - 1)?;
            let mut map = BTreeMap::new();
            for &vertex in &self.pentagons {
                for neighbor in self.neighbors(HexCell {
                    resolution: born,
                    vertex,
                })? {
                    if neighbor.vertex < old || map.insert(neighbor.vertex, vertex).is_some() {
                        return Err(HexError::GeometryDomain);
                    }
                }
            }
            // Concurrent readers compute the same immutable topology map.
            let _ = cache.set(map);
        }
        Ok(cache.get().expect("calibration initialized above"))
    }

    #[cfg(feature = "experimental-pentagon-calibration")]
    pub(crate) fn correct_birth_site(
        &self,
        vertex: u64,
        born: u8,
        point: Vec3,
    ) -> Result<Vec3, HexError> {
        if self.geometry != HexGeometry::BalancedPentagons {
            return Ok(point);
        }
        let Some(&pentagon) = self.calibration_at(born)?.get(&vertex) else {
            return Ok(point);
        };
        let center = self.base.vertices()[pentagon as usize];
        let delta = point - center;
        let tangent = delta - center * center.dot(delta);
        if !tangent.is_finite() || tangent.length_squared() == 0.0 {
            return Err(HexError::NotDelaunay);
        }
        let count = self.cell_count(born)? as f64;
        let psi = std::f64::consts::TAU / 5.0;
        let t_area = (std::f64::consts::TAU / (5.0 * count)).tan();
        let t = (t_area / (psi.sin() - t_area * psi.cos())).sqrt();
        let theta = 2.0 * (2.0 * t * (std::f64::consts::PI / 5.0).cos() / (1.0 - t * t)).atan();
        Ok((center * theta.cos() + tangent.normalize() * theta.sin()).normalize())
    }

    #[cfg(not(feature = "experimental-pentagon-calibration"))]
    pub(crate) fn correct_birth_site(
        &self,
        _vertex: u64,
        _born: u8,
        point: Vec3,
    ) -> Result<Vec3, HexError> {
        Ok(point)
    }
}

/// Child-face corners in an equilateral parent chart, including reflected
/// neighbor-face sites. Every column sums to one; edges scale by 1/sqrt(a).
/// Exact aperture-4 lift of the midpoint of the edge opposite `axis` in face
/// `face` of level `level` to its base face, in integers. Every barycentric
/// coordinate on the way is a dyadic rational with at most `level + 1`
/// fractional bits, so the floating-point lift of `intrinsic_face_point`
/// (columns of 0, 1/2 and 1; no reflection, as no coordinate goes negative)
/// is exact too and both give the same bits; the result is the input of
/// `fold_intrinsic` at level 0, which leaves exact non-negative coordinates
/// summing to one unchanged.
pub(crate) fn four_dyadic_lift(mut face: u64, axis: usize, level: u8) -> (u64, [f64; 3]) {
    let mut c = [1u64; 3];
    c[axis] = 0;
    for _ in 0..level {
        let [x, y, z] = c;
        c = match face & 3 {
            0 => [2 * x + y + z, y, z],
            1 => [x, x + 2 * y + z, z],
            2 => [x, y, x + y + 2 * z],
            _ => [x + z, x + y, y + z],
        };
        face >>= 2;
    }
    let scale = 0.5f64.powi(i32::from(level) + 1);
    (face, c.map(|v| v as f64 * scale))
}

fn intrinsic_columns(aperture: Aperture, local: usize) -> [[f64; 3]; 3] {
    let cyclic = |v: [f64; 3], e: usize| std::array::from_fn(|i| v[(i + 3 - e) % 3]);
    let unit = |i: usize| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 });
    match aperture {
        Aperture::Three => [
            unit(local),
            cyclic([2.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0], local),
            [1.0 / 3.0; 3],
        ],
        Aperture::Four => {
            let ab = [0.5, 0.5, 0.0];
            let bc = [0.0, 0.5, 0.5];
            let ca = [0.5, 0.0, 0.5];
            match local {
                0 => [unit(0), ab, ca],
                1 => [ab, unit(1), bc],
                2 => [ca, bc, unit(2)],
                _ => [ab, bc, ca],
            }
        }
        Aperture::Seven => {
            if local == 6 {
                return [
                    [1.0 / 7.0, 2.0 / 7.0, 4.0 / 7.0],
                    [4.0 / 7.0, 1.0 / 7.0, 2.0 / 7.0],
                    [2.0 / 7.0, 4.0 / 7.0, 1.0 / 7.0],
                ];
            }
            let e = local / 2;
            let fa = cyclic([4.0 / 7.0, 1.0 / 7.0, 2.0 / 7.0], e);
            let fb = cyclic([2.0 / 7.0, 4.0 / 7.0, 1.0 / 7.0], e);
            let ga = cyclic([5.0 / 7.0, 3.0 / 7.0, -1.0 / 7.0], e);
            if local % 2 == 0 {
                [unit(e), ga, fa]
            } else {
                [fa, ga, fb]
            }
        }
        Aperture::Thirteen => {
            if local < 4 {
                return A13_CENTER[local].map(|i| A13_WEIGHTS[i].map(|x| f64::from(x) / 13.0));
            }
            let e = (local - 4) / 3;
            let fa = cyclic([9.0 / 13.0, 1.0 / 13.0, 3.0 / 13.0], e);
            let fm = cyclic([6.0 / 13.0, 5.0 / 13.0, 2.0 / 13.0], e);
            let fb = cyclic([3.0 / 13.0, 9.0 / 13.0, 1.0 / 13.0], e);
            let ga = cyclic([10.0 / 13.0, 4.0 / 13.0, -1.0 / 13.0], e);
            let gm = cyclic([7.0 / 13.0, 8.0 / 13.0, -2.0 / 13.0], e);
            match (local - 4) % 3 {
                0 => [unit(e), ga, fa],
                1 => [fa, ga, fm],
                _ => [fm, gm, fb],
            }
        }
    }
}

fn invert_intrinsic(aperture: Aperture, local: usize, bary: [f64; 3]) -> [f64; 3] {
    let cols = intrinsic_columns(aperture, local);
    let c0 = Vec3::from_array(cols[0]);
    let c1 = Vec3::from_array(cols[1]);
    let c2 = Vec3::from_array(cols[2]);
    let b = Vec3::from_array(bary);
    let scale = aperture.ratio() as f64;
    [
        b.dot(c1.cross(c2)) * scale,
        c0.dot(b.cross(c2)) * scale,
        c0.dot(c1.cross(b)) * scale,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{analytic_base::paper_pentakis_base, hex_metric::HexQuery};

    #[test]
    fn all_intrinsic_child_charts_are_oriented_similarities() {
        for aperture in [
            Aperture::Three,
            Aperture::Four,
            Aperture::Seven,
            Aperture::Thirteen,
        ] {
            for local in 0..aperture.ratio() as usize {
                let c = intrinsic_columns(aperture, local);
                for b in c {
                    assert!((b.iter().sum::<f64>() - 1.0).abs() < 5e-16);
                }
                let crossed: Vec<_> = (0..3)
                    .filter(|&i| c.iter().any(|b| b[i] < -1e-15))
                    .collect();
                assert!(crossed.len() <= 1);
                if let Some(&i) = crossed.first() {
                    for b in c {
                        for j in 0..3 {
                            if i != j {
                                assert!(b[j] + b[i] >= -1e-15);
                            }
                        }
                    }
                }
                for i in 0..3 {
                    let square = (0..3)
                        .map(|j| (c[i][j] - c[(i + 1) % 3][j]).powi(2))
                        .sum::<f64>()
                        / 2.0;
                    assert!((square * aperture.ratio() as f64 - 1.0).abs() < 1e-14);
                }
                let det = (c[1][1] - c[0][1]) * (c[2][2] - c[0][2])
                    - (c[1][2] - c[0][2]) * (c[2][1] - c[0][1]);
                assert!((det * aperture.ratio() as f64 - 1.0).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn intrinsic_face_charts_agree_at_every_shared_vertex() {
        let base = paper_pentakis_base(0, 60).unwrap();
        for aperture in [
            Aperture::Three,
            Aperture::Four,
            Aperture::Seven,
            Aperture::Thirteen,
        ] {
            let grid = HexA3::with_aperture(base.clone(), aperture)
                .unwrap()
                .with_geometry(HexGeometry::Intrinsic)
                .unwrap();
            let mut q = HexQuery::new(&grid, 10000);
            for level in 0..=2 {
                for f in 0..grid.face_count(level).unwrap() {
                    for (corner, vertex) in grid
                        .face_vertices(level, f)
                        .unwrap()
                        .into_iter()
                        .enumerate()
                    {
                        let b = std::array::from_fn(|i| if i == corner { 1.0 } else { 0.0 });
                        let p = grid.intrinsic_face_point(level, f, b).unwrap();
                        let actual = q
                            .center(HexCell {
                                resolution: level,
                                vertex,
                            })
                            .unwrap();
                        assert!(
                            (p - actual).length() < 2e-14,
                            "{aperture:?} level={level} face={f} corner={corner}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn intrinsic_deep_defect_neighborhood_is_delaunay() {
        let base = paper_pentakis_base(4, 16000).unwrap();
        let grid = HexA3::new(base)
            .unwrap()
            .with_geometry(HexGeometry::Intrinsic)
            .unwrap();
        let cell = HexCell {
            resolution: 7,
            vertex: 1866242,
        };
        let mut q = HexQuery::new(&grid, 10000);
        let mut max_delta = 0.0_f64;
        let mut min_margin = f64::INFINITY;
        for (f, _) in grid.fan(cell).unwrap() {
            let ids = grid.face_vertices(7, f).unwrap();
            let points = ids.map(|vertex| {
                q.center(HexCell {
                    resolution: 7,
                    vertex,
                })
                .unwrap()
            });
            let center = crate::hex_metric::circumcenter(points).unwrap();
            let radius = (center - points[0]).length_squared();
            for (i, point) in points.iter().enumerate() {
                let chart = grid
                    .intrinsic_face_point(
                        7,
                        f,
                        std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }),
                    )
                    .unwrap();
                max_delta = max_delta.max((chart - *point).length());
                let (g, j) = grid.face_neighbor(7, f, i).unwrap();
                let opposite = q
                    .center(HexCell {
                        resolution: 7,
                        vertex: grid.face_vertices(7, g).unwrap()[j],
                    })
                    .unwrap();
                let other = (center - opposite).length_squared();
                let margin = (other - radius) / (other + radius);
                min_margin = min_margin.min(margin);
            }
        }
        assert!(max_delta < 1e-14);
        assert!(min_margin > 0.4);
        assert!(q.area(cell).is_ok());
    }

    #[test]
    fn intrinsic_deep_shared_edges_and_corners_remain_consistent() {
        let base = paper_pentakis_base(4, 16000).unwrap();
        for aperture in [
            Aperture::Three,
            Aperture::Four,
            Aperture::Seven,
            Aperture::Thirteen,
        ] {
            let grid = HexA3::with_aperture(base.clone(), aperture)
                .unwrap()
                .with_geometry(HexGeometry::Intrinsic)
                .unwrap();
            for level in 0..=30 {
                let Ok(nf) = grid.face_count(level) else {
                    continue;
                };
                let mut q = HexQuery::new(&grid, 1000);
                for f in [0, 1, nf / 3, nf / 2, nf - 1] {
                    let ids = grid.face_vertices(level, f).unwrap();
                    for (axis, &vertex) in ids.iter().enumerate() {
                        let (g, j) = grid.face_neighbor(level, f, axis).unwrap();
                        let b = std::array::from_fn(|i| if i == axis { 0.0 } else { 0.5 });
                        let c = std::array::from_fn(|i| if i == j { 0.0 } else { 0.5 });
                        let p = grid.intrinsic_face_point(level, f, b).unwrap();
                        let r = grid.intrinsic_face_point(level, g, c).unwrap();
                        assert!((p - r).length() < 5e-14, "{aperture:?} {level} {f} {axis}");
                        let corner = grid
                            .intrinsic_face_point(
                                level,
                                f,
                                std::array::from_fn(|i| if i == axis { 1.0 } else { 0.0 }),
                            )
                            .unwrap();
                        let site = q
                            .center(HexCell {
                                resolution: level,
                                vertex,
                            })
                            .unwrap();
                        assert!((site - corner).length() < 5e-14);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod dyadic_lift_tests {
    use super::*;

    fn grid() -> HexA3 {
        HexA3::with_aperture(
            crate::analytic_base::pentakis_seed().unwrap(),
            Aperture::Four,
        )
        .unwrap()
        .with_geometry(HexGeometry::SliceDice)
        .unwrap()
    }

    /// The generic floating-point lift that `four_dyadic_lift` replaces.
    fn generic_site(grid: &HexA3, vertex: u64, born: u8) -> Vec3 {
        let local = vertex - grid.cell_count(born - 1).unwrap();
        let (f, axis) = grid.edge_start_four(born - 1, local);
        let mut b = [0.5; 3];
        b[axis] = 0.0;
        grid.intrinsic_face_point(born - 1, f, b).unwrap()
    }

    fn bits(p: Vec3) -> [u64; 3] {
        p.to_array().map(f64::to_bits)
    }

    #[test]
    fn dyadic_lift_is_bit_identical_for_every_site_to_level_7() {
        let grid = grid();
        for born in 1..=7u8 {
            for vertex in grid.cell_count(born - 1).unwrap()..grid.cell_count(born).unwrap() {
                assert_eq!(
                    bits(grid.intrinsic_site(vertex, born).unwrap()),
                    bits(generic_site(&grid, vertex, born)),
                    "level {born} vertex {vertex}"
                );
            }
        }
    }

    #[test]
    fn dyadic_lift_is_bit_identical_for_sampled_sites_to_the_last_level() {
        let grid = grid();
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut checked = 0;
        for born in 8..=30u8 {
            // Aperture-4 indices leave u64 above the last representable level.
            let Ok(hi) = grid.cell_count(born) else { break };
            let lo = grid.cell_count(born - 1).unwrap();
            checked = born;
            for k in 0..4000u64 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                // Both ends of the range, then uniform samples.
                let vertex = match k {
                    0 => lo,
                    1 => hi - 1,
                    _ => lo + s % (hi - lo),
                };
                assert_eq!(
                    bits(grid.intrinsic_site(vertex, born).unwrap()),
                    bits(generic_site(&grid, vertex, born)),
                    "level {born} vertex {vertex}"
                );
            }
        }
        assert!(checked >= 25, "only checked to level {checked}");
    }

    /// The fast path answers only where the full walk gives the same cell.
    /// Levels beyond the verified one are included: the comparison does not
    /// rely on the skipped re-check.
    #[test]
    fn slice_dice_fast_path_agrees_with_the_walk() {
        let fast = grid();
        let mut walk_grid = grid();
        walk_grid.verified_delaunay_level = None;
        let mut walk = crate::hex_metric::HexQuery::new(&walk_grid, 200_000);
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut unit = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        for w in 1..=18u8 {
            let (mut hits, n) = (0, 20_000);
            for _ in 0..n {
                let z = 2.0 * unit() - 1.0;
                let t = std::f64::consts::TAU * unit();
                let r = (1.0 - z * z).max(0.0).sqrt();
                let p = crate::projection::inverse_project(Vec3::new(r * t.cos(), r * t.sin(), z))
                    .unwrap();
                let face = fast.locate_base_face(p).unwrap();
                if let Some(v) = fast.four_slice_dice_lookup(face, p, w).unwrap() {
                    hits += 1;
                    let expected = match walk.point_to_cell(p, w) {
                        Err(HexError::ResourceLimit) => {
                            walk.clear_cache();
                            walk.point_to_cell(p, w)
                        }
                        other => other,
                    }
                    .unwrap();
                    assert_eq!(v, expected.vertex, "level {w} point {p:?}");
                }
            }
            eprintln!("level {w}: fast path answered {hits}/{n}");
            if w >= 7 {
                assert!(hits * 10 >= n * 9, "level {w}: only {hits}/{n}");
            }
        }
    }
}
