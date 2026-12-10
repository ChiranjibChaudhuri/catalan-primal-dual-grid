//! Optional defect-scale calibration, shared by sparse and full realization.
use super::*;

/// Every face of the aperture-4 slice-and-dice grid up to and including this
/// level passes the strict local Delaunay test of `HexQuery::face_geometry`
/// in binary64. Established by the exhaustive check
/// `hex_metric::verify_delaunay_level` (test `exhaustive_a4_slice_dice_delaunay`,
/// run with `--ignored`, or `examples/verify_delaunay_levels.rs`); point lookup
/// and boundaries skip the per-query re-check up to this level. Raising it
/// requires re-running that check at the new level. Level 14 (1.6e10 faces)
/// took 30 min on 18 threads; the smallest margin, 0.4679, is the same at
/// every level from 10 to 14.
pub const VERIFIED_A4_SLICE_DICE_LEVEL: u8 = 14;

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

    /// Lookup fast path for the aperture-4 slice-and-dice grid. It reaches
    /// the same answer as the greedy walk of `HexQuery::point_to_cell`
    /// without its topology queries or site cache, or returns `None`, and the
    /// caller then runs that walk. The answer comes with the sites it
    /// evaluated, which `four_slice_dice_star` can reuse.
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
    /// near a base edge or outside the chart) is left to the walk. The walk's
    /// re-check of the Delaunay property around the answer is not done here.
    pub(crate) fn four_slice_dice_lookup(
        &self,
        base_face: u32,
        point: Vec3,
        w: u8,
    ) -> Result<Option<(u64, LatticeSites)>, HexError> {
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
        for _ in 0..w {
            let (child, next) = if bary[0] >= 0.5 {
                (0, [2.0 * bary[0] - 1.0, 2.0 * bary[1], 2.0 * bary[2]])
            } else if bary[1] >= 0.5 {
                (1, [2.0 * bary[0], 2.0 * bary[1] - 1.0, 2.0 * bary[2]])
            } else if bary[2] >= 0.5 {
                (2, [2.0 * bary[0], 2.0 * bary[1], 2.0 * bary[2] - 1.0])
            } else {
                (
                    3,
                    [
                        1.0 - 2.0 * bary[2],
                        1.0 - 2.0 * bary[0],
                        1.0 - 2.0 * bary[1],
                    ],
                )
            };
            face = (face << 2) | child;
            corners = four_child_corners(corners, child);
            let clamped = next.map(|x| x.max(0.0));
            let sum = clamped.iter().sum::<f64>();
            bary = if sum > 0.0 {
                clamped.map(|x| x / sum)
            } else {
                [1.0 / 3.0; 3]
            };
        }
        let mut sites = LatticeSites::new(u64::from(base_face), w);
        // The walk's start: the nearest corner, the first one on equality.
        let mut best = 0;
        let mut best_d = f64::INFINITY;
        let mut corner_d = [0.0; 3];
        for (k, &u) in corners.iter().enumerate() {
            let Some(s) = sites.get(self, u) else {
                return Ok(None);
            };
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
                        let Some(s) = sites.get(self, u) else {
                            return Ok(None);
                        };
                        (point - s).length_squared()
                    }
                };
                if d - best_d <= tolerance {
                    return Ok(None);
                }
            }
        }
        Ok(Some((self.face_vertices(w, face)?[best], sites)))
    }

    /// Boundary of an aperture-4 slice-and-dice cell from lattice
    /// coordinates: the same ring, and with `check` the same strict local
    /// Delaunay test and smallest margin, as `HexQuery::boundary_with_margin`,
    /// bit for bit, or `None`, and the caller then runs that function.
    ///
    /// The fan faces and their vertex order come from the topology (`fan_ids`);
    /// the corners of each face are found by descending its index, and the
    /// vertex across edge `axis` of a face is the lattice reflection
    /// `U[axis+1] + U[axis+2] - U[axis]`. Every lattice point used must be
    /// strictly inside one base face (all coordinates at least 1), where its
    /// site is bit-identical to `intrinsic_site`; each face then gives the
    /// same circumcenter and the same comparisons as `face_geometry`. Without
    /// `check` the six opposite sites are not evaluated and the margin is
    /// infinite; that is only valid up to the verified level. A face that
    /// would fail a check, or any point near a base edge, gives `None`.
    pub(crate) fn four_slice_dice_star(
        &self,
        cell: HexCell,
        check: bool,
        sites: Option<LatticeSites>,
    ) -> Result<Option<(Vec<Vec3>, f64)>, HexError> {
        let w = cell.resolution;
        if self.aperture != Aperture::Four || self.geometry != HexGeometry::SliceDice || w == 0 {
            return Ok(None);
        }
        let Ok((fan, len)) = self.fan_ids(cell) else {
            return Ok(None);
        };
        let (base, first) = four_face_lattice(w, fan[0].0);
        let center_u = first[fan[0].1];
        let mut sites = match sites {
            Some(s) if s.base == base && s.level == w => s,
            _ => LatticeSites::new(base, w),
        };
        let Some(center) = sites.get(self, center_u) else {
            return Ok(None);
        };
        let mut ring = Vec::with_capacity(len);
        let mut min_margin = f64::INFINITY;
        for &(face, slot) in &fan[..len] {
            let (b, corners) = four_face_lattice(w, face);
            if b != base || corners[slot] != center_u {
                return Ok(None);
            }
            let mut points = [Vec3::ZERO; 3];
            for (p, &u) in points.iter_mut().zip(&corners) {
                let Some(s) = sites.get(self, u) else {
                    return Ok(None);
                };
                *p = s;
            }
            let Ok(c) = crate::hex_metric::circumcenter(points) else {
                return Ok(None);
            };
            if check {
                let radius = (c - points[0]).length_squared();
                for axis in 0..3 {
                    let (a, b, o) = (
                        corners[(axis + 1) % 3],
                        corners[(axis + 2) % 3],
                        corners[axis],
                    );
                    let mut u = [0u64; 3];
                    for k in 0..3 {
                        // A coordinate of 0 would put the vertex on a base edge.
                        if a[k] + b[k] <= o[k] {
                            return Ok(None);
                        }
                        u[k] = a[k] + b[k] - o[k];
                    }
                    let Some(opposite) = sites.get(self, u) else {
                        return Ok(None);
                    };
                    let other = (c - opposite).length_squared();
                    if other - radius <= 256.0 * f64::EPSILON * (other + radius) {
                        return Ok(None);
                    }
                    let margin = (other - radius) / (other + radius);
                    if !margin.is_finite() {
                        return Ok(None);
                    }
                    min_margin = min_margin.min(margin);
                }
            }
            ring.push(c);
        }
        if crate::hex_metric::polygon_area(center, &ring) < 0.0 {
            ring.reverse()
        }
        Ok(Some((ring, min_margin)))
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
/// Children of an aperture-4 face in lattice coordinates, in the vertex order
/// of `vertices_four` (`advance_vertices_four`).
fn four_child_corners([p0, p1, p2]: [[u64; 3]; 3], child: u64) -> [[u64; 3]; 3] {
    let add = |a: [u64; 3], b: [u64; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    match child {
        0 => [add(p0, p0), add(p0, p1), add(p0, p2)],
        1 => [add(p0, p1), add(p1, p1), add(p1, p2)],
        2 => [add(p0, p2), add(p1, p2), add(p2, p2)],
        _ => [add(p0, p1), add(p1, p2), add(p0, p2)],
    }
}

/// Base face and corner lattice coordinates (units 2^-w, in `face_vertices`
/// order) of level-`w` face `f` of the aperture-4 grid.
fn four_face_lattice(w: u8, f: u64) -> (u64, [[u64; 3]; 3]) {
    let mut corners = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for k in (0..u32::from(w)).rev() {
        corners = four_child_corners(corners, (f >> (2 * k)) & 3);
    }
    (f >> (2 * u32::from(w)), corners)
}

/// Sites of the aperture-4 slice-and-dice grid at one level, evaluated from
/// integer lattice coordinates strictly inside one base face and memoized
/// for the few points of one star.
pub(crate) struct LatticeSites {
    base: u64,
    level: u8,
    scale: f64,
    points: [([u64; 3], Vec3); 16],
    len: usize,
}

impl LatticeSites {
    fn new(base: u64, level: u8) -> Self {
        Self {
            base,
            level,
            scale: 0.5f64.powi(i32::from(level)),
            points: [([0; 3], Vec3::ZERO); 16],
            len: 0,
        }
    }

    /// The site, or `None` on a base edge (a zero coordinate), outside the
    /// chart or if not finite; the generic path then decides.
    fn get(&mut self, grid: &HexA3, u: [u64; 3]) -> Option<Vec3> {
        if u.contains(&0) {
            return None;
        }
        if let Some(&(_, p)) = self.points[..self.len].iter().find(|(k, _)| *k == u) {
            return Some(p);
        }
        let p = grid
            .slice_dice_face_point(self.base, u.map(|x| x as f64 * self.scale))
            .ok()
            .filter(|p| p.is_finite())?;
        if self.len < self.points.len() {
            self.points[self.len] = (u, p);
            self.len += 1;
        }
        Some(p)
    }
}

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
                if let Some((v, _)) = fast.four_slice_dice_lookup(face, p, w).unwrap() {
                    hits += 1;
                    let expected = match walk.walk_to_cell(p, face, w) {
                        Err(HexError::ResourceLimit) => {
                            walk.clear_cache();
                            walk.walk_to_cell(p, face, w)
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

    /// Above the verified level `point_to_cell` re-checks the answer on
    /// lattice sites; it must give the walk's cell (with its own re-check)
    /// at every level, including the deepest one.
    #[test]
    fn lookup_above_the_verified_level_agrees_with_the_walk() {
        let fast = grid();
        let mut walk_grid = grid();
        walk_grid.verified_delaunay_level = None;
        let mut query = crate::hex_metric::HexQuery::new(&fast, 200_000);
        let mut walk = crate::hex_metric::HexQuery::new(&walk_grid, 200_000);
        let mut s = 0x5851_F42D_4C95_7F2Du64;
        let mut unit = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let last = (1..=30u8).take_while(|&w| fast.cell_count(w).is_ok()).last().unwrap();
        for w in [12, 13, 14, 15, 16, 20, 24, last] {
            for _ in 0..5_000 {
                let z = 2.0 * unit() - 1.0;
                let t = std::f64::consts::TAU * unit();
                let r = (1.0 - z * z).max(0.0).sqrt();
                let p = Vec3::new(r * t.cos(), r * t.sin(), z);
                let face = walk_grid
                    .locate_base_face(crate::projection::inverse_project(p).unwrap())
                    .unwrap();
                let run = |q: &mut crate::hex_metric::HexQuery<'_>, walk_only: bool| {
                    let once = |q: &mut crate::hex_metric::HexQuery<'_>| {
                        if walk_only {
                            q.walk_to_cell(crate::projection::inverse_project(p).unwrap(), face, w)
                        } else {
                            q.point_to_cell(p, w)
                        }
                    };
                    match once(q) {
                        Err(HexError::ResourceLimit) => {
                            q.clear_cache();
                            once(q)
                        }
                        other => other,
                    }
                };
                let got = run(&mut query, false);
                let expected = run(&mut walk, true);
                assert_eq!(
                    format!("{got:?}"),
                    format!("{expected:?}"),
                    "level {w} point {p:?}"
                );
            }
        }
    }

    /// Up to the verified level `boundary` skips the strict checks and
    /// caches unchecked faces; the rings are unchanged, and a later checked
    /// call (`boundary_with_margin`) recomputes those faces and returns the
    /// historical ring and margin.
    #[test]
    fn unchecked_boundaries_share_the_face_cache_safely() {
        let grid = grid();
        for w in 1..=6u8 {
            let mut query = crate::hex_metric::HexQuery::new(&grid, 200_000);
            let n = grid.cell_count(w).unwrap();
            for vertex in (0..n).step_by(7) {
                let cell = HexCell {
                    resolution: w,
                    vertex,
                };
                let mut reference = crate::hex_metric::HexQuery::new(&grid, 200_000);
                let expected = reference.generic_boundary_for_tests(cell).unwrap();
                let ring = query.boundary(cell).unwrap();
                assert_eq!(ring_bits(&(ring, 0.0)).0, ring_bits(&expected).0, "{cell:?}");
                let checked = query.boundary_with_margin(cell).unwrap();
                assert_eq!(ring_bits(&checked), ring_bits(&expected), "{cell:?}");
                assert!(checked.1.is_finite());
            }
        }
    }

    fn ring_bits(value: &(Vec<Vec3>, f64)) -> (Vec<[u64; 3]>, u64) {
        (value.0.iter().map(|&p| bits(p)).collect(), value.1.to_bits())
    }

    /// The lattice boundary returns the generic ring and margin bit for bit,
    /// with and without the strict checks, and covers almost every cell.
    #[test]
    fn lattice_boundary_is_bit_identical_to_the_generic_one() {
        let grid = grid();
        let mut generic = crate::hex_metric::HexQuery::new(&grid, 200_000);
        let mut s = 0xD1B5_4A32_D192_ED03u64;
        let last = (1..=30u8).take_while(|&w| grid.cell_count(w).is_ok()).last().unwrap();
        for w in 1..=last {
            let n = grid.cell_count(w).unwrap();
            let cells: Vec<u64> = if n <= 3000 {
                (0..n).collect()
            } else {
                (0..3000)
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        s % n
                    })
                    .collect()
            };
            let mut hits = 0;
            for &vertex in &cells {
                let cell = HexCell {
                    resolution: w,
                    vertex,
                };
                generic.clear_cache();
                let expected = generic.generic_boundary_for_tests(cell).unwrap();
                if let Some(checked) = grid.four_slice_dice_star(cell, true, None).unwrap() {
                    hits += 1;
                    assert_eq!(ring_bits(&checked), ring_bits(&expected), "{cell:?}");
                    let (ring, margin) = grid.four_slice_dice_star(cell, false, None).unwrap().unwrap();
                    assert_eq!(ring_bits(&(ring, 0.0)).0, ring_bits(&expected).0, "{cell:?}");
                    assert_eq!(margin, f64::INFINITY);
                }
            }
            eprintln!("level {w}: lattice boundary for {hits}/{}", cells.len());
            if w >= 10 {
                assert!(hits * 100 >= cells.len() * 95, "level {w}: only {hits}");
            }
        }
    }
}

