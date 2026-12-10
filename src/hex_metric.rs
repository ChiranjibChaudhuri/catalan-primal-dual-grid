//! Sparse metric evaluation of the multi-aperture dual embeddings.
//!
//! Stars are checked for local Delaunay convexity. A global Voronoi
//! interpretation requires the entire embedding to be Delaunay; these local
//! checks do not certify arbitrary custom meshes globally.
use crate::{
    Vec3,
    hex_a3::{HexA3, HexCell, HexError},
    mesh::signed_triangle_area,
    projection::inverse_project,
};
use std::{
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
};

/// Hasher for the query caches' integer keys (vertex and face IDs). The
/// caches are only probed and counted, never iterated, so the map type
/// affects speed alone; this avoids the per-probe cost of the default
/// SipHash and of a B-tree descent.
#[derive(Default)]
struct IdHasher(u64);
impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        // SplitMix64 finalizer: consecutive IDs spread over all buckets.
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u8(b);
        }
    }
    fn write_u8(&mut self, i: u8) {
        self.0 = self.0.rotate_left(8) ^ u64::from(i);
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = self.0.rotate_left(29).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i;
    }
}
type IdMap<K, V> = HashMap<K, V, BuildHasherDefault<IdHasher>>;

/// An f64 direction can be displaced by O(epsilon) in each coordinate.
/// For squared chord distance the corresponding uncertainty is O(epsilon*d).
pub(crate) fn tie_tolerance(distance_squared: f64) -> f64 {
    24.0 * f64::EPSILON * distance_squared.sqrt()
        + 64.0 * f64::EPSILON * distance_squared
        + 64.0 * f64::EPSILON.powi(2)
}

pub struct HexQuery<'a> {
    grid: &'a HexA3,
    sites: IdMap<u64, Vec3>,
    budget: usize,
    // A face is shared by three cell boundaries. Keep its strictly validated
    // geometry local to this immutable-grid query, with a bounded cache.
    faces: IdMap<(u8, u64), (Vec3, f64)>,
    face_budget: usize,
}
impl<'a> HexQuery<'a> {
    pub fn new(grid: &'a HexA3, max_sites: usize) -> Self {
        Self {
            grid,
            sites: IdMap::default(),
            budget: max_sites,
            faces: IdMap::default(),
            face_budget: max_sites.saturating_mul(2),
        }
    }
    /// Drop every cached site and face, keeping the allocations. Values never
    /// depend on the cache, so this only changes speed.
    pub fn clear_cache(&mut self) {
        self.sites.clear();
        self.faces.clear();
    }
    pub fn evaluated_sites(&self) -> usize {
        self.sites.len()
    }
    pub fn center(&mut self, cell: HexCell) -> Result<Vec3, HexError> {
        if cell.vertex >= self.grid.cell_count(cell.resolution)? {
            return Err(HexError::InvalidIndex);
        }
        self.site(cell.vertex, cell.resolution)
    }
    fn site(&mut self, vertex: u64, level: u8) -> Result<Vec3, HexError> {
        if let Some(&p) = self.sites.get(&vertex) {
            return Ok(p);
        }
        if self.sites.len() >= self.budget {
            return Err(HexError::ResourceLimit);
        }
        let p = if vertex < self.grid.base().vertices().len() as u64 {
            self.grid.base().vertices()[vertex as usize]
        } else {
            let born = (1..=level)
                .find(|&k| vertex < self.grid.cell_count(k).unwrap())
                .ok_or(HexError::InvalidIndex)?;
            if matches!(
                self.grid.geometry(),
                crate::hex_a3::HexGeometry::Intrinsic
                    | crate::hex_a3::HexGeometry::SliceDice
                    | crate::hex_a3::HexGeometry::SmoothCatalan
            ) {
                self.grid.intrinsic_site(vertex, born)?
            } else {
                let dependencies = self.grid.birth_dependencies(vertex, born)?;
                let mut point = Vec3::ZERO;
                for (id, weight) in dependencies {
                    point += self.site(id, born - 1)? * weight;
                }
                let unit = point.normalize();
                if !unit.is_finite() {
                    return Err(HexError::NotDelaunay);
                }
                self.grid.correct_birth_site(vertex, born, unit)?
            }
        };
        if !p.is_finite() {
            return Err(HexError::NotDelaunay);
        }
        if self.sites.len() >= self.budget {
            return Err(HexError::ResourceLimit);
        }
        self.sites.insert(vertex, p);
        Ok(p)
    }
    fn face_points(&mut self, w: u8, f: u64) -> Result<[Vec3; 3], HexError> {
        let [a, b, c] = self.grid.face_vertices(w, f)?;
        Ok([self.site(a, w)?, self.site(b, w)?, self.site(c, w)?])
    }
    fn face_geometry(&mut self, level: u8, face: u64) -> Result<(Vec3, f64), HexError> {
        self.face_geometry_with(level, face, true)
    }
    /// Circumcenter and smallest strict local Delaunay margin of a face.
    /// Without `check` (valid only up to the verified level, where the check
    /// cannot fail) the opposite vertices are skipped and the margin is NaN;
    /// such a cached entry is recomputed when a checked value is needed.
    fn face_geometry_with(
        &mut self,
        level: u8,
        face: u64,
        check: bool,
    ) -> Result<(Vec3, f64), HexError> {
        if let Some(&geometry) = self.faces.get(&(level, face)) {
            if !(check && geometry.1.is_nan()) {
                return Ok(geometry);
            }
        }
        #[cfg(test)]
        FACE_GEOMETRY_EVALUATIONS.with(|count| count.set(count.get() + 1));
        let points = self.face_points(level, face)?;
        let c = circumcenter(points)?;
        let radius = (c - points[0]).length_squared();
        let mut min_margin = if check { f64::INFINITY } else { f64::NAN };
        for axis in (0..3).filter(|_| check) {
            let (g, j) = self.grid.face_neighbor(level, face, axis)?;
            let v = self.grid.face_vertices(level, g)?[j];
            let opposite = self.site(v, level)?;
            let other = (c - opposite).length_squared();
            if other - radius <= 256.0 * f64::EPSILON * (other + radius) {
                return Err(HexError::NotDelaunay);
            }
            let margin = (other - radius) / (other + radius);
            if !margin.is_finite() {
                return Err(HexError::NotDelaunay);
            }
            min_margin = min_margin.min(margin);
        }
        let geometry = (c, min_margin);
        // Cache saturation only loses reuse. It must not reject a query that
        // fits the existing site budget or skip any strict validity check.
        if self.faces.len() < self.face_budget || self.faces.contains_key(&(level, face)) {
            self.faces.insert((level, face), geometry);
        }
        Ok(geometry)
    }
    pub fn boundary(&mut self, cell: HexCell) -> Result<Vec<Vec3>, HexError> {
        // Up to the exhaustively verified level the strict checks cannot
        // fail, so the lattice path skips them; the ring is the same.
        let check = self
            .grid
            .verified_delaunay_level()
            .is_none_or(|v| cell.resolution > v);
        if self.lattice_boundary(cell) {
            if let Some((ring, _)) = self.grid.four_slice_dice_star(cell, check, None)? {
                return Ok(ring);
            }
        }
        Ok(self.generic_boundary(cell, check)?.0)
    }
    /// The lattice paths evaluate the few sites of one star without the site
    /// cache. Below this budget the generic path could fail with
    /// `ResourceLimit` even on an empty cache; it keeps that behavior.
    fn lattice_allowed(&self) -> bool {
        self.budget >= 16
    }
    /// Boundaries take the lattice path once a level has more cells than a
    /// quarter of the site budget. Below that, a batch of boundaries reuses
    /// most cached faces, which beats recomputing the seven sites of a star.
    fn lattice_boundary(&self, cell: HexCell) -> bool {
        self.lattice_allowed()
            && self
                .grid
                .cell_count(cell.resolution)
                .is_ok_and(|n| n > self.budget as u64 / 4)
    }
    pub(crate) fn boundary_with_margin(
        &mut self,
        cell: HexCell,
    ) -> Result<(Vec<Vec3>, f64), HexError> {
        if self.lattice_boundary(cell) {
            if let Some(value) = self.grid.four_slice_dice_star(cell, true, None)? {
                return Ok(value);
            }
        }
        self.generic_boundary(cell, true)
    }
    #[cfg(test)]
    pub(crate) fn generic_boundary_for_tests(
        &mut self,
        cell: HexCell,
    ) -> Result<(Vec<Vec3>, f64), HexError> {
        self.generic_boundary(cell, true)
    }
    /// Boundary ring and smallest margin through the site and face caches,
    /// for every aperture and geometry (`check` as in `face_geometry_with`).
    fn generic_boundary(
        &mut self,
        cell: HexCell,
        check: bool,
    ) -> Result<(Vec<Vec3>, f64), HexError> {
        let center = self.center(cell)?;
        let fan = self.grid.fan(cell)?;
        let mut ring = Vec::with_capacity(fan.len());
        let mut min_margin = f64::INFINITY;
        for (f, _) in fan {
            let (c, margin) = self.face_geometry_with(cell.resolution, f, check)?;
            min_margin = min_margin.min(margin);
            ring.push(c);
        }
        if polygon_area(center, &ring) < 0.0 {
            ring.reverse()
        }
        Ok((ring, min_margin))
    }
    pub fn area(&mut self, cell: HexCell) -> Result<f64, HexError> {
        let p = self.center(cell)?;
        let ring = self.boundary(cell)?;
        Ok(polygon_area(p, &ring))
    }
    pub fn point_to_cell(&mut self, p: Vec3, w: u8) -> Result<HexCell, HexError> {
        self.grid.cell_count(w)?;
        let p = inverse_project(p)?;
        let face = self.grid.locate_base_face(p)?;
        // The lattice fast path settles most points with the walk's answer.
        // Up to the exhaustively verified level the walk's final re-check is
        // skipped; above it the same re-check runs on lattice sites, and any
        // failure is left to the walk, which reports it. The fast path
        // recomputes its sites, so it is used only where the level does not
        // fit in the site cache; below that, cached sites make the walk faster.
        if self.lattice_allowed() && self.grid.cell_count(w)? > self.budget as u64 {
            if let Some((vertex, sites)) = self.grid.four_slice_dice_lookup(face, p, w)? {
                let cell = HexCell {
                    resolution: w,
                    vertex,
                };
                if self.grid.verified_delaunay_level().is_some_and(|v| w <= v)
                    || self
                        .grid
                        .four_slice_dice_star(cell, true, Some(sites))?
                        .is_some()
                {
                    return Ok(cell);
                }
            }
        }
        self.walk_to_cell(p, face, w)
    }
    /// The general lookup of `point_to_cell` after the base face is found:
    /// a greedy walk on the Delaunay graph, the tie search, and the strict
    /// re-check of the answer's faces above the verified level.
    pub(crate) fn walk_to_cell(&mut self, p: Vec3, face: u32, w: u8) -> Result<HexCell, HexError> {
        let (start_level, mut current) = if w >= 1
            && matches!(
                self.grid.geometry(),
                crate::hex_a3::HexGeometry::SliceDice
                    | crate::hex_a3::HexGeometry::Intrinsic
                    | crate::hex_a3::HexGeometry::SmoothCatalan
            ) {
            if let Some(corners) = self.grid.intrinsic_warm_start(face, p, w)? {
                let mut best = corners[0];
                let mut best_d = (p - self.site(best, w)?).length_squared();
                for &v in &corners[1..] {
                    let d = (p - self.site(v, w)?).length_squared();
                    if d < best_d {
                        best_d = d;
                        best = v;
                    }
                }
                (w, best)
            } else {
                (0, u64::from(self.grid.base().faces()[face as usize][0]))
            }
        } else {
            (0, u64::from(self.grid.base().faces()[face as usize][0]))
        };
        // Squared distances to the neighbours of `current` at the last level,
        // from the final descent step; the tie search starts from them.
        let mut around: Vec<(u64, f64)> = Vec::with_capacity(6);
        for level in start_level..=w {
            // Retained old sites seed each level; a Delaunay graph has no
            // nonglobal local minima of distance to a spherical query point.
            let mut steps = 0;
            loop {
                steps += 1;
                if steps > self.budget {
                    return Err(HexError::ResourceLimit);
                }
                let mut best = current;
                let mut d = (p - self.site(current, level)?).length_squared();
                around.clear();
                let (ids, len) = self.grid.neighbor_ids(HexCell {
                    resolution: level,
                    vertex: current,
                })?;
                for &n in &ids[..len] {
                    let nd = (p - self.site(n, level)?).length_squared();
                    around.push((n, nd));
                    if nd < d {
                        best = n;
                        d = nd
                    }
                }
                if best == current {
                    break;
                }
                current = best;
            }
        }
        // Fixed-peak tie traversal cannot drift through a chain of tolerances.
        // Breadth-first over cells within the tolerance of the peak; `seen`
        // is also the queue, in visiting order.
        let peak = (p - self.site(current, w)?).length_squared();
        let tolerance = tie_tolerance(peak);
        let mut seen = vec![current];
        let mut next = 0;
        while let Some(&v) = seen.get(next) {
            next += 1;
            if v != current {
                around.clear();
                let (ids, len) = self.grid.neighbor_ids(HexCell {
                    resolution: w,
                    vertex: v,
                })?;
                for &n in &ids[..len] {
                    around.push((n, (p - self.site(n, w)?).length_squared()));
                }
            }
            for &(n, d) in &around {
                if (d - peak).abs() <= tolerance && !seen.contains(&n) {
                    seen.push(n);
                }
            }
        }
        let result = HexCell {
            resolution: w,
            vertex: seen.iter().copied().min().unwrap_or(current),
        };
        // Only the boundary's strict checks matter here (and the validated
        // faces they cache): the calls of `boundary_with_margin`, in its
        // order, without assembling and orienting the ring. Up to the level
        // at which every face has been verified exhaustively these checks
        // cannot fail, so they are skipped there.
        if self.grid.verified_delaunay_level().is_none_or(|v| w > v) {
            self.center(result)?;
            for (f, _) in self.grid.fan(result)? {
                self.face_geometry(w, f)?;
            }
        }
        Ok(result)
    }
}

/// Smallest strict local Delaunay margin over every face of `level`, or the
/// first failing face. Runs exactly the test of `HexQuery::face_geometry` on
/// every face, in contiguous face ranges on `threads` workers; each worker
/// clears its site cache when the `max_sites` budget is reached.
pub fn verify_delaunay_level(
    grid: &HexA3,
    level: u8,
    threads: usize,
    max_sites: usize,
) -> Result<f64, (u64, HexError)> {
    let faces = grid.face_count(level).map_err(|e| (0, e))?;
    let threads = threads.clamp(1, 256) as u64;
    let chunk = faces.div_ceil(threads);
    let results: Vec<Result<f64, (u64, HexError)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let mut query = HexQuery::new(grid, max_sites);
                    let mut min_margin = f64::INFINITY;
                    for face in (t * chunk)..((t + 1) * chunk).min(faces) {
                        let geometry = match query.face_geometry(level, face) {
                            Err(HexError::ResourceLimit) => {
                                query.clear_cache();
                                query.face_geometry(level, face)
                            }
                            other => other,
                        };
                        match geometry {
                            Ok((_, margin)) => min_margin = min_margin.min(margin),
                            Err(error) => return Err((face, error)),
                        }
                        // Each face is visited once; its cache entry is never reused.
                        query.faces.clear();
                    }
                    Ok(min_margin)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut min_margin = f64::INFINITY;
    for result in results {
        min_margin = min_margin.min(result?);
    }
    Ok(min_margin)
}

pub(crate) fn polygon_area(p: Vec3, ring: &[Vec3]) -> f64 {
    (0..ring.len())
        .map(|i| signed_triangle_area([p, ring[i], ring[(i + 1) % ring.len()]]))
        .sum()
}

/// Solve perpendicular-bisector equations in a tangent frame. Chord squared
/// lengths supply 1-cos(theta) without subtracting nearly equal dot products.
pub fn circumcenter([a, b, c]: [Vec3; 3]) -> Result<Vec3, HexError> {
    let u = b - a;
    let v = c - a;
    let e = (u - a * a.dot(u)).normalize();
    let f = a.cross(e).normalize();
    let (u1, u2, v1, v2) = (u.dot(e), u.dot(f), v.dot(e), v.dot(f));
    let det = u1 * v2 - u2 * v1;
    if !det.is_finite() || det <= 0.0 {
        return Err(HexError::NotDelaunay);
    }
    let (r, s) = (u.length_squared() / 2.0, v.length_squared() / 2.0);
    let x = (r * v2 - s * u2) / det;
    let y = (u1 * s - v1 * r) / det;
    let result = (a + x * e + y * f).normalize();
    if !result.is_finite() {
        return Err(HexError::NotDelaunay);
    }
    Ok(result)
}

#[cfg(test)]
thread_local! {
    static FACE_GEOMETRY_EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod face_cache_tests {
    use super::*;
    use crate::hex_a3::{Aperture, HexGeometry};

    // The pre-cache boundary algorithm remains an independent regression
    // oracle for ordering, arithmetic, strict checks and floating-point bits.
    fn historical_boundary(
        query: &mut HexQuery<'_>,
        cell: HexCell,
    ) -> Result<(Vec<Vec3>, f64), HexError> {
        let center = query.center(cell)?;
        let fan = query.grid.fan(cell)?;
        let mut ring = Vec::with_capacity(fan.len());
        let mut min_margin = f64::INFINITY;
        for (face, _) in fan {
            let points = query.face_points(cell.resolution, face)?;
            let c = circumcenter(points)?;
            let radius = (c - points[0]).length_squared();
            for axis in 0..3 {
                let (g, j) = query.grid.face_neighbor(cell.resolution, face, axis)?;
                let v = query.grid.face_vertices(cell.resolution, g)?[j];
                let opposite = query.site(v, cell.resolution)?;
                let other = (c - opposite).length_squared();
                if other - radius <= 256.0 * f64::EPSILON * (other + radius) {
                    return Err(HexError::NotDelaunay);
                }
                let margin = (other - radius) / (other + radius);
                if !margin.is_finite() {
                    return Err(HexError::NotDelaunay);
                }
                min_margin = min_margin.min(margin);
            }
            ring.push(c);
        }
        if polygon_area(center, &ring) < 0.0 {
            ring.reverse();
        }
        Ok((ring, min_margin))
    }

    fn boundary_bits(value: &(Vec<Vec3>, f64)) -> (Vec<[u64; 3]>, u64) {
        (
            value
                .0
                .iter()
                .map(|p| p.to_array().map(f64::to_bits))
                .collect(),
            value.1.to_bits(),
        )
    }

    fn grid(aperture: Aperture, geometry: HexGeometry) -> HexA3 {
        HexA3::with_aperture(
            crate::analytic_base::paper_pentakis_base(0, 1000).unwrap(),
            aperture,
        )
        .unwrap()
        .with_geometry(geometry)
        .unwrap()
    }

    #[test]
    fn repeated_boundary_reuses_every_validated_face() {
        let grid = HexA3::new(crate::polyhedra::icosahedron()).unwrap();
        let cell = HexCell {
            resolution: 3,
            vertex: 100,
        };
        let mut query = HexQuery::new(&grid, 10000);
        FACE_GEOMETRY_EVALUATIONS.with(|count| count.set(0));
        let first = query.boundary_with_margin(cell).unwrap();
        assert!(FACE_GEOMETRY_EVALUATIONS.with(std::cell::Cell::get) >= 5);
        FACE_GEOMETRY_EVALUATIONS.with(|count| count.set(0));
        let second = query.boundary_with_margin(cell).unwrap();
        assert_eq!(first, second);
        assert_eq!(
            FACE_GEOMETRY_EVALUATIONS.with(std::cell::Cell::get),
            0,
            "same-cell boundary recomputed validated faces"
        );
    }

    #[test]
    fn cached_boundary_center_margin_and_area_bits_match_historical_all_apertures() {
        for aperture in [
            Aperture::Three,
            Aperture::Four,
            Aperture::Seven,
            Aperture::Thirteen,
        ] {
            for geometry in [HexGeometry::Interpolating, HexGeometry::Intrinsic] {
                let grid = grid(aperture, geometry);
                let mut query = HexQuery::new(&grid, 20000);
                for level in 0..=3 {
                    let count = grid.cell_count(level).unwrap();
                    for vertex in [0, 1, count / 3, count - 1] {
                        let cell = HexCell {
                            resolution: level,
                            vertex,
                        };
                        let mut reference = HexQuery::new(&grid, 20000);
                        let expected = historical_boundary(&mut reference, cell).unwrap();
                        let cold = query.boundary_with_margin(cell).unwrap();
                        let warm = query.boundary_with_margin(cell).unwrap();
                        assert_eq!(
                            boundary_bits(&cold),
                            boundary_bits(&expected),
                            "{aperture:?} {geometry:?} {cell:?}"
                        );
                        assert_eq!(boundary_bits(&warm), boundary_bits(&expected));
                        let center = query.center(cell).unwrap();
                        assert_eq!(
                            center.to_array().map(f64::to_bits),
                            reference.center(cell).unwrap().to_array().map(f64::to_bits)
                        );
                        assert_eq!(
                            query.area(cell).unwrap().to_bits(),
                            polygon_area(center, &expected.0).to_bits()
                        );
                    }
                }
                assert!(query.faces.len() <= query.face_budget);
            }
        }
    }

    #[test]
    fn face_cache_keys_include_resolution() {
        let grid = grid(Aperture::Three, HexGeometry::Intrinsic);
        let mut query = HexQuery::new(&grid, 20000);
        let coarse = query.face_geometry(0, 0).unwrap();
        let fine = query.face_geometry(1, 0).unwrap();
        assert_ne!(
            coarse.0.to_array().map(f64::to_bits),
            fine.0.to_array().map(f64::to_bits)
        );
        assert!(query.faces.contains_key(&(0, 0)) && query.faces.contains_key(&(1, 0)));
        FACE_GEOMETRY_EVALUATIONS.with(|count| count.set(0));
        assert_eq!(query.face_geometry(0, 0).unwrap(), coarse);
        assert_eq!(query.face_geometry(1, 0).unwrap(), fine);
        assert_eq!(FACE_GEOMETRY_EVALUATIONS.with(std::cell::Cell::get), 0);
    }

    #[test]
    fn saturated_or_disabled_face_cache_recomputes_without_resource_rejection() {
        for aperture in [
            Aperture::Three,
            Aperture::Four,
            Aperture::Seven,
            Aperture::Thirteen,
        ] {
            let grid = grid(aperture, HexGeometry::Intrinsic);
            let cell = HexCell {
                resolution: 2,
                vertex: grid.cell_count(2).unwrap() / 2,
            };
            for cap in [0, 1, 2] {
                let mut query = HexQuery::new(&grid, 20000);
                query.face_budget = cap;
                let mut reference = HexQuery::new(&grid, 20000);
                let expected = historical_boundary(&mut reference, cell).unwrap();
                for _ in 0..2 {
                    FACE_GEOMETRY_EVALUATIONS.with(|count| count.set(0));
                    let actual = query.boundary_with_margin(cell).unwrap();
                    assert_eq!(boundary_bits(&actual), boundary_bits(&expected));
                    assert!(FACE_GEOMETRY_EVALUATIONS.with(std::cell::Cell::get) > 0);
                    assert!(query.faces.len() <= cap);
                }
            }
        }
        let grid = grid(Aperture::Three, HexGeometry::Interpolating);
        assert_eq!(HexQuery::new(&grid, usize::MAX).face_budget, usize::MAX);
    }

    #[test]
    fn zero_and_tiny_site_budgets_preserve_historical_error_behavior() {
        let grid = grid(Aperture::Three, HexGeometry::Interpolating);
        for budget in [0, 1, 2, 4, 8, 12, 24, 100] {
            let cell = HexCell {
                resolution: 1,
                vertex: 0,
            };
            let mut query = HexQuery::new(&grid, budget);
            let mut reference = HexQuery::new(&grid, budget);
            for _ in 0..2 {
                match (
                    query.boundary_with_margin(cell),
                    historical_boundary(&mut reference, cell),
                ) {
                    (Ok(actual), Ok(expected)) => {
                        assert_eq!(boundary_bits(&actual), boundary_bits(&expected))
                    }
                    (Err(actual), Err(expected)) => {
                        assert_eq!(actual.to_string(), expected.to_string())
                    }
                    other => panic!("budget {budget}: {other:?}"),
                }
                assert_eq!(query.evaluated_sites(), reference.evaluated_sites());
                assert!(query.faces.len() <= budget.saturating_mul(2));
            }
        }
    }

    #[test]
    fn invalid_delaunay_face_is_rejected_again_without_caching_failure() {
        let base = crate::analytic_base::paper_pentakis_base(0, 1000).unwrap();
        let degree = |v: u32| base.faces().iter().filter(|f| f.contains(&v)).count();
        let mut flipped = None;
        'faces: for (fi, face) in base.faces().iter().enumerate() {
            for axis in 0..3 {
                let a = face[axis];
                let b = face[(axis + 1) % 3];
                let c = face[(axis + 2) % 3];
                let gi = base.neighbors()[fi][axis].unwrap() as usize;
                let d = *base.faces()[gi]
                    .iter()
                    .find(|&&v| v != b && v != c)
                    .unwrap();
                if degree(a) == 5 && degree(d) == 5 && degree(b) == 6 && degree(c) == 6 {
                    let mut faces = base.faces().to_vec();
                    faces[fi] = [a, b, d];
                    faces[gi] = [a, d, c];
                    let mesh = crate::mesh::TriMesh::new(base.vertices().to_vec(), faces).unwrap();
                    flipped = Some((HexA3::new(mesh).unwrap(), fi as u64));
                    break 'faces;
                }
            }
        }
        let (grid, face) = flipped.expect("paper base has a flippable hex-hex edge");
        let mut query = HexQuery::new(&grid, 1000);
        for _ in 0..2 {
            assert!(matches!(
                query.face_geometry(0, face),
                Err(HexError::NotDelaunay)
            ));
            assert!(!query.faces.contains_key(&(0, face)));
        }
    }

    #[test]
    fn degenerate_interpolating_antipodal_edge_rejects_without_caching_nan() {
        let grid = HexA3::with_aperture(crate::polyhedra::icosahedron(), Aperture::Four).unwrap();
        let level1_edge_vertex = grid.face_vertices(1, 0).unwrap()[1];
        let deps = grid.birth_dependencies(level1_edge_vertex, 1).unwrap();
        assert_eq!(deps.len(), 2);
        let mut query = HexQuery::new(&grid, 100);
        query.sites.insert(deps[0].0, Vec3::X);
        query.sites.insert(deps[1].0, -Vec3::X);
        for _ in 0..2 {
            assert!(matches!(
                query.center(HexCell {
                    resolution: 1,
                    vertex: level1_edge_vertex,
                }),
                Err(HexError::NotDelaunay)
            ));
            assert!(!query.sites.contains_key(&level1_edge_vertex));
        }
    }
}

