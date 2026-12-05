//! Region covering: polygons, paths and metric-radius disks to cells
//! (`SphericalRegion`, `NativeGrid::trace_arc`, `trace_path`, `cover_region`,
//! `cover_cap`). Hexagonal families only.
//!
//! Every hexagonal cell is a convex spherical Voronoi cell, and the boundary
//! between two neighbours lies on the great circle equidistant from their
//! centres. Tracing therefore needs only point lookups and centres, and
//! covering needs no polygon clipping.
//!
//! A region is the even–odd fill of all its rings: membership flips across
//! every ring edge. The constant is fixed by the exterior ring: points just
//! on its region side (see [`RingOrientation`]) next to the midpoint of its
//! first edge are inside. For a valid polygon (simple rings, holes disjoint
//! and inside the exterior) this is the usual region. Self-intersecting rings
//! are filled by the even–odd rule; they are not validated.
use super::*;
use crate::spherical::{edge_normal, metric_angle};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Which cells a covering returns.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum CoverMode {
    /// Cells whose centre is in the region.
    Center,
    /// Cells that share at least one point with the closed region.
    Intersects,
    /// Cells entirely inside the region.
    Within,
}

/// How `SphericalRegion::from_crs` joins consecutive vertices.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EdgeKind {
    /// The minor great-circle arc.
    GreatCircle,
    /// The straight line in longitude–latitude (longitudes used as given, so
    /// a difference above 180° goes the long way), densified until every
    /// great-circle piece deviates from it by less than 1e-9 rad.
    LonLat,
}

/// Which side of the rings is the region.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RingOrientation {
    /// The exterior's side of area at most 2π, minus each hole's side of area
    /// at most 2π. Winding is ignored.
    SmallerSide,
    /// RFC 7946: the region is on the left of every ring as given, which
    /// permits regions larger than a hemisphere.
    RightHand,
}

/// Distance (rad) within which a point counts as lying on a ring edge.
const ON_EDGE: f64 = 1e-12;
/// Vertices closer than this (rad) are duplicates.
const DUPLICATE: f64 = 1e-15;
/// Maximum deviation (rad) of a densified longitude–latitude edge.
const LONLAT_DEVIATION: f64 = 1e-9;

/// A polygon with holes on the unit sphere. Ring 0 is the exterior.
#[derive(Clone, Debug)]
pub struct SphericalRegion {
    rings: Vec<Vec<Vec3>>,
    /// Per ring: the region is on the left of its edges as given.
    left: Vec<bool>,
    /// Per ring: area on the left of its edges as given.
    left_area: Vec<f64>,
    /// Points on ring edges with the known side of the region there.
    references: Vec<Reference>,
}

#[derive(Clone, Copy, Debug)]
struct Reference {
    point: Vec3,
    ring: usize,
    edge: usize,
    /// The region is on the left of `edge` next to `point`.
    left_inside: bool,
}

fn unit(p: Vec3) -> Result<Vec3> {
    if !p.is_finite() {
        return Err(NativeError::Parameter("region points must be finite"));
    }
    crate::projection::inverse_project(p)
        .map_err(|_| NativeError::Parameter("region points must be nonzero"))
}

fn plane(a: Vec3, b: Vec3) -> Vec3 {
    edge_normal(a, b).normalize_or_zero()
}

fn antipodal(a: Vec3, b: Vec3) -> bool {
    a.dot(b) < 0.0 && edge_normal(a, b).length() <= 1e-12
}

/// Validate a ring: unit vectors, duplicates (including a closing vertex)
/// dropped, at least three distinct vertices, no antipodal neighbours.
fn clean_ring(ring: Vec<Vec3>) -> Result<Vec<Vec3>> {
    let mut out: Vec<Vec3> = Vec::with_capacity(ring.len());
    for p in ring {
        let p = unit(p)?;
        if out.last().is_none_or(|&q| metric_angle(p, q) > DUPLICATE) {
            out.push(p);
        }
    }
    while out.len() > 1 && metric_angle(out[0], *out.last().unwrap()) <= DUPLICATE {
        out.pop();
    }
    if out.len() < 3 {
        return Err(NativeError::Parameter(
            "a ring needs at least three distinct vertices",
        ));
    }
    for i in 0..out.len() {
        if antipodal(out[i], out[(i + 1) % out.len()]) {
            return Err(NativeError::Parameter(
                "consecutive ring vertices must not be antipodal",
            ));
        }
    }
    Ok(out)
}

/// Area on the left of a ring: 2π minus the sum of its turning angles.
fn left_area(ring: &[Vec3]) -> f64 {
    let n = ring.len();
    let mut turning = 0.0;
    for i in 0..n {
        let (a, b, c) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
        let incoming = plane(a, b).cross(b);
        let outgoing = plane(b, c).cross(b);
        turning += incoming
            .cross(outgoing)
            .dot(b)
            .atan2(incoming.dot(outgoing));
    }
    TAU - turning
}

/// Angular distance from `p` to the minor arc `a`–`b` with unit normal `n`.
fn arc_distance(p: Vec3, a: Vec3, b: Vec3, n: Vec3) -> f64 {
    if n == Vec3::ZERO {
        return metric_angle(p, a).min(metric_angle(p, b));
    }
    if a.cross(p).dot(n) >= 0.0 && p.cross(b).dot(n) >= 0.0 {
        let s = n.dot(p);
        s.abs().atan2((p - n * s).length())
    } else {
        metric_angle(p, a).min(metric_angle(p, b))
    }
}

/// Orientation of the triangle `x y z`.
fn orient(x: Vec3, y: Vec3, z: Vec3) -> f64 {
    x.cross(y).dot(z)
}

/// Oracle crossing test between arcs `p q` and `a b` (four orientations, as
/// in S2). `None` when an endpoint lies within `ON_EDGE` of the other arc.
fn oracle_crossing(p: Vec3, q: Vec3, a: Vec3, b: Vec3) -> Option<bool> {
    let (n1, n2) = (plane(p, q), plane(a, b));
    if arc_distance(a, p, q, n1) <= ON_EDGE
        || arc_distance(b, p, q, n1) <= ON_EDGE
        || arc_distance(p, a, b, n2) <= ON_EDGE
        || arc_distance(q, a, b, n2) <= ON_EDGE
    {
        return None;
    }
    let acb = orient(p, a, q);
    let bda = orient(q, b, p);
    let cbd = orient(a, q, b);
    let dac = orient(b, p, a);
    let same = |x: f64| (x > 0.0) == (acb > 0.0) && x != 0.0;
    Some(acb != 0.0 && same(bda) && same(cbd) && same(dac))
}

impl SphericalRegion {
    /// A region from unit-vector rings (non-unit vectors are normalized).
    pub fn new(
        exterior: Vec<Vec3>,
        holes: Vec<Vec<Vec3>>,
        orientation: RingOrientation,
    ) -> Result<Self> {
        let rings = std::iter::once(exterior)
            .chain(holes)
            .map(clean_ring)
            .collect::<Result<Vec<_>>>()?;
        let left_area: Vec<f64> = rings.iter().map(|r| left_area(r)).collect();
        let left = left_area
            .iter()
            .enumerate()
            .map(|(i, &area)| match orientation {
                RingOrientation::RightHand => true,
                // The exterior keeps its smaller side; a hole removes its
                // smaller side, so the region is on its larger side.
                RingOrientation::SmallerSide => (area <= TAU) == (i == 0),
            })
            .collect();
        let mut region = Self {
            rings,
            left,
            left_area,
            references: Vec::new(),
        };
        region.references = region.make_references();
        Ok(region)
    }

    /// A region from longitude–latitude rings in `crs` on `surface`.
    /// `max_vertices` bounds the total vertex count after densification.
    pub fn from_crs(
        surface: Surface,
        crs: Crs,
        exterior: &[[f64; 2]],
        holes: &[Vec<[f64; 2]>],
        edges: EdgeKind,
        orientation: RingOrientation,
        max_vertices: usize,
    ) -> Result<Self> {
        let mut budget = max_vertices;
        let mut convert = |ring: &[[f64; 2]]| {
            let mut ring = ring.to_vec();
            if ring.len() > 1 && ring.first() == ring.last() {
                ring.pop();
            }
            crs_polyline(surface, crs, &ring, edges, true, &mut budget)
        };
        let exterior = convert(exterior)?;
        let holes = holes
            .iter()
            .map(|h| convert(h))
            .collect::<Result<Vec<_>>>()?;
        Self::new(exterior, holes, orientation)
    }

    /// The rings after validation (and densification), exterior first.
    pub fn rings(&self) -> impl ExactSizeIterator<Item = &[Vec3]> + '_ {
        self.rings.iter().map(Vec::as_slice)
    }

    /// Area in steradians: the exterior's region side minus what each hole
    /// removes (exact for valid polygons).
    pub fn area(&self) -> f64 {
        let side = |i: usize| {
            if self.left[i] {
                self.left_area[i]
            } else {
                2.0 * TAU - self.left_area[i]
            }
        };
        let removed: f64 = (1..self.rings.len()).map(|i| 2.0 * TAU - side(i)).sum();
        (side(0) - removed).max(0.0)
    }

    fn edge(&self, ring: usize, edge: usize) -> (Vec3, Vec3) {
        let r = &self.rings[ring];
        (r[edge], r[(edge + 1) % r.len()])
    }

    fn edges(&self) -> impl Iterator<Item = (usize, usize, Vec3, Vec3)> + '_ {
        self.rings
            .iter()
            .enumerate()
            .flat_map(|(i, r)| (0..r.len()).map(move |j| (i, j, r[j], r[(j + 1) % r.len()])))
    }

    /// Parity of the crossings of arc `p q` with every edge except
    /// `(ring, edge)`; `None` when a crossing is ambiguous.
    fn crossing_parity(&self, p: Vec3, q: Vec3, skip: (usize, usize)) -> Option<bool> {
        let mut odd = false;
        for (i, j, a, b) in self.edges() {
            if (i, j) != skip && oracle_crossing(p, q, a, b)? {
                odd = !odd;
            }
        }
        Some(odd)
    }

    /// Reference points with a known region side: points along the
    /// exterior's first edge (side fixed by definition, then corrected by
    /// crossings along the edge), and midpoints of a few other edges reached
    /// from the first reference by a crossing count.
    fn make_references(&self) -> Vec<Reference> {
        let (a, b) = self.edge(0, 0);
        let along = |t: f64| (a + (b - a) * t).normalize();
        let first = Reference {
            point: along(0.5),
            ring: 0,
            edge: 0,
            left_inside: self.left[0],
        };
        let mut refs = vec![first];
        for t in [0.3, 0.7, 0.15, 0.85, 0.42, 0.58] {
            let q = along(t);
            if let Some(odd) = self.crossing_parity(first.point, q, (0, 0)) {
                refs.push(Reference {
                    point: q,
                    left_inside: first.left_inside != odd,
                    ..first
                });
            }
        }
        let total: usize = self.rings.iter().map(Vec::len).sum();
        let step = (total / 8).max(1);
        let mut candidates: Vec<(usize, usize)> = (1..self.rings.len())
            .map(|i| (i, 0))
            .chain(
                self.edges()
                    .map(|(i, j, ..)| (i, j))
                    .step_by(step)
                    .chain([(0, 1), (0, self.rings[0].len() - 1)]),
            )
            .filter(|&e| e != (0, 0))
            .collect();
        candidates.dedup();
        let n0 = plane(a, b);
        for (ring, edge) in candidates.into_iter().take(16) {
            let (c, d) = self.edge(ring, edge);
            let q = (c + d).normalize();
            let nq = plane(c, d);
            let (leave, arrive) = (n0.dot(q), nq.dot(first.point));
            if leave.abs() <= ON_EDGE || arrive.abs() <= ON_EDGE || antipodal(first.point, q) {
                continue;
            }
            let mut odd = false;
            let mut ambiguous = false;
            for (i, j, e, f) in self.edges() {
                if (i, j) == (0, 0) || (i, j) == (ring, edge) {
                    continue;
                }
                match oracle_crossing(first.point, q, e, f) {
                    Some(c) => odd ^= c,
                    None => {
                        ambiguous = true;
                        break;
                    }
                }
            }
            if ambiguous {
                continue;
            }
            // Inside just after leaving `first` towards `q`, then flipped by
            // every crossing; arriving on the side of `q`'s edge facing `first`.
            let inside = ((leave > 0.0) == first.left_inside) != odd;
            refs.push(Reference {
                point: q,
                ring,
                edge,
                left_inside: inside == (arrive > 0.0),
            });
        }
        refs
    }

    /// Whether `p` is in the closed region: an independent O(vertices)
    /// crossing test over all ring edges. Points within 1e-12 rad of an edge
    /// count as inside.
    pub fn contains(&self, p: Vec3) -> bool {
        let Ok(p) = unit(p) else {
            return false;
        };
        if self
            .edges()
            .any(|(_, _, a, b)| arc_distance(p, a, b, plane(a, b)) <= ON_EDGE)
        {
            return true;
        }
        for r in &self.references {
            let (a, b) = self.edge(r.ring, r.edge);
            let side = plane(a, b).dot(p);
            if side.abs() <= ON_EDGE || antipodal(p, r.point) {
                continue;
            }
            if let Some(odd) = self.crossing_parity(p, r.point, (r.ring, r.edge)) {
                return ((side > 0.0) == r.left_inside) != odd;
            }
        }
        false
    }
}

/// Unit vectors of a longitude–latitude polyline (closed when `closed`),
/// densified along longitude–latitude lines for `EdgeKind::LonLat`.
fn crs_polyline(
    surface: Surface,
    crs: Crs,
    coordinates: &[[f64; 2]],
    edges: EdgeKind,
    closed: bool,
    budget: &mut usize,
) -> Result<Vec<Vec3>> {
    let lonlat: Vec<[f64; 2]> = coordinates
        .iter()
        .map(|&[a, b]| match crs {
            Crs::Crs84 => [a, b],
            Crs::Epsg4326 => [b, a],
        })
        .collect();
    let point = |[lon, lat]: [f64; 2]| Ok::<_, NativeError>(surface.direction(lat, lon)?);
    let mut out = Vec::new();
    let mut take = |out: &mut Vec<Vec3>, p: Vec3| {
        if *budget == 0 {
            return Err(NativeError::ResourceLimit);
        }
        *budget -= 1;
        out.push(p);
        Ok(())
    };
    let n = lonlat.len();
    for i in 0..n {
        let p = point(lonlat[i])?;
        take(&mut out, p)?;
        if edges == EdgeKind::LonLat && (closed || i + 1 < n) {
            let next = lonlat[(i + 1) % n];
            let mut pieces = Vec::new();
            densify(surface, lonlat[i], next, p, point(next)?, 0, &mut pieces)?;
            for q in pieces {
                take(&mut out, q)?;
            }
        }
    }
    Ok(out)
}

/// Interior points of the longitude–latitude line `s`–`e` (excluding both
/// ends) such that each great-circle piece deviates by less than 1e-9 rad.
fn densify(
    surface: Surface,
    s: [f64; 2],
    e: [f64; 2],
    ps: Vec3,
    pe: Vec3,
    depth: u32,
    out: &mut Vec<Vec3>,
) -> Result<()> {
    let at = |t: f64| {
        let lon = s[0] + (e[0] - s[0]) * t;
        let lat = s[1] + (e[1] - s[1]) * t;
        Ok::<_, NativeError>(surface.direction(lat, lon)?)
    };
    let pm = at(0.5)?;
    if depth >= 48 {
        return Ok(());
    }
    let n = plane(ps, pe);
    let degenerate = n == Vec3::ZERO;
    let deviation = |p: Vec3| {
        if degenerate {
            metric_angle(p, ps)
        } else {
            arc_distance(p, ps, pe, n)
        }
    };
    if (!degenerate || metric_angle(ps, pe) <= DUPLICATE)
        && deviation(at(0.25)?) < LONLAT_DEVIATION
        && deviation(pm) < LONLAT_DEVIATION
        && deviation(at(0.75)?) < LONLAT_DEVIATION
    {
        return Ok(());
    }
    let m = [(s[0] + e[0]) / 2.0, (s[1] + e[1]) / 2.0];
    densify(surface, s, m, ps, pm, depth + 1, out)?;
    out.push(pm);
    densify(surface, m, e, pm, pe, depth + 1, out)
}

/// Unit vectors of a longitude–latitude path for `NativeGrid::trace_path`,
/// densified along longitude–latitude lines for `EdgeKind::LonLat`.
/// `max_vertices` bounds the output size.
pub fn path_from_crs(
    surface: Surface,
    crs: Crs,
    points: &[[f64; 2]],
    edges: EdgeKind,
    max_vertices: usize,
) -> Result<Vec<Vec3>> {
    let mut budget = max_vertices;
    crs_polyline(surface, crs, points, edges, false, &mut budget)
}

// ------------------------------------------------------------- tracing

/// Chord length below which a sub-arc cannot hold a whole cell at any level.
const TINY: f64 = 1e-14;
/// Recursion depth at which the two end cells are accepted as consecutive.
const MAX_DEPTH: u32 = 64;

/// One covering call: a warm query (rebuilt once when its site cache fills),
/// the level, and the `max_visits` lookup budget.
struct Ctx<'a> {
    grid: &'a NativeGrid,
    query: GridQuery<'a>,
    level: u8,
    visits: usize,
}

impl<'a> Ctx<'a> {
    fn new(grid: &'a NativeGrid, level: u8) -> Result<Self> {
        if matches!(grid.core, Core::Triangle(_)) {
            return Err(NativeError::Parameter(
                "region covering requires a hexagonal grid",
            ));
        }
        grid.count_zones(level)?;
        Ok(Self {
            grid,
            query: grid.query(),
            level,
            visits: 0,
        })
    }
    fn tick(&mut self) -> Result<()> {
        self.visits += 1;
        if self.visits > self.grid.limits.max_visits {
            return Err(NativeError::ResourceLimit);
        }
        Ok(())
    }
    /// Run `f` on the query; on a full site cache rebuild it and retry once.
    fn retry<T>(&mut self, f: impl Fn(&mut GridQuery<'a>) -> Result<T>) -> Result<T> {
        match f(&mut self.query) {
            Err(NativeError::Hex(HexError::ResourceLimit)) => {
                self.query = self.grid.query();
                f(&mut self.query)
            }
            other => other,
        }
    }
    fn locate(&mut self, p: Vec3) -> Result<Zone> {
        self.tick()?;
        let level = self.level;
        self.retry(|q| q.point_to_zone(p, level))
    }
    fn center(&mut self, z: Zone) -> Result<Vec3> {
        self.retry(|q| q.center(z))
    }
    fn polygon(&mut self, z: Zone) -> Result<SphericalPolygon> {
        self.retry(|q| q.polygon(z))
    }
    fn neighbors(&mut self, z: Zone) -> Result<Vec<Zone>> {
        self.tick()?;
        self.grid.neighbors(z)
    }
}

fn arc_endpoints(a: Vec3, b: Vec3) -> Result<(Vec3, Vec3)> {
    let (a, b) = (unit(a)?, unit(b)?);
    if antipodal(a, b) {
        return Err(NativeError::Parameter(
            "arc endpoints must not be antipodal",
        ));
    }
    Ok((a, b))
}

fn push(out: &mut Vec<Zone>, z: Zone, max: usize) -> Result<()> {
    if out.last() != Some(&z) {
        if out.len() >= max {
            return Err(NativeError::ResourceLimit);
        }
        out.push(z);
    }
    Ok(())
}

/// Append the cells of arc `a`–`b` (unit, not antipodal) to `out`, starting
/// with the cell of `a`, consecutive duplicates removed. Arcs longer than
/// π/2 are split first.
fn trace_into(ctx: &mut Ctx, a: Vec3, b: Vec3, out: &mut Vec<Zone>) -> Result<()> {
    let max = ctx.grid.limits.max_zones;
    let x = ctx.locate(a)?;
    push(out, x, max)?;
    let n = plane(a, b);
    let theta = edge_normal(a, b).length().atan2(a.dot(b));
    let pieces = if n == Vec3::ZERO {
        1
    } else {
        (theta / FRAC_PI_2).ceil().max(1.0) as usize
    };
    let u = n.cross(a);
    let (mut p, mut zp) = (a, x);
    for k in 1..=pieces {
        let q = if k == pieces {
            b
        } else {
            let s = theta * k as f64 / pieces as f64;
            (a * s.cos() + u * s.sin()).normalize()
        };
        let zq = ctx.locate(q)?;
        trace_rec(ctx, p, zp, q, zq, 0, out)?;
        (p, zp) = (q, zq);
    }
    Ok(())
}

/// Exact tracing of arc `a`–`b` (at most π/2) from cell `x` (holding `a`) to
/// cell `y` (holding `b`); appends the cells after `x`, ending with `y`.
fn trace_rec(
    ctx: &mut Ctx,
    a: Vec3,
    x: Zone,
    b: Vec3,
    y: Zone,
    depth: u32,
    out: &mut Vec<Zone>,
) -> Result<()> {
    let max = ctx.grid.limits.max_zones;
    if x == y {
        return Ok(());
    }
    if depth >= MAX_DEPTH || (a - b).length() <= TINY {
        return push(out, y, max);
    }
    let m = if ctx.neighbors(x)?.contains(&y) {
        // The X|Y boundary lies on the great circle equidistant from the two
        // centres: solve (a + t (b - a)) . (cx - cy) = 0 for t.
        let d = ctx.center(x)? - ctx.center(y)?;
        let (da, db) = (a.dot(d), b.dot(d));
        let t = if da - db > 0.0 {
            (da / (da - db)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let m = (a + (b - a) * t).normalize();
        // At a tie within rounding of an end the crossing is at that end; this
        // also stops ties that flip between neighbouring lookups.
        if (m - a).length() <= TINY || (m - b).length() <= TINY {
            return push(out, y, max);
        }
        let z = ctx.locate(m)?;
        if z == x || z == y {
            // m is on the shared edge, so a..m lies in X and m..b in Y.
            return push(out, y, max);
        }
        (m, z)
    } else {
        let m = (a + b).normalize();
        (m, ctx.locate(m)?)
    };
    let (m, z) = m;
    trace_rec(ctx, a, x, m, z, depth + 1, out)?;
    trace_rec(ctx, m, z, b, y, depth + 1, out)
}

impl NativeGrid {
    /// Cells crossed by the minor great-circle arc from `a` to `b`, in path
    /// order without consecutive duplicates. Antipodal endpoints are an
    /// error. Bounded by `max_zones` (result) and `max_visits` (lookups).
    pub fn trace_arc(&self, level: u8, a: Vec3, b: Vec3) -> Result<Vec<Zone>> {
        let mut ctx = Ctx::new(self, level)?;
        let (a, b) = arc_endpoints(a, b)?;
        let mut out = Vec::new();
        trace_into(&mut ctx, a, b, &mut out)?;
        Ok(out)
    }

    /// Cells crossed by the great-circle path through `points`, in path order
    /// without consecutive duplicates.
    pub fn trace_path(&self, level: u8, points: &[Vec3]) -> Result<Vec<Zone>> {
        let mut ctx = Ctx::new(self, level)?;
        let Some(&first) = points.first() else {
            return Err(NativeError::Parameter("a path needs at least one point"));
        };
        let mut out = Vec::new();
        if points.len() == 1 {
            let z = ctx.locate(unit(first)?)?;
            push(&mut out, z, self.limits.max_zones)?;
        }
        for w in points.windows(2) {
            let (a, b) = arc_endpoints(w[0], w[1])?;
            trace_into(&mut ctx, a, b, &mut out)?;
        }
        Ok(out)
    }

    /// Cells of a region at `level`, sorted by numeric ID without duplicates.
    ///
    /// Ring edges are traced exactly and recorded per boundary cell. Cell
    /// centres are classified by counting crossings of short arcs with the
    /// edges recorded in the cells those arcs pass through, starting from the
    /// exterior's first edge, whose region side is known; the interior is
    /// then flood-filled from the inside neighbours of the boundary. Cost is
    /// proportional to boundary plus result cells. `ResourceLimit` as soon as
    /// boundary plus interior cells exceed `max_zones`.
    pub fn cover_region(
        &self,
        level: u8,
        region: &SphericalRegion,
        mode: CoverMode,
    ) -> Result<Vec<Zone>> {
        let mut ctx = Ctx::new(self, level)?;
        let max = self.limits.max_zones;
        let mut cover = Covering {
            edges: region
                .edges()
                .map(|(_, _, a, b)| (a, b, plane(a, b)))
                .collect(),
            boundary: BTreeMap::new(),
            region,
        };
        // 1. Edge registry. The first edge is traced in two halves so that
        // the cell holding its midpoint (the reference point) is known.
        let (a0, b0, n0) = cover.edges[0];
        let q0 = (a0 + b0).normalize();
        let mut start = None;
        let mut cells = Vec::new();
        for id in 0..cover.edges.len() {
            let (a, b, _) = cover.edges[id];
            cells.clear();
            if id == 0 {
                trace_into(&mut ctx, a, q0, &mut cells)?;
                start = cells.last().copied();
                trace_into(&mut ctx, q0, b, &mut cells)?;
            } else {
                trace_into(&mut ctx, a, b, &mut cells)?;
            }
            for &z in &cells {
                let recorded = cover.boundary.entry(z).or_default();
                if recorded.last() != Some(&id) {
                    recorded.push(id);
                }
            }
            if cover.boundary.len() > max {
                return Err(NativeError::ResourceLimit);
            }
        }
        // 2. Boundary cell centres. The arc from the reference cell's centre
        // to the reference point stays inside that convex cell, so only its
        // recorded edges can cross it.
        let first = start.ok_or(NativeError::InvalidZone)?;
        let c = ctx.center(first)?;
        let side = n0.dot(c);
        let others: Vec<usize> = cover.boundary[&first]
            .iter()
            .copied()
            .filter(|&id| id != 0)
            .collect();
        let inside = (side.abs() > ON_EDGE)
            .then(|| cover.parity(&others, c, q0))
            .flatten()
            .map(|odd| ((side > 0.0) == region.left[0]) != odd)
            .unwrap_or_else(|| region.contains(c));
        let mut status = BTreeMap::from([(first, (inside, c))]);
        let mut queue = VecDeque::from([first]);
        loop {
            while let Some(x) = queue.pop_front() {
                for y in ctx.neighbors(x)? {
                    if cover.boundary.contains_key(&y) && !status.contains_key(&y) {
                        let s = cover.classify_any(&mut ctx, &status, x, y)?;
                        status.insert(y, s);
                        queue.push_back(y);
                    }
                }
            }
            // A boundary component not reached yet (another ring): connect it
            // from the nearest classified centre.
            let Some(&next) = cover.boundary.keys().find(|z| !status.contains_key(z)) else {
                break;
            };
            let cn = ctx.center(next)?;
            let (&from, &(sf, cf)) = status
                .iter()
                .max_by(|p, q| p.1.1.dot(cn).total_cmp(&q.1.1.dot(cn)))
                .ok_or(NativeError::InvalidZone)?;
            let s = match cover.classify(&mut ctx, from, sf, cf, next)? {
                Some(s) => s,
                None => region.contains(cn),
            };
            status.insert(next, (s, cn));
            queue.push_back(next);
        }
        // 3-4. Seed from the non-boundary neighbours of boundary cells and
        // flood-fill through non-boundary cells.
        let mut interior = BTreeSet::new();
        let mut outside = BTreeSet::new();
        let sources: Vec<Zone> = status.keys().copied().collect();
        for x in sources {
            for n in ctx.neighbors(x)? {
                if cover.boundary.contains_key(&n) || interior.contains(&n) || outside.contains(&n)
                {
                    continue;
                }
                if !cover.classify_any(&mut ctx, &status, x, n)?.0 {
                    outside.insert(n);
                    continue;
                }
                interior.insert(n);
                let mut stack = vec![n];
                while let Some(z) = stack.pop() {
                    if cover.boundary.len() + interior.len() > max {
                        return Err(NativeError::ResourceLimit);
                    }
                    for m in ctx.neighbors(z)? {
                        if !cover.boundary.contains_key(&m) && interior.insert(m) {
                            stack.push(m);
                        }
                    }
                }
            }
        }
        if cover.boundary.len() + interior.len() > max {
            return Err(NativeError::ResourceLimit);
        }
        // 5. Modes.
        match mode {
            CoverMode::Center => interior.extend(
                status
                    .iter()
                    .filter(|(_, (inside, _))| *inside)
                    .map(|(&z, _)| z),
            ),
            CoverMode::Intersects => interior.extend(cover.boundary.keys().copied()),
            CoverMode::Within => {}
        }
        Ok(interior.into_iter().collect())
    }
}

// ------------------------------------------------------------- covering

/// Covering crossing test between arcs `p q` and `a b` with unit normals
/// `np`, `na`. `None` when an endpoint lies within `ON_EDGE` of the other
/// arc.
fn crossing(p: Vec3, q: Vec3, np: Vec3, a: Vec3, b: Vec3, na: Vec3) -> Option<bool> {
    if arc_distance(a, p, q, np) <= ON_EDGE
        || arc_distance(b, p, q, np) <= ON_EDGE
        || arc_distance(p, a, b, na) <= ON_EDGE
        || arc_distance(q, a, b, na) <= ON_EDGE
    {
        return None;
    }
    let (sa, sb) = (np.dot(a), np.dot(b));
    let (sp, sq) = (na.dot(p), na.dot(q));
    if (sa > 0.0) == (sb > 0.0) || (sp > 0.0) == (sq > 0.0) {
        return Some(false);
    }
    // Where each arc meets the other's plane, as positive combinations of its
    // endpoints; the arcs cross when that is the same point.
    let on_ab = (b * sa - a * sb) * if sa > 0.0 { 1.0 } else { -1.0 };
    let on_pq = (q * sp - p * sq) * if sp > 0.0 { 1.0 } else { -1.0 };
    Some(on_ab.dot(on_pq) > 0.0)
}

/// Status of one boundary cell: centre inside, and the centre.
type Status = (bool, Vec3);

struct Covering<'r> {
    /// Ring edges with unit plane normals; edge 0 is the exterior's first.
    edges: Vec<(Vec3, Vec3, Vec3)>,
    /// Boundary cells with the ids of the edges that pass through them.
    boundary: BTreeMap<Zone, Vec<usize>>,
    region: &'r SphericalRegion,
}

impl Covering<'_> {
    /// Parity of crossings of arc `p q` with the edges `ids`.
    fn parity(&self, ids: &[usize], p: Vec3, q: Vec3) -> Option<bool> {
        let np = plane(p, q);
        let mut odd = false;
        for &id in ids {
            let (a, b, na) = self.edges[id];
            odd ^= crossing(p, q, np, a, b, na)?;
        }
        Some(odd)
    }

    /// Whether the centre of `y` is inside, from the classified centre `cx`
    /// of `x`. The arc between the centres stays in X ∪ Y when their midpoint
    /// lies in either cell (it is equidistant from both); otherwise it is
    /// traced. Only edges recorded in the cells it passes through can cross
    /// it. `None` when a crossing is ambiguous.
    fn classify(
        &self,
        ctx: &mut Ctx,
        x: Zone,
        sx: bool,
        cx: Vec3,
        y: Zone,
    ) -> Result<Option<bool>> {
        let cy = ctx.center(y)?;
        if antipodal(cx, cy) {
            return Ok(None);
        }
        let z = ctx.locate((cx + cy).normalize())?;
        let mut ids = Vec::new();
        let mut collect = |cell: &Zone| {
            if let Some(recorded) = self.boundary.get(cell) {
                ids.extend_from_slice(recorded);
            }
        };
        if z == x || z == y {
            collect(&x);
            collect(&y);
        } else {
            let mut cells = Vec::new();
            trace_into(ctx, cx, cy, &mut cells)?;
            cells.iter().for_each(collect);
        }
        ids.sort_unstable();
        ids.dedup();
        Ok(self.parity(&ids, cx, cy).map(|odd| sx != odd))
    }

    /// Classify the centre of `y` from `x`, then from any other classified
    /// neighbour, then by `SphericalRegion::contains`.
    fn classify_any(
        &self,
        ctx: &mut Ctx,
        status: &BTreeMap<Zone, Status>,
        x: Zone,
        y: Zone,
    ) -> Result<Status> {
        let cy = ctx.center(y)?;
        let (sx, cx) = status[&x];
        if let Some(s) = self.classify(ctx, x, sx, cx, y)? {
            return Ok((s, cy));
        }
        for w in ctx.neighbors(y)? {
            if w != x
                && let Some(&(sw, cw)) = status.get(&w)
                && let Some(s) = self.classify(ctx, w, sw, cw, y)?
            {
                return Ok((s, cy));
            }
        }
        Ok((self.region.contains(cy), cy))
    }
}

// ------------------------------------------------------------------ caps

/// Angular distance from `p` to a convex cell polygon (0 inside).
fn polygon_distance(p: Vec3, polygon: &SphericalPolygon) -> f64 {
    if polygon.contains(p) {
        return 0.0;
    }
    let v = polygon.vertices();
    (0..v.len())
        .map(|i| {
            let (a, b) = (v[i], v[(i + 1) % v.len()]);
            arc_distance(p, a, b, plane(a, b))
        })
        .fold(f64::INFINITY, f64::min)
}

impl NativeGrid {
    /// Cells of the disk of geodesic radius `radius_m` (on the grid's surface
    /// radius, `0 ≤ radius_m ≤ π·R`) around `center`, sorted by numeric ID.
    /// `Center`: the cell centre is within the radius; `Intersects`: the
    /// nearest point of the cell is; `Within`: the farthest point is.
    pub fn cover_cap(
        &self,
        level: u8,
        center: Vec3,
        radius_m: f64,
        mode: CoverMode,
    ) -> Result<Vec<Zone>> {
        let mut ctx = Ctx::new(self, level)?;
        let c = unit(center)?;
        let earth = self.surface.radius();
        if !radius_m.is_finite() || radius_m < 0.0 || radius_m > PI * earth {
            return Err(NativeError::Parameter(
                "cap radius must be in 0..=pi times the surface radius",
            ));
        }
        let r = (radius_m / earth).min(PI);
        let max = self.limits.max_zones;
        let accept = |ctx: &mut Ctx, z: Zone| -> Result<bool> {
            Ok(match mode {
                // `Within` filters the `Center` set below.
                CoverMode::Center | CoverMode::Within => metric_angle(c, ctx.center(z)?) <= r,
                CoverMode::Intersects => polygon_distance(c, &ctx.polygon(z)?) <= r,
            })
        };
        // Breadth-first search from the cell holding `center`. Complete for
        // `Center` (a Delaunay graph always offers a neighbour strictly
        // closer to the query point) and for `Intersects` (the cap is
        // connected).
        let start = ctx.locate(c)?;
        let mut result = Vec::new();
        let mut seen = BTreeSet::from([start]);
        let mut queue = VecDeque::from([start]);
        while let Some(z) = queue.pop_front() {
            if !accept(&mut ctx, z)? {
                continue;
            }
            result.push(z);
            if result.len() > max {
                return Err(NativeError::ResourceLimit);
            }
            for n in ctx.neighbors(z)? {
                if seen.insert(n) {
                    queue.push_back(n);
                }
            }
        }
        if mode == CoverMode::Within {
            let mut kept = Vec::with_capacity(result.len());
            for z in result {
                if PI - polygon_distance(-c, &ctx.polygon(z)?) <= r {
                    kept.push(z);
                }
            }
            result = kept;
        }
        result.sort_unstable();
        Ok(result)
    }
}
