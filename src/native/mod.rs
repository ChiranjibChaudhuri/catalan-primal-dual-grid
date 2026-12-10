//! Checked native operations for triangular MBD and its multi-aperture extensions.
mod capabilities;
mod data;
mod export;
mod finite_volume;
mod geometric_stencil;
mod graph;
mod hierarchy;
mod identity;
mod interop;
mod metrics;
mod query;
mod scale;
mod sets;
mod snapshot;
mod stencil;
mod support;
mod transport;
mod validation;
// Public feature modules: their items are reached as `native::region::*` and
// `native::bulk::*`, so adding an item needs no re-export here.
pub mod bulk;
pub mod region;
pub use data::DataDimension;
pub use finite_volume::FiniteVolumeStencil;
pub use geometric_stencil::{
    GeometricHierarchyStencil, OVERLAP_CLOSURE_TOLERANCE, OVERLAP_RELATIVE_THRESHOLD,
};
pub use graph::ZoneDistance;
pub use hierarchy::{HierarchyRelation, HierarchyStencil};
pub use interop::{CrsExtent, NeighborRelation};
pub use metrics::CellMetrics;
pub use sets::CompactedSet;
pub use stencil::HexStencil;
pub use transport::TangentTransportStencil;
pub use validation::{AreaStatistics, LevelValidation};

use crate::{
    Vec3,
    analytic_base::{self, BaseError},
    bim::{BimCell, BimError},
    dggs::{DggsError, Mbd},
    geographic::{Crs, GeoExtent, GeographicError, Surface},
    hex_a3::{Aperture, HexA3, HexCell, HexError, HexGeometry},
    hex_metric::HexQuery,
    mesh::TriMesh,
    polyhedra::icosahedron,
    spherical::{PolygonError, SphericalPolygon},
};

mod default_grid;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Family {
    Triangle,
    Hexagon,
    Hexagon4,
    Hexagon7,
    Hexagon13,
    /// Group repeated identical refinement steps into one logical level.
    HexPower {
        aperture: Aperture,
        steps: u8,
    },
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Zone {
    Triangle(BimCell),
    Hexagon(HexCell),
}
impl Zone {
    pub fn level(self) -> u8 {
        match self {
            Self::Triangle(c) => c.resolution,
            Self::Hexagon(c) => c.resolution,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_zones: usize,
    pub max_visits: usize,
    pub max_sites: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_zones: 100_000,
            max_visits: 1_000_000,
            max_sites: 200_000,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum NativeError {
    #[error("invalid zone or zone family for this grid")]
    InvalidZone,
    #[error("invalid, noncanonical, or foreign grid identifier")]
    InvalidId,
    #[error("invalid parameter: {0}")]
    Parameter(&'static str),
    #[error("requested result exceeds configured resource limits")]
    ResourceLimit,
    #[error("integer domain overflow")]
    Overflow,
    #[error(transparent)]
    Mbd(#[from] DggsError),
    #[error(transparent)]
    Bim(#[from] BimError),
    #[error(transparent)]
    Hex(#[from] HexError),
    #[error(transparent)]
    Base(#[from] BaseError),
    #[error(transparent)]
    Geographic(#[from] GeographicError),
    #[error(transparent)]
    Polygon(#[from] PolygonError),
}
type Result<T> = std::result::Result<T, NativeError>;
#[derive(Clone, Debug)]
enum Core {
    Triangle(Mbd),
    Hexagon(HexA3),
}
#[derive(Clone, Debug)]
pub struct NativeGrid {
    core: Core,
    surface: Surface,
    limits: Limits,
    identity: String,
    stride: u8,
}
impl NativeGrid {
    /// Select a hex metric without changing topology. Geometry is part of
    /// identity, so documents from another metric cannot be misinterpreted.
    pub fn with_hex_geometry(mut self, geometry: HexGeometry) -> Result<Self> {
        match &mut self.core {
            Core::Hexagon(grid) => *grid = grid.clone().with_geometry(geometry)?,
            Core::Triangle(_) => {
                return Err(NativeError::Parameter("hex geometry requires a hex family"));
            }
        }
        let legacy = identity::fingerprint(self.mesh(), self.family(), self.surface);
        self.identity = identity::metric_fingerprint(legacy, geometry);
        Ok(self)
    }

    pub fn hex_geometry(&self) -> Option<HexGeometry> {
        match &self.core {
            Core::Hexagon(grid) => Some(grid.geometry()),
            Core::Triangle(_) => None,
        }
    }

    fn validate_configuration(family: Family, surface: Surface, limits: Limits) -> Result<u8> {
        surface.validate()?;
        if !(4.0 * std::f64::consts::PI * surface.radius().powi(2)).is_finite()
            || surface.radius().powi(2) == 0.0
        {
            return Err(NativeError::Parameter("surface area"));
        }
        if limits.max_zones == 0 || limits.max_visits < limits.max_zones || limits.max_sites == 0 {
            return Err(NativeError::Parameter("resource limits"));
        }
        let stride = match family {
            Family::HexPower { aperture, steps } => {
                if !(2..=30).contains(&steps)
                    || aperture.ratio().checked_pow(steps as u32).is_none()
                {
                    return Err(NativeError::Parameter("composite aperture"));
                }
                steps
            }
            _ => 1,
        };
        Ok(stride)
    }
    pub fn new(mesh: TriMesh, family: Family, surface: Surface, limits: Limits) -> Result<Self> {
        let stride = Self::validate_configuration(family, surface, limits)?;
        let identity = identity::fingerprint(&mesh, family, surface);
        let core = match family {
            Family::Triangle => Core::Triangle(Mbd::new(mesh)?),
            Family::Hexagon => Core::Hexagon(HexA3::new(mesh)?),
            Family::Hexagon4 => Core::Hexagon(HexA3::with_aperture(mesh, Aperture::Four)?),
            Family::Hexagon7 => Core::Hexagon(HexA3::with_aperture(mesh, Aperture::Seven)?),
            Family::Hexagon13 => Core::Hexagon(HexA3::with_aperture(mesh, Aperture::Thirteen)?),
            Family::HexPower { aperture, steps } => {
                let grid = HexA3::with_aperture(mesh, aperture)?;
                grid.cell_count(steps)?;
                Core::Hexagon(grid)
            }
        };
        Ok(Self {
            core,
            surface,
            limits,
            identity,
            stride,
        })
    }
    pub fn icosahedral(family: Family) -> Result<Self> {
        Self::new(
            icosahedron(),
            family,
            Surface::Wgs84Authalic,
            Limits::default(),
        )
    }
    /// Build the $C^1$-smoothed `SmoothCatalan` primal/dual extension of the
    /// original 32-site Catalan seed. Public levels count only triangular
    /// refinements, with no base-resolution offset or redundant base
    /// materialization.
    pub fn smooth_catalan_with_family(
        family: Family,
        surface: Surface,
        limits: Limits,
    ) -> Result<Self> {
        if family == Family::Triangle {
            return Err(NativeError::Parameter(
                "smooth-catalan requires a hex family",
            ));
        }
        Self::validate_configuration(family, surface, limits)?;
        Self::new(analytic_base::pentakis_seed()?, family, surface, limits)?
            .with_hex_geometry(HexGeometry::SmoothCatalan)
    }
    /// Aperture-4 `SmoothCatalan` Catalan primal/dual grid on the WGS84
    /// authalic sphere.
    pub fn smooth_catalan_grid() -> Result<Self> {
        Self::smooth_catalan_with_family(
            Family::Hexagon4,
            Surface::Wgs84Authalic,
            Limits::default(),
        )
    }
    pub fn analytical(
        family: Family,
        frequency: u32,
        surface: Surface,
        limits: Limits,
        max_faces: usize,
    ) -> Result<Self> {
        Self::validate_configuration(family, surface, limits)?;
        Self::new(
            analytic_base::pentakis_base(frequency, max_faces)?,
            family,
            surface,
            limits,
        )
    }
    /// Triangular MBD with the paper's P R^k M_s reference base.
    pub fn paper(
        refinements: u8,
        surface: Surface,
        limits: Limits,
        max_faces: usize,
    ) -> Result<Self> {
        Self::validate_configuration(Family::Triangle, surface, limits)?;
        // Match the paper's reported bucket dimensions for R^0 through R^3.
        // Extend the same roughly doubled spacing at R^4 and beyond.
        let dimensions_error =
            || NativeError::Mbd(DggsError::Lookup(crate::lookup::LookupError::Dimensions));
        let factor = 1usize
            .checked_shl(refinements.into())
            .ok_or_else(dimensions_error)?;
        let (rows, cols) = match refinements {
            0 => (69, 137),
            1 => (139, 277),
            2 => (278, 555),
            3 => (555, 1109),
            _ => (
                555usize
                    .checked_mul(factor)
                    .ok_or_else(dimensions_error)?
                    .div_ceil(8),
                1109usize
                    .checked_mul(factor)
                    .ok_or_else(dimensions_error)?
                    .div_ceil(8),
            ),
        };
        crate::lookup::FaceLocator::check_dimensions(rows, cols).map_err(DggsError::from)?;
        let mesh = analytic_base::paper_pentakis_base(refinements, max_faces)?;
        let identity = identity::fingerprint(&mesh, Family::Triangle, surface);
        Ok(Self {
            core: Core::Triangle(Mbd::with_intersection_lookup(mesh, rows, cols)?),
            surface,
            limits,
            identity,
            stride: 1,
        })
    }
    /// Use the paper's base for a triangular grid or an experimental hex dual.
    pub fn paper_with_family(
        family: Family,
        refinements: u8,
        surface: Surface,
        limits: Limits,
        max_faces: usize,
    ) -> Result<Self> {
        Self::validate_configuration(family, surface, limits)?;
        if family == Family::Triangle {
            return Self::paper(refinements, surface, limits, max_faces);
        }
        let mesh = analytic_base::paper_pentakis_base(refinements, max_faces)?;
        HexA3::new(mesh.clone())?.validate_base_delaunay()?;
        Self::new(mesh, family, surface, limits)
    }
    pub fn family(&self) -> Family {
        match &self.core {
            Core::Triangle(_) => Family::Triangle,
            Core::Hexagon(g) => {
                if self.stride > 1 {
                    Family::HexPower {
                        aperture: g.aperture(),
                        steps: self.stride,
                    }
                } else {
                    match g.aperture() {
                        Aperture::Three => Family::Hexagon,
                        Aperture::Four => Family::Hexagon4,
                        Aperture::Seven => Family::Hexagon7,
                        Aperture::Thirteen => Family::Hexagon13,
                    }
                }
            }
        }
    }
    pub fn surface(&self) -> Surface {
        self.surface
    }
    pub fn limits(&self) -> Limits {
        self.limits
    }
    pub fn configuration_id(&self) -> &str {
        &self.identity
    }
    pub fn mesh(&self) -> &TriMesh {
        match &self.core {
            Core::Triangle(g) => g.mesh(),
            Core::Hexagon(g) => g.base(),
        }
    }
    pub fn max_level(&self) -> u8 {
        (0..=30)
            .rev()
            .find(|&w| self.count_zones(w).is_ok())
            .unwrap_or(0)
    }
    pub fn refinement_ratio(&self) -> u64 {
        match self.family() {
            Family::Triangle => 4,
            Family::Hexagon => 3,
            Family::Hexagon4 => 4,
            Family::Hexagon7 => 7,
            Family::Hexagon13 => 13,
            Family::HexPower { aperture, steps } => aperture.ratio().pow(steps as u32),
        }
    }
    pub fn max_parents(&self) -> usize {
        match self.family() {
            Family::Triangle => 1,
            Family::Hexagon => 3,
            Family::Hexagon4 => 2,
            Family::Hexagon7 => 1,
            Family::Hexagon13 => 1,
            Family::HexPower { aperture, steps } => match aperture {
                Aperture::Seven | Aperture::Thirteen => 1,
                Aperture::Three => 3usize.checked_pow(steps as u32).unwrap_or(usize::MAX),
                Aperture::Four => 2usize.checked_pow(steps as u32).unwrap_or(usize::MAX),
            },
        }
    }
    pub fn max_neighbors(&self) -> usize {
        match self.family() {
            Family::Triangle => 3,
            Family::Hexagon
            | Family::Hexagon4
            | Family::Hexagon7
            | Family::Hexagon13
            | Family::HexPower { .. } => 6,
        }
    }
    pub fn max_children(&self) -> usize {
        match self.family() {
            Family::Triangle => 4,
            Family::Hexagon => 7,
            Family::Hexagon4 => 7,
            Family::Hexagon7 => 7,
            Family::Hexagon13 => 13,
            Family::HexPower { aperture, steps } => {
                let bound = if aperture == Aperture::Thirteen {
                    13usize
                } else {
                    7usize
                };
                bound.checked_pow(steps as u32).unwrap_or(usize::MAX)
            }
        }
    }
    pub fn count_zones(&self, level: u8) -> Result<u128> {
        if level > 30 {
            return Err(NativeError::Parameter("level must be in 0..=30"));
        }
        match &self.core {
            Core::Triangle(g) => Ok(g.mesh().faces().len() as u128 * 4u128.pow(level as u32)),
            Core::Hexagon(g) => Ok(g.cell_count(self.core_level(level)?)? as u128),
        }
    }
    pub fn validate(&self, zone: Zone) -> Result<()> {
        match (&self.core, zone) {
            (Core::Triangle(g), Zone::Triangle(c))
                if c.is_valid() && (c.face as usize) < g.mesh().faces().len() =>
            {
                Ok(())
            }
            (Core::Hexagon(g), Zone::Hexagon(c))
                if c.vertex < g.cell_count(self.core_level(c.resolution)?)? =>
            {
                Ok(())
            }
            _ => Err(NativeError::InvalidZone),
        }
    }
    fn core_level(&self, level: u8) -> Result<u8> {
        let core = level
            .checked_mul(self.stride)
            .ok_or(NativeError::Overflow)?;
        if core > 30 {
            return Err(NativeError::Parameter(
                "level exceeds composite index domain",
            ));
        }
        Ok(core)
    }
    fn core_hex(&self, c: HexCell) -> Result<HexCell> {
        Ok(HexCell {
            resolution: self.core_level(c.resolution)?,
            vertex: c.vertex,
        })
    }
    pub fn parents(&self, zone: Zone) -> Result<Vec<Zone>> {
        self.validate(zone)?;
        Ok(match (&self.core, zone) {
            (Core::Triangle(_), Zone::Triangle(c)) => {
                c.parent().map(Zone::Triangle).into_iter().collect()
            }
            (Core::Hexagon(g), Zone::Hexagon(c)) => {
                if c.resolution == 0 {
                    Vec::new()
                } else {
                    let mut current = std::collections::BTreeSet::from([self.core_hex(c)?]);
                    for _ in 0..self.stride {
                        let mut next = std::collections::BTreeSet::new();
                        for child in current {
                            next.extend(g.parents(child)?);
                            if next.len() > self.limits.max_visits {
                                return Err(NativeError::ResourceLimit);
                            }
                        }
                        current = next;
                    }
                    current
                        .into_iter()
                        .map(|p| {
                            Zone::Hexagon(HexCell {
                                resolution: c.resolution - 1,
                                vertex: p.vertex,
                            })
                        })
                        .collect()
                }
            }
            _ => unreachable!(),
        })
    }
    pub fn primary_parent(&self, zone: Zone) -> Result<Option<Zone>> {
        Ok(self.parents(zone)?.into_iter().min())
    }
    pub fn children(&self, zone: Zone) -> Result<Vec<Zone>> {
        self.validate(zone)?;
        Ok(match (&self.core, zone) {
            (Core::Triangle(_), Zone::Triangle(c)) => {
                c.children()?.into_iter().map(Zone::Triangle).collect()
            }
            (Core::Hexagon(g), Zone::Hexagon(c)) => {
                self.count_zones(c.resolution.checked_add(1).ok_or(NativeError::Overflow)?)?;
                let mut current = std::collections::BTreeSet::from([self.core_hex(c)?]);
                for _ in 0..self.stride {
                    let mut next = std::collections::BTreeSet::new();
                    for parent in current {
                        next.extend(g.children(parent)?);
                        if next.len() > self.limits.max_zones {
                            return Err(NativeError::ResourceLimit);
                        }
                    }
                    current = next;
                }
                current
                    .into_iter()
                    .map(|p| {
                        Zone::Hexagon(HexCell {
                            resolution: c.resolution + 1,
                            vertex: p.vertex,
                        })
                    })
                    .collect()
            }
            _ => unreachable!(),
        })
    }
    pub fn neighbors(&self, zone: Zone) -> Result<Vec<Zone>> {
        self.validate(zone)?;
        Ok(match (&self.core, zone) {
            (Core::Triangle(g), Zone::Triangle(c)) => {
                g.neighbors(c)?.into_iter().map(Zone::Triangle).collect()
            }
            (Core::Hexagon(g), Zone::Hexagon(c)) => g
                .neighbors(self.core_hex(c)?)?
                .into_iter()
                .map(|p| {
                    Zone::Hexagon(HexCell {
                        resolution: c.resolution,
                        vertex: p.vertex,
                    })
                })
                .collect(),
            _ => unreachable!(),
        })
    }
    pub fn edge_count(&self, zone: Zone) -> Result<usize> {
        Ok(self.neighbors(zone)?.len())
    }
    pub fn are_neighbors(&self, a: Zone, b: Zone) -> Result<bool> {
        self.validate(a)?;
        self.validate(b)?;
        Ok(a != b && a.level() == b.level() && self.neighbors(a)?.contains(&b))
    }
    pub fn centroid_child(&self, zone: Zone) -> Result<Zone> {
        self.validate(zone)?;
        let level = zone.level().checked_add(1).ok_or(NativeError::Overflow)?;
        self.count_zones(level)?;
        Ok(match zone {
            Zone::Triangle(c) => Zone::Triangle(c.children()?[3]),
            Zone::Hexagon(c) => Zone::Hexagon(HexCell {
                resolution: level,
                vertex: c.vertex,
            }),
        })
    }
    pub fn centroid_parent(&self, zone: Zone) -> Result<Option<Zone>> {
        self.validate(zone)?;
        if zone.level() == 0 {
            return Ok(None);
        }
        Ok(match zone {
            Zone::Triangle(c) => c
                .parent()
                .filter(|p| p.children().is_ok_and(|children| children[3] == c))
                .map(Zone::Triangle),
            Zone::Hexagon(c) => (u128::from(c.vertex) < self.count_zones(c.resolution - 1)?)
                .then_some(Zone::Hexagon(HexCell {
                    resolution: c.resolution - 1,
                    vertex: c.vertex,
                })),
        })
    }
    pub fn is_centroid_child(&self, zone: Zone) -> Result<bool> {
        Ok(self.centroid_parent(zone)?.is_some())
    }
    pub fn query(&self) -> GridQuery<'_> {
        GridQuery {
            grid: self,
            hex: match &self.core {
                Core::Hexagon(g) => Some(HexQuery::new(g, self.limits.max_sites)),
                _ => None,
            },
        }
    }
    pub fn center(&self, z: Zone) -> Result<Vec3> {
        self.query().center(z)
    }
    pub fn polygon(&self, z: Zone) -> Result<SphericalPolygon> {
        self.query().polygon(z)
    }
    pub fn area(&self, z: Zone) -> Result<f64> {
        self.query().area(z)
    }
    pub fn zone_from_crs(&self, level: u8, crs: Crs, coordinates: [f64; 2]) -> Result<Zone> {
        self.query()
            .point_to_zone(self.surface.from_crs(crs, coordinates)?, level)
    }
    pub fn zone_center_crs(&self, z: Zone, crs: Crs) -> Result<[f64; 2]> {
        Ok(self.surface.to_crs(crs, self.center(z)?)?)
    }
    pub fn zone_vertices_crs(&self, z: Zone, crs: Crs) -> Result<Vec<[f64; 2]>> {
        self.polygon(z)?
            .vertices()
            .iter()
            .map(|&p| Ok(self.surface.to_crs(crs, p)?))
            .collect()
    }
    pub fn refined_vertices_crs(
        &self,
        z: Zone,
        crs: Crs,
        segments: usize,
    ) -> Result<Vec<[f64; 2]>> {
        if self
            .edge_count(z)?
            .checked_mul(segments)
            .is_none_or(|n| n > self.limits.max_visits)
        {
            return Err(NativeError::ResourceLimit);
        }
        self.polygon(z)?
            .refined(segments)?
            .into_iter()
            .map(|p| Ok(self.surface.to_crs(crs, p)?))
            .collect()
    }
    pub fn extent(&self, z: Zone) -> Result<GeoExtent> {
        Ok(GeoExtent::from_polygon(&self.polygon(z)?, self.surface)?)
    }
}
pub struct GridQuery<'a> {
    grid: &'a NativeGrid,
    hex: Option<HexQuery<'a>>,
}
impl GridQuery<'_> {
    /// Drop cached sites and faces, keeping the allocations; only speed changes.
    pub fn clear_cache(&mut self) {
        if let Some(hex) = self.hex.as_mut() {
            hex.clear_cache();
        }
    }
    pub fn center(&mut self, z: Zone) -> Result<Vec3> {
        self.grid.validate(z)?;
        Ok(match (&self.grid.core, z) {
            (Core::Triangle(g), Zone::Triangle(c)) => g.center(c)?,
            (_, Zone::Hexagon(c)) => self.hex.as_mut().unwrap().center(self.grid.core_hex(c)?)?,
            _ => unreachable!(),
        })
    }
    pub fn polygon(&mut self, z: Zone) -> Result<SphericalPolygon> {
        self.grid.validate(z)?;
        let points = match (&self.grid.core, z) {
            (Core::Triangle(g), Zone::Triangle(c)) => g.vertices(c)?.to_vec(),
            (_, Zone::Hexagon(c)) => self
                .hex
                .as_mut()
                .unwrap()
                .boundary(self.grid.core_hex(c)?)?,
            _ => unreachable!(),
        };
        Ok(SphericalPolygon::new(points)?)
    }
    pub fn area(&mut self, z: Zone) -> Result<f64> {
        Ok(self.polygon(z)?.area() * self.grid.surface.radius().powi(2))
    }
    pub fn point_to_zone(&mut self, p: Vec3, level: u8) -> Result<Zone> {
        self.grid.count_zones(level)?;
        Ok(match &self.grid.core {
            Core::Triangle(g) => Zone::Triangle(g.point_to_cell(p, level)?),
            Core::Hexagon(_) => {
                let c = self
                    .hex
                    .as_mut()
                    .unwrap()
                    .point_to_cell(p, self.grid.core_level(level)?)?;
                Zone::Hexagon(HexCell {
                    resolution: level,
                    vertex: c.vertex,
                })
            }
        })
    }
}

#[cfg(test)]
mod smooth_catalan_tests {
    use super::*;

    #[test]
    fn smooth_catalan_native_grid_snapshot_and_capabilities() {
        let smooth = NativeGrid::smooth_catalan_grid().unwrap();
        let default = NativeGrid::default_grid().unwrap();
        assert_eq!(default.hex_geometry(), Some(HexGeometry::SliceDice));
        assert_eq!(smooth.hex_geometry(), Some(HexGeometry::SmoothCatalan));
        assert_eq!(smooth.family(), Family::Hexagon4);
        assert_eq!(smooth.count_zones(0).unwrap(), 32);
        assert_eq!(smooth.count_zones(1).unwrap(), 122);
        assert_ne!(smooth.configuration_id(), default.configuration_id());

        let snapshot = smooth.configuration_snapshot().unwrap();
        assert_eq!(snapshot["hexGeometry"], "smooth-catalan");
        let replayed =
            NativeGrid::from_configuration_snapshot(&snapshot, Limits::default(), 60).unwrap();
        assert_eq!(replayed.configuration_id(), smooth.configuration_id());
        assert_eq!(replayed.hex_geometry(), Some(HexGeometry::SmoothCatalan));
        assert_eq!(replayed.configuration_snapshot().unwrap(), snapshot);

        let caps = smooth.capabilities();
        assert_eq!(caps["hexGeometry"], "SmoothCatalan");
        assert_eq!(caps["primalDualGeometry"]["smoothCatalan"], true);
        assert!(
            caps["primalDualGeometry"]["supportedHexGeometries"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v == "smooth-catalan")
        );
        assert_eq!(caps["supportMetadata"]["available"], true);
        let tri = NativeGrid::icosahedral(Family::Triangle).unwrap();
        assert_eq!(tri.capabilities()["supportMetadata"]["available"], true);

        for family in [
            Family::Hexagon,
            Family::Hexagon4,
            Family::Hexagon7,
            Family::Hexagon13,
        ] {
            let g = NativeGrid::smooth_catalan_with_family(
                family,
                Surface::Wgs84Authalic,
                Limits::default(),
            )
            .unwrap();
            let z = g.zone_at_rank(2, 0).unwrap();
            let p = g.center(z).unwrap();
            assert_eq!(g.query().point_to_zone(p, 2).unwrap(), z);
            assert!(g.area(z).unwrap() > 0.0);
        }
        assert!(
            NativeGrid::smooth_catalan_with_family(
                Family::Triangle,
                Surface::Wgs84Authalic,
                Limits::default()
            )
            .is_err()
        );
    }
}
