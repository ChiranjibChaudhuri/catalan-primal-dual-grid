//! The level-indexed Catalan primal/dual recipe, without a base-resolution offset.
use super::*;

impl NativeGrid {
    /// Build the direct slice-and-dice primal/dual extension of the original
    /// 32-site Catalan seed. Public levels count only triangular refinements.
    pub fn primal_dual(family: Family, surface: Surface, limits: Limits) -> Result<Self> {
        if family == Family::Triangle {
            return Err(NativeError::Parameter("primal/dual requires a hex family"));
        }
        Self::new(analytic_base::pentakis_seed()?, family, surface, limits)?
            .with_hex_geometry(HexGeometry::SliceDice)
    }

    /// Default aperture-4 Catalan primal/dual grid on the WGS84 authalic sphere.
    pub fn default_grid() -> Result<Self> {
        Self::primal_dual(Family::Hexagon4, Surface::Wgs84Authalic, Limits::default())
    }
}
