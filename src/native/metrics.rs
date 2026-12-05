use super::*;

/// Geodesic metrics on the configured sphere/authalic sphere, in meters.
#[derive(Clone, Debug)]
pub struct CellMetrics {
    pub edge_count: usize,
    pub area_steradians: f64,
    pub area_m2: f64,
    pub perimeter_m: f64,
    pub min_edge_m: f64,
    pub max_edge_m: f64,
    pub compactness: f64,
    pub area_ratio: f64,
    pub area_centroid: Vec3,
    pub centroid_offset_m: f64,
    pub local_delaunay_margin: Option<f64>,
}
impl NativeGrid {
    pub fn cell_metrics(&self, zone: Zone) -> Result<CellMetrics> {
        self.query().cell_metrics(zone)
    }
}
impl GridQuery<'_> {
    pub(super) fn metric_polygon(&mut self, zone: Zone) -> Result<(SphericalPolygon, Option<f64>)> {
        self.grid.validate(zone)?;
        if let Zone::Hexagon(cell) = zone {
            let core = self.grid.core_hex(cell)?;
            let (points, margin) = self.hex.as_mut().unwrap().boundary_with_margin(core)?;
            Ok((SphericalPolygon::new(points)?, Some(margin)))
        } else {
            Ok((self.polygon(zone)?, None))
        }
    }
    pub fn cell_metrics(&mut self, zone: Zone) -> Result<CellMetrics> {
        let (polygon, local_delaunay_margin) = self.metric_polygon(zone)?;
        let center = self.center(zone)?;
        let radius = self.grid.surface.radius();
        let area = polygon.area();
        let edges = polygon.edge_lengths();
        let perimeter: f64 = edges.iter().sum();
        let area_m2 = area * radius.powi(2);
        let perimeter_m = perimeter * radius;
        if !area_m2.is_finite() || area_m2 <= 0.0 || !perimeter_m.is_finite() || perimeter_m <= 0.0
        {
            return Err(NativeError::Parameter(
                "metric scaling is not representable",
            ));
        }
        let area_centroid = polygon.area_centroid()?;
        Ok(CellMetrics {
            edge_count: edges.len(),
            area_steradians: area,
            area_m2,
            perimeter_m,
            min_edge_m: edges.iter().copied().fold(f64::INFINITY, f64::min) * radius,
            max_edge_m: edges.iter().copied().fold(0.0, f64::max) * radius,
            compactness: (area * (4.0 * std::f64::consts::PI - area)).sqrt() / perimeter,
            area_ratio: area
                / (4.0 * std::f64::consts::PI / self.grid.count_zones(zone.level())? as f64),
            area_centroid,
            centroid_offset_m: crate::spherical::metric_angle(center, area_centroid) * radius,
            local_delaunay_margin,
        })
    }
}
