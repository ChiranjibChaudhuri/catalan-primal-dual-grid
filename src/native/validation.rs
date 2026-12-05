use super::*;
#[derive(Clone, Debug)]
pub struct AreaStatistics {
    pub min_ratio: f64,
    pub max_ratio: f64,
    pub mean_ratio: f64,
    pub std_ratio: f64,
    pub cv: f64,
    pub rmse_ratio: f64,
}
/// Complete numerical audit of one level, not an all-level proof.
#[derive(Clone, Debug)]
pub struct LevelValidation {
    pub level: u8,
    pub checked_zones: u128,
    pub neighbor_links: u128,
    pub triangles: u128,
    pub pentagons: u128,
    pub hexagons: u128,
    pub reference_area_m2: f64,
    pub total_area_steradians: f64,
    pub area_closure_residual: f64,
    pub area_closure_tolerance: f64,
    pub min_delaunay_margin: Option<f64>,
    pub area: AreaStatistics,
}
impl NativeGrid {
    pub fn validate_level(&self, level: u8) -> Result<LevelValidation> {
        let count = self.count_zones(level)?;
        let work = count
            .checked_mul((self.max_neighbors() + 1) as u128)
            .ok_or(NativeError::Overflow)?;
        let is_hex = self.family() != Family::Triangle;
        if work > self.limits.max_visits as u128
            || (is_hex && count > self.limits.max_sites as u128)
        {
            return Err(NativeError::ResourceLimit);
        }
        let sphere_area = 4.0 * std::f64::consts::PI;
        let ideal = sphere_area / count as f64;
        let reference_area_m2 = ideal * self.surface.radius().powi(2);
        if reference_area_m2 <= 0.0 || !reference_area_m2.is_finite() {
            return Err(NativeError::Parameter(
                "reference area is not representable",
            ));
        }
        let mut query = self.query();
        let mut total = CompensatedSum::default();
        let mut squared_error = CompensatedSum::default();
        let mut mean = 0.0;
        let mut m2 = 0.0;
        let mut min_ratio = f64::INFINITY;
        let mut max_ratio = 0.0_f64;
        let (mut triangles, mut pentagons, mut hexagons, mut neighbor_links) =
            (0u128, 0u128, 0u128, 0u128);
        let mut min_delaunay = f64::INFINITY;
        for rank in 0..count {
            let zone = self.zone_at_rank(level, rank)?;
            let (polygon, margin) = query.metric_polygon(zone)?;
            let area = polygon.area();
            if !area.is_finite() || area <= 0.0 || !polygon.contains(query.center(zone)?) {
                return Err(NativeError::Parameter(
                    "invalid cell geometry in level audit",
                ));
            }
            if let Some(m) = margin {
                min_delaunay = min_delaunay.min(m);
            }
            match (is_hex, polygon.vertices().len()) {
                (false, 3) => triangles += 1,
                (true, 5) => pentagons += 1,
                (true, 6) => hexagons += 1,
                _ => return Err(NativeError::Parameter("invalid cell degree in level audit")),
            }
            let neighbors = self.neighbors(zone)?;
            if neighbors.len() != polygon.vertices().len()
                || neighbors
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    != neighbors.len()
            {
                return Err(NativeError::Parameter(
                    "invalid adjacency degree in level audit",
                ));
            }
            for neighbor in neighbors {
                self.validate(neighbor)?;
                if neighbor == zone
                    || neighbor.level() != level
                    || !self.neighbors(neighbor)?.contains(&zone)
                {
                    return Err(NativeError::Parameter(
                        "nonreciprocal adjacency in level audit",
                    ));
                }
                neighbor_links += 1;
            }
            total.add(area);
            let ratio = area / ideal;
            let delta = ratio - mean;
            mean += delta / (rank + 1) as f64;
            m2 += delta * (ratio - mean);
            min_ratio = min_ratio.min(ratio);
            max_ratio = max_ratio.max(ratio);
            squared_error.add((ratio - 1.0).powi(2));
        }
        if is_hex && pentagons != 12 {
            return Err(NativeError::Parameter(
                "level does not have twelve pentagons",
            ));
        }
        let residual = total.sum - sphere_area;
        let tolerance = sphere_area * 1e-9;
        if residual.abs() > tolerance {
            return Err(NativeError::Parameter("level area closure failed"));
        }
        let std_ratio = (m2.max(0.0) / count as f64).sqrt();
        Ok(LevelValidation {
            level,
            checked_zones: count,
            neighbor_links,
            triangles,
            pentagons,
            hexagons,
            reference_area_m2,
            total_area_steradians: total.sum,
            area_closure_residual: residual,
            area_closure_tolerance: tolerance,
            min_delaunay_margin: if is_hex { Some(min_delaunay) } else { None },
            area: AreaStatistics {
                min_ratio,
                max_ratio,
                mean_ratio: mean,
                std_ratio,
                cv: std_ratio / mean,
                rmse_ratio: (squared_error.sum / count as f64).sqrt(),
            },
        })
    }
}

#[derive(Default)]
struct CompensatedSum {
    sum: f64,
    error: f64,
}
impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let y = value - self.error;
        let t = self.sum + y;
        self.error = (t - self.sum) - y;
        self.sum = t;
    }
}
