use super::*;
fn positive(x: f64, name: &'static str) -> Result<f64> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(NativeError::Parameter(name))
    }
}
impl NativeGrid {
    pub fn reference_area(&self, level: u8) -> Result<f64> {
        Ok(4.0 * std::f64::consts::PI * self.surface.radius().powi(2)
            / self.count_zones(level)? as f64)
    }
    /// Finest necessary level whose mean area is at most the requested area.
    pub fn level_from_area(&self, area: f64) -> Result<u8> {
        positive(area, "area")?;
        for l in 0..=self.max_level() {
            if self.reference_area(l)? <= area * (1.0 + 64.0 * f64::EPSILON) {
                return Ok(l);
            }
        }
        Ok(self.max_level())
    }
    pub fn depth_64k(&self) -> u8 {
        ((65536.0f64.ln() / (self.refinement_ratio() as f64).ln()).round()) as u8
    }
    pub fn max_index_depth(&self, parent: Zone) -> Result<u8> {
        self.validate(parent)?;
        Ok(self.max_level() - parent.level())
    }
    pub fn max_collection_depth(&self, parent: Zone) -> Result<u8> {
        self.validate(parent)?;
        let mut d = 0;
        while d < self.max_level() - parent.level()
            && (self.refinement_ratio() as u128).pow(d as u32 + 1) <= self.limits.max_zones as u128
        {
            d += 1
        }
        Ok(d)
    }
    pub fn meters_from_level(&self, parent_level: u8, depth: u8) -> Result<f64> {
        Ok(self
            .reference_area(
                parent_level
                    .checked_add(depth)
                    .ok_or(NativeError::Overflow)?,
            )?
            .sqrt())
    }
    pub fn level_from_meters(&self, meters: f64, depth: u8) -> Result<u8> {
        positive(meters, "meters")?;
        let max_level = self.max_level();
        if depth > max_level {
            return Err(NativeError::Parameter("relative depth"));
        }
        let threshold = meters * (1.0 + 64.0 * f64::EPSILON);
        for l in 0..=max_level {
            if self.meters_from_level(l, 0)? <= threshold {
                return Ok(l.saturating_sub(depth));
            }
        }
        Ok(max_level - depth)
    }
    pub fn scale_from_level(&self, level: u8, depth: u8, mm_per_pixel: f64) -> Result<f64> {
        let meters = self.meters_from_level(level, depth)?;
        let pixel_meters = positive(mm_per_pixel, "display resolution")? / 1000.0;
        positive(meters / pixel_meters, "scale denominator")
    }
    pub fn level_from_scale(&self, denominator: f64, depth: u8, mm_per_pixel: f64) -> Result<u8> {
        let denominator = positive(denominator, "scale denominator")?;
        let mm_per_pixel = positive(mm_per_pixel, "display resolution")?;
        let max_level = self.max_level();
        if depth > max_level {
            return Err(NativeError::Parameter("relative depth"));
        }
        let meters = denominator * (mm_per_pixel / 1000.0);
        if meters.is_infinite() {
            return Ok(0);
        }
        if meters == 0.0 {
            return Ok(max_level - depth);
        }
        self.level_from_meters(meters, depth)
    }
    pub fn level_from_pixels(&self, extent: GeoExtent, pixels: [u32; 2], depth: u8) -> Result<u8> {
        GeoExtent::new(extent.south, extent.west, extent.north, extent.east)?;
        if pixels.contains(&0) || depth > self.max_level() {
            return Err(NativeError::Parameter("pixels or depth"));
        }
        let radians = std::f64::consts::PI / 180.0;
        let height =
            (extent.north - extent.south) * radians * self.surface.radius() / pixels[1] as f64;
        let width = extent.longitude_span()
            * radians
            * self.surface.radius()
            * extent.midpoint()[0].to_radians().cos().abs()
            / pixels[0] as f64;
        if height == 0.0 || width == 0.0 {
            return Ok(self.max_level() - depth);
        }
        self.level_from_meters(width.min(height), depth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_and_meters_handle_extreme_exponents_without_overflow() {
        let g = NativeGrid::icosahedral(Family::Triangle).unwrap();
        let max_l = g.max_level();
        assert_eq!(g.level_from_meters(1e-200, 0).unwrap(), max_l);
        assert_eq!(g.level_from_meters(1e-200, 3).unwrap(), max_l - 3);
        assert_eq!(g.level_from_meters(1e200, 0).unwrap(), 0);
        assert_eq!(g.level_from_meters(f64::MAX, 2).unwrap(), 0);
        assert_eq!(g.level_from_scale(f64::MAX, 0, 1e5).unwrap(), 0);
        assert_eq!(g.level_from_scale(1e-300, 2, 1e-50).unwrap(), max_l - 2);
        assert!(g.scale_from_level(0, 0, 1e-320).is_err());
        assert!(g.level_from_scale(1.0, max_l + 1, 0.28).is_err());
    }
}
