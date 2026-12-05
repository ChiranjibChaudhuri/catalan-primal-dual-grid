use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NeighborRelation {
    pub zone: Zone,
    pub slot: usize,
    pub reverse_slot: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrsExtent {
    pub crs: Crs,
    pub lower: [f64; 2],
    pub upper: [f64; 2],
    pub wraps_antimeridian: bool,
}

impl NativeGrid {
    /// Configuration-scoped level-prefix-dense-v1 ordinal; text IDs are unchanged.
    pub fn numeric_id(&self, zone: Zone) -> Result<u128> {
        let mut ordinal = self.zone_rank(zone)?;
        for level in 0..zone.level() {
            ordinal = ordinal
                .checked_add(self.count_zones(level)?)
                .ok_or(NativeError::Overflow)?;
        }
        Ok(ordinal)
    }
    pub fn zone_from_numeric_id(&self, mut ordinal: u128) -> Result<Zone> {
        for level in 0..=self.max_level() {
            let count = self.count_zones(level)?;
            if ordinal < count {
                return self.zone_at_rank(level, ordinal);
            }
            ordinal -= count;
        }
        Err(NativeError::InvalidZone)
    }
    pub fn numeric_id_u64(&self, zone: Zone) -> Result<u64> {
        u64::try_from(self.numeric_id(zone)?).map_err(|_| NativeError::Overflow)
    }
    pub fn zone_from_numeric_id_u64(&self, ordinal: u64) -> Result<Zone> {
        self.zone_from_numeric_id(ordinal as u128)
    }
    /// Highest wholly representable level. Some zones above it can still fit.
    pub fn max_u64_level(&self) -> Option<u8> {
        let mut end = 0u128;
        let mut last = None;
        for level in 0..=self.max_level() {
            end = end.checked_add(self.count_zones(level).ok()?)?;
            if end - 1 > u64::MAX as u128 {
                break;
            }
            last = Some(level);
        }
        last
    }
    /// Ordered integer topology slots and their reciprocal slots; no metric work.
    pub fn neighbor_relations(&self, zone: Zone) -> Result<Vec<NeighborRelation>> {
        self.neighbors(zone)?
            .into_iter()
            .enumerate()
            .map(|(slot, neighbor)| {
                let reverse_slot = self
                    .neighbors(neighbor)?
                    .iter()
                    .position(|&z| z == zone)
                    .ok_or(NativeError::Parameter("nonreciprocal adjacency"))?;
                Ok(NeighborRelation {
                    zone: neighbor,
                    slot,
                    reverse_slot,
                })
            })
            .collect()
    }
    pub fn extent_crs(&self, zone: Zone, crs: Crs) -> Result<CrsExtent> {
        let e = self.extent(zone)?;
        let (lower, upper) = match crs {
            Crs::Crs84 => ([e.west, e.south], [e.east, e.north]),
            Crs::Epsg4326 => ([e.south, e.west], [e.north, e.east]),
        };
        Ok(CrsExtent {
            crs,
            lower,
            upper,
            wraps_antimeridian: e.west > e.east,
        })
    }
    /// Same conservative bound as extent; no lower-accuracy shortcut is needed.
    pub fn extent_approximate(&self, zone: Zone) -> Result<GeoExtent> {
        self.extent(zone)
    }
}
