use super::*;
use std::collections::BTreeSet;
/// Native factory result with private provenance for checked support export.
/// Public fields may be inspected, but changing them invalidates that export.
#[derive(Clone, Debug)]
pub struct HexStencil {
    pub level: u8,
    pub input_ranks: Vec<u128>,
    pub output_ranks: Vec<u128>,
    pub indices: Vec<[u32; 7]>,
    pub degrees: Vec<u8>,
    pub(super) provenance: Option<support::FactoryProvenance>,
}
impl NativeGrid {
    /// First-ring hex/pentagon stencils. A selected patch includes a full input
    /// halo. Local slots use native integer order, not a global tangent frame.
    pub fn hex_stencil(&self, level: u8, outputs: Option<&[Zone]>) -> Result<HexStencil> {
        if self.family() == Family::Triangle {
            return Err(NativeError::Parameter(
                "hexagonal stencil requires a hexagonal family",
            ));
        }
        let population = self.count_zones(level)?;
        let count = outputs.map_or(population, |z| z.len() as u128);
        if count == 0 {
            return Err(NativeError::Parameter("empty stencil selection"));
        }
        if count > self.limits.max_zones as u128
            || count >= i32::MAX as u128
            || count
                .checked_mul(7)
                .is_none_or(|n| n > self.limits.max_visits as u128 || n > i32::MAX as u128)
        {
            return Err(NativeError::ResourceLimit);
        }
        let mut output_ranks = if let Some(zones) = outputs {
            zones
                .iter()
                .map(|&z| {
                    if z.level() != level {
                        return Err(NativeError::Parameter(
                            "stencil zones must have the requested level",
                        ));
                    }
                    self.zone_rank(z)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            (0..count).collect()
        };
        output_ranks.sort_unstable();
        if output_ranks.windows(2).any(|p| p[0] == p[1]) {
            return Err(NativeError::Parameter("duplicate stencil output"));
        }
        let mut indices = Vec::with_capacity(count as usize);
        let mut degrees = Vec::with_capacity(count as usize);
        let mut global_rows = Vec::new();
        let mut halo = BTreeSet::new();
        for &rank in &output_ranks {
            let zone = self.zone_at_rank(level, rank)?;
            let neighbors = self.neighbors(zone)?;
            if !(5..=6).contains(&neighbors.len()) {
                return Err(NativeError::Parameter("invalid hexagonal stencil degree"));
            }
            let mut row = [rank; 7];
            for (slot, neighbor) in neighbors.iter().enumerate() {
                row[slot + 1] = self.zone_rank(*neighbor)?;
            }
            degrees.push(neighbors.len() as u8);
            if outputs.is_none() {
                indices.push(row.map(|r| r as u32));
            } else {
                for r in row {
                    halo.insert(r);
                    if halo.len() > self.limits.max_zones || halo.len() >= i32::MAX as usize {
                        return Err(NativeError::ResourceLimit);
                    }
                }
                global_rows.push(row);
            }
        }
        let input_ranks = if outputs.is_none() {
            output_ranks.clone()
        } else {
            halo.into_iter().collect::<Vec<_>>()
        };
        if outputs.is_some() {
            for row in global_rows {
                indices.push(row.map(|r| {
                    input_ranks
                        .binary_search(&r)
                        .expect("complete stencil halo") as u32
                }));
            }
        }
        Ok(HexStencil {
            level,
            input_ranks,
            output_ranks,
            indices,
            degrees,
            provenance: None,
        }
        .seal(self, count as usize * 7, 0))
    }
}
