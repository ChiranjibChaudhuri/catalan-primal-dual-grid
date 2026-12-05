use super::*;
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HierarchyRelation {
    Parents,
    Children,
}

impl HierarchyRelation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Parents => "parents",
            Self::Children => "children",
        }
    }
}

/// CSR rows over exact logical relationships, with compact input indices.
/// Shared children/parents remain present in every incident output row.
#[derive(Clone, Debug)]
pub struct HierarchyStencil {
    pub relation: HierarchyRelation,
    pub input_level: u8,
    pub output_level: u8,
    pub input_ranks: Vec<u128>,
    pub output_ranks: Vec<u128>,
    pub offsets: Vec<u32>,
    pub indices: Vec<u32>,
}

impl NativeGrid {
    pub fn hierarchy_stencil(
        &self,
        level: u8,
        relation: HierarchyRelation,
        outputs: Option<&[Zone]>,
    ) -> Result<HierarchyStencil> {
        let population = self.count_zones(level)?;
        let input_level = match relation {
            HierarchyRelation::Parents => level.checked_sub(1),
            HierarchyRelation::Children => level.checked_add(1),
        }
        .ok_or(NativeError::Parameter("hierarchy level boundary"))?;
        self.count_zones(input_level)?;
        let count = outputs.map_or(population, |z| z.len() as u128);
        if count == 0 {
            return Err(NativeError::Parameter("empty hierarchy selection"));
        }
        if count > self.limits.max_zones as u128 || count >= i32::MAX as u128 {
            return Err(NativeError::ResourceLimit);
        }
        let mut output_ranks = if let Some(zones) = outputs {
            zones
                .iter()
                .map(|&z| {
                    if z.level() != level {
                        return Err(NativeError::Parameter("hierarchy output level mismatch"));
                    }
                    self.zone_rank(z)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            (0..count).collect()
        };
        output_ranks.sort_unstable();
        if output_ranks.windows(2).any(|p| p[0] == p[1]) {
            return Err(NativeError::Parameter("duplicate hierarchy output"));
        }
        let mut halo = BTreeSet::new();
        let mut global_indices = Vec::new();
        let mut offsets = Vec::with_capacity(count as usize + 1);
        offsets.push(0);
        for &rank in &output_ranks {
            let zone = self.zone_at_rank(level, rank)?;
            let related = match relation {
                HierarchyRelation::Parents => self.parents(zone)?,
                HierarchyRelation::Children => self.children(zone)?,
            };
            let mut row = related
                .into_iter()
                .map(|z| self.zone_rank(z))
                .collect::<Result<Vec<_>>>()?;
            row.sort_unstable();
            row.dedup();
            if row.is_empty() {
                return Err(NativeError::Parameter("empty hierarchy row"));
            }
            let edges = global_indices
                .len()
                .checked_add(row.len())
                .ok_or(NativeError::Overflow)?;
            if edges > self.limits.max_visits || edges > i32::MAX as usize {
                return Err(NativeError::ResourceLimit);
            }
            for &r in &row {
                halo.insert(r);
                if halo.len() > self.limits.max_zones || halo.len() >= i32::MAX as usize {
                    return Err(NativeError::ResourceLimit);
                }
            }
            global_indices.extend(row);
            offsets.push(edges as u32);
        }
        let input_ranks = halo.into_iter().collect::<Vec<_>>();
        let indices = global_indices
            .into_iter()
            .map(|r| {
                input_ranks
                    .binary_search(&r)
                    .expect("complete hierarchy input union") as u32
            })
            .collect();
        Ok(HierarchyStencil {
            relation,
            input_level,
            output_level: level,
            input_ranks,
            output_ranks,
            offsets,
            indices,
        })
    }
}
