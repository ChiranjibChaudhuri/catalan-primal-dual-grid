use super::*;
use std::collections::BTreeSet;

/// Exact discrete expansion-set contract at `expansion_level`. For hexes this
/// does not assert equality of the union of spherical polygons across levels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactedSet {
    pub expansion_level: u8,
    pub zones: Vec<Zone>,
}
impl NativeGrid {
    pub fn decompact(&self, zones: &[Zone], level: u8) -> Result<Vec<Zone>> {
        self.count_zones(level)?;
        if zones.len() > self.limits.max_zones {
            return Err(NativeError::ResourceLimit);
        }
        let mut result = BTreeSet::new();
        let mut visits = 0usize;
        for &z in zones {
            self.validate(z)?;
            if z.level() > level {
                return Err(NativeError::Parameter(
                    "expansion level is coarser than an input zone",
                ));
            }
            for child in self.subzones(z, level - z.level())? {
                visits = visits.checked_add(1).ok_or(NativeError::Overflow)?;
                if visits > self.limits.max_visits {
                    return Err(NativeError::ResourceLimit);
                }
                result.insert(child);
                if result.len() > self.limits.max_zones {
                    return Err(NativeError::ResourceLimit);
                }
            }
        }
        let mut result: Vec<_> = result.into_iter().collect();
        result.sort_by_cached_key(|&z| self.zone_rank(z).unwrap());
        Ok(result)
    }
    pub fn compact(&self, zones: &[Zone], expansion_level: Option<u8>) -> Result<CompactedSet> {
        let level =
            expansion_level.unwrap_or_else(|| zones.iter().map(|z| z.level()).max().unwrap_or(0));
        let expanded = self.decompact(zones, level)?;
        let original: BTreeSet<_> = expanded.into_iter().collect();
        let mut remaining = original.clone();
        let mut candidates = BTreeSet::new();
        let mut frontier = original.clone();
        while !frontier.is_empty() {
            let mut next = BTreeSet::new();
            for z in frontier {
                for p in self.parents(z)? {
                    if candidates.insert(p) {
                        if candidates.len() > self.limits.max_visits {
                            return Err(NativeError::ResourceLimit);
                        }
                        next.insert(p);
                    }
                }
            }
            frontier = next;
        }
        let mut candidates: Vec<_> = candidates.into_iter().collect();
        candidates.sort_by_cached_key(|&z| (z.level(), self.zone_rank(z).unwrap()));
        let mut result = Vec::new();
        let mut visits = 0usize;
        let mut query = self.query();
        for candidate in candidates {
            if remaining.is_empty() {
                break;
            }
            // A bounded candidate search is sufficient for valid compaction;
            // no minimum-cardinality/optimal-cover claim is made.
            let depth = level - candidate.level();
            let limit = original.len().max(1).min(self.limits.max_zones);
            let had_cached = query.hex.as_ref().is_some_and(|h| h.evaluated_sites() > 0);
            let expansion = match self.subzones_bounded_with_query(
                &mut query,
                candidate,
                depth,
                limit,
                &mut visits,
            ) {
                Ok(Some(v)) => v,
                Ok(None) => continue,
                Err(NativeError::Hex(HexError::ResourceLimit)) => {
                    query = self.query();
                    if !had_cached {
                        continue;
                    }
                    match self.subzones_bounded_with_query(
                        &mut query,
                        candidate,
                        depth,
                        limit,
                        &mut visits,
                    ) {
                        Ok(Some(v)) => v,
                        Ok(None) => continue,
                        Err(NativeError::Hex(HexError::ResourceLimit)) => {
                            query = self.query();
                            continue;
                        }
                        Err(e) => return Err(e),
                    }
                }
                Err(e) => return Err(e),
            };
            if expansion.iter().all(|z| original.contains(z))
                && expansion.iter().any(|z| remaining.contains(z))
            {
                for z in expansion {
                    remaining.remove(&z);
                }
                result.push(candidate);
            }
        }
        result.extend(remaining);
        result.sort_by_cached_key(|&z| (z.level(), self.zone_rank(z).unwrap()));
        Ok(CompactedSet {
            expansion_level: level,
            zones: result,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_enforces_cumulative_max_visits_across_candidates() {
        let full = NativeGrid::icosahedral(Family::Hexagon).unwrap();
        let zones: Vec<Zone> = (0..20)
            .map(|i| full.zone_at_rank(3, i * 10).unwrap())
            .collect();
        let limited = NativeGrid::new(
            icosahedron(),
            Family::Hexagon,
            Surface::Wgs84Authalic,
            Limits {
                max_zones: 50,
                max_visits: 60,
                max_sites: 5000,
            },
        )
        .unwrap();
        assert!(matches!(
            limited.compact(&zones, Some(3)),
            Err(NativeError::ResourceLimit)
        ));
    }
}
