use super::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
type Predecessors = BTreeMap<Zone, (u32, Option<Zone>)>;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ZoneDistance {
    pub zone: Zone,
    pub distance: u32,
}
impl NativeGrid {
    /// Edge-adjacency disk, ordered by (hop distance, canonical dense rank).
    pub fn grid_disk(&self, origin: Zone, radius: u32) -> Result<Vec<ZoneDistance>> {
        self.radius_search(origin, radius, false)
    }
    /// Exact hop-distance shell; traversal of its interior uses max_visits.
    pub fn grid_ring(&self, origin: Zone, radius: u32) -> Result<Vec<Zone>> {
        Ok(self
            .radius_search(origin, radius, true)?
            .into_iter()
            .map(|x| x.zone)
            .collect())
    }
    pub fn grid_distance(&self, a: Zone, b: Zone) -> Result<u32> {
        Ok(self.goal_search(a, b)?.0)
    }
    /// Minimum-hop path including both endpoints; rank-ordered BFS breaks ties.
    pub fn shortest_path(&self, a: Zone, b: Zone) -> Result<Vec<Zone>> {
        let (_, predecessors) = self.goal_search(a, b)?;
        let mut result = Vec::new();
        let mut at = b;
        loop {
            if result.len() >= self.limits.max_zones {
                return Err(NativeError::ResourceLimit);
            }
            result.push(at);
            if at == a {
                break;
            }
            at = predecessors[&at]
                .1
                .ok_or(NativeError::Parameter("disconnected path"))?;
        }
        result.reverse();
        Ok(result)
    }
    fn rank_neighbors(&self, zone: Zone) -> Result<Vec<Zone>> {
        let mut ranked = self
            .neighbors(zone)?
            .into_iter()
            .map(|z| Ok((self.zone_rank(z)?, z)))
            .collect::<Result<Vec<_>>>()?;
        ranked.sort_by_key(|x| x.0);
        Ok(ranked.into_iter().map(|x| x.1).collect())
    }
    fn radius_search(
        &self,
        origin: Zone,
        radius: u32,
        ring_only: bool,
    ) -> Result<Vec<ZoneDistance>> {
        self.validate(origin)?;
        let mut seen = BTreeSet::from([origin]);
        let mut queue = VecDeque::from([ZoneDistance {
            zone: origin,
            distance: 0,
        }]);
        let mut result = Vec::new();
        while let Some(at) = queue.pop_front() {
            if !ring_only || at.distance == radius {
                if result.len() >= self.limits.max_zones {
                    return Err(NativeError::ResourceLimit);
                }
                result.push(at);
            }
            if at.distance == radius {
                continue;
            }
            let next_distance = at.distance.checked_add(1).ok_or(NativeError::Overflow)?;
            for zone in self.rank_neighbors(at.zone)? {
                if seen.contains(&zone) {
                    continue;
                }
                if seen.len() >= self.limits.max_visits
                    || (!ring_only && seen.len() >= self.limits.max_zones)
                {
                    return Err(NativeError::ResourceLimit);
                }
                seen.insert(zone);
                queue.push_back(ZoneDistance {
                    zone,
                    distance: next_distance,
                });
            }
        }
        let mut ranked = result
            .into_iter()
            .map(|x| Ok(((x.distance, self.zone_rank(x.zone)?), x)))
            .collect::<Result<Vec<_>>>()?;
        ranked.sort_by_key(|x| x.0);
        Ok(ranked.into_iter().map(|x| x.1).collect())
    }
    fn goal_search(&self, a: Zone, b: Zone) -> Result<(u32, Predecessors)> {
        self.validate(a)?;
        self.validate(b)?;
        if a.level() != b.level() {
            return Err(NativeError::Parameter("graph queries require equal levels"));
        }
        let mut seen = BTreeMap::from([(a, (0u32, None))]);
        let mut queue = VecDeque::from([a]);
        while let Some(at) = queue.pop_front() {
            let distance = seen[&at].0;
            if at == b {
                return Ok((distance, seen));
            }
            let next = distance.checked_add(1).ok_or(NativeError::Overflow)?;
            for zone in self.rank_neighbors(at)? {
                if seen.contains_key(&zone) {
                    continue;
                }
                if seen.len() >= self.limits.max_visits {
                    return Err(NativeError::ResourceLimit);
                }
                seen.insert(zone, (next, Some(at)));
                if zone == b {
                    return Ok((next, seen));
                }
                queue.push_back(zone);
            }
        }
        Err(NativeError::Parameter("target is disconnected from origin"))
    }
}
