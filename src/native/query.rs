use super::*;
use std::collections::{BTreeSet, VecDeque};

impl NativeGrid {
    pub fn is_ancestor_of(
        &self,
        ancestor: Zone,
        descendant: Zone,
        max_depth: Option<u8>,
    ) -> Result<bool> {
        self.validate(ancestor)?;
        self.validate(descendant)?;
        if ancestor.level() >= descendant.level()
            || max_depth.is_some_and(|d| descendant.level() - ancestor.level() > d)
        {
            return Ok(false);
        }
        let mut pending = BTreeSet::from([descendant]);
        let mut visits = 0;
        for _ in ancestor.level()..descendant.level() {
            let mut next = BTreeSet::new();
            for z in pending {
                visits += 1;
                if visits > self.limits.max_visits {
                    return Err(NativeError::ResourceLimit);
                }
                next.extend(self.parents(z)?);
            }
            pending = next;
        }
        Ok(pending.contains(&ancestor))
    }
    pub fn is_descendant_of(
        &self,
        descendant: Zone,
        ancestor: Zone,
        max_depth: Option<u8>,
    ) -> Result<bool> {
        self.is_ancestor_of(ancestor, descendant, max_depth)
    }
    pub fn is_immediate_parent_of(&self, parent: Zone, child: Zone) -> Result<bool> {
        self.is_ancestor_of(parent, child, Some(1))
    }
    pub fn is_immediate_child_of(&self, child: Zone, parent: Zone) -> Result<bool> {
        self.is_immediate_parent_of(parent, child)
    }
    pub fn are_siblings(&self, a: Zone, b: Zone) -> Result<bool> {
        self.validate(a)?;
        self.validate(b)?;
        if a == b || a.level() != b.level() {
            return Ok(false);
        }
        let p = self.parents(a)?;
        Ok(self.parents(b)?.iter().any(|x| p.contains(x)))
    }
    pub fn zone_has_subzone(&self, parent: Zone, child: Zone) -> Result<bool> {
        self.validate(parent)?;
        self.validate(child)?;
        if parent.level() >= child.level() {
            return Ok(false);
        }
        if self.family() == Family::Triangle {
            return self.is_ancestor_of(parent, child, None);
        }
        let mut q = self.query();
        Ok(q.polygon(parent)?.overlaps(&q.polygon(child)?))
    }
    pub fn zones_overlap(&self, a: Zone, b: Zone) -> Result<bool> {
        self.validate(a)?;
        self.validate(b)?;
        if a.level() < b.level() {
            self.zone_has_subzone(a, b)
        } else if b.level() < a.level() {
            self.zone_has_subzone(b, a)
        } else {
            Ok(false)
        }
    }
    pub fn contains_zone(&self, parent: Zone, child: Zone) -> Result<bool> {
        self.validate(parent)?;
        self.validate(child)?;
        if parent.level() >= child.level() {
            return Ok(false);
        }
        if self.family() == Family::Triangle {
            return self.is_ancestor_of(parent, child, None);
        }
        let mut q = self.query();
        Ok(q.polygon(parent)?.contains_polygon(&q.polygon(child)?))
    }
    pub fn is_contained_in(&self, child: Zone, parent: Zone) -> Result<bool> {
        self.contains_zone(parent, child)
    }
    fn target_level(&self, parent: Zone, depth: u8) -> Result<u8> {
        self.validate(parent)?;
        let level = parent
            .level()
            .checked_add(depth)
            .ok_or(NativeError::Overflow)?;
        self.count_zones(level)?;
        Ok(level)
    }
    pub fn count_subzones(&self, parent: Zone, depth: u8) -> Result<u128> {
        self.target_level(parent, depth)?;
        if self.family() == Family::Triangle {
            Ok(4u128.pow(depth as u32))
        } else {
            Ok(self.subzones(parent, depth)?.len() as u128)
        }
    }
    pub fn subzones(&self, parent: Zone, depth: u8) -> Result<Vec<Zone>> {
        self.subzones_bounded(parent, depth, self.limits.max_zones)
    }
    pub(super) fn subzones_bounded(
        &self,
        parent: Zone,
        depth: u8,
        max_zones: usize,
    ) -> Result<Vec<Zone>> {
        let mut q = self.query();
        let mut visits = 0usize;
        self.subzones_bounded_with_query(&mut q, parent, depth, max_zones, &mut visits)?
            .ok_or(NativeError::ResourceLimit)
    }
    pub(super) fn subzones_bounded_with_query(
        &self,
        q: &mut GridQuery<'_>,
        parent: Zone,
        depth: u8,
        max_zones: usize,
        visits: &mut usize,
    ) -> Result<Option<Vec<Zone>>> {
        let level = self.target_level(parent, depth)?;
        if depth == 0 {
            *visits = visits.checked_add(1).ok_or(NativeError::Overflow)?;
            if *visits > self.limits.max_visits {
                return Err(NativeError::ResourceLimit);
            }
            return Ok(Some(vec![parent]));
        }
        if self.family() == Family::Triangle {
            let n = 4u128.pow(depth as u32);
            if n > max_zones as u128 {
                *visits = visits.checked_add(1).ok_or(NativeError::Overflow)?;
                if *visits > self.limits.max_visits {
                    return Err(NativeError::ResourceLimit);
                }
                return Ok(None);
            }
            let n_usize = usize::try_from(n).map_err(|_| NativeError::Overflow)?;
            *visits = visits.checked_add(n_usize).ok_or(NativeError::Overflow)?;
            if *visits > self.limits.max_visits {
                return Err(NativeError::ResourceLimit);
            }
            return (0..n)
                .map(|i| self.subzone_at_index(parent, depth, i))
                .collect::<Result<Vec<_>>>()
                .map(Some);
        }
        *visits = visits.checked_add(1).ok_or(NativeError::Overflow)?;
        if *visits > self.limits.max_visits {
            return Err(NativeError::ResourceLimit);
        }
        let polygon = q.polygon(parent)?;
        let seed = q.point_to_zone(polygon.center(), level)?;
        self.flood(q, seed, max_zones, visits, |p| Ok(polygon.overlaps(p)))
    }
    pub fn first_subzone(&self, parent: Zone, depth: u8) -> Result<Zone> {
        self.subzone_at_index(parent, depth, 0)
    }
    pub fn subzone_at_index(&self, parent: Zone, depth: u8, index: u128) -> Result<Zone> {
        self.target_level(parent, depth)?;
        if self.family() == Family::Triangle {
            if index >= 4u128.pow(depth as u32) {
                return Err(NativeError::Parameter("subzone index"));
            }
            let mut at = parent;
            for left in (0..depth).rev() {
                at = self.children(at)?[((index >> (2 * left)) & 3) as usize]
            }
            Ok(at)
        } else {
            self.subzones(parent, depth)?
                .get(usize::try_from(index).map_err(|_| NativeError::Overflow)?)
                .copied()
                .ok_or(NativeError::Parameter("subzone index"))
        }
    }
    pub fn subzone_index(&self, parent: Zone, child: Zone) -> Result<Option<u128>> {
        self.validate(parent)?;
        self.validate(child)?;
        if child.level() < parent.level() {
            return Ok(None);
        }
        if self.family() == Family::Triangle {
            let mut at = child;
            let mut digits = Vec::new();
            while at.level() > parent.level() {
                let p = self.parents(at)?[0];
                digits.push(self.children(p)?.iter().position(|&x| x == at).unwrap() as u128);
                at = p;
            }
            if at != parent {
                return Ok(None);
            }
            Ok(Some(digits.into_iter().rev().fold(0, |n, d| 4 * n + d)))
        } else {
            Ok(self
                .subzones(parent, child.level() - parent.level())?
                .iter()
                .position(|&x| x == child)
                .map(|i| i as u128))
        }
    }
    pub fn subzone_centers_crs(&self, parent: Zone, depth: u8, crs: Crs) -> Result<Vec<[f64; 2]>> {
        let mut q = self.query();
        self.subzones(parent, depth)?
            .into_iter()
            .map(|z| Ok(self.surface.to_crs(crs, q.center(z)?)?))
            .collect()
    }
    pub fn list_zones(&self, level: u8, bbox: Option<GeoExtent>) -> Result<Vec<Zone>> {
        let count = self.count_zones(level)?;
        if let Some(bbox) = bbox {
            GeoExtent::new(bbox.south, bbox.west, bbox.north, bbox.east)?;
            let mut q = self.query();
            let [lat, lon] = bbox.midpoint();
            let seed = q.point_to_zone(self.surface.direction(lat, lon)?, level)?;
            let mut visits = 0usize;
            self.flood(&mut q, seed, self.limits.max_zones, &mut visits, |p| {
                Ok(bbox.intersects_polygon(p, self.surface)?)
            })?
            .ok_or(NativeError::ResourceLimit)
        } else {
            if count > self.limits.max_zones as u128 {
                return Err(NativeError::ResourceLimit);
            }
            (0..count).map(|i| self.zone_at_rank(level, i)).collect()
        }
    }
    fn flood(
        &self,
        q: &mut GridQuery<'_>,
        seed: Zone,
        max_zones: usize,
        visits: &mut usize,
        accept: impl Fn(&SphericalPolygon) -> Result<bool>,
    ) -> Result<Option<Vec<Zone>>> {
        let mut seen = BTreeSet::from([seed]);
        let mut pending = VecDeque::from([seed]);
        let mut result = Vec::new();
        while let Some(z) = pending.pop_front() {
            *visits = visits.checked_add(1).ok_or(NativeError::Overflow)?;
            if *visits > self.limits.max_visits {
                return Err(NativeError::ResourceLimit);
            }
            let polygon = q.polygon(z)?;
            if !accept(&polygon)? {
                continue;
            }
            result.push(z);
            if result.len() > max_zones {
                return Ok(None);
            }
            for n in self.neighbors(z)? {
                if seen.insert(n) {
                    if seen.len() > self.limits.max_visits {
                        return Err(NativeError::ResourceLimit);
                    }
                    pending.push_back(n);
                }
            }
        }
        result.sort_by_cached_key(|&z| self.zone_rank(z).unwrap());
        Ok(Some(result))
    }
}
