use super::*;
use crate::spherical::SphericalPolygon;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub const OVERLAP_RELATIVE_THRESHOLD: f64 = 2048.0 * f64::EPSILON;
pub const OVERLAP_CLOSURE_TOLERANCE: f64 = 2e-9;

#[cfg(test)]
thread_local! {
    pub(super) static CENTER_EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn stencil_center(query: &mut GridQuery<'_>, zone: Zone) -> Result<Vec3> {
    #[cfg(test)]
    CENTER_EVALUATIONS.with(|count| count.set(count.get() + 1));
    query.center(zone)
}

/// Complete numerically resolved geometric overlaps, not logical incidence.
/// Areas are steradians on the unit sphere; clipping uses f64 arithmetic.
/// Construct through `NativeGrid::geometric_hierarchy_stencil`; factory
/// provenance binds support export to the originating configuration and fields.
#[derive(Clone, Debug)]
pub struct GeometricHierarchyStencil {
    pub relation: HierarchyRelation,
    pub input_level: u8,
    pub output_level: u8,
    pub input_ranks: Vec<u128>,
    pub output_ranks: Vec<u128>,
    pub offsets: Vec<u32>,
    pub indices: Vec<u32>,
    pub overlap_areas: Vec<f64>,
    pub input_areas: Vec<f64>,
    pub output_areas: Vec<f64>,
    pub central_inputs: Vec<Option<u32>>,
    pub cyclic_inputs: Vec<Vec<u32>>,
    pub(super) provenance: Option<support::FactoryProvenance>,
}

impl NativeGrid {
    pub fn geometric_hierarchy_stencil(
        &self,
        level: u8,
        relation: HierarchyRelation,
        outputs: Option<&[Zone]>,
    ) -> Result<GeometricHierarchyStencil> {
        let population = self.count_zones(level)?;
        let input_level = match relation {
            HierarchyRelation::Parents => level.checked_sub(1),
            HierarchyRelation::Children => level.checked_add(1),
        }
        .ok_or(NativeError::Parameter("geometric hierarchy level boundary"))?;
        self.count_zones(input_level)?;
        let count = outputs.map_or(population, |z| z.len() as u128);
        if count == 0 {
            return Err(NativeError::Parameter("empty geometric selection"));
        }
        if count > self.limits.max_zones as u128 || count >= i32::MAX as u128 {
            return Err(NativeError::ResourceLimit);
        }
        let mut output_ranks = if let Some(zones) = outputs {
            zones
                .iter()
                .map(|&z| {
                    if z.level() != level {
                        return Err(NativeError::Parameter("geometric output level mismatch"));
                    }
                    self.zone_rank(z)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            (0..count).collect()
        };
        output_ranks.sort_unstable();
        if output_ranks.windows(2).any(|p| p[0] == p[1]) {
            return Err(NativeError::Parameter("duplicate geometric output"));
        }
        let mut query = self.query();
        let mut positive_polygons = BTreeMap::<u128, SphericalPolygon>::new();
        let mut global_indices = Vec::new();
        let mut overlap_areas = Vec::new();
        let mut offsets = vec![0];
        let mut output_areas = Vec::new();
        let mut central_ranks = Vec::new();
        let mut cyclic_ranks = Vec::new();
        let mut visits = 0usize;
        for &rank in &output_ranks {
            let output = self.zone_at_rank(level, rank)?;
            let polygon = query.polygon(output)?;
            let output_area = polygon.area();
            let seed = query.point_to_zone(polygon.center(), input_level)?;
            let mut pending = VecDeque::from([seed]);
            let mut seen = BTreeSet::from([seed]);
            visits = visits.checked_add(1).ok_or(NativeError::Overflow)?;
            if visits > self.limits.max_visits {
                return Err(NativeError::ResourceLimit);
            }
            let mut row = BTreeMap::new();
            while let Some(input) = pending.pop_front() {
                let input_rank = self.zone_rank(input)?;
                let other = match positive_polygons.get(&input_rank) {
                    Some(p) => p.clone(),
                    None => query.polygon(input)?,
                };
                // Always clip coarse first, so reciprocal exports calculate
                // the very same fixed f64 area for each coarse/fine pair.
                let area = if relation == HierarchyRelation::Children {
                    polygon.intersection_area(&other)
                } else {
                    other.intersection_area(&polygon)
                };
                if !area.is_finite() {
                    return Err(NativeError::Parameter("nonfinite overlap area"));
                }
                if area <= OVERLAP_RELATIVE_THRESHOLD * output_area.min(other.area()) {
                    continue;
                }
                row.insert(input_rank, area);
                positive_polygons.entry(input_rank).or_insert(other);
                if positive_polygons.len() > self.limits.max_zones
                    || positive_polygons.len() >= i32::MAX as usize
                {
                    return Err(NativeError::ResourceLimit);
                }
                let edges = global_indices
                    .len()
                    .checked_add(row.len())
                    .ok_or(NativeError::Overflow)?;
                if edges > self.limits.max_visits || edges > i32::MAX as usize {
                    return Err(NativeError::ResourceLimit);
                }
                for neighbor in self.neighbors(input)? {
                    if seen.insert(neighbor) {
                        visits = visits.checked_add(1).ok_or(NativeError::Overflow)?;
                        if visits > self.limits.max_visits {
                            return Err(NativeError::ResourceLimit);
                        }
                        pending.push_back(neighbor);
                    }
                }
            }
            let sum = row.values().sum::<f64>();
            if row.is_empty() || (sum / output_area - 1.0).abs() > OVERLAP_CLOSURE_TOLERANCE {
                return Err(NativeError::Parameter(
                    "geometric overlap coverage is numerically unresolved",
                ));
            }
            let central = match relation {
                HierarchyRelation::Children => Some(self.centroid_child(output)?),
                HierarchyRelation::Parents => self.centroid_parent(output)?,
            }
            .map(|z| self.zone_rank(z))
            .transpose()?;
            if central.is_some_and(|r| !row.contains_key(&r)) {
                return Err(NativeError::Parameter(
                    "central relationship has no resolved overlap",
                ));
            }
            let center = stencil_center(&mut query, output)?;
            let anchor = stencil_center(&mut query, self.neighbors(output)?[0])? - center;
            let tangent = anchor - center * center.dot(anchor);
            if tangent.length_squared() == 0.0 {
                return Err(NativeError::Parameter("unresolved cyclic frame"));
            }
            let x = tangent.normalize();
            let y = center.cross(x);
            let mut cycle = Vec::new();
            for &r in row.keys() {
                if Some(r) == central {
                    continue;
                }
                let p = stencil_center(&mut query, self.zone_at_rank(input_level, r)?)? - center;
                let angle = p.dot(y).atan2(p.dot(x)).rem_euclid(std::f64::consts::TAU);
                cycle.push((angle, p.length_squared(), r));
            }
            cycle.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then(a.1.total_cmp(&b.1))
                    .then(a.2.cmp(&b.2))
            });
            let mut cycle = cycle.into_iter().map(|(_, _, r)| r).collect::<Vec<_>>();
            if let Some((start, _)) = cycle.iter().enumerate().min_by_key(|(_, r)| *r) {
                cycle.rotate_left(start);
            }
            central_ranks.push(central);
            cyclic_ranks.push(cycle);
            for (r, a) in row {
                global_indices.push(r);
                overlap_areas.push(a);
            }
            offsets.push(global_indices.len() as u32);
            output_areas.push(output_area);
        }
        let input_ranks = positive_polygons.keys().copied().collect::<Vec<_>>();
        let input_areas = positive_polygons
            .values()
            .map(SphericalPolygon::area)
            .collect();
        let indices = global_indices
            .into_iter()
            .map(|r| {
                input_ranks
                    .binary_search(&r)
                    .expect("complete geometric halo") as u32
            })
            .collect();
        let local = |r| {
            input_ranks
                .binary_search(&r)
                .expect("complete ordered geometric halo") as u32
        };
        let central_inputs = central_ranks.into_iter().map(|r| r.map(local)).collect();
        let cyclic_inputs = cyclic_ranks
            .into_iter()
            .map(|row| row.into_iter().map(local).collect())
            .collect();
        let evaluated_sites = query.hex.as_ref().map_or(0, HexQuery::evaluated_sites);
        Ok(GeometricHierarchyStencil {
            relation,
            input_level,
            output_level: level,
            input_ranks,
            output_ranks,
            offsets,
            indices,
            overlap_areas,
            input_areas,
            output_areas,
            central_inputs,
            cyclic_inputs,
            provenance: None,
        }
        .seal(self, visits, evaluated_sites))
    }
}
