//! Two-point finite volumes on the locally checked native spherical dual.
//! No all-level or arbitrary-mesh Delaunay guarantee is implied.
use super::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;

const VERTEX_ABSOLUTE_TOLERANCE: f64 = 256.0 * f64::EPSILON;
const VERTEX_RELATIVE_TOLERANCE: f64 = 1024.0 * f64::EPSILON;
const RESOLUTION_MARGIN: f64 = 32.0;

/// Immutable geometry for Lx_i = sum_j c_ij (x_j - x_i) / A_i.
/// Areas are steradians and distances/dual lengths are radians. Multiplying
/// the unit-sphere operator by radius^-2 gives the physical surface operator.
/// Geometry is only obtained from the native checked dual, and the private
/// fields bind exported certificates to that factory result/configuration.
#[derive(Clone, Debug)]
pub struct FiniteVolumeStencil {
    configuration: String,
    topology: HexStencil,
    input_areas: Vec<f64>,
    output_areas: Vec<f64>,
    edge_distances: Vec<[f64; 6]>,
    dual_lengths: Vec<[f64; 6]>,
    conductances: Vec<[f64; 6]>,
    radius_meters: f64,
    max_stable_unit_step: f64,
    required_visits: usize,
    evaluated_sites: usize,
}

#[derive(Clone, Copy)]
struct EdgeGeometry {
    distance: f64,
    length: f64,
    conductance: f64,
}

fn angle(a: Vec3, b: Vec3) -> f64 {
    // Half-angle chord ratio avoids cancellation across both tiny and
    // near-antipodal spherical separations.
    2.0 * (a - b).length().atan2((a + b).length())
}

fn adjacent(a: usize, b: usize, count: usize) -> bool {
    (a + 1) % count == b || (b + 1) % count == a
}

fn edge_geometry(
    first: &SphericalPolygon,
    second: &SphericalPolygon,
    first_center: Vec3,
    second_center: Vec3,
) -> Result<EdgeGeometry> {
    let distance = angle(first_center, second_center);
    let tolerance = VERTEX_ABSOLUTE_TOLERANCE + VERTEX_RELATIVE_TOLERANCE * distance;
    if !distance.is_finite()
        || distance <= RESOLUTION_MARGIN * tolerance
        || distance >= std::f64::consts::PI
    {
        return Err(NativeError::Parameter(
            "unresolved finite-volume center distance",
        ));
    }
    let a = first.vertices();
    let b = second.vertices();
    let mut shared = Vec::with_capacity(2);
    for (i, &p) in a.iter().enumerate() {
        let mut matched = None;
        for (j, &q) in b.iter().enumerate() {
            if (p - q).length_squared() <= tolerance * tolerance
                && (matched.replace(j).is_some() || shared.iter().any(|&(_, used)| used == j))
            {
                return Err(NativeError::Parameter(
                    "ambiguous finite-volume shared vertex",
                ));
            }
        }
        if let Some(j) = matched {
            shared.push((i, j));
        }
    }
    if shared.len() != 2
        || !adjacent(shared[0].0, shared[1].0, a.len())
        || !adjacent(shared[0].1, shared[1].1, b.len())
    {
        return Err(NativeError::Parameter(
            "unresolved finite-volume shared dual edge",
        ));
    }
    let p = a[shared[0].0];
    let q = a[shared[1].0];
    let length = angle(p, q);
    let conductance = length / distance;
    if (p - q).length() <= RESOLUTION_MARGIN * tolerance
        || !length.is_finite()
        || length <= 0.0
        || length >= std::f64::consts::PI
        || !conductance.is_finite()
        || conductance <= 0.0
    {
        return Err(NativeError::Parameter("degenerate finite-volume dual edge"));
    }
    Ok(EdgeGeometry {
        distance,
        length,
        conductance,
    })
}

impl NativeGrid {
    /// Construct checked finite-volume geometry for a whole level or selected
    /// output patch, with the exact one-ring input halo and cyclic slot order.
    /// Only halo polygons/centers are evaluated; their sparse metric
    /// dependencies remain subject to the query's site budget.
    pub fn finite_volume_stencil(
        &self,
        level: u8,
        outputs: Option<&[Zone]>,
    ) -> Result<FiniteVolumeStencil> {
        let topology = self.hex_stencil(level, outputs)?;
        // At most one center plus six boundary vertices per halo polygon.
        let required_visits = topology
            .input_ranks
            .len()
            .checked_mul(7)
            .ok_or(NativeError::Overflow)?;
        if required_visits > self.limits.max_visits {
            return Err(NativeError::ResourceLimit);
        }
        let mut query = self.query();
        let mut polygons = Vec::with_capacity(topology.input_ranks.len());
        let mut centers = Vec::with_capacity(topology.input_ranks.len());
        let mut input_areas = Vec::with_capacity(topology.input_ranks.len());
        for &rank in &topology.input_ranks {
            let zone = self.zone_at_rank(level, rank)?;
            let polygon = query.polygon(zone)?;
            let area = polygon.area();
            if !area.is_finite() || area <= 0.0 {
                return Err(NativeError::Parameter("invalid finite-volume cell area"));
            }
            input_areas.push(area);
            polygons.push(polygon);
            centers.push(query.center(zone)?);
        }
        let evaluated_sites = query.hex.as_ref().map_or(0, HexQuery::evaluated_sites);
        let mut edges = BTreeMap::<(u128, u128), EdgeGeometry>::new();
        let mut output_areas = Vec::with_capacity(topology.output_ranks.len());
        let mut edge_distances = vec![[0.0; 6]; topology.output_ranks.len()];
        let mut dual_lengths = edge_distances.clone();
        let mut conductances = edge_distances.clone();
        let mut max_stable_unit_step = f64::INFINITY;
        for (i, row) in topology.indices.iter().enumerate() {
            let center = row[0] as usize;
            let center_rank = topology.input_ranks[center];
            let area = input_areas[center];
            output_areas.push(area);
            let mut row_sum = 0.0;
            for slot in 0..topology.degrees[i] as usize {
                let neighbor = row[slot + 1] as usize;
                let neighbor_rank = topology.input_ranks[neighbor];
                // Both reciprocal rows and independently selected patches use
                // endpoints from the lower-rank cell, with the same arithmetic.
                let (lo, hi) = if center_rank < neighbor_rank {
                    (center, neighbor)
                } else {
                    (neighbor, center)
                };
                let key = (topology.input_ranks[lo], topology.input_ranks[hi]);
                let geometry = match edges.get(&key) {
                    Some(&geometry) => geometry,
                    None => {
                        let geometry =
                            edge_geometry(&polygons[lo], &polygons[hi], centers[lo], centers[hi])?;
                        edges.insert(key, geometry);
                        geometry
                    }
                };
                edge_distances[i][slot] = geometry.distance;
                dual_lengths[i][slot] = geometry.length;
                conductances[i][slot] = geometry.conductance;
                row_sum += geometry.conductance;
            }
            let stable_step = area / row_sum;
            if !stable_step.is_finite() || stable_step <= 0.0 {
                return Err(NativeError::Parameter("invalid finite-volume stable step"));
            }
            max_stable_unit_step = max_stable_unit_step.min(stable_step);
        }
        Ok(FiniteVolumeStencil {
            configuration: self.configuration_id().to_owned(),
            topology,
            input_areas,
            output_areas,
            edge_distances,
            dual_lengths,
            conductances,
            radius_meters: self.surface.radius(),
            max_stable_unit_step,
            required_visits,
            evaluated_sites,
        })
    }
}

impl FiniteVolumeStencil {
    pub fn topology(&self) -> &HexStencil {
        &self.topology
    }
    pub fn input_areas(&self) -> &[f64] {
        &self.input_areas
    }
    pub fn output_areas(&self) -> &[f64] {
        &self.output_areas
    }
    pub fn edge_distances(&self) -> &[[f64; 6]] {
        &self.edge_distances
    }
    pub fn dual_lengths(&self) -> &[[f64; 6]] {
        &self.dual_lengths
    }
    pub fn conductances(&self) -> &[[f64; 6]] {
        &self.conductances
    }
    pub fn radius_meters(&self) -> f64 {
        self.radius_meters
    }
    pub fn max_stable_unit_step(&self) -> f64 {
        self.max_stable_unit_step
    }

    /// Export the immutable factory geometry, bound to its grid configuration.
    /// Active slot k follows topology.indices\[i\]\[k+1\]; pentagon padding is zero.
    pub fn to_document(&self, grid: &NativeGrid) -> Result<Value> {
        if self.configuration != grid.configuration_id() {
            return Err(NativeError::Parameter(
                "finite-volume stencil belongs to another grid configuration",
            ));
        }
        if self.required_visits > grid.limits.max_visits
            || self.evaluated_sites > grid.limits.max_sites
        {
            return Err(NativeError::ResourceLimit);
        }
        let s = &self.topology;
        let support = s.support_document(grid)?;
        Ok(json!({
            "schema":"catalan-finite-volume-v1", "configuration":self.configuration, "level":s.level,
            "topology":{
                "schema":"catalan-hex-stencil-v1", "layout":"center-plus-native-neighbor-slots-v1",
                "configuration":self.configuration, "level":s.level,
                "inputRanks":s.input_ranks.iter().map(u128::to_string).collect::<Vec<_>>(),
                "outputRanks":s.output_ranks.iter().map(u128::to_string).collect::<Vec<_>>(),
                "indices":s.indices, "degrees":s.degrees, "neighborOrder":"native-cyclic-v1", "support":support
            },
            "inputAreas":self.input_areas, "outputAreas":self.output_areas,
            "edgeDistances":self.edge_distances, "dualLengths":self.dual_lengths, "conductances":self.conductances,
            "radiusMeters":self.radius_meters, "maxStableUnitStep":self.max_stable_unit_step,
            "units":{"areas":"steradians","edgeDistances":"radians","dualLengths":"radians","conductances":"dimensionless"},
            "sharedVertexMatching":{"metric":"unit-chord","absoluteTolerance":VERTEX_ABSOLUTE_TOLERANCE,
                "relativeTolerance":VERTEX_RELATIVE_TOLERANCE,"scale":"center-distance-radians","resolutionMargin":RESOLUTION_MARGIN},
            "geometryScope":"locally-checked-native-dual"
        }))
    }
}
