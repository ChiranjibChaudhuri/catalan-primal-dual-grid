use super::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// Longitude tolerance, in degrees, for snapping polygon vertices onto the
/// antimeridian before clipping; matches `GeoExtent::contains`.
const SEAM_SNAP_DEGREES: f64 = 1e-11;

impl NativeGrid {
    pub fn dggrs_uri(&self) -> String {
        // Historical v1 wire namespace, retained for existing scalar documents.
        format!("urn:samavati-mbd:1:{}", self.identity)
    }
    pub fn geojson_feature(&self, zone: Zone, segments: usize, centroid: bool) -> Result<Value> {
        let samples = if centroid {
            1
        } else {
            self.edge_count(zone)?
                .checked_mul(segments)
                .ok_or(NativeError::Overflow)?
        };
        if samples > self.limits.max_visits {
            return Err(NativeError::ResourceLimit);
        }
        self.feature_with_query(&mut self.query(), zone, segments, centroid)
    }
    fn feature_with_query(
        &self,
        q: &mut GridQuery<'_>,
        zone: Zone,
        segments: usize,
        centroid: bool,
    ) -> Result<Value> {
        let geometry = if centroid {
            json!({"type":"Point","coordinates":self.surface.to_crs(Crs::Crs84,q.center(zone)?)?})
        } else {
            polygon_geometry(&q.polygon(zone)?, self.surface, segments)?
        };
        if geometry_samples(&geometry) > self.limits.max_visits {
            return Err(NativeError::ResourceLimit);
        }
        Ok(
            json!({"type":"Feature","id":self.text_id(zone)?,"geometry":geometry,"properties":{},"mbd":{"level":zone.level(),"configuration":self.identity}}),
        )
    }
    pub fn geojson_collection(
        &self,
        zones: &[Zone],
        segments: usize,
        centroids: bool,
    ) -> Result<Value> {
        let per_zone = if centroids {
            1
        } else {
            if segments == 0 {
                return Err(NativeError::Polygon(PolygonError));
            }
            self.max_neighbors()
                .checked_mul(segments)
                .ok_or(NativeError::Overflow)?
        };
        if zones.len() > self.limits.max_zones
            || zones
                .len()
                .checked_mul(per_zone)
                .is_none_or(|n| n > self.limits.max_visits)
        {
            return Err(NativeError::ResourceLimit);
        }
        let mut q = self.query();
        let features = zones
            .iter()
            .map(|&z| self.feature_with_query(&mut q, z, segments, centroids))
            .collect::<Result<Vec<_>>>()?;
        if features
            .iter()
            .try_fold(0usize, |n, f| {
                n.checked_add(geometry_samples(&f["geometry"]))
            })
            .is_none_or(|n| n > self.limits.max_visits)
        {
            return Err(NativeError::ResourceLimit);
        }
        Ok(
            json!({"type":"FeatureCollection","features":features,"mbd":{"dggrs":self.dggrs_uri(),"edgeSegments":segments}}),
        )
    }
    pub fn encode_dggs_json(
        &self,
        parent: Zone,
        depth: u8,
        values: &BTreeMap<String, Vec<Value>>,
    ) -> Result<Value> {
        let count = self.count_subzones(parent, depth)?;
        if count > self.limits.max_zones as u128 {
            return Err(NativeError::ResourceLimit);
        }
        if values.values().any(|v| v.len() as u128 != count) {
            return Err(NativeError::Parameter(
                "data length must equal ordered subzone count within budget",
            ));
        }
        let total = count
            .checked_mul(values.len() as u128)
            .ok_or(NativeError::Overflow)?;
        if total > self.limits.max_visits as u128 {
            return Err(NativeError::ResourceLimit);
        }
        if values
            .values()
            .flatten()
            .any(|v| v.is_array() || v.is_object())
        {
            return Err(NativeError::Parameter("scalar DGGS-JSON values required"));
        }
        let properties:serde_json::Map<String,Value>=values.iter().map(|(key,data)|(key.clone(),json!([{"depth":depth,"shape":{"count":count as u64,"subZones":count as u64},"data":data}]))).collect();
        Ok(
            json!({"dggrs":self.dggrs_uri(),"zoneId":self.text_id(parent)?,"depths":[depth],"nativeOrder":self.order_name(),"values":properties}),
        )
    }
    pub(super) fn order_name(&self) -> &'static str {
        match self.family() {
            Family::Triangle => "mbd-child-dfs-v1",
            Family::Hexagon => "a3-vertex-v1",
            Family::Hexagon4 => "a4-vertex-v1",
            Family::Hexagon7 => "a7-vertex-v1",
            Family::Hexagon13 => "a13-vertex-v1",
            Family::HexPower { .. } => "power-vertex-v1",
        }
    }
    /// Scalar per-zone DGGS-JSON. Extra tensor dimensions and quantized vector
    /// geometry require different decoding and are explicitly rejected.
    pub fn decode_dggs_json(
        &self,
        document: &Value,
        requested_depth: Option<u8>,
        segments: usize,
        centroids: bool,
    ) -> Result<Value> {
        let invalid = || NativeError::Parameter("invalid or unsupported DGGS-JSON document");
        if document["dggrs"].as_str() != Some(self.dggrs_uri().as_str()) {
            return Err(NativeError::InvalidId);
        }
        if document
            .get("nativeOrder")
            .is_some_and(|v| v.as_str() != Some(self.order_name()))
        {
            return Err(invalid());
        }
        if document
            .get("dimensions")
            .is_some_and(|v| !v.as_array().is_some_and(|a| a.is_empty()))
        {
            return Err(invalid());
        }
        let parent = self.parse_id(document["zoneId"].as_str().ok_or_else(invalid)?)?;
        let depths = document["depths"].as_array().ok_or_else(invalid)?;
        let mut depth_set = BTreeSet::new();
        for d in depths {
            let d = d.as_u64().filter(|&v| v <= 30).ok_or_else(invalid)? as u8;
            if !depth_set.insert(d) {
                return Err(invalid());
            }
        }
        let depth = requested_depth
            .or_else(|| depth_set.first().copied())
            .ok_or_else(invalid)?;
        if !depth_set.contains(&depth) {
            return Err(invalid());
        }
        let zones = self.subzones(parent, depth)?;
        let values = document["values"].as_object().ok_or_else(invalid)?;
        let total = zones
            .len()
            .checked_mul(values.len())
            .ok_or(NativeError::Overflow)?;
        if total > self.limits.max_visits {
            return Err(NativeError::ResourceLimit);
        }
        let mut selected = BTreeMap::new();
        for (key, entries) in values {
            let entries = entries.as_array().ok_or_else(invalid)?;
            let matching = entries
                .iter()
                .filter(|v| v["depth"].as_u64() == Some(depth as u64))
                .collect::<Vec<_>>();
            if matching.len() != 1 {
                return Err(invalid());
            }
            let entry = matching[0];
            let data = entry["data"].as_array().ok_or_else(invalid)?;
            if data.len() != zones.len() {
                return Err(invalid());
            }
            if let Some(shape) = entry.get("shape") {
                if !shape.is_object() {
                    return Err(invalid());
                }
                for field in ["count", "subZones"] {
                    if shape
                        .get(field)
                        .is_some_and(|v| v.as_u64() != Some(zones.len() as u64))
                    {
                        return Err(invalid());
                    }
                }
                if shape
                    .get("dimensions")
                    .is_some_and(|v| !v.as_object().is_some_and(|o| o.is_empty()))
                {
                    return Err(invalid());
                }
            }
            if data.iter().any(|v| v.is_array() || v.is_object()) {
                return Err(invalid());
            }
            selected.insert(key, data);
        }
        let mut collection = self.geojson_collection(&zones, segments, centroids)?;
        for (i, feature) in collection["features"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            for (key, data) in &selected {
                feature["properties"][*key] = data[i].clone();
            }
        }
        Ok(collection)
    }
}

fn geometry_samples(geometry: &Value) -> usize {
    fn count(value: &Value) -> usize {
        let Some(array) = value.as_array() else {
            return 0;
        };
        if array.first().is_some_and(Value::is_number) {
            1
        } else {
            array.iter().map(count).sum()
        }
    }
    count(&geometry["coordinates"])
}

fn polygon_geometry(
    polygon: &SphericalPolygon,
    surface: Surface,
    segments: usize,
) -> Result<Value> {
    let points = polygon.refined(segments)?;
    let mut geographic_points = Vec::with_capacity(points.len() + 2);
    for (i, &a) in points.iter().enumerate() {
        let b = points[(i + 1) % points.len()];
        geographic_points.push(a);
        // An edge can pass through a pole without any refinement sample
        // landing on it (in particular for odd segment counts). Longitude is
        // discontinuous there, so retain the pole explicitly before unwrapping.
        let normal = a.cross(b - a);
        if a.x.hypot(a.y) > 2e-14
            && b.x.hypot(b.y) > 2e-14
            && normal.z.abs() <= 32.0 * f64::EPSILON * normal.length()
        {
            for pole in [Vec3::Z, -Vec3::Z] {
                if crate::spherical::on_arc(a, b, pole) {
                    geographic_points.push(pole);
                }
            }
        }
    }
    let mut coordinates = geographic_points
        .into_iter()
        .map(|p| Ok(surface.to_crs(Crs::Crs84, p)?))
        .collect::<Result<Vec<_>>>()?;
    const POLAR_LATITUDE_LIMIT: f64 = 90.0 - 1.2e-12;
    let start = coordinates
        .iter()
        .position(|p| p[1].abs() < POLAR_LATITUDE_LIMIT)
        .ok_or(NativeError::Parameter("degenerate polar ring"))?;
    coordinates.rotate_left(start);
    let center_lon = surface.to_crs(Crs::Crs84, polygon.center())?[0];
    let mut ring = Vec::<[f64; 2]>::with_capacity(coordinates.len() + 6);
    let mut i = 0;
    while i < coordinates.len() {
        let [lon, lat] = coordinates[i];
        if lat.abs() >= POLAR_LATITUDE_LIMIT {
            let pole = 90.0f64.copysign(lat);
            let mut j = i + 1;
            while j < coordinates.len()
                && coordinates[j][1].abs() >= POLAR_LATITUDE_LIMIT
                && coordinates[j][1].signum() == pole.signum()
            {
                j += 1;
            }
            let next_non_polar = (j..j + coordinates.len())
                .map(|k| coordinates[k % coordinates.len()])
                .find(|p| p[1].abs() < POLAR_LATITUDE_LIMIT)
                .ok_or(NativeError::Parameter("degenerate polar ring"))?;
            let previous = ring.last().unwrap()[0];
            let mut next = unwrap_longitude(next_non_polar[0], previous);
            if ((next - previous).abs() - 180.0).abs() < 1e-10 {
                let alternative = next - (next - previous).signum() * 360.0;
                let distance =
                    |end: f64| unwrap_longitude((previous + end) / 2.0, center_lon) - center_lon;
                if distance(alternative).abs() < distance(next).abs() {
                    next = alternative;
                }
            }
            ring.push([previous, pole]);
            ring.push([next, pole]);
            i = j;
        } else {
            let lon = ring
                .last()
                .map(|p| unwrap_longitude(lon, p[0]))
                .unwrap_or(lon);
            ring.push([lon, lat]);
            i += 1;
        }
    }
    let mut close = ring[0];
    let last = ring.last().unwrap()[0];
    while close[0] - last > 180.0 {
        close[0] -= 360.0
    }
    while close[0] - last < -180.0 {
        close[0] += 360.0
    }
    ring.push(close);
    if (close[0] - ring[0][0]).abs() > 180.0 {
        let pole = if polygon.contains(Vec3::Z) {
            90.0
        } else if polygon.contains(-Vec3::Z) {
            -90.0
        } else {
            return Err(NativeError::Parameter("unresolved polygon winding"));
        };
        // Start a winding cap at the antimeridian, rather than closing it at
        // an arbitrary sampled vertex. Otherwise clipping creates two parts
        // with a shared internal meridian (and roundoff can make them overlap).
        let winding = 360.0f64.copysign(close[0] - ring[0][0]);
        let band = (ring[0][0] + 180.0) / 360.0;
        let seam = (if winding > 0.0 {
            band.ceil()
        } else {
            band.floor()
        }) * 360.0
            - 180.0;
        let i = ring
            .windows(2)
            .position(|p| {
                if winding > 0.0 {
                    p[0][0] <= seam && seam <= p[1][0]
                } else {
                    p[1][0] <= seam && seam <= p[0][0]
                }
            })
            .ok_or(NativeError::Parameter("unresolved polar seam"))?;
        let latitude = longitude_intersection(ring[i], ring[i + 1], seam)[1];
        let first_lon = if winding > 0.0 { -180.0 } else { 180.0 };
        let shift = seam - first_lon;
        let mut cap = vec![[first_lon, latitude]];
        cap.extend(ring[i + 1..].iter().map(|p| [p[0] - shift, p[1]]));
        cap.extend(ring[1..=i].iter().map(|p| [p[0] + winding - shift, p[1]]));
        cap.push([-first_lon, latitude]);
        cap.push([-first_lon, pole]);
        cap.push([first_lon, pole]);
        ring = cap;
        ring.push(ring[0]);
    }
    // A cell edge on the antimeridian can come back from `to_crs` one or two
    // ulps on the wrong side of the seam. Snap such longitudes onto the seam
    // so clipping does not cut off a hair-width (and possibly self-intersecting)
    // extra part. Only points within the tolerance of a seam move.
    for p in &mut ring {
        let seam = ((p[0] + 180.0) / 360.0).round() * 360.0 - 180.0;
        if p[0] != seam && (p[0] - seam).abs() <= SEAM_SNAP_DEGREES {
            p[0] = seam;
        }
    }
    // Cut only at the antimeridian. Adjacent artificial meridian cuts would
    // create MultiPolygon parts sharing an edge, which are invalid in GIS.
    let min = ring.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let max = ring.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
    let mut polygons = Vec::new();
    for band in ((min + 180.0) / 360.0).floor() as i32..=((max + 180.0) / 360.0).floor() as i32 {
        let left = band as f64 * 360.0 - 180.0;
        let right = left + 360.0;
        let mut clipped = clip_longitude(&clip_longitude(&ring, left, true), right, false);
        clipped.dedup();
        if clipped.len() > 1 && clipped.first() == clipped.last() {
            clipped.pop();
        }
        if clipped.len() < 3 {
            continue;
        }
        // Parts narrower than the seam tolerance are clipping artifacts.
        let part_min = clipped.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
        let part_max = clipped
            .iter()
            .map(|p| p[0])
            .fold(f64::NEG_INFINITY, f64::max);
        if part_max - part_min < SEAM_SNAP_DEGREES {
            continue;
        }
        let origin = clipped[0];
        let signed: f64 = (0..clipped.len())
            .map(|i| {
                let a = clipped[i];
                let b = clipped[(i + 1) % clipped.len()];
                (a[0] - origin[0]) * (b[1] - origin[1]) - (b[0] - origin[0]) * (a[1] - origin[1])
            })
            .sum();
        // A part with no planar area is degenerate whatever its width.
        if signed.abs() < 1e-24 {
            continue;
        }
        if signed < 0.0 {
            clipped.reverse()
        }
        let shift = band as f64 * 360.0;
        for p in &mut clipped {
            p[0] = (p[0] - shift).clamp(-180.0, 180.0)
        }
        clipped.push(clipped[0]);
        polygons.push(vec![clipped]);
    }
    if polygons.is_empty() {
        return Err(NativeError::Parameter("empty geographic polygon"));
    }
    Ok(if polygons.len() == 1 {
        json!({"type":"Polygon","coordinates":polygons.remove(0)})
    } else {
        json!({"type":"MultiPolygon","coordinates":polygons})
    })
}
fn unwrap_longitude(mut longitude: f64, reference: f64) -> f64 {
    while longitude - reference > 180.0 {
        longitude -= 360.0
    }
    while longitude - reference < -180.0 {
        longitude += 360.0
    }
    longitude
}
fn clip_longitude(input: &[[f64; 2]], boundary: f64, greater: bool) -> Vec<[f64; 2]> {
    if input.is_empty() {
        return vec![];
    }
    let inside = |p: [f64; 2]| {
        if greater {
            p[0] >= boundary
        } else {
            p[0] <= boundary
        }
    };
    let mut result = Vec::new();
    let mut a = *input.last().unwrap();
    for &b in input {
        if inside(a) != inside(b) {
            result.push(longitude_intersection(a, b, boundary));
        }
        if inside(b) {
            result.push(b)
        }
        a = b;
    }
    result
}

fn longitude_intersection(a: [f64; 2], b: [f64; 2], boundary: f64) -> [f64; 2] {
    // Interpolating at t=1 need not reproduce b's latitude exactly. Keeping
    // the original endpoint avoids a backtracking spike along the seam.
    if a[0] == boundary {
        a
    } else if b[0] == boundary {
        b
    } else {
        let t = (boundary - a[0]) / (b[0] - a[0]);
        [boundary, a[1] + t * (b[1] - a[1])]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping_reuses_boundary_vertices_without_spikes() {
        let latitude = 1.4439972656713257e-15;
        let ring = [
            [179.0, -0.631],
            [180.0, latitude],
            [181.0, 0.631],
            [181.0, 20.0],
            [179.0, 20.0],
        ];
        let clipped = clip_longitude(&ring, 180.0, true);
        let near_equator: Vec<_> = clipped.iter().filter(|p| p[1].abs() < 1e-10).collect();
        assert!(near_equator.iter().all(|p| p[1] == latitude), "{clipped:?}");
    }

    #[test]
    fn polar_dead_zone_and_consecutive_polar_samples_produce_valid_geojson() {
        // Place two adjacent vertices inside the former dead zone (rho ~ 1.9e-14 rad,
        // latitude ~ 90 - 1.09e-12 deg) so both classify as polar consecutively.
        let p0 = Vec3::new(1.8e-14, 0.0, 1.0).normalize();
        let p1 = Vec3::new(0.0, 1.8e-14, 1.0).normalize();
        let p2 = Vec3::new(0.0, 0.3, 0.95).normalize();
        let p3 = Vec3::new(0.3, 0.0, 0.95).normalize();
        let poly = SphericalPolygon::new(vec![p3, p2, p1, p0]).unwrap();
        let geom = polygon_geometry(&poly, Surface::Sphere { radius: 1.0 }, 1).unwrap();
        assert_eq!(geom["type"], "Polygon");
        let ring = geom["coordinates"][0].as_array().unwrap();
        assert_eq!(ring.first(), ring.last());
        let pole_points: Vec<f64> = ring
            .iter()
            .filter(|p| p[1].as_f64().unwrap() == 90.0)
            .map(|p| p[0].as_f64().unwrap())
            .collect();
        assert_eq!(
            pole_points.len(),
            2,
            "expected collapsed polar pair: {ring:?}"
        );
        assert!((pole_points[0] - 90.0).abs() < 1e-9 || (pole_points[0] - 0.0).abs() < 1e-9);
    }

    #[test]
    fn encode_dggs_json_returns_resource_limit_when_subzones_exceed_max_zones() {
        let g = NativeGrid::new(
            icosahedron(),
            Family::Triangle,
            Surface::Wgs84Authalic,
            Limits {
                max_zones: 2,
                max_visits: 100,
                max_sites: 100,
            },
        )
        .unwrap();
        let root = g.zone_at_rank(0, 0).unwrap();
        let values = BTreeMap::from([("v".into(), vec![json!(1); 4])]);
        assert!(matches!(
            g.encode_dggs_json(root, 1, &values),
            Err(NativeError::ResourceLimit)
        ));
    }
}
