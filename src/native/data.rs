use super::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const TENSOR_ORDER: &str = "subzone-major-dimensions-last-fastest-v1";
fn invalid() -> NativeError {
    NativeError::Parameter("invalid or unsupported native DGGS-JSON tensor")
}
fn coordinate(v: &Value) -> bool {
    v.is_number() || v.is_string()
}
fn scalar(v: &Value) -> bool {
    !v.is_array() && !v.is_object()
}
fn size(v: &Value) -> Result<usize> {
    usize::try_from(v.as_u64().ok_or_else(invalid)?).map_err(|_| NativeError::Overflow)
}
fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(NativeError::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(NativeError::Overflow)
}

struct Axis<'a> {
    name: &'a str,
    size: usize,
    grid: &'a Value,
}
fn axes(metadata: &[Value], budget: usize) -> Result<(Vec<Axis<'_>>, usize, usize)> {
    if metadata.len() > 16 {
        return Err(invalid());
    }
    let mut names = BTreeSet::new();
    let mut result = Vec::new();
    let (mut cells, mut coordinates) = (1, 0);
    for d in metadata {
        let name = d["name"]
            .as_str()
            .filter(|n| !n.is_empty())
            .ok_or_else(invalid)?;
        if !names.insert(name) {
            return Err(invalid());
        }
        let interval = d["interval"]
            .as_array()
            .filter(|a| a.len() == 2 && a.iter().all(|v| v.is_null() || coordinate(v)))
            .ok_or_else(invalid)?;
        let _ = interval;
        let grid = &d["grid"];
        let n = size(&grid["cellsCount"])?;
        if n == 0 {
            return Err(invalid());
        }
        if let Some(c) = grid.get("coordinates") {
            let c = c
                .as_array()
                .filter(|a| a.len() == n && a.iter().all(coordinate))
                .ok_or_else(invalid)?;
            if grid.get("firstCoordinate").is_some() || grid.get("resolution").is_some() {
                return Err(invalid());
            }
            coordinates = add(coordinates, c.len())?;
        } else if !coordinate(&grid["firstCoordinate"]) || !coordinate(&grid["resolution"]) {
            return Err(invalid());
        }
        cells = product(cells, n)?;
        if cells > budget || coordinates > budget {
            return Err(NativeError::ResourceLimit);
        }
        result.push(Axis {
            name,
            size: n,
            grid,
        });
    }
    Ok((result, cells, coordinates))
}

#[derive(Clone, Debug)]
pub struct DataDimension {
    pub name: String,
    pub coordinates: Vec<Value>,
}

impl NativeGrid {
    /// Native explicit-axis tensor profile. Last declared axis varies fastest.
    pub fn encode_dggs_json_tensor(
        &self,
        parent: Zone,
        depth: u8,
        dimensions: &[DataDimension],
        values: &BTreeMap<String, Vec<Value>>,
    ) -> Result<Value> {
        if dimensions.len() > 16 {
            return Err(invalid());
        }
        // Validate lengths/products before cloning caller-owned coordinate data.
        let mut names = BTreeSet::new();
        let (mut cells, mut coordinates) = (1, 0);
        for d in dimensions {
            if d.name.is_empty()
                || !names.insert(&d.name)
                || d.coordinates.is_empty()
                || !d.coordinates.iter().all(coordinate)
            {
                return Err(invalid());
            }
            cells = product(cells, d.coordinates.len())?;
            coordinates = add(coordinates, d.coordinates.len())?;
            if cells > self.limits.max_visits || coordinates > self.limits.max_visits {
                return Err(NativeError::ResourceLimit);
            }
        }
        let n = self.count_subzones(parent, depth)?;
        if n > self.limits.max_zones as u128 {
            return Err(NativeError::ResourceLimit);
        }
        let n = usize::try_from(n).map_err(|_| NativeError::Overflow)?;
        let count = product(n, cells)?;
        let total = add(product(count, values.len())?, coordinates)?;
        if count > self.limits.max_visits || total > self.limits.max_visits {
            return Err(NativeError::ResourceLimit);
        }
        if values
            .values()
            .any(|data| data.len() != count || !data.iter().all(scalar))
        {
            return Err(invalid());
        }
        let sizes: BTreeMap<_, _> = dimensions
            .iter()
            .map(|d| (&d.name, d.coordinates.len()))
            .collect();
        let metadata: Vec<_> = dimensions
            .iter()
            .map(|d| {
                json!({"name":d.name,
            "interval":[d.coordinates.first(),d.coordinates.last()],
            "grid":{"cellsCount":d.coordinates.len(),"coordinates":d.coordinates}})
            })
            .collect();
        let properties:serde_json::Map<_,_>=values.iter().map(|(name,data)|(name.clone(),json!([{
            "depth":depth,"shape":{"count":count,"subZones":n,"dimensions":sizes},"data":data
        }]))).collect();
        Ok(
            json!({"dggrs":self.dggrs_uri(),"zoneId":self.text_id(parent)?,"depths":[depth],
            "nativeOrder":self.order_name(),"nativeTensorOrder":TENSOR_ORDER,"dimensions":metadata,"values":properties}),
        )
    }
    /// Select one explicitly indexed value per subzone from a native tensor.
    /// Regular string grids are retained as metadata, not evaluated as dates.
    pub fn decode_dggs_json_slice(
        &self,
        document: &Value,
        requested_depth: Option<u8>,
        selection: &BTreeMap<String, usize>,
        segments: usize,
        centroids: bool,
    ) -> Result<Value> {
        let metadata = match document.get("dimensions") {
            None => &[][..],
            Some(v) => v.as_array().ok_or_else(invalid)?.as_slice(),
        };
        if metadata.is_empty() {
            if !selection.is_empty() {
                return Err(invalid());
            }
            return self.decode_dggs_json(document, requested_depth, segments, centroids);
        }
        if document["dggrs"].as_str() != Some(self.dggrs_uri().as_str()) {
            return Err(NativeError::InvalidId);
        }
        if document["nativeOrder"].as_str() != Some(self.order_name())
            || document["nativeTensorOrder"].as_str() != Some(TENSOR_ORDER)
        {
            return Err(invalid());
        }
        let parent = self.parse_id(document["zoneId"].as_str().ok_or_else(invalid)?)?;
        let depths = document["depths"].as_array().ok_or_else(invalid)?;
        let mut declared = BTreeSet::new();
        for d in depths {
            let d = u8::try_from(d.as_u64().ok_or_else(invalid)?).map_err(|_| invalid())?;
            if d > 30 || !declared.insert(d) {
                return Err(invalid());
            }
        }
        let depth = requested_depth
            .or_else(|| declared.first().copied())
            .ok_or_else(invalid)?;
        if !declared.contains(&depth) {
            return Err(invalid());
        }
        let (axes, cells, coordinates) = axes(metadata, self.limits.max_visits)?;
        if selection.len() != axes.len() {
            return Err(invalid());
        }
        let mut offset = 0;
        let mut slice = serde_json::Map::new();
        for a in &axes {
            let index = *selection
                .get(a.name)
                .filter(|&&i| i < a.size)
                .ok_or_else(invalid)?;
            offset = add(product(offset, a.size)?, index)?;
            let mut info = json!({"index":index,"grid":a.grid});
            if let Some(c) = a.grid.get("coordinates") {
                info["coordinate"] = c[index].clone();
            }
            slice.insert(a.name.into(), info);
        }
        let properties = document["values"].as_object().ok_or_else(invalid)?;
        let mut selected = BTreeMap::new();
        let mut subzones = None;
        let mut total = coordinates;
        // Validate every selected property's complete payload before geometry.
        for (name, entries) in properties {
            let entries = entries.as_array().ok_or_else(invalid)?;
            let mut matching = entries
                .iter()
                .filter(|e| e["depth"].as_u64() == Some(depth as u64));
            let entry = matching.next().ok_or_else(invalid)?;
            if matching.next().is_some() {
                return Err(invalid());
            }
            let shape = &entry["shape"];
            let n = size(&shape["subZones"])?;
            if n == 0 || subzones.is_some_and(|expected| expected != n) {
                return Err(invalid());
            }
            subzones = Some(n);
            let count = product(n, cells)?;
            total = add(total, count)?;
            if n > self.limits.max_zones
                || count > self.limits.max_visits
                || total > self.limits.max_visits
            {
                return Err(NativeError::ResourceLimit);
            }
            if size(&shape["count"])? != count {
                return Err(invalid());
            }
            let dims = shape["dimensions"]
                .as_object()
                .filter(|o| o.len() == axes.len())
                .ok_or_else(invalid)?;
            for a in &axes {
                if size(dims.get(a.name).ok_or_else(invalid)?)? != a.size {
                    return Err(invalid());
                }
            }
            let data = entry["data"]
                .as_array()
                .filter(|d| d.len() == count && d.iter().all(scalar))
                .ok_or_else(invalid)?;
            selected.insert(name, data);
        }
        let zones = self.subzones(parent, depth)?;
        let n = zones.len();
        if subzones.is_some_and(|expected| expected != n) {
            return Err(invalid());
        }
        let mut collection = self.geojson_collection(&zones, segments, centroids)?;
        for (i, feature) in collection["features"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            for (name, data) in &selected {
                feature["properties"][*name] = data[i * cells + offset].clone();
            }
        }
        collection["mbd"]["slice"] = Value::Object(slice);
        Ok(collection)
    }
}
