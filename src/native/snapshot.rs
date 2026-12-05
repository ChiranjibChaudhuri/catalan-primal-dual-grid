//! Exact-bit replay of a previously identified base configuration.
use super::*;
use serde_json::{Value, json};

const PROFILE: &str = "catalan-dggs/native-configuration";
const IDENTITY_SCHEME: &str = "samavati-mbd/native-id/1/centroid-a3/1";

fn invalid() -> NativeError {
    NativeError::Parameter("invalid or unsupported native configuration snapshot")
}

fn fields(value: &Value, names: &[&str]) -> Result<()> {
    let object = value.as_object().ok_or_else(invalid)?;
    if object.len() != names.len() || names.iter().any(|name| !object.contains_key(*name)) {
        return Err(invalid());
    }
    Ok(())
}

fn bits(value: &Value) -> Result<f64> {
    let text = value.as_str().ok_or_else(invalid)?;
    if text.len() != 16
        || !text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(invalid());
    }
    let result = f64::from_bits(u64::from_str_radix(text, 16).map_err(|_| invalid())?);
    if !result.is_finite() {
        return Err(invalid());
    }
    Ok(result)
}

fn budget(vertices: usize, faces: usize, limits: Limits, max_faces: usize) -> Result<()> {
    if vertices > limits.max_sites
        || faces > max_faces
        || vertices > u32::MAX as usize
        || faces > u32::MAX as usize
        || vertices
            .checked_add(faces)
            .and_then(|n| n.checked_mul(3))
            .is_none_or(|n| n > limits.max_visits)
    {
        return Err(NativeError::ResourceLimit);
    }
    Ok(())
}

fn family_value(family: Family) -> Value {
    match family {
        Family::Triangle => json!({"kind":"triangle"}),
        Family::Hexagon => json!({"kind":"hexagon"}),
        Family::Hexagon4 => json!({"kind":"hexagon4"}),
        Family::Hexagon7 => json!({"kind":"hexagon7"}),
        Family::Hexagon13 => json!({"kind":"hexagon13"}),
        Family::HexPower { aperture, steps } => {
            json!({"kind":"hex-power","aperture":aperture.ratio(),"steps":steps})
        }
    }
}

fn family(value: &Value) -> Result<Family> {
    if value["kind"] == "hex-power" {
        fields(value, &["kind", "aperture", "steps"])?;
        let aperture = match value["aperture"].as_u64() {
            Some(3) => Aperture::Three,
            Some(4) => Aperture::Four,
            Some(7) => Aperture::Seven,
            Some(13) => Aperture::Thirteen,
            _ => return Err(invalid()),
        };
        let steps =
            u8::try_from(value["steps"].as_u64().ok_or_else(invalid)?).map_err(|_| invalid())?;
        return Ok(Family::HexPower { aperture, steps });
    }
    fields(value, &["kind"])?;
    match value["kind"].as_str() {
        Some("triangle") => Ok(Family::Triangle),
        Some("hexagon") => Ok(Family::Hexagon),
        Some("hexagon4") => Ok(Family::Hexagon4),
        Some("hexagon7") => Ok(Family::Hexagon7),
        Some("hexagon13") => Ok(Family::Hexagon13),
        _ => Err(invalid()),
    }
}

fn geometry(value: &Value, family: Family) -> Result<Option<HexGeometry>> {
    if family == Family::Triangle {
        return if value.is_null() {
            Ok(None)
        } else {
            Err(invalid())
        };
    }
    Ok(Some(match value.as_str() {
        Some("interpolating-v1") => HexGeometry::Interpolating,
        Some("intrinsic-equilateral-gnomonic-v1") => HexGeometry::Intrinsic,
        Some("slice-dice-primal-v1") => HexGeometry::SliceDice,
        Some("smooth-catalan") => HexGeometry::SmoothCatalan,
        #[cfg(feature = "experimental-pentagon-calibration")]
        Some("rejected-pentagon-calibration-v1") => HexGeometry::BalancedPentagons,
        _ => return Err(invalid()),
    }))
}

fn geometry_value(geometry: Option<HexGeometry>) -> Value {
    match geometry {
        None => Value::Null,
        Some(HexGeometry::Interpolating) => json!("interpolating-v1"),
        Some(HexGeometry::Intrinsic) => json!("intrinsic-equilateral-gnomonic-v1"),
        Some(HexGeometry::SliceDice) => json!("slice-dice-primal-v1"),
        Some(HexGeometry::SmoothCatalan) => json!("smooth-catalan"),
        #[cfg(feature = "experimental-pentagon-calibration")]
        Some(HexGeometry::BalancedPentagons) => json!("rejected-pentagon-calibration-v1"),
    }
}

impl NativeGrid {
    /// Export the complete ordered base and metric identity without decimal
    /// float round trips. Mesh scalars are bounded by `max_visits`, vertices by
    /// `max_sites`. The caller must persist this document alongside native IDs.
    pub fn configuration_snapshot(&self) -> Result<Value> {
        budget(
            self.mesh().vertices().len(),
            self.mesh().faces().len(),
            self.limits,
            usize::MAX,
        )?;
        let vertices: Vec<_> = self
            .mesh()
            .vertices()
            .iter()
            .map(|p| p.to_array().map(|x| format!("{:016x}", x.to_bits())))
            .collect();
        Ok(json!({
            "profile":PROFILE,"version":1,"identityScheme":IDENTITY_SCHEME,
            "configurationId":self.configuration_id(),"family":family_value(self.family()),
            "surface":{"kind":match self.surface {Surface::Sphere {..}=>"sphere",Surface::Wgs84Authalic=>"wgs84-authalic"},"radiusBits":format!("{:016x}",self.surface.radius().to_bits())},
            "hexGeometry":geometry_value(self.hex_geometry()),
            "mesh":{"coordinateEncoding":"ieee754-binary64-hex","vertices":vertices,"faces":self.mesh().faces()}
        }))
    }

    /// Replay exact base bits and face order, then independently recompute the
    /// historical configuration fingerprint. Limits belong to this process;
    /// they are not imported from the document. No procedural base is rebuilt.
    pub fn from_configuration_snapshot(
        snapshot: &Value,
        limits: Limits,
        max_faces: usize,
    ) -> Result<Self> {
        fields(
            snapshot,
            &[
                "profile",
                "version",
                "identityScheme",
                "configurationId",
                "family",
                "surface",
                "hexGeometry",
                "mesh",
            ],
        )?;
        if snapshot["profile"] != PROFILE
            || snapshot["version"].as_u64() != Some(1)
            || snapshot["identityScheme"] != IDENTITY_SCHEME
        {
            return Err(invalid());
        }
        let claimed = snapshot["configurationId"].as_str().ok_or_else(invalid)?;
        let family = family(&snapshot["family"])?;
        let geometry = geometry(&snapshot["hexGeometry"], family)?;
        let surface = &snapshot["surface"];
        fields(surface, &["kind", "radiusBits"])?;
        let radius = bits(&surface["radiusBits"])?;
        let surface = match surface["kind"].as_str() {
            Some("sphere") => Surface::Sphere { radius },
            Some("wgs84-authalic")
                if radius.to_bits() == Surface::Wgs84Authalic.radius().to_bits() =>
            {
                Surface::Wgs84Authalic
            }
            _ => return Err(invalid()),
        };
        Self::validate_configuration(family, surface, limits)?;
        let mesh = &snapshot["mesh"];
        fields(mesh, &["coordinateEncoding", "vertices", "faces"])?;
        if mesh["coordinateEncoding"] != "ieee754-binary64-hex" {
            return Err(invalid());
        }
        let vertices = mesh["vertices"].as_array().ok_or_else(invalid)?;
        let faces = mesh["faces"].as_array().ok_or_else(invalid)?;
        budget(vertices.len(), faces.len(), limits, max_faces)?;
        let vertices = vertices
            .iter()
            .map(|vertex| {
                let axes = vertex
                    .as_array()
                    .filter(|v| v.len() == 3)
                    .ok_or_else(invalid)?;
                Ok(Vec3::new(bits(&axes[0])?, bits(&axes[1])?, bits(&axes[2])?))
            })
            .collect::<Result<Vec<_>>>()?;
        let faces = faces
            .iter()
            .map(|face| {
                let indices = face
                    .as_array()
                    .filter(|f| f.len() == 3)
                    .ok_or_else(invalid)?;
                let mut result = [0; 3];
                for (axis, index) in indices.iter().enumerate() {
                    result[axis] = u32::try_from(index.as_u64().ok_or_else(invalid)?)
                        .map_err(|_| invalid())?;
                }
                Ok(result)
            })
            .collect::<Result<Vec<_>>>()?;
        let mesh = TriMesh::new(vertices, faces).map_err(BaseError::from)?;
        let legacy = identity::fingerprint(&mesh, family, surface);
        let actual = match geometry {
            Some(geometry) => identity::metric_fingerprint(legacy, geometry),
            None => legacy,
        };
        if actual != claimed {
            return Err(NativeError::InvalidId);
        }
        let grid = Self::new(mesh, family, surface, limits)?;
        match geometry {
            Some(geometry) => grid.with_hex_geometry(geometry),
            None => Ok(grid),
        }
    }
}
