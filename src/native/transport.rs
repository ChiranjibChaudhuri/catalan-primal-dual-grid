//! Tangent spin-one great-circle transport on complete native one-rings.
use super::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

const FRAME_POLICY: &str = "least-aligned-axis-v1";
const FRAME_DOMAIN: &[u8] = b"catalan-dggs/tangent-frames/1\0";
type Rotation = [[f64; 2]; 2];

/// Factory-bound geometry; mutation of public fields invalidates export.
#[derive(Clone, Debug)]
pub struct TangentTransportStencil {
    pub stencil: HexStencil,
    pub input_centers: Vec<Vec3>,
    pub input_frames: Vec<[Vec3; 2]>,
    /// Neighbor coordinates to output-center coordinates; padded slots are zero.
    pub rotations: Vec<[Rotation; 6]>,
    configuration: String,
    frame_identity: String,
    seal: [u8; 32],
}
fn frame(p: Vec3) -> Result<[Vec3; 2]> {
    if !p.is_finite() || (p.length_squared() - 1.).abs() > 1e-12 {
        return Err(NativeError::Parameter("invalid tangent center"));
    }
    let mut axis = 0;
    for i in 1..3 {
        if p[i].abs() < p[axis].abs() {
            axis = i;
        }
    }
    let basis = [Vec3::X, Vec3::Y, Vec3::Z][axis];
    let first = (basis - p * p.dot(basis)).normalize();
    let second = p.cross(first);
    if !first.is_finite() || !second.is_finite() {
        return Err(NativeError::Parameter("unresolved tangent frame"));
    }
    Ok([first, second])
}
fn rotation(p: Vec3, q: Vec3, source: [Vec3; 2], target: [Vec3; 2]) -> Result<Rotation> {
    let denominator = 1. + p.dot(q);
    if !denominator.is_finite() || denominator <= 1e-10 || (p - q).length() <= 256. * f64::EPSILON {
        return Err(NativeError::Parameter(
            "antipodal or unresolved transport edge",
        ));
    }
    let moved = source.map(|v| v - (p + q) * (v.dot(q) / denominator));
    let result = std::array::from_fn(|i| std::array::from_fn(|j| target[i].dot(moved[j])));
    if result.iter().flatten().any(|x| !x.is_finite()) {
        return Err(NativeError::Parameter("invalid transport rotation"));
    }
    Ok(result)
}
fn transpose(t: Rotation) -> Rotation {
    [[t[0][0], t[1][0]], [t[0][1], t[1][1]]]
}
fn frame_identity(
    configuration: &str,
    level: u8,
    ranks: &[u128],
    centers: &[Vec3],
    frames: &[[Vec3; 2]],
) -> String {
    let mut hash = Sha256::new();
    hash.update(FRAME_DOMAIN);
    hash.update(configuration.as_bytes());
    hash.update([level]);
    for rank in ranks {
        hash.update(rank.to_le_bytes());
    }
    for point in centers {
        for x in point.to_array() {
            hash.update(x.to_bits().to_le_bytes());
        }
    }
    for basis in frames {
        for point in basis {
            for x in point.to_array() {
                hash.update(x.to_bits().to_le_bytes());
            }
        }
    }
    format!("{:x}", hash.finalize())
}
impl NativeGrid {
    /// Bounded one-ring transport; no global tangent frame or flat connection is assumed.
    pub fn tangent_transport_stencil(
        &self,
        level: u8,
        outputs: Option<&[Zone]>,
    ) -> Result<TangentTransportStencil> {
        let stencil = self.hex_stencil(level, outputs)?;
        let visits = stencil
            .output_ranks
            .len()
            .checked_mul(6)
            .and_then(|n| n.checked_add(stencil.input_ranks.len()))
            .ok_or(NativeError::Overflow)?;
        if visits > self.limits.max_visits {
            return Err(NativeError::ResourceLimit);
        }
        let mut query = self.query();
        let mut centers = Vec::with_capacity(stencil.input_ranks.len());
        let mut frames = Vec::with_capacity(stencil.input_ranks.len());
        for &rank in &stencil.input_ranks {
            let p = query.center(self.zone_at_rank(level, rank)?)?;
            centers.push(p);
            frames.push(frame(p)?);
        }
        let evaluated = query.hex.as_ref().map_or(0, HexQuery::evaluated_sites);
        let mut pairs = BTreeMap::<(u128, u128), Rotation>::new();
        let mut rotations = vec![[[[0.; 2]; 2]; 6]; stencil.output_ranks.len()];
        for (i, row) in stencil.indices.iter().enumerate() {
            let center = row[0] as usize;
            for slot in 0..stencil.degrees[i] as usize {
                let neighbor = row[slot + 1] as usize;
                let (lo, hi) = if stencil.input_ranks[center] < stencil.input_ranks[neighbor] {
                    (center, neighbor)
                } else {
                    (neighbor, center)
                };
                let key = (stencil.input_ranks[lo], stencil.input_ranks[hi]);
                let canonical = match pairs.get(&key) {
                    Some(&t) => t,
                    None => {
                        let t = rotation(centers[lo], centers[hi], frames[lo], frames[hi])?;
                        pairs.insert(key, t);
                        t
                    }
                };
                rotations[i][slot] = if center == hi {
                    canonical
                } else {
                    transpose(canonical)
                };
            }
        }
        let identity = frame_identity(
            self.configuration_id(),
            level,
            &stencil.input_ranks,
            &centers,
            &frames,
        );
        let mut result = TangentTransportStencil {
            stencil: stencil.seal(self, visits, evaluated),
            input_centers: centers,
            input_frames: frames,
            rotations,
            configuration: self.configuration_id().to_owned(),
            frame_identity: identity,
            seal: [0; 32],
        };
        result.seal = result.binary_seal();
        Ok(result)
    }
}
impl TangentTransportStencil {
    fn binary_seal(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"catalan-tangent-transport-seal-v1\0");
        hash.update((self.configuration.len() as u64).to_le_bytes());
        hash.update(self.configuration.as_bytes());
        hash.update((self.frame_identity.len() as u64).to_le_bytes());
        hash.update(self.frame_identity.as_bytes());
        hash.update([self.stencil.level]);
        hash.update((self.stencil.input_ranks.len() as u64).to_le_bytes());
        for &rank in &self.stencil.input_ranks {
            hash.update(rank.to_le_bytes());
        }
        hash.update((self.stencil.output_ranks.len() as u64).to_le_bytes());
        for &rank in &self.stencil.output_ranks {
            hash.update(rank.to_le_bytes());
        }
        hash.update((self.stencil.indices.len() as u64).to_le_bytes());
        for row in &self.stencil.indices {
            for &idx in row {
                hash.update(idx.to_le_bytes());
            }
        }
        hash.update((self.stencil.degrees.len() as u64).to_le_bytes());
        hash.update(&self.stencil.degrees);
        hash.update((self.input_centers.len() as u64).to_le_bytes());
        for p in &self.input_centers {
            for x in p.to_array() {
                hash.update(x.to_bits().to_le_bytes());
            }
        }
        hash.update((self.input_frames.len() as u64).to_le_bytes());
        for basis in &self.input_frames {
            for p in basis {
                for x in p.to_array() {
                    hash.update(x.to_bits().to_le_bytes());
                }
            }
        }
        hash.update((self.rotations.len() as u64).to_le_bytes());
        for slots in &self.rotations {
            for mat in slots {
                for row in mat {
                    for &x in row {
                        hash.update(x.to_bits().to_le_bytes());
                    }
                }
            }
        }
        hash.finalize().into()
    }
    fn document(&self, grid: &NativeGrid) -> Result<Value> {
        if self.configuration != grid.configuration_id() {
            return Err(NativeError::Parameter("transport belongs to another grid"));
        }
        let support = self.stencil.support_document(grid)?;
        let stencil = json!({"schema":"catalan-hex-stencil-v1","layout":"center-plus-native-neighbor-slots-v1",
            "configuration":self.configuration,"level":self.stencil.level,
            "inputRanks":self.stencil.input_ranks.iter().map(u128::to_string).collect::<Vec<_>>(),
            "outputRanks":self.stencil.output_ranks.iter().map(u128::to_string).collect::<Vec<_>>(),
            "indices":self.stencil.indices,"degrees":self.stencil.degrees,"neighborOrder":"native-cyclic-v1","support":support});
        Ok(
            json!({"schema":"catalan-tangent-transport-v1","configuration":self.configuration,
            "framePolicy":FRAME_POLICY,"frameIdentity":self.frame_identity,"stencil":stencil,
            "inputCenters":self.input_centers.iter().map(|p|p.to_array()).collect::<Vec<_>>(),
            "inputFrames":self.input_frames.iter().map(|e|e.map(|v|v.to_array())).collect::<Vec<_>>(),
            "rotations":self.rotations,"transport":"shortest-great-circle-spin-one-v1"}),
        )
    }
    /// Check both native topology provenance and the factory's exact geometry seal.
    pub fn to_document(&self, grid: &NativeGrid) -> Result<Value> {
        if self.binary_seal() != self.seal {
            return Err(NativeError::Parameter(
                "transport geometry changed after factory construction",
            ));
        }
        self.document(grid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transport_rejects_antipodal_and_coincident_edges() {
        let p = Vec3::Z;
        let e = frame(p).unwrap();
        assert!(rotation(p, -p, e, frame(-p).unwrap()).is_err());
        assert!(rotation(p, p, e, e).is_err());
    }
}
