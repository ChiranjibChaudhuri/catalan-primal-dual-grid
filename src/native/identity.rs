use super::*;
use sha2::{Digest, Sha256};

pub(super) fn metric_fingerprint(legacy: String, geometry: HexGeometry) -> String {
    let tag = match geometry {
        HexGeometry::Interpolating => return legacy,
        HexGeometry::Intrinsic => b"catalan-dggs/intrinsic-equilateral-gnomonic/1".as_slice(),
        HexGeometry::SliceDice => b"catalan-dggs/slice-dice-primal/1".as_slice(),
        HexGeometry::SmoothCatalan => b"catalan-dggs/smooth-catalan-v1".as_slice(),
        #[cfg(feature = "experimental-pentagon-calibration")]
        HexGeometry::BalancedPentagons => {
            b"catalan-dggs/rejected-pentagon-calibration/1".as_slice()
        }
    };
    let mut hash = Sha256::new();
    hash.update(tag);
    hash.update(legacy.as_bytes());
    format!("{:x}", hash.finalize())
}

pub(super) fn fingerprint(mesh: &TriMesh, family: Family, surface: Surface) -> String {
    let mut hash = Sha256::new();
    // Historical v1 domain separator: keep stable across package/folder renames.
    hash.update(b"samavati-mbd/native-id/1/centroid-a3/1");
    hash.update([match family {
        Family::Triangle => 0,
        Family::Hexagon => 1,
        Family::Hexagon4 => 2,
        Family::Hexagon7 => 3,
        Family::Hexagon13 => 5,
        Family::HexPower { .. } => 4,
    }]);
    if let Family::HexPower { aperture, steps } = family {
        hash.update([aperture.ratio() as u8, steps]);
    }
    hash.update([match surface {
        Surface::Sphere { .. } => 0,
        Surface::Wgs84Authalic => 1,
    }]);
    hash.update(surface.radius().to_bits().to_le_bytes());
    hash.update((mesh.vertices().len() as u64).to_le_bytes());
    hash.update((mesh.faces().len() as u64).to_le_bytes());
    for p in mesh.vertices() {
        for x in p.to_array() {
            hash.update(x.to_bits().to_le_bytes())
        }
    }
    for f in mesh.faces() {
        for x in f {
            hash.update(x.to_le_bytes())
        }
    }
    format!("{:x}", hash.finalize())
}
fn offset(n: u128, u: u128) -> u128 {
    u * n - u * (u.saturating_sub(1)) / 2
}
fn unrank_row(n: u128, index: u128) -> (u128, u128) {
    let (mut lo, mut hi) = (0, n);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if offset(n, mid) <= index {
            lo = mid
        } else {
            hi = mid
        }
    }
    (lo, index - offset(n, lo))
}
impl NativeGrid {
    pub fn zone_at_rank(&self, level: u8, rank: u128) -> Result<Zone> {
        if rank >= self.count_zones(level)? {
            return Err(NativeError::InvalidZone);
        }
        Ok(match self.family() {
            Family::Hexagon
            | Family::Hexagon4
            | Family::Hexagon7
            | Family::Hexagon13
            | Family::HexPower { .. } => Zone::Hexagon(HexCell {
                resolution: level,
                vertex: rank as u64,
            }),
            Family::Triangle => {
                let r = 1u128 << level;
                let face = (rank / (r * r)) as u32;
                let local = rank % (r * r);
                let aligned = r * (r + 1) / 2;
                let (n, index) = if local < aligned {
                    (r, local)
                } else {
                    (r - 1, local - aligned)
                };
                let (u, v) = unrank_row(n, index);
                let t = n - 1 - u - v;
                Zone::Triangle(BimCell {
                    face,
                    resolution: level,
                    a: (r - 1 - u) as u32,
                    b: (r - 1 - v) as u32,
                    c: (r - 1 - t) as u32,
                })
            }
        })
    }
    pub fn zone_rank(&self, zone: Zone) -> Result<u128> {
        self.validate(zone)?;
        Ok(match zone {
            Zone::Hexagon(c) => c.vertex as u128,
            Zone::Triangle(c) => {
                let r = 1u128 << c.resolution;
                let (u, v) = (r - 1 - c.a as u128, r - 1 - c.b as u128);
                let (n, base) = if c.same_orientation() {
                    (r, 0)
                } else {
                    (r - 1, r * (r + 1) / 2)
                };
                c.face as u128 * r * r + base + offset(n, u) + v
            }
        })
    }
    pub fn text_id(&self, zone: Zone) -> Result<String> {
        Ok(format!(
            "mbd1.{}.{}.{}.{}",
            self.identity,
            match self.family() {
                Family::Triangle => "t",
                Family::Hexagon => "h",
                Family::Hexagon4 => "h4",
                Family::Hexagon7 => "h7",
                Family::Hexagon13 => "h13",
                Family::HexPower { .. } => "hp",
            },
            zone.level(),
            self.zone_rank(zone)?
        ))
    }
    pub fn parse_id(&self, text: &str) -> Result<Zone> {
        let parts: Vec<_> = text.split('.').collect();
        if parts.len() != 5
            || parts[0] != "mbd1"
            || parts[1] != self.identity
            || parts[2]
                != match self.family() {
                    Family::Triangle => "t",
                    Family::Hexagon => "h",
                    Family::Hexagon4 => "h4",
                    Family::Hexagon7 => "h7",
                    Family::Hexagon13 => "h13",
                    Family::HexPower { .. } => "hp",
                }
        {
            return Err(NativeError::InvalidId);
        }
        let level = parts[3].parse().map_err(|_| NativeError::InvalidId)?;
        let rank = parts[4].parse().map_err(|_| NativeError::InvalidId)?;
        let zone = self
            .zone_at_rank(level, rank)
            .map_err(|_| NativeError::InvalidId)?;
        if self.text_id(zone)? != text {
            return Err(NativeError::InvalidId);
        }
        Ok(zone)
    }
}
