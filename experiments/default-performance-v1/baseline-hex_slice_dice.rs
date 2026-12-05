//! Domain checks and direct slice-and-dice realization of the primal lattice.
use super::*;
use crate::analytic_base::{pentakis_seed, slice_dice_inverse};

impl HexA3 {
    pub(super) fn slice_dice_apices(&self) -> Result<Vec<usize>, HexError> {
        if self.base.vertices().len() != 32 || self.base.faces().len() != 60 {
            return Err(HexError::SliceDiceDomain);
        }
        let mut degree = [0u8; 32];
        for face in self.base.faces() {
            for &v in face {
                degree[v as usize] += 1;
            }
        }
        if degree.iter().filter(|&&d| d == 5).count() != 12
            || degree.iter().filter(|&&d| d == 6).count() != 20
        {
            return Err(HexError::SliceDiceDomain);
        }
        // Gram data ties the asymmetric projection to the original congruent
        // spherical pentakis faces. Topological valence alone is insufficient
        // for cross-face continuity. Rotations and vertex reindexings are valid.
        let reference = pentakis_seed().map_err(|_| HexError::SliceDiceDomain)?;
        let face = reference.faces()[0];
        let apex = face
            .iter()
            .position(|&v| v < 12)
            .ok_or(HexError::SliceDiceDomain)?;
        let [b, a, c] = [0, 1, 2].map(|i| reference.vertices()[face[(apex + i) % 3] as usize]);
        let expected = [b.dot(a), b.dot(c), a.dot(c)];
        let tolerance = 4096.0 * f64::EPSILON;
        self.base
            .faces()
            .iter()
            .map(|face| {
                let apices: Vec<_> = (0..3).filter(|&i| degree[face[i] as usize] == 5).collect();
                if apices.len() != 1 {
                    return Err(HexError::SliceDiceDomain);
                }
                let apex = apices[0];
                let [b, a, c] =
                    [0, 1, 2].map(|i| self.base.vertices()[face[(apex + i) % 3] as usize]);
                let actual = [b.dot(a), b.dot(c), a.dot(c)];
                if actual
                    .iter()
                    .zip(expected)
                    .any(|(&x, y)| (x - y).abs() > tolerance)
                {
                    return Err(HexError::SliceDiceDomain);
                }
                Ok(apex)
            })
            .collect()
    }

    pub(super) fn slice_dice_face_point(
        &self,
        face: u64,
        bary: [f64; 3],
    ) -> Result<Vec3, HexError> {
        let apex = *self
            .slice_apices
            .as_ref()
            .ok_or(HexError::SliceDiceDomain)?
            .get(face as usize)
            .ok_or(HexError::InvalidIndex)?;
        let points = self
            .base
            .face_vertices(face as u32)
            .ok_or(HexError::InvalidIndex)?;
        slice_dice_inverse(
            [0, 1, 2].map(|i| points[(apex + i) % 3]),
            [0, 1, 2].map(|i| bary[(apex + i) % 3]),
        )
        .map_err(|_| HexError::SliceDiceDomain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hex_metric::HexQuery;

    #[test]
    fn slice_dice_shared_edges_and_inherited_corners_agree_at_deep_levels() {
        for aperture in [
            Aperture::Three,
            Aperture::Four,
            Aperture::Seven,
            Aperture::Thirteen,
        ] {
            let grid = HexA3::with_aperture(pentakis_seed().unwrap(), aperture)
                .unwrap()
                .with_geometry(HexGeometry::SliceDice)
                .unwrap();
            for level in 0..=30 {
                let Ok(nf) = grid.face_count(level) else {
                    continue;
                };
                let mut query = HexQuery::new(&grid, 1000);
                for face in [0, 1, nf / 3, nf / 2, nf - 1] {
                    let ids = grid.face_vertices(level, face).unwrap();
                    for (axis, &vertex) in ids.iter().enumerate() {
                        let (other, j) = grid.face_neighbor(level, face, axis).unwrap();
                        let point = grid
                            .intrinsic_face_point(
                                level,
                                face,
                                std::array::from_fn(|i| if i == axis { 0. } else { 0.5 }),
                            )
                            .unwrap();
                        let opposite = grid
                            .intrinsic_face_point(
                                level,
                                other,
                                std::array::from_fn(|i| if i == j { 0. } else { 0.5 }),
                            )
                            .unwrap();
                        assert!(
                            (point - opposite).length() < 2e-13,
                            "{aperture:?} {level} {face} {axis}"
                        );
                        let corner = grid
                            .intrinsic_face_point(
                                level,
                                face,
                                std::array::from_fn(|i| f64::from(i == axis)),
                            )
                            .unwrap();
                        let site = query
                            .center(HexCell {
                                resolution: level,
                                vertex,
                            })
                            .unwrap();
                        assert!(
                            (site - corner).length() < 2e-13,
                            "inherited corner {aperture:?} {level} {face} {axis}"
                        );
                    }
                }
            }
        }
    }
}
