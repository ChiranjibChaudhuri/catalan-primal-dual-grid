//! Domain checks and direct slice-and-dice / SmoothCatalan realization of the primal lattice.
use super::*;
use crate::{
    analytic_base::{SliceDiceFrame, pentakis_seed},
    smooth_map::SmoothCatalanFrame,
};

#[derive(Clone, Debug)]
pub(super) struct SliceDiceFace {
    apex: usize,
    frame: SliceDiceFrame,
}

#[derive(Clone, Debug)]
pub(super) struct SmoothCatalanFace {
    apex: usize,
    frame: SmoothCatalanFrame,
}

impl HexA3 {
    fn pentakis_face_triples(&self) -> Result<Vec<(usize, [Vec3; 3])>, HexError> {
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
                Ok((apex, [b, a, c]))
            })
            .collect()
    }

    pub(super) fn slice_dice_frames(&self) -> Result<Vec<SliceDiceFace>, HexError> {
        self.pentakis_face_triples()?
            .into_iter()
            .map(|(apex, triple)| {
                let frame = SliceDiceFrame::new(triple).map_err(|_| HexError::SliceDiceDomain)?;
                Ok(SliceDiceFace { apex, frame })
            })
            .collect()
    }

    pub(super) fn smooth_catalan_frames(&self) -> Result<Arc<[SmoothCatalanFace]>, HexError> {
        let frames: Vec<SmoothCatalanFace> = self
            .pentakis_face_triples()?
            .into_iter()
            .map(|(apex, triple)| {
                let frame =
                    SmoothCatalanFrame::new(triple).map_err(|_| HexError::SliceDiceDomain)?;
                Ok(SmoothCatalanFace { apex, frame })
            })
            .collect::<Result<_, HexError>>()?;
        Ok(Arc::from(frames))
    }

    pub(super) fn slice_dice_face_point(
        &self,
        face: u64,
        bary: [f64; 3],
    ) -> Result<Vec3, HexError> {
        let SliceDiceFace { apex, frame } = self
            .slice_frames
            .as_ref()
            .ok_or(HexError::SliceDiceDomain)?
            .get(face as usize)
            .ok_or(HexError::InvalidIndex)?;
        frame
            .inverse([0, 1, 2].map(|i| bary[(apex + i) % 3]))
            .map_err(|_| HexError::SliceDiceDomain)
    }

    pub(super) fn slice_dice_face_bary(
        &self,
        face: u64,
        point: Vec3,
    ) -> Result<[f64; 3], HexError> {
        let SliceDiceFace { apex, frame } = self
            .slice_frames
            .as_ref()
            .ok_or(HexError::SliceDiceDomain)?
            .get(face as usize)
            .ok_or(HexError::InvalidIndex)?;
        let fb = frame
            .forward(point)
            .map_err(|_| HexError::SliceDiceDomain)?;
        let mut out = [0.0; 3];
        for i in 0..3 {
            out[(apex + i) % 3] = fb[i];
        }
        Ok(out)
    }

    pub(super) fn smooth_catalan_face_point(
        &self,
        face: u64,
        bary: [f64; 3],
    ) -> Result<Vec3, HexError> {
        let SmoothCatalanFace { apex, frame } = self
            .smooth_frames
            .as_ref()
            .ok_or(HexError::SliceDiceDomain)?
            .get(face as usize)
            .ok_or(HexError::InvalidIndex)?;
        frame
            .inverse([0, 1, 2].map(|i| bary[(apex + i) % 3]))
            .map_err(|_| HexError::SliceDiceDomain)
    }

    pub(super) fn smooth_catalan_face_bary(
        &self,
        face: u64,
        point: Vec3,
    ) -> Result<[f64; 3], HexError> {
        let SmoothCatalanFace { apex, frame } = self
            .smooth_frames
            .as_ref()
            .ok_or(HexError::SliceDiceDomain)?
            .get(face as usize)
            .ok_or(HexError::InvalidIndex)?;
        let fb = frame
            .forward(point)
            .map_err(|_| HexError::SliceDiceDomain)?;
        let mut out = [0.0; 3];
        for i in 0..3 {
            out[(apex + i) % 3] = fb[i];
        }
        Ok(out)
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

    #[test]
    fn smooth_catalan_shared_edges_corners_and_warm_start_agree_across_apertures() {
        for aperture in [
            Aperture::Three,
            Aperture::Four,
            Aperture::Seven,
            Aperture::Thirteen,
        ] {
            let grid = HexA3::with_aperture(pentakis_seed().unwrap(), aperture)
                .unwrap()
                .with_geometry(HexGeometry::SmoothCatalan)
                .unwrap();
            let materialized = grid.materialize(2, 6000).unwrap();
            let mut q = HexQuery::new(&grid, 6000);
            for vertex in 0..materialized.cell_count() {
                let cell = HexCell {
                    resolution: 2,
                    vertex,
                };
                let center = q.center(cell).unwrap();
                assert!((center - materialized.center(cell).unwrap()).length() < 1e-14);
                assert_eq!(q.point_to_cell(center, 2).unwrap(), cell);
            }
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
                            "smooth edge {aperture:?} {level} {face} {axis}"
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
                            "smooth corner {aperture:?} {level} {face} {axis}"
                        );
                    }
                }
            }
        }
        assert!(
            HexA3::new(crate::polyhedra::icosahedron())
                .unwrap()
                .with_geometry(HexGeometry::SmoothCatalan)
                .is_err()
        );
    }
}
