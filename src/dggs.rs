//! Triangular MBD facade. Geometry is evaluated in f64 on the unit sphere.
use crate::{
    Vec3,
    bim::{BimCell, BimError},
    lookup::{FaceLocator, LookupError},
    mesh::{TriMesh, signed_triangle_area},
    projection::{self, ProjectionError},
    topology,
};
#[derive(Debug, thiserror::Error)]
pub enum DggsError {
    #[error(transparent)]
    Index(#[from] BimError),
    #[error(transparent)]
    Lookup(#[from] LookupError),
    #[error(transparent)]
    Projection(#[from] ProjectionError),
}
#[derive(Clone, Debug)]
pub struct Mbd {
    locator: FaceLocator,
}
impl Mbd {
    pub fn with_intersection_lookup(
        mesh: TriMesh,
        rows: usize,
        cols: usize,
    ) -> Result<Self, DggsError> {
        Ok(Self {
            locator: FaceLocator::new_intersections(mesh, rows, cols)?,
        })
    }
    pub fn new(mesh: TriMesh) -> Result<Self, DggsError> {
        let rows = ((mesh.faces().len() as f64).sqrt() * 2.0)
            .ceil()
            .clamp(4.0, 1414.0) as usize;
        Ok(Self {
            locator: FaceLocator::new(mesh, rows, 2 * rows)?,
        })
    }
    pub fn mesh(&self) -> &TriMesh {
        self.locator.mesh()
    }
    pub fn locator(&self) -> &FaceLocator {
        &self.locator
    }
    pub fn point_to_cell(&self, p: Vec3, resolution: u8) -> Result<BimCell, DggsError> {
        if resolution > 30 {
            return Err(BimError::ResolutionTooHigh(resolution).into());
        }
        let face = self.locator.locate(p)?.face;
        let planar = projection::project_to_face(self.mesh(), face, p)?;
        let bary = projection::barycentric(self.mesh(), face, planar)?.map(|x| x.clamp(0.0, 1.0));
        let sum = bary.iter().sum::<f64>();
        Ok(BimCell::from_barycentric(
            face,
            resolution,
            bary.map(|x| x / sum),
        )?)
    }
    pub fn vertices(&self, cell: BimCell) -> Result<[Vec3; 3], DggsError> {
        let base = self
            .mesh()
            .face_vertices(cell.face)
            .ok_or(BimError::InvalidIndex)?;
        Ok(cell.spherical_vertices(base)?)
    }
    pub fn center(&self, cell: BimCell) -> Result<Vec3, DggsError> {
        let base = self
            .mesh()
            .face_vertices(cell.face)
            .ok_or(BimError::InvalidIndex)?;
        let verts = cell.planar_vertices()?;
        let bary: [f64; 3] = std::array::from_fn(|i| verts.iter().map(|v| v[i]).sum::<f64>() / 3.0);
        Ok((base[0] * bary[0] + base[1] * bary[1] + base[2] * bary[2]).normalize())
    }
    pub fn area(&self, cell: BimCell) -> Result<f64, DggsError> {
        Ok(signed_triangle_area(self.vertices(cell)?))
    }
    pub fn neighbors(&self, cell: BimCell) -> Result<[BimCell; 3], DggsError> {
        Ok(topology::neighbors(self.mesh(), cell)?)
    }
}
