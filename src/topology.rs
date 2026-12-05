//! Exact three-neighbor BIM arithmetic, including arbitrary face-frame permutations.
use crate::{
    bim::{BimCell, BimError},
    mesh::TriMesh,
};

pub fn neighbors(mesh: &TriMesh, cell: BimCell) -> Result<[BimCell; 3], BimError> {
    if !cell.is_valid() || cell.face as usize >= mesh.faces().len() {
        return Err(BimError::InvalidIndex);
    }
    let coords = [cell.a, cell.b, cell.c];
    let r = 1u32 << cell.resolution;
    Ok(std::array::from_fn(|axis| {
        let mut ix = coords;
        let face = if !cell.same_orientation() {
            ix[axis] -= 1;
            cell.face
        } else if ix[axis] < r - 1 {
            ix[axis] += 1;
            cell.face
        } else {
            let target = mesh.neighbors()[cell.face as usize][axis].unwrap();
            let src = mesh.faces()[cell.face as usize];
            let dst = mesh.faces()[target as usize];
            ix = dst.map(|v| {
                src.iter()
                    .position(|&u| u == v)
                    .map_or(r - 1, |i| coords[i])
            });
            target
        };
        BimCell {
            face,
            resolution: cell.resolution,
            a: ix[0],
            b: ix[1],
            c: ix[2],
        }
    }))
}
