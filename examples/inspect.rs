use catalan_dggs::{Vec3, bim::BimCell, dggs::Mbd, hex_a3::HexA3, polyhedra::icosahedron};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base = icosahedron();
    let mbd = Mbd::new(base.clone())?;
    let p = Vec3::new(1., 2., 3.).normalize();
    let triangle = mbd.point_to_cell(p, 12)?;
    println!(
        "Triangular MBD: {triangle:?}; area={} sr",
        mbd.area(triangle)?
    );
    println!("Triangle neighbors: {:?}", mbd.neighbors(triangle)?);
    let exact = BimCell::from_rational(0, 12, [1, 2, 3], 6)?;
    println!("Exact rational BIM: {exact:?}");
    let hex = HexA3::new(base)?;
    let level = hex.materialize(4, 1000)?;
    let cell = level.point_to_cell(p)?;
    println!(
        "Aperture-3 dual: {} cells; {cell:?}; area={} sr",
        level.cell_count(),
        level.area(cell)?
    );
    println!("Hex neighbors: {:?}", hex.neighbors(cell)?);
    println!("Incident coarse parents: {:?}", hex.parents(cell)?);
    Ok(())
}
