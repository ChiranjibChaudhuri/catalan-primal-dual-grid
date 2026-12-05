use catalan_dggs::{geographic::Surface, native::{Family, Limits, NativeGrid}};
use std::cell::RefCell;

thread_local! { static GRID: RefCell<Option<NativeGrid>> = const { RefCell::new(None) }; }

#[unsafe(no_mangle)]
pub extern "C" fn init(k: u32) {
    GRID.with(|g| *g.borrow_mut() = Some(NativeGrid::paper_with_family(Family::Hexagon, k as u8, Surface::Wgs84Authalic, Limits::default(), 60 << (2*k)).unwrap()));
}

#[unsafe(no_mangle)]
pub extern "C" fn init_snapshot(index: u32) {
    let document = match index {
        0 => include_str!("configuration-triangle-k0.json"),
        1 => include_str!("configuration-hexagon-k2.json"),
        2 => include_str!("configuration-intrinsic-k0.json"),
        _ => panic!("unknown fixture"),
    };
    let snapshot = serde_json::from_str(document).unwrap();
    GRID.with(|g| *g.borrow_mut() = Some(NativeGrid::from_configuration_snapshot(&snapshot, Limits::default(), 960).unwrap()));
}

#[unsafe(no_mangle)]
pub extern "C" fn vertex_count() -> u32 { GRID.with(|g| g.borrow().as_ref().unwrap().mesh().vertices().len() as u32) }
#[unsafe(no_mangle)]
pub extern "C" fn face_count() -> u32 { GRID.with(|g| g.borrow().as_ref().unwrap().mesh().faces().len() as u32) }
#[unsafe(no_mangle)]
pub extern "C" fn vertex_bits(v:u32, axis:u32) -> u64 { GRID.with(|g| g.borrow().as_ref().unwrap().mesh().vertices()[v as usize].to_array()[axis as usize].to_bits()) }
#[unsafe(no_mangle)]
pub extern "C" fn face(v:u32, axis:u32) -> u32 { GRID.with(|g| g.borrow().as_ref().unwrap().mesh().faces()[v as usize][axis as usize]) }
#[unsafe(no_mangle)]
pub extern "C" fn id_byte(v:u32) -> u32 { GRID.with(|g| g.borrow().as_ref().unwrap().configuration_id().as_bytes()[v as usize] as u32) }
#[unsafe(no_mangle)]
pub extern "C" fn radius_bits() -> u64 { Surface::Wgs84Authalic.radius().to_bits() }
#[unsafe(no_mangle)]
pub extern "C" fn seed_bits(v:u32, axis:u32) -> u64 { catalan_dggs::hex_a3::HexA3::new(catalan_dggs::polyhedra::icosahedron()).unwrap().materialize(1,32).unwrap().primal_mesh().vertices()[v as usize].to_array()[axis as usize].to_bits() }

pub fn capture() -> serde_json::Value {
    serde_json::json!({
        "radius_bits": format!("{:016x}",radius_bits()),
        "configuration_id":(0..64).map(|i|id_byte(i) as u8 as char).collect::<String>(),
        "vertices_bits":(0..vertex_count()).map(|v|(0..3).map(|axis|format!("{:016x}",vertex_bits(v,axis))).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "faces": (0..face_count()).map(|f| (0..3).map(|axis|face(f,axis)).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "seed_bits":(0..32).map(|v|(0..3).map(|axis|format!("{:016x}",seed_bits(v,axis))).collect::<Vec<_>>()).collect::<Vec<_>>()
    })
}
