mod common;
use catalan_dggs::{
    bim::BimCell,
    hex_a3::{HexA3, HexCell},
};
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]
    #[test]
    fn rational_ids_contain_their_exact_input(w in 0u8..=30,den in 1u64..=u64::MAX,a_raw in any::<u64>(),b_raw in any::<u64>()) {
        let a=(a_raw as u128%(den as u128+1)) as u64;
        let b=(b_raw as u128%((den-a) as u128+1)) as u64;
        let n=[a,b,den-a-b];
        let cell=BimCell::from_rational(0,w,n,den).unwrap();
        let r=1u128<<w;let v=cell.lattice_vertices().unwrap();
        for i in 0..3 {
            let lo=v.iter().map(|v|v[i]).min().unwrap() as u128;
            let hi=v.iter().map(|v|v[i]).max().unwrap() as u128;
            prop_assert!(n[i] as u128*r>=lo*den as u128);
            prop_assert!(n[i] as u128*r<=hi*den as u128);
        }
        if w>0 {prop_assert!(cell.parent().unwrap().children().unwrap().contains(&cell));}
    }
    #[test]
    fn high_resolution_hex_edge_frames_match_shared_integer_vertices(w in 0u8..=30,raw in any::<u64>(),axis in 0usize..3) {
        let grid=HexA3::new(common::icosahedron()).unwrap();
        let f=raw%grid.face_count(w).unwrap();
        let (g,j)=grid.face_neighbor(w,f,axis).unwrap();
        prop_assert_eq!(grid.face_neighbor(w,g,j).unwrap(),(f,axis));
        let a=grid.face_vertices(w,f).unwrap();let b=grid.face_vertices(w,g).unwrap();
        prop_assert_eq!(a[(axis+1)%3],b[(j+2)%3]);
        prop_assert_eq!(a[(axis+2)%3],b[(j+1)%3]);
    }
    #[test]
    fn high_resolution_hex_shared_hierarchy_is_reciprocal(w in 1u8..=30,raw in any::<u64>()) {
        let grid=HexA3::new(common::icosahedron()).unwrap();
        let cell=HexCell{resolution:w,vertex:raw%grid.cell_count(w).unwrap()};
        for p in grid.parents(cell).unwrap() {prop_assert!(grid.children(p).unwrap().contains(&cell));}
        for n in grid.neighbors(cell).unwrap() {prop_assert!(grid.neighbors(n).unwrap().contains(&cell));}
    }
}
