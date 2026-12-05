use catalan_dggs::{geographic::{Crs,Surface},hex_a3::{Aperture,HexGeometry}, native::{NativeGrid,Family,DataDimension,Limits},polyhedra::icosahedron};
use serde_json::{json,Value};
use std::collections::BTreeMap;
fn main(){
 let mut checked=0;
 let mut families=vec![Family::Triangle,Family::Hexagon,Family::Hexagon4,Family::Hexagon7,Family::Hexagon13];
 for a in [Aperture::Three,Aperture::Four,Aperture::Seven,Aperture::Thirteen]{for s in [2,3,5,8,15,30]{families.push(Family::HexPower{aperture:a,steps:s});}}
 for f in families {let Ok(g)=NativeGrid::icosahedral(f) else {continue}; let l=g.max_level(); let count=g.count_zones(l).unwrap();
  for r in [0,1,count/7,count/3,count/2,count-2,count-1]{let z=g.zone_at_rank(l,r).unwrap();let id=g.numeric_id(z).unwrap();assert_eq!(z,g.zone_from_numeric_id(id).unwrap());
    for rel in g.neighbor_relations(z).unwrap(){let back=g.neighbor_relations(rel.zone).unwrap()[rel.reverse_slot];assert_eq!(back.zone,z);assert_eq!(back.reverse_slot,rel.slot);}checked+=1;}
  if l>0{let start:(u128)=(0..l).map(|k|g.count_zones(k).unwrap()).sum();assert_eq!(g.zone_from_numeric_id(start).unwrap().level(),l);assert_eq!(g.zone_from_numeric_id(start-1).unwrap().level(),l-1);}
  println!("topology PASS {f:?} level {l}");
 }
 println!("ordinal+topology {checked} samples");
 let mut extents=0;
 for f in [Family::Triangle,Family::Hexagon,Family::Hexagon4,Family::Hexagon7,Family::Hexagon13]{
 for geometry in [HexGeometry::Interpolating,HexGeometry::Intrinsic]{
  if f==Family::Triangle && geometry==HexGeometry::Intrinsic {continue;}
  let mut g=NativeGrid::icosahedral(f).unwrap(); if f!=Family::Triangle{g=g.with_hex_geometry(geometry).unwrap();}
  for l in 0..=2 {let n=g.count_zones(l).unwrap();let step=std::cmp::max(1,n/80);let mut r=0;
   while r<n{let z=g.zone_at_rank(l,r).unwrap(); match g.extent(z){Ok(e)=> {for p in g.refined_vertices_crs(z,Crs::Epsg4326,48).unwrap(){assert!(e.contains(p),"extent miss {f:?} {geometry:?} l={l} rank={r} {e:?} {p:?}");}let a=g.extent_crs(z,Crs::Crs84).unwrap();assert_eq!(a.lower,[e.west,e.south]);extents+=1;},Err(e)=>panic!("extent error {f:?} {geometry:?} l={l} rank={r} {e:?}")}r+=step;
   }
  }
  println!("extent PASS {f:?} {geometry:?}");
 }}
 println!("extent {extents} samples");
 let g=NativeGrid::icosahedral(Family::Triangle).unwrap();let p=g.zone_at_rank(0,0).unwrap();
 let dims=[DataDimension{name:"z".into(),coordinates:vec![json!(0),json!(1)]}];
 let doc=g.encode_dggs_json_tensor(p,0,&dims,&BTreeMap::from([("x".into(),vec![json!(1),json!(2)])])).unwrap();
 let sel=BTreeMap::from([("z".into(),1)]);
 for (label,grid) in [("zero resolution",json!({"cellsCount":2,"firstCoordinate":0,"resolution":0})),("mixed regular",json!({"cellsCount":2,"firstCoordinate":0,"resolution":"banana"})),("string resolution",json!({"cellsCount":2,"firstCoordinate":"2026-01-01","resolution":"P1D"}))]{let mut d=doc.clone();d["dimensions"][0]["grid"]=grid;println!("{label} -> {:?}",g.decode_dggs_json_slice(&d,None,&sel,1,true).map(|_|()));}
 let h=NativeGrid::new(icosahedron(),Family::Hexagon,Surface::Wgs84Authalic,Limits{max_zones:100,max_visits:100,max_sites:1}).unwrap();let hp=h.zone_at_rank(0,0).unwrap();
 let bad=BTreeMap::from([("x".into(),vec![json!({"nested":1})])]);println!("invalid hex encoder with unavailable geometry: {:?}",h.encode_dggs_json_tensor(hp,1,&dims,&bad));
 let _v:Value=json!(null);
}
