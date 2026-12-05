use catalan_dggs::{geographic::Surface,native::{NativeGrid,Family,DataDimension,Limits,NativeError},polyhedra::icosahedron};
use serde_json::json;
use std::collections::BTreeMap;
fn main(){
 let g=NativeGrid::icosahedral(Family::Hexagon).unwrap();let p=g.zone_at_rank(0,0).unwrap();let n=g.subzones(p,1).unwrap().len();
 let ds=[DataDimension{name:"t".into(),coordinates:vec![json!(0),json!(1)]}];let values=BTreeMap::from([("a".into(),vec![json!(1);2*n]),("z".into(),vec![json!(2);2*n])]);
 let doc=g.encode_dggs_json_tensor(p,1,&ds,&values).unwrap();let selection=BTreeMap::from([("t".into(),0)]);
 let limited=NativeGrid::new(icosahedron(),Family::Hexagon,Surface::Wgs84Authalic,Limits{max_zones:100,max_visits:1000,max_sites:1}).unwrap();
 assert_eq!(g.configuration_id(),limited.configuration_id());
 let mut bad=doc.clone();bad["values"]["z"][0]["data"][0]=json!({"bad":1});let result=limited.decode_dggs_json_slice(&bad,None,&selection,1,true);println!("late-property nested payload without geometry: {result:?}");assert!(matches!(result,Err(NativeError::Parameter(_))));
 let result=limited.decode_dggs_json_slice(&doc,None,&selection,1,true);println!("control valid payload needs geometry: {result:?}");assert!(matches!(result,Err(NativeError::Hex(_))));
 let budget=NativeGrid::new(icosahedron(),Family::Hexagon,Surface::Wgs84Authalic,Limits{max_zones:10,max_visits:4*n+1,max_sites:1}).unwrap();
 let result=budget.decode_dggs_json_slice(&doc,None,&selection,1,true);println!("aggregate input budget before geometry: {result:?}");assert!(matches!(result,Err(NativeError::ResourceLimit)));
 println!("selected-input pregeometry checks PASS");
}
