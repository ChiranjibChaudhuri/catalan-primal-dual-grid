use catalan_dggs::{Vec3,spherical::SphericalPolygon,native::{NativeGrid,Family,Limits},geographic::Surface,polyhedra::icosahedron,hex_a3::{Aperture,HexGeometry}};
fn main(){
 let mut accepted=0;let mut rejected=0;
 for t in [0.01_f64,0.1,0.2,0.3,0.311,0.6]{for h in [1e-9,1e-12,1e-15,1e-18]{let a=-0.8*t;let p=SphericalPolygon::new(vec![Vec3::new(t.cos(),-t.sin(),0.),Vec3::new(t.cos(),t.sin(),0.),Vec3::new(a.cos(),a.sin(),h)]).unwrap();match p.first_moment(){Ok(m)=>{assert!(p.contains(p.area_centroid().unwrap()));println!("slender accepted t={t} h={h:e} ratio={:e} m={m:?}",p.area()/p.perimeter()/p.perimeter());accepted+=1},Err(_)=>rejected+=1}}}
 println!("slender accepted={accepted} rejected={rejected}");
 for h in [1e-4,1e-9,1e-30,1e-90,1e-150,1e-160]{let p=SphericalPolygon::new(vec![Vec3::X,Vec3::new(1.,h,0.),Vec3::new(1.,0.,h)]).unwrap();assert!(p.area_centroid().is_ok(),"axis h={h:e}");}
 let mut passed=0;let mut geometry_errors=0;let mut metric_failures=0;
 let families=[Family::Triangle,Family::Hexagon,Family::Hexagon4,Family::Hexagon7,Family::Hexagon13,Family::HexPower{aperture:Aperture::Three,steps:2},Family::HexPower{aperture:Aperture::Seven,steps:2},Family::HexPower{aperture:Aperture::Thirteen,steps:2}];
 for family in families{for geometry in [HexGeometry::Interpolating,HexGeometry::Intrinsic]{
 let mut g=NativeGrid::new(icosahedron(),family,Surface::Sphere{radius:1.},Limits::default()).unwrap();if family!=Family::Triangle{g=g.with_hex_geometry(geometry).unwrap();}
 for level in [0,1,5,g.max_level()]{let count=g.count_zones(level).unwrap();let mut shape_min=1e300_f64;
 for k in 0..50_u128{let rank=if k==0{0}else if k==1{count-1}else{(k*0x9e3779b97f4a7c15_u128+k*k*7927)%count};let z=g.zone_at_rank(level,rank).unwrap();match g.polygon(z){Err(_)=>geometry_errors+=1,Ok(p)=>{shape_min=shape_min.min(p.area()/p.perimeter()/p.perimeter());match g.cell_metrics(z){Ok(m)=>{assert!(p.contains(m.area_centroid));passed+=1},Err(e)=>{println!("UNEXPECTED_METRIC_ERR {family:?} {geometry:?} level={level} rank={rank} ratio={:e} error={e}",p.area()/p.perimeter()/p.perimeter());metric_failures+=1}}}}
 }println!("regular {family:?} {geometry:?} level={level} shape_min={shape_min}");}
 }}println!("passed={passed} existing_geometry_errors={geometry_errors} metric_failures={metric_failures}");assert_eq!(metric_failures,0);
}
