use catalan_dggs::{analytic_base::paper_pentakis_base, hex_a3::{Aperture,HexA3,HexGeometry,HexCell}, hex_metric::HexQuery, Vec3};
use std::time::Instant;
fn next(s: &mut u64) -> u64 { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; *s }
fn main() {
 let start=Instant::now(); let mut seed=0xab3549a34a4567u64; let mut cases=0;
 for k in [0,1,4] {
  let base=paper_pentakis_base(k,16000).unwrap();
  for a in [Aperture::Three,Aperture::Four,Aperture::Seven,Aperture::Thirteen] {
   let g=HexA3::with_aperture(base.clone(),a).unwrap().with_geometry(HexGeometry::Intrinsic).unwrap();
   let max=(0..=30).filter(|&l|g.cell_count(l).is_ok()).max().unwrap();
   for l in [max-1,max] {
    let n=g.cell_count(l).unwrap();
    for i in 0..200 {
     let v=next(&mut seed)%n; let c=HexCell{resolution:l,vertex:v}; let mut q=HexQuery::new(&g,20000);
     let p=q.center(c).unwrap();
     let area=q.area(c).unwrap_or_else(|e|panic!("area k={k} a={a:?} l={l} v={v} e={e}"));
     assert!(area.is_finite() && area>0.0,"area k={k} a={a:?} l={l} v={v} area={area}");
     let found=q.point_to_cell(p,l).unwrap_or_else(|e|panic!("lookup k={k} a={a:?} l={l} v={v} e={e}"));
     assert_eq!(found,c,"center k={k} a={a:?} l={l} v={v}");
     if i<10 {
      let p=Vec3::new((next(&mut seed) as f64).sin(),(next(&mut seed) as f64).cos(),(next(&mut seed) as f64).sin()).normalize();
      let r=q.point_to_cell(p,l).unwrap_or_else(|e|panic!("random k={k} a={a:?} l={l} e={e}"));
      let d=(p-q.center(r).unwrap()).length_squared();
      for z in g.neighbors(r).unwrap() { let nd=(p-q.center(z).unwrap()).length_squared(); assert!(nd+1e-27>=d,"local minimum k={k} a={a:?} l={l}"); }
     }
     cases+=1;
    }
   }
   println!("PASS k={k} a={a:?} max={max} elapsed={:?}",start.elapsed());
  }
 }
 println!("PASS {cases} random upper-domain center/area/lookup cases in {:?}",start.elapsed());
}
