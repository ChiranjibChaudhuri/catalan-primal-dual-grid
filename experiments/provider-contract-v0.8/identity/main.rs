use native_portability_probe::{capture,init,init_snapshot};
fn main() {
    let procedural:Vec<_>=[0,2].into_iter().map(|k| {init(k);capture()}).collect();
    let replay:Vec<_>=(0..3).map(|index| {init_snapshot(index);capture()}).collect();
    println!("{}",serde_json::to_string_pretty(&serde_json::json!({"procedural":procedural,"replay":replay})).unwrap());
}
