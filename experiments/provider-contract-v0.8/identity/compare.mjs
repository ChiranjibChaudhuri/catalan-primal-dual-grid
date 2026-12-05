import fs from 'node:fs';
import assert from 'node:assert/strict';
const [wasmPath,nativePath,outputDir,fixtureDir] = process.argv.slice(2);
const {instance:{exports:e}} = await WebAssembly.instantiate(fs.readFileSync(wasmPath));
const hex=x=>BigInt.asUintN(64,x).toString(16).padStart(16,'0');
function capture() {
 return {radius_bits:hex(e.radius_bits()),configuration_id:Array.from({length:64},(_,i)=>String.fromCharCode(e.id_byte(i))).join(''),vertices_bits:Array.from({length:e.vertex_count()},(_,v)=>[0,1,2].map(a=>hex(e.vertex_bits(v,a)))),faces:Array.from({length:e.face_count()},(_,f)=>[0,1,2].map(a=>e.face(f,a))),seed_bits:Array.from({length:32},(_,v)=>[0,1,2].map(a=>hex(e.seed_bits(v,a))))};
}
const actual={procedural:[0,2].map(k=>{e.init(k);return capture();}),replay:[0,1,2].map(i=>{e.init_snapshot(i);return capture();})};
const native=JSON.parse(fs.readFileSync(nativePath,'utf8').replace(/^\uFEFF/,''));
const procedural=actual.procedural.map((a,n)=> {
 const b=native.procedural[n];const changes=[];
 for(let v=0;v<a.vertices_bits.length;v++)for(let axis=0;axis<3;axis++)if(a.vertices_bits[v][axis]!==b.vertices_bits[v][axis])changes.push({vertex:v,axis,native:b.vertices_bits[v][axis],wasm:a.vertices_bits[v][axis]});
 return {k:[0,2][n],native_id:b.configuration_id,wasm_id:a.configuration_id,equal_seed:JSON.stringify(a.seed_bits)===JSON.stringify(b.seed_bits),equal_radius:a.radius_bits===b.radius_bits,equal_faces:JSON.stringify(a.faces)===JSON.stringify(b.faces),changed_components:changes.length,first_changes:changes.slice(0,12)};
});
const expected=['41bbf5f2884e871dcd7e483282d22c9aba500292706a0aae848d927260c4bb56','9f7396e63e2b12650a6adc01a220bfd6def14a58a664da950081f20df0a1b75b','8ffdaab2d9e0dc1a56e63f39ced906570ea42b60744af448f615f7b2d07cc811'];
const names=['triangle-k0','hexagon-k2','intrinsic-k0'];
const replay=actual.replay.map((a,i)=> {
 const fixture=JSON.parse(fs.readFileSync(`${fixtureDir}/configuration-${names[i]}.json`,'utf8'));
 assert.equal(a.configuration_id,expected[i]);
 assert.equal(native.replay[i].configuration_id,expected[i]);
 assert.deepEqual(a.vertices_bits,fixture.mesh.vertices);
 assert.deepEqual(a.faces,fixture.mesh.faces);
 assert.deepEqual(a,native.replay[i]);
 return {fixture:names[i],configuration_id:a.configuration_id,exact_vertex_bits:true,exact_face_order:true,equal_native_wasm_replay:true};
});
fs.writeFileSync(`${outputDir}/wasm.json`,JSON.stringify(actual,null,2)+'\n');
const summary={comparison:'host Rust versus Rust wasm32-unknown-unknown in Node',procedural,replay};
fs.writeFileSync(`${outputDir}/comparison.json`,JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify(summary,null,2));
