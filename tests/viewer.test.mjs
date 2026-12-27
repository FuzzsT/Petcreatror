import test from 'node:test';
import assert from 'node:assert/strict';
import { inspectGLB, selectClip, readClock } from '../userscript/logic.mjs';
function glb(doc) {
  const bytes = new TextEncoder().encode(JSON.stringify(doc));
  const len = Math.ceil(bytes.length/4)*4;
  const ab=new ArrayBuffer(20+len),v=new DataView(ab),u=new Uint8Array(ab);
  v.setUint32(0,0x46546c67,true);v.setUint32(4,2,true);v.setUint32(8,ab.byteLength,true);v.setUint32(12,len,true);v.setUint32(16,0x4e4f534a,true);
  u.fill(32,20);u.set(bytes,20);return ab;
}
const fixture={asset:{version:'2.0'},meshes:[{primitives:[{attributes:{POSITION:0}}]}]};
test('accepts mesh but does not claim it is rigged',()=>assert.equal(inspectGLB(glb(fixture)).skins,0));
test('rejects external GLB assets and missing geometry',()=>{
  assert.throws(()=>inspectGLB(glb({...fixture,images:[{uri:'https://example.com/a.png'}]})));
  assert.throws(()=>inspectGLB(glb({asset:{version:'2.0'}})));
  assert.throws(()=>inspectGLB(new ArrayBuffer(4)));
});
test('selects only explicit matching motion; no arbitrary clip',()=>{
  const clips=[{name:'Idle'},{name:'Dance_01'},{name:'Walk'}];
  assert.equal(selectClip(clips,'dance'),clips[1]);
  assert.equal(selectClip(clips,'fly'),null);
});
test('clock expires and rejects invalid playback rates',()=>{
  const s={active:true,at:1000,time:10,rate:1.5};
  assert.equal(readClock(s,2000),11.5);
  assert.equal(readClock(s,17000),null);
  assert.equal(readClock({...s,active:false},2000),null);
  assert.equal(readClock({...s,rate:-1},2000),null);
});
