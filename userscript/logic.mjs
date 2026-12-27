// Pure contracts shared by the bundled viewer and node:test.
export const MAX_GLB = 128 * 1024 * 1024;
export function inspectGLB(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 20 || buffer.byteLength > MAX_GLB) throw new Error('Invalid GLB size');
  const v = new DataView(buffer);
  if (v.getUint32(0,true)!==0x46546c67 || v.getUint32(4,true)!==2 || v.getUint32(8,true)!==buffer.byteLength) throw new Error('Expected GLB 2.0');
  const length=v.getUint32(12,true);
  if (v.getUint32(16,true)!==0x4e4f534a || length>Math.min(buffer.byteLength-20,32*1024*1024) || length%4!==0) throw new Error('Invalid GLB JSON chunk');
  const doc=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(new Uint8Array(buffer,20,length)));
  if (!doc.meshes?.some(m=>m.primitives?.some(p=>Number.isInteger(p.attributes?.POSITION)))) throw new Error('No 3D geometry');
  for(const entry of [...(doc.buffers||[]),...(doc.images||[])]) {
    if(entry.uri!=null && (typeof entry.uri!=='string' || !/^data:(?:application\/(?:octet-stream|gltf-buffer)|image\/(?:png|jpeg|webp));base64,/i.test(entry.uri))) throw new Error('External or unsupported resource URI');
  }
  for(const extension of doc.extensionsRequired||[]) {
    if(['KHR_draco_mesh_compression','EXT_meshopt_compression','KHR_texture_basisu'].includes(extension)) throw new Error('Compressed GLB requires an unsupported decoder; export uncompressed GLB');
  }
  return {meshes:doc.meshes.length,skins:doc.skins?.length||0,animations:(doc.animations||[]).map(a=>a.name||'unnamed')};
}
export function selectClip(clips,motion) {
  const key=String(motion).toLowerCase();
  return clips.find(c=>String(c.name||'').toLowerCase()===key) ||
    clips.find(c=>String(c.name||'').toLowerCase().split(/[^a-z0-9]+/).includes(key)) || null;
}
export function readClock(state,now=Date.now()) {
  if(!state || state.active!==true || !Number.isFinite(state.at) || !Number.isFinite(state.time) || state.time<0 || !Number.isFinite(state.rate) || state.rate<=0 || state.rate>16 || !Number.isFinite(now) || now<state.at || now-state.at>15000) return null;
  return state.time+(now-state.at)/1000*state.rate;
}
