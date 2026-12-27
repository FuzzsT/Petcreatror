import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { inspectGLB, selectClip, readClock, MAX_GLB } from './logic.mjs';

const KEY='petcreator.music.v2',SYNC='petcreator.music.enabled.v2';
const source=crypto.randomUUID?.()||String(Math.random());
const youtube=['youtube.com','www.youtube.com','m.youtube.com','music.youtube.com'].includes(location.hostname);
let musicEnabled=GM_getValue(SYNC,false)===true, lastPublished=0;
function localMedia() {
  const pip=document.pictureInPictureElement;
  return (pip instanceof HTMLMediaElement?pip:null)||
    document.querySelector('#movie_player video.html5-main-video,ytmusic-player video')||
    [...document.querySelectorAll('video,audio')].find(v=>!v.paused&&!v.ended)||null;
}
function publish(force=false) {
  if(!youtube)return;
  const now=Date.now(),state=GM_getValue(KEY,null),v=localMedia();
  const ad=Boolean(document.querySelector('#movie_player.ad-showing,#movie_player.ad-interrupting,ytmusic-player.ad-showing'));
  const active=musicEnabled&&v&&!ad&&!v.paused&&!v.ended&&!v.seeking&&!v.muted&&v.volume>0&&v.readyState>=2&&Number.isFinite(v.currentTime);
  if(!active) {
    if(state?.source===source&&state.active) GM_setValue(KEY,{source,active:false,at:now});
    return;
  }
  if(state?.source!==source&&readClock(state,now)!==null&&document.pictureInPictureElement!==v)return;
  if(!force&&now-lastPublished<900)return;
  lastPublished=now;
  GM_setValue(KEY,{source,active:true,at:now,time:v.currentTime,rate:v.playbackRate});
}
let remote=GM_getValue(KEY,null);
GM_addValueChangeListener(KEY,(_k,_o,v)=>{remote=v;});
GM_addValueChangeListener(SYNC,(_k,_o,v)=>{musicEnabled=v===true;publish(true);if(ui)ui.sync.checked=musicEnabled;});
if(youtube) {
  setInterval(()=>publish(),1000);
  for(const event of ['play','playing','pause','ended','seeking','seeked','volumechange','ratechange','enterpictureinpicture','leavepictureinpicture','loadedmetadata','emptied','waiting','timeupdate'])
    document.addEventListener(event,e=>{if(e.target instanceof HTMLMediaElement)publish(event!=='timeupdate');},true);
  document.addEventListener('visibilitychange',()=>publish(true));
  addEventListener('pagehide',()=>{const s=GM_getValue(KEY,null);if(s?.source===source)GM_setValue(KEY,{source,active:false,at:Date.now()});});
}
let ui=null;
const el=(tag,text)=>{const e=document.createElement(tag);if(text!=null)e.textContent=text;return e;};
function mount(){
  if(ui)return;
  const host=el('div'); host.id='petcreator-3d-v2';
  // The host contains only the local viewer and controls, never page snapshots.
  host.style.cssText='all:initial!important;position:fixed!important;right:12px!important;bottom:12px!important;z-index:2147483647!important;pointer-events:auto!important;display:block!important;';
  const root=host.attachShadow({mode:'closed'});
  const style=el('style',`
    :host{font:13px system-ui;color:#eee}button,select,input{font:inherit}button{cursor:pointer;background:#2c2936;color:#eee;border:1px solid #6c617e;border-radius:7px;padding:7px}button:disabled{opacity:.5;cursor:default}
    #panel{width:min(310px,calc(100vw - 24px));max-height:calc(100dvh - 60px);overflow:auto;background:#1a1820;border:1px solid #6a6176;border-radius:12px;padding:10px;box-shadow:0 6px 24px #0007}
    .row{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:6px 0}details{margin-top:8px}summary{cursor:pointer}canvas{display:block;width:100%;height:100%;touch-action:none}small{display:block;color:#b9b3c5;margin:6px 0}label{display:flex;gap:5px;align-items:center}
    [hidden]{display:none!important}
  `);
  const toggle=el('button','PetCreator 3D');const panel=el('section');panel.id='panel';
  const heading=el('strong','Amberwing 2.0 · GLB Preview');const status=el('small','Wybierz własny plik GLB. Brak zastępczej postaci.');status.setAttribute('role','status');
  const stage=el('div');stage.style.cssText='width:100%;height:240px;background:transparent;overflow:hidden';stage.hidden=true;
  const input=el('input');input.type='file';input.accept='.glb,model/gltf-binary';
  const modelOptions=el('details');modelOptions.open=true;modelOptions.append(el('summary','Model i animacje'),input);
  const clip=el('select');clip.setAttribute('aria-label','Animacja');clip.disabled=true;
  const autoOption=el('option','Automatycznie: Idle / Dance');autoOption.value='auto';clip.append(autoOption);
  const clear=el('button','Usuń model'),float=el('button','Pływające okno');float.disabled=true;
  const row=el('div');row.className='row';row.append(clip,clear,float);modelOptions.append(row);
  const musicOptions=el('details');musicOptions.append(el('summary','YouTube / synchronizacja'));
  const sync=el('input');sync.type='checkbox';sync.checked=musicEnabled;
  const label=el('label');label.append(sync,document.createTextNode('Synchronizuj zegar YouTube między kartami'));
  musicOptions.append(label,el('small','Udostępniane lokalnie są tylko stan odtwarzania, czas i tempo. Bez audio, tytułu, URL i danych strony.'));
  const modelInfo=el('small','Nie załadowano modelu.');
  panel.append(heading,status,stage,modelOptions,musicOptions,modelInfo);
  panel.hidden=true;root.append(style,toggle,panel);document.documentElement.append(host);
  ui={host,panel,stage,status,input,clip,sync,float,modelInfo};
  let renderer=null,scene=null,camera=null,controls=null,model=null,mixer=null,actions=[],current=null,hasSkin=false,loadId=0,pip=null,frame=null,frameWindow=null,last=0;
  let observer=null;
  function setStatus(s){if(status.textContent!==s)status.textContent=s;}
  function stopFrame(){if(frame!==null&&frameWindow)frameWindow.cancelAnimationFrame(frame);frame=null;last=0;}
  function closePip(){if(pip&&!pip.closed){const w=pip;pip=null;w.close();}stage.style.height='240px';panel.insertBefore(stage,modelOptions);}
  function releaseModel(value){
    const materials=new Set(),geometries=new Set(),textures=new Set(),skeletons=new Set();
    value?.traverse(o=>{if(o.geometry)geometries.add(o.geometry);if(o.skeleton)skeletons.add(o.skeleton);
      for(const m of (Array.isArray(o.material)?o.material:o.material?[o.material]:[])){materials.add(m);for(const v of Object.values(m))if(v?.isTexture)textures.add(v);}
    });
    for(const s of skeletons)s.dispose();for(const t of textures)t.dispose();for(const m of materials)m.dispose();for(const g of geometries)g.dispose();
  }
  function disposeModel(){
    stopFrame();closePip();observer?.disconnect();observer=null;controls?.dispose();mixer?.stopAllAction();if(mixer&&model)mixer.uncacheRoot(model);
    releaseModel(model);renderer?.dispose();renderer?.forceContextLoss();stage.replaceChildren();
    renderer=scene=camera=controls=model=mixer=current=null;actions=[];hasSkin=false;stage.hidden=true;float.disabled=true;clip.disabled=true;clip.replaceChildren(autoOption);modelInfo.textContent='Nie załadowano modelu.';
  }
  function activeWindow(){return pip&&!pip.closed?pip:window;}
  function visible(){return renderer&&model&&(pip&&!pip.closed||(!document.hidden&&!panel.hidden));}
  function resize(){
    if(!renderer||!camera)return;
    const w=Math.max(1,stage.clientWidth),h=Math.max(1,stage.clientHeight);
    renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();
  }
  function schedule(){if(frame!==null||!visible())return;frameWindow=activeWindow();frame=frameWindow.requestAnimationFrame(render);}
  function render(now){
    frame=null;if(!visible()){last=0;return;}
    const dt=last?Math.min(.1,(now-last)/1000):0;last=now;
    const clock=musicEnabled?readClock(remote):null;
    const explicit=clip.value!=='auto'?actions[Number(clip.value)]:null;
    const dance=hasSkin&&clock!==null?selectClip(actions.map(a=>a.getClip()),'dance'):null;
    const idle=hasSkin?selectClip(actions.map(a=>a.getClip()),'idle'):null;
    const wanted=hasSkin?(explicit||actions.find(a=>a.getClip()===(dance||idle))||null):null;
    if(wanted!==current){current?.stop();current=wanted;current?.reset().play();}
    if(current&&dance&&current.getClip()===dance&&clip.value==='auto'){
      current.time=clock%Math.max(.001,dance.duration);mixer.update(0);
    }else if(current)mixer.update(dt);
    controls.update();renderer.render(scene,camera);
    setStatus(!hasSkin?'Geometria 3D • brak szkieletu':clock!==null&&!dance&&clip.value==='auto'?'Muzyka • brak klipu Dance':current?'Animacja: '+current.getClip().name:'Pozycja spoczynkowa');
    schedule();
  }
  async function load(file){
    const id=++loadId;disposeModel();if(!file)return;
    try{
      if(file.size>MAX_GLB)throw new Error('Limit GLB: 128 MB');
      setStatus('Wczytywanie GLB…');
      const data=await file.arrayBuffer();const meta=inspectGLB(data);
      if(id!==loadId)return;
      const manager=new THREE.LoadingManager();
      manager.setURLModifier(url=>{if(/^(blob:|data:)/i.test(url))return url;throw new Error('Zewnętrzne zasoby są zablokowane');});
      const loaded=await new GLTFLoader(manager).parseAsync(data,'');
      if(id!==loadId){releaseModel(loaded.scene);return;}
      model=loaded.scene;
      hasSkin=false;model.traverse(o=>{if(o.isSkinnedMesh&&o.skeleton?.bones?.length)hasSkin=true;});
      scene=new THREE.Scene();scene.add(new THREE.HemisphereLight(0xfff5e8,0x443c5c,2.4));
      const key=new THREE.DirectionalLight(0xffffff,3.0);key.position.set(3,5,4);scene.add(key);
      const fill=new THREE.DirectionalLight(0x9cbcff,1.5);fill.position.set(-3,2,-3);scene.add(fill);
      const box=new THREE.Box3().setFromObject(model);const size=box.getSize(new THREE.Vector3()),center=box.getCenter(new THREE.Vector3());
      const scale=1.8/Math.max(size.x,size.y,size.z);
      if(!Number.isFinite(scale)||scale<=0)throw new Error('Nieprawidłowa geometria');
      const pivot=new THREE.Group();pivot.scale.setScalar(scale);pivot.position.copy(center).multiplyScalar(-scale);pivot.add(model);scene.add(pivot);
      renderer=new THREE.WebGLRenderer({alpha:true,antialias:true,powerPreference:'high-performance'});
      renderer.setPixelRatio(Math.min(2,window.devicePixelRatio||1));renderer.setClearColor(0,0);renderer.outputColorSpace=THREE.SRGBColorSpace;
      camera=new THREE.PerspectiveCamera(42,1,.05,30);camera.position.set(2.4,1.3,3.1);
      stage.hidden=false;stage.append(renderer.domElement);
      controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;controls.target.set(0,0,0);controls.update();
      mixer=new THREE.AnimationMixer(model);
      actions=hasSkin?loaded.animations.filter(a=>a.duration>0).map(a=>mixer.clipAction(a)):[];
      actions.forEach((a,i)=>{const option=el('option',a.getClip().name||'Klip '+(i+1));option.value=String(i);clip.append(option);});
      clip.value='auto';clip.disabled=!actions.length;
      modelInfo.textContent=file.name+' · '+meta.meshes+' meshes · '+(hasSkin?'skinned mesh':'bez riggu')+' · '+actions.length+' klipów';
      float.disabled=!window.documentPictureInPicture;
      observer=new ResizeObserver(resize);observer.observe(stage);resize();schedule();
    }catch(error){if(id===loadId){disposeModel();setStatus('Błąd GLB: '+String(error.message||error).slice(0,180));}}
  }
  input.addEventListener('change',()=>{const file=input.files?.[0];input.value='';if(file)load(file);});
  clear.addEventListener('click',()=>{loadId++;disposeModel();setStatus('Wybierz własny plik GLB.');});
  toggle.addEventListener('click',()=>{panel.hidden=!panel.hidden;if(panel.hidden&&!pip)stopFrame();else{resize();schedule();}});
  sync.addEventListener('change',()=>{musicEnabled=sync.checked;GM_setValue(SYNC,musicEnabled);publish(true);});
  float.addEventListener('click',async()=>{
    if(!renderer||!window.documentPictureInPicture)return;
    try{
      if(pip&&!pip.closed){stopFrame();closePip();resize();schedule();return;}
      const w=await window.documentPictureInPicture.requestWindow({width:320,height:320});
      if(!renderer){w.close();return;}
      stopFrame();pip=w;
      w.document.body.style.cssText='margin:0;background:#17151e;overflow:hidden';
      stage.style.height='100vh';w.document.body.append(stage);
      w.addEventListener('pagehide',()=>{if(pip!==w)return;stopFrame();pip=null;stage.style.height='240px';panel.insertBefore(stage,modelOptions);resize();schedule();},{once:true});
      resize();schedule();
    }catch(e){setStatus('PiP niedostępne: '+String(e.message||e).slice(0,120));}
  });
  document.addEventListener('visibilitychange',()=>{if(!visible())stopFrame();else schedule();});
  addEventListener('pagehide',()=>{loadId++;disposeModel();},{once:true});
  GM_registerMenuCommand('PetCreator: otwórz panel',()=>{panel.hidden=false;resize();schedule();});
}
if(document.documentElement)mount();else document.addEventListener('DOMContentLoaded',mount,{once:true});
