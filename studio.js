'use strict';
(async()=>{
  const $=id=>document.getElementById(id), all=sel=>[...document.querySelectorAll(sel)];
  const pressed=(el,y)=>el.setAttribute('aria-pressed',String(y));
  const setIcon=(id,key,label)=>{const b=$(id);b.innerHTML=icon(key);b.setAttribute('aria-label',label);b.title=label};
  const notice=message=>{$('warning').textContent=message;$('warning').hidden=!message};
  const songs={
    E08:{src:'198',bpm:152,at:8.8,items:{C2:'Sharp accents',C1:'Relaxed hip-hop',B:'Music only',A:'Recorded routine'}},
    E10:{src:'132',bpm:136,at:2.4,items:{C1:'Hip-hop',C2:'Popping',B:'Music only'}},
    E01:{src:'098',bpm:101,at:3.8,items:{arm_open:'Open arms',leg_lift:'Knee lift',torso_turn:'Torso turn',no_leg:'Arms only',B:'Music only'}}
  };
  const audio=$('music'), range=$('timeRange'), source=$('debugSegmentsToggle');
  let track='',motion,position=0,speed=1,run=0,version=0,draw=()=>{};
  const wave=$('wave'),ctx=wave.getContext('2d');
  function timeline(){
    const w=wave.clientWidth,h=wave.clientHeight,dpr=Math.min(2,devicePixelRatio||1);
    if(!w||!h||!motion)return;
    if(wave.width!==Math.round(w*dpr)||wave.height!==Math.round(h*dpr)){
      wave.width=Math.round(w*dpr);wave.height=Math.round(h*dpr);
    }
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
    const x=position*w/20,values=STUDIO_WAVES[track],n=Math.max(15,Math.min(values.length,Math.floor(w/3.5)));
    for(let i=0;i<n;i++){
      const j=Math.floor(i*values.length/n),a=Math.max(3,(h-2)*values[j]/100);
      ctx.fillStyle=i*w/n<x?'#c3b5ff':'#56546b';ctx.fillRect(i*w/n,(h-a)/2,w/n*.6,a);
    }
    $('source').hidden=$('legend').hidden=!source.checked;
    if(source.checked){
      const fixed=motion.id==='E08_A', mask=motion.known_mask;
      const origin=fixed?'Recorded':mask[Math.min(599,Math.floor(position*30))]?'Retrieved':'Generated';
      if($('source').dataset.origin!==origin){
        $('source').dataset.origin=origin;$('source').textContent=origin;
        $('legend').classList.toggle('recording',fixed);
        $('legend').innerHTML=fixed?'<i></i>Recorded':'<i></i>Retrieved<i></i>Generated';
      }
      for(let i=0;i<mask.length;i++){
        ctx.fillStyle=fixed?'#ffb58f':mask[i]?'#87e4cc':'#bca9ff';
        ctx.fillRect(i*w/mask.length,h-5,w/mask.length+1,5);
      }
    }
    ctx.fillStyle='white';ctx.fillRect(Math.min(w-2,Math.max(0,x-1)),0,2,h);
  }
  function paint(t,reset=false){
    position=Math.min(20,Math.max(0,t));range.value=position;
    $('time').textContent=position.toFixed(1)+'s';timeline();draw(position,reset);
  }
  function seek(t){
    const n=Math.max(0,Math.min(19.999,t));audio.currentTime=n;paint(n,true);
  }
  function chooseMotion(key){
    const prefix=track+'_';
    motion=STUDIO_MOTIONS[prefix+key];
    $('heading').textContent=songs[track].items[key];
    $('meta').innerHTML='<b>'+track+'</b><span>·</span>FineDance '+songs[track].src+'<span>·</span>'+songs[track].bpm+' BPM<span>·</span>20 sec';
    $('prompt').hidden=key==='A';
    $('instruction').textContent=key==='A'?'':key==='B'?'The music sets the timing. The agent chooses the moves.':'“'+motion.instruction+'”';
    $('prompt').firstElementChild.innerHTML=icon(key==='B'?'soundwave':'spark',18);
    all('[data-motion]').forEach(b=>pressed(b,b.dataset.motion===key));
    paint(position,true);
  }
  const play=()=>{const v=version;audio.play().catch(e=>{if(v===version&&e.name!=='AbortError')notice('Audio unavailable. Check that the audio folder is beside the motion files.')})};
  function chooseSong(id){
    if(track===id)return;
    const resume=!audio.paused;
    audio.pause();version++;track=id;
    all('[data-group]').forEach(b=>pressed(b,b.dataset.group===id));
    const entries=Object.entries(songs[id].items);
    $('choices').innerHTML=entries.map(([k,name])=>'<button data-motion="'+k+'">'+name+icon('soundwave',16)+'</button>').join('');
    $('variants').textContent=entries.length+' versions';
    all('[data-motion]').forEach(b=>b.onclick=()=>chooseMotion(b.dataset.motion));
    position=songs[id].at;chooseMotion(entries[0][0]);
    audio.src='studio-data/audio/'+motion.audio;
    audio.onloadedmetadata=()=>{if(track===id){audio.currentTime=position;audio.playbackRate=speed;if(resume)play()}};
    audio.load();
  }
  function loop(){
    if(audio.paused)return;
    paint(audio.currentTime);run=requestAnimationFrame(loop);
  }
  audio.onplay=()=>{setIcon('play','pause','Pause (Space)');cancelAnimationFrame(run);run=requestAnimationFrame(loop)};
  audio.onpause=()=>{setIcon('play','play','Play (Space)');cancelAnimationFrame(run)};
  $('play').onclick=()=>audio.paused?play():audio.pause();
  $('rewind').onclick=()=>{seek(0);play()};
  $('mute').onclick=()=>{audio.muted=!audio.muted;setIcon('mute',audio.muted?'muted':'sound',audio.muted?'Unmute':'Mute')};
  $('speed').onclick=()=>{speed=({1:.75,.75:.5,.5:1.25,1.25:1.5,1.5:1})[speed];audio.playbackRate=speed;$('speed').textContent=speed+'×'};
  range.oninput=()=>seek(Number(range.value));source.onchange=timeline;
  $('help').onclick=()=>{$('panel').showModal();audio.pause()};$('close').onclick=()=>$('panel').close();
  $('panel').onclick=e=>{if(e.target===$('panel'))$('panel').close()};
  const player=$('player');
  function expanded(){
    const yes=!!document.fullscreenElement||player.classList.contains('big');
    const slot=yes?$('viewport'):$('avatarSlot');
    if($('avatarOptions').parentNode!==slot)slot.append($('avatarOptions'));
    setIcon('expand',yes?'shrink':'expand',yes?'Exit full screen':'Full screen');
  }
  $('expand').onclick=async()=>{
    if(document.fullscreenElement)await document.exitFullscreen();
    else if(player.classList.contains('big'))player.classList.remove('big');
    else try{await player.requestFullscreen()}catch{player.classList.add('big')}
    expanded();
  };
  document.addEventListener('fullscreenchange',expanded);
  window.addEventListener('keydown',e=>{
    if(e.key==='Escape'){player.classList.remove('big');expanded();return}
    if($('panel').open||e.metaKey||e.ctrlKey||e.altKey)return;
    if(e.code==='Space'&&e.target!==source&&!e.target.closest('[data-avatar]')){
      e.preventDefault();if(!e.repeat)$('play').click();
    }
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();seek(position+(e.key==='ArrowRight'?1:-1))}
  });
  all('[data-group]').forEach(b=>b.onclick=()=>chooseSong(b.dataset.group));
  document.addEventListener('visibilitychange',()=>{if(document.hidden)audio.pause()});
  window.addEventListener('pagehide',()=>audio.pause());
  chooseSong('E08');
  const files=window.C3Modules;
  const url=src=>URL.createObjectURL(new Blob([src],{type:'text/javascript'}));
  const three=url(files.three);
  const patch=src=>src.replace(/(["'])three\1/g,JSON.stringify(three));
  const util=url(patch(files.utils));
  const loader=url(patch(files.loader).replaceAll('../utils/BufferGeometryUtils.js',util));
  const vrmlib=url(patch(files.vrm)),orbit=url(patch(window.ORBIT_SOURCE));
  const [T,{GLTFLoader},{VRMLoaderPlugin,VRMUtils},{OrbitControls}]=await Promise.all([import(three),import(loader),import(vrmlib),import(orbit)]);
  window.C3Modules=null;window.ORBIT_SOURCE=null;
  for(const name of [orbit,vrmlib,loader,util,three])URL.revokeObjectURL(name);
  const canvas=$('dancer'),scene=new T.Scene(),camera=new T.PerspectiveCamera(33,1,.02,100);
  const renderer=new T.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:'high-performance'});
  renderer.setPixelRatio(Math.min(2,window.devicePixelRatio||1));renderer.setClearColor(0,0);
  renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap;
  renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=1.12;
  const controls=new OrbitControls(camera,canvas);
  controls.enablePan=false;controls.zoomSpeed=.65;controls.rotateSpeed=.6;controls.minPolarAngle=.22;controls.maxPolarAngle=Math.PI*.497;
  camera.position.set(0,1.4,4);controls.target.set(0,.9,0);controls.update();
  const light=(color,power,x,y,z)=>{
    const l=new T.DirectionalLight(color,power);l.position.set(x,y,z);scene.add(l);return l;
  };
  scene.add(new T.HemisphereLight(0xe5e9ff,0x665776,1.23));
  const key=light(0xfff6ea,1.95,2.2,5,3.2);light(0xa6b6ff,2,-2,2,-3);light(0xffe4f7,.38,-3,2,3);
  key.castShadow=true;key.shadow.mapSize.set(1024,1024);
  Object.assign(key.shadow.camera,{left:-3,right:3,top:3,bottom:-3,far:15,near:.2});
  key.shadow.camera.updateProjectionMatrix();key.shadow.bias=-.0003;key.shadow.radius=3;
  const floor=new T.Group();scene.add(floor);
  function surface(geo,mat,y){
    const mesh=new T.Mesh(geo,mat);mesh.rotation.x=-Math.PI/2;mesh.position.y=y;floor.add(mesh);return mesh;
  }
  const c=document.createElement('canvas');c.width=c.height=1024;
  const g=c.getContext('2d'),grad=g.createRadialGradient(512,512,0,512,512,512);
  for(const [r,col] of [[0,'#7669a6'],[.23,'#544880'],[.39,'#433760'],[.5,'#332c50'],[.504,'#cabcff'],[.507,'#8471d6'],[.52,'#46376d'],[.55,'#2b2548'],[.7,'#201c31ea'],[1,'#15152000']])grad.addColorStop(r,col);
  g.fillStyle=grad;g.fillRect(0,0,1024,1024);
  const tex=new T.CanvasTexture(c);tex.colorSpace=T.SRGBColorSpace;tex.anisotropy=Math.min(8,renderer.capabilities.getMaxAnisotropy());
  const mat=new T.MeshBasicMaterial({map:tex,toneMapped:false,transparent:true});
  surface(new T.PlaneGeometry(5.4,5.4),mat,0);
  const shade=surface(new T.PlaneGeometry(6,6),new T.ShadowMaterial({opacity:.41,color:0x100c22,depthWrite:false}),.001);
  shade.receiveShadow=true;shade.renderOrder=1;
  const blob=new T.Mesh(new T.PlaneGeometry(.94,.56),new T.MeshBasicMaterial({transparent:true,toneMapped:false,depthWrite:false}));
  const pen=document.createElement('canvas');pen.width=pen.height=128;
  const ink=pen.getContext('2d'),shadow=ink.createRadialGradient(64,64,0,64,64,64);
  shadow.addColorStop(0,'#140e2b9e');shadow.addColorStop(1,'#140e2b00');ink.fillStyle=shadow;ink.fillRect(0,0,128,128);
  blob.material.map=new T.CanvasTexture(pen);blob.rotation.x=-Math.PI/2;blob.renderOrder=2;scene.add(blob);
  const manager=new T.LoadingManager();
  manager.setURLModifier(u=>{if(!/^(blob:|data:)/.test(u))throw Error('Use an embedded VRM model');return u});
  const model=new GLTFLoader(manager);model.register(p=>new VRMLoaderPlugin(p));
  const q=new T.Quaternion();
  let person=null,prev=-1,view='front',moving=false;
  function preset(which){
    view=which;
    all('[data-camera]').forEach(b=>pressed(b,b.dataset.camera===which));
    if(!person||!which)return;
    const {height}=person,close=which==='close',angle=which==='angle'?Math.PI/4:0;
    controls.minDistance=height*.62;controls.maxDistance=height*5.2;
    controls.target.y=height*(close?.755:.565);
    const d=height*(close?1.15:2.33)*Math.max(1,.91/camera.aspect);
    camera.position.set(controls.target.x+d*Math.sin(angle),controls.target.y+height*(close?.05:.19),controls.target.z+d*Math.cos(angle));
    controls.update();renderer.render(scene,camera);
  }
  controls.addEventListener('start',()=>{moving=true});
  controls.addEventListener('change',()=>{if(moving&&view){view=null;all('[data-camera]').forEach(b=>pressed(b,false))}renderer.render(scene,camera)});
  controls.addEventListener('end',()=>moving=false);
  all('[data-camera]').forEach(b=>b.onclick=()=>preset(b.dataset.camera));
  canvas.ondblclick=()=>preset('front');
  draw=(time,reset)=>{
    if(!person)return;
    const {vrm,bones,height,scale,sign}=person;
    const f=Math.min(time*motion.fps,motion.frames-1),i=Math.floor(f),j=Math.min(i+1,motion.frames-1),t=f-i;
    const pos=axis=>T.MathUtils.lerp(motion.root_pos[i][axis],motion.root_pos[j][axis],t)*scale;
    const x=pos(0)*sign,z=pos(2)*sign;
    bones.hips.position.set(x,pos(1),z);
    for(const name in bones){
      const arr=motion.bones[name];if(!arr)continue;
      const rot=bones[name].quaternion;
      rot.fromArray(arr[i]).normalize().slerp(q.fromArray(arr[j]).normalize(),t);
      rot.x*=sign;rot.z*=sign;
    }
    const jump=reset||prev>time||time-prev>.18;
    if(jump){vrm.humanoid.update();vrm.scene.updateMatrixWorld(true);vrm.springBoneManager?.reset()}
    vrm.update(jump?0:Math.min(.05,Math.max(0,time-prev)));
    const follow=view==='close'?1:.8;
    camera.position.x+=x*follow-controls.target.x;camera.position.z+=z*follow-controls.target.z;
    controls.target.x=x*follow;controls.target.z=z*follow;
    blob.position.set(x,.002,z);blob.scale.setScalar(height/1.72);prev=time;
    renderer.render(scene,camera);
  };
  const resize=()=>{
    const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
    renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();
    preset(view);timeline();if(person)renderer.render(scene,camera);
  };
  new ResizeObserver(resize).observe($('viewport'));resize();
  // The second rig loads only in Studio. A local script also works when launched from file://.
  function decodeRig(base64){
    if(typeof Uint8Array.fromBase64==='function')return Uint8Array.fromBase64(base64).buffer;
    const raw=atob(base64),out=new Uint8Array(raw.length);
    for(let i=0;i<out.length;i++)out[i]=raw.charCodeAt(i);
    return out.buffer;
  }
  function sakuradaData(){
    return new Promise((resolve,reject)=>{
      const script=document.createElement('script');
      script.src='studio-data/sakurada.js';
      script.onload=()=>{
        try{resolve(decodeRig(window.C3Sakurada))}
        catch(e){reject(e)}
        finally{window.C3Sakurada=null;script.remove()}
      };
      script.onerror=()=>{script.remove();reject(Error('Avatar download failed'))};
      document.head.append(script);
    });
  }
  async function prepareRig(data,key){
    const gltf=await model.parseAsync(data,'');
    try{
      const vrm=gltf.userData.vrm;
      if(!vrm?.humanoid)throw Error('Missing VRM rig');
      const v0=String(vrm.meta?.metaVersion||'1').startsWith('0');
      if(v0)VRMUtils.rotateVRM0(vrm);
      vrm.scene.traverse(o=>{if(o.isMesh){o.castShadow=true;o.frustumCulled=false}});
      vrm.scene.updateMatrixWorld(true);
      const rest=name=>vrm.humanoid.getRawBoneNode(name).getWorldPosition(new T.Vector3()).y;
      const height=rest('head')+.16,scale=rest('hips')/.95;
      const bones={};for(const name in motion.bones){const b=vrm.humanoid.getNormalizedBoneNode(name);if(b)bones[name]=b}
      if(!bones.hips||!(height>0&&scale>0))throw Error('Invalid rig');
      return {key,vrm,bones,height,scale,sign:v0?-1:1};
    }catch(err){VRMUtils.deepDispose(gltf.scene);throw err}
  }

  // Share any pending load between prefetch and user clicks. Drop failed entries for retry.
  const presets=new Map();
  function builtIn(key){
    if(!presets.has(key)){
      const data=key==='studio'?Promise.resolve(decodeRig(window.C3Avatar)):sakuradaData();
      const rig=data.then(bytes=>prepareRig(bytes,key)).catch(err=>{presets.delete(key);throw err});
      presets.set(key,rig);
    }
    return presets.get(key);
  }
  const avatarButtons=all('[data-avatar]');
  let request=0;
  function showRig(next,file){
    const old=person;
    if(old)scene.remove(old.vrm.scene);
    person=next;
    scene.add(next.vrm.scene);
    floor.scale.setScalar(next.height/1.72);
    // Keep manually orbited views as well as the three standard camera presets.
    if(old&&!view){
      const factor=next.height/old.height;
      camera.position.sub(controls.target).multiplyScalar(factor);
      controls.target.y*=factor;
      camera.position.add(controls.target);
      controls.minDistance=next.height*.62;controls.maxDistance=next.height*5.2;
    }
    paint(audio.paused?position:audio.currentTime,true);
    if(view)preset(view);else controls.update();
    if(old&&!old.key)VRMUtils.deepDispose(old.vrm.scene);
    for(const b of avatarButtons)pressed(b,b.dataset.avatar===next.key);
    $('name').hidden=!file;
    $('name').textContent=file?file.name:'';
    $('restore').hidden=!file;
    $('dancer').setAttribute('aria-label',(file?file.name:next.key==='studio'?'Studio':'Sakurada')+' · 3D dancer. Drag to rotate.');
  }
  async function selectAvatar(key,file=null){
    if(file&&!file.name.toLowerCase().endsWith('.vrm')){notice('Choose a .vrm avatar file.');return}
    const ticket=++request;
    notice('');
    for(const b of avatarButtons)b.setAttribute('aria-busy',String(b.dataset.avatar===key&&key!==person?.key));
    $('loader').hidden=!!person;
    try{
      if(!file&&person?.key===key)return;
      const next=file?await prepareRig(await file.arrayBuffer(),null):await builtIn(key);
      if(ticket!==request){if(file)VRMUtils.deepDispose(next.vrm.scene);return}
      showRig(next,file);
    }catch(err){
      if(ticket!==request)return;
      if(!person)throw err;
      notice(file?'Couldn’t open this avatar. Choose a VRM file with an embedded humanoid rig.':
        'Couldn’t load this dancer. Select the portrait to retry.');
    }finally{
      if(ticket===request){
        $('loader').hidden=true;
        for(const b of avatarButtons)b.removeAttribute('aria-busy');
      }
    }
  }
  const useFile=file=>{if(file&&person)selectAvatar(null,file)};
  $('import').onclick=()=>$('vrmInput').click();
  $('vrmInput').onchange=e=>{useFile(e.target.files[0]);e.target.value=''};
  $('restore').onclick=()=>selectAvatar('studio');
  await selectAvatar('studio');
  window.C3Avatar=null;
  $('import').disabled=false;
  for(const b of avatarButtons){
    b.disabled=false;
    b.onclick=()=>selectAvatar(b.dataset.avatar);
  }
  document.addEventListener('dragover',e=>{e.preventDefault();$('drop').hidden=false});
  document.addEventListener('dragleave',e=>{if(!e.relatedTarget)$('drop').hidden=true});
  document.addEventListener('drop',e=>{e.preventDefault();$('drop').hidden=true;useFile(e.dataTransfer.files[0])});

  // Preload on local runs and desktops. Touch users fetch the model on demand.
  const warm=()=>builtIn('sakurada').catch(()=>{});
  if(location.protocol==='file:'||(matchMedia('(pointer:fine)').matches&&!navigator.connection?.saveData)){
    if(window.requestIdleCallback)window.requestIdleCallback(warm,{timeout:2200});
    else setTimeout(warm,700);
  }
})().catch(err=>{
  console.error(err.message);
  const status=document.getElementById('loader');status.hidden=false;
  status.textContent='Couldn’t load the 3D stage. Open the full folder in Chrome with graphics acceleration enabled.';
});
