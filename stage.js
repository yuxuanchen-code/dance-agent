// Offline modules are loaded from the supplied project bundle, including on file://.
window.makeStage = async function(canvas,refresh) {
  const script = src=>new Promise((ok,fail)=>{
    const s=document.createElement('script');s.src=src;s.onload=ok;s.onerror=fail;document.head.append(s);
  });
  await Promise.all(['lib/modules.js','lib/avatar.js','stage/tracks.js'].map(script));
  const files=window.C3Modules;
  const url=src=>URL.createObjectURL(new Blob([src],{type:'text/javascript'}));
  const three=url(files.three);
  const patch=src=>src.replace(/(["'])three\1/g,JSON.stringify(three));
  const util=url(patch(files.utils));
  const loader=url(patch(files.loader).replaceAll('../utils/BufferGeometryUtils.js',util));
  const vrmlib=url(patch(files.vrm));
  const [T,{GLTFLoader},{VRMLoaderPlugin,VRMUtils}]=await Promise.all([import(three),import(loader),import(vrmlib)]);
  window.C3Modules=null;
  const view=new T.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:'high-performance'});
  view.setPixelRatio(Math.min(1.75,window.devicePixelRatio||1));
  view.setClearColor(0,0);
  view.toneMapping=T.ACESFilmicToneMapping;
  view.toneMappingExposure=1.16;
  view.autoClear=false;
  const bytes=Uint8Array.from(atob(window.C3Avatar),c=>c.charCodeAt(0));
  window.C3Avatar=null;
  const camera=new T.OrthographicCamera(-1,1,1,-1,.05,80);
  const scene=new T.Scene();
  const light=(color,power,x,y,z)=>{
    const l=new T.DirectionalLight(color,power);l.position.set(x,y,z);scene.add(l);
  };
  scene.add(new T.HemisphereLight(0xe2e8ff,0x4d4665,1.35));
  light(0xfff6ea,2.0,2,4,4);light(0x9fb6ff,1.8,-2,2,-3);light(0xffe4f7,.45,-3,2,3);
  const model=new GLTFLoader();model.register(p=>new VRMLoaderPlugin(p));
  const people=[];
  for(let col=0;col<3;col++){
    const gltf=await model.parseAsync(bytes.buffer.slice(0),'');
    const vrm=gltf.userData.vrm;
    const v0=String(vrm.meta?.metaVersion||'1').startsWith('0');
    if(v0) VRMUtils.rotateVRM0(vrm);
    vrm.scene.traverse(o=>{if(o.isMesh) o.frustumCulled=false});
    vrm.scene.updateMatrixWorld(true);
    const rest=vrm.humanoid.getRawBoneNode('hips').getWorldPosition(new T.Vector3()).y;
    const bones={};
    for(const name of Object.keys(C3TRACKS.E15_A.bones)){
      const b=vrm.humanoid.getNormalizedBoneNode(name);if(b)bones[name]=b;
    }
    const head=vrm.humanoid.getRawBoneNode('head').getWorldPosition(new T.Vector3());
    people.push({vrm,bones,scale:Math.max(.5,rest)/.95,sign:v0?-1:1,height:Math.max(1.45,head.y+.16)});
    scene.add(vrm.scene);vrm.scene.visible=false;
  }
  let w=0,h=0,prev=0,prior='',cache='';
  const q=new T.Quaternion();
  return (id,conds,t,angle=0)=>{
    const W=canvas.clientWidth,H=canvas.clientHeight;
    if(!W||!H) return;
    const group=id+conds.join('');
    const key=[group,angle,W,H,Math.round(t*60)].join('/');
    if(cache===key) return;
    cache=key;
    if(W!==w||H!==h){w=W;h=H;view.setSize(w,h,false)}
    const ratio=w/3/h;
    const half=people[0].height*Math.max(.74,.59/ratio);
    camera.top=half;camera.bottom=-half;camera.right=half*ratio;camera.left=-camera.right;camera.updateProjectionMatrix();
    const a=Math.min(599,Math.floor(t*30)), b=Math.min(599,a+1), mix=Math.min(1,t*30-a);
    const lerp=(x,y)=>x+(y-x)*mix;
    const jump=prior!==group||prev>t||Math.abs(prev-t)>.18;
    view.setScissorTest(false);view.clear(true,true,true);view.setScissorTest(true);
    people.forEach(({vrm,bones,scale,sign,height},i)=>{
      const motion=C3TRACKS[conds[i]==='A'?'E15_A':id+'_'+conds[i]];
      const r=motion.root_pos[a],s=motion.root_pos[b];
      const x=lerp(r[0],s[0])*scale*sign,z=lerp(r[2],s[2])*scale*sign;
      bones.hips.position.set(x,lerp(r[1],s[1])*scale,z);
      for(const name in bones){
        const arr=motion.bones[name];
        if(!arr)continue;
        const rot=bones[name].quaternion;
        rot.fromArray(arr[a]).normalize().slerp(q.fromArray(arr[b]).normalize(),mix);
        rot.x*=sign;rot.z*=sign;
      }
      vrm.scene.visible=true;
      if(jump){vrm.humanoid.update();vrm.scene.updateMatrixWorld(true);vrm.springBoneManager?.reset()}
      vrm.update(jump?0:Math.min(.045,Math.max(0,t-prev)));
      const x0=Math.round(i*w/3),wid=Math.round((i+1)*w/3)-x0;
      view.setViewport(x0,0,wid,h);view.setScissor(x0,0,wid,h);
      const cx=x*.85,cz=z*.85,cy=height*.58;
      camera.position.set(cx+Math.sin(angle)*5,cy+.4,cz+Math.cos(angle)*5);
      camera.lookAt(cx,cy,cz);
      view.render(scene,camera);
      vrm.scene.visible=false;
    });
    view.setScissorTest(false);prev=t;prior=group;
  };
};
