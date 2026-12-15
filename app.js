'use strict';
const D=window.C3DATA, $=id=>document.getElementById(id), all=sel=>[...document.querySelectorAll(sel)];
const info={
 E08:{name:'Relaxed vs. sharp',topic:'Energy',title:'Relaxed groove vs. sharp accents',start:8.8,range:[7.8,10.5],labels:['Relaxed hip-hop','Sharp accents'],switchFirst:true,
  base:'The relaxed prompt brings the hands closer to the body. Mean joint speed drops from {B.speed} to {C1.speed} m/s.',
  alt:'<strong>Mean joint speed is 74% higher with sharp accents.</strong> At 8.8&nbsp;s, the dancer opens both arms and lifts a knee.'},
 E10:{name:'Hip-hop vs. popping',topic:'Genre',title:'Hip-hop groove vs. popping hits',start:2.4,range:[1.8,4.4],labels:['Hip-hop','Popping'],switchFirst:true,
  base:'The hip-hop prompt selects 12 hip-hop phrases. Together they cover 55.2% of the dance.',
  alt:'<strong>Follow the shoulders and feet.</strong> A wide hip-hop step and a sharp popping accent use the same music. All 12 hip-hop clips and all 11 popping clips match their requested genre.'},
 E09:{name:'Five beats in a row',topic:'Timing',title:'Five beats in a row',start:4.3,range:[1.9,4.7],labels:['Sharp accents','Soft groove'],
  base:'<strong>Listen for five beats from 2.2 to 4.3 s.</strong> With music alone, the dancer hits all five. Fixed playback hits one. Beat F1 rises from {A.beat_f1} to {B.beat_f1} over the full clip.',
  alt:'<strong>Listen for the short accents.</strong> Mean joint speed is {C1.speed} m/s with sharp hits and {C2.speed} m/s with a softer groove.'},
 E03:{name:'Locking',topic:'Timing',title:'Where the movement stops',start:8.8,range:[6,9.9],
  base:'<strong>Same number of accents, different timing.</strong> Both A and B have 19 motion accents. With music alone, 12 land on a beat. With fixed playback, none do.'},
 E02:{name:'Popping',topic:'Genre',title:'Short, sharp hits on the beat',start:9.4,range:[8,11],
  base:'<strong>Listen for the hits in C1.</strong> The popping prompt brings 12 of 17 accents within 100 ms of a beat, up from 9 of 17 with music alone.'},
 E15:{name:'Brief pauses',topic:'Timing',title:'Pauses on strong beats',start:7.3,range:[6,10.4],
  base:'<strong>Follow the middle dancer.</strong> With music alone, 15 of 19 accents land on a beat. With a prompt, the dancer pauses on strong beats.'},
 E12:{name:'Power and reach',topic:'Energy',title:'Powerful moves on the beat',start:15.9,range:[14.8,17.5],
  base:'<strong>Watch C1 accelerate.</strong> The request for bigger moves raises mean joint speed from {B.speed} to {C1.speed} m/s and beat alignment from {B.bas} to {C1.bas}.'},
 E11:{name:'Popping vs. hip-hop',topic:'Genre',title:'From popping to hip-hop',start:6.9,range:[4.7,7.3],labels:['Popping','Hip-hop'],switchFirst:true,
  base:'The popping prompt reduces the speed change at clip boundaries from {B.transition_speed_jump_p95_m_s} to {C1.transition_speed_jump_p95_m_s} m/s.',
  alt:'<strong>Compare the pace.</strong> Popping keeps the movement compact. The hip-hop version moves faster, averaging {C2.speed} m/s across the full clip.'},
 E07:{name:'Waacking',topic:'Gesture',title:'The arms carry the rhythm',start:5.1,range:[4.1,6.3],
  base:'<strong>Follow the wrists in C1.</strong> All 10 retrieved clips come from waacking performances. The prompt calls for rhythmic arm swings and abrupt stops.'},
 E13:{name:'Fluid motion',topic:'Energy',title:'A softer groove',start:7.2,range:[6.2,8.3],
  base:'A softer style slows the movement from {B.speed} to {C1.speed} m/s. Beat alignment rises from {B.bas} to {C1.bas}.'}
};
const fields={
 bas:['BAS',3,1,'Beat Alignment Score measures how close each music beat is to its nearest motion accent.'],
 motion_beat_hit_rate:['Hit rate',1,1,'Share of motion accents matched one-to-one with a beat within 100 ms.'],
 beat_f1:['Beat F1',3,1,'Harmonic mean of the accent hit rate and the share of music beats matched.'],
 jerk_p95_m_s3:['Jerk',0,-1,'95th percentile of joint jerk in m/s³. Lower values indicate fewer abrupt changes.'],
 transition_speed_jump_p95_m_s:['Speed jump',2,-1,'95th percentile of velocity changes at clip boundaries, in m/s. Fixed playback has no seams.'],
 foot_slide_cm_s:['Foot slide',1,-1,'Mean horizontal foot speed during estimated ground contact, in cm/s.'],
 speed:['Speed',3,0,'Mean joint speed over the full 20 seconds, in m/s.'],
 pfc:['PFC',3,-1,'Physical foot contact estimate based on root acceleration and horizontal foot motion.'],
 fixed_share:['Retrieved',1,0,'Share of the 600 frames occupied by retrieved motion. EDGE fills the remaining frames.']
};
const mainFields=Object.keys(fields).slice(0,7);
const labs={A:'Fixed playback',B:'Music only',C1:'Music + prompt',C2:'Alternate prompt'};
const labelFor=k=>layout==='switch' && k!=='B' ? info[id].labels[k==='C1'?0:1] : labs[k];
const tag=k=>'<span class="tag '+k.toLowerCase()+'">'+k+'</span>';
const attr=(n,b)=>n.setAttribute('aria-pressed',String(b));
const fmt=(m,v)=>v==null?'—':(m==='motion_beat_hit_rate'||m==='fixed_share'?(v*100).toFixed(1)+'%':v.toFixed(fields[m][1]));
const row=(cid,k,seed=42)=>D.scores[seed][cid][k];
const mean=xs=>xs.length?xs.reduce((a,b)=>a+b,0)/xs.length:null;
const url=(i,k)=>'media/'+k+'/'+i+'_'+k+'.mp4';
const mediaName=k=>id+'_'+k;
const ix=()=>D.order.indexOf(id);
let id=D.order[0], layout='base', mode='vrm', stage=null, playing=false, muted=false, rate=1, frame=0, version=0;
let videos=[], cols=[], lanes=[], current=0, lastSync=0;
let scoreSet={};
let angle=0;
for(const canvas of [$('avatars'),$('skeletons')]){
  let down=null;
  canvas.title='Drag to rotate all three dancers. Double-click to reset.';
  canvas.onpointerdown=e=>{down={x:e.clientX,angle};canvas.setPointerCapture(e.pointerId)};
  canvas.onpointermove=e=>{if(down){angle=down.angle-(e.clientX-down.x)*.012;draw()}};
  canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=()=>{down=null};
  canvas.ondblclick=()=>{angle=0;draw()};
}
try{scoreSet=JSON.parse(localStorage.getItem('dance-agent-showcase-v2')||'{}')}catch{}
function message(t){$('note').hidden=!t;$('note').textContent=t}
let looping=false;
function loopMode(active){
  looping=active;
  const [start,end]=info[id].range;
  attr($('cue'),active);
  $('cue').innerHTML=icon(active?'close':'replay',16)+(active?'End loop':'Loop')+' '+start.toFixed(1)+'–'+end.toFixed(1)+' s';
}
function chooseTrack(next,sw=info[next].switchFirst===true){
  const keep=next===id && videos.length>0;
  const resume=keep&&playing, when=keep?current:info[next].start;
  pause();
  const ver=++version;
  videos.forEach(v=>{v.onloadedmetadata=v.onended=v.onerror=null;v.removeAttribute('src');v.load()});
  id=next;const c=D.cases[id], focus=info[id];
  if(!keep)loopMode(false);
  layout=sw&&c.prompts.C2?'switch':'base';
  const contrast=layout==='switch';
  cols=contrast?['B','C1','C2']:['A','B','C1'];
  all('.track').forEach(b=>attr(b,b.dataset.id===id));
  const active=document.querySelector('.track[aria-pressed=true]');
  if(innerWidth<=960) $('playlist').scrollLeft=active.offsetLeft-$('playlist').offsetLeft-9;
  $('meta').innerHTML='<b>'+id+'</b><span>·</span>FineDance '+c.source_id+' <span>·</span> '+Math.round(c.source_bpm)+' BPM <span>·</span> 20 sec';
  $('position').textContent=String(ix()+1).padStart(2,'0')+' / '+D.order.length;
  $('heading').textContent=contrast?focus.title:({E08:'A more relaxed hip-hop groove',E10:'Hip-hop on the beat',E11:'Smoother transitions in popping'}[id]||focus.title);
  if(contrast&&id==='E09')$('heading').textContent='Quick hits vs. a soft groove';
  const note=contrast?focus.alt:focus.base;
  $('finding').innerHTML=note.replace(/\{(A|B|C1|C2)\.([a-z0-9_]+)\}/g,(_,key,metric)=>fmt(metric,row(id,key)[metric]));
  all('[data-layout]').forEach(b=>{b.hidden=b.dataset.layout==='switch'&&!c.prompts.C2;attr(b,b.dataset.layout===layout)});
  $('layout').classList.toggle('single',!c.prompts.C2);
  $('scenes').innerHTML=cols.map(k=>'<div class="scene '+k.toLowerCase()+'"><video preload="auto" playsinline poster="posters/'+mediaName(k)+'.jpg" aria-label="'+labelFor(k)+'"></video></div>').join('');
  const measure=contrast?'speed':'bas';
  $('legends').innerHTML=cols.map(k=>{
    const stat=contrast?'Joint speed':'BAS';
    return '<div class="legend '+k.toLowerCase()+'"><div class="top">'+tag(k)+'<b>'+labelFor(k)+'</b><a href="'+url(id,k)+'" download="DanceAgent_'+mediaName(k)+'.mp4" aria-label="Download '+k+' skeleton video" title="Download '+mediaName(k)+'.mp4">'+icon('download',15)+'</a></div><div class="origin" id="origin'+k+'"></div><div class="labelScore" title="'+fields[measure][3]+'">'+stat+' <strong>'+fmt(measure,row(id,k)[measure])+(contrast?'<small> m/s</small>':'')+'</strong></div></div>';
  }).join('');
  videos=all('.scene video');current=when;
  videos.forEach((v,i)=>{
    v.muted=muted||i!==0;v.defaultMuted=v.muted;
    v.onloadedmetadata=()=>{if(ver===version){v.currentTime=current;v.playbackRate=rate}};
    v.onerror=()=>{if(ver===version){pause();message('Could not load the clip. Extract the complete folder and run the launcher.')}};
    v.src=url(id,cols[i]);v.playbackRate=rate;
  });
  videos[0].onended=()=>{if(ver===version){pause();seek(0)}};
  const prompt=contrast?['C1','C2']:['C1'];
  $('actionsPrompt').innerHTML='<div class="prompt">'+prompt.map(k=>'<div>'+tag(k)+'<span>“'+c.prompts[k].text+'”</span></div>').join('')+'</div>';
  $('cardScores').innerHTML=scoreTable(cols,cols.map(k=>row(id,k)),mainFields,true);
  $('clipCsv').download='DanceAgent_'+id+'_'+cols.join('-')+'.csv';
  const exportRows=cols.map(k=>[id,42,k,c.prompts[k]?.text||'',...metricsAll.map(m=>row(id,k)[m])]);
  $('clipCsv').href='data:text/csv;charset=utf-8,'+encodeURIComponent(csvText([['track','seed','condition','prompt',...metricsAll],...exportRows]));
  $('intervals').innerHTML=cols.map(k=>'<button class="lane" aria-label="Seek along '+k+' motion">'+tag(k)+'<canvas></canvas><span class="laneData"><b>'+row(id,k).matched_beat_count+' / '+row(id,k).motion_beat_count+' hits</b><br>'+(k==='A'?'Fixed playback':row(id,k).segments+' clips · '+fmt('fixed_share',row(id,k).fixed_share))+'</span></button>').join('');
  lanes=all('.lane canvas');
  lanes.forEach(can=>can.parentElement.onclick=e=>{const box=can.getBoundingClientRect();manualSeek(e.detail?(e.clientX-box.left)*20/box.width:focus.start)});
  draw();if(resume)play();
}
function manualSeek(s){if(looping)loopMode(false);seek(s)}
function draw(){
  $('time').textContent=current.toFixed(1)+'s';
  $('timeRange').value=current;
  if(mode==='vrm'&&stage&& !$('featured').hidden) {
    try{stage(id,cols,current,angle)}catch(e){fallback(e)}
  }
  if((mode==='video'||!stage)&&!$('featured').hidden)paintBodies($('skeletons'),id,cols,current,angle,D.tracks[id]);
  paint($('wave'),(ctx,w,h)=>{
    const wave=D.waves[id],n=Math.min(170,Math.floor(w/3.3));
    for(let i=0;i<n;i++){
      const y=Math.max(2,Math.round(wave[Math.floor(i*256/n)]*h/105));
      ctx.fillStyle=i/n<=current/20?'#c1b0ff':'#5c596e';
      ctx.fillRect(i*w/n,(h-y)/2,Math.max(1.3,w/n*.56),y);
    }
    ctx.fillStyle='white';ctx.fillRect(current/20*w,0,2,h);
  });
  lanes.forEach((can,i)=>paint(can,(ctx,w,h)=>{
    const k=cols[i],t=D.tracks[id][k];
    ctx.fillStyle=k==='A'?'#424651':'#343445';ctx.fillRect(0,23,w,10);
    ctx.fillStyle='#a89af5';for(const [a,b] of t.intervals)ctx.fillRect(a/600*w,23,(b-a)/600*w,10);
    ctx.fillStyle='#808293';for(const b of D.beats[id])ctx.fillRect(b/20*w,0,1.4,8);
    const hits=new Map(t.matches.map(([i,j])=>[j,i]));
    t.accents.forEach((time,j)=>{
      const hit=hits.has(j),x=time/20*w;
      ctx.strokeStyle=hit?'#74e0c1':'#a0a0b2';ctx.lineWidth=1.3;
      if(hit){ctx.beginPath();ctx.moveTo(D.beats[id][hits.get(j)]/20*w,7);ctx.lineTo(x,15);ctx.stroke()}
      ctx.fillStyle=hit?'#74e0c1':'#171820';
      ctx.beginPath();ctx.arc(x,15,w<320?2:3,0,Math.PI*2);ctx.fill();ctx.stroke();
    });
    ctx.fillStyle='#ffffff';ctx.fillRect(w*current/20,0,2,h);
  }));
}
function drawPlaylist(){
 const palette=['#d0a4ff','#ffad8e','#81e1cb','#81b2ff','#f5cf8d','#eb9ac3','#729eea','#e59795','#b6b0ff','#81c4d6'];
 all('.track').forEach((b,j)=>{
  const canvas=b.querySelector('canvas'), tone=palette[j],wave=D.waves[b.dataset.id];
  b.style.setProperty('--cover',tone);
  paint(canvas,(ctx,w,h)=>{
   const samples=15;ctx.lineCap='round';ctx.lineWidth=1.55;ctx.strokeStyle=tone;
   for(let i=0;i<samples;i++){
     const length=Math.max(.8, Math.min(14, wave[(i*13+30)%256]*.135));
     const x=w/2+(i-7)*2.35;ctx.beginPath();ctx.moveTo(x,h/2-length);ctx.lineTo(x,h/2+length);ctx.stroke();
   }
  })
 })
}
function paint(c,fn){
 const w=c.clientWidth,h=c.clientHeight;if(w===0||!h)return;
 const z=window.devicePixelRatio>1?2:1;
 if(c.width!==w*z||c.height!==h*z){c.width=w*z;c.height=h*z}
 const ctx=c.getContext('2d');ctx.setTransform(z,0,0,z,0,0);ctx.clearRect(0,0,w,h);fn(ctx,w,h);
}
function playIcon(){ $('play').innerHTML=icon(playing?'pause':'play',19);$('play').setAttribute('aria-label',playing?'Pause':'Play') }
function pause(){
 playing=false;cancelAnimationFrame(frame);
 videos.forEach(v=>v.pause());playIcon();
}
function seek(sec){
 current=Math.min(19.99,Math.max(0,sec));
 for(const v of videos){if(v.readyState>=1)v.currentTime=current}
 draw();
}
function tick(now){
 if(!playing)return;
 const master=videos[0];
 current=master.currentTime;
 if(looping && current>=info[id].range[1])seek(info[id].range[0]);
 if(now-lastSync>160){
   lastSync=now;
   for(const v of videos.slice(1)){
     const delta=v.currentTime-current;
     if(!v.seeking&&v.readyState>=2&&Math.abs(delta)>.075)v.currentTime=current;
   }
 }
 draw();frame=requestAnimationFrame(tick);
}
async function play(){
 if(playing)return;
 if(current>19.94)seek(0);
 const v=version;playing=true;playIcon();
 try{
   await Promise.all(videos.map(m=>{m.playbackRate=rate;return m.play()}));
   if(version!==v||!playing)return;
   cancelAnimationFrame(frame);frame=requestAnimationFrame(tick);
 }catch(err){if(v===version&&playing){pause();message('Playback failed. Check the media folder and try again.')}}
}
function toggle(){playing?pause():play()}
function changeMode(to){
 mode=to;
 $('player').classList.toggle('raw',!stage||to==='video');
 all('[data-mode]').forEach(b=>attr(b,b.dataset.mode===mode));
 $('load').hidden=!!stage||mode==='video';
 draw();
}
function fallback(err){
 console.warn(err);
 stage=null;
 document.querySelector('[data-mode="vrm"]').disabled=true;
 changeMode('video');
 message('Showing skeletons. The 3D view needs a browser with WebGL 2.');
}
function step(d){chooseTrack(D.order[(ix()+d+D.order.length)%D.order.length])}
function full(){
 const wide=$('player').classList.toggle('big');
 $('expand').innerHTML=icon(wide?'shrink':'expand');
 $('expand').title=wide?'Exit full screen (Esc)':'Expand player';
 $('expand').setAttribute('aria-label',$('expand').title);
 draw();
}

function th(m){const [name,_,dir,desc]=fields[m];return '<th title="'+desc+'">'+name+(dir>0?' ↑':dir<0?' ↓':'')+'</th>'}
function scoreTable(keys,data,metrics,local=false){
 let heads=metrics.map(m=>th(m)).join('');
 let best=metrics.map(m=>{
   const vals=data.map(v=>v[m]).filter(x=>x!=null);
   if(!fields[m][2]||vals.length<2||new Set(vals.map(v=>fmt(m,v))).size===1)return null;
   return (fields[m][2]===1?Math.max:Math.min)(...vals);
 });
 return '<table><thead><tr><th>Condition</th>'+heads+'</tr></thead><tbody>'+data.map((r,i)=>{
   const k=keys[i];
   return '<tr class="'+k.toLowerCase()+'"><td>'+tag(k)+(local?labelFor(k):labs[k])+'</td>'+metrics.map((m,j)=>'<td><span class="sval '+(best[j]!=null&&fmt(m,best[j])===fmt(m,r[m])?'best':'')+'">'+fmt(m,r[m])+'</span></td>').join('')+'</tr>';
 }).join('')+'</tbody></table>';
}
const metricsAll=[...mainFields,'pfc','fixed_share'];
let sorting='default',sign=1;
let scope='full';
const scopedIds=()=>scope==='full'?Object.keys(D.cases):D.order;
const scopedSeeds=()=>scope==='full'?['42','43']:['42'];
function renderAll(){
 const keys=['A','B','C1'],ids=scopedIds(),seeds=scopedSeeds();
 const songMean=(cid,k,m)=>mean(seeds.map(seed=>row(cid,k,seed)[m]).filter(x=>x!=null));
 const table=keys.map(k=>Object.fromEntries(metricsAll.map(m=>[m,mean(ids.map(cid=>songMean(cid,k,m)).filter(x=>x!=null))])));
 const n=ids.filter(cid=>songMean(cid,'B','bas')>songMean(cid,'A','bas')).length;
 const method=scope==='full'?'15 FineDance tracks · Seeds 42 and 43':'10 featured tracks · Seed 42';
 $('meanResults').innerHTML='<p>'+method+'</p><div class="inset">'+scoreTable(keys,table,metricsAll)+'</div><p>Matching clips to music improved beat alignment over fixed playback on <strong>'+n+' of '+ids.length+' tracks</strong>. <button class="textLink" id="designInfo">Study design</button></p>';
 $('designInfo').onclick=instructions;
 renderDetails();
}
all('[data-scope]').forEach(button=>button.onclick=()=>{
 if(scope===button.dataset.scope)return;
 scope=button.dataset.scope;
 all('[data-scope]').forEach(b=>attr(b,b===button));
 $('seed').value=scope==='full'?'':'42';
 $('seed').disabled=scope!=='full';
 $('song').value='';
 for(const opt of $('song').options)opt.hidden=Boolean(opt.value)&&!scopedIds().includes(opt.value);
 renderAll();
});
function renderDetails(){
 let rows=[];
 for(const seed of scopedSeeds())for(const [cid,co] of Object.entries(D.scores[seed]))if(scopedIds().includes(cid))for(const [k,r] of Object.entries(co)){
  if((!$('song').value||$('song').value===cid)&&(!$('seed').value||$('seed').value===seed)&&(!$('condition').value||$('condition').value===k))rows.push({seed,cid,k,...r});
 }
 rows.sort((a,b)=>{
   if(sorting==='default')return a.cid.localeCompare(b.cid)||a.seed.localeCompare(b.seed)||a.k.localeCompare(b.k);
   const x=a[sorting],y=b[sorting];
   return x==null?(y==null?0:1):y==null?-1:sign*(x-y);
 });
 $('count').textContent=rows.length+' / '+(scope==='full'?98:34)+' rows';
 $('details').innerHTML='<p>'+(scope==='full'?'98 scores across 83 distinct clips.':'30 main performances and four alternate prompts.')+' Select a linked track to watch the seed 42 performances.</p><table><thead><tr><th><button data-sort="default">Track ↕</button></th><th>Seed</th><th>Method</th>'+metricsAll.map(m=>'<th title="'+fields[m][3]+'"><button data-sort="'+m+'">'+fields[m][0]+(sorting===m?(sign===1?' ↑':' ↓'):' ↕')+'</button></th>').join('')+'</tr></thead><tbody>'+
 rows.map(r=>'<tr><td>'+(D.order.includes(r.cid)?'<button class="gridLink" data-jump="'+r.cid+'" data-sw="'+(r.k==='C2')+'">'+r.cid+'</button>':r.cid)+'</td><td>'+r.seed+'</td><td>'+tag(r.k)+'</td>'+metricsAll.map(m=>'<td>'+fmt(m,r[m])+'</td>').join('')+'</tr>').join('')+'</tbody></table>'+(rows.length?'':'<p>No matches. Alternate prompts are available for E08–E11.</p>');
 $('details').scrollTop=0;
}
function switchView(v){
 const featured=v==='featured';
 if(!featured)pause();
 document.title=(featured?'Compare':'Results')+' · Dance Agent';$('featured').hidden=!featured;$('all').hidden=featured;
 all('[data-view]').forEach(b=>{attr(b,b.dataset.view===v); if(b.dataset.view===v)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current')});
 const dest=featured?'#compare':'#results';
 if(location.hash!==dest)history.replaceState(null,'',dest);
 if(featured){draw();drawPlaylist()}else renderAll();
 window.scrollTo(0,0);
}
function modal(title,html){
 pause();$('panelTitle').textContent=title;$('body').innerHTML=html;
 if(!$('panel').open)$('panel').showModal();$('panel').scrollTop=0;
}
function instructions(){
 modal('Scoring guide','<h3>What changes</h3><p>A uses fixed playback. B matches clips to the music. C1 adds a style prompt, and C2 changes it on E08–E11. EDGE connects the selected phrases. The prompts are English translations of the original Chinese instructions.</p>'+
 '<h3>Study design</h3><p>The showcase features ten tracks with seed 42. The full study covers 15 FineDance tracks. We average seeds 42 and 43 within each track, then weight tracks equally. We chose A (E15) from 16 routines for its low hit rate, high jerk and high foot slide on these tracks.</p>'+
 '<h3>Motion and timing</h3><p>The skeleton view uses the same 24 joints as the scorer. Each label shows whether the current movement was recorded, retrieved or generated. On the timeline, filled dots mark accents that match a beat.</p>'+
 '<h3>Metrics</h3>'+Object.values(fields).map(([name,dec,dir,help])=>'<p><b>'+name+(dir>0?' ↑':dir<0?' ↓':'')+'</b> &nbsp;'+help+'</p>').join(''));
}
function download(){
 modal('Export','<h3>Score tables</h3>'+[
 ['selected','Featured tracks','30 rows'],
 ['additional','Alternate prompts','4 rows'],
 ['all','All results','98 rows']
 ].map(([file,name,hint])=>'<a class="download" download="DanceAgent_'+file+'.csv" href="data/'+file+'.csv"><b>'+name+'</b><span>'+hint+' · CSV '+icon('download')+'</span></a>').join('')+
 '<h3>'+id+' skeleton videos</h3>'+Object.keys(D.tracks[id]).map(k=>'<a class="download" download="DanceAgent_'+mediaName(k)+'.mp4" href="'+url(id,k)+'"><span class="fileLabel">'+tag(k)+' '+labelFor(k)+'</span><span>'+mediaName(k)+'.mp4 '+icon('download')+'</span></a>').join('')+
 '<h3>My ratings</h3><button class="btn" id="exportRates">Export ratings '+icon('download')+'</button>');
 $('exportRates').onclick=exportRatings;
}
const dims=['Timing','Smoothness','Style match'];
const rateID=k=>[id,layout,k].join('/');
function rating(){
 const prompt=D.cases[id].prompts;
 modal('Rate clips · '+id,'<p class="hint">Rate each performance from 1 (low) to 5 (high). Use the prompt under each name to judge style.</p>'+
 cols.map(k=>'<div class="rateGroup">'+tag(k)+' '+labelFor(k)+'<p class="hint">'+prompt[k==='C2'?'C2':'C1'].text+'</p>'+dims.map((d,i)=>'<div class="row"><span>'+d+'</span><div class="stars">'+[1,2,3,4,5].map(n=>'<button data-cond="'+k+'" data-score="'+n+'" data-dim="'+i+'" aria-label="'+k+' '+d+' '+n+' of 5">'+n+'</button>').join('')+'</div></div>').join('')+'</div>').join('')+
 '<div class="row foot"><button class="btn" id="exportRates">Export ratings</button><button class="btn primary" id="doneRate">Done</button></div><p id="localSave" class="hint" aria-live="polite">This browser saves your ratings. Select a rating again to clear it.</p>');
 function update(){
  all('[data-score]').forEach(b=>{
   const a=scoreSet[rateID(b.dataset.cond)]||[];
   const chosen=+b.dataset.score===a[b.dataset.dim];
   b.classList.toggle('rated',chosen);attr(b,chosen)
  })
 }
 all('[data-score]').forEach(b=>b.onclick=()=>{
  const k=rateID(b.dataset.cond),idx=+b.dataset.dim,n=+b.dataset.score;
  const a=scoreSet[k]||[null,null,null];
  a[idx]=a[idx]===n?null:n;
  if(a.some(Boolean))scoreSet[k]=a;else delete scoreSet[k];
  update();
  try{localStorage.setItem('dance-agent-showcase-v2',JSON.stringify(scoreSet));$('localSave').textContent='Saved in this browser.'}catch{$('localSave').textContent='Storage is unavailable. Export your ratings to keep them.'}
 });
 update();$('exportRates').onclick=exportRatings;$('doneRate').onclick=()=>$('panel').close();
}
function csvText(rows){
  return '\ufeff'+rows.map(r=>r.map(x=>'"'+String(x??'').replaceAll('"','""')+'"').join(',')).join('\r\n');
}
function exportRatings(){
 const rows=[['Track','View','Method','Prompt',...dims]];
 for(const [key,vals] of Object.entries(scoreSet)){
  const [cid,view,k]=key.split('/');
  rows.push([cid,view,k,D.cases[cid].prompts[k==='C2'?'C2':'C1'].text,...vals]);
 }
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([csvText(rows)],{type:'text/csv;charset=utf-8'}));
 a.download='DanceAgent_ratings.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
$('playlist').innerHTML=D.order.map(cid=>'<button class="track" data-id="'+cid+'"><canvas width="40" height="40" aria-hidden="true"></canvas><span><b>'+info[cid].name+'</b><small>'+cid+' &nbsp;·&nbsp; '+Math.round(D.cases[cid].source_bpm)+' BPM</small></span><span class="eq">'+icon('soundwave',16)+'</span></button>').join('');
drawPlaylist();
$('song').innerHTML+=Object.keys(D.cases).sort().map(cid=>'<option>'+cid+'</option>').join('');
all('.filters select').forEach(s=>s.onchange=renderDetails);
$('details').onclick=e=>{
 const j=e.target.closest('[data-jump]'),s=e.target.closest('[data-sort]');
 if(j){switchView('featured');chooseTrack(j.dataset.jump,j.dataset.sw==='true')}
 if(s){sign=sorting===s.dataset.sort?-sign:-1;sorting=s.dataset.sort;renderDetails()}
};
all('[data-view]').forEach(b=>b.onclick=e=>{if(e.ctrlKey||e.metaKey||e.shiftKey)return;e.preventDefault();switchView(b.dataset.view)});
window.addEventListener('hashchange',()=>switchView(location.hash==='#results'?'all':'featured'));
all('[data-mode]').forEach(b=>b.onclick=()=>changeMode(b.dataset.mode));
all('[data-layout]').forEach(b=>b.onclick=()=>{if(layout!==b.dataset.layout)chooseTrack(id,b.dataset.layout==='switch')});
all('.track').forEach(b=>b.onclick=()=>{chooseTrack(b.dataset.id);window.scrollTo(0,0)});
$('close').onclick=()=>$('panel').close();
$('panel').onclick=e=>{if(e.target===$('panel')&&(e.offsetX<0||e.offsetY<0||e.offsetX>e.target.clientWidth||e.offsetY>e.target.clientHeight))$('panel').close()};
$('rate').onclick=rating;
$('export').onclick=download;$('help').onclick=instructions;
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
$('rewind').onclick=()=>{manualSeek(0);play()};$('play').onclick=toggle;
$('timeRange').oninput=e=>manualSeek(+e.target.value);
$('cue').onclick=()=>{loopMode(!looping);if(looping){seek(info[id].range[0]);play()}};
$('speed').onclick=()=>{
 rate=({1:.5,0.5:.75,0.75:1.25,1.25:1.5,1.5:1})[rate];
 for(const v of videos)v.playbackRate=rate;
 $('speed').textContent=rate+'×';
};
$('mute').onclick=()=>{muted=!muted;videos[0].muted=muted;$('mute').innerHTML=icon(muted?'muted':'sound');$('mute').title=muted?'Unmute':'Mute';$('mute').setAttribute('aria-label',muted?'Unmute':'Mute')};
$('expand').onclick=full;
document.addEventListener('keydown',e=>{
 if($('panel').open||$('featured').hidden||e.target.matches('select, input')||e.altKey||e.ctrlKey||e.metaKey)return;
 if(e.code==='Space'&&!e.repeat){e.preventDefault();toggle()}
 if(e.key==='Escape'&&$('player').classList.contains('big'))full();
 if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();manualSeek(current+(e.key==='ArrowRight'?1:-1))}
});
window.addEventListener('resize',()=>{draw();drawPlaylist()});
document.addEventListener('visibilitychange',()=>{if(document.hidden&&playing)pause()});
$('load').textContent='Loading 3D avatars…';
const incoming=new URLSearchParams(location.search).get('track');
chooseTrack(D.order.includes(incoming)?incoming:id);
if(location.hash==='#results')switchView('all');
changeMode('vrm');
makeStage($('avatars'),draw).then(p=>{stage=p;changeMode(mode)}).catch(fallback);

