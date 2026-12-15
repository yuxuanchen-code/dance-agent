// The wireframe view uses the same SMPL joints as the scorer.
const paintBodies=(()=>{
 const parents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21];
 const data={};
 const unpack=name=>data[name]??(data[name]=new Float32Array(Uint8Array.from(atob(window.C3JOINTS[name]),ch=>ch.charCodeAt(0)).buffer));
 const colors={A:'#a5c2ff',B:'#8bf4dc',C1:'#d0b4ff',C2:'#ffb892'};
 const joints=[0,1,2,4,5,7,8,10,11,12,16,17,18,19,20,21,22,23];
 return function(canvas,track,conditions,t,angle,frames){
   const time=Math.min(t*30,599),idx=Math.floor(time),a=idx*72,b=Math.min(599,idx+1)*72,alpha=time-idx;
   const sin=Math.sin(angle),cos=Math.cos(angle);
   const poses=conditions.map(k=>{
     const xyz=unpack(k==='A'?k:track+'_'+k);
     const lerp=i=>xyz[a+i]*(1-alpha)+xyz[b+i]*alpha;
     const ox=lerp(0),oy=lerp(1);
     return parents.map((_,n)=>{
       const x=lerp(n*3)-ox,y=lerp(n*3+1)-oy,z=lerp(n*3+2);
       return [x*cos+y*sin,z+(y*cos-x*sin)*.08,x*sin-y*cos];
     });
   });
   paint(canvas,(ctx,w,h)=>{
     // Use one camera scale across frames and methods so a jump never shrinks the other dancers.
     // Across all viewing angles, the 25 sequences fit within 1.05 m of the root and 2.44 m high.
     const col=w/3,narrow=col<198,extX=1.05,extZ=2.44;
     const bottom=h*(narrow?.82:.878);
     const scale=Math.min(col*.46/extX,(bottom-(narrow?45:40))/extZ);
     const unit=Math.max(.44,Math.min(1.35,scale/138));
     ctx.lineJoin='round';ctx.lineCap='round';
     poses.forEach((pose,i)=>{
       const key=conditions[i],tone=colors[key];
       const points=pose.map(([x,z,depth])=>[(i+.5)*col+x*scale,bottom-z*scale,depth]);
       const source=key==='A'?'Recorded':frames[key].intervals.some(([st,en])=>idx>=st&&idx<en)?'Retrieved':'Generated';
       const label=document.getElementById('origin'+key);
       if(label.textContent!==source)label.textContent=source;
       const bones=parents.map((p,j)=>[points[p],points[j]]).slice(1).sort((p,q)=>(p[0][2]+p[1][2])-(q[0][2]+q[1][2]));
       ctx.save();
       ctx.beginPath();ctx.rect(i*col,0,col,h);ctx.clip();
       const dot=(p,r,color)=>{
          ctx.beginPath();ctx.arc(p[0],p[1],r*unit,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
       };
       function line(start,end,weight,color){
          ctx.lineWidth=weight*unit;ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(start[0],start[1]);ctx.lineTo(end[0],end[1]);ctx.stroke();
       }
       ctx.shadowColor=tone;ctx.shadowBlur=8*unit;
       for(const [p,q] of bones)line(p,q,5,tone);
       ctx.shadowBlur=0;
       for(const [p,q] of bones){
         const brightness=Math.min(1,Math.max(.63,.91+(p[2]+q[2])*.22));
         line(p,q,7,'#1c182974');ctx.globalAlpha=brightness;
         line(p,q,4.5,tone);line(p,q,1.4,'#ffffffa0');ctx.globalAlpha=1;
       }
       for(const j of joints){dot(points[j],4.8,'#1a1826');dot(points[j],3.4,tone);dot(points[j],1.8,'#fff')}
       dot(points[15],12,tone);dot(points[15],8.2,'#18151e');dot(points[15],6,'#ffffff52');
       ctx.restore();
     });
   });
 };
})();
