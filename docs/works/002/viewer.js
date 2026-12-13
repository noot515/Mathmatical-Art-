'use strict';
(() => {
  const $=id=>document.getElementById(id);
  const cv=$('river'), ctx=cv.getContext('2d'), status=$('status');
  const names={spiral:'Twin spiral',rings:'Concentric rings',petals:'Eight petals'};
  let summary,data,version=0,queued=false,playing=false,last=0,az=.65,el=.42,zoom=1,drag=null,viewTime=1;
  let W=800,H=500,scale=1;
  const palette=[[61,78,172],[53,156,186],[101,223,210],[240,207,138],[244,155,155]];
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  function color(u,alpha){
    const x=clamp(u,0,1)*(palette.length-1),i=Math.min(palette.length-2,Math.floor(x)),f=x-i;
    const a=palette[i],b=palette[i+1];
    return 'rgba('+a.map((v,j)=>Math.round(v+(b[j]-v)*f)).join(',')+','+alpha+')';
  }
  function decode(b64,expected,scale){
    const s=atob(b64); if(s.length!==expected*2)throw Error('Export shape mismatch');
    const buf=new Uint8Array(s.length);
    for(let i=0;i<s.length;i++)buf[i]=s.charCodeAt(i);
    const dv=new DataView(buf.buffer),x=new Float32Array(expected);
    for(let i=0;i<expected;i++)x[i]=dv.getInt16(i*2,true)/scale;
    return x;
  }
  function schedule(){if(!queued){queued=true;requestAnimationFrame(frame);}}
  function size(){
    const rect=cv.getBoundingClientRect();W=Math.max(1,rect.width);H=Math.max(1,rect.height);
    const dpr=Math.min(2,devicePixelRatio||1);cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);schedule();
  }
  function project(x,y,t){
    const ca=Math.cos(az),sa=Math.sin(az),ce=Math.cos(el),se=Math.sin(el);
    const a=ca*x-sa*y,b=sa*x+ca*y,z=(t-.5)*5.8;
    if($('mode').value==='slice')return [W*.5+scale*x,H*.5-scale*y];
    return [W*.5+scale*a,H*.5+scale*(b*se-z*ce)];
  }
  function metricValue(i,j,metric){
    const f=data.frames,idx=i*f+j;
    if(metric==='density')return data.log[idx];
    if(metric==='expansion')return data.log[i*f]-data.log[idx];
    if(metric==='time')return j/(f-1);
    const a=i*f+Math.max(0,j-1),b=i*f+Math.min(f-1,j+1);
    return Math.hypot(data.pos[2*b]-data.pos[2*a],data.pos[2*b+1]-data.pos[2*a+1])*(f-1)/(b-a);
  }
  function bounds(metric){
    if(metric==='time')return [0,1];
    const a=[];for(let i=0;i<data.particles;i+=3)for(let j=0;j<data.frames;j+=2)a.push(metricValue(i,j,metric));
    a.sort((a,b)=>a-b);return [a[Math.floor(.03*(a.length-1))],a[Math.floor(.97*(a.length-1))]];
  }
  function updateLegend(){
    if(!data)return;
    const m=$('metric').value,[lo,hi]=data.ranges[m];
    const labels={density:'Estimated log density',speed:'Speed (units / time)',expansion:'Estimated log area expansion',time:'Time'};
    $('legend').textContent=labels[m]+' · '+lo.toFixed(2)+' → '+hi.toFixed(2)+(m==='time'?'':' (3rd–97th percentile color limits)');
  }
  function draw(){
    if(!data||cv.hidden)return;
    const f=data.frames,n=clamp(Number($('count').value),1,data.particles),mode=$('mode').value,m=$('metric').value;
    const [lo,hi]=data.ranges[m],norm=v=>(v-lo)/Math.max(1e-8,hi-lo);
    scale=Math.min(W/9.6,H/9.0)*zoom*(mode==='slice'?1.35:1);
    const bg=ctx.createRadialGradient(W*.5,H*.46,0,W*.5,H*.46,Math.max(W,H)*.7);
    bg.addColorStop(0,'#111d2d');bg.addColorStop(1,'#070b13');ctx.fillStyle=bg;ctx.fillRect(0,0,W,H);
    const z=viewTime,idx=Math.floor(z*(f-1)),frac=z*(f-1)-idx;
    const line=(a,b,style,width=1)=>{ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.strokeStyle=style;ctx.lineWidth=width;ctx.stroke();};
    function plane(t){
      for(let k=-3;k<=3;k++){
        line(project(k,-3,t),project(k,3,t),'rgba(130,164,190,.10)');
        line(project(-3,k,t),project(3,k,t),'rgba(130,164,190,.10)');
      }
      line(project(-3,0,t),project(3,0,t),'rgba(160,194,220,.20)');
      line(project(0,-3,t),project(0,3,t),'rgba(160,194,220,.20)');
    }
    if(mode==='trails'){
      plane(0);plane(1);if(z>0&&z<1)plane(z);
      for(const x of [-3,3])for(const y of [-3,3])line(project(x,y,0),project(x,y,1),'rgba(130,164,190,.13)');
      ctx.fillStyle='#90a6be';ctx.font='11px monospace';
      for(const t of [0,1]){const p=project(-3,-3,t);ctx.fillText('t = '+t,p[0]+5,p[1]-5);}
    }else plane(z);
    function point(p,r,fill){ctx.beginPath();ctx.arc(p[0],p[1],r,0,Math.PI*2);ctx.fillStyle=fill;ctx.fill();}
    if($('reference').checked&&(mode==='trails'||z>.97)){
      for(let i=0;i<data.particles;i+=2)point(project(data.ref[2*i],data.ref[2*i+1],1),1.35,'rgba(218,227,237,.40)');
    }
    const points=[];
    // Fixed order, deterministic particle subset. Batch segment paths by color for efficient Canvas rendering.
    if(mode==='trails'){
      const bins=32;
      const segments=Array.from({length:bins},()=>[]);
      for(let i=0;i<n;i++){
        let a=project(data.pos[2*i*f],data.pos[2*i*f+1],0);
        for(let j=1;j<=idx;j++){
          const k=i*f+j,b=project(data.pos[2*k],data.pos[2*k+1],j/(f-1));
          const c=clamp(Math.floor(norm(metricValue(i,j,m))*bins),0,bins-1);
          segments[c].push(a[0],a[1],b[0],b[1]);a=b;
        }
        if(frac>0&&idx<f-1){
          const k=i*f+idx,x=data.pos[2*k]*(1-frac)+data.pos[2*k+2]*frac,y=data.pos[2*k+1]*(1-frac)+data.pos[2*k+3]*frac;
          const b=project(x,y,z),c=clamp(Math.floor(norm(metricValue(i,idx,m))*bins),0,bins-1);
          segments[c].push(a[0],a[1],b[0],b[1]);
        }
      }
      ctx.lineWidth=.95;ctx.lineCap='round';
      for(let c=0;c<bins;c++){
        const s=segments[c];ctx.beginPath();
        for(let k=0;k<s.length;k+=4){ctx.moveTo(s[k],s[k+1]);ctx.lineTo(s[k+2],s[k+3]);}
        ctx.strokeStyle=color((c+.5)/bins,.19);ctx.stroke();
      }
    }
    for(let i=0;i<n;i++){
      const k=i*f+idx,l=i*f+Math.min(f-1,idx+1);
      const x=data.pos[k*2]*(1-frac)+data.pos[l*2]*frac,y=data.pos[k*2+1]*(1-frac)+data.pos[l*2+1]*frac;
      points.push([project(x,y,z),norm(metricValue(i,idx,m))]);
    }
    for(const [p,c] of points)point(p,mode==='slice'?2.1:1.65,color(c,.88));
    $('time-value').textContent=z.toFixed(2);$('count-value').textContent=String(n);
    $('scene-info').textContent=n+' particles · t = '+z.toFixed(2);
    $('hint').textContent=mode==='trails'?'Drag to orbit · scroll to zoom':'Time slider changes the cross-section';
  }
  function frame(now){
    queued=false;const dt=last?Math.min(50,now-last):0;last=now;
    if(playing){viewTime=(viewTime+dt/10000)%1;$('time').value=Math.round(viewTime*1000);}
    if($('orbit').checked)az+=dt*.00025;
    draw();if(playing||$('orbit').checked)schedule();else last=0;
  }
  async function load(){
    const token=++version,name=$('target').value;
    playing=false;$('play').setAttribute('aria-pressed','false');$('play').textContent='Play';
    status.hidden=false;status.textContent='Loading and validating '+names[name]+'…';cv.hidden=true;$('overlay').hidden=true;$('hint').hidden=true;$('metrics').hidden=true;data=null;
    try{
      if(!summary){const r=await fetch('summary.json');if(!r.ok)throw Error('summary.json: HTTP '+r.status);summary=await r.json();}
      const info=summary.targets.find(t=>t.name===name);
      if(!info)throw Error('Target not found in summary');
      const r=await fetch(name+'.json.gz');if(!r.ok)throw Error('Data: HTTP '+r.status);
      const raw=await r.arrayBuffer();
      if(globalThis.crypto?.subtle){
        const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',raw)),b=>b.toString(16).padStart(2,'0')).join('');
        if(hash!==info.sha256)throw Error('Data SHA-256 mismatch');
      }
      if(!globalThis.DecompressionStream)throw Error('This browser does not support gzip decompression. Use a current Firefox or Chromium browser.');
      const d=JSON.parse(await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).text());
      if(d.schema!==1||d.target!==name||d.particles!==summary.particles||d.frames!==summary.frames||d.position_scale<=0||d.log_density_scale<=0)throw Error('Invalid export metadata');
      const f=d.frames,n=d.particles;
      const parsed={frames:f,particles:n,pos:decode(d.positions,n*f*2,d.position_scale),log:decode(d.log_density,n*f,d.log_density_scale),ref:decode(d.reference,n*2,d.position_scale),ranges:{}};
      if(token!==version)return;
      data=parsed;for(const m of ['density','speed','expansion','time'])data.ranges[m]=bounds(m);
      $('count').max=n;$('count').value=n;viewTime=1;$('time').value=1000;
      $('scene-title').textContent=names[name];$('baseline').textContent=info.baseline_sw1.toFixed(3);$('generated').textContent=info.generated_sw1.toFixed(3);$('floor').textContent=info.target_sampling_sw1.toFixed(3);$('refine').textContent=info.integration_refinement_mean_l2.toExponential(2);
      $('provenance').textContent=summary.training_steps.toLocaleString()+' training updates · '+summary.particles+' paths per target · '+summary.frames+' time samples · device '+summary.device+' · seed '+summary.seed+'.';
      status.hidden=true;cv.hidden=false;$('overlay').hidden=false;$('hint').hidden=false;$('metrics').hidden=false;updateLegend();size();
    }catch(e){if(token===version){status.textContent='Unable to load exhibit: '+e.message;cv.hidden=true;}}
  }
  $('target').addEventListener('change',load);
  for(const id of ['metric','mode','reference','count'])$(id).addEventListener('input',()=>{updateLegend();schedule();});
  $('time').addEventListener('input',()=>{viewTime=Number($('time').value)/1000;schedule();});
  $('play').addEventListener('click',()=>{playing=!playing;if(playing&&viewTime>=1)viewTime=0;$('play').setAttribute('aria-pressed',String(playing));$('play').textContent=playing?'Pause':'Play';schedule();});
  $('orbit').addEventListener('change',schedule);
  $('reset').addEventListener('click',()=>{az=.65;el=.42;zoom=1;schedule();});
  cv.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId);});
  cv.addEventListener('pointermove',e=>{if(drag){az+=(e.clientX-drag[0])*.009;el=clamp(el+(e.clientY-drag[1])*.007,-1.25,1.25);drag=[e.clientX,e.clientY];schedule();}});
  for(const ev of ['pointerup','pointercancel','lostpointercapture'])cv.addEventListener(ev,()=>{drag=null;});
  cv.addEventListener('wheel',e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.55,2.8);schedule();},{passive:false});
  cv.addEventListener('keydown',e=>{const moves={ArrowLeft:()=>az-=.1,ArrowRight:()=>az+=.1,ArrowUp:()=>el=clamp(el-.1,-1.25,1.25),ArrowDown:()=>el=clamp(el+.1,-1.25,1.25),'+':()=>zoom=clamp(zoom*1.1,.55,2.8),'=':()=>zoom=clamp(zoom*1.1,.55,2.8),'-':()=>zoom=clamp(zoom/1.1,.55,2.8)};if(moves[e.key]){e.preventDefault();moves[e.key]();schedule();}});
  $('save').addEventListener('click',()=>{if(!data)return;draw();cv.toBlob(blob=>{if(!blob)return;const u=URL.createObjectURL(blob),a=document.createElement('a');a.href=u;a.download='probability-rivers-'+$('target').value+'.png';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);});});
  new ResizeObserver(()=>{if(!cv.hidden)size();}).observe(cv);load();
})();