window.renderAt=(t,opt={})=>{OV=opt.clean?0:1;
 const s1=t<5.4,s2=t>=5.4&&t<11.2,s3=t>=11.2&&t<16.8,s4=t>=16.8&&t<26.1,s6=t>=26.1&&t<38.8,sB=t>=38.8&&t<44.4,sC=t>=44.4&&t<49.4,s9=t>=49.4;
 const inW=!(sB||sC);world.visible=inW;tileG.visible=sC;S.fog.density=sC?.02:sB?0:.0135;
 // mission time in slots: each scene shows a stretch of the same recorded flight
 const F=s1?12+t*.5:s2?0:s3?(t-11.6)*1.05:s4?HT:s6?clamp((t-26.8)/10.6)*NS:30+(t-49.4)*.5;const P=s4?P0:PW,M=s4?M0:MW,Fc=clamp(F,0,NS),slot=Math.min(NS-1,Math.floor(Fc)),su=Fc-slot;
 const gl=s4?lerp(1,.4,ss(17,17.8,t)):1;town.material.opacity=gl;town.material.depthWrite=gl>.7;town.userData.e.material.opacity=lerp(.75,.34,ss(.4,1,gl));
 const on=s1?Math.pow(1-ss(1.3,2.7,t),2):0;town.material.userData.lit&&(town.material.userData.lit.value=.012+.4*on);far.material.userData.lit&&(far.material.userData.lit.value=.006+.3*on);
 drones.forEach((g,k)=>{g.visible=inW&&!s1&&!s2&&(!s4||k===HK);const p=s4?hB.clone():at(P,k,Fc),a=at(P,k,Math.max(0,Fc-.25)),b=at(P,k,Math.min(NS,Fc+.25)),v=b.sub(a);g.position.copy(p);g.position.y+=.06*Math.sin(t*1.7+k*2.1);
  const mv=!s4&&Fc>0&&Fc<NS;if(mv&&v.length()>.04)g.userData.ry=Math.atan2(v.x,v.z);g.rotation.y=(mv?g.userData.ry??[2.4,2,2.8][k]:[2.4,2,2.8][k])+.06*Math.sin(t*.6+k);const bd=g.userData.b;bd.rotation.x=(mv?clamp(v.length()*.11,0,.32):0)+.02*Math.sin(t*2.1+k);bd.rotation.z=.02*Math.cos(t*1.9+k);g.userData.discs.forEach((d,j)=>d.rotation.z=(j%2?1:-1)*t*9.7+j)});
 trails.forEach(o=>{o.m.visible=s6||s9||s3;o.m.geometry.setDrawRange(0,Math.floor(o.n*o.f(Fc)/36)*36);o.m.material.opacity=s1?.5:.95});
 const T_=Fc*MW.slot_s,left=Fc>0?M.t[slot].left:M.t[0].left.map(()=>1);
 sens.forEach((g,i)=>{const{s,ring}=g.userData,live=s6||s9;const aw=live?(T_>=MW.w0[i]&&T_<MW.w1[i]?1:.35):1,he=s4?(i===HS?1.3:.2):1,empty=live&&left[i]<.002;const k=aw*he*(empty?.25:1),ph=(t*.5+i*.377)%1;
  ring.scale.setScalar(.3+ph*(s2&&i===HS?3.2:1.9));ring.material.opacity=.6*(1-ph)*k;s.material.emissive.copy(empty?MINT:AMBER);s.material.emissiveIntensity=(empty?.9:k*(1.4+1.1*Math.exp(-ph*5)));g.userData.k=empty?.35:k});
 const showB=s6||s9||s3;boxes.forEach((g,i)=>{g.visible=showB;const ph=(t*.45+i*.31)%1;g.userData.ring.scale.setScalar(.6+ph*2.2);g.userData.ring.material.opacity=.5*(1-ph);g.scale.setScalar(s6?1+.5*win(t,26.9,30.4,.5)*(i===BH?1:0):1)});
 // links of this slot
 LK.forEach(l=>l.a.visible=l.m.visible=false);bRed.visible=bGone.visible=cross.visible=false;const tt=t*1.5,top=k=>drones[k].position.clone().add(V(0,-.2,0)),bx=i=>boxes[i].position.clone().add(V(0,1.1*boxes[i].scale.y,0));
 if((s6||s3||s9)&&Fc>0&&Fc<NS){const o=win(su,0,1,.14);M.t[slot].link.forEach(([a,b],j)=>{const l=LK[j];if(!l)return;const q=a>=1000||b>=1000?l.m:l.a;setBeam(q,a>=1000?bx(a-1000):tip(a),b>=1000?bx(b-1000):top(b),(a>=1000?1.25:.95)*o*(s9?.5:1),tt)})}
 RAY.forEach(r=>{r.segs.forEach(s=>s.m.visible=false);r.hits.forEach(h=>h.visible=false)});
 if(s4){const a=tip(HS),b=top(HK),hit=a.clone().lerp(b,wall),r=ss(20.9,21.4,t);setBeam(bRed,a,hit,1.7*ss(17.6,18,t)*(1-r),tt,ss(17.6,18.2,t));if(t>18.1&&r<.95)setBeam(bGone,hit,b,.3*ss(18.1,18.6,t)*(1-r),0,1);
  cross.visible=t>18.1&&r<.95;cross.position.copy(hit);cross.quaternion.copy(cam.quaternion);cross.scale.setScalar(.8*ss(18.1,18.4,t)*(1-r)+.001);
  RAY.forEach(r=>{let d=Math.max(0,t-21.5-r.at)*17;r.segs.forEach((s,j)=>{if(d>0){setBeam(s.m,s.a,j===r.segs.length-1?b:s.b,r.o*1.15,tt+j,clamp(d/r.L[j]));d-=r.L[j];if(r.hits[j]&&d>0){r.hits[j].visible=true;r.hits[j].scale.setScalar(1+2.2*Math.exp(-d*.22))}}})})}
 // lights the water reflects
 let n=0;const put=(p,c,k)=>{if(n<NL){lp[n].copy(p);lc[n].set(c.r*k,c.g*k,c.b*k);n++}};if(inW){sens.forEach((g,i)=>put(tip(i),AMBER,1.5*g.userData.k));if(showB)boxes.forEach(g=>put(g.position.clone().add(V(0,.3,0)),MINT,1.5));drones.forEach((d,k)=>d.visible&&put(d.position,TRAILS[k],.55))}for(;n<NL;n++)lc[n].set(0,0,0);wu.uT.value=t;
 camera(t);if(inW){setRain(t);rain.material.opacity=s6?.09:.19}
 bars(t,sB?1-ss(44.05,44.4,t):0);
 tiles.forEach(q=>{const[x,y,z]=proj(V(FX+q.x*7.1,0,-q.r*8.4+8+3.5));const o=sC&&z<1&&y>400&&y<H+20?ss(400,520,y)*ss(40,90,Math.min(x,W-x)-q.e.offsetWidth/2+40)*win(t,44.5,49.3,.35)*OV:0;q.e.style.opacity=o;q.e.style.left=x+'px';q.e.style.top=(y+44)+'px'});
 caps.forEach((c,i)=>{const o=(i==0?1-ss(4.8,5.2,t):win(t,c.a,c.b,.4))*OV;c.e.style.opacity=o;c.e.style.transform=`translateY(${i?(1-ss(c.a,c.a+.6,t))*26:0}px)`});
 tags.forEach(g=>{const o=win(t,g.a,g.b,.35)*OV;g.e.style.opacity=o;if(o<=0)return;const[x,y]=proj(g.p()),w=g.e.offsetWidth/2+30;g.e.style.left=clamp(x,w,W-w)+'px';g.e.style.top=y+'px'});
 foot.textContent=sB?'Simulated. 8 sensor layouts, 20 flights each, signals judged by a ray tracer.':s4?'Paths computed with Sionna RT for one sensor and one drone.':'';foot.style.opacity=(sB?win(t,40.6,44.2,.4):s4?win(t,22,26,.4):0)*OV;
 topS.style.opacity=(sB||s1?0:.9)*OV;end.style.opacity=ss(50.1,50.7,t)*OV;shade.style.opacity=Math.max(ss(49.8,50.5,t),s4?.5*win(t,21.8,26.05,.4):0,s6?.55*win(t,26.3,38.75,.4):0)*OV;
 hud.style.opacity=win(t,26.6,38.6,.4)*OV;if(s6){const a=slot?MW.t[slot-1].got:0;document.getElementById('hd').textContent=Math.round(100*lerp(a,MW.t[slot].got,Fc>=NS?1:su))+'%';document.getElementById('hs').textContent=(Fc>0?left.filter(x=>x<.002).length:0)+' of '+sens.length;document.getElementById('ht').textContent=Math.round(T_)+' s'}
 composer.render()};
window.DUR=DUR;document.fonts.ready.then(async()=>{await Promise.all([400,500,600].map(w=>document.fonts.load(w+' 40px "Space Grotesk"')));window.renderAt(+(Q.get('t')||0));window.READY=1;if(Q.has('play')){const s=performance.now();(function f(){renderAt(((performance.now()-s)/1000)%DUR);requestAnimationFrame(f)})()}});
