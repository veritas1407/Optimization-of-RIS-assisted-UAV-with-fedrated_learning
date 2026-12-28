window.renderAt=(t,opt={})=>{OV=opt.clean?0:1;
 const s1=t<5.4,s2=t>=5.4&&t<11.2,s3=t>=11.2&&t<19.8,s4=t>=19.8&&t<30.4,bA=t>=30.4&&t<35.4,bB=t>=35.4&&t<40.4,fA=t>=40.4&&t<48,s9=t>=48;
 const inW=s1||s2||s3||s4||s9;world.visible=inW;flG.visible=fA;floor.position.y=0;
 const F=s4?clamp((t-20.5)/8.6)*NS:HT;const slot=Math.min(NS-1,Math.floor(F)),su=F-slot;
 // buildings turn to glass while the blocked link is explained
 const gl=s3?lerp(1,.34,ss(11.2,11.9,t)):s2?.8:s4?.72:s1||s9?.94:1;blocks.forEach(m=>{m.userData.ms.forEach(q=>{q.opacity=gl;q.depthWrite=gl>.6});m.userData.e.material.opacity=lerp(.95,.4,gl)});
 // drones
 drones.forEach((g,k)=>{g.visible=inW&&(!s3||k===HK);const p=at(k,F),a=at(k,Math.max(0,F-.25)),b=at(k,Math.min(NS,F+.25)),v=b.sub(a);g.position.copy(p);g.position.y+=.06*Math.sin(t*1.7+k*2.1);
  const mv=s4&&F>0&&F<NS;g.rotation.y=mv&&v.length()>.05?Math.atan2(v.x,v.z):[2.4,2.0,2.8][k]+.08*Math.sin(t*.6+k);const bd=g.userData.b;bd.rotation.x=(mv?clamp(v.length()*.11,0,.32):0)+.02*Math.sin(t*2.1+k);bd.rotation.z=.02*Math.cos(t*1.9+k);g.userData.discs.forEach((d,j)=>d.rotation.z=(j%2?1:-1)*t*9.7+j)});
 trails.forEach(o=>{o.m.visible=s4;o.m.geometry.setDrawRange(0,Math.floor(o.n*o.f(F)/48)*48)});
 // sensors: awake window and data left come from the trace
 const T_=F*trace.slot_s;sens.forEach((g,i)=>{const{s,ring,d}=g.userData;const aw=s4?(T_>=d.awake_from_s&&T_<d.awake_until_s?1:.12):1,he=s3?(i===HS?1.3:.15):1,k=aw*he;const ph=(t*.55+i*.377)%1;ring.scale.setScalar(.3+ph*1.9);ring.material.opacity=.6*(1-ph)*k;s.material.emissiveIntensity=k*(1.3+1.1*Math.exp(-ph*5))});
 // links
 [bRed,bGone,...LK.flatMap(l=>[l.d,l.i,l.o])].forEach(b=>b.visible=false);cross.visible=false;const P=drones.map(d=>d.position.clone().add(new T.Vector3(0,-.2,0))),tt=t*1.5;
 let pat=randPat,tk=.75,am=0;const link=(l,i,k,via,o)=>{if(via){setBeam(l.i,tip(i),Rc,1.1*o,tt);setBeam(l.o,Rc,P[k],1.2*o,tt)}else setBeam(l.d,tip(i),P[k],.95*o,tt)};
 steer(P[HK]);
 if(s1){const g=ss(.0,1.6,t);pat=t<.25?randPat:phasePat(tip(HS),P[HK]);tk=1;am=.8;gu.uFront.value=8+t*11;setBeam(LK[0].o,Rc,P[HK],1.2*ss(.5,1,t),tt,ss(.5,1.3,t))}
 else if(s2){tk=.9;pat=phasePat(tip(HS),P[HK]);am=.7;gu.uFront.value=99;trace.slots[HSL].uploads.forEach((u,j)=>link(LK[j],u.device,u.uav,u.via_ris,.8))}
 else if(s3){const a=tip(HS),b=P[HK],hit=a.clone().lerp(b,wall),r=ss(15,15.5,t);setBeam(bRed,a,hit,1.7*ss(11.5,11.9,t)*(1-r*.8),tt,ss(11.5,12.2,t));if(t>12.1&&r<.9)setBeam(bGone,hit,b,.22*ss(12.1,12.6,t)*(1-r),0,1);cross.visible=t>12.1&&r<.9;cross.position.copy(hit);cross.quaternion.copy(cam.quaternion);cross.scale.setScalar(ss(12.1,12.4,t)*(1-r)+.001);
  setBeam(LK[0].i,a,Rc,1.4*ss(15.1,15.3,t),tt,ss(15.1,15.7,t));setBeam(LK[0].o,Rc,b,1.5*ss(15.7,15.9,t),tt,ss(15.7,16.4,t));am=.85*ss(15.7,16.3,t);gu.uFront.value=2+Math.max(0,t-15.7)*14;pat=t>15.5?phasePat(a,b):randPat;tk=lerp(.16,1.05,ss(15.1,15.6,t))}
 else if(s4&&F>0&&F<NS){const o=win(su,0,1,.12);const up=trace.slots[slot].uploads;up.forEach((u,j)=>link(LK[j],u.device,u.uav,u.via_ris,o));const r=up.find(u=>u.via_ris);tk=r?1.05:.2;if(r){pat=phasePat(tip(r.device),P[r.uav]);steer(P[r.uav]);am=.8*o}gu.uFront.value=99}
 else if(s9){tk=1;pat=phasePat(tip(HS),P[HK]);am=1;gu.uFront.value=99;trace.slots[HSL].uploads.forEach((u,j)=>link(LK[j],u.device,u.uav,u.via_ris,.9))}
 if(inW)setTiles(pat,tk,t);gu.uA.value=am;sheet.visible=inW&&am>.01;gu.uT.value=t*5.4;
 // federated rounds
 pk.forEach(p=>p.visible=false);if(fA){const R0=41.0,RL=1.2,ri=Math.floor((t-R0)/RL),ru=(t-R0)/RL-ri,act=ri>=0&&ri<3?ROUNDS[ri]:[];hub.rotation.y=t*.7;hub.position.x=lerp(0,34,ss(44.3,45.2,t));const hp=hub.position;
  tr.forEach((q,i)=>{const on=act.includes(i);q.pl.material.emissiveIntensity=on?.13*win(ru,0,1,.18):0;q.ed.material.color.set(on?'#ffc062':'#6f8a90')});
  act.forEach((i,j)=>{const a=tr[i].g.position.clone().setY(.6);const u=(ru-.42)/.5;if(u>0&&u<1){pk[j].visible=true;pk[j].material.color.set('#ffc062');pk[j].position.copy(arc(a,hp,ss(0,1,u)))}const d=ru/.36;if(d>0&&d<1){pk[j+12].visible=true;pk[j+12].material.color.set('#8fe3ff');pk[j+12].position.copy(arc(hp,a,ss(0,1,d)))}});
  te.forEach((q,i)=>{const u=(t-45.3-i*.1)/.8;if(u>0&&u<1){pk[i].visible=true;pk[i].material.color.set('#8fe3ff');pk[i].position.copy(arc(hp,q.g.position.clone().setY(.5),ss(0,1,u)))}const on=ss(.9,1.4,u);q.pl.material.emissive.set('#4fd1c0');q.pl.material.emissiveIntensity=.2*on;q.ed.material.color.set(on>.5?'#8ff0e2':'#4a5c61')});
  [...tr,...te].forEach((q,i)=>q.ds.forEach((m,j)=>{const a=t*.9+j*2.1+i;m.position.set(Math.cos(a)*(1.3+.3*j),1.35,Math.sin(a*.9)*1.5);m.rotation.y=t}))}
 camera(t);
 barsA.upd(t,30.9,.6,bA?1-ss(35.1,35.4,t):0);barsB.upd(t,35.9,.35,bB?1-ss(40.1,40.4,t):0);
 caps.forEach((c,i)=>{const o=(i==0?1-ss(4.8,5.2,t):win(t,c.a,c.b,.4))*OV;c.e.style.opacity=o;c.e.style.transform=`translateY(${i?(1-ss(c.a,c.a+.6,t))*26:0}px)`});
 tags.forEach(g=>{const o=win(t,g.a,10.9,.35)*OV;const[x,y]=proj(g.p());g.e.style.opacity=o;g.e.style.left=clamp(x,g.lo?290:170,W-(g.lo?290:170))+'px';g.e.style.top=y+'px';if(g.lo)g.e.style.transform='translate(-50%,0)'});
 foot.textContent=bA?'Simulated. Mean of 5 training runs, each flown on the same 100 test missions.':bB?FOOTB:t<44.7?'Lit areas train in this round. Simulated.':'Bits per joule on 8 unseen areas. Simulated, mean of 5 training runs.';foot.style.opacity=(bA?win(t,31.6,35.2,.4):bB?win(t,36.6,40.2,.4):fA?win(t,41.2,47.9,.4):0)*OV;
 end.style.opacity=ss(48.8,49.4,t)*OV;shade.style.opacity=Math.max(ss(48.5,49.2,t),fA?.6*win(t,40.8,47.95,.4):0)*OV;
 hud.style.opacity=win(t,20.2,30.1,.4)*OV;if(s4){const[b,e]=live(F);document.getElementById('hd').textContent=(b/8e6).toFixed(1)+' MB';document.getElementById('ht').textContent=Math.round(T_)+' s';document.getElementById('he').textContent=e>0?Math.round(b/e).toLocaleString('en-US'):'0'}
 composer.render()};
window.DUR=DUR;document.fonts.ready.then(async()=>{await Promise.all([400,500,600].map(w=>document.fonts.load(w+' 40px "Space Grotesk"')));window.renderAt(+(Q.get('t')||0));window.READY=1;if(Q.has('play')){const s=performance.now();(function f(){renderAt(((performance.now()-s)/1000)%DUR);requestAnimationFrame(f)})()}});
