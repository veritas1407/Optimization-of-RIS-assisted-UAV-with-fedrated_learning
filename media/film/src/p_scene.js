let OV=1;const ov=document.getElementById('ov');const el=(c,h,p={})=>{const d=document.createElement('div');d.className=c;d.innerHTML=h;Object.assign(d,p);ov.appendChild(d);return d};
const drones=TRAILS.map(drone);drones.forEach(d=>d.scale.setScalar(.98));
const paths=[0,1,2].map(k=>new T.CatmullRomCurve3([trace.start.pos[k],...trace.slots.map(s=>s.pos[k])].map(p=>w3(...p)),false,'centripetal'));
const NS=trace.slots.length,at=(k,s)=>paths[k].getPoint(clamp(s/NS));          // s in slots; hits every recorded slot-end position
const trails=paths.map((c,k)=>{const g=new T.TubeGeometry(c,480,.05,8),m=new T.Mesh(g,new T.MeshBasicMaterial({color:TRAILS[k].clone().multiplyScalar(.55),transparent:true,opacity:.95}));world.add(m);const L=c.getLengths(400);return{m,n:g.index.count,f:s=>{const u=clamp(s/NS)*400,i=Math.floor(u);return(i>=400?L[400]:lerp(L[i],L[i+1],u-i))/L[400]}}});
const cum=(()=>{let b=0,e=0;const r=[[0,0]];trace.slots.forEach(s=>{b+=s.bits_this_slot;e+=s.energy_this_slot_J;r.push([b,e])});return r})();
const live=s=>{const i=Math.min(NS-1,Math.floor(s)),u=clamp(s-i);return[lerp(cum[i][0],cum[i+1][0],u),lerp(cum[i][1],cum[i+1][1],u)]};
const LK=[0,1,2].map(()=>({d:beam('#57c7e6',.05),i:beam('#ffa726',.055),o:beam('#ffa726',.065)}));const bRed=beam('#ff4a3d',.075),bGone=beam('#ff4a3d',.04);
const cross=(()=>{const g=new T.Group();for(const a of[-1,1]){const m=new T.Mesh(new T.BoxGeometry(2.2,.24,.24),new T.MeshBasicMaterial({color:'#ff5a4a',depthTest:false}));m.rotation.z=a*Math.PI/4;m.renderOrder=9;g.add(m)}S.add(g);return g})();
const HS=23,HK=0,HSL=11,HT=11.6; // recorded link: sensor 23 -> panel -> drone 0 in the slot ending at t = 30 s
{const s=trace.slots[HSL];if(!s.uploads.some(u=>u.device===HS&&u.uav===HK&&u.via_ris))console.error('hero link error: not in trace')}
// first wall hit on the hero direct path
const wall=(()=>{const a=trace.devices[HS].xyz,p=trace.slots[HSL].pos[HK];let best=1;for(const b of trace.buildings){let lo=0,hi=1;for(const[q0,q1,m0,m1]of[[a[0],p[0],b.x0,b.x1],[a[1],p[1],b.y0,b.y1],[0,p[2],0,b.height_m]]){const d=q1-q0;let u=(m0-q0)/d,v=(m1-q0)/d;if(u>v)[u,v]=[v,u];lo=Math.max(lo,u);hi=Math.min(hi,v)}if(lo<hi)best=Math.min(best,lo)}return best})();
if(!(wall<1))console.error('error: hero link is not blocked');

// ---- bar scenes (zero-based, equal depth)
const BZ=300;function barScene(rows,scale,bx,wd){const g=new T.Group();g.position.set(0,0,BZ);S.add(g);const cols=rows.map((r,i)=>{const ge=new RoundedBoxGeometry(wd,1,wd,3,.05);ge.translate(0,.5,0);const m=new T.Mesh(ge,new T.MeshStandardMaterial({color:r.c,roughness:.42,metalness:.1,emissive:r.c,emissiveIntensity:r.hi?.32:.05}));m.position.x=(i-(rows.length-1)/2)*bx;g.add(m);
  return{...r,m,x:m.position.x,t:el('bl',`<b>${r.t}</b>`),n:el('bl bn',r.n)}});const ln=new T.Mesh(new T.BoxGeometry(bx*rows.length+.4,.014,.02),new T.MeshBasicMaterial({color:'#cfd3cf',transparent:true,opacity:.6}));g.add(ln);
 return{g,upd(t,t0,step,o){g.visible=o>0;cols.forEach((c,i)=>{const u=ss(0,1,(t-t0-i*step)/.9),h=Math.max(.001,c.v*scale*u);c.m.scale.y=h;c.m.visible=u>0;const oo=ss(.5,1,u)*o*OV;const a=proj(new T.Vector3(c.x,h,BZ+wd/2)),b=proj(new T.Vector3(c.x,0,BZ+wd/2));c.t.style.opacity=c.n.style.opacity=oo;c.t.style.left=a[0]+'px';c.t.style.top=(a[1]-86)+'px';c.n.style.left=b[0]+'px';c.n.style.top=(b[1]+22)+'px'})}}}

const barsA=barScene([{v:70,t:'70%',n:'No panel',c:'#7d8788'},{v:81,t:'81%',n:'With panel',c:'#ffa726',hi:1}],4.2/81,3.0,1.7);
const G=MATS;const barsB=barScene(G.map(r=>({v:r.g,t:'+'+Math.round(r.g+1e-6),n:r.n,c:'#ffa726',hi:1})),4.2/Math.max(...G.map(r=>r.g)),1.95,1.25);

// ---- federated learning city
const FX=-300,flG=new T.Group();flG.position.set(FX,0,0);S.add(flG);
const mk=(a,x,z,i)=>{const g=new T.Group();g.position.set(x,0,z);const pl=new T.Mesh(new RoundedBoxGeometry(5.6,.16,5.6,2,.06),new T.MeshStandardMaterial({color:'#18242a',roughness:.8,emissive:'#ffa726',emissiveIntensity:0}));g.add(pl);
 const ed=new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry(5.6,.17,5.6)),new T.LineBasicMaterial({color:'#6f8a90',transparent:true,opacity:.8}));g.add(ed);const k=5.2/500;
 for(const b of a.buildings){const m=new T.Mesh(new T.BoxGeometry((b.x1-b.x0)*k,b.height_m*k*1.8,(b.y1-b.y0)*k),new T.MeshStandardMaterial({color:'#8d989a',roughness:.7}));m.position.set(((b.x0+b.x1)/2-250)*k,b.height_m*k*.9+.08,(250-(b.y0+b.y1)/2)*k);g.add(m)}
 const r=new T.Mesh(new T.BoxGeometry(.42,.42,.06),new T.MeshStandardMaterial({color:'#ffa726',emissive:'#ffa726',emissiveIntensity:1}));r.position.set((a.ris_center[0]-250)*k,a.ris_center[2]*k*1.8+.35,(250-a.ris_center[1])*k);r.lookAt(r.position.clone().add(new T.Vector3(a.ris_normal[0],0,-a.ris_normal[1])));g.add(r);
 const ds=[0,1,2].map(j=>{const m=new T.Mesh(new T.OctahedronGeometry(.17),new T.MeshStandardMaterial({color:TRAILS[j],emissive:TRAILS[j],emissiveIntensity:.5}));g.add(m);return m});flG.add(g);return{g,pl,ed,ds,i}};
const tr=fl.areas.filter(a=>a.split==='train').map((a,i)=>mk(a,(i%3-1)*6.5,(Math.floor(i/3)-1.5)*6.5,i));
const te=fl.areas.filter(a=>a.split==='test_unseen').map((a,i)=>mk(a,(i%2-.5)*6.5+34,(Math.floor(i/2)-1.5)*6.5,i));
const hub=new T.Group();{const m=new T.Mesh(new T.IcosahedronGeometry(1.15,1),new T.MeshStandardMaterial({color:'#ffd08a',emissive:'#ffa726',emissiveIntensity:.8,wireframe:true}));const c=new T.Mesh(new T.IcosahedronGeometry(.62,3),new T.MeshStandardMaterial({color:'#fff1d6',emissive:'#ffb74d',emissiveIntensity:1.3}));hub.add(m,c);hub.position.set(0,8.6,-2);flG.add(hub)}
const ROUNDS=[[1,4,5,6,7,9],[1,2,3,8,9,11],[1,4,6,7,9,11]]; // areas drawn by v9/fedhet.py's sampler, seed 0
const pk=[...Array(24)].map(()=>{const m=new T.Mesh(new T.SphereGeometry(.2,16,12),new T.MeshBasicMaterial({color:'#ffc062'}));flG.add(m);return m});
const arc=(a,b,u)=>{const p=a.clone().lerp(b,u);p.y+=Math.sin(u*Math.PI)*1.6;return p};

// ---- captions
const C=(a,b,h)=>({a,b,e:el('cap',h)});
const caps=[C(0,5.2,'This panel bends radio around buildings'),C(5.5,11,'3 drones collect data<br>from 24 sensors'),C(11.3,14.9,'Buildings block<br>the direct signal'),C(15.1,19.6,'The panel gives it<br>another way out<span class="sub">A drone can now serve a courtyard sensor from 90% of the area, up from 3%.</span>'),
 C(19.9,30.2,'Flight paths learned by multi-agent AI'),C(30.6,35.2,'More data gets out of the courtyard<span class="sub">Share of the walled-in sensors\' data collected.</span>'),C(35.5,40.2,'The harder the wall, the more it helps<span class="sub">Extra courtyard data with the panel at 3.5 GHz 5G, in percentage points.</span>'),
 C(40.5,44.6,'12 city areas<br>learn together<span class="sub">They share model updates. Raw flight data stays home.</span>'),C(44.8,47.9,'It works in areas<br>it has never seen<span class="sub">7% better than each area learning alone.</span>'),C(48.2,99,'RIS-assisted drones with federated learning')];
const TAG=(h,p,a,lo)=>({p,a,lo,e:el('tag',lo?'<i style="margin:0 auto 10px"></i>'+h:h+'<i></i>')});
const tags=[TAG('Drones',()=>at(HK,HT).add(new T.Vector3(0,.4,0)),6.2),TAG('Reflecting panel',()=>Rc.clone().add(new T.Vector3(0,1.5,0)),7.1),TAG('6 sensors in a walled courtyard',()=>w3(452,160,2),8.0,1)];
const hud=el('','<div>Data<b class="num" id="hd"></b></div><div>Time<b class="num" id="ht"></b></div><div style="text-align:right">Bits per joule<b class="num" id="he"></b></div>',{id:'hud'});
const foot=el('','',{id:'foot'});const shade=el('','',{id:'shade'});
const end=el('','<div class="u">github.com/veritas1407/<br>Optimization-of-RIS-assisted-UAV-<br>with-fedrated_learning</div>Vibhu Bharadwaj and Pratyaksh Agrawal<br>Simulation study. Drones, sensors and panel are drawn larger than life.',{id:'end'});

// ---- cameras
const V=(x,y,z)=>new T.Vector3(x,y,z);const B=V(12,3,14); // courtyard block centre (world units)
const shots=[
 [0,[[0,V(4.6,7.3,5.2),V(11.6,6.35,14.9),46],[2.6,V(.4,9.0,.6),V(10.2,6.6,13.2),46],[5.4,V(-4.5,13.5,-9.5),V(6.6,6.8,9.2),46]]],
 [5.4,[[5.4,V(-21,20,-17),V(3.6,6.6,5.0),46],[11.2,V(-10.5,22.5,-19),V(4.6,6.0,5.4),46]]],
 [11.2,[[11.2,V(-15,18.5,-12),V(4.0,4.2,5.2),46],[15,V(-13.5,20,-15),V(4.0,5.3,5.0),46],[19.8,V(-9,21,-18.5),V(3.6,5.7,4.8),46]]],
 [19.8,[[19.8,V(-36,20,34),V(-10,5,12),46],[23,V(-24,21,33),V(-1,4.2,10),46],[26.5,V(-26,25,17),V(-2,6.5,3),46],[30.4,V(-13,23,11),V(11,8.0,-10),46]]],
 [30.4,[[30.4,V(1.4,3.6,BZ+17.2),V(0,2.7,BZ),40],[35.4,V(-1,3.4,BZ+16.6),V(0,2.7,BZ),40]]],
 [35.4,[[35.4,V(-1.4,3.4,BZ+17.2),V(0,2.7,BZ),40],[40.4,V(1,3.2,BZ+16.6),V(0,2.7,BZ),40]]],
 [40.4,[[40.4,V(FX+10,24,30),V(FX,5.6,.6),46],[44.7,V(FX-8,26,31),V(FX,5.4,.6),46]]],
 [44.7,[[44.7,V(FX+26,25,29),V(FX+34,5.6,.6),46],[48,V(FX+33,24.5,30),V(FX+34,5.6,.6),46]]],
 [48,[[48,V(-14,19,-17),V(4.4,1.6,4.6),46],[52,V(-19,20,-17),V(4.0,1.4,4.2),46]]]];
function camera(t){let sh=shots[0];for(const s of shots)if(t>=s[0])sh=s;const k=sh[1];let i=0;while(i<k.length-2&&t>k[i+1][0])i++;
 const a=k[i],b=k[i+1],u=clamp((t-a[0])/(b[0]-a[0]));const pre=k[Math.max(0,i-1)],post=k[Math.min(k.length-1,i+2)];
 const cr=(p0,p1,p2,p3,u)=>{const m1=p2.clone().sub(p0).multiplyScalar(i>0?.5:1),m2=p3.clone().sub(p1).multiplyScalar(i<k.length-2?.5:1),u2=u*u,u3=u2*u;return p1.clone().multiplyScalar(2*u3-3*u2+1).add(m1.multiplyScalar(u3-2*u2+u)).add(p2.clone().multiplyScalar(-2*u3+3*u2)).add(m2.multiplyScalar(u3-u2))};
 cam.position.copy(cr(pre[1],a[1],b[1],post[1],u));const tg=cr(pre[2],a[2],b[2],post[2],u);
 cam.position.x+=.05*Math.sin(t*1.1)+.03*Math.sin(t*2.3);cam.position.y+=.04*Math.sin(t*1.4+1);cam.lookAt(tg);cam.fov=a[3]*(W>H?.72:1);cam.updateProjectionMatrix();cam.updateMatrixWorld()}
const proj=v=>{const p=v.clone().project(cam);return[(p.x*.5+.5)*W,(-p.y*.5+.5)*H]};

