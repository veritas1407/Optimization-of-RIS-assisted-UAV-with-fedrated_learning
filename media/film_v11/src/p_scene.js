let OV=1;const ov=document.getElementById('ov');const el=(c,h,p={})=>{const d=document.createElement('div');d.className=c;d.innerHTML=h;Object.assign(d,p);ov.appendChild(d);return d};
const MW=mission.with,M0=mission.without,NS=MW.t.length;
const drones=TRAILS.map(drone);drones.forEach(d=>d.scale.setScalar(.92));
const mkPaths=M=>[0,1,2].map(k=>new T.CatmullRomCurve3([M.start[k],...M.t.map(s=>s.pos[k])].map((p,i,a)=>i&&a[i-1].join()===p.join()?w3(p[0]+.01*i%.1,p[1],p[2]+.001*i):w3(...p)),false,'centripetal'));
const PW=mkPaths(MW),P0=mkPaths(M0),at=(P,k,s)=>P[k].getPoint(clamp(s/NS));
const trails=PW.map((c,k)=>{const g=new T.TubeGeometry(c,640,.055,6),m=new T.Mesh(g,new T.MeshBasicMaterial({color:TRAILS[k].clone().multiplyScalar(.5),transparent:true,opacity:.95}));world.add(m);const L=c.getLengths(400);return{m,n:g.index.count,f:s=>{const u=clamp(s/NS)*400,i=Math.floor(u);return(i>=400?L[400]:lerp(L[i],L[i+1],u-i))/L[400]}}});
// sensors: a buoy-like post with a light, drawn larger than life
const darkM=new T.MeshStandardMaterial({color:'#1a2126',metalness:.75,roughness:.38});
const ringG=new T.RingGeometry(.965,1,64);
const sens=MW.sensors.map((p,i)=>{const g=new T.Group();g.position.copy(w3(p[0],p[1],0));
 const b=new T.Mesh(new RoundedBoxGeometry(.42,.34,.42,3,.08),new T.MeshStandardMaterial({color:'#c9c6bd',roughness:.5}));b.position.y=.28;g.add(b);
 const q=new T.Mesh(new T.CylinderGeometry(.03,.035,.8,8),darkM);q.position.y=.8;g.add(q);
 const s=new T.Mesh(new T.SphereGeometry(.15,18,14),new T.MeshStandardMaterial({color:'#332512',emissive:AMBER,emissiveIntensity:1}));s.position.y=1.28;g.add(s);
 const ring=new T.Mesh(ringG,new T.MeshBasicMaterial({color:AMBER,transparent:true,opacity:0,side:T.DoubleSide,blending:T.AdditiveBlending,depthWrite:false}));ring.rotation.x=-Math.PI/2;ring.position.y=.2;g.add(ring);
 g.userData={s,ring};world.add(g);return g});
const tip=i=>sens[i].position.clone().add(V(0,1.28,0));
// battery boxes on the walls, at the places the search chose
const boxes=MW.boxes.map(b=>{const g=new T.Group();g.position.copy(w3(b.x,b.y,b.z));
 g.add(new T.Mesh(new RoundedBoxGeometry(.95,.95,.95,4,.14),new T.MeshStandardMaterial({color:'#dfe9e6',roughness:.35,metalness:.1})));
 const st=new T.MeshStandardMaterial({color:'#0d3b34',emissive:MINT,emissiveIntensity:1});for(const y of[-.2,.2]){const m=new T.Mesh(new T.BoxGeometry(.98,.09,.98),st);m.position.y=y;g.add(m)}
 const a=new T.Mesh(new T.CylinderGeometry(.03,.03,.7,8),darkM);a.position.y=.8;g.add(a);const l=new T.Mesh(new T.SphereGeometry(.1,14,10),st);l.position.y=1.18;g.add(l);
 const ring=new T.Mesh(ringG,new T.MeshBasicMaterial({color:MINT,transparent:true,opacity:0,side:T.DoubleSide,blending:T.AdditiveBlending,depthWrite:false}));ring.rotation.x=-Math.PI/2;g.add(ring);
 g.userData={st,ring};world.add(g);return g});
const LK=[...Array(16)].map(()=>({a:beam('#ffa726',.06),m:beam('#4fe3c1',.06)}));const bRed=beam('#ff4a3d',.08),bGone=beam('#ff4a3d',.045);
const cross=(()=>{const g=new T.Group();for(const a of[-1,1]){const m=new T.Mesh(new T.BoxGeometry(2.2,.24,.24),new T.MeshBasicMaterial({color:'#ff5a4a',depthTest:false}));m.rotation.z=a*Math.PI/4;m.renderOrder=9;g.add(m)}g.scale.setScalar(.8);S.add(g);return g})();
// the ray-traced link: every path the ray tracer found for this sensor and drone
const HS=rays.sensor,HK=rays.drone,HT=rays.slot+1,hA=V(0,0,0),hB=w3(...rays.paths[0].p.at(-1));
const RAY=rays.paths.map((q,i)=>{const P=q.p.map(p=>w3(...p));P[0]=tip(HS);const L=P.slice(1).map((p,j)=>p.distanceTo(P[j])),tot=L.reduce((a,b)=>a+b,0);
 return{o:clamp(.62+q.db/50,.14,.6),L,tot,at:i*.16,segs:P.slice(1).map((p,j)=>({a:P[j],b:p,m:beam('#ffc46b',lerp(.02,.045,clamp(1+q.db/40)))})),hits:P.slice(1,-1).map(p=>{const m=new T.Mesh(new T.SphereGeometry(.13,12,10),new T.MeshBasicMaterial({color:'#ffd89a'}));m.position.copy(p);world.add(m);return m})}});
// where the straight line meets the first building
const wall=(()=>{const a=rays.paths[0].p[0],b=rays.paths[0].p.at(-1),inside=(x,y,p)=>{let c=false;for(let i=0,j=p.length-1;i<p.length;j=i++){const[xi,yi]=p[i],[xj,yj]=p[j];if((yi>y)!==(yj>y)&&x<(xj-xi)*(y-yi)/(yj-yi)+xi)c=!c}return c};
 for(let u=0;u<1;u+=.002){const x=lerp(a[0],b[0],u),y=lerp(a[1],b[1],u),z=lerp(a[2],b[2],u);if(cities.mumbai.some(q=>q.h>z&&inside(x,y,q.p)))return u}return 9})();
if(wall>1)console.error('error: the straight line of the ray-traced link is not blocked');

// ---- bars: numbers straight from flood.json
const BZ=600;const val=k=>flood[k].collected_percent[0];
const ROWS=[{v:val('straight, drones only'),n:'Straight<br>lines',c:'#7d8788'},{v:val('look-ahead, drones only'),n:'Planned<br>flights',c:'#ffa726',hi:1},{v:val('look-ahead, with battery boxes'),n:'Planned,<br>plus 3 boxes',c:'#4fe3c1',hi:1}];
const barG=new T.Group();barG.position.set(0,0,BZ);S.add(barG);
const cols=ROWS.map((r,i)=>{const ge=new RoundedBoxGeometry(1.5,1,1.5,3,.05);ge.translate(0,.5,0);const m=new T.Mesh(ge,new T.MeshStandardMaterial({color:r.c,roughness:.42,metalness:.1,emissive:r.c,emissiveIntensity:r.hi?.3:.05}));m.position.x=(i-1)*2.6;barG.add(m);return{...r,m,x:m.position.x,t:el('bl',`<b>${Math.round(r.v)}%</b>`),l:el('bl bn',r.n)}});
{const ln=new T.Mesh(new T.BoxGeometry(8.4,.014,.02),new T.MeshBasicMaterial({color:'#cfd3cf',transparent:true,opacity:.6}));barG.add(ln)}
function bars(t,o){barG.visible=o>0;cols.forEach((c,i)=>{const u=ss(0,1,(t-39.4-i*.55)/.9),h=Math.max(.001,c.v*4.5/100*u);c.m.scale.y=h;c.m.visible=u>0;const oo=ss(.5,1,u)*o*OV,a=proj(V(c.x,h,BZ+.75)),b=proj(V(c.x,0,BZ+.75));c.t.style.opacity=c.l.style.opacity=oo;c.t.style.left=a[0]+'px';c.t.style.top=(a[1]-88)+'px';c.l.style.left=b[0]+'px';c.l.style.top=(b[1]+24)+'px'})}

// ---- the 26 test neighbourhoods
const FX=-900,tileG=new T.Group();tileG.position.set(FX,0,0);S.add(tileG);
const NAME={'new-york-midtown':'New York, Midtown','new-york-brooklyn':'New York, Brooklyn','chicago-loop':'Chicago','london-city':'London','tokyo-shinjuku':'Tokyo','sao-paulo':'São Paulo'},nice=c=>NAME[c]||c.split('-').map(w=>w[0].toUpperCase()+w.slice(1)).join(' ');
const CT=Object.keys(cities).filter(c=>c!=='mumbai').concat('mumbai').slice(0,26);
const tiles=CT.map((c,i)=>{const g=new T.Group(),r=Math.floor(i/3),x=i%3-1;g.position.set(x*7.1,0,-r*8.4+8);tileG.add(g);
 const pl=new T.Mesh(new RoundedBoxGeometry(6.3,.2,6.3,2,.07),new T.MeshStandardMaterial({color:'#16222a',roughness:.8}));pl.position.y=-.1;g.add(pl);
 g.add(cityMesh(cities[c],{k:.1,color:'#56707f',edge:'#a9c9d6',edges:.42,lit:.05}));
 return{g,r,x,e:el('tag',nice(c))}});

// ---- captions
const C=(a,b,h)=>({a,b,e:el('cap',h)});
const caps=[C(0,5.2,'A flood hits. The mobile network goes down.'),
 C(5.5,11.1,'Street sensors still hold their readings<span class="sub">Water levels and photos that rescue teams could use.</span>'),
 C(11.4,16.6,'So three drones fly out to fetch them<span class="sub">In the real streets of Mumbai, simulated.</span>'),
 C(16.9,21.0,'Buildings block<br>the signal'),
 C(21.2,26.0,'Ray tracing shows<br>what still gets through<span class="sub">Our old model ignored these bounces. Blocked links came out 27 dB too weak.</span>'),
 C(26.3,38.6,'Planning ahead, they collect almost everything'),
 C(39.0,44.2,'Most of the gain is<br>smart flying<span class="sub">Share of the stored data collected in 200 seconds.</span>'),
 C(44.5,49.2,'Flights tested in<br>26 real neighbourhoods<span class="sub">52 simulated missions on six continents.</span>'),
 C(49.5,99,'Open source.<br>Try it on your city.')];
const TAG=(h,p,a,b,lo)=>({p,a,b,lo,e:el('tag',lo?'<i style="margin:0 auto 10px"></i>'+h:h+'<i></i>')});
const tags=[TAG('Sensor',()=>tip(HS).add(V(0,.25,0)),17.2,20.7),TAG('Drone',()=>drones[HK].position.clone().add(V(0,.5,0)),17.5,20.7),
 TAG('Battery box: stores data until a drone flies by',()=>boxes[BH].position.clone().add(V(0,1.5,0)),27.0,30.2)];
const BH=0;
const hud=el('','<div>Data collected<b class="num" id="hd"></b></div><div>Sensors emptied<b class="num" id="hs"></b></div><div style="text-align:right">Time<b class="num" id="ht"></b></div>',{id:'hud'});
const foot=el('','',{id:'foot'});const shade=el('','',{id:'shade'}),topS=el('','',{id:'topS'});
const end=el('','<div class="u">github.com/veritas1407/<br>Optimization-of-RIS-assisted-UAV-<br>with-fedrated_learning</div>Vibhu Bharadwaj and Pratyaksh Agrawal<br>Simulated flood. Drones, sensors and boxes are drawn larger than life. Buildings: Overture Maps, © OpenStreetMap contributors.',{id:'end'});

// ---- cameras
const sA=tip(HS),mid=sA.clone().lerp(hB,.5),hd=hB.clone().sub(sA).setY(0).normalize(),side=V(-hd.z,0,hd.x);
const LD=sA.distanceTo(hB),off=(a,b,c)=>mid.clone().addScaledVector(side,a*LD).addScaledVector(hd,b*LD).add(V(0,c*LD,0));
const home=w3(...MW.home,0);
const inw=home.clone().multiplyScalar(-1).setY(0).normalize();
const shots=[
 [0,[[0,V(-3,7.5,33),V(1,2.6,0),44],[5.4,V(6,5.8,25),V(0,2.0,-4),44]]],
 [5.4,[[5.4,sens[HS].position.clone().add(V(6.5,3.4,8)),sens[HS].position.clone().add(V(0,1.6,0)),42],[11.2,sens[HS].position.clone().add(V(12,9.5,13)),sens[HS].position.clone().add(V(-1,2.3,-1)),42]]],
 [11.2,[[11.2,home.clone().addScaledVector(inw,-9).add(V(3,7,0)),home.clone().add(V(0,4.2,0)),44],[16.8,home.clone().addScaledVector(inw,-15).add(V(0,15,0)),home.clone().addScaledVector(inw,8).add(V(0,3.5,0)),44]]],
 [16.8,[[16.8,off(1.5,-.45,1.0),mid.clone().add(V(0,1.6,0)),44],[21.1,off(1.55,-.2,1.05),mid.clone().add(V(0,1.6,0)),44],[26.1,off(1.75,.3,1.25),mid.clone().add(V(0,2.2,0)),44]]],
 [26.1,[[26.1,V(-20,24,36),V(0,2,3),44],[32,V(14,30,38),V(0,1.4,2),44],[38.8,V(32,27,24),V(0,1.4,1),44]]],
 [38.8,[[38.8,V(1.2,3.4,BZ+17.6),V(0,2.4,BZ),40],[44.4,V(-.8,3.3,BZ+17),V(0,2.4,BZ),40]]],
 [44.4,[[44.4,V(FX,19,30),V(FX,0,7),44],[49.4,V(FX,19,-14),V(FX,0,-37),44]]],
 [49.4,[[49.4,V(20,22,30),V(0,-1.5,2),44],[54,V(10,25,33),V(0,-1.5,2),44]]]];
function camera(t){let sh=shots[0];for(const s of shots)if(t>=s[0])sh=s;const k=sh[1];let i=0;while(i<k.length-2&&t>k[i+1][0])i++;
 const a=k[i],b=k[i+1],u=clamp((t-a[0])/(b[0]-a[0])),n=k.length-1,g=(j,c,d)=>{const p=k[Math.max(0,j-1)],q=k[Math.min(n,j+1)];return q[c].clone().sub(p[c]).multiplyScalar(d/Math.max(q[0]-p[0],1e-6))},D=b[0]-a[0];
 const cr=c=>{const u2=u*u,u3=u2*u;return a[c].clone().multiplyScalar(2*u3-3*u2+1).add(g(i,c,D).multiplyScalar(u3-2*u2+u)).add(b[c].clone().multiplyScalar(-2*u3+3*u2)).add(g(i+1,c,D).multiplyScalar(u3-u2))};
 cam.position.copy(cr(1));const tg=cr(2);cam.position.x+=.05*Math.sin(t*1.1)+.03*Math.sin(t*2.3);cam.position.y+=.04*Math.sin(t*1.4+1);cam.lookAt(tg);cam.fov=a[3]*(W>H?.72:1);cam.updateProjectionMatrix();cam.updateMatrixWorld()}
const proj=v=>{const p=v.clone().project(cam);return[(p.x*.5+.5)*W,(-p.y*.5+.5)*H,p.z]};
