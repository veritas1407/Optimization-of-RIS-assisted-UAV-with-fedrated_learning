const world=new T.Group();S.add(world);
const dark=new T.MeshStandardMaterial({color:'#1a2126',metalness:.75,roughness:.38});
// ground dots + floor
{const n=150,e=150,a=new Float32Array(n*n*3);for(let i=0;i<n;i++)for(let j=0;j<n;j++){const o=(i*n+j)*3;a[o]=(i/(n-1)-.5)*e;a[o+2]=(j/(n-1)-.5)*e}
 const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(a,3));const p=new T.Points(g,new T.PointsMaterial({color:'#4b6a72',size:.085,transparent:true,opacity:.75}));p.position.y=.02;world.add(p)}
const floor=new T.Mesh(new T.CircleGeometry(160,64),new T.MeshStandardMaterial({color:'#0a0f13',roughness:1,metalness:0}));floor.rotation.x=-Math.PI/2;S.add(floor);
{const g=new T.BufferGeometry().setFromPoints([w3(0,0,.4),w3(500,0,.4),w3(500,500,.4),w3(0,500,.4)]);world.add(new T.LineLoop(g,new T.LineBasicMaterial({color:'#7f979c',transparent:true,opacity:.55})))}
// window textures
function winTex(nx,ny,lit,seed){const c=document.createElement('canvas');c.width=nx*16;c.height=ny*22;const x=c.getContext('2d'),g=rng(seed);x.fillStyle='#000';x.fillRect(0,0,c.width,c.height);
 for(let i=0;i<nx;i++)for(let j=0;j<ny;j++){const on=g()<lit;x.fillStyle=on?`rgba(255,${190+g()*30|0},${120+g()*40|0},${.35+.65*g()})`:'rgba(80,110,120,.16)';x.fillRect(i*16+4,j*22+5,8,12)}const t=new T.CanvasTexture(c);t.colorSpace=T.SRGBColorSpace;t.anisotropy=8;return t}
function building(x0,y0,x1,y1,h,seed,lit=.3,k=1){const W_=(x1-x0)/10,D_=(y1-y0)/10,H_=h/10;const mat=(len)=>new T.MeshStandardMaterial({color:'#27323a',roughness:.75,metalness:.1,emissive:'#ffffff',emissiveMap:winTex(Math.max(3,Math.round(len*2.1)),Math.max(3,Math.round(H_*2.2)),lit,seed+len*7|0),emissiveIntensity:.55,transparent:true});
 const roof=new T.MeshStandardMaterial({color:'#2f3b43',roughness:.9,transparent:true});const ms=[mat(D_),mat(D_),roof,roof,mat(W_),mat(W_)];const m=new T.Mesh(new T.BoxGeometry(W_,H_,D_),ms);const c=w3((x0+x1)/2,(y0+y1)/2);m.position.set(c.x,H_/2,c.z);
 const e=new T.LineSegments(new T.EdgesGeometry(m.geometry),new T.LineBasicMaterial({color:'#9fb6bb',transparent:true,opacity:.5}));m.add(e);m.userData={ms,e};return m}
const blocks=trace.buildings.map((b,i)=>{const m=building(b.x0,b.y0,b.x1,b.y1,b.height_m,31+i*17,.22);world.add(m);return m});
// surrounding city (scenery only, outside the simulated area)
{const g=rng(4242);for(let i=-9;i<9;i++)for(let j=-9;j<9;j++){const x=i*62+30,y=j*62+30;if(x>-75&&x<570&&y>-75&&y<570)continue;if(g()<.22)continue;const w=22+g()*24,d=22+g()*24,h=14+g()*g()*85;const m=building(x-w/2+250-250,y-d/2,x+w/2,y+d/2,h,i*31+j*77+2000,.2);m.userData.ms.forEach(q=>{q.color.multiplyScalar(.6);q.transparent=false;q.emissiveIntensity=.35});m.userData.e.visible=false;world.add(m)}}
// RIS: 16 x 16 tiles, drawn larger than its real 1 m
const NT=16,PS=2.7,rp=trace.ris,ris=new T.Group();ris.position.copy(w3(...rp.center)).add(new T.Vector3(0,PS*.38,0));
const nrm=new T.Vector3(rp.normal[0],rp.normal[2],-rp.normal[1]).normalize();ris.up.set(0,1,0);ris.lookAt(ris.position.clone().add(nrm));world.add(ris);
{const b=new T.Mesh(new RoundedBoxGeometry(PS+.22,PS+.22,.14,3,.05),dark);b.position.z=-.08;ris.add(b);const l=new T.Mesh(new T.CylinderGeometry(.06,.09,1.6,10),dark);l.position.copy(ris.position).add(new T.Vector3(0,-1.1,.35));world.add(l)}
const tiles=[],tg=new T.BoxGeometry(PS/NT-.032,PS/NT-.032,.05);
for(let r=0;r<NT;r++)for(let c=0;c<NT;c++){const m=new T.Mesh(tg,new T.MeshStandardMaterial({color:'#2b2f31',metalness:.5,roughness:.4,emissive:AMBER,emissiveIntensity:0}));m.position.set((c+.5)*PS/NT-PS/2,(r+.5)*PS/NT-PS/2,.02);ris.add(m);tiles.push(m)}
world.updateMatrixWorld(true);const tpos=tiles.map(m=>m.getWorldPosition(new T.Vector3()));const Rc=new T.Vector3(0,0,.06).applyMatrix4(ris.matrixWorld);
// 2-bit aligned phases (same formula as v9/physics.py: cancel the sensor->element->drone path), at the drawn scale
const KT=9,qz=x=>((Math.round(((x%6.28319)+6.28319)%6.28319/1.570796)%4)+4)%4;
const phasePat=(a,b)=>tpos.map(p=>qz(KT*(p.distanceTo(a)+p.distanceTo(b))));
const randPat=(()=>{const g=rng(99);return tpos.map(()=>Math.floor(g()*4))})();
const setTiles=(pat,k,t)=>tiles.forEach((m,i)=>{m.material.emissiveIntensity=k*[.04,.28,.72,1.35][pat[i]]});
// radio wave sheet at roof height, sum of 64 panel sources steered to a focus
const NE=64,KW=6.4,ue=[];for(let r=0;r<8;r++)for(let c=0;c<8;c++)ue.push(new T.Vector3((c+.5)*PS/8-PS/2,(r+.5)*PS/8-PS/2,0).applyMatrix4(ris.matrixWorld));
const NG=+(Q.get('ng')||440),ext=64,gp=new Float32Array(NG*NG*3);for(let i=0;i<NG;i++)for(let j=0;j<NG;j++){const o=(i*NG+j)*3;gp[o]=(i/(NG-1)-.5)*ext;gp[o+2]=(j/(NG-1)-.5)*ext}
const gg=new T.BufferGeometry();gg.setAttribute('position',new T.BufferAttribute(gp,3));
const gu={uE:{value:ue},uP:{value:new Float32Array(NE)},uT:{value:0},uA:{value:1},uK:{value:KW},uN:{value:new T.Vector2(nrm.x,nrm.z).normalize()},uC:{value:Rc},uPx:{value:H*SS},uFront:{value:99},uCol:{value:AMBER}};
const sheet=new T.Points(gg,new T.ShaderMaterial({uniforms:gu,transparent:true,depthWrite:false,blending:T.AdditiveBlending,
vertexShader:`uniform vec3 uE[64];uniform float uP[64];uniform float uT,uA,uK,uPx,uFront;uniform vec2 uN;uniform vec3 uC;varying float vI,vC;
void main(){vec3 p=position;p.y=5.1;vec2 s=vec2(0.);for(int i=0;i<64;i++){float d=distance(p,uE[i]);float a=uK*d+uP[i];s+=vec2(cos(a),sin(a));}
vec2 q=p.xz-uC.xz;float r=length(q);float fr=smoothstep(.0,.35,dot(q/max(r,.01),uN));s*=fr/64./sqrt(.35+r*.075);
float I=length(s);float h=s.x*cos(uT)+s.y*sin(uT);float ft=smoothstep(uFront,uFront-4.,r)*smoothstep(36.,16.,r)*smoothstep(1.2,3.,r);I*=ft*uA;h*=ft*uA;
p.y+=h*.85;vC=smoothstep(-.1,.75,h);vI=I;vec4 mv=modelViewMatrix*vec4(p,1.);gl_Position=projectionMatrix*mv;gl_PointSize=clamp(uPx*.075*(.7+min(I,1.))/-mv.z,1.,9.);if(I<.07)gl_Position=vec4(2.,2.,2.,1.);}`,
fragmentShader:`varying float vI,vC;uniform vec3 uCol;void main(){float d=length(gl_PointCoord-.5);if(d>.5)discard;vec3 col=uCol*(.10+.9*vC)+vec3(1.,.75,.4)*vC*vC*.5;gl_FragColor=vec4(col*smoothstep(.06,.6,vI)*1.15,smoothstep(.5,.2,d));}`}));sheet.frustumCulled=false;world.add(sheet);
const steer=f=>ue.forEach((e,i)=>gu.uP.value[i]=-KW*e.distanceTo(f));
// sensors
const sens=trace.devices.map(d=>{const g=new T.Group();g.position.copy(w3(...d.xyz));const col=AMBER;
 const b=new T.Mesh(new RoundedBoxGeometry(.5,.34,.5,3,.08),new T.MeshStandardMaterial({color:'#c9c6bd',roughness:.5,metalness:.1}));b.position.y=.17;g.add(b);
 const p=new T.Mesh(new T.CylinderGeometry(.03,.035,.8,8),dark);p.position.y=.72;g.add(p);
 const s=new T.Mesh(new T.SphereGeometry(.13,18,14),new T.MeshStandardMaterial({color:'#332512',emissive:col,emissiveIntensity:1}));s.position.y=1.16;g.add(s);
 const ring=new T.Mesh(new T.RingGeometry(.965,1,64),new T.MeshBasicMaterial({color:col,transparent:true,opacity:0,side:T.DoubleSide,blending:T.AdditiveBlending,depthWrite:false}));ring.rotation.x=-Math.PI/2;ring.position.y=.08;g.add(ring);
 g.scale.setScalar(1.45);g.userData={s,ring,d};world.add(g);return g});
const tip=i=>sens[i].position.clone().add(new T.Vector3(0,1.68,0));
// landing zone
{const r=new T.Mesh(new T.RingGeometry(3.86,4,96),new T.MeshBasicMaterial({color:'#4fd1c0',transparent:true,opacity:.8,side:T.DoubleSide}));r.rotation.x=-Math.PI/2;r.position.copy(w3(...trace.final_zone.center,.6));world.add(r)}
