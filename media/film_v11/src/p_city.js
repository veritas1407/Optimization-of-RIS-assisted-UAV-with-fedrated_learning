// ---- real buildings, power out: dark windows, only a handful lit
const world=new T.Group();S.add(world);
const solid=(b,k=1,cx=300,cy=300,up=1)=>{const s=new T.Shape(b.p.map(([x,y])=>new T.Vector2((x-cx)/10*k,(y-cy)/10*k)));const g=new T.ExtrudeGeometry(s,{depth:Math.max(b.h,3)/10*k*up,bevelEnabled:false});g.rotateX(-Math.PI/2);g.deleteAttribute('uv');return g};
function cityMesh(list,o={}){const gs=list.filter(b=>b.p.length>2).map(b=>solid(b,o.k,o.cx,o.cy,o.up)),g=mergeGeometries(gs.map(q=>q.index?q.toNonIndexed():q));
 const m=new T.MeshStandardMaterial({color:o.color||'#33434e',roughness:.78,metalness:.05,transparent:!!o.fade});
 m.onBeforeCompile=s=>{s.uniforms.uLit=m.userData.lit={value:o.lit??.012};s.uniforms.uK={value:1/(.33*(o.k||1))};
  s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nvarying vec3 wP,wN;').replace('#include <begin_vertex>','#include <begin_vertex>\nwP=position;wN=normal;');
  s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
varying vec3 wP,wN;uniform float uLit,uK;float h2(vec2 p){p=fract(p*vec2(123.34,345.45));p+=dot(p,p+34.345);return fract(p.x*p.y);}`)
  .replace('#include <emissivemap_fragment>',`#include <emissivemap_fragment>
if(abs(wN.y)<.5){vec2 tg=normalize(vec2(-wN.z,wN.x));vec2 q=vec2(dot(wP.xz,tg),wP.y)*uK;vec2 c=floor(q),f=fract(q);float fw=max(fwidth(q.x),fwidth(q.y));
float w=smoothstep(.2,.2+fw+.02,f.x)*smoothstep(.8,.8-fw-.02,f.x)*smoothstep(.22,.22+fw+.02,f.y)*smoothstep(.82,.82-fw-.02,f.y)*(1.-smoothstep(.35,1.1,fw));
diffuseColor.rgb*=mix(1.,.38,w);float r=h2(c+floor(wN.xz*7.));totalEmissiveRadiance+=w*step(1.-uLit,r)*vec3(1.,.66,.3)*(.5+.8*fract(r*97.));}
else diffuseColor.rgb*=1.25;`)};
 const me=new T.Mesh(g,m);
 if(o.edges!==0){const e=new T.LineSegments(mergeGeometries(gs.map(q=>new T.EdgesGeometry(q,25))),new T.LineBasicMaterial({color:o.edge||'#86a5b3',transparent:true,opacity:o.edges||.34}));me.add(e);me.userData.e=e}
 return me}
const town=cityMesh(cities.mumbai,{fade:1});world.add(town);
const far=cityMesh(around,{color:'#26323a',edges:.1,lit:.006});world.add(far);
// ---- flood water: dark, with ripples that stretch the reflection of every light
const NL=32,lp=[...Array(NL)].map(()=>new T.Vector3(0,-50,0)),lc=[...Array(NL)].map(()=>new T.Vector3());
const wu={uT:{value:0},uLP:{value:lp},uLC:{value:lc},uSky:{value:new T.Color(SKY)},uA:{value:1}};
const water=new T.Mesh(new T.PlaneGeometry(420,420),new T.ShaderMaterial({uniforms:wu,vertexShader:`varying vec3 p;void main(){vec4 w=modelMatrix*vec4(position,1.);p=w.xyz;gl_Position=projectionMatrix*viewMatrix*w;}`,
fragmentShader:`varying vec3 p;uniform float uT;uniform vec3 uLP[${NL}],uLC[${NL}],uSky;
float h(vec2 p){p=fract(p*vec2(123.34,345.45));p+=dot(p,p+34.345);return fract(p.x*p.y);}
float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+1.),f.x),f.y);}
float w(vec2 q){return n(q*1.1+vec2(uT*.35,uT*.2))+.5*n(q*2.7-vec2(uT*.5,-uT*.3))+.22*n(q*6.5+vec2(-uT*.8,uT));}
// rain rings
float ring(vec2 q){vec2 c=floor(q);float r=h(c),t=fract(uT*.9+r*7.);float d=length(fract(q)-.3-.4*vec2(r,h(c+9.)));return smoothstep(.05,.0,abs(d-t*.3))*(1.-t);}
void main(){vec3 v=p-cameraPosition;float d=length(v);v/=d;vec2 q=p.xz;float e=.06,k=.16/(1.+d*.035+d*d*.0012);float a=w(q);vec3 N=normalize(vec3((a-w(q+vec2(e,0)))*k/e,1.,(a-w(q+vec2(0,e)))*k/e));
vec3 r=reflect(v,N);float fr=.03+.97*pow(1.-max(dot(-v,N),0.),5.);
vec3 col=vec3(.012,.026,.032)+mix(vec3(.05,.085,.1),vec3(.12,.19,.22),pow(1.-clamp(r.y,0.,1.),3.))*(.25+fr);
col+=vec3(.5,.62,.68)*pow(max(dot(r,normalize(vec3(-.55,.55,-.62))),0.),60.)*.28;
for(int i=0;i<${NL};i++){vec3 l=uLP[i]-p;float m=length(l);float c=max(dot(r,l/m),0.);col+=uLC[i]*(pow(c,240.)*.9+pow(c,40.)*.12)/(1.+m*.22)+uLC[i]*.035/(1.+m*m*.8);}
col+=vec3(.3,.4,.44)*ring(q*1.6)*.16*exp(-d*.03);
float f=1.-exp(-d*d*.0135*.0135);gl_FragColor=vec4(mix(col,uSky,f),1.);
#include <colorspace_fragment>
}`}));water.rotation.x=-Math.PI/2;water.position.y=.12;world.add(water);
// ---- rain
const NR=2600,rainG=new T.BufferGeometry(),ra=new Float32Array(NR*6),rs=new Float32Array(NR*3);{const g=rng(77);for(let i=0;i<NR*3;i++)rs[i]=g()}
rainG.setAttribute('position',new T.BufferAttribute(ra,3));const rain=new T.LineSegments(rainG,new T.LineBasicMaterial({color:'#9dbccb',transparent:true,opacity:.17,depthWrite:false}));rain.frustumCulled=false;world.add(rain);
function setRain(t){const c=cam.position,L=26;for(let i=0;i<NR;i++){const x=rs[i*3]*L,y=rs[i*3+2]*L,z=rs[i*3+1]*L,m=(v,o)=>((v-o)%L+L)%L-L/2+o;const X=m(x+t*1.2,c.x),Y=m(y-t*19-i%7,c.y),Z=m(z,c.z),j=i*6;ra[j]=X;ra[j+1]=Y;ra[j+2]=Z;ra[j+3]=X-.03;ra[j+4]=Y+.5;ra[j+5]=Z}rainG.attributes.position.needsUpdate=true}
