// ---- beams
const bg=new T.CylinderGeometry(1,1,1,10,1,true);bg.translate(0,.5,0);
function beam(col,w){const u={uT:{value:0},uC:{value:new T.Color(col)},uO:{value:0},uL:{value:1},uG:{value:1},uD:{value:0}};
 const m=new T.Mesh(bg,new T.ShaderMaterial({uniforms:u,transparent:true,depthWrite:false,blending:T.AdditiveBlending,side:T.DoubleSide,
 vertexShader:`varying float v;void main(){v=uv.y;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
 fragmentShader:`varying float v;uniform float uT,uO,uL,uG,uD;uniform vec3 uC;void main(){if(v>uG)discard;float x=v*uL;float p=fract(x*.42-uT);float k=exp(-pow((p-.5)*7.,2.));
 float fade=mix(1.,exp(-v*3.2),uD);gl_FragColor=vec4(uC*(.22+1.9*k)*uO*fade,1.);}`}));
 m.frustumCulled=false;m.userData={u,w};S.add(m);return m}
const UP=new T.Vector3(0,1,0);
function setBeam(b,a,c,o,t,g=1,decay=0){const d=c.clone().sub(a),L=d.length();b.visible=o>.003;b.position.copy(a);b.quaternion.setFromUnitVectors(UP,d.normalize());b.scale.set(b.userData.w,L,b.userData.w);const u=b.userData.u;u.uT.value=t;u.uO.value=o;u.uL.value=L;u.uG.value=g;u.uD.value=decay}
