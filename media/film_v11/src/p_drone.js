// ---- drones
const shell=new T.MeshStandardMaterial({color:'#e9e4d8',roughness:.33,metalness:.15}),blk=new T.MeshStandardMaterial({color:'#14181b',roughness:.4,metalness:.6});
const discTex=(()=>{const c=document.createElement('canvas');c.width=c.height=256;const x=c.getContext('2d');x.translate(128,128);
 for(let i=0;i<220;i++){const a=i/220*Math.PI*2,b=.10+.32*Math.pow(Math.abs(Math.cos(a)),5);x.fillStyle=`rgba(230,235,235,${b})`;x.beginPath();x.moveTo(0,0);x.arc(0,0,122,a,a+.036);x.fill()}
 x.strokeStyle='rgba(255,255,255,.35)';x.lineWidth=3;x.beginPath();x.arc(0,0,122,0,7);x.stroke();return new T.CanvasTexture(c)})();
function drone(col){const g=new T.Group(),b=new T.Group();g.add(b);
 const m=(ge,ma,x=0,y=0,z=0)=>{const o=new T.Mesh(ge,ma);o.position.set(x,y,z);b.add(o);return o};
 m(new RoundedBoxGeometry(.62,.2,.86,4,.09),shell);m(new RoundedBoxGeometry(.4,.13,.56,4,.05),blk,0,.13,0);
 m(new RoundedBoxGeometry(.18,.04,.62,2,.02),new T.MeshStandardMaterial({color:col,emissive:col,emissiveIntensity:.9}),0,.205,0);
 const cam_=m(new T.SphereGeometry(.12,20,16),blk,0,-.13,.32);const ln=m(new T.CylinderGeometry(.055,.055,.03,18),new T.MeshStandardMaterial({color:'#223',metalness:1,roughness:.1}),0,-.14,.435);ln.rotation.x=Math.PI/2;
 const discs=[];for(const[sx,sz]of[[1,1],[1,-1],[-1,1],[-1,-1]]){const arm=m(new T.CylinderGeometry(.042,.055,.86,10),blk,sx*.42,.03,sz*.46);arm.rotation.set(0,0,0);arm.lookAt(0,0,0);arm.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),new T.Vector3(sx*.62,.02,sz*.62).normalize());
  m(new T.CylinderGeometry(.085,.1,.17,18),shell,sx*.72,.08,sz*.76);
  const d=m(new T.CircleGeometry(.47,48),new T.MeshBasicMaterial({map:discTex,transparent:true,opacity:.8,side:T.DoubleSide,depthWrite:false}),sx*.72,.19,sz*.76);d.rotation.x=-Math.PI/2;discs.push(d);
  m(new T.SphereGeometry(.035,10,8),new T.MeshBasicMaterial({color:sz>0?'#ffffff':col}),sx*.72,-.04,sz*.76)}
 for(const s of[-1,1]){const k=m(new T.CylinderGeometry(.02,.02,.9,8),blk,s*.3,-.32,0);k.rotation.x=Math.PI/2;for(const z of[-.25,.25]){const l=m(new T.CylinderGeometry(.018,.018,.26,8),blk,s*.27,-.2,z);l.rotation.z=s*.25}}
 g.scale.setScalar(1.12);g.userData={b,discs};S.add(g);return g}
