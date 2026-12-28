import '@fontsource/space-grotesk/400.css';import '@fontsource/space-grotesk/500.css';import '@fontsource/space-grotesk/600.css';
import * as T from 'three';
import {EffectComposer} from 'three/addons/postprocessing/EffectComposer.js';
import {RenderPass} from 'three/addons/postprocessing/RenderPass.js';
import {UnrealBloomPass} from 'three/addons/postprocessing/UnrealBloomPass.js';
import {OutputPass} from 'three/addons/postprocessing/OutputPass.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
import trace from './trace.json';import fl from './fl_areas.json';
const Q=new URLSearchParams(location.search),W=+(Q.get('w')||1080),H=+(Q.get('h')||1350),SS=+(Q.get('ss')||1);
const DUR=52;
const AMBER=new T.Color('#ffa726'),BONE=new T.Color('#f4efe6'),TRAILS=['#ff7a59','#f4efe6','#4fd1c0'].map(c=>new T.Color(c));
const stage=document.getElementById('stage');stage.style.width=W+'px';stage.style.height=H+'px';
const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),lerp=(a,b,t)=>a+(b-a)*t;
const ss=(a,b,x)=>{x=clamp((x-a)/(b-a));return x*x*(3-2*x)};
const win=(t,a,b,f=.45)=>ss(a,a+f,t)*(1-ss(b-f,b,t));
const w3=(x,y,z=0)=>new T.Vector3((x-250)/10,z/10,(250-y)/10);
function rng(s){return()=>{s=(s*16807)%2147483647;return s/2147483647}}

// renderer
const R=new T.WebGLRenderer({canvas:document.getElementById('c'),antialias:false,preserveDrawingBuffer:true,powerPreference:'high-performance'});
R.setPixelRatio(SS);R.setSize(W,H,false);R.toneMapping=T.ACESFilmicToneMapping;R.toneMappingExposure=1.05;
const S=new T.Scene();S.background=new T.Color('#06090d');S.fog=new T.FogExp2('#06090d',.0125);
const pm=new T.PMREMGenerator(R);S.environment=pm.fromScene(new RoomEnvironment(),.04).texture;S.environmentIntensity=.32;
const cam=new T.PerspectiveCamera(42,W/H,.1,200);
const key=new T.DirectionalLight('#ffd9a8',1.7);key.position.set(-8,14,10);S.add(key);
const rim=new T.DirectionalLight('#7fb8c9',1.5);rim.position.set(10,8,-14);S.add(rim);
const composer=new EffectComposer(R,new T.WebGLRenderTarget(W*SS,H*SS,{type:T.HalfFloatType,samples:4}));
composer.setPixelRatio(1);composer.setSize(W*SS,H*SS);
composer.addPass(new RenderPass(S,cam));
const bloom=new UnrealBloomPass(new T.Vector2(W/2,H/2),.62,.55,.72);composer.addPass(bloom);composer.addPass(new OutputPass());

