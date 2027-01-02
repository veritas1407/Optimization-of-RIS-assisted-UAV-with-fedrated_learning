import '@fontsource/space-grotesk/400.css';import '@fontsource/space-grotesk/500.css';import '@fontsource/space-grotesk/600.css';
import * as T from 'three';
import {EffectComposer} from 'three/addons/postprocessing/EffectComposer.js';
import {RenderPass} from 'three/addons/postprocessing/RenderPass.js';
import {UnrealBloomPass} from 'three/addons/postprocessing/UnrealBloomPass.js';
import {OutputPass} from 'three/addons/postprocessing/OutputPass.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';
import mission from './mission.json';import cities from './cities.json';import around from './around.json';import rays from './rays.json';import flood from './flood.json';
const Q=new URLSearchParams(location.search),W=+(Q.get('w')||1080),H=+(Q.get('h')||1350),SS=+(Q.get('ss')||1);
const DUR=54;
const AMBER=new T.Color('#ffa726'),MINT=new T.Color('#4fe3c1'),TRAILS=['#ff7a59','#f4efe6','#6fb7ff'].map(c=>new T.Color(c));
const stage=document.getElementById('stage');stage.style.width=W+'px';stage.style.height=H+'px';
const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),lerp=(a,b,t)=>a+(b-a)*t;
const ss=(a,b,x)=>{x=clamp((x-a)/(b-a));return x*x*(3-2*x)};
const win=(t,a,b,f=.45)=>ss(a,a+f,t)*(1-ss(b-f,b,t));
const w3=(x,y,z=0)=>new T.Vector3((x-300)/10,z/10,(300-y)/10);      // metres of the map to drawing units
function rng(s){return()=>{s=(s*16807)%2147483647;return s/2147483647}}
const V=(x,y,z)=>new T.Vector3(x,y,z);

const R=new T.WebGLRenderer({canvas:document.getElementById('c'),antialias:false,preserveDrawingBuffer:true,powerPreference:'high-performance'});
R.setPixelRatio(SS);R.setSize(W,H,false);R.toneMapping=T.ACESFilmicToneMapping;R.toneMappingExposure=1.12;
const SKY='#0c151c',S=new T.Scene();S.background=new T.Color(SKY);S.fog=new T.FogExp2(SKY,.0135);
const pm=new T.PMREMGenerator(R);S.environment=pm.fromScene(new RoomEnvironment(),.04).texture;S.environmentIntensity=.3;
const cam=new T.PerspectiveCamera(42,W/H,.1,400);
const moon=new T.DirectionalLight('#a9cfe0',2.1);moon.position.set(-10,13,-8);S.add(moon);
const fillL=new T.DirectionalLight('#5f7f95',.8);fillL.position.set(12,8,12);S.add(fillL);
const composer=new EffectComposer(R,new T.WebGLRenderTarget(W*SS,H*SS,{type:T.HalfFloatType,samples:4}));
composer.setPixelRatio(1);composer.setSize(W*SS,H*SS);composer.addPass(new RenderPass(S,cam));
composer.addPass(new UnrealBloomPass(new T.Vector2(W/2,H/2),.6,.55,.74));composer.addPass(new OutputPass());
