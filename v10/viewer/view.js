// Mission replay. Bundled with three.js into viewer.js (see README.md in this folder).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const M = window.MISSION, [W, H] = M.area, N = M.t.length, R = Math.max(W, H);
const $ = id => document.getElementById(id);
const COL = ["#e8912d", "#3f8fd2", "#c55a9b", "#2fa07a", "#8f6fd0", "#d1553f", "#6b8e23", "#4c6fff", "#b0803a", "#008b9a"];
const WALL = { concrete: 0x8d949c, coated_glass: 0x5f8fae, glass: 0x9cc7d8, wood: 0xb08a5b };
const v = (x, y, z = 0) => new THREE.Vector3(x - W / 2, z, H / 2 - y);

const canvas = $("c"), scene = new THREE.Scene();
let gl;
try { gl = new THREE.WebGLRenderer({ canvas, antialias: true }); }
catch (e) { $("msg").textContent = "This browser has WebGL switched off, so the 3D view cannot be shown."; throw e; }
gl.setPixelRatio(Math.min(devicePixelRatio, 2));
gl.shadowMap.enabled = true;
gl.shadowMap.type = THREE.PCFSoftShadowMap;
scene.background = new THREE.Color(0xe9edf0);
scene.fog = new THREE.Fog(0xe9edf0, 2.2 * R, 4.5 * R);
const cam = new THREE.PerspectiveCamera(42, 1, 1, 8 * R);
cam.position.set(-0.8 * R, 0.9 * R, 1.08 * R);
if (M.outlines) cam.position.set(-.62 * R, 1.3 * R, .85 * R);
const orbit = new OrbitControls(cam, canvas);
orbit.target.set(-.04 * R, 0, .1 * R); orbit.maxPolarAngle = 1.5; orbit.enableDamping = true; orbit.maxDistance = 3 * R; orbit.minDistance = 30;
scene.add(new THREE.HemisphereLight(0xffffff, 0xaab4bb, 1.7));
const sun = new THREE.DirectionalLight(0xfff2dd, 2.2);
sun.position.set(-.5 * R, R, .35 * R); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -.8 * R, right: .8 * R, top: .8 * R, bottom: -.8 * R, far: 3 * R });
sun.shadow.bias = -.0006;
scene.add(sun);

const ground = new THREE.Mesh(new THREE.PlaneGeometry(W, H), new THREE.MeshStandardMaterial({ color: 0xd5dad6, roughness: 1 }));
ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);
const grid = [];
for (let x = 0; x <= W; x += 100) grid.push(v(x, 0, .3), v(x, H, .3));
for (let y = 0; y <= H; y += 100) grid.push(v(0, y, .3), v(W, y, .3));
scene.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(grid), new THREE.LineBasicMaterial({ color: 0xbcc4c0 })));

const block = (b, h, mat) => {
  const g = new THREE.BoxGeometry(b.w, h, b.d), m = new THREE.Mesh(g, mat);
  m.position.copy(v(b.x, b.y, h / 2)); m.rotation.y = b.angle * Math.PI / 180;
  scene.add(m); return m;
};
// real outlines, where the mission has them, look better than the boxes the simulator uses
const solid = o => {
  const f = new THREE.Shape(o.polygon.map(([x, y]) => new THREE.Vector2(x - W / 2, y - H / 2)));
  const m = new THREE.Mesh(new THREE.ExtrudeGeometry(f, { depth: o.h, bevelEnabled: false }), new THREE.MeshStandardMaterial({ color: 0xb4babd, roughness: .85, transparent: true, opacity: .42, depthWrite: false }));
  m.rotation.x = -Math.PI / 2; scene.add(m); return m;
};
for (const b of M.outlines || M.buildings) {
  const m = b.polygon ? solid(b) : block(b, b.h, new THREE.MeshStandardMaterial({ color: WALL[b.material], roughness: .8, transparent: true, opacity: .82 }));
  m.castShadow = m.receiveShadow = true;
  const e = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: 0x4d565e, transparent: true, opacity: M.outlines ? .4 : 1 }));
  e.position.copy(m.position); e.rotation.copy(m.rotation); scene.add(e);
}
for (const z of M.no_fly) block(z, M.altitude[1], new THREE.MeshBasicMaterial({ color: 0xc43d2f, transparent: true, opacity: .13, depthWrite: false }));
const panels = M.panels.map(p => {
  const s = Math.max(p.size * 5, 5);   // drawn five times larger so that it can be seen
  const m = new THREE.Mesh(new THREE.BoxGeometry(s, s, .8), new THREE.MeshStandardMaterial({ color: 0x0e9f8e, emissive: 0x0e9f8e, emissiveIntensity: .25 }));
  m.position.copy(v(p.x, p.y, p.z));
  const a = p.facing * Math.PI / 180, t = p.tilt * Math.PI / 180;
  m.lookAt(m.position.clone().add(new THREE.Vector3(Math.cos(a) * Math.cos(t), Math.sin(t), -Math.sin(a) * Math.cos(t))));
  scene.add(m); return m;
});
const devices = (M.devices || []).map(d => {   // storage boxes and wired receivers, drawn larger than life
  const m = new THREE.Mesh(new THREE.BoxGeometry(9, 9, 9), new THREE.MeshStandardMaterial({ color: 0x6a4fc0, emissive: 0x6a4fc0, emissiveIntensity: .25 }));
  m.position.copy(v(d.x, d.y, d.z)); scene.add(m); return m;
});
const pad = new THREE.Mesh(new THREE.RingGeometry(M.home_radius - 2, M.home_radius, 64), new THREE.MeshBasicMaterial({ color: 0x4d565e, side: THREE.DoubleSide }));
pad.rotation.x = -Math.PI / 2; pad.position.copy(v(...M.home, .6)); scene.add(pad);

const S = M.data.length, ball = new THREE.SphereGeometry(R / 130, 14, 10);
const sensors = M.data.map(() => { const m = new THREE.Mesh(ball, new THREE.MeshStandardMaterial({ color: 0xffffff })); m.castShadow = true; scene.add(m); return m; });
const D = M.t[0].pos.length;
const drones = [...Array(D)].map((_, k) => {
  const g = new THREE.Group(), col = new THREE.Color(COL[k % COL.length]), s = R / 60;
  const mat = new THREE.MeshStandardMaterial({ color: col, roughness: .5 });
  const add = (geo, x, y, z) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = true; g.add(m); return m; };
  add(new THREE.BoxGeometry(s * .7, s * .3, s * .7), 0, 0, 0);
  for (const a of [1, -1]) add(new THREE.BoxGeometry(s * 2, s * .1, s * .14), 0, 0, 0).rotation.y = a * Math.PI / 4;
  for (const [x, z] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) add(new THREE.CylinderGeometry(s * .42, s * .42, s * .06, 20), x * s * .7, s * .14, z * s * .7);
  scene.add(g); return g;
});
const line = (n, col, w) => {
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  const l = new THREE.Line(g, new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: w })); l.frustumCulled = false; scene.add(l); return l;
};
const trails = drones.map((_, k) => {
  const l = line(N, COL[k % COL.length], .75), p = l.geometry.attributes.position;
  M.t.forEach((f, i) => { const q = v(...f.pos[k]); p.setXYZ(i, q.x, q.y, q.z); }); return l;
});
const tube = new THREE.CylinderGeometry(1, 1, 1, 8, 1, true);
const beams = [...Array(2 * S + devices.length)].map(() => {
  const m = new THREE.Mesh(tube, new THREE.MeshBasicMaterial({ transparent: true, opacity: .55, depthWrite: false })); m.visible = false; scene.add(m); return m;
});
const beam = (m, a, b, col) => {
  const d = b.clone().sub(a), L = d.length();
  m.position.copy(a).addScaledVector(d, .5); m.scale.set(R / 550, L, R / 550);
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.divideScalar(L)); m.material.color.set(col); m.visible = true;
};

const total = M.data.reduce((a, b) => a + b, 0), slider = $("t");
slider.max = N - 1;
let time = 0, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches, last = 0, speed = 10;
const grey = new THREE.Color(0xb9c0c5), full = new THREE.Color(0xd98324), done = new THREE.Color(0x2f9e63);
function draw() {
  const i = Math.min(Math.floor(time), N - 1), j = Math.min(i + 1, N - 1), u = time - i, A = M.t[i], B = M.t[j];
  const at = drones.map((d, k) => { const p = v(...A.pos[k]).lerp(v(...B.pos[k]), u); d.position.copy(p); return p; });
  trails.forEach(l => l.geometry.setDrawRange(0, i + 1));
  const sp = sensors.map((m, s) => {
    const p = v(...A.sen[s]).lerp(v(...B.sen[s]), u); m.position.copy(p).y += R / 160;
    const now = i * M.slot_s, awake = now >= M.w0[s] && now < M.w1[s], f = A.left[s] / M.data[s];
    m.material.color.copy(f < 1e-3 ? done : awake ? full : grey); m.scale.setScalar(.55 + .75 * Math.cbrt(f)); return m.position;
  });
  let n = 0; beams.forEach(b => b.visible = false);
  panels.forEach(p => p.material.emissiveIntensity = .25);
  for (const [s, k, p] of B.link) {
    const c = COL[k % COL.length];
    if (s >= S) { beam(beams[n++], devices[s - S].position, at[k], c); continue; }              // a box empties itself
    if (k >= D) { beam(beams[n++], sp[s], devices[k - D].position, 0x6a4fc0); continue; }
    if (p < 0) beam(beams[n++], sp[s], at[k], c);
    else { panels[p].material.emissiveIntensity = 1.4; beam(beams[n++], sp[s], panels[p].position, 0x0e9f8e); beam(beams[n++], panels[p].position, at[k], 0x0e9f8e); }
  }
  const got = A.got !== undefined ? A.got : 1 - A.left.reduce((a, b) => a + b, 0) / total;
  $("time").textContent = `${Math.round(i * M.slot_s)} s`;
  $("got").textContent = `${Math.round(100 * got)} %`;
  $("kj").textContent = `${A.kj.toFixed(1)} kJ`;
  $("done").textContent = `${A.left.filter((x, s) => x / M.data[s] < 1e-3).length} / ${S}`;
  slider.value = i;
}
function size() { const w = innerWidth, h = innerHeight; gl.setSize(w, h, false); cam.aspect = w / h; cam.fov = w < h ? 60 : 42; cam.updateProjectionMatrix(); }
addEventListener("resize", size); size();
const setPlay = on => { playing = on; $("play").textContent = on ? "Pause" : "Play"; };
$("play").onclick = () => { if (!playing && time >= N - 1) time = 0; setPlay(!playing); };
slider.oninput = () => { time = +slider.value; setPlay(false); };
$("speed").onchange = e => speed = +e.target.value;
setPlay(playing);
window.goto = f => { time = f * (N - 1); setPlay(false); draw(); };
gl.setAnimationLoop(ms => {
  const dt = Math.min((ms - last) / 1000, .1); last = ms;
  if (playing) { time = Math.min(time + dt * speed / M.slot_s, N - 1); if (time >= N - 1) setPlay(false); }
  draw(); orbit.update(); gl.render(scene, cam);
});
