// ---- the WebGPU entry: same scene as main.js, drawn by the hand-written ray tracer ----
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { H_FLOOR, BEAM_Z, SUN_POS, SUN_AIM, WATER_Y, wallSurface } from '../config.js';
import { mulberry32, clamp } from '../util.js';
import { makeWall, makeFloor, makePebbles, makeSnow, makeBubbles, makeMoss, makeDust, floorHeight, bindBed, applyBed } from '../environment.js';
import { makeDetailTextures } from '../detail.js';
import { loadPhoto } from '../photos.js';
import { makeWater } from '../water.js';
import { makeFoliage } from '../foliage.js';
import { FishSchool, prepareRealFishGeometry, fallbackFishGeometry } from '../fish.js';
import { loadRefFish } from '../refish.js';
import { createRTRenderer } from './renderer.js';
import { createFlow } from '../flow.js';
import { makeAquascape } from '../aquascape.js';

var qs = new URLSearchParams(location.search);
var coarse = !!(window.matchMedia && window.matchMedia('(pointer: coarse)').matches) || Math.min(window.innerWidth, window.innerHeight) < 700;
var quality = qs.has('q') ? clamp(parseFloat(qs.get('q')) || 1, 0.2, 1) : (coarse ? 0.55 : 1);
var rand = mulberry32(20261205);

var canvas = document.getElementById('gl');
var scene = new THREE.Scene();
var det = makeDetailTextures(quality >= 1 ? 512 : 256);
var photoPlaceholder = new THREE.DataTexture(new Uint8Array([120, 120, 120, 255]), 1, 1);
photoPlaceholder.colorSpace = THREE.SRGBColorSpace; photoPlaceholder.needsUpdate = true;
var shared = { uTime: { value: 0 }, uCaus: { value: 1.0 }, uPx: { value: 800 }, uDetA: { value: det.rock }, uDetB: { value: det.sand },
  uPhoto: { value: photoPlaceholder },
  uCausTex: { value: null }, uLPos: { value: new THREE.Vector3(0, 13, -8) }, uLDir: { value: new THREE.Vector3(0, -1, 0.1).normalize() },
  uRefl: { value: null }, uReflMat: { value: new THREE.Matrix4() },
  uRipple: { value: [0, 1, 2, 3, 4, 5, 6, 7].map(function () { return new THREE.Vector4(0, 0, -100, 0); }) } };   // the tracer draws its own surface; this keeps makeWater's uniforms whole

var camera = new THREE.PerspectiveCamera(50, 1, 0.1, 120);
var CAM_Y = -0.6, CAM_Z = 6.4, LOOK_Y = -H_FLOOR + 2.6;
camera.position.set(0, CAM_Y, CAM_Z);
camera.lookAt(0, LOOK_Y, BEAM_Z);

// the same light rig as the WebGL path; the RT renderer reads it into one uniform block
// the same light rig as the WebGL path; the RT renderer reads it into one uniform block.
// (These were the old teal values until the WebGL side was retuned against the photograph; kept in step.)
var key = new THREE.SpotLight(0xfff0d8, 4.5, 0, 0.16, 0.74, 0);
key.position.set(SUN_POS[0], SUN_POS[1], SUN_POS[2]);
key.target.position.set(SUN_AIM[0], SUN_AIM[1], SUN_AIM[2]);
scene.add(key, key.target);
var hemi = new THREE.HemisphereLight(0xa4c8a8, 0x1a1a0e, 0.56);
scene.add(hemi);
var amb = new THREE.AmbientLight(0x1c2e20, 0.50);
scene.add(amb);
var scatter = new THREE.PointLight(0xc2dcbc, 3.3, 30, 1.6);
scatter.position.set(0, -1.5, BEAM_Z + 1.5);
scene.add(scatter);
var bounce = new THREE.PointLight(0xfff0cc, 2.8, 16, 2);
bounce.position.set(0, -H_FLOOR + 3.0, BEAM_Z + 1.5);
scene.add(bounce);
var side = new THREE.PointLight(0xdcefd2, 2.9, 13, 2);
side.position.set(0.2, -1.0, 0.0);
scene.add(side);
var fill = new THREE.DirectionalLight(0xd2e6c8, 0.46);
fill.position.set(0, 3, 14);
fill.target.position.set(0, -3, -7);
scene.add(fill, fill.target);
var fillL = new THREE.DirectionalLight(0xa6ccae, 0.30);
fillL.position.set(4, 9, 10);
fillL.target.position.set(-3, -2, -8);
scene.add(fillL, fillL.target);

// ---- the scene (identical build to main.js) ----
scene.add(makeWall(rand, -1, shared), makeWall(rand, 1, shared));
var floorMesh = makeFloor(rand, shared);
bindBed(floorMesh);
scene.add(floorMesh);   // the sand bed deforms with the sediment solver's bed map
scene.add(makePebbles(rand, quality, shared));
scene.add(makeMoss(shared, quality));
var aquascape = makeAquascape(shared, quality);
scene.add(aquascape);
var foliage = makeFoliage(rand, quality, shared);
scene.add(foliage.mesh, foliage.mesh2);
scene.add(makeSnow(rand, Math.round(620 * quality), shared));
var bubbles = makeBubbles(rand, Math.round(14 * quality), shared);
scene.add(bubbles);
var dust = makeDust(rand, shared);
scene.add(dust);
bubbles.userData.sim.setFlow(dust.userData.sim.velocityAt);
var water = makeWater(shared);
scene.add(water);

var school = FishSchool(rand, { count: coarse ? 8 : 12, geometry: fallbackFishGeometry(), scaleBase: coarse ? 0.36 : 0.42, scaleVar: coarse ? 0.15 : 0.18, uniforms: shared });
scene.add(school.group);

var FISH_MODELS = [
  { name: 'barramundi', file: 'assets/barramundi.glb', props: null },
  { name: 'goldfish', file: 'assets/goldfish.glb', props: [0.46, 0.23, 0.13] },
  { name: 'piranha', file: 'assets/piranha.glb', props: [0.46, 0.24, 0.12] },
  { name: 'trout', file: 'assets/trout.glb', props: [0.46, 0.18, 0.10] },
  { name: 'kingfish', file: 'assets/kingfish.glb', props: [0.46, 0.17, 0.06] }
];
function loadFishModel(file) {
  return new Promise(function (res) {
    new GLTFLoader().load(file, function (gltf) {
      gltf.scene.updateMatrixWorld(true);
      var src = null, mat = null;
      var mats = [];
      gltf.scene.traverse(function (o) { if (o.isMesh && !src) { src = o; mat = o.material; } if (o.isMesh && o.material) mats.push(o.material); });
      if (!src || !mat || !mat.map) { res(null); return; }
      var g = src.geometry.clone();
      g.applyMatrix4(src.matrixWorld);
      var best = function (key) { for (var qm = 0; qm < mats.length; qm++) if (mats[qm][key]) return mats[qm][key]; return null; };
      res({ name: file.split('/').pop().replace('.glb', ''), geometry: prepareRealFishGeometry(g), maps: { map: best('map'), normalMap: best('normalMap'), roughnessMap: best('roughnessMap'), metalnessMap: best('metalnessMap'), aoMap: best('aoMap') } });
    }, undefined, function () { res(null); });
  });
}

// pellets: the same feeding as main.js
var pelletGeo = new THREE.SphereGeometry(0.05, 8, 6);
var pelletMat = new THREE.MeshStandardMaterial({ color: 0xd8823a, roughness: 0.9 });
var pellets = new THREE.InstancedMesh(pelletGeo, pelletMat, 64);
pellets.count = 0;
pellets.frustumCulled = false;
pellets.userData.rt = { kind: 'pellet' };
scene.add(pellets);
var pelletList = [];

var lights = {
  sunPos: key.position, sunTarget: key.target.position, sunColor: key.color, sunIntensity: key.intensity,
  sunAngle: key.angle, sunPenumbra: key.penumbra, waterY: WATER_Y,
  hemiSky: hemi.color, hemiGround: hemi.groundColor, ambient: amb.color,
  points: [
    { pos: scatter.position, color: scatter.color, intensity: scatter.intensity, range: scatter.distance },
    { pos: bounce.position, color: bounce.color, intensity: bounce.intensity, range: bounce.distance },
    { pos: side.position, color: side.color, intensity: side.intensity, range: side.distance }
  ],
  fills: [
    { pos: fill.position, target: fill.target.position, color: fill.color, intensity: fill.intensity },
    { pos: fillL.position, target: fillL.target.position, color: fillL.color, intensity: fillL.intensity }
  ],
  fogColor: new THREE.Color(0x0b1e14), fogDensity: 0.022,
  // the shafts carry the colour of the sunlight itself, not the colour of the water
  volColor: new THREE.Color().setRGB(1.0, 0.96, 0.84), volDensity: 0.034,
  // the same absorption the WebGL path uses: the water takes the red out with distance
  absorb: [0.028, 0.006, 0.010], aoRadius: 1.6,
  // the broad halo around the beam, matching the WebGL shaft shader
  wideOuter: Math.cos(0.34), wideInner: Math.cos(0.10), wideWeight: 0.05,
  exposure: 0.95, bloom: 0.30, vignette: 0.62, grain: 0.016
};

var rt = null;
var flow = createFlow();
window.__aq = { scene: scene, camera: camera, school: school, THREE: THREE, quality: quality, ready: false, fish: 'pending', renderer: 'webgpu-raytraced', stats: {}, guard: { on: false, step: 0 }, lights: lights, bubbles: bubbles, dust: dust, flow: flow, aquascape: aquascape, churn: churnSand, churnCount: function () { return churnCount; }, frame: function () { return frameNo; } };

// the fish go into the scene first: the ray tracer bakes the scene once, and it has to see the real species meshes
var ok = [], props = [], pending = 0, started = false, photoImage = null, refFish = null;
window.__aq.school = school;
function startRenderer() {
  if (started) return;
  started = true;
  if (refFish) { window.__aq.fish = 'ref:1'; window.__aq.species = school.speciesNames || []; }
  else if (ok.length) { school.setProportions(props); school.setReal(ok); window.__aq.fish = 'real:' + ok.length; window.__aq.species = school.speciesNames || []; }
  else { window.__aq.fish = 'procedural'; }
  createRTRenderer({ canvas: canvas, camera: camera, scene: scene, lights: lights, detail: det, quality: quality, offscreen: qs.has('offscreen'), fishShared: school.shared, photo: photoImage, flow: flow,
    applyBed: function () { applyBed(floorMesh, dust.userData.sim); } }).then(function (r) {
    rt = r;
    window.__aq.stats = r.stats;
    window.__aq.rt = r;
    window.__aq.readFrame = function () { return r.readFrame(); };
    // a lost device leaves a black canvas for good: hand over to the WebGL path instead of showing nothing
    if (!qs.has('offscreen')) setInterval(function () {
      if (r.lost && r.lost() && !qs.has('keep') && !qs.has('rtfail')) location.replace(location.pathname + '?fallback=1');
    }, 1000);
    var dpr = renderDpr(window.innerWidth);
    setSize(Math.round(window.innerWidth * dpr), Math.round(window.innerHeight * dpr));
    window.__aq.ready = true;
    frame();
  }).catch(function (err) {
  console.warn('WebGPU renderer failed:', err && err.message);
  window.__aq.stats.error = String(err && err.message);
  window.__aq.rtFail = String(err && err.message);
  if (!qs.has('keep') && !qs.has('rtfail')) location.replace(location.pathname + '?fallback=1');   // main.js picks up the WebGL path
  });
}
loadPhoto(function (tex) {
  if (tex) { photoImage = tex.image; shared.uPhoto.value = tex; }
  // the reference site's own goldfish, as in the WebGL path; the five species are the fallback
  loadRefFish(shared, BEAM_Z + 1.5, function (ref) {
    if (ref && !qs.has('fivefish')) {
      try {
        school.setProportions([ref.proportions]);
        if (school.setRefFish(ref)) { refFish = ref; startRenderer(); return; }
      } catch (e) { console.warn('refFish', e); }
    }
    pending = FISH_MODELS.length;
    FISH_MODELS.forEach(function (m) {
      loadFishModel(m.file).then(function (r) {
        if (r) { ok.push(r); props.push(m.props || [0.46, 0.215, 0.085]); }
        pending--;
        if (!pending) startRenderer();
      });
    });
  });
});
setTimeout(startRenderer, 60000);   // the models never arrived: go on with the procedural school

// ---- sizing ----
var dprScale = 1;
var MIN_RENDER_W = qs.has('minw') ? Math.max(0, parseFloat(qs.get('minw')) || 0) : 2048;   // at least 2K internally
function renderDpr(w) {
  var d = Math.min(window.devicePixelRatio || 1, quality >= 1 ? 2 : 1.25) * dprScale;
  if (MIN_RENDER_W > 0 && w * d < MIN_RENDER_W) d = MIN_RENDER_W / w;
  return d;
}
function setSize(w, h) {
  w = Math.max(320, w); h = Math.max(240, h);
  if (rt) rt.setSize(w, h);
  camera.aspect = w / h;
  camera.fov = w / h < 0.8 ? 60 : 50;
  camera.updateProjectionMatrix();
  shared.uPx.value = h / (2 * Math.tan(camera.fov * Math.PI / 360));
}
window.addEventListener('resize', function () {
  var dpr = renderDpr(window.innerWidth);
  setSize(Math.round(window.innerWidth * dpr), Math.round(window.innerHeight * dpr));
});

// ---- interaction (same as main.js) ----
var pointerNDC = new THREE.Vector2(0, 0);
var raycaster = new THREE.Raycaster();
var plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -(BEAM_Z + 1.5));
var hit = new THREE.Vector3();
var hovered = false;
var MID_Z = BEAM_Z + 1.5, MID_Y = -H_FLOOR + 3.0;
function ndc(ev) {
  var r = canvas.getBoundingClientRect();
  pointerNDC.x = ((ev.clientX - r.left) / r.width) * 2 - 1;
  pointerNDC.y = -((ev.clientY - r.top) / r.height) * 2 + 1;
}
function aimPoint() {
  raycaster.setFromCamera(pointerNDC, camera);
  if (!raycaster.ray.intersectPlane(plane, hit)) return false;
  hit.x = clamp(hit.x, -2.0, 2.0);
  hit.y = clamp(hit.y, -H_FLOOR + 0.8, WATER_Y - 0.9);
  hit.z = MID_Z;
  return true;
}
// the sand under the cursor: march the pointer ray against the sand height field (the old code hit a fixed
// plane at z = MID_Z, so a click on the near sand still churned the far pool)
var sandHitOut = { x: 0, y: 0, z: 0 };
function sandHit() {
  raycaster.setFromCamera(pointerNDC, camera);
  var o = raycaster.ray.origin, d = raycaster.ray.direction;
  if (d.y > -0.02) return null;
  var prev = 0.4;
  for (var t = 0.8; t < 48; t += 0.3) {
    var x = o.x + d.x * t, y = o.y + d.y * t, z = o.z + d.z * t;
    if (z < -14.5) break;
    if (y <= -H_FLOOR + floorHeight(x, z)) {
      var a = prev, b = t;
      for (var k = 0; k < 12; k++) {
        var m = (a + b) * 0.5, mx = o.x + d.x * m, my = o.y + d.y * m, mz = o.z + d.z * m;
        if (my <= -H_FLOOR + floorHeight(mx, mz)) b = m; else a = m;
      }
      var hx = o.x + d.x * b, hy = o.y + d.y * b, hz = o.z + d.z * b;
      if (Math.abs(hx) > wallSurface(hz, hy, hx >= 0 ? 1 : -1) - 0.12) return null;
      sandHitOut.x = hx; sandHitOut.y = -H_FLOOR + floorHeight(hx, hz); sandHitOut.z = hz;
      return sandHitOut;
    }
    prev = t;
  }
  return null;
}
// churn the bed: a dust cloud and a puff of bubbles, the fish come to root
var churnCount = 0;
function churnSand(x, z, power) {
  power = power || 1;
  x = clamp(x, -1.9, 1.9); z = clamp(z, -11.8, 0.2);
  var y = -H_FLOOR + floorHeight(x, z);
  dust.userData.sim.churn(x, z, power);
  bubbles.userData.sim.puff(x, y + 0.04, z, power);
  school.dropFood(new THREE.Vector3(x, y + 0.55, z));
  churnCount++;
  bump('churn');
}
function churnRandom(power) {
  var x = (Math.random() * 2 - 1) * 1.45, z = BEAM_Z + 1.5 + (Math.random() * 2 - 1) * 2.2;
  churnSand(x, z, power || 0.9 + Math.random() * 0.35);
}

canvas.addEventListener('pointermove', function (ev) { ndc(ev); hovered = true; });
canvas.addEventListener('pointerleave', function () { hovered = false; });
canvas.addEventListener('pointerdown', function (ev) {
  ndc(ev);
  if (ev.button === 0) {
    var sp = sandHit();
    if (sp) { churnSand(sp.x, sp.z, 1.0); return; }
  }
  if (aimPoint()) {
    if (hit.y < -H_FLOOR + 1.55 && ev.button === 0) { churnSand(hit.x, hit.z, 1.0); return; }
    school.dropFood(hit); pelletList.push(hit.clone()); if (pelletList.length > 64) pelletList.shift(); pellets.count = pelletList.length; bump('feed');
  }
});
window.addEventListener('keydown', function (ev) {
  if (ev.code === 'Space') { ev.preventDefault(); school.setAttractor(new THREE.Vector3(0, MID_Y, MID_Z), 0); bump('reset'); }
  if (ev.key === 'f' || ev.key === 'F') { dropRandom(); }
  if (ev.key === 'g' || ev.key === 'G') { churnRandom(); }
  if (ev.code === 'Escape' || ev.code === 'Digit0') { zoomAt(0.5, 0.5, 5); }   // a factor this large clamps back to the full view
});
// ---- the view: a rectangle over the scene (centre + zoom), the same model as the WebGL path and
// the reference site.  The wheel zooms about the point under the pointer, the centre is clamped
// so the rectangle never leaves the scene, and the camera eases toward it.
var view = { x: 0.5, y: 0.5, z: 1 }, viewNow = { x: 0.5, y: 0.5, z: 1 };
var ZOOM_MIN = 0.405;
function zoomAt(px, py, f) {
  var q = clamp(view.z * f, ZOOM_MIN, 1);
  var inside = function (v) { return clamp(v, q * 0.5, 1 - q * 0.5); };
  view.x = inside(view.x + (px - 0.5) * (view.z - q));
  view.y = inside(view.y + (py - 0.5) * (view.z - q));
  view.z = q;
  hint.textContent = q < 0.998 ? '滚轮拉远 · Esc 回到全景' : HINT;
}
canvas.addEventListener('wheel', function (ev) {
  if (ev.ctrlKey || ev.metaKey) return;
  ev.preventDefault();
  var d = ev.deltaY * (ev.deltaMode === 1 ? 24 : ev.deltaMode === 2 ? window.innerHeight : 1);
  zoomAt(ev.clientX / window.innerWidth, ev.clientY / window.innerHeight, Math.exp(clamp(d * 0.0019, -0.37, 0.37)));
}, { passive: false });
function dropRandom() {
  var a = Math.random() * 6.28, r = Math.random() * 1.5;
  var p = new THREE.Vector3(Math.sin(a) * r, MID_Y - 2.0 + Math.random() * 3.0, MID_Z + Math.cos(a) * r);
  school.dropFood(p); pelletList.push(p);
  if (pelletList.length > 64) pelletList.shift();
  pellets.count = pelletList.length;
  bump('feed');
}
var hint = document.getElementById('hint');
var HINT = '移动鼠标引鱼 · 点击投喂 · 点击沙底/G 翻沙 · 滚轮拉近 · 空格散开';
document.getElementById('feed').addEventListener('click', dropRandom);
document.getElementById('churn').addEventListener('click', function () { churnRandom(); });
document.getElementById('reset').addEventListener('click', function () { school.setAttractor(new THREE.Vector3(0, MID_Y, MID_Z), 0); bump('reset'); });
function bump(kind) {
  hint.textContent = kind === 'feed' ? '鱼群正在抢食…' : kind === 'churn' ? '沙土翻起来了…' : '已让出指挥，鱼群自由游动';
  clearTimeout(bump._t);
  bump._t = setTimeout(function () { hint.textContent = HINT; }, 2200);
}

// ---- frame loop with the same frame-rate guard as main.js, but only resolution steps ----
var clock = new THREE.Clock();
var camTarget = new THREE.Vector3(0, LOOK_Y, BEAM_Z);
var dummy = new THREE.Object3D();
var frameNo = 0;
var nextChurn = 6.0 + Math.random() * 5.0;
var guard = { on: !qs.has('noguard'), step: 0, settle: 6.0, n: 0, slow: 0, sum: 0, bad: 0, lastAvg: 0, checking: false };
function guardFrame(rawDt, t) {
  if (!guard.on || document.hidden) return;
  if (t < guard.settle) { guard.n = 0; guard.slow = 0; guard.sum = 0; return; }
  if (rawDt > 0.5) return;
  var gd = Math.min(rawDt, 0.1);
  guard.n++; guard.sum += gd; if (gd > 1 / 45) guard.slow++;
  if (guard.n < 45) return;
  var avg = guard.sum / guard.n, bad = guard.slow > guard.n * 0.6;
  guard.n = 0; guard.slow = 0; guard.sum = 0;
  if (guard.checking) {
    if (avg < guard.lastAvg * 0.82 || avg < 1 / 45) { guard.checking = false; return; }   // the step worked
    if (avg > guard.lastAvg * 1.15) guard.step = Math.max(0, guard.step - 1);             // it cost quality for nothing: undo one
    guard.checking = false; guard.bad = 0;
    return;
  }
  if (!bad) { guard.bad = 0; return; }
  if (++guard.bad < 3 || guard.step >= 3) return;
  guard.bad = 0; guard.lastAvg = avg; guard.checking = true;
  guard.step = Math.min(guard.step + 1, 3);
  dprScale = guard.step === 1 ? 0.8 : (guard.step === 2 ? 0.65 : 0.5);
  if (rt && rt.stats) { if (guard.step >= 2) rt.settings.reflect = false; }
  guard.settle = t + 2.5;
  var dpr = renderDpr(window.innerWidth);
  setSize(Math.round(window.innerWidth * dpr), Math.round(window.innerHeight * dpr));
}

async function frame() {   // rt.render is async: we await it so only one frame is ever in flight (backpressure)
  requestAnimationFrame(frame);
  if (!rt) return;
  var rawDt = clock.getDelta();
  var dt = Math.min(rawDt, 0.05);
  var t = clock.elapsedTime;
  guardFrame(rawDt, t);

  if (hovered && aimPoint()) {
    school.setAttractor(hit, 0.85);
    camTarget.set(hit.x * 0.30, LOOK_Y + (hit.y - LOOK_Y) * 0.28, BEAM_Z);
  }
  if (t > nextChurn) { nextChurn = t + 16.0 + Math.random() * 14.0; if (window.__aq.autoChurn !== false) churnRandom(0.65 + Math.random() * 0.35); }
  school.update(dt, t);
  flow.update(t, school.state());
  dust.userData.sim.fish(flow.A, flow.B);
  shared.uTime.value = t;

  camera.position.x = Math.sin(t * 0.10) * 0.55;
  camera.position.y = CAM_Y + Math.sin(t * 0.16) * 0.20;
  camera.lookAt(camTarget.x, camTarget.y, camTarget.z);
  var kv = 1 - Math.exp(-dt * 9.2);
  viewNow.x += (view.x - viewNow.x) * kv; viewNow.y += (view.y - viewNow.y) * kv; viewNow.z += (view.z - viewNow.z) * kv;
  var vw = window.innerWidth, vh = window.innerHeight;
  camera.setViewOffset(vw, vh, (viewNow.x - viewNow.z * 0.5) * vw, (viewNow.y - viewNow.z * 0.5) * vh, viewNow.z * vw, viewNow.z * vh);

  for (var pi = 0; pi < pelletList.length; pi++) {
    dummy.position.copy(pelletList[pi]);
    dummy.rotation.set(t * 2 + pi, t * 1.4, 0);
    dummy.updateMatrix();
    pellets.setMatrixAt(pi, dummy.matrix);
  }
  if (pelletList.length) pellets.instanceMatrix.needsUpdate = true;

  try { await rt.render(t); } catch (e) { /* keep the loop alive */ }
  frameNo++;
}
