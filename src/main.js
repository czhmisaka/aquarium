// ---- 可交互鱼缸 / Interactive Koi Tank ----
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { H_FLOOR, BEAM_Z, SUN_POS, SUN_AIM, WATER_Y, wallSurface } from './config.js';
import { mulberry32, clamp } from './util.js';
import { makeWall, makeFloor, makePebbles, makeSnow, makeBubbles, makeMoss, makeDust, floorHeight, bindBed, applyBed } from './environment.js';
import { makeDetailTextures } from './detail.js';
import { loadPhoto } from './photos.js';
import { makeWater } from './water.js';
import { makeFoliage } from './foliage.js';
import { FishSchool, prepareRealFishGeometry, fallbackFishGeometry } from './fish.js';
import { createPost } from './post.js';
import { makeHabitat, loadHabitatPhotos, habitatCrop } from './habitat.js';
import { loadRefFish } from './refish.js';
import { createFlow, FLOW_N } from './flow.js';
import { makeAquascape } from './aquascape.js';

var qs = new URLSearchParams(location.search);
var coarse = !!(window.matchMedia && window.matchMedia('(pointer: coarse)').matches) || Math.min(window.innerWidth, window.innerHeight) < 700;
var quality = qs.has('q') ? clamp(parseFloat(qs.get('q')) || 1, 0.2, 1) : (coarse ? 0.55 : 1);
var rand = mulberry32(20261205);

var canvas = document.getElementById('gl');
var renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: false, depth: false, stencil: false, alpha: false, powerPreference: 'high-performance' });
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.NoToneMapping;
renderer.info.autoReset = false;

var scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d2a1c);   // open water: the far end of the cleft dissolves into the colour of the water
scene.fog = new THREE.FogExp2(0x0b1e14, 0.022);

var det = makeDetailTextures(quality >= 1 ? 512 : 256);   // tileable relief + albedo maps for rock, sand and stones
var photoPlaceholder = new THREE.DataTexture(new Uint8Array([120, 120, 120, 255]), 1, 1);
photoPlaceholder.colorSpace = THREE.SRGBColorSpace; photoPlaceholder.needsUpdate = true;
var shared = { uTime: { value: 0 }, uCaus: { value: 1.0 }, uPx: { value: 800 }, uDetA: { value: det.rock }, uDetB: { value: det.sand },
  uPhoto: { value: photoPlaceholder },
  uCausTex: { value: null }, uLPos: { value: new THREE.Vector3(0, 13, -8) }, uLDir: { value: new THREE.Vector3(0, -1, 0.1).normalize() },
  uRipple: { value: [0, 1, 2, 3, 4, 5, 6, 7].map(function () { return new THREE.Vector4(0, 0, -100, 0); }) },   // the rings of the last bursts
  uRefl: { value: null }, uReflMat: { value: new THREE.Matrix4() } };
// the fish wake flow field, shared by the foliage and the water surface
var flow = createFlow();
var wakeA = [], wakeB = [];
for (var wi = 0; wi < FLOW_N; wi++) { wakeA.push(new THREE.Vector4()); wakeB.push(new THREE.Vector4()); }
shared.uWakeA = { value: wakeA }; shared.uWakeB = { value: wakeB };

// the camera floats in the mouth of the cleft, a little under the surface, looking down it
var camera = new THREE.PerspectiveCamera(50, 1, 0.1, 120);
var CAM_Y = -0.6, CAM_Z = 6.4, LOOK_Y = -H_FLOOR + 2.6;
camera.position.set(0, CAM_Y, CAM_Z);
camera.lookAt(0, LOOK_Y, BEAM_Z);

// ---- light: the sun, far above the surface. Its rays come down almost parallel; the ripples focus them into shafts ----
// 0.26 rad is a 10.6-unit radius at the sand, wider than the whole cleft: everything was evenly lit and
  // the shaft read as a wash.  0.13 gives a pool about 5 units across, so the walls fall into the penumbra
  // and the beam has an edge.  The volumetric pass takes its cone from this, so the shaft narrows with it.
  var key = new THREE.SpotLight(0xfff0d8, 4.5, 0, 0.16, 0.74, 0);   // decay 0: sunlight does not dim on the way down
key.position.set(SUN_POS[0], SUN_POS[1], SUN_POS[2]);
key.target.position.set(SUN_AIM[0], SUN_AIM[1], SUN_AIM[2]);
key.castShadow = true;
var smap = quality >= 1 ? 4096 : 2048;   // 2048 left the leaf shadows at seven texels across a leaflet
key.shadow.mapSize.set(smap, smap);
key.shadow.camera.near = 10; key.shadow.camera.far = 60;
key.shadow.bias = -0.00012;
key.shadow.normalBias = 0.02;
scene.add(key, key.target);
scene.add(new THREE.HemisphereLight(0xa4c8a8, 0x1a1a0e, 0.56));   // the sky through the surface from above, the dark bottom from below
scene.add(new THREE.AmbientLight(0x1c2e20, 0.50));
var scatter = new THREE.PointLight(0xc2dcbc, 3.3, 30, 1.6);   // light scattered out of the shafts onto the walls
scatter.position.set(0, -1.5, BEAM_Z + 1.5);
scene.add(scatter);
var bounce = new THREE.PointLight(0xfff0cc, 2.8, 16, 2);   // the lit sand throwing light back up
bounce.position.set(0, -H_FLOOR + 3.0, BEAM_Z + 1.5);
scene.add(bounce);
var side = new THREE.PointLight(0xdcefd2, 2.9, 13, 2);   // scattered light on the walls near the lens
side.position.set(0.2, -1.0, 0.0);
scene.add(side);
var fill = new THREE.DirectionalLight(0xd2e6c8, 0.46);   // light scattered toward the lens: it is what makes a flank readable
fill.position.set(0, 3, 14);
fill.target.position.set(0, -3, -7);
scene.add(fill, fill.target);
var fillL = new THREE.DirectionalLight(0xa6ccae, 0.30);   // a little sky light from the lens side, so the dark wall keeps its relief
fillL.position.set(4, 9, 10);
fillL.target.position.set(-3, -2, -8);
scene.add(fillL, fillL.target);

// ---- the reference site's own riverbank photographs, borrowed for the rock ----
loadPhoto(function (tex) { if (tex) shared.uPhoto.value = tex; });

// ---- the scene.  Portrait runs on the habitat photograph instead, so the whole cleft lives
// in one group that can stand down without touching the school or the particles ----
var canyon = new THREE.Group();
var rock = new THREE.Group();          // the cleft itself: walls, floor, stones, water
rock.add(makeWall(rand, -1, shared), makeWall(rand, 1, shared));
var floorMesh = makeFloor(rand, shared);   // the sand bed: its vertices are re-sampled from the sediment solver's bed map
bindBed(floorMesh);
rock.add(floorMesh);
rock.add(makePebbles(rand, quality, shared));
var moss = makeMoss(shared, quality);   // fuzz shells on the walls + the mossy stone
rock.add(moss);
var aquascape = makeAquascape(shared, quality);   // dead branches, twigs and mossy boulders
rock.add(aquascape);
var water = makeWater(shared);
rock.add(water);
var foliage = makeFoliage(rand, quality, shared);
// portrait keeps the planted foreground (the reference site draws its banks and leaves in 3D over
// the photograph too) and drops the cleft, which would only show as rock in mid-air
canyon.add(rock, foliage.mesh, foliage.mesh2);   // the foliage hides per-mode in applyMode()
scene.add(canyon);
scene.add(makeSnow(rand, Math.round(620 * quality), shared));
var bubbles = makeBubbles(rand, Math.round(14 * quality), shared);
scene.add(bubbles);
var dust = makeDust(rand, shared);
scene.add(dust);

// ---- the habitat: the reference site's photograph as a full backdrop, OPT-IN ONLY (?hab=on) ----
// The background must not be a picture: a phone that shows a flat photograph with fish on top
// does not read as this scene at all, it reads as a bug.  The 3D cleft is the scene on every
// screen size; the photograph is only ever the far layer inside it (see updateBackdrop below).
var habitat = makeHabitat();
scene.add(habitat.mesh);
var habPhotos = { wide: null, tall: null };
if (qs.get('hab') === 'on') loadHabitatPhotos(function (ph) { habPhotos = ph; applyMode(); });

// a tall frame shows a narrow slice of the cleft, so the same fish crowd it: scale them down a little
var tall0 = window.innerHeight > window.innerWidth;
var school = FishSchool(rand, { count: coarse ? 8 : 12, geometry: fallbackFishGeometry(),   // the reference fish is 30k triangles each // the reference fish is 1.7 long in its own frame (body 1.0 + its flowing tail), so the scale that
  // gives the same on-screen size as the others is that much smaller
  scaleBase: tall0 ? 0.36 : 0.42, scaleVar: tall0 ? 0.15 : 0.18, uniforms: shared });
scene.add(school.group);
// the real fish: five species. barramundi (Khronos CC0) plus four from a CC0 reef-fish pack, split per species.
if (qs.has('fallback')) window.__webglFallback = true;
var FISH_MODELS = [
  { name: 'barramundi', file: 'assets/barramundi.glb', props: null },
  { name: 'goldfish', file: 'assets/goldfish.glb', props: [0.46, 0.23, 0.13] },
  { name: 'piranha', file: 'assets/piranha.glb', props: [0.46, 0.24, 0.12] },
  { name: 'trout', file: 'assets/trout.glb', props: [0.46, 0.18, 0.10] },
  { name: 'kingfish', file: 'assets/kingfish.glb', props: [0.46, 0.17, 0.06] }
];
function loadFishModel(file) {
  return new Promise(function (res) {
    var gload = new GLTFLoader();
    gload.load(file, function (gltf) {
      gltf.scene.updateMatrixWorld(true);
      var src = null, mat = null;
      var mats = [];
      gltf.scene.traverse(function (o) { if (o.isMesh && !src) { src = o; mat = o.material; } if (o.isMesh && o.material) mats.push(o.material); });
      if (!src || !mat || !mat.map) { res(null); return; }
      var g = src.geometry.clone();
      g.applyMatrix4(src.matrixWorld);   // some packs turn the mesh half a turn about Y: bake it in
      var aniso = Math.min(4, renderer.capabilities.getMaxAnisotropy());
      [mat.map, mat.normalMap, mat.roughnessMap].forEach(function (t) { if (t) t.anisotropy = aniso; });
      var best = function (key) { for (var qm = 0; qm < mats.length; qm++) if (mats[qm][key]) return mats[qm][key]; return null; };
      res({ name: file.split('/').pop().replace('.glb', ''), geometry: prepareRealFishGeometry(g), maps: { map: best('map'), normalMap: best('normalMap'), roughnessMap: best('roughnessMap'), metalnessMap: best('metalnessMap'), aoMap: best('aoMap'), blend: !!mat.transparent } });
    }, undefined, function (e) { console.error('fish load', file, e && (e.message || e.type)); res(null); });
  });
}
// the fish is the reference site's own goldfish; the five species only step in if it fails to load
var ok = [], props = [];
loadRefFish(shared, BEAM_Z + 1.5, function (ref) {
  if (ref && !qs.has('fivefish')) {
    try {
      school.setProportions([ref.proportions]);
      if (school.setRefFish(ref)) {
        window.__aq.fish = 'ref:1'; window.__aq.species = school.speciesNames || []; window.__aq.ready = true;
        return;
      }
    } catch (e) { console.error('refFish', e); }
  }
  loadFiveSpecies();
});
function loadFiveSpecies() {
  var pendingFish = FISH_MODELS.length;
  FISH_MODELS.forEach(function (m) {
    loadFishModel(m.file).then(function (r) {
      if (r) { ok.push(r); props.push(m.props || [0.46, 0.215, 0.085]); }
      pendingFish--;
      if (!pendingFish) applyFish();   // one split across all species: setReal only ever sees the full roster
    });
  });
}
function applyFish() {
  if (!ok.length) return;
  try {
    school.setProportions(props); school.setReal(ok);
    window.__aq.fish = 'real:' + ok.length;
    window.__aq.species = school.speciesNames || [];
    window.__aq.ready = true;
  } catch (e) { console.error('applyFish', e); }
}

var pelletGeo = new THREE.SphereGeometry(0.05, 8, 6);
var pelletMat = new THREE.MeshStandardMaterial({ color: 0xd8823a, roughness: 0.9 });
var pellets = new THREE.InstancedMesh(pelletGeo, pelletMat, 64);
pellets.count = 0;
pellets.frustumCulled = false;
pellets.castShadow = true;
scene.add(pellets);
var pelletList = [];

// MSAA stays on at every pixel count and every frame rate: the scene is full of thin geometry
// (fin rays, leaf edges, blades) and a jagged frame is worse than a slow one.  When the GPU
// cannot keep up, the guard below gives up resolution instead.
var DPR_CAP = quality >= 1 ? 2 : 1.25;
var post = createPost(renderer, { quality: quality, key: key, msaa: qs.has('msaa') ? parseInt(qs.get('msaa'), 10) : undefined,
  reflect: { hide: [water], waterY: WATER_Y, uTex: shared.uRefl, uMat: shared.uReflMat } });
post.setBubbles(bubbles);   // drawn after the scene, because they refract it
post.setDust(dust.userData.densityTex, dust.userData.grid);   // the sediment field: the volumetric pass ray-marches it
bubbles.userData.sim.setFlow(dust.userData.sim.velocityAt);   // the water's motion carries the bubbles (and their zigzag)
shared.uCausTex.value = post.caustic;
shared.uLPos.value.copy(key.position);
shared.uLDir.value.copy(key.target.position).sub(key.position).normalize();
post.vol.uWaterY.value = WATER_Y;
post.vol.uLightCol.value.setRGB(1.0, 0.96, 0.84);
post.vol.uDensity.value = 0.034;
// ---- far field: the reference site's own photograph as a matte painting ----
// The deep end of the cleft is where the procedural scene has the least to show, so the
// photograph takes over there.  It is projected from the REST pose of the camera (a fixed
// pose, so it stays anchored in the world while the live camera sways and zooms) and fades
// in with distance inside the composite pass.  The reference lens is much longer than the
// live one: the far walls sit within about 11 degrees of the axis, and the whole photograph
// has to fit inside that cone or only its dark centre would ever be seen.  Without the
// photograph nothing changes.
var backCam = new THREE.PerspectiveCamera(parseFloat(qs.get('backfov') || '26'), 1, 0.1, 200);
backCam.position.set(0, CAM_Y, CAM_Z);
backCam.lookAt(0, LOOK_Y, BEAM_Z);
backCam.updateMatrixWorld(true);
var backVP = new THREE.Matrix4();
function updateBackdrop() {
  backCam.aspect = window.innerWidth / window.innerHeight;
  backCam.updateProjectionMatrix();
  backVP.multiplyMatrices(backCam.projectionMatrix, backCam.matrixWorldInverse);
  post.composite.uBackVP.value.copy(backVP);
}
updateBackdrop();
var BACK_GAIN = parseFloat(qs.get('backgain') || '0.9');
new THREE.TextureLoader().load(window.innerWidth / window.innerHeight >= 0.91 ? 'assets/photo/mature-wide-VGTVLZPF.webp' : 'assets/photo/mature-tall-ZVJUMRYX.webp',
  function (t) {
    t.colorSpace = THREE.SRGBColorSpace;
    t.minFilter = THREE.LinearFilter; t.magFilter = THREE.LinearFilter;
    t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
    post.composite.tBack.value = t;
    post.composite.uBack.value.z = BACK_GAIN;
  }, undefined, function () { /* no photograph: the far end stays fog */ });
// ---- portrait runs on the habitat photograph ----
// The cleft is a nice desktop scene and a bad phone one: on a phone the walls eat the frame
// and the fish end up squeezed into the middle third.  Portrait therefore does what the
// reference site does: the photograph fills the screen and the school swims over it.  The
// composite pass puts the picture's own colours back where nothing was drawn, so what you
// see is the photograph, not a tone-mapped copy of it.  ?hab=off forces the cleft on a phone.
function applyMode() {
  // off unless ?hab=on: the scene is the 3D cleft, on every screen size
  var portrait = qs.get('hab') === 'on';
  var photo = portrait ? habPhotos.tall : habPhotos.wide;
  if (portrait && !photo) return;                 // wait for the photograph to arrive
  canyon.visible = true;
  rock.visible = !portrait;
  habitat.mesh.visible = portrait;
  if (photo) {
    var aspect = window.innerWidth / window.innerHeight;
    var crop = habitatCrop(aspect, portrait);
    var hu = habitat.uniforms;
    hu.uHabitat.value = photo;
    hu.uCrop.value.set(crop[0], crop[1]);
    hu.uAspect.value = aspect;
    // the sun sits where the photograph's own shaft comes from, which depends on the crop
    hu.uSun.value.set(0.5 + ((portrait ? 0.28 : 0.30) - 0.5) / crop[0], 1.0);
  }
  // the foliage is planted along the cleft's walls, so in portrait it hangs in front of the
  // photograph and covers the middle of the picture: it stands down with the cleft
  foliage.mesh.visible = !portrait;
  foliage.mesh2.visible = !portrait;
  post.composite.uHabOn.value = portrait ? 1 : 0;
  // the photograph is already a finished picture: no vignette, grain or absorption to speak of
  post.composite.uVig.value = portrait ? 0.14 : 0.42;
  post.composite.uGrain.value = portrait ? 0.006 : 0.016;
  post.composite.uSat.value = portrait ? 1.0 : 1.12;
  post.composite.uAbsorb.value.set(portrait ? 0.004 : 0.022, portrait ? 0.0015 : 0.007, portrait ? 0.0025 : 0.026);
  post.vol.uDensity.value = portrait ? 0.010 : 0.034;
  document.body.classList.toggle('habitat', portrait);
}
applyMode();

// frame-rate guard: when most frames are slow, give up resolution; a step that buys nothing is undone
var dprScale = 1;
var DPR_STEPS = [0.85, 0.7, 0.6];
// the internal buffer is never narrower than this: a 1440-wide window still renders at 2K and the
// browser downsamples it.  ?minw=0 turns the floor off, ?minw=N sets another one.
// desktop: 2K.  On a phone the same 2K would be ~6 MP after MSAA and unplayable, so the mobile floor
// is 1440; ?minw=2048 forces 2K on it too.
var MIN_RENDER_W = qs.has('minw') ? Math.max(0, parseFloat(qs.get('minw')) || 0) : (coarse ? 1440 : 2048);
var guard = { on: !qs.has('noguard'), step: 0, settle: 6.0, n: 0, slow: 0, sum: 0, bad: 0, lastAvg: 0, checking: false, dpr0: 1 };
function guardFrame(rawDt, t) {
  if (!guard.on || document.hidden) return;
  if (t < guard.settle) { guard.n = 0; guard.slow = 0; guard.sum = 0; return; }
  if (rawDt > 0.5) return;   // tab switch or a breakpoint, not a slow GPU
  var gd = Math.min(rawDt, 0.1);   // one hitch (shader compile, GC) counts as one slow frame, not as a trend
  guard.n++; guard.sum += gd; if (gd > 1 / 45) guard.slow++;
  if (guard.n < 45) return;
  var avg = guard.sum / guard.n, bad = guard.slow > guard.n * 0.6;
  guard.n = 0; guard.slow = 0; guard.sum = 0;
  if (guard.checking) {
    guard.checking = false;
    if (avg > guard.lastAvg * 0.92) {   // the step bought nothing: the limit is not the GPU (30 Hz panel, throttled tab)
      dprScale = guard.dpr0;
      guard.on = false;
      resize();
      return;
    }
  }
  if (!bad) { guard.bad = 0; return; }
  if (++guard.bad < 3 || guard.step >= DPR_STEPS.length) return;
  guard.bad = 0; guard.lastAvg = avg; guard.checking = true;
  guard.dpr0 = dprScale;
  if (avg > 1 / 24) guard.step = Math.min(guard.step + 1, DPR_STEPS.length - 1);   // far too slow: skip a step
  dprScale = DPR_STEPS[guard.step];
  guard.step++;
  guard.settle = t + 2.5;
  resize();
}
if (qs.has('debug')) post.composite.uDebug.value = parseFloat(qs.get('debug'));

// ---- interaction ----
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
// the sand under the cursor: march the pointer ray against the sand height field.  The old code intersected a
// fixed plane at the pool (z = MID_Z), so a click on the sand near the lens still churned the far pool.
var sandHitOut = { x: 0, y: 0, z: 0 };
function sandHit() {
  raycaster.setFromCamera(pointerNDC, camera);          // this click's ray, not the last hover frame's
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
      if (Math.abs(hx) > wallSurface(hz, hy, hx >= 0 ? 1 : -1) - 0.12) return null;   // the ray hit the wall first
      sandHitOut.x = hx; sandHitOut.y = -H_FLOOR + floorHeight(hx, hz); sandHitOut.z = hz;
      return sandHitOut;
    }
    prev = t;
  }
  return null;
}

// ---- churning the bed: a patch of sand is stirred, throwing up a dust cloud and a puff of bubbles ----
var churnCount = 0, churnLast = { x: 0, z: 0 };
function churnSand(x, z, power) {
  power = power || 1;
  x = clamp(x, -1.9, 1.9); z = clamp(z, -11.8, 0.2);   // the solver's grid spans z -12.3..0.3; keep the jet inside it
  var y = -H_FLOOR + floorHeight(x, z);
  dust.userData.sim.churn(x, z, power);
  bubbles.userData.sim.puff(x, y + 0.04, z, power);
  school.dropFood(new THREE.Vector3(x, y + 0.55, z));   // the fish come to root in the disturbed spot
  churnLast.x = x; churnLast.z = z;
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
    if (sp) {                                            // clicked the sand itself: churn that spot, wherever it is in the pool (near the lens included)
      churnSand(sp.x, sp.z, 1.0);
      return;
    }
  }
  if (aimPoint()) {
    if (hit.y < -H_FLOOR + 1.55 && ev.button === 0) {   // clicked into the sand at the bottom of the frame: churn it
      churnSand(hit.x, hit.z, 1.0);
      return;
    }
    school.dropFood(hit);
    feedPlume(hit);
    pelletList.push(hit.clone());
    if (pelletList.length > 64) pelletList.shift();
    pellets.count = pelletList.length;
    bump('feed');
  }
});
window.addEventListener('keydown', function (ev) {
  if (ev.code === 'Space') { ev.preventDefault(); school.setAttractor(new THREE.Vector3(0, MID_Y, MID_Z), 0); bump('reset'); }
  if (ev.key === 'f' || ev.key === 'F') { dropRandom(); }
  if (ev.key === 'g' || ev.key === 'G') { churnRandom(); }
  if (ev.code === 'Escape' || ev.code === 'Digit0') { zoomAt(0.5, 0.5, 5); }   // a factor this large clamps back to the full view
});

// ---- the view: a rectangle over the scene (centre + zoom), driven the way the reference site
// drives its camera.  The wheel zooms about the point under the pointer, the centre is clamped
// so the rectangle never leaves the scene, and the camera eases toward it.  Esc or 0 returns to
// the full view.
var view = { x: 0.5, y: 0.5, z: 1 }, viewNow = { x: 0.5, y: 0.5, z: 1 };
var ZOOM_MIN = 0.405;
function zoomAt(px, py, f) {          // px, py: 0..1 from the top-left corner of the view
  var q = clamp(view.z * f, ZOOM_MIN, 1);
  var inside = function (v) { return clamp(v, q * 0.5, 1 - q * 0.5); };
  view.x = inside(view.x + (px - 0.5) * (view.z - q));
  view.y = inside(view.y + (py - 0.5) * (view.z - q));
  view.z = q;
  hint.textContent = q < 0.998 ? '滚轮拉远 · Esc 回到全景' : HINT;
}
canvas.addEventListener('wheel', function (ev) {
  if (ev.ctrlKey || ev.metaKey) return;      // leave the browser's own zoom alone
  ev.preventDefault();
  var d = ev.deltaY * (ev.deltaMode === 1 ? 24 : ev.deltaMode === 2 ? window.innerHeight : 1);
  zoomAt(ev.clientX / window.innerWidth, ev.clientY / window.innerHeight, Math.exp(clamp(d * 0.0019, -0.37, 0.37)));
}, { passive: false });

// the habitat shader stirs a cloud of fines up at a feeding point (uPlumes)
var plumeI = 0;
function feedPlume(p) {
  if (!habitat.mesh.visible) return;
  var v = p.clone().project(camera);
  habitat.uniforms.uPlumes.value[plumeI++ % 4].set(v.x * 0.5 + 0.5, v.y * 0.5 + 0.5, clock.elapsedTime);
}
function dropRandom() {
  var a = Math.random() * 6.28, r = Math.random() * 1.5;
  var p = new THREE.Vector3(Math.sin(a) * r, MID_Y - 2.0 + Math.random() * 3.0, MID_Z + Math.cos(a) * r);
  school.dropFood(p);
  feedPlume(p);
  pelletList.push(p);
  if (pelletList.length > 64) pelletList.shift();
  pellets.count = pelletList.length;
  bump('feed');
}

var hint = document.getElementById('hint');
var HINT = '移动鼠标引鱼 · 点击投喂 · 点击沙底/G 翻沙 · 滚轮拉近 · 空格散开';
document.getElementById('feed').addEventListener('click', dropRandom);
document.getElementById('churn').addEventListener('click', function () { churnRandom(); });
document.getElementById('reset').addEventListener('click', function () {
  school.setAttractor(new THREE.Vector3(0, MID_Y, MID_Z), 0); bump('reset');
});

function bump(kind) {
  hint.textContent = kind === 'feed' ? '鱼群正在抢食…' : kind === 'churn' ? '沙土翻起来了…' : '已让出指挥，鱼群自由游动';
  clearTimeout(bump._t);
  bump._t = setTimeout(function () { hint.textContent = HINT; }, 2200);
}

// ---- frame loop ----
var clock = new THREE.Clock();
var camTarget = new THREE.Vector3(0, LOOK_Y, BEAM_Z);
var dummy = new THREE.Object3D();
var frameNo = 0;
var nextChurn = 6.0 + Math.random() * 5.0;
var nextBed = 0.0;
function frame() {
  requestAnimationFrame(frame);
  var rawDt = clock.getDelta();
  var dt = Math.min(rawDt, 0.05);
  var t = clock.elapsedTime;
  guardFrame(rawDt, t);

  if (hovered && aimPoint()) {
    school.setAttractor(hit, 0.85);
    camTarget.set(hit.x * 0.30, LOOK_Y + (hit.y - LOOK_Y) * 0.28, BEAM_Z);
  }

  // now and then a fish roots in the bed by itself: sand lifts, bubbles follow
  if (t > nextChurn) { nextChurn = t + 16.0 + Math.random() * 14.0; if (window.__aq.autoChurn !== false) churnRandom(0.65 + Math.random() * 0.35); }   // a settled cloud takes half a minute to clear
  if (t > nextBed) { nextBed = t + 0.45; applyBed(floorMesh, dust.userData.sim); }   // let the sand follow the bed the solver dug and silted
  school.update(dt, t);
  flow.update(t, school.state());
  dust.userData.sim.fish(flow.A, flow.B);   // the fish drag the water (and the sediment) along with them
  var bsim = bubbles.userData.sim, rpl = shared.uRipple.value;
  for (var ri = 0; ri < rpl.length; ri++) { var rr = bsim.ripples[ri]; rpl[ri].set(rr.x, rr.z, rr.t - bsim.now() + shared.uTime.value, rr.s); }
  dust.userData.sim.plume(bsim.vents);       // and so do the bubble streams
  for (var wj = 0; wj < FLOW_N; wj++) {
    wakeA[wj].set(flow.A[wj * 4], flow.A[wj * 4 + 1], flow.A[wj * 4 + 2], flow.A[wj * 4 + 3]);
    wakeB[wj].set(flow.B[wj * 4], flow.B[wj * 4 + 1], flow.B[wj * 4 + 2], flow.B[wj * 4 + 3]);
  }
  shared.uTime.value = t;
  // the fish are drawn with the reference's own shader, which knows nothing of three's lights: hand it
  // the key light's shadow map so a fish under the ferns is actually shaded
  if (school.refShadow && key.shadow.map && !school.refShadow.tShadow.value) {
    var shm = key.shadow.map;
    school.refShadow.tShadow.value = shm.depthTexture || shm.texture;
    school.refShadow.uShadowMode.value = shm.depthTexture ? 1 : 0;
    school.refShadow.uShadowMatrix.value.copy(key.shadow.matrix);
    school.refShadow.uSN.value = key.shadow.camera.near;
    school.refShadow.uSF.value = key.shadow.camera.far;
  }

  if (habitat.mesh.visible) {               // portrait: drive the habitat shader
    var hu = habitat.uniforms;
    hu.uTime.value = t;
    hu.uAspect.value = window.innerWidth / window.innerHeight;
    var st = school.state(), sh = hu.uShadows.value, nsh = Math.min(8, st.P.length);
    var tanHalf = Math.tan(camera.fov * Math.PI / 360), aspect = camera.aspect;
    for (var si = 0; si < 8; si++) {
      if (si >= nsh) { sh[si].set(-9, -9, 0); continue; }
      var wp = st.P[si], vv = wp.clone().project(camera);
      var d = Math.max(0.5, camera.position.distanceTo(wp));
      // half of the fish's length in screen-x units: the shadow widens with the fish
      var sz = 0.55 / (d * tanHalf * aspect);
      sh[si].set(vv.x * 0.5 + 0.5, vv.y * 0.5 + 0.5, Math.min(0.08, sz));
    }
  }

  camera.position.x = Math.sin(t * 0.10) * 0.55;
  camera.position.y = CAM_Y + Math.sin(t * 0.16) * 0.20;
  camera.lookAt(camTarget.x, camTarget.y, camTarget.z);
  // ease the view rectangle toward its target and hand it to the camera as a view offset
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

  post.render(scene, camera, t);
  frameNo++;
}

function resize() {
  var w = window.innerWidth, h = window.innerHeight;
  var dpr = Math.min(window.devicePixelRatio || 1, DPR_CAP) * dprScale;
  if (MIN_RENDER_W > 0 && w * dpr < MIN_RENDER_W) dpr = MIN_RENDER_W / w;
  renderer.setPixelRatio(dpr);
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.fov = w / h < 0.8 ? 60 : 50;
  camera.updateProjectionMatrix();
  post.setSize(Math.round(w * dpr), Math.round(h * dpr));
  shared.uPx.value = (h * dpr) / (2 * Math.tan(camera.fov * Math.PI / 360));
  updateBackdrop();
  applyMode();
}
window.addEventListener('resize', resize);
resize();

window.__aq = { foliage: foliage,
  scene: scene, camera: camera, school: school, renderer: renderer, THREE: THREE, post: post,
  foliage: foliage, bubbles: bubbles, dust: dust, churn: churnSand, flow: flow, wakeA: wakeA, wakeB: wakeB, churnCount: function () { return churnCount; }, aquascape: aquascape, floor: floorMesh, churnLast: function () { return churnLast; }, quality: quality, ready: false, fish: 'pending', stats: post.stats, guard: guard,
  frame: function () { return frameNo; }
};
frame();
