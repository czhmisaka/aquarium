// ---- the tank interior: two rock walls, a sand floor, pebbles, moss ----
import * as THREE from 'three';
import { mergeVertices, mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { NL, H_FLOOR, BEAM_Z, Z_NEAR, Z_FAR, Z_PLANT, WATER_Y, ROCK_TOP, wallSurface, wallNormal } from './config.js';
import { clamp, lerp, smoothstep, fbm } from './util.js';
import { createBubbleSim } from './bubbles.js';
import { createSediment } from './sediment.js';

// value noise, the light-space caustic lookup and the screen-space bump, shared by every surface patch
export var NOISE_GLSL = [
  'float kHash(vec3 p){ return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453123); }',
  'float kNoise(vec3 p){ vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);',
  '  return mix(mix(mix(kHash(i), kHash(i + vec3(1,0,0)), f.x), mix(kHash(i + vec3(0,1,0)), kHash(i + vec3(1,1,0)), f.x), f.y),',
  '             mix(mix(kHash(i + vec3(0,0,1)), kHash(i + vec3(1,0,1)), f.x), mix(kHash(i + vec3(0,1,1)), kHash(i + vec3(1,1,1)), f.x), f.y), f.z); }',
  // every point on one light ray shares the same caustic coordinate, so the surfaces and the light shafts agree
  'uniform sampler2D uCausTex; uniform vec3 uLPos; uniform vec3 uLDir;',
  'float kCaustic(vec3 P){ vec2 l = uLDir.xz / min(uLDir.y, -0.05); return texture2D(uCausTex, (P.xz - uLPos.xz - (P.y - uLPos.y) * l) * 0.16, -0.75).r; }',   // -0.75 LOD bias: the sand is seen at a grazing angle and the mip chain blurred the spots
  // screen-space bump from a procedural height: the slopes are world-space, so the relief keeps its size on screen
  'vec3 kBump(vec3 sp, vec3 sn, float h, float s){',
  '  vec3 sx = dFdx(sp), sy = dFdy(sp);',
  '  vec3 r1 = cross(sy, sn), r2 = cross(sn, sx);',
  '  float det = dot(sx, r1);',
  '  vec3 g = sign(det) * (dFdx(h) * r1 + dFdy(h) * r2);',
  '  return normalize(abs(det) * sn - s * g);',
  '}'
].join(NL);

// world-space detail for a lit standard material: detail-map relief and albedo breakup, wet patches, caustics.
// kind: 'sand' (planar xz), 'rock' (walls, planar zy), 'pebble' (triplanar, for rounded stones)
export function patchSurface(mat, uniforms, o) {
  var isSand = o.kind === 'sand', isTri = o.kind === 'pebble';
  var detU = isSand ? uniforms.uDetB : uniforms.uDetA;
  // macro height for the screen-space bump: only the large shapes; the fine relief comes from the detail map
  var HEIGHT = isSand
    ? 'float rip = sin((vWP.x * 0.7 + vWP.z * 2.4) * 2.6 + kNoise(vWP * 0.7) * 5.5);' + NL + 'float kh = rip * 0.5;'
    : 'float strata = sin(vWP.y * 5.2 + kNoise(vWP * 0.45) * 6.0);' + NL + 'float kh = kNoise(vWP * 3.1) * 0.55 + strata * 0.22;';
  // moss: the film on the rock gets a fuzz grain and a velvet rim; makeMoss adds the shells on top of it
  var MOSS_V = o.moss ? ' attribute float aMoss; varying float vMoss;' : '';
  var MOSS_F = o.moss ? ' varying float vMoss;' : '';
  var MOSS_C = o.moss ? NL + [
    'float kMoss = clamp(vMoss + (kNoise(vWP * 2.3) - 0.5) * 0.45, 0.0, 1.0);',
    'float kNear = 1.0 - smoothstep(8.0, 20.0, length(vViewPosition));',
    'float kFuzz = kNoise(vWP * 11.0) * 0.6 + kNoise(vWP * 27.0) * 0.4;',
    'kh += (kFuzz - 0.5) * 0.6 * kMoss * kNear;',
    'diffuseColor.rgb *= 1.0 + (kFuzz - 0.5) * 0.45 * kMoss * kNear;',
    'float kWet = smoothstep(0.50, 0.72, kNoise(vWP * 1.3 + 7.0)) * (1.0 - kMoss);'   // bare rock that stays wet
  ].join(NL) : '';
  var WET = (!o.moss && !isSand) ? NL + 'float kWet = 0.45 + 0.55 * smoothstep(0.35, 0.70, kNoise(vWP * 2.1 + 3.0));' : '';
  // two scales of the detail map, the finer one on rotated coordinates so the tiling never lines up
  var DET = NL + [
    'vec3 kWp = vec3(vWP.x * 0.8 + vWP.z * 0.6, vWP.y, vWP.z * 0.8 - vWP.x * 0.6);',
    isTri ? [
      'vec3 kN0 = inverseTransformDirection(normalize(vNormal), viewMatrix);',
      'vec3 kBw = pow(abs(kN0), vec3(4.0)); kBw /= (kBw.x + kBw.y + kBw.z);',
      'vec4 kAX = texture2D(uDet, vWP.zy * ' + o.s1 + '), kAY = texture2D(uDet, vWP.xz * ' + o.s1 + '), kAZ = texture2D(uDet, vWP.xy * ' + o.s1 + ');',
      'vec4 kBX = texture2D(uDet, kWp.zy * ' + o.s2 + '), kBY = texture2D(uDet, kWp.xz * ' + o.s2 + '), kBZ = texture2D(uDet, kWp.xy * ' + o.s2 + ');',
      'vec2 kTx = (kAX.xy * 2.0 - 1.0) + (kBX.xy * 2.0 - 1.0) * 0.8;',
      'vec2 kTy = (kAY.xy * 2.0 - 1.0) + (kBY.xy * 2.0 - 1.0) * 0.8;',
      'vec2 kTz = (kAZ.xy * 2.0 - 1.0) + (kBZ.xy * 2.0 - 1.0) * 0.8;',
      'float kH = mix(mix(kAX.b, kAY.b, kBw.y), kAZ.b, kBw.z) * 0.45 + mix(mix(kBX.b, kBY.b, kBw.y), kBZ.b, kBw.z) * 0.55;',
      'float kA = mix(mix(kBX.a, kBY.a, kBw.y), kBZ.a, kBw.z);'
    ].join(NL) : [
      'vec4 kD1 = texture2D(uDet, ' + (isSand ? 'vWP.xz' : 'vWP.zy') + ' * ' + o.s1 + ');',
      'vec4 kD2 = texture2D(uDet, ' + (isSand ? 'kWp.xz' : 'kWp.zy') + ' * ' + o.s2 + ');',
      'vec2 kTn = (kD1.xy * 2.0 - 1.0) + (kD2.xy * 2.0 - 1.0) * 0.8;',
      'float kH = kD1.b * 0.45 + kD2.b * 0.55;',
      'float kA = ' + (isSand ? 'kD1.a' : '0.5 * (kD1.a + kD2.a)') + ';',
      o.moss ? 'kTn *= 1.0 - 0.75 * kMoss;' : ''
    ].join(NL),
    'diffuseColor.rgb *= mix(' + o.cav0 + ', ' + o.cav1 + ', kH) * (0.72 + 0.56 * kA);'
  ].join(NL);
  // the borrowed photograph: a real riverbank, tiled over the rock. The walls are roughly
  // planar in zy, so the photo is projected the same way the detail map is. The tiling is
  // mirrored (abs(fract(u)*2-1)) so it has no seam to give the repetition away.
  var PHOTO = o.photo ? NL + [
    'float kSide = step(0.0, vWP.x);',
    'vec2 kPU = abs(fract(vWP.zy * ' + o.pscale + ') * 2.0 - 1.0);',
    'vec2 kPV = vec2(kSide * 0.5 + kPU.x * 0.5, kPU.y);',
    'vec3 kPh = texture2D(uPhoto, kPV).rgb;',
    // the photograph is albedo only (its baked sunlight was divided out), so it modulates the
    // rock by VALUE: the light and shade structure is what makes rock look photographed.
    // Dividing it by one overall mean would tint it - the blue channel of a green riverbank
    // is a fifth of the red - and that cast would compound the rock's own green.
    'float kPl = dot(kPh, vec3(0.2126, 0.7152, 0.0722));',
    'float kRef = mix(' + o.plumA + ', ' + o.plumB + ', kSide);',
    'float kVal = kPl / kRef;',
    // the photograph already carries the rock's structure as light and shade.  Until now it only
    // tinted the albedo, which is why the walls read soft: push it into the height field as well,
    // so the strata and the cracks are real relief and catch the light.
    'kh += clamp((kVal - 1.0) * 0.36, -0.42, 0.42);',   // 0.55 turned the photograph\'s fine leaves into static
    'vec3 kHue = clamp(kPh / max(kPl, 1e-3), vec3(0.4), vec3(1.8));',
    'vec3 kMod = mix(vec3(kVal), kVal * kHue, 0.30);',
    'diffuseColor.rgb *= mix(vec3(1.0), kMod, mix(' + o.pamtA + ', ' + o.pamtB + ', kSide));'
  ].join(NL) : '';
  // tangent normals -> world normal (whiteout blend), then back to view space
  var NM = [
    'float kb = ' + o.bump + ' * (1.0 - smoothstep(16.0, 32.0, length(vViewPosition)));',
    'normal = kBump(-vViewPosition, normal, kh, kb);',
    'if (!(dot(normal, normal) > 0.25)) normal = nonPerturbedNormal;',   // degenerate at extrapolated edge pixels: NaN here would poison the bloom chain
    'vec3 kNw = inverseTransformDirection(normal, viewMatrix);'
  ];
  if (isTri) NM.push(
    'vec3 kWx = vec3(kTx * ' + o.nstr + ' + kNw.zy, kNw.x), kWy = vec3(kTy * ' + o.nstr + ' + kNw.xz, kNw.y), kWz = vec3(kTz * ' + o.nstr + ' + kNw.xy, kNw.z);',
    'kNw = normalize(kWx.zyx * kBw.x + kWy.xzy * kBw.y + kWz.xyz * kBw.z);');
  else if (isSand) NM.push('kNw = normalize(vec3(kTn.x * ' + o.nstr + ' + kNw.x, kNw.y, kTn.y * ' + o.nstr + ' + kNw.z));');
  else NM.push('kNw = normalize(vec3(kNw.x, kTn.y * ' + o.nstr + ' + kNw.y, kTn.x * ' + o.nstr + ' + kNw.z));');
  NM.push('normal = normalize((viewMatrix * vec4(kNw, 0.0)).xyz);');
  // light reflected by the surface itself: a wet sheen on bare rock and stones, glinting grains on the sand in the shaft
  var SHINE = isSand ? NL + [
    'float kSpark = smoothstep(0.80, 0.95, kA) * smoothstep(0.35, 0.80, kNoise(vWP * 9.0 + 3.0)) * shf * (1.0 - smoothstep(10.0, 22.0, length(vViewPosition)));',
    'reflectedLight.directDiffuse += diffuseColor.rgb * vec3(1.0, 0.97, 0.85) * kSpark * 1.6;'
  ].join(NL) : NL + [
    'vec3 kN2 = inverseTransformDirection(normal, viewMatrix);',
    'vec3 kVw = normalize(cameraPosition - vWP);',
    'vec3 kRw = reflect(-kVw, kN2);',
    'float kFw = 0.04 + 0.96 * pow(1.0 - clamp(dot(kN2, kVw), 0.0, 1.0), 5.0);',
    'vec3 kEw = vec3(1.30, 1.36, 0.98) * pow(clamp(kRw.y, 0.0, 1.0), 3.0) * (0.2 + 1.6 * shf) + vec3(0.80, 0.66, 0.38) * pow(clamp(-kRw.y, 0.0, 1.0), 1.5) * 0.5 + vec3(0.03, 0.085, 0.04) * (1.0 - abs(kRw.y));',
    'reflectedLight.directSpecular += kEw * kFw * kWet * ' + (isTri ? '1.0' : '0.8') + ';'
  ].join(NL);
  var MOSS_L = o.moss ? NL + [
    'float kRim = pow(1.0 - clamp(dot(normal, normalize(vViewPosition)), 0.0, 1.0), 2.4);',
    'reflectedLight.directDiffuse += (reflectedLight.directDiffuse + reflectedLight.indirectDiffuse) * vec3(0.85, 1.0, 0.55) * (kRim * 1.8 * kMoss);'
  ].join(NL) : '';
  mat.onBeforeCompile = function (sh) {
    sh.uniforms.uTime = uniforms.uTime;
    sh.uniforms.uCaus = uniforms.uCaus;
    sh.uniforms.uDet = detU;
    if (o.photo) sh.uniforms.uPhoto = uniforms.uPhoto;
    sh.uniforms.uCausTex = uniforms.uCausTex;
    sh.uniforms.uLPos = uniforms.uLPos;
    sh.uniforms.uLDir = uniforms.uLDir;
    sh.vertexShader = 'varying vec3 vWP;' + MOSS_V + NL + sh.vertexShader.replace('#include <begin_vertex>',
      '#include <begin_vertex>' + NL + 'vWP = (modelMatrix * vec4(transformed, 1.0)).xyz;' + (o.moss ? NL + 'vMoss = aMoss;' : ''));
    sh.fragmentShader = 'uniform float uTime; uniform float uCaus; uniform sampler2D uDet; varying vec3 vWP;' + MOSS_F + (o.photo ? ' uniform sampler2D uPhoto;' : '') + NL + NOISE_GLSL + NL + sh.fragmentShader
      .replace('#include <color_fragment>', '#include <color_fragment>' + NL +
        'float wn = kNoise(vWP * ' + o.n1 + ') * 0.62 + kNoise(vWP * ' + o.n2 + ') * 0.38;' + NL + HEIGHT + MOSS_C + WET + DET + PHOTO)
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>' + NL +
        'roughnessFactor = mix(' + o.r0 + ', ' + o.r1 + ', wn);' + NL +
        'roughnessFactor = clamp(roughnessFactor + (0.5 - kH) * 0.22, 0.08, 1.0);' + (o.moss ? NL + 'roughnessFactor = mix(roughnessFactor, 0.46, kWet);' : ''))
      .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>' + NL + NM.join(NL))
      .replace('#include <lights_fragment_end>', '#include <lights_fragment_end>' + NL + [
        'float cz = kCaustic(vWP);',
        'float shf = 1.0 - smoothstep(' + o.cin + ', ' + o.cout + ', length(vec2(vWP.x, (vWP.z - ' + (BEAM_Z + 1.5).toFixed(2) + ') * 0.75)));',
        'reflectedLight.directDiffuse += diffuseColor.rgb * vec3(0.95, 1.0, 0.72) * cz * shf * uCaus * ' + o.caus + ';' + MOSS_L + SHINE
      ].join(NL));
    mat.userData.shader = sh;
  };
  mat.customProgramCacheKey = function () { return 'surf' + JSON.stringify(o); };
}

// The bed: broad dunes four or five metres across, ripples on top of them, and sand banked up against
// the foot of the walls.  The old floor was a nearly flat sheet with fine ripples, which is why the
// bottom of the frame read as a plain.  bubbles.js keeps its own copy of this formula (sandY).
export function floorHeight(x, z) {
  var dunes = fbm(x * 0.21, 7.7, z * 0.21, 3);
  var fine = fbm(x * 0.6, 4.1, z * 0.6, 4);
  var bank = smoothstep(1.5, 3.1, Math.abs(x));
  return dunes * 0.46 + fine * 0.32 - 0.34 + bank * bank * 0.72;
}

// ---- one rock wall (side = -1 left, +1 right): from the front pane to the back pane, ending under the water line ----
function wallGrid(side) {
  var NZ = 120, NY = 72;
  var pos = [], uv = [], idx = [], col = [], mos = [];
  for (var j = 0; j <= NY; j++) {
    var v = j / NY;
    var y = lerp(-H_FLOOR - 1.5, ROCK_TOP, v);
    for (var i = 0; i <= NZ; i++) {
      var u = i / NZ;
      var z = Z_NEAR + (Z_FAR - Z_NEAR) * (0.4 * u + 0.6 * u * u);   // denser columns near the lens
      var x = side * wallSurface(z, y, side);
      pos.push(x, y, z);
      uv.push(u, v);
      // warm rock with strata tints and a moss film; the moss grows in patches — a big mask with a finer
      // break-up, a little extra on flat ledges and near the rim — so whole stretches of wall stay bare rock
      // and show its own brown/grey rather than a green carpet
      var mn = fbm(z * 0.42, y * 0.55, 31.0 + side * 7.0, 4);
      var md = fbm(z * 1.5, y * 1.25, 5.0 + side * 2.0, 3);
      var yb = clamp((y + H_FLOOR) / (ROCK_TOP + H_FLOOR), 0, 1);
      // moss favours the rim and the flat ledges, the rock near the bed stays bare and shows its own colour
      var mw = mn * 0.72 + md * 0.28 + 0.10 * smoothstep(0.42, 0.80, wallNormal(side, z, y)[1]) + 0.24 * yb - 0.10 - 0.22 * smoothstep(-1.0, 2.0, z);   // the walls right in front of the lens stay bare rock
      // the right wall carries more moss than the left (as in the reference), but neither one is ever all green
      var moss = side > 0 ? smoothstep(0.47, 0.56, mw) : smoothstep(0.54, 0.63, mw);
      var mr = side > 0 ? 0.050 : 0.026, mg = side > 0 ? 0.092 : 0.074, mb = side > 0 ? 0.018 : 0.008;
      var band = fbm(z * 0.12, y * 1.7, 3.0 + side, 3);
      var shade = 0.70 + 0.6 * fbm(z * 0.9, y * 0.9, 5.0, 3);
      var cr = (lerp(0.118, 0.205, band) + mr * moss) * shade;
      var cg = (lerp(0.090, 0.145, band) + mg * moss) * shade;
      var cb = (lerp(0.050, 0.078, band) + mb * moss) * shade;
      // sediment settles wherever the face is flat enough to hold it: the shelf, the talus, the pockets
      var flat = smoothstep(0.42, 0.80, wallNormal(side, z, y)[1]) * (0.55 + 0.45 * fbm(z * 2.3, y * 2.3, 9.0, 2));
      var silt = 0.85 * flat;
      var sc = 0.60 + 0.5 * fbm(z * 1.7, y * 1.7, 14.0, 3);
      cr = lerp(cr, 0.150 * sc, silt); cg = lerp(cg, 0.142 * sc, silt); cb = lerp(cb, 0.098 * sc, silt);
      col.push(cr, cg, cb);
      mos.push(moss * (1.0 - silt));
    }
  }
  for (var j2 = 0; j2 < NY; j2++) {
    for (var i2 = 0; i2 < NZ; i2++) {
      var a = j2 * (NZ + 1) + i2, b = a + 1, c = a + (NZ + 1), d2 = c + 1;
      idx.push(a, c, b, b, c, d2);
    }
  }
  return { pos: pos, uv: uv, idx: idx, col: col, mos: mos };
}

export function makeWall(rand, side, uniforms) {
  var w = wallGrid(side);
  var g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(w.pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(w.uv, 2));
  g.setAttribute('color', new THREE.Float32BufferAttribute(w.col, 3));
  g.setAttribute('aMoss', new THREE.Float32BufferAttribute(w.mos, 1));
  g.setIndex(w.idx);
  g.computeVertexNormals();
  var mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95, metalness: 0.0, side: THREE.DoubleSide });
  patchSurface(mat, uniforms, { kind: 'rock', moss: true, bump: '0.16', n1: '2.3', n2: '7.1', lo: '0.50', hi: '0.95', r0: '0.60', r1: '1.0',
    s1: '0.31', s2: '1.15', cav0: '0.38', cav1: '1.20', nstr: '1.5', caus: '1.0', cin: '2.6', cout: '9.5',
    photo: true, pscale: '0.16', plumA: '0.27506', plumB: '0.27732', pamtA: '0.64', pamtB: '0.82' });
  var mesh = new THREE.Mesh(g, mat);
  mesh.receiveShadow = true;
  mesh.userData.rt = { kind: 'rock' };   // the WebGPU ray-traced renderer reads this
  return mesh;
}

// ---- sand floor: lit by the shaft, so the pool and the leaf shadows are real ----
export function makeFloor(rand, uniforms) {
  var L = Z_NEAR - Z_FAR;
  var g = new THREE.PlaneGeometry(16, L, 100, 320);
  g.rotateX(-Math.PI / 2);
  g.translate(0, 0, (Z_NEAR + Z_FAR) / 2);
  var pos = g.attributes.position, col = [];
  for (var i = 0; i < pos.count; i++) {
    var x = pos.getX(i), z = pos.getZ(i);
    pos.setY(i, floorHeight(x, z));
    // only the pool reads bright: the sand falls off to a dim tone away from the shaft, and darkens where it stays wet
    var pool = smoothstep(4.3, 1.2, Math.hypot(x, z - (BEAM_Z + 1.5)));
    var k = (0.27 + 0.73 * pool) * (1.0 - 0.30 * smoothstep(2.3, 3.25, Math.abs(x)));
    col.push(k, k, k);
  }
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.computeVertexNormals();
  var mat = new THREE.MeshStandardMaterial({ color: 0x9a9478, roughness: 1.0, metalness: 0.0, vertexColors: true });
  patchSurface(mat, uniforms, { kind: 'sand', bump: '0.05', n1: '9.0', n2: '31.0', lo: '0.74', hi: '0.40', r0: '0.90', r1: '1.0',
    s1: '0.45', s2: '2.7', cav0: '0.78', cav1: '1.08', nstr: '0.9', caus: '0.5', cin: '2.2', cout: '7.5' });
  var mesh = new THREE.Mesh(g, mat);
  mesh.position.y = -H_FLOOR;
  mesh.receiveShadow = true;
  mesh.userData.rt = { kind: 'sand' };
  return mesh;
}

// ---- pebbles: river stones of mixed colour, the larger ones near the lens ----
var STONE_TINTS = [[0.44, 0.41, 0.35], [0.30, 0.28, 0.25], [0.48, 0.43, 0.34], [0.19, 0.18, 0.18], [0.40, 0.30, 0.22], [0.54, 0.52, 0.47], [0.34, 0.36, 0.33]];   // wet stream stones: none of them chalk white
// ---- the sand bed as a deformable surface: bindBed remembers the original height of every vertex, applyBed
// re-samples the sediment solver's bed map into it (a hollow where the bed was dug out, a low mound where the
// silt settled back).  Only called when the solver says the bed has actually moved.
export function bindBed(mesh) {
  var geo = mesh.geometry, pos = geo.attributes.position;
  var base = new Float32Array(pos.count), bx = new Float32Array(pos.count), bz = new Float32Array(pos.count);
  for (var i = 0; i < pos.count; i++) { base[i] = pos.getY(i); bx[i] = pos.getX(i); bz[i] = pos.getZ(i); }
  mesh.userData.bed = { base: base, x: bx, z: bz, ver: -1 };
  mesh.frustumCulled = false;
}
export function applyBed(mesh, sim) {
  var bd = mesh.userData.bed;
  if (!bd || bd.ver === sim.bedVer) return false;
  bd.ver = sim.bedVer;
  var geo = mesh.geometry, pos = geo.attributes.position, base = bd.base, X = bd.x, Z = bd.z;
  var any = false;
  for (var i = 0; i < pos.count; i++) {
    var d = sim.bedAt(X[i], Z[i]);
    if (d !== 0 || Math.abs(pos.getY(i) - base[i]) > 1e-6) {
      var y = base[i] + d;
      if (Math.abs(pos.getY(i) - y) > 1e-5) { pos.setY(i, y); any = true; }
    }
  }
  if (any) {
    pos.needsUpdate = true;
    geo.computeVertexNormals();
    geo.attributes.normal.needsUpdate = true;
    geo.computeBoundingSphere();
  }
  return any;
}

export function makePebbles(rand, quality, uniforms) {
  var geo = new THREE.IcosahedronGeometry(1, quality >= 1 ? 3 : 2);
  geo.deleteAttribute('uv');
  geo.deleteAttribute('normal');
  geo = mergeVertices(geo, 1e-4);
  var p = geo.attributes.position;
  for (var i = 0; i < p.count; i++) {
    var x = p.getX(i), y = p.getY(i), z = p.getZ(i);
    var k = 0.74 + 0.52 * fbm(x * 1.3 + 3.0, y * 1.3 + 7.0, z * 1.3 + 11.0, 3);
    p.setXYZ(i, x * k, y * k, z * k);
  }
  geo.computeVertexNormals();
  var PEB = quality >= 1 ? 150 : 90, TALUS = quality >= 1 ? 46 : 28, COUNT = PEB + TALUS;
  var mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.8, metalness: 0.0 });
  patchSurface(mat, uniforms, { kind: 'pebble', bump: '0.03', n1: '3.1', n2: '9.7', lo: '0.70', hi: '0.60', r0: '0.42', r1: '0.85',
    s1: '2.6', s2: '7.0', cav0: '0.50', cav1: '1.12', nstr: '1.1', caus: '0.7', cin: '2.2', cout: '7.5' });
  var mesh = new THREE.InstancedMesh(geo, mat, COUNT);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  var d = new THREE.Object3D(), col = new THREE.Color();
  var n = 0, guard = 0;
  // talus first: blocks that came off the walls, lying against their foot and half buried in the sand
  for (var tq = 0; tq < TALUS; tq++) {
    var ts = rand() < 0.5 ? -1 : 1, tz = lerp(Z_PLANT - 0.5, -22.0, Math.pow(rand(), 0.75));
    var tsc = 0.15 + Math.pow(rand(), 1.8) * 0.36;
    var wx = wallSurface(tz, -H_FLOOR + 0.35, ts);
    var tx = ts * (wx - tsc * (0.35 + rand() * 0.9));
    if (Math.abs(tx) < 1.55) continue;                       // keep the middle of the cleft clear for the school
    d.position.set(tx, -H_FLOOR + floorHeight(tx, tz) + tsc * (0.10 + rand() * 0.22), tz);
    d.rotation.set(rand() * 6.283, rand() * 6.283, rand() * 6.283);
    d.scale.set(tsc * (0.85 + rand() * 0.5), tsc * (0.55 + rand() * 0.35), tsc * (0.85 + rand() * 0.5));
    d.updateMatrix();
    mesh.setMatrixAt(n, d.matrix);
    var tt = STONE_TINTS[Math.floor(rand() * STONE_TINTS.length)], tg = 0.55 + rand() * 0.40;
    mesh.setColorAt(n, col.setRGB(tt[0] * tg, tt[1] * tg, tt[2] * tg));
    n++;
  }
  while (n < COUNT && guard++ < COUNT * 20) {
    var inPool = n < COUNT * 0.55;
    var a = rand() * 6.283, r = inPool ? Math.sqrt(rand()) * 3.2 : 2.0 + rand() * 8.0;
    var x2 = Math.sin(a) * r * 0.9, z2 = (inPool ? BEAM_Z + 1.5 : lerp(Z_PLANT - 0.6, -24, rand())) + Math.cos(a) * r;
    var big = rand() < 0.12;
    var sc = big ? 0.20 + rand() * 0.18 : 0.04 + rand() * 0.10;
    if (z2 > Z_PLANT - 0.35 - sc || z2 < Z_FAR + 2.0 || Math.abs(x2) > wallSurface(z2, -H_FLOOR, x2 > 0 ? 1 : -1) - 0.12 - sc) continue;
    d.position.set(x2, -H_FLOOR + floorHeight(x2, z2) + sc * 0.26, z2);
    d.rotation.set(rand() * 6.283, rand() * 6.283, rand() * 6.283);
    d.scale.set(sc * (0.8 + rand() * 0.5), sc * (0.5 + rand() * 0.25), sc * (0.8 + rand() * 0.5));
    d.updateMatrix();
    mesh.setMatrixAt(n, d.matrix);
    var t = STONE_TINTS[Math.floor(rand() * STONE_TINTS.length)], gv = 0.70 + rand() * 0.55;
    col.setRGB(t[0] * gv, t[1] * gv, t[2] * gv);
    mesh.setColorAt(n, col);
    n++;
  }
  mesh.count = n;
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  mesh.userData.rt = { kind: 'pebble' };
  return mesh;
}

// ---- moss fuzz: stacked shells of the rock surface, strands thinning toward the tip ----
function shellMaterial(uniforms, len, freq) {
  var mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1.0, metalness: 0.0 });
  mat.onBeforeCompile = function (sh) {
    sh.uniforms.uTime = uniforms.uTime;
    sh.uniforms.uCaus = uniforms.uCaus;
    sh.uniforms.uCausTex = uniforms.uCausTex;
    sh.uniforms.uLPos = uniforms.uLPos;
    sh.uniforms.uLDir = uniforms.uLDir;
    sh.uniforms.uLen = { value: len };
    sh.uniforms.uFreq = { value: freq };
    sh.vertexShader = 'attribute float aShell; attribute float aMoss; uniform float uLen; uniform float uTime; uniform float uFreq;' + NL +
      'varying vec3 vWP; varying vec3 vWN; varying float vShell; varying float vMoss;' + NL +
      sh.vertexShader.replace('#include <begin_vertex>', [
        '#include <begin_vertex>',
        'vWP = (modelMatrix * vec4(position, 1.0)).xyz;',   // the strand pattern must not move with the shell
        'vWN = normal;',
        'transformed += normal * (aShell * uLen);',
        'vShell = aShell; vMoss = aMoss;'
      ].join(NL));
    sh.fragmentShader = 'uniform float uTime; uniform float uCaus; uniform float uFreq;' + NL +
      'varying vec3 vWP; varying vec3 vWN; varying float vShell; varying float vMoss;' + NL + NOISE_GLSL + NL + [
      'vec2 kHash2(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.xx + p3.yz) * p3.zy); }',
      'vec3 kWorley(vec2 p){',   // xy = distance to the nearest sprig, z = that sprig's own random number
      '  vec2 i = floor(p), f = fract(p); float d = 8.0; vec2 id = vec2(0.0);',
      '  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {',
      '    vec2 g = vec2(float(x), float(y)); vec2 o = kHash2(i + g); vec2 r = g + o - f; float dd = dot(r, r);',
      '    if (dd < d) { d = dd; id = o; }',
      '  }',
      '  return vec3(sqrt(d), id);',
      '}'
    ].join(NL) + NL + sh.fragmentShader
      .replace('#include <clipping_planes_fragment>', [
        '#include <clipping_planes_fragment>',
        'float kMoss = clamp(vMoss + (kNoise(vWP * 2.3) - 0.5) * 0.45, 0.0, 1.0);',
        'float kReach = mix(1.0, 0.28, smoothstep(7.0, 18.0, length(vViewPosition)));',   // the fuzz shortens with distance instead of shimmering
        'float kLen = max(kMoss * (0.55 + 0.45 * kNoise(vWP * 5.3)) * kReach, 0.001);',
        'float kT = vShell / kLen;',
        'if (vMoss < 0.12 || kMoss < 0.10 || kT > 1.0) discard;',   // only the moss patches carry fuzz; bare rock keeps its own colour'
        'vec2 kQ = abs(vWN.x) > 0.55 ? vWP.zy : vWP.xz;',
        'vec3 kw = kWorley(kQ * 26.0 * uFreq);',
        'float kStrand = (1.0 - kw.x) * (0.70 + 0.60 * kw.y);',   // every sprig stands on its own and has its own height
        'if (kStrand < kT * 0.84 + 0.10) discard;'
      ].join(NL))
      .replace('#include <color_fragment>', [
        '#include <color_fragment>',
        'diffuseColor.rgb *= mix(0.50, 1.75, kT);',   // dark at the root, bright at the tip
        'diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(1.20, 1.12, 0.70) + vec3(0.006, 0.014, 0.0), kT * 0.7);'
      ].join(NL))
      .replace('#include <lights_fragment_end>', [
        '#include <lights_fragment_end>',
        'float cz = kCaustic(vWP);',
        'float shf = 1.0 - smoothstep(2.6, 9.5, length(vec2(vWP.x, (vWP.z - ' + (BEAM_Z + 1.5).toFixed(2) + ') * 0.75)));',
        'reflectedLight.directDiffuse += diffuseColor.rgb * vec3(0.95, 1.0, 0.72) * cz * shf * uCaus;',
        'float kRim = pow(1.0 - clamp(dot(normal, normalize(vViewPosition)), 0.0, 1.0), 2.0);',
        'reflectedLight.directDiffuse += (reflectedLight.directDiffuse + reflectedLight.indirectDiffuse) * vec3(0.80, 1.0, 0.50) * (kRim * 1.5 * kT);'
      ].join(NL));
  };
  mat.customProgramCacheKey = function () { return 'mossShell'; };
  return mat;
}

function shellMesh(geo, uniforms, count, len, freq) {
  var arr = new Float32Array(count);
  for (var i = 0; i < count; i++) arr[i] = (i + 1) / count;   // layer 0 is the rock itself
  geo.setAttribute('aShell', new THREE.InstancedBufferAttribute(arr, 1));
  var mesh = new THREE.InstancedMesh(geo, shellMaterial(uniforms, len, freq), count);
  var id = new THREE.Matrix4();
  for (var k = 0; k < count; k++) mesh.setMatrixAt(k, id);
  mesh.instanceMatrix.needsUpdate = true;
  mesh.castShadow = false;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  mesh.userData.rt = { kind: 'shell', len: len, freq: freq };
  return mesh;
}

export function makeMoss(uniforms, quality) {
  var shells = quality >= 1 ? 8 : 4;
  var group = new THREE.Group();
  // both walls, facing into the cleft
  var walls = [];
  for (var s = 0; s < 2; s++) {
    var side = s === 0 ? -1 : 1, w = wallGrid(side);
    var g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(w.pos, 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute(w.col, 3));
    g.setAttribute('aMoss', new THREE.Float32BufferAttribute(w.mos, 1));
    g.setIndex(w.idx);
    g.computeVertexNormals();
    var n = g.attributes.normal, sum = 0;
    for (var i = 0; i < n.count; i++) sum += n.getX(i);
    if (sum * side > 0) {   // normals point into the rock: flip them and the winding together
      for (var i2 = 0; i2 < n.count; i2++) n.setXYZ(i2, -n.getX(i2), -n.getY(i2), -n.getZ(i2));
      var ix = g.index.array;
      for (var t = 0; t < ix.length; t += 3) { var tmp = ix[t + 1]; ix[t + 1] = ix[t + 2]; ix[t + 2] = tmp; }
    }
    walls.push(g);
  }
  group.add(shellMesh(mergeGeometries(walls, false), uniforms, shells, 0.10, 1.0));
  // the mossy stone that sits in the light pool
  var sg = new THREE.IcosahedronGeometry(1, 7);
  sg.deleteAttribute('uv');
  sg.deleteAttribute('normal');
  sg = mergeVertices(sg, 1e-4);
  var p = sg.attributes.position;
  for (var i3 = 0; i3 < p.count; i3++) {
    var x = p.getX(i3), y = p.getY(i3), z = p.getZ(i3);
    var k = 0.74 + 0.52 * fbm(x * 1.3 + 3.0, y * 1.3 + 7.0, z * 1.3 + 11.0, 3);
    p.setXYZ(i3, x * k, y * k, z * k);
  }
  sg.applyMatrix4(new THREE.Matrix4().compose(
    new THREE.Vector3(0.95, -H_FLOOR + floorHeight(0.95, BEAM_Z + 0.4) + 0.12, BEAM_Z + 0.4),
    new THREE.Quaternion().setFromEuler(new THREE.Euler(0.3, 0.8, 0.1)),
    new THREE.Vector3(0.40, 0.24, 0.32)));
  sg.computeVertexNormals();
  var nrm = sg.attributes.normal, col = [], mos = [];
  for (var i4 = 0; i4 < p.count; i4++) {
    var up = smoothstep(-0.25, 0.55, nrm.getY(i4));
    var mm = clamp(up * (0.55 + 0.9 * fbm(p.getX(i4) * 3.0, p.getY(i4) * 3.0, p.getZ(i4) * 3.0, 3)), 0, 1);
    mos.push(mm);
    col.push(lerp(0.110, 0.060, mm), lerp(0.105, 0.150, mm), lerp(0.095, 0.045, mm));
  }
  sg.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  sg.setAttribute('aMoss', new THREE.Float32BufferAttribute(mos, 1));
  var stoneMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.92, metalness: 0.0 });
  patchSurface(stoneMat, uniforms, { kind: 'pebble', moss: true, bump: '0.05', n1: '3.1', n2: '9.7', lo: '0.55', hi: '0.85', r0: '0.70', r1: '1.0',
    s1: '1.6', s2: '4.5', cav0: '0.55', cav1: '1.10', nstr: '0.9', caus: '0.8', cin: '2.2', cout: '7.5' });
  var stone = new THREE.Mesh(sg, stoneMat);
  stone.castShadow = true;
  stone.receiveShadow = true;
  stone.userData.rt = { kind: 'stone' };
  group.add(stone);
  group.add(shellMesh(sg.clone(), uniforms, Math.max(3, Math.round(shells * 0.75)), 0.065, 0.6));   // coarser strands: the stone is 10 units away
  return group;
}

// ---- drifting motes: they only catch the light inside the shaft ----
export function makeSnow(rand, count, uniforms) {
  var pos = new Float32Array(count * 3), siz = new Float32Array(count);
  for (var i = 0; i < count; i++) {
    var inBeam = rand() < 0.72;
    var a = rand() * Math.PI * 2, r = inBeam ? Math.sqrt(rand()) * 2.1 : 2.0 + rand() * 3.0;
    pos[i * 3] = Math.sin(a) * r;
    pos[i * 3 + 1] = -H_FLOOR + rand() * (WATER_Y + H_FLOOR - 0.3);
    pos[i * 3 + 2] = Math.min(Z_PLANT + 1.0, (inBeam ? BEAM_Z + 1.5 : lerp(3.0, -24, rand())) + Math.cos(a) * r);
    siz[i] = 0.016 + rand() * 0.034;
  }
  var g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('aSize', new THREE.BufferAttribute(siz, 1));
  var m = new THREE.ShaderMaterial({
    uniforms: { uTime: uniforms.uTime, uPx: uniforms.uPx },
    vertexShader: [
      'attribute float aSize; uniform float uTime; uniform float uPx; varying float vA;',
      'void main(){ vec3 p = position; p.x += sin(uTime*0.2 + p.z*0.7)*0.45; p.y += sin(uTime*0.15 + p.x*0.5)*0.35;',
      '  float beam = smoothstep(2.7, 0.4, length(vec2(p.x, p.z - ' + (BEAM_Z + 1.5).toFixed(2) + ')));',
      '  vec4 mv = modelViewMatrix*vec4(p,1.0); gl_PointSize = max(1.0, aSize * uPx / -mv.z);',
      '  vA = (0.06 + 0.94*beam) * (0.40 + 0.60*sin(uTime*1.3 + p.x*3.0 + p.y*1.7)); gl_Position=projectionMatrix*mv; }'
    ].join(NL),
    fragmentShader: 'varying float vA; void main(){ vec2 c=gl_PointCoord-0.5; float d=length(c); if(d>0.5) discard; gl_FragColor=vec4(vec3(0.95,0.97,0.86), (1.0-d*2.0)*0.55*max(vA,0.0)); }',
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending
  });
  var p = new THREE.Points(g, m);
  p.frustumCulled = false;
  p.userData.rt = { kind: 'snow' };
  return p;
}

// ---- air bubbles: the model in bubbles.js drives a cloud of analytic sphere impostors ----
// The model is stepped from onBeforeRender on the scene's absolute clock (shared.uTime.value): the scene is drawn
// several times per frame (the mirrored pass for the surface, then the main pass) and main.js never touches the
// object again, so a per-frame dt would be counted twice.  The step only runs when the clock has moved.
export function makeBubbles(rand, count, uniforms) {
  var sim = createBubbleSim(rand, count), T = sim.total;
  var pos = new THREE.BufferAttribute(new Float32Array(T * 3), 3).setUsage(THREE.DynamicDrawUsage);
  var siz = new THREE.BufferAttribute(new Float32Array(T), 1).setUsage(THREE.DynamicDrawUsage);
  var spd = new THREE.BufferAttribute(new Float32Array(T), 1).setUsage(THREE.DynamicDrawUsage);
  var msc = new THREE.BufferAttribute(new Float32Array(T * 3), 3).setUsage(THREE.DynamicDrawUsage);
  var g = new THREE.BufferGeometry();
  g.setAttribute('position', pos); g.setAttribute('aSize', siz); g.setAttribute('aSpd', spd); g.setAttribute('aMisc', msc);
  var uPx = { value: uniforms.uPx.value };
  var m = new THREE.ShaderMaterial({
    // tScene / tDepth / uRes / uProj are handed in by the post pipeline: the bubble refracts the picture
    // behind it instead of faking a transparent middle
    uniforms: { uPx: uPx, uCausTex: uniforms.uCausTex, uLPos: uniforms.uLPos, uLDir: uniforms.uLDir,
      tScene: { value: null }, tDepth: { value: null }, uRes: { value: new THREE.Vector2(1, 1) }, uProj: { value: new THREE.Matrix4() }, uSN: { value: 0.1 }, uSF: { value: 120 } },
    vertexShader: [
      'attribute float aSize; attribute vec3 aMisc;   // aMisc: oblateness, opacity, seed (1 and up: a spray bead)',
      'uniform float uPx; uniform sampler2D uCausTex; uniform vec3 uLPos; uniform vec3 uLDir;',
      'varying vec3 vMisc; varying float vLit; varying vec3 vL; varying float vFade; varying vec3 vVP;',
      'void main(){',
      '  vec4 mv = modelViewMatrix * vec4(position, 1.0);',
      '  vVP = mv.xyz;',
      '  float ext = aSize * max(1.0 + aMisc.x, 1.0 - aMisc.x) * 1.08 + 0.002;   // half-size of the sprite, world units: the rim plus its soft edge',
      '  float want = 2.0 * ext * uPx / max(-mv.z, 0.05);',
      '  float sz = clamp(want, 2.0, 240.0);',
      '  gl_PointSize = sz;',
      '  float sub = min(1.0, want / sz);                        // a bubble under two pixels keeps its light, not its size',
      '  vFade = sub * sub * exp(-mv.z * mv.z * 0.00048);        // and the water takes the rest with distance',
      '  float shf = 1.0 - smoothstep(2.4, 7.5, length(vec2(position.x, (position.z - ' + (BEAM_Z + 1.5).toFixed(2) + ') * 0.75)));',
      '  vec2 l = uLDir.xz / min(uLDir.y, -0.05);',
      '  float cz = texture2D(uCausTex, (position.xz - uLPos.xz - (position.y - uLPos.y) * l) * 0.16).r;',
      '  vLit = 0.16 + 0.84 * shf * (0.40 + 0.80 * cz);          // the shafts light them, the shade leaves them dim',
      '  vL = normalize((viewMatrix * vec4(-uLDir, 0.0)).xyz);',
      '  vMisc = aMisc;',
      '  gl_Position = projectionMatrix * mv; }'
    ].join(NL),
    fragmentShader: [
      'uniform sampler2D tScene; uniform sampler2D tDepth; uniform vec2 uRes; uniform mat4 uProj; uniform float uSN; uniform float uSF;',
      'varying vec3 vMisc; varying float vLit; varying vec3 vL; varying float vFade; varying vec3 vVP;',
      'float kLin(float z){ return (2.0 * uSN * uSF) / (uSF + uSN - (2.0 * z - 1.0) * (uSF - uSN)); }',
      // What a ray that leaves the bubble sees, for the directions the forward frame cannot answer: the lit
      // underside of the surface above (Snell\'s window), the dark cleft walls around, the sand below.  The
      // mirror band of an air bubble looks at exactly these: bright on top, dark at the sides, sand at the bottom.
      'vec3 kEnv(vec3 d, float lit){',
      '  float up = d.y;',
      '  vec3 sky = vec3(0.50, 0.64, 0.46) * (0.50 + 0.60 * smoothstep(0.20, 0.85, up));',
      '  vec3 wall = vec3(0.040, 0.078, 0.042);',
      '  vec3 bed = vec3(0.36, 0.35, 0.22) * (0.30 + 0.70 * lit);',
      '  vec3 c = mix(wall, sky * (0.50 + 0.95 * lit), smoothstep(0.03, 0.52, up));',
      '  return mix(c, bed, smoothstep(-0.06, -0.55, up));',
      '}',
      'void main(){',
      '  vec2 suv = gl_FragCoord.xy / uRes;',
      '  float zs = texture2D(tDepth, suv).r;',
      '  if (gl_FragCoord.z > zs) discard;                        // behind the rock or a fish',
      '  vec2 q = (gl_PointCoord - 0.5) * 2.0; q.y = -q.y;',
      '  // an oblate spheroid, not a disc: the sprite is sized for the major axis, so the minor one is',
      '  // that fraction of it.  (Scaling the major axis up instead pushes the ellipse past the sprite',
      '  // and the bubble comes out as a rounded rectangle.)',
      '  vec2 e = q / vec2(1.0, (1.0 - vMisc.x) / (1.0 + vMisc.x));',
      '  float d = length(e);',
      '  vec2 fw = fwidth(e);',
      '  float aa = min(max(fw.x, fw.y) * 1.4, 0.55);',
      '  float edge = clamp((1.0 - d) / aa + 0.5, 0.0, 1.0);     // an analytic edge: no alpha test, nothing to jag',
      '  if (!(edge > 0.0)) discard;',
      '  float z = sqrt(max(1.0 - d * d, 0.0));',
      '  vec3 n1 = normalize(vec3(e, z));                        // the normal where the view ray meets the near wall',
      '  vec3 I = vec3(0.0, 0.0, -1.0);                          // the sprite is screen-aligned, so its frame is the view frame',
      '  // ---- the optics, exactly: water (1.33) -> air (1.0) -> water ----',
      '  // Snell at the near wall bends the ray away from the normal; it crosses the sphere and meets the',
      '  // far wall, where the normal is the radius to that point; there it bends back.  Past 48.75 degrees',
      '  // from the normal it cannot get in at all: total internal reflection, and the outer 25% of the radius',
      '  // (43% of the disc) is a mirror of whatever is in front of the bubble.',
      '  vec3 T1 = refract(I, n1, 1.33);',
      '  float tirIn = step(dot(T1, T1), 0.25);            // refract() returns zero when the ray cannot get in',
      '  vec3 T1s = mix(I, T1, 1.0 - tirIn);                // ... and feeding that zero on makes NaN, so keep it finite',
      '  vec3 n2 = normalize(n1 + T1s * (-2.0 * dot(n1, T1s)));',
      '  vec3 T2 = refract(T1s, -n2, 0.752);',
      '  float tir = max(tirIn, step(dot(T2, T2), 0.25));',
      '  vec3 R = reflect(I, n1);',
      '  float F = 0.02 + 0.98 * pow(1.0 - max(dot(-I, n1), 0.0), 5.0);   // Schlick, water -> air',
      '  // ---- the mirror: the reflected ray points back past the viewer, where the frame has nothing ----',
      '  vec3 Rw = normalize((vec4(R, 0.0) * viewMatrix).xyz);',
      '  vec3 mirror = kEnv(Rw, vLit);',
      '  // ---- the window: the bubble is a very short diverging lens (f = 1.5 R), so through it the tank behind',
      '  // shows as a small, wide-angle, upright picture: sample the frame where the exit ray lands, at the',
      '  // scene\'s own depth; where it lands off-screen the analytic tank takes over.',
      '  vec3 window = texture2D(tScene, suv).rgb;',
      '  if (tir < 0.5) {',
      '    float dScene = max(kLin(zs) - (-vVP.z), 0.35);',
      '    vec4 c2 = uProj * vec4(vVP + T2 * dScene, 1.0);',
      '    if (c2.w > 0.0) {',
      '      vec2 buv = c2.xy / c2.w * 0.5 + 0.5;',
      '      float inFrame = smoothstep(0.0, 0.07, min(min(buv.x, 1.0 - buv.x), min(buv.y, 1.0 - buv.y)));',
      '      vec3 far = kEnv(normalize((vec4(T2, 0.0) * viewMatrix).xyz), vLit);',
      '      window = mix(far, texture2D(tScene, clamp(buv, 0.002, 0.998)).rgb, inFrame);',
      '    }',
      '  }',
      '  vec3 col = mix(window, mirror, mix(F, 1.0, tir));',
      '  // ---- the sun: its mirror image on the near wall, a tight dot with a glow round it ----',
      '  vec3 H = normalize(vL - I);',
      '  float nh = max(dot(n1, H), 0.0);',
      '  float g1 = pow(nh, 600.0) * 30.0 + pow(nh, 70.0) * 3.2 + pow(nh, 14.0) * 0.55;   // not a point source: a tight core inside a soft cap of light on the upper side',
      '  // ---- and the sun seen through the bubble: the ray that leaves the far wall toward it ----',
      '  float g2 = pow(max(dot(normalize(T2 + vec3(0.0, 0.0, 1e-4)), vL), 0.0), 140.0) * 3.0 * (1.0 - tir);',
      '  col += vec3(1.0, 0.97, 0.88) * (g1 + g2) * (0.30 + 0.70 * vLit);',
      '  // at the very edge the mirror looks straight back at the viewer: dark water, a thin outline',
      '  col *= 1.0 - 0.34 * smoothstep(0.94, 1.0, d);',
      '  float bead = step(1.0, vMisc.z);                        // spray from a burst: small bright beads',
      '  col = mix(col, vec3(0.84, 1.0, 0.96) * (0.30 + 0.85 * vLit) + vec3(1.0, 0.97, 0.90) * pow(nh, 30.0) * 1.2 * vLit, bead);',
      '  float a = edge * vFade * vMisc.y;',
      '  if (!(a > 0.0) || any(isnan(col)) || any(isinf(col))) discard;',
      '  gl_FragColor = vec4(col * a, a); }                      // premultiplied: the compositor lays it over the scene'
    ].join(NL),
    transparent: true, depthWrite: false, blending: THREE.NormalBlending
  });
  var p = new THREE.Points(g, m);
  p.frustumCulled = false;
  p.userData.rt = { kind: 'bubble' };   // the WebGPU ray-traced renderer bakes position / aSize / aSpd from here
  p.userData.sim = sim;
  g.setDrawRange(0, sim.fill(null, pos.array, siz.array, spd.array, msc.array));
  p.onBeforeRender = function (renderer, scene, camera) {
    var rt = renderer.getRenderTarget();   // the mirrored pass draws into a half-size target, where a pixel is twice as wide
    uPx.value = (rt ? rt.height : renderer.domElement.height) * 0.5 * camera.projectionMatrix.elements[5];
    m.uniforms.uSN.value = camera.near; m.uniforms.uSF.value = camera.far;
    m.uniformsNeedUpdate = true;
    if (sim.step(uniforms.uTime.value)) {
      g.setDrawRange(0, sim.fill(camera, pos.array, siz.array, spd.array, msc.array));
      pos.needsUpdate = siz.needsUpdate = spd.needsUpdate = msc.needsUpdate = true;
    }
  };
  return p;
}

// ---- suspended sand: sediment.js solves the flow and the transport; this owns the GPU side ----
// The fine fraction is uploaded as a 3D density texture (the volumetric pass ray-marches it), the coarse
// fraction is drawn as points.
export function makeDust(rand, uniforms) {
  var sim = createSediment(0x5ed1), g = sim.grid, T = sim.total;
  var data = new Uint8Array(g.nx * g.ny * g.nz * 4);   // RGBA: silt, sand, ambient shade, unused
  var tex = new THREE.Data3DTexture(data, g.nx, g.ny, g.nz);
  tex.format = THREE.RGBAFormat; tex.type = THREE.UnsignedByteType;
  tex.minFilter = tex.magFilter = THREE.LinearFilter;
  tex.wrapS = tex.wrapT = tex.wrapR = THREE.ClampToEdgeWrapping;
  tex.unpackAlignment = 1; tex.needsUpdate = true;
  var pos = new THREE.BufferAttribute(new Float32Array(T * 3), 3).setUsage(THREE.DynamicDrawUsage);
  var siz = new THREE.BufferAttribute(new Float32Array(T), 1).setUsage(THREE.DynamicDrawUsage);
  var alv = new THREE.BufferAttribute(new Float32Array(T), 1).setUsage(THREE.DynamicDrawUsage);
  var geo = new THREE.BufferGeometry();
  geo.setAttribute('position', pos); geo.setAttribute('aSize', siz); geo.setAttribute('aAlpha', alv);
  geo.setDrawRange(0, 0);
  var uPx = { value: uniforms.uPx.value };
  var m = new THREE.ShaderMaterial({
    uniforms: { uPx: uPx, uCausTex: uniforms.uCausTex, uLPos: uniforms.uLPos, uLDir: uniforms.uLDir },
    vertexShader: [
      'attribute float aSize; attribute float aAlpha;',
      'uniform float uPx; uniform sampler2D uCausTex; uniform vec3 uLPos; uniform vec3 uLDir;',
      'varying float vA; varying float vLit;',
      'void main(){',
      '  vec4 mv = modelViewMatrix * vec4(position, 1.0);',
      '  float want = 2.0 * aSize * uPx / max(-mv.z, 0.05);',
      '  float sz = clamp(want, 1.5, 64.0);',
      '  gl_PointSize = sz;',
      '  float sub = min(1.0, want / sz);',
      '  vA = aAlpha * sub * sub * exp(-mv.z * mv.z * 0.00040);',
      '  float shf = 1.0 - smoothstep(2.4, 8.2, length(vec2(position.x, (position.z - ' + (BEAM_Z + 1.5).toFixed(2) + ') * 0.75)));',
      '  vec2 l = uLDir.xz / min(uLDir.y, -0.05);',
      '  float cz = texture2D(uCausTex, (position.xz - uLPos.xz - (position.y - uLPos.y) * l) * 0.16).r;',
      '  vLit = 0.42 + 0.58 * shf * (0.38 + 0.72 * cz);',   // outside the shaft the grains are lit by the ambient: pale sand, not black specks
      '  gl_Position = projectionMatrix * mv; }'
    ].join(NL),
    fragmentShader: [
      'varying float vA; varying float vLit;',
      'void main(){',
      '  vec2 q = gl_PointCoord - 0.5; float d = length(q) * 2.0;',
      '  if (d > 1.0) discard;',
      '  float a = smoothstep(1.0, 0.35, d) * vA;',
      '  if (a < 0.004) discard;',
      '  vec3 col = mix(vec3(0.16, 0.15, 0.11), vec3(0.92, 0.79, 0.52), vLit);',
      '  gl_FragColor = vec4(col, a); }'
    ].join(NL),
    transparent: true, depthWrite: false, blending: THREE.NormalBlending
  });
  var p = new THREE.Points(geo, m);
  p.frustumCulled = false;
  p.userData.rt = { kind: 'dust' };
  p.userData.sim = sim;
  p.userData.densityTex = tex;
  p.userData.grid = g;
  p.onBeforeRender = function (renderer, scene, camera) {
    var rt = renderer.getRenderTarget();
    uPx.value = (rt ? rt.height : renderer.domElement.height) * 0.5 * camera.projectionMatrix.elements[5];
    m.uniformsNeedUpdate = true;
    if (sim.step(uniforms.uTime.value)) {
      if (sim.dirty) { sim.fillDensity(data); tex.needsUpdate = true; sim.clearDirty(); }
      geo.setDrawRange(0, sim.fillGrains(pos.array, siz.array, alv.array));
      pos.needsUpdate = siz.needsUpdate = alv.needsUpdate = true;
    }
  };
  return p;
}
