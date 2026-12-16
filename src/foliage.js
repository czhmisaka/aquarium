// ---- foliage: instanced leaves shaped in the vertex shader, with back-lit transmission that the veins modulate ----
// One grid of triangles serves every kind of leaf (see leafPos() below): the outline, the fold along the midrib,
// the arch, the twist and the wavy margin are per-instance parameters, so fern leaflets, broad leaves, moss and
// litter are all real geometry -- no alpha cut-out, so no polygon teeth on a silhouette.
import * as THREE from 'three';
import { NL, H_FLOOR, BEAM_Z, Z_PLANT, WATER_Y, ROCK_TOP, FLOW_N, wallSurface, wallNormal } from './config.js';
import { clamp, lerp, smoothstep, fbm } from './util.js';
import { floorHeight } from './environment.js';

// ---- the blade, rebuilt every frame from (t, s) = (along, across) and the instance's shape ----
var LEAF_FN = [
  'attribute vec4 aShape;',   // x,y: exponents of the width profile (x <= 0 keeps the baked ribbon), z: fold along the midrib, w: droop
  'attribute vec4 aForm;',    // x: twist at the tip, y: wavy margin, z: width asymmetry, w: sideways bend
  'vec3 leafPos(float t, float s, float n) {',
  '  float w = pow(max(t, 1e-4), aShape.x) * pow(max(1.0 - t, 1e-4), aShape.y) * n;',
  '  float hw = 0.17 * w * (1.0 + aForm.z * s);',
  '  float x = s * hw + aForm.w * t * t;',
  '  float y = aShape.z * s * s * hw + aForm.y * sin(t * 7.0 + aPhase * 3.0) * abs(s) * w - aShape.w * t * t;',
  '  float tw = aForm.x * t;',
  '  float c = cos(tw), sn = sin(tw);',
  '  return vec3(x * c - y * sn, x * sn + y * c, t);',
  '}'
].join(NL);

// the fish wake field sampled in the leaf's local frame: the water beside a fish pushes the blade away,
// and behind it an alternating vortex street keeps the leaf swaying after the fish has already passed
var FLOW_GLSL = [
  'uniform vec4 uWakeA[' + FLOW_N + '];',
  'uniform vec4 uWakeB[' + FLOW_N + '];',
  'vec3 lfWake(vec3 wp, float t) {',
  '  vec3 f = vec3(0.0);',
  '  for (int i = 0; i < ' + FLOW_N + '; i++) {',
  '    vec4 a = uWakeA[i]; vec4 b = uWakeB[i];',
  '    if (b.w < 0.03) continue;',
  '    vec3 r = wp - a.xyz;',
  '    if (dot(r, r) > 16.0) continue;',
  '    float along = dot(r, b.xyz);',
  '    vec3 perp = r - b.xyz * along;',
  '    float q = length(perp);',
  '    float R = 0.42 + 1.05 * a.w;',
  '    float str = min(b.w / 0.75, 1.5);',
  '    vec3 side = normalize(cross(b.xyz, vec3(0.0, 1.0, 0.0)) + vec3(1e-4, 0.0, 0.0));',
  '    vec3 pd = perp / max(q, 1e-3);',
  '    float nearG = exp(-(q * q) / (R * R)) * exp(-max(along, 0.0) * max(along, 0.0) / (R * R));',
  '    f += pd * (str * 0.95 * nearG);',
  '    float behind = 1.0 - smoothstep(-0.30, 0.20, along);',
  '    float Lw = 1.15 + 1.0 * R + 0.5 * str;',
  '    float Rw = R * (0.85 + 0.45 * max(-along, 0.0));',
  '    float g2 = exp(-(q * q) / (Rw * Rw)) * exp(along / Lw) * behind;',
  '    float ph = along * 5.2 - t * (4.2 + 2.8 * str) + float(i) * 1.9;',
  '    f += side * (str * 1.05 * sin(ph) * g2);',
  '    f += pd * (str * 0.45 * cos(ph) * g2);',
  '  }',
  '  return f;',
  '}'
].join(NL);

var LEAF_BEGIN = [
  '#include <begin_vertex>',
  'if (aShape.x > 0.0) {',
  '  float lfts = aShape.x / (aShape.x + aShape.y);',
  '  float lfn = 1.0 / (pow(lfts, aShape.x) * pow(1.0 - lfts, aShape.y));',
  '  float lft0 = aLeafUv.y, lfs0 = aLeafUv.x * 2.0 - 1.0;',
  '  transformed = leafPos(lft0, lfs0, lfn);',
  '  if (position.y > 0.5) {',   // the shell's back face: pushed back along the blade normal
  '    float lft = clamp(lft0, 0.04, 0.96), lfs = clamp(lfs0, -0.9, 0.9);',
  '    vec3 lfdt = leafPos(lft + 0.02, lfs, lfn) - leafPos(lft - 0.02, lfs, lfn);',
  '    vec3 lfds = leafPos(lft, lfs + 0.08, lfn) - leafPos(lft, lfs - 0.08, lfn);',
  '    transformed -= normalize(cross(lfdt, lfds)) * 0.022;',
  '  }',
  '}',
  'float lf = aLeafUv.y * aLeafUv.y * aSway;',
  'transformed.y += sin(uTime * 1.25 + aPhase) * 0.085 * lf;',
  'transformed.x += sin(uTime * 0.85 + aPhase * 1.7) * 0.045 * lf;',
  'mat4 lfIM = instanceMatrix;',
  'vec3 lfWP = (modelMatrix * lfIM * vec4(transformed, 1.0)).xyz;',
  'vec3 lfF = lfWake(lfWP, uTime);',
  'mat3 lfM = mat3(lfIM);',
  'vec3 lfL = vec3(dot(lfF, lfM[0]) / dot(lfM[0], lfM[0]), dot(lfF, lfM[1]) / dot(lfM[1], lfM[1]), 0.0);',
  'transformed.xy += lfL.xy * (lf * 0.10);   // world-space flow, projected into the blade plane (z along the blade stays put)'
].join(NL);

// the normal of the shaped blade, by differences across and along it (the ends are degenerate, so sample inside)
var LEAF_NORMAL = [
  '#include <beginnormal_vertex>',
  'if (aShape.x > 0.0) {',
  '  float lfts = aShape.x / (aShape.x + aShape.y);',
  '  float lfn = 1.0 / (pow(lfts, aShape.x) * pow(1.0 - lfts, aShape.y));',
  '  float lft = clamp(aLeafUv.y, 0.04, 0.96), lfs = clamp(aLeafUv.x * 2.0 - 1.0, -0.9, 0.9);',
  '  vec3 lfdt = leafPos(lft + 0.02, lfs, lfn) - leafPos(lft - 0.02, lfs, lfn);',
  '  vec3 lfds = leafPos(lft, lfs + 0.08, lfn) - leafPos(lft, lfs - 0.08, lfn);',
  '  objectNormal = normalize(cross(lfdt, lfds));',
  '}'
].join(NL);

var FRAG_PARS = [
  'uniform float uTrans;',
  'varying vec2 vLeafUv; varying vec4 vLeafP; varying float vSeed; varying vec2 vDim;',
  'float lfHash(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }',
  'float lfNoise(vec2 p) {',
  '  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);',
  '  return mix(mix(lfHash(i), lfHash(i + vec2(1.0, 0.0)), f.x), mix(lfHash(i + vec2(0.0, 1.0)), lfHash(i + vec2(1.0, 1.0)), f.x), f.y);',
  '}',
  '// the lamina is quilted between the lateral veins and its margin rolls under: a height field in leaf space',
  'float lfHeight(vec2 uv, float fade) {',
  '  float x = abs(uv.x - 0.5) * 2.0;',
  '  float ph = uv.y * vLeafP.x - 1.28 * x - 0.48 * x * x + vSeed;',
  '  float r = max(x - 0.70, 0.0);',
  '  return 0.0065 * vLeafP.y * cos(6.2832 * ph) * (1.0 - x) * fade - 0.22 * vDim.y * r * r;',
  '}'
].join(NL);

// veins, margin and mottling: they darken the albedo a little and decide how much light comes through the leaf
var FRAG_COLOR = [
  'float lfx = abs(vLeafUv.x - 0.5) * 2.0;',                  // 0 on the midrib, 1 on the margin
  'float lfy = vLeafUv.y;',
  'float lfw = fwidth(vLeafUv.x) * 2.0;',
  'float lfv = abs(vLeafP.y);',                               // vein contrast (negative: parallel veins, as on ribbon grass)
  'float lfPin = step(0.0, vLeafP.y) * smoothstep(0.5, 1.5, vLeafP.x);',
  'float lfRibW = mix(0.085, 0.030, lfy) * (1.0 + 0.8 * lfv);',
  'float lfRib = (1.0 - smoothstep(lfRibW * 0.3, lfRibW + lfw, lfx)) * clamp(1.7 * lfRibW / (lfRibW + lfw), 0.0, 1.0);',
  'float lfPh = lfy * vLeafP.x - 1.28 * lfx - 0.48 * lfx * lfx + vSeed;',
  'float lfLn = abs(fract(lfPh) - 0.5);',
  'float lfPw = fwidth(lfPh);',
  'float lfFade = (1.0 - smoothstep(0.22, 0.85, lfPw)) * lfPin;',   // veins thinner than a pixel fade out instead of shimmering
  'float lfSide = (1.0 - smoothstep(0.045, 0.13 + lfPw, lfLn)) * (1.0 - 0.8 * lfx) * lfFade;',
  'float lfPar = (1.0 - smoothstep(0.05, 0.16 + lfw, abs(fract(lfx * 4.5 + 0.25) - 0.5))) * (1.0 - step(0.0, vLeafP.y)) * clamp(0.5 / (lfw + 0.5), 0.0, 1.0);',
  'vec2 lfq = vec2(vLeafUv.x * 2.4, lfy * 4.2) + vSeed * 7.31;',
  'float lfMot = lfNoise(lfq);',
  'float lfSpk = lfNoise(lfq * 3.3 + 17.0);',
  'float lfDecay = smoothstep(0.44, 0.88, 0.44 * lfMot + 0.24 * lfSpk + 0.22 * lfx + 0.36 * vLeafP.w);',
  'float lfEdge = smoothstep(0.76, 1.0, lfx);',
  'vec3 lfAlb = diffuseColor.rgb;',
  'lfAlb *= 1.0 - lfv * (0.30 * lfRib + 0.17 * lfSide + 0.14 * lfPar);',
  'lfAlb *= 0.82 + 0.30 * lfMot + 0.12 * (lfSpk - 0.5);',
  'lfAlb *= 0.86 + 0.22 * lfy;',
  'lfAlb = mix(lfAlb, lfAlb * vec3(1.20, 1.12, 0.60), lfEdge * 0.5);',
  'lfAlb *= 1.0 - 0.42 * smoothstep(0.93, 1.0, lfx);',   // a thin dark margin: the blade reads as a rimmed object, not a cut-out
  'lfAlb = mix(lfAlb, lfAlb * vec3(1.10, 0.58, 0.28) + vec3(0.012, 0.005, 0.0), lfDecay * 0.85);',
  // ---- ageing and damage: a leaf that has been under water for weeks ----
  // lfAge is per leaf (0 fresh .. 1 dead, from the palette).  Everything here starts at the margin and
  // the tip and works inward, which is how a submerged leaf actually goes: it is eaten and dissolved,
  // not uniformly browned.
  // the palette's age is mostly young with a long tail; a linear map left the median leaf with holes
  // four pixels across.  This curve gives the middle-aged ones visible damage and keeps the young ones whole.
  'float lfAge = pow(clamp(vLeafP.w * 1.9, 0.0, 1.0), 0.65);',
  'float lfEdgeN = lfNoise(vec2(lfy * 6.0, lfx * 2.0) + vSeed * 5.3);',
  // bites: roundish holes, densest toward the margin and the tip
  'float lfBiteN = lfNoise(vec2(vLeafUv.x * 6.0, lfy * 9.0) + vSeed * 3.7);',
  'float lfBiteT = 0.90 - 0.62 * lfAge * (0.30 + 0.70 * max(lfx, lfy * 0.85));',
  'float lfBite = smoothstep(lfBiteT - 0.025, lfBiteT + 0.025, lfBiteN);',
  // the rim of a bite dies back before the hole opens: yellow, then brown
  'float lfHalo = smoothstep(lfBiteT - 0.22, lfBiteT - 0.02, lfBiteN) * (1.0 - lfBite);',
  // tears: slits that run out along the lateral veins
  'float lfTearN = lfNoise(vec2(floor(lfPh + 0.5) * 3.1, lfy * 2.0) + vSeed * 1.9);',
  'float lfTear = (1.0 - smoothstep(0.035, 0.085 + lfPw, lfLn)) * smoothstep(0.62 - 0.35 * lfAge, 0.70 - 0.35 * lfAge, lfTearN) * smoothstep(0.15, 0.55, lfx) * lfPin;',
  // the margin itself is eaten away, raggedly
  'float lfRag = smoothstep(1.0 - 0.46 * lfAge * (0.4 + 0.6 * lfEdgeN), 1.0, lfx + 0.10 * lfEdgeN);',
  'float lfGone = max(max(lfBite, lfTear), lfRag);',
  // on a dead leaf the tissue dissolves in patches and only the veins are left as lace
  'float lfLace = max(lfRib, lfSide * 0.85);',
  'float lfTissue = (1.0 - lfGone) * (1.0 - 0.88 * smoothstep(0.35, 0.90, lfAge) * smoothstep(0.38, 0.70, lfMot));',
  'lfTissue = clamp(max(lfTissue, lfLace * smoothstep(0.18, 0.45, lfAge)), 0.0, 1.0);',
  'lfAlb = mix(lfAlb, lfAlb * vec3(1.24, 0.90, 0.30), lfHalo * 0.90);',
  'lfAlb = mix(lfAlb, lfAlb * vec3(0.70, 0.42, 0.20), lfHalo * lfHalo * 0.85);',
  // a film of algae and silt settles on anything that has been under water for long
  'float lfFilm = smoothstep(0.30, 0.90, lfAge) * (0.35 + 0.65 * lfNoise(vec2(vLeafUv.x * 5.0, lfy * 7.0) + vSeed * 9.1));',
  'lfAlb = mix(lfAlb, vec3(0.105, 0.115, 0.070), lfFilm * 0.38);',
  // the underside of a leaf is paler and greyer than the top: a curled blade shows both, which is most
  // of what stops it reading as one flat card
  'float lfBack = float(!gl_FrontFacing);',
  'lfAlb = mix(lfAlb, lfAlb * vec3(0.86, 0.92, 0.80) + vec3(0.012, 0.014, 0.006), lfBack * 0.55);',
  'diffuseColor.rgb = lfAlb;',
  // holes are alpha-to-coverage, not alpha-test: with 4x MSAA the edge gets four steps of coverage,
  // so a bite has a soft rim instead of a staircase
  'diffuseColor.a = lfTissue;',
  '// light that comes through the leaf: veins and dead tissue stop it, the pillows between the veins pass it',
  'float lfThrough = vLeafP.z * (1.0 - lfv * (0.60 * lfRib + 0.40 * lfSide + 0.34 * lfPar))',
  '  * (0.70 + 0.34 * lfMot + 0.22 * smoothstep(0.06, 0.42, lfLn) * lfFade) * (1.0 - 0.65 * lfDecay) * (1.0 - 0.30 * lfEdge) * lfTissue;'
].join(NL);

var FRAG_ROUGH = 'roughnessFactor = clamp(roughnessFactor + 0.20 * lfv * lfRib + 0.10 * lfv * lfSide + 0.25 * lfDecay - 0.10 * (lfMot - 0.5), 0.25, 1.0);';

// bend the normal with the height field (cotangent frame from the screen-space derivatives of the leaf's own uv)
var FRAG_NORMAL = [
  '{',
  '  vec3 lfp0 = dFdx(-vViewPosition), lfp1 = dFdy(-vViewPosition);',
  '  vec2 lfu0 = dFdx(vLeafUv), lfu1 = dFdy(vLeafUv);',
  '  vec3 lfr1 = cross(lfp1, normal), lfr2 = cross(normal, lfp0);',
  '  float lfDet = dot(lfp0, lfr1);',
  '  float lfE = 0.012;',
  '  float lfH0 = lfHeight(vLeafUv, lfFade);',
  '  vec3 lfGrad = ((lfr1 * lfu0.x + lfr2 * lfu1.x) * (lfHeight(vLeafUv + vec2(lfE, 0.0), lfFade) - lfH0)',
  '    + (lfr1 * lfu0.y + lfr2 * lfu1.y) * (lfHeight(vLeafUv + vec2(0.0, lfE), lfFade) - lfH0))',
  '    / (lfE * (abs(lfDet) < 1e-10 ? 1e-10 : lfDet) * vDim.x);',
  '  lfGrad /= max(1.0, length(lfGrad) * 0.9);',
  '  normal = normalize(normal - lfGrad);',
  '}'
].join(NL);

var FRAG_TRANS = 'reflectedLight.directDiffuse += koiTrans * uTrans * (diffuseColor.rgb * vec3(1.10, 1.06, 0.50) * lfThrough + vec3(0.16, 0.15, 0.06) * lfv * (lfRib + 0.5 * lfSide));';

// leaves glow when the light is behind them: add the transmitted share of every direct light
function patchLeaf(mat, uniforms) {
  mat.onBeforeCompile = function (sh) {
    sh.uniforms.uTime = uniforms.uTime;
    sh.uniforms.uTrans = uniforms.uTrans;
    sh.uniforms.uWakeA = uniforms.uWakeA;
    sh.uniforms.uWakeB = uniforms.uWakeB;
    sh.vertexShader = ['uniform float uTime; attribute float aPhase; attribute float aSway; attribute vec2 aLeafUv; attribute vec4 aLeafP;',
      LEAF_FN, FLOW_GLSL, 'varying vec2 vLeafUv; varying vec4 vLeafP; varying float vSeed; varying vec2 vDim;'].join(NL) + NL + sh.vertexShader
      .replace('#include <beginnormal_vertex>', LEAF_NORMAL)
      .replace('#include <begin_vertex>', LEAF_BEGIN + NL +
        'vLeafUv = aLeafUv; vLeafP = aLeafP; vSeed = aPhase; vDim = vec2(length(instanceMatrix[2].xyz), length(instanceMatrix[0].xyz) / max(length(instanceMatrix[2].xyz), 1e-5));');
    var chunk = THREE.ShaderChunk.lights_fragment_begin.replace(
      /RE_Direct\(\s*directLight,[\s\S]*?reflectedLight\s*\);/g,
      '$&' + NL + 'koiTrans += directLight.color * max(0.0, dot(-geometryNormal, directLight.direction));');
    sh.fragmentShader = FRAG_PARS + NL + sh.fragmentShader
      .replace('#include <color_fragment>', '#include <color_fragment>' + NL + FRAG_COLOR)
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>' + NL + FRAG_ROUGH)
      .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>' + NL + FRAG_NORMAL)
      .replace('#include <lights_fragment_begin>', 'vec3 koiTrans = vec3(0.0);' + NL + chunk)
      .replace('#include <lights_fragment_end>', '#include <lights_fragment_end>' + NL + FRAG_TRANS);
    mat.userData.shader = sh;
  };
  mat.customProgramCacheKey = function () { return 'leaf-veined-aged'; };
}

// a leaf is rows along the blade by three columns across it.  The rows are stored base, widest, mid, tip first:
// the WebGPU ray tracer (src/rt/scene.js) reads vertices 1, 3, 5 and 10 as the base, the two widest points and the tip.
var LEAF_T = [0.0, 0.12, 0.32, 0.56, 0.80, 1.0];
// the blade grid (6 rows x 3 columns).  With `shell` it is a closed double layer: the same grid a second
// time (position.y = 1 marks it; the vertex shader offsets it along the blade normal) plus a rim that joins
// the two along both margins and the two ends.  Real leaves are thin enough that this is a couple of pixels
// at this scale -- but the edge then has a lip and the two faces get different light, which is what stops a
// blade reading as a cut-out.
function leafGeometry(shell) {
  var T = LEAF_T, order = [0, 2, 3, 5, 1, 4], slot = [], pos = [], uv = [], idx = [];
  for (var k = 0; k < order.length; k++) slot[order[k]] = k;
  for (var k2 = 0; k2 < order.length; k2++) {
    var t = T[order[k2]];
    var w = 0.17 * Math.pow(Math.sin(Math.PI * Math.pow(t, 0.72)), 0.85) * (1.0 - 0.22 * t);
    var arch = -0.15 * t * t + 0.05 * t;
    pos.push(-w, arch + 0.30 * w, t, 0, arch, t, w, arch + 0.30 * w, t);
    uv.push(0, t, 0.5, t, 1, t);
  }
  for (var r = 0; r < T.length - 1; r++) {
    var a = slot[r] * 3, b = slot[r + 1] * 3;
    idx.push(a, b, a + 1, a + 1, b, b + 1, a + 1, b + 1, a + 2, a + 2, b + 1, b + 2);
  }
  if (shell) {
    var V = pos.length / 3;   // 18
    for (var i = 0; i < V; i++) {
      pos.push(pos[i * 3], 1.0, pos[i * 3 + 2]);
      uv.push(uv[i * 2], uv[i * 2 + 1]);
    }
    for (var side = 0; side < 2; side++) {
      var c = side === 0 ? 0 : 2;
      for (var rr = 0; rr < T.length - 1; rr++) {
        var f0 = rr * 3 + c, f1 = (rr + 1) * 3 + c;
        idx.push(f0, f1, V + f0, V + f0, f1, V + f1);
      }
    }
    // the two ends
    idx.push(0, 2, V + 0, V + 0, 2, V + 2);
    idx.push(15, 17, V + 15, V + 15, 17, V + 17);
  }
  var g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('aLeafUv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

// a long strip with ten segments, so it can sway and bend: ribbon grass when it is shaped, a bare stem when it is not
function ribbonGeometry() {
  var N = 10, pos = [], uv = [], idx = [];
  for (var i = 0; i <= N; i++) {
    var t = i / N, w = 0.17 * (1.0 - 0.45 * Math.pow(t, 3.0));
    pos.push(-w, 0, t, w, 0, t);
    uv.push(0, t, 1, t);
  }
  for (var r = 0; r < N; r++) { var a = r * 2; idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3); }
  var g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('aLeafUv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

function pal(a, b, c, hot, d, rare) {
  return function (r) {
    var t = r(), k = 0.84 + r() * 0.32;
    if (hot && r() < hot) return [c[0] * k, c[1] * k, c[2] * k, 0.5 + r() * 0.5];          // a withered leaf
    if (rare && r() < rare) return [d[0] * k, d[1] * k, d[2] * k, 0.08 + r() * 0.3];       // an off-colour one
    // the fourth value is the leaf's age: most are young, a good share are middle-aged
    var age = r() < 0.55 ? r() * 0.14 : 0.14 + r() * 0.50;
    return [lerp(a[0], b[0], t) * k, lerp(a[1], b[1], t) * k, lerp(a[2], b[2], t) * k, age];
  };
}

export function makeFoliage(rand, quality, uniforms) {
  var MAXL = Math.round(16400 * quality), MAXR = Math.round(1000 * quality);
  var geo = leafGeometry(true), rgeo = ribbonGeometry();
  var lu = { uTime: uniforms.uTime, uTrans: { value: 0.8 }, uWakeA: uniforms.uWakeA, uWakeB: uniforms.uWakeB };
  var mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.5, metalness: 0.0, side: THREE.DoubleSide,
    emissive: 0x050f02, emissiveIntensity: 1.0, alphaToCoverage: true });   // bites and tears are coverage, not cut-outs
  patchLeaf(mat, lu);
  var depthMat = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide });
  depthMat.onBeforeCompile = function (sh) {
    sh.uniforms.uTime = uniforms.uTime;
    sh.uniforms.uWakeA = uniforms.uWakeA;
    sh.uniforms.uWakeB = uniforms.uWakeB;
    sh.vertexShader = ['uniform float uTime; attribute float aPhase; attribute float aSway; attribute vec2 aLeafUv; attribute vec4 aLeafP;',
      'varying vec2 vLeafUv; varying vec4 vLeafP; varying float vSeed;', LEAF_FN, FLOW_GLSL].join(NL) + NL +
      sh.vertexShader.replace('#include <begin_vertex>', LEAF_BEGIN + NL + 'vLeafUv = aLeafUv; vLeafP = aLeafP; vSeed = aPhase;');
    // A bite that lets no light through is only half a bite: the shadow has to have the hole too.
    // Same noise and same thresholds as the colour pass, so the shadow matches the leaf.
    sh.fragmentShader = [
      'varying vec2 vLeafUv; varying vec4 vLeafP; varying float vSeed;',
      'float lfHash(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }',
      'float lfNoise(vec2 p) {',
      '  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);',
      '  return mix(mix(lfHash(i), lfHash(i + vec2(1.0, 0.0)), f.x), mix(lfHash(i + vec2(0.0, 1.0)), lfHash(i + vec2(1.0, 1.0)), f.x), f.y);',
      '}'
    ].join(NL) + NL + sh.fragmentShader.replace('#include <map_fragment>', '#include <map_fragment>' + NL + [
      '{',
      '  float lfx = abs(vLeafUv.x - 0.5) * 2.0, lfy = vLeafUv.y;',
      '  float lfAge = pow(clamp(vLeafP.w * 1.9, 0.0, 1.0), 0.65);',
      '  float lfBiteN = lfNoise(vec2(vLeafUv.x * 6.0, lfy * 9.0) + vSeed * 3.7);',
      '  float lfBiteT = 0.90 - 0.62 * lfAge * (0.30 + 0.70 * max(lfx, lfy * 0.85));',
      '  float lfBite = smoothstep(lfBiteT - 0.025, lfBiteT + 0.025, lfBiteN);',
      '  float lfEdgeN = lfNoise(vec2(lfy * 6.0, lfx * 2.0) + vSeed * 5.3);',
      '  float lfRag = smoothstep(1.0 - 0.46 * lfAge * (0.4 + 0.6 * lfEdgeN), 1.0, lfx + 0.10 * lfEdgeN);',
      '  if (max(lfBite, lfRag) > 0.5) discard;',
      '}'
    ].join(NL));
  };
  var mesh = new THREE.InstancedMesh(geo, mat, MAXL);
  mesh.customDepthMaterial = depthMat;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  var phases = new Float32Array(MAXL), sways = new Float32Array(MAXL), cols = new Float32Array(MAXL * 3);
  var shape = new Float32Array(MAXL * 4), form = new Float32Array(MAXL * 4), leafP = new Float32Array(MAXL * 4), count = 0;
  // second instanced mesh: ribbon grass and the stems (rachis, petioles, moss threads)
  var rmesh = new THREE.InstancedMesh(rgeo, mat, MAXR);
  rmesh.customDepthMaterial = depthMat;
  rmesh.castShadow = true; rmesh.receiveShadow = true; rmesh.frustumCulled = false;
  var rphases = new Float32Array(MAXR), rsway = new Float32Array(MAXR), rcols = new Float32Array(MAXR * 3);
  var rshape = new Float32Array(MAXR * 4), rform = new Float32Array(MAXR * 4), rleafP = new Float32Array(MAXR * 4), rcount = 0;
  var ROOT_COL = [0.082, 0.060, 0.033, 0.45];   // hanging roots: brown, slightly decayed (blacker than this read as black stripes)
  var tally = {}, grp = 'misc';
  var X = new THREE.Vector3(), Y = new THREE.Vector3(), Z = new THREE.Vector3(), M = new THREE.Matrix4();
  var UP = new THREE.Vector3(0, 1, 0);
  var p = new THREE.Vector3(), d = new THREE.Vector3(), u = new THREE.Vector3(), side = new THREE.Vector3(), tmp = new THREE.Vector3();
  var at = new THREE.Vector3(), root = new THREE.Vector3(), out = new THREE.Vector3(), prev = new THREE.Vector3();

  // ---- where things may grow ----
  // the school swims down the middle of the cleft: nothing leafy may hang into that column between the lens and the fish
  function inSchoolZone(x, y, z) { return Math.abs(x) < 1.3 && y > -4.9 && y < -1.6 && z > -9.5; }
  function blocksCentre(pos, len) {
    for (var k = 0.25; k <= 1.0; k += 0.25) if (inSchoolZone(pos.x + Z.x * len * k, pos.y + Z.y * len * k, pos.z + Z.z * len * k)) return true;
    return false;
  }
  // the rock face at (z, y) measured against its surroundings: > 0 sits in a pocket, < 0 stands on a knob
  function pocket(side, z, y) {
    return wallSurface(z, y, side) - 0.25 * (wallSurface(z - 0.35, y, side) + wallSurface(z + 0.35, y, side) + wallSurface(z, y - 0.35, side) + wallSurface(z, y + 0.35, side));
  }

  function frame(up) {
    Y.copy(up).addScaledVector(Z, -up.dot(Z));
    if (Y.lengthSq() < 1e-6) { Y.set(0, 1, 0).addScaledVector(Z, -Z.y); }
    if (Y.lengthSq() < 1e-6) { Y.set(1, 0, 0).addScaledVector(Z, -Z.x); }
    Y.normalize();
    X.crossVectors(Y, Z);
  }

  // sh: [e0, e1, fold slope, droop, twist, ruffle, asymmetry, sideways bend] in design units (fractions of the blade's length)
  function add(pos, dir, up, len, wid, c, sh, vein, veinAmt, trans, sway) {
    if (count >= MAXL) return;
    Z.copy(dir).normalize();
    if (pos.z + Z.z * len > Z_PLANT || blocksCentre(pos, len)) return;      // nothing grows nearer to the lens than Z_PLANT, tips included
    frame(up);
    var wx = len * wid, o = count * 4;
    M.set(X.x * wx, Y.x * len, Z.x * len, pos.x,
          X.y * wx, Y.y * len, Z.y * len, pos.y,
          X.z * wx, Y.z * len, Z.z * len, pos.z,
          0, 0, 0, 1);
    mesh.setMatrixAt(count, M);
    phases[count] = rand() * 6.283; sways[count] = sway === undefined ? 1 : sway;
    cols[count * 3] = c[0]; cols[count * 3 + 1] = c[1]; cols[count * 3 + 2] = c[2];
    shape[o] = sh[0]; shape[o + 1] = sh[1]; shape[o + 2] = sh[2] * wid; shape[o + 3] = sh[3];
    form[o] = sh[4]; form[o + 1] = sh[5]; form[o + 2] = sh[6]; form[o + 3] = sh[7] / wid;
    leafP[o] = vein; leafP[o + 1] = veinAmt; leafP[o + 2] = trans; leafP[o + 3] = c[3] || 0;
    tally[grp] = (tally[grp] || 0) + 1;
    count++;
  }

  // a strip `hw` wide (half width); sh == null leaves it a plain stem
  function addRibbon(pos, dir, up, len, hw, c, sway, sh, vein, veinAmt, trans) {
    if (rcount >= MAXR) return;
    Z.copy(dir).normalize();
    if (pos.z + Z.z * len > Z_PLANT || blocksCentre(pos, len)) return;
    frame(up);
    var wx = hw / 0.17, o = rcount * 4;
    M.set(X.x * wx, Y.x * len, Z.x * len, pos.x,
          X.y * wx, Y.y * len, Z.y * len, pos.y,
          X.z * wx, Y.z * len, Z.z * len, pos.z,
          0, 0, 0, 1);
    rmesh.setMatrixAt(rcount, M);
    rphases[rcount] = rand() * 6.283; rsway[rcount] = sway;
    rcols[rcount * 3] = c[0]; rcols[rcount * 3 + 1] = c[1]; rcols[rcount * 3 + 2] = c[2];
    if (sh) {
      rshape[o] = sh[0]; rshape[o + 1] = sh[1]; rshape[o + 2] = sh[2] * wx / len; rshape[o + 3] = sh[3];
      rform[o] = sh[4]; rform[o + 1] = sh[5]; rform[o + 2] = sh[6]; rform[o + 3] = sh[7] / wx;
    }
    rleafP[o] = vein; rleafP[o + 1] = veinAmt; rleafP[o + 2] = trans; rleafP[o + 3] = c[3] || 0;
    tally[grp + ':stem'] = (tally[grp + ':stem'] || 0) + 1;
    rcount++;
  }

  // ---- blade shapes ----
  var PINNA = [0.62, 1.05, 0.34, 0.14, 0.22, 0.012, 0.10, 0.03];    // fern leaflet: lanceolate, folded up along the midrib
  var BROAD = [0.50, 1.15, 0.16, 0.34, 0.35, 0.050, 0.08, 0.05];    // broad leaf: ovate, wavy margin, arching over
  var MOSS = [0.55, 1.30, 0.55, 0.10, 0.10, 0.004, 0.06, 0.01];     // moss leaf: narrow and keeled
  var GRASS = [0.22, 0.60, 0.45, 0.45, 0.30, 0.004, 0.05, 0.04];    // hairgrass: a long tapering blade
  var STEM = [0.60, 1.00, 0.22, 0.20, 0.20, 0.015, 0.08, 0.02];     // small ovate leaf of a stem plant
  var LITTER = [0.55, 1.00, 0.75, 0.10, 0.60, 0.070, 0.22, 0.08];   // a dead leaf curls as it dries
  var RIBBON = [0.06, 0.16, 0.25, 0.10, 1.20, 0.004, 0.00, 0.06];   // vallisneria: parallel-sided, long taper, twisting
  function vary(sh) {
    return [sh[0] * (0.9 + rand() * 0.2), sh[1] * (0.9 + rand() * 0.2), sh[2] * (0.6 + rand() * 0.8), sh[3] * (0.5 + rand() * 1.0),
      (rand() - 0.5) * 2 * sh[4], sh[5] * (0.4 + rand() * 1.2), (rand() - 0.5) * 2 * sh[6], (rand() - 0.5) * 2 * sh[7]];
  }

  // ---- colours (linear) ----
  var palRim = pal([0.400, 0.420, 0.045], [0.270, 0.330, 0.035], [0.500, 0.400, 0.070], 0.14, [0.300, 0.200, 0.050], 0.06);
  var palFern = pal([0.130, 0.190, 0.020], [0.210, 0.250, 0.025], [0.300, 0.250, 0.040], 0.13, [0.090, 0.120, 0.020], 0.08);
  var palMoss = pal([0.060, 0.105, 0.012], [0.105, 0.150, 0.016], [0.150, 0.140, 0.030], 0.09, [0.040, 0.070, 0.020], 0.10);
  var palWeep = pal([0.160, 0.240, 0.030], [0.260, 0.310, 0.040], [0.300, 0.270, 0.050], 0.07);
  var palBroad = pal([0.085, 0.160, 0.020], [0.160, 0.240, 0.030], [0.280, 0.240, 0.040], 0.10, [0.360, 0.400, 0.060], 0.12);
  var palBush = pal([0.140, 0.200, 0.020], [0.240, 0.270, 0.030], [0.320, 0.260, 0.040], 0.12, [0.300, 0.140, 0.060], 0.08);
  var palDark = pal([0.045, 0.060, 0.011], [0.085, 0.100, 0.015], [0.100, 0.085, 0.030], 0.06);
  var palGrass = pal([0.300, 0.300, 0.035], [0.220, 0.250, 0.028], [0.380, 0.320, 0.050], 0.10);
  var palRib = pal([0.100, 0.130, 0.012], [0.170, 0.190, 0.018], [0.220, 0.190, 0.030], 0.08);
  var LITTER_COLS = [[0.220, 0.125, 0.035], [0.120, 0.065, 0.022], [0.300, 0.200, 0.060], [0.170, 0.075, 0.030], [0.100, 0.085, 0.030]];
  function palLitter(r) {
    var c = LITTER_COLS[Math.floor(r() * LITTER_COLS.length)], k = 0.7 + r() * 0.6;
    return [c[0] * k, c[1] * k, c[2] * k, 0.55 + r() * 0.45];
  }
  var RACHIS = [0.100, 0.075, 0.020], MOSS_STEM = [0.070, 0.070, 0.015], PETIOLE = [0.090, 0.130, 0.020], GREEN_STEM = [0.110, 0.120, 0.025];

  // ---- plants ----
  // a pinnate frond: a rachis that leaves its root along `out` and bends under gravity (or climbs, with negative
  // gravity), carrying leaflets that shorten toward the tip.  It is cut back until it stays out of the school's column.
  function frond(rootP, outV, len, o) {
    var n, seg, pts = [], i;
    for (var attempt = 0; attempt < 5; attempt++) {
      n = Math.max(4, Math.round(len / o.step)); seg = len / n;
      pts.length = 0; p.copy(rootP); d.copy(outV).normalize(); pts.push(p.clone());
      for (i = 1; i <= n; i++) { d.y -= o.gravity * seg; d.normalize(); p.addScaledVector(d, seg); pts.push(p.clone()); }
      var ok = true;
      for (i = 0; i <= n && ok; i++) {
        var q = pts[i];
        if (q.z + o.leaf0 > Z_PLANT) ok = false;
        else if (q.z > -9.5 && Math.abs(q.x) < 1.3 + o.leaf0 * 0.6 && q.y - o.leaf0 * 0.7 < -1.6 && q.y + o.leaf0 * 0.7 > -4.9) ok = false;
      }
      if (ok) break;
      len *= 0.8;
      if (attempt === 4) return;
    }
    var k = Math.max(2, Math.round(n / 3));
    for (var j = 0; j < n; j += k) {
      tmp.copy(pts[Math.min(n, j + k)]).sub(pts[j]);
      addRibbon(pts[j], tmp, UP, tmp.length() * 1.03, o.stem * (1.0 - 0.55 * j / n), o.stemCol, 0, null, 0, 0, 0.15);
    }
    for (i = 0; i <= n; i++) {
      var t = i / n;
      d.copy(pts[Math.min(n, i + 1)]).sub(pts[Math.max(0, i - 1)]).normalize();
      side.crossVectors(d, UP);
      if (side.lengthSq() < 1e-4) side.set(1, 0, 0);
      side.normalize();
      var ll = lerp(o.leaf0, o.leaf1, Math.pow(t, 0.8)) * (0.8 + 0.2 * smoothstep(0.0, 0.2, t)) * (0.85 + rand() * 0.3);
      for (var s = -1; s <= 1; s += 2) {
        if (rand() < o.gap) continue;
        var f = clamp(i + (s < 0 ? 0.5 : 0), 0, n), i0 = Math.min(n - 1, Math.floor(f));   // the two ranks alternate along the rachis
        at.copy(pts[i0]).lerp(pts[i0 + 1], f - i0);
        at.x += (rand() - 0.5) * 0.03; at.y += (rand() - 0.5) * 0.03; at.z += (rand() - 0.5) * 0.03;
        tmp.copy(d).multiplyScalar(0.62).addScaledVector(side, s * (0.60 + rand() * 0.28));
        tmp.y -= o.droop * (0.5 + rand());
        u.set((rand() - 0.5) * 0.7, 1, (rand() - 0.5) * 0.7);
        add(at, tmp, u, ll, o.wid * (0.85 + rand() * 0.3), o.pal(rand), vary(o.shape), o.vein * (0.85 + rand() * 0.3), o.veinAmt, o.trans);
      }
    }
    tmp.copy(d); tmp.y -= 0.2;
    add(pts[n], tmp, UP, o.leaf1 * 1.15, o.wid, o.pal(rand), vary(o.shape), o.vein, o.veinAmt, o.trans);   // the frond ends in a terminal leaflet
  }

  // a tuft of small leaves standing off the rock
  function tuft(pos, nrm, n, l0, l1, palette, spread, sh, vein, veinAmt, trans) {
    for (var i = 0; i < n; i++) {
      d.set(nrm[0] * (0.35 + rand() * 0.55) + (rand() - 0.5) * spread,
            nrm[1] * (0.35 + rand() * 0.55) + (rand() - 0.25) * spread,
            nrm[2] * (0.35 + rand() * 0.55) + (rand() - 0.5) * spread);
      u.set(nrm[0] + (rand() - 0.5) * 0.6, nrm[1] + 0.8 + (rand() - 0.5) * 0.6, nrm[2] + (rand() - 0.5) * 0.6);
      tmp.set(pos.x + (rand() - 0.5) * 0.14, pos.y + (rand() - 0.5) * 0.14, pos.z + (rand() - 0.5) * 0.14);
      add(tmp, d, u, lerp(l0, l1, rand()), 0.9 + rand() * 0.6, palette(rand), vary(sh), vein, veinAmt, trans);
    }
  }

  // a hanging moss stem: a thread with tiny leaves spiralling round it, the way the reference's wall moss weeps
  function mossStem(rootP, outV, len) {
    var n = Math.max(2, Math.round(len / 0.4)), seg = len / n;
    p.copy(rootP); d.copy(outV).normalize(); prev.copy(rootP);
    for (var i = 1; i <= n; i++) {
      d.y -= 0.9 * seg; d.x += (rand() - 0.5) * 0.3; d.z += (rand() - 0.5) * 0.3; d.normalize();
      p.addScaledVector(d, seg);
      if (p.z > Z_PLANT - 0.05) break;
      tmp.copy(p).sub(prev);
      addRibbon(prev, tmp, UP, tmp.length() * 1.03, 0.0055 + rand() * 0.003, MOSS_STEM, 0, null, 0, 0, 0.25);
      var m = Math.max(3, Math.round(seg / 0.068)), a0 = rand() * 6.283;
      for (var k = 0; k < m; k++) {
        at.copy(prev).lerp(p, (k + rand() * 0.7) / m);
        var a = a0 + k * 2.4 + (rand() - 0.5);
        side.set(Math.cos(a), 0, Math.sin(a));
        tmp.copy(d).multiplyScalar(0.8).addScaledVector(side, 0.5 + rand() * 0.3);
        tmp.y -= 0.2 * rand();
        u.set(side.x * 0.7, 1, side.z * 0.7);
        add(at, tmp, u, 0.07 + rand() * 0.06, 0.55 + rand() * 0.25, palWeep(rand), vary(MOSS), 0, 0.5, 0.9);
      }
      prev.copy(p);
    }
  }

  // a rosette of broad leaves on petioles
  function rosette(rootP, n, l0, l1, lean) {
    var a0 = rand() * 6.283;
    for (var i = 0; i < n; i++) {
      var a = a0 + (i + (rand() - 0.5) * 0.8) / n * 6.283, el = 0.5 + rand() * 0.7;
      out.set(Math.cos(a) * Math.cos(el) + lean[0], Math.sin(el), Math.sin(a) * Math.cos(el) + lean[1]).normalize();
      var pl = 0.10 + rand() * 0.26;
      p.copy(rootP).addScaledVector(out, pl);
      addRibbon(rootP, out, UP, pl * 1.04, 0.010 + rand() * 0.006, PETIOLE, 0, null, 0, 0, 0.2);
      d.copy(out); d.y -= 0.30 + rand() * 0.5; d.normalize();
      p.y += 0.015;
      u.set((rand() - 0.5) * 0.5, 1, (rand() - 0.5) * 0.5);
      add(p, d, u, lerp(l0, l1, rand()), 1.55 + rand() * 0.7, palBroad(rand), vary(BROAD), 7 + rand() * 3, 1.0, 0.85);
    }
  }

  // a dead leaf lying along the rock face (only where the rock is flat enough to hold one)
  function litterOnWall(side, z, y) {
    var nrm = wallNormal(side, z, y);
    if (nrm[1] < 0.10) return;
    var a = rand() * 6.283, len = 0.26 + rand() * 0.30;
    var z1 = z + Math.cos(a) * len, y1 = y + Math.sin(a) * len * 0.8;
    if (z1 > Z_PLANT - 0.1 || y1 < -H_FLOOR + 0.15 || y1 > ROCK_TOP - 0.05) return;
    p.set(side * wallSurface(z, y, side), y, z);
    d.set(side * wallSurface(z1, y1, side), y1, z1).sub(p).normalize();
    u.set(nrm[0], nrm[1], nrm[2]);
    p.addScaledVector(u, 0.02 + rand() * 0.03);
    var sh = vary(LITTER);
    if (rand() < 0.3) sh[2] = -sh[2];
    add(p, d, u, len, 1.5 + rand() * 0.8, palLitter(rand), sh, 6 + rand() * 3, 1.0, 0.3, 0.12);
  }
  function litterOnSand(x, z) {
    var yaw = rand() * 6.283, len = 0.26 + rand() * 0.30;
    var x1 = x + Math.cos(yaw) * len, z1 = z + Math.sin(yaw) * len;
    if (z1 > Z_PLANT - 0.1 || Math.abs(x1) > wallSurface(z1, -H_FLOOR, x1 > 0 ? 1 : -1) - 0.3) return;
    p.set(x, -H_FLOOR + floorHeight(x, z) + 0.02, z);
    d.set(x1, -H_FLOOR + floorHeight(x1, z1) + 0.02, z1).sub(p).normalize();
    u.set((rand() - 0.5) * 0.3, 1, (rand() - 0.5) * 0.3);
    var sh = vary(LITTER);
    if (rand() < 0.3) sh[2] = -sh[2];
    add(p, d, u, len, 1.5 + rand() * 0.8, palLitter(rand), sh, 6 + rand() * 3, 1.0, 0.3, 0.12);
  }

  function grassClump(x, z, n, big) {
    var y0 = floorHeight(x, z);
    for (var q = 0; q < n; q++) {
      var a = rand() * 6.283, r = Math.sqrt(rand()) * 0.11, gx = x + Math.cos(a) * r, gz = z + Math.sin(a) * r;
      tmp.set(gx, -H_FLOOR + floorHeight(gx, gz) - 0.02, gz);
      d.set((rand() - 0.5) * 0.9, 1.0, (rand() - 0.5) * 0.9);
      u.set(rand() - 0.5, 0.3, rand() - 0.5);
      add(tmp, d, u, (0.16 + rand() * 0.26) * big, 0.26 + rand() * 0.2, palGrass(rand), vary(GRASS), 0, 0.4, 0.9);
    }
    return y0;
  }

  // grow `cl` clusters on a wall: each starts where `where` likes the rock and thins out around that spot
  function wallClusters(side, cl, z0, z1, y0, y1, where, radius, per, plant) {
    for (var c = 0; c < cl; c++) {
      var z = 0, y = 0, ok = false;
      for (var tries = 0; tries < 14 && !ok; tries++) {
        z = lerp(z0, z1, Math.pow(rand(), 0.85)); y = lerp(y0, y1, Math.pow(rand(), 1.1));
        ok = where(z, y, side);
      }
      if (!ok) continue;
      var m = Math.round(per * (0.6 + rand() * 0.8)), r = radius * (0.6 + rand() * 0.8);
      for (var k = 0; k < m; k++) {
        var a = rand() * 6.283, dd = r * 0.55 * Math.sqrt(-2.0 * Math.log(1.0 - rand() * 0.95));   // densest at the heart of the clump
        var pz = z + Math.cos(a) * dd, py = y + Math.sin(a) * dd;
        if (pz > z0 || py < y0 || py > y1 || !where(pz, py, side)) continue;
        plant(side, pz, py);
      }
    }
  }
  function wallRoot(side, z, y, off) { root.set(side * (wallSurface(z, y, side) - off), y, z); }

  // 1. fronds rooted on the rock rims at the water line, leaning over the cleft into the light: the back-lit showpieces
  grp = 'rim';
  var NCL = Math.round(17 * quality);
  for (var c = 0; c < NCL; c++) {
    var rs = rand() < 0.62 ? 1 : -1;
    var cz = Math.min(BEAM_Z + 0.5 + (rand() - 0.5) * 11.0, Z_PLANT - 1.6), cm = 3 + Math.floor(rand() * 3);
    for (var f = 0; f < cm; f++) {
      var fz = Math.min(cz + (rand() - 0.5) * 1.8, Z_PLANT - 1.0), fy = ROCK_TOP - 0.08 - rand() * 0.45;
      wallRoot(rs, fz, fy, 0.10);
      out.set(-rs * (0.75 + rand() * 0.5), 0.30 + rand() * 0.4, (rand() - 0.5) * 0.9);
      frond(root, out, 1.1 + rand() * 1.7, { step: 0.14, gravity: 1.5, droop: 0.25, leaf0: 0.46, leaf1: 0.16, wid: 0.62, pal: palRim,
        shape: PINNA, vein: 7, veinAmt: 0.8, trans: 1.0, stem: 0.013, stemCol: RACHIS, gap: 0.05 });
    }
  }

  // 2. the mossy carpet on the right wall: it gathers in the pockets of the relief, so the rock still shows between the cushions
  grp = 'mossR';
  wallClusters(1, Math.round(210 * quality), Z_PLANT - 0.3, -20.0, -H_FLOOR + 0.3, ROCK_TOP - 0.12,
    function (z, y, side) { return fbm(z * 0.33, y * 0.33, 77.0, 3) > 0.44 && pocket(side, z, y) > -0.03; },
    1.1, 8, function (side, z, y) {
      var zs = lerp(0.62, 1.0, smoothstep(2.0, -3.0, z));   // smaller leaves close to the lens
      wallRoot(side, z, y, 0.02);
      tuft(root, wallNormal(side, z, y), 5 + Math.floor(rand() * 4), 0.11 * zs, 0.27 * zs, palMoss, 1.5, MOSS, 0, 0.45, 0.75);
    });

  // 3. ferns that grow out of the right wall and droop into the slot
  grp = 'fernR';
  wallClusters(1, Math.round(24 * quality), Z_PLANT - 0.4, -16.0, -H_FLOOR + 0.6, ROCK_TOP - 0.4,
    function (z, y, side) { return fbm(z * 0.30, y * 0.30, 41.0, 3) > 0.42 && pocket(side, z, y) > 0.0; },
    0.9, 3, function (side, z, y) {
      wallRoot(side, z, y, 0.05);
      out.set(-0.55 - rand() * 0.35, 0.25 + rand() * 0.4, (rand() - 0.5) * 1.1);
      frond(root, out, 0.9 + rand() * 0.8, { step: 0.11, gravity: 0.75, droop: 0.2, leaf0: 0.28, leaf1: 0.11, wid: 0.62, pal: palFern,
        shape: PINNA, vein: 6, veinAmt: 0.75, trans: 0.95, stem: 0.009, stemCol: RACHIS, gap: 0.06 });
    });

  // 4. weeping moss: curtains of fine stems hanging off the right wall near the lens
  grp = 'weep';
  wallClusters(1, Math.round(14 * quality), Z_PLANT - 0.4, -8.5, -4.6, 0.05,
    function (z, y) { return fbm(z * 0.45, y * 0.45, 63.0, 3) > 0.43; },
    0.7, 7, function (side, z, y) {
      wallRoot(side, z, y, 0.03);
      out.set(-0.25 - rand() * 0.3, -0.2 - rand() * 0.3, (rand() - 0.5) * 0.5);
      mossStem(root, out, 0.5 + rand() * 0.9);
    });

  // 4b. the big pinnate ferns: the photograph's signature plant.  Large fronds out of both walls at mid
  // height, arching down into the cleft, with leaflets three times the size of the rim ferns'.
  grp = 'bigFern';
  wallClusters(1, Math.round(7 * quality), Z_PLANT - 0.8, -15.0, -4.0, -0.9,
    function (z, y, side) { return pocket(side, z, y) > 0.02; },
    0.6, 2, function (side, z, y) {
      wallRoot(side, z, y, 0.06);
      out.set(-0.80 - rand() * 0.35, 0.30 + rand() * 0.35, (rand() - 0.5) * 0.9);
      frond(root, out, 1.6 + rand() * 1.1, { step: 0.15, gravity: 1.05, droop: 0.24, leaf0: 0.62, leaf1: 0.20, wid: 0.86, pal: palFern,
        shape: PINNA, vein: 7, veinAmt: 0.85, trans: 0.95, stem: 0.014, stemCol: RACHIS, gap: 0.05 });
    });
  wallClusters(-1, Math.round(6 * quality), Z_PLANT - 0.8, -15.0, -4.6, -1.1,
    function (z, y, side) { return pocket(side, z, y) > 0.02; },
    0.6, 2, function (side, z, y) {
      wallRoot(side, z, y, 0.06);
      out.set(0.80 + rand() * 0.35, 0.30 + rand() * 0.35, (rand() - 0.5) * 0.9);
      frond(root, out, 1.5 + rand() * 1.0, { step: 0.15, gravity: 1.05, droop: 0.24, leaf0: 0.58, leaf1: 0.19, wid: 0.84, pal: palDark,
        shape: PINNA, vein: 7, veinAmt: 0.85, trans: 0.9, stem: 0.014, stemCol: RACHIS, gap: 0.05 });
    });

  // 4c. roots hanging off the rim down the face of the wall
  grp = 'roots';
  var NRT = Math.round(30 * quality);
  for (var rt = 0; rt < NRT; rt++) {
    var rts = rand() < 0.5 ? -1 : 1, rtz = lerp(Z_PLANT - 3.2, -16.0, Math.pow(rand(), 0.8));   // none near the lens: a root there is a black bar across the frame
    var rty = ROCK_TOP - 0.05 - rand() * 0.5, rlen = 0.7 + rand() * 1.8;
    wallRoot(rts, rtz, rty, 0.04);
    out.set(-rts * (0.05 + rand() * 0.12), -1, (rand() - 0.5) * 0.3).normalize();
    addRibbon(root, out, new THREE.Vector3(rand() - 0.5, 0, rand() - 0.5), rlen, 0.005 + rand() * 0.006, ROOT_COL, 0.25, vary(RIBBON), 0, 0, 0.1);
  }

  // 4d. the ledges collect their own growth: moss cushions and young ferns on the shelf
  grp = 'ledge';
  for (var ls2 = 0; ls2 < 2; ls2++) {
    var lside = ls2 === 0 ? 1 : -1, shelfY = -4.30 - 0.55 * lside;
    wallClusters(lside, Math.round(26 * quality), Z_PLANT - 0.5, -16.0, shelfY - 0.10, shelfY + 0.34,
      function (z, y) { return true; },
      0.35, 4, function (side, z, y) {
        wallRoot(side, z, y, 0.03);
        tuft(root, wallNormal(side, z, y), 4 + Math.floor(rand() * 3), 0.10, 0.26, palMoss, 1.5, MOSS, 0, 0.45, 0.75);
        if (rand() < 0.30) {
          out.set(-side * (0.6 + rand() * 0.4), 0.35 + rand() * 0.3, (rand() - 0.5) * 0.8);
          frond(root, out, 0.55 + rand() * 0.5, { step: 0.11, gravity: 0.9, droop: 0.2, leaf0: 0.24, leaf1: 0.10, wid: 0.62, pal: palFern,
            shape: PINNA, vein: 6, veinAmt: 0.75, trans: 0.95, stem: 0.008, stemCol: RACHIS, gap: 0.06 });
        }
      });
  }

  // 5. the right foreground on the sand: broad-leaved rosettes among stem plants
  grp = 'broadR';
  var NBR = Math.round(6 * quality);
  for (var b = 0; b < NBR; b++) {
    var bx = 2.0 + rand() * 1.2, bz = lerp(Z_PLANT - 0.8, -6.0, rand());
    root.set(bx, -H_FLOOR + floorHeight(bx, bz) - 0.02, bz);
    rosette(root, 5 + Math.floor(rand() * 4), 0.34, 0.62, [-0.25, 0]);
  }
  grp = 'stemR';
  var NST = Math.round(11 * quality);
  for (var sc = 0; sc < NST; sc++) {
    var sx = 1.9 + rand() * 1.2, sz = lerp(Z_PLANT - 0.6, -4.5, rand()), sm = 3 + Math.floor(rand() * 4);
    for (var st = 0; st < sm; st++) {
      var px = sx + (rand() - 0.5) * 0.7, pz = sz + (rand() - 0.5) * 0.7;
      root.set(px, -H_FLOOR + floorHeight(px, pz) - 0.02, pz);
      out.set((rand() - 0.5) * 1.0, 1, (rand() - 0.5) * 1.0);
      frond(root, out, 0.8 + rand() * 1.1, { step: 0.13, gravity: -0.10, droop: -0.05, leaf0: 0.24, leaf1: 0.12, wid: 1.25, pal: palBush,
        shape: STEM, vein: 4.5, veinAmt: 0.6, trans: 0.9, stem: 0.010, stemCol: GREEN_STEM, gap: 0.04 });
    }
  }

  // 6. the left wall stays a dark silhouette: sparse moss, a few hanging fronds, a little growth on the sand
  grp = 'mossL';
  wallClusters(-1, Math.round(88 * quality), Z_PLANT - 0.3, -18.0, -H_FLOOR + 0.3, ROCK_TOP - 0.12,
    function (z, y, side) { return fbm(z * 0.4, y * 0.4, 13.0, 3) > 0.46 && pocket(side, z, y) > -0.02; },
    1.0, 5, function (side, z, y) {
      wallRoot(side, z, y, 0.02);
      tuft(root, wallNormal(side, z, y), 5 + Math.floor(rand() * 3), 0.13, 0.32, palDark, 1.4, MOSS, 0, 0.45, 0.6);
    });
  grp = 'fernL';
  wallClusters(-1, Math.round(5 * quality), Z_PLANT - 0.5, -10.0, ROCK_TOP - 2.7, ROCK_TOP - 0.5,
    function (z, y) { return fbm(z * 0.35, y * 0.35, 23.0, 3) > 0.40; },
    0.8, 3, function (side, z, y) {
      wallRoot(side, z, y, 0.05);
      out.set(0.9 + rand() * 0.3, -0.1 - rand() * 0.3, (rand() - 0.5) * 0.9);
      frond(root, out, 1.2 + rand() * 1.0, { step: 0.13, gravity: 1.2, droop: 0.22, leaf0: 0.30, leaf1: 0.13, wid: 0.62, pal: palDark,
        shape: PINNA, vein: 6, veinAmt: 0.7, trans: 0.9, stem: 0.010, stemCol: RACHIS, gap: 0.06 });
    });
  grp = 'broadL';
  var NBL = Math.round(3 * quality);
  for (var bl = 0; bl < NBL; bl++) {
    var lx = -2.1 - rand() * 1.1, lz = lerp(Z_PLANT - 0.8, -5.0, rand());
    root.set(lx, -H_FLOOR + floorHeight(lx, lz) - 0.02, lz);
    rosette(root, 5 + Math.floor(rand() * 3), 0.34, 0.58, [0.25, 0]);
  }
  grp = 'stemL';
  var NSL = Math.round(4 * quality);
  for (var sl = 0; sl < NSL; sl++) {
    var lsx = -1.9 - rand() * 1.2, lsz = lerp(Z_PLANT - 0.6, -6.0, rand()), lsm = 3 + Math.floor(rand() * 3);
    for (var lst = 0; lst < lsm; lst++) {
      var lpx = lsx + (rand() - 0.5) * 0.7, lpz = lsz + (rand() - 0.5) * 0.7;
      root.set(lpx, -H_FLOOR + floorHeight(lpx, lpz) - 0.02, lpz);
      out.set((rand() - 0.5) * 1.0, 1, (rand() - 0.5) * 1.0);
      frond(root, out, 0.9 + rand() * 1.6, { step: 0.15, gravity: -0.10, droop: -0.05, leaf0: 0.26, leaf1: 0.13, wid: 1.2, pal: palDark,
        shape: STEM, vein: 4.5, veinAmt: 0.6, trans: 0.8, stem: 0.010, stemCol: GREEN_STEM, gap: 0.05 });
    }
  }

  // 7. vallisneria: tall ribbon grass rising from the sand along the walls and at the back, never in front of the school
  grp = 'ribbon';
  var NVR = Math.round(26 * quality);
  var CX = [-2.5, -2.1, 2.1, 2.6, -2.7, 2.3, -1.7, 1.8], CZ = [-4.5, -9.5, -7.5, -12.5, -15.5, -3.2, -19.0, -21.0];
  for (var vI = 0; vI < NVR; vI++) {
    var cl = Math.floor(rand() * CX.length);
    var vx = CX[cl] + (rand() - 0.5) * 0.5, vz = CZ[cl] + (rand() - 0.5) * 0.9;
    root.set(vx, -H_FLOOR + floorHeight(vx, vz) - 0.05, vz);
    var vl = 1.1 + rand() * 2.6;
    vl = Math.min(vl, WATER_Y - 0.45 - root.y - rand() * 0.9);   // staggered tops: all reaching the surface read as a comb
    out.set(clamp((rand() - 0.5) * 0.4 - vx * 0.04, (Math.abs(vx) - 1.6) / vl * Math.sign(vx), 9), 1, (rand() - 0.5) * 0.4);
    addRibbon(root, out, new THREE.Vector3(rand() - 0.5, 0, rand() - 0.5), vl, 0.026 + rand() * 0.02, palRib(rand), 0.55, vary(RIBBON), 4.5, -0.55, 0.7);
  }

  // 8. hairgrass on the sand: clumps gathered round the pool and along the foot of the walls, the middle of the pool stays bare
  grp = 'grass';
  var NGC = Math.round(92 * quality);
  for (var g = 0; g < NGC; g++) {
    var ga = rand() * 6.283, gr = 1.7 + Math.pow(rand(), 0.7) * 5.0;
    var gcx = Math.sin(ga) * gr * 0.9, gcz = BEAM_Z + 1.5 + Math.cos(ga) * gr * 1.5;
    if (Math.abs(gcx) > 2.5 || gcz > Z_PLANT - 0.5 || fbm(gcx * 0.9, gcz * 0.9, 55.0, 3) < 0.46) continue;
    var gm = 3 + Math.floor(rand() * 4);
    for (var gk = 0; gk < gm; gk++) {
      var gx = gcx + (rand() - 0.5) * 1.1, gz = gcz + (rand() - 0.5) * 1.1;
      if (Math.abs(gx) > 2.55 || gz > Z_PLANT - 0.3) continue;
      grassClump(gx, gz, 5 + Math.floor(rand() * 5), 0.8 + rand() * 0.5);
    }
  }

  // 9. fallen leaves: on the ledges of both walls and on the sand under the plants
  grp = 'litter';
  var NLT = Math.round(520 * quality);
  for (var lt = 0; lt < NLT; lt++) {
    var lside = rand() < 0.62 ? 1 : -1, lz2 = lerp(Z_PLANT - 0.3, -17.0, Math.pow(rand(), 0.8));
    var ly2 = lerp(-H_FLOOR + 0.3, ROCK_TOP - 0.15, Math.pow(rand(), 0.9));
    if (fbm(lz2 * 0.5, ly2 * 0.5, 19.0 + lside * 5.0, 3) < 0.45) continue;
    litterOnWall(lside, lz2, ly2);
  }
  var NLS = Math.round(180 * quality);
  for (var ls = 0; ls < NLS; ls++) {
    var sxx = (rand() < 0.5 ? -1 : 1) * (0.7 + Math.pow(rand(), 0.6) * 1.9), szz = lerp(Z_PLANT - 0.5, -16.0, rand());
    litterOnSand(sxx, szz);
  }

  geo.setAttribute('aPhase', new THREE.InstancedBufferAttribute(phases, 1));
  geo.setAttribute('aSway', new THREE.InstancedBufferAttribute(sways, 1));
  geo.setAttribute('aShape', new THREE.InstancedBufferAttribute(shape, 4));
  geo.setAttribute('aForm', new THREE.InstancedBufferAttribute(form, 4));
  geo.setAttribute('aLeafP', new THREE.InstancedBufferAttribute(leafP, 4));
  mesh.instanceColor = new THREE.InstancedBufferAttribute(cols, 3);
  mesh.count = count;
  mesh.instanceMatrix.needsUpdate = true;
  mesh.instanceColor.needsUpdate = true;
  rgeo.setAttribute('aPhase', new THREE.InstancedBufferAttribute(rphases, 1));
  rgeo.setAttribute('aSway', new THREE.InstancedBufferAttribute(rsway, 1));
  rgeo.setAttribute('aShape', new THREE.InstancedBufferAttribute(rshape, 4));
  rgeo.setAttribute('aForm', new THREE.InstancedBufferAttribute(rform, 4));
  rgeo.setAttribute('aLeafP', new THREE.InstancedBufferAttribute(rleafP, 4));
  rmesh.instanceColor = new THREE.InstancedBufferAttribute(rcols, 3);
  rmesh.count = rcount;
  rmesh.instanceMatrix.needsUpdate = true;
  rmesh.instanceColor.needsUpdate = true;
  mesh.userData.rt = { kind: 'leaf' };
  rmesh.userData.rt = { kind: 'ribbon' };
  // the leaf grid keeps vertices 1, 3, 5, 10 = base, widest left, widest right, tip for the ray tracer's kite
  var stats = { leaves: count, ribbons: rcount, leafTris: geo.index.count / 3 * count, ribbonTris: rgeo.index.count / 3 * rcount, groups: tally };
  stats.tris = stats.leafTris + stats.ribbonTris;
  return { mesh: mesh, mesh2: rmesh, count: count + rcount, uniforms: lu, stats: stats, tally: tally };
}
