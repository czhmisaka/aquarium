// ---- koi school: one instanced mesh; body wave + turn bend in the vertex shader, steering on the CPU ----
import * as THREE from 'three';
import { NL, H_FLOOR, BEAM_Z, slotHalfWidth } from './config.js';
import { clamp, fbm } from './util.js';
import { NOISE_GLSL } from './environment.js';

// swim deformation shared by the lit material and the shadow depth material
// aBeat = tail-beat phase, advanced on the CPU at the beat rate of the moment; aAmp = how hard the fish beats;
// aBend = signed turn rate: the body curls into a C around mid-body while the fish turns
var SWIM_VERT = [
  'float bodyT = clamp(0.5 - transformed.z, 0.0, 1.0);',   // 0 at the nose .. 1 at the tail tip
  'float kTail = smoothstep(0.18, 1.0, bodyT);',
  'transformed.x += sin(aBeat - bodyT * 5.4) * (0.010 + 0.092 * kTail) * aAmp;',
  'transformed.x += sin(aBeat * 1.9 - transformed.z * 9.0) * 0.011 * aData.g * aAmp;',
  'transformed.x += aBend * transformed.z * transformed.z;'
].join(NL);
var SWIM_HEAD = 'attribute float aBeat; attribute float aAmp; attribute float aBend; attribute vec4 aData;' + NL;

// aData = (ambient occlusion, fin mask, dorsoventral 0 belly..1 back, fin edge fade); aPat = koi patch mask
function withFishAttributes(g, finOf, edgeOf) {
  var pos = g.attributes.position, n = pos.count;
  var data = new Float32Array(n * 4), pat = new Float32Array(n);
  for (var i = 0; i < n; i++) {
    var x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    data[i * 4] = 1.0;
    data[i * 4 + 1] = finOf(i);
    data[i * 4 + 2] = clamp(0.5 + y / 0.27, 0, 1);
    data[i * 4 + 3] = edgeOf(i);
    pat[i] = clamp(fbm(x * 9 + 2.0, y * 9 + 5.0, z * 4.2 + 1.0, 3) * 2.4 - 0.7, 0, 1);
  }
  g.setAttribute('aData', new THREE.BufferAttribute(data, 4));
  g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(n * 2), 2));
  g.deleteAttribute('color');
  return g;
}

// procedural stand-in with the same attribute layout, used until (or if) assets/koi.glb fails to load
export function fallbackFishGeometry() {
  var body = new THREE.SphereGeometry(0.5, 18, 12);
  body.scale(0.105, 0.135, 0.62);
  var p = body.attributes.position;
  for (var i = 0; i < p.count; i++) {
    var z = p.getZ(i);
    if (z > 0.14) { var k = (z - 0.14) / 0.30; p.setX(i, p.getX(i) * (1 - k * 0.55)); p.setY(i, p.getY(i) * (1 - k * 0.45)); }
    if (z < -0.20) { var k2 = Math.min(1, (-0.20 - z) / 0.42); p.setX(i, p.getX(i) * (1 - k2 * 0.62)); p.setY(i, p.getY(i) * (1 - k2 * 0.55)); }
  }
  var pos = Array.from(p.array), idx = Array.from(body.index.array), fin = new Array(p.count).fill(0), edge = new Array(p.count).fill(0);
  function tri(v) {
    var base = pos.length / 3;
    for (var k = 0; k < v.length; k += 3) { pos.push(v[k], v[k + 1], v[k + 2]); fin.push(1); edge.push(k < 3 ? 1 : 0.5); }
    idx.push(base, base + 1, base + 2);
  }
  tri([0, 0, -0.36, 0, 0.13, -0.70, 0, 0.02, -0.54, 0, 0, -0.36, 0, -0.13, -0.70, 0, -0.02, -0.54]);
  tri([0, 0.12, -0.08, 0, 0.27, 0.02, 0, 0.14, 0.14]);
  tri([0, -0.02, 0.06, 0.10, -0.08, -0.12, 0.07, -0.04, -0.22]);
  tri([0, -0.02, 0.06, -0.07, -0.04, -0.22, -0.10, -0.08, -0.12]);
  var g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return withFishAttributes(g, function (i) { return fin[i]; }, function (i) { return edge[i]; });
}

// GLB mesh -> geometry with the raw vertex data the shader wants, normalised to length 1 with the nose at z = +0.5
export function prepareFishGeometry(src) {
  var g = src.clone();
  g.computeBoundingBox();
  var bb = g.boundingBox;
  var len = bb.max.z - bb.min.z || 1;
  var s = 1 / len, cx = (bb.max.x + bb.min.x) / 2;
  g.translate(-cx, 0, -(bb.max.z + bb.min.z) / 2);
  g.scale(s, s, s);
  var col = g.attributes.color;
  var n = g.attributes.position.count;
  var data = new Float32Array(n * 4);
  for (var i = 0; i < n; i++) {
    data[i * 4] = col ? col.getX(i) : 1;
    data[i * 4 + 1] = col ? col.getY(i) : 0;
    data[i * 4 + 2] = col ? col.getZ(i) : 0.5;
    data[i * 4 + 3] = col && col.itemSize > 3 ? col.getW(i) : 0;
  }
  g.setAttribute('aData', new THREE.BufferAttribute(data, 4));
  g.deleteAttribute('color');
  if (!g.attributes.uv) g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(n * 2), 2));
  g.computeBoundingSphere();
  return g;
}

// ---- the real fish (assets/barramundi.glb): a scanned-looking mesh with its own textures ----
// which vertices belong to the fins: seen along the fish's thickness (x) a fin is one sheet, the body two sides
function finMaskOf(g) {
  var pos = g.attributes.position, n = pos.count, idx = g.index.array;
  var bb = g.boundingBox, lz = (bb.max.z - bb.min.z) || 1, ly = (bb.max.y - bb.min.y) || 1;
  var NX = 56, NY = 40, cells = new Array(NX * NY), tri = idx.length / 3;
  function iz(z) { return clamp(Math.floor((z - bb.min.z) / lz * NX), 0, NX - 1); }
  function iy(y) { return clamp(Math.floor((y - bb.min.y) / ly * NY), 0, NY - 1); }
  for (var t = 0; t < tri; t++) {
    var a = idx[t * 3], b = idx[t * 3 + 1], c = idx[t * 3 + 2];
    var z0 = iz(Math.min(pos.getZ(a), pos.getZ(b), pos.getZ(c))), z1 = iz(Math.max(pos.getZ(a), pos.getZ(b), pos.getZ(c)));
    var y0 = iy(Math.min(pos.getY(a), pos.getY(b), pos.getY(c))), y1 = iy(Math.max(pos.getY(a), pos.getY(b), pos.getY(c)));
    for (var yy = y0; yy <= y1; yy++) for (var zz = z0; zz <= z1; zz++) (cells[yy * NX + zz] || (cells[yy * NX + zz] = [])).push(t);
  }
  var out = new Float32Array(n);
  for (var i = 0; i < n; i++) {
    var y = pos.getY(i), z = pos.getZ(i), list = cells[iy(y) * NX + iz(z)], hits = [];
    if (!list) continue;
    for (var k = 0; k < list.length; k++) {
      var q = list[k], A = idx[q * 3], B = idx[q * 3 + 1], C = idx[q * 3 + 2];
      var az = pos.getZ(A), ay = pos.getY(A), bz = pos.getZ(B), by = pos.getY(B), cz = pos.getZ(C), cy = pos.getY(C);
      var d = (bz - az) * (cy - ay) - (by - ay) * (cz - az);
      if (Math.abs(d) < 1e-12) continue;
      var dz = z - az, dy = y - ay;
      var u = (dz * (cy - ay) - dy * (cz - az)) / d;
      var v = ((bz - az) * dy - (by - ay) * dz) / d;
      if (u < -1e-4 || v < -1e-4 || u + v > 1.0001) continue;
      hits.push(pos.getX(A) + u * (pos.getX(B) - pos.getX(A)) + v * (pos.getX(C) - pos.getX(A)));
    }
    hits.sort(function (p, q2) { return p - q2; });
    var layers = 0, last = -1e9;
    for (var h = 0; h < hits.length; h++) if (hits[h] - last > 0.012) { layers++; last = hits[h]; }
    out[i] = layers === 2 ? 0 : 1;
  }
  return out;
}

// ---- the frame of a scanned fish ----
// The five GLB scans do not share one orientation or one unit scale: barramundi lies
// along Z in metres, the other four along Y in centimetres. Everything downstream
// (the school swims nose first, the fin mask counts layers across the thickness, the
// shaders bend the tail along z) assumes one canonical frame, so the frame is read
// off the mesh itself instead of being assumed.
function detectFishAxes(g) {
  g.computeBoundingBox();
  var bb = g.boundingBox;
  var ext = [bb.max.x - bb.min.x, bb.max.y - bb.min.y, bb.max.z - bb.min.z];
  // a fish is long, tall and slim: the longest axis is the length, the slimmest is the
  // thickness, and the one in between is the height
  var aL = 0, aT = 0;
  for (var i = 1; i < 3; i++) {
    if (ext[i] > ext[aL]) aL = i;
    if (ext[i] < ext[aT]) aT = i;
  }
  return { aL: aL, aH: 3 - aL - aT, aT: aT };
}

// a proper rotation, never a mirror: length -> +Z, height -> +Y, thickness -> +/-X
function fishFrameMatrix(ax) {
  var e = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  e[ax.aL].z = 1; e[ax.aH].y = 1; e[ax.aT].x = 1;
  var M = new THREE.Matrix4().makeBasis(e[0], e[1], e[2]);
  if (M.determinant() < 0) { e[ax.aT].x = -1; M.makeBasis(e[0], e[1], e[2]); }
  return M;
}


// weld a mesh by position: shared corners are merged and their normals averaged
function weldByPosition(g, tol) {
  var pos = g.attributes.position, nrm = g.attributes.normal, uv = g.attributes.uv;
  if (!pos || !g.index) return g;
  g.computeBoundingBox();
  var bb = g.boundingBox;
  var span = Math.max(bb.max.x - bb.min.x, bb.max.y - bb.min.y, bb.max.z - bb.min.z) || 1;
  // the scans are in centimetres and their corners are a few millimetres apart, so a
  // tolerance of a thousandth of the body (not a millionth) is what actually merges them
  var t = tol || span * 1e-4;
  var map = new Map(), remap = new Int32Array(pos.count), nOut = 0;
  var pOut = [], nOut2 = [], uOut = [];
  for (var i = 0; i < pos.count; i++) {
    // the key carries the UV as well: two corners that share a position but sit on
    // opposite sides of a UV seam must stay apart, or the texture smears across the seam
    var k = Math.round(pos.getX(i) / t) + ',' + Math.round(pos.getY(i) / t) + ',' + Math.round(pos.getZ(i) / t) + ',' +
      (uv ? Math.round(uv.getX(i) * 4096) + ',' + Math.round(uv.getY(i) * 4096) : '');
    var hit = map.get(k);
    if (hit === undefined) {
      map.set(k, nOut);
      remap[i] = nOut;
      pOut.push(pos.getX(i), pos.getY(i), pos.getZ(i));
      nOut2.push(nrm ? nrm.getX(i) : 0, nrm ? nrm.getY(i) : 1, nrm ? nrm.getZ(i) : 0);
      uOut.push(uv ? uv.getX(i) : 0, uv ? uv.getY(i) : 0);
      nOut++;
    } else {
      remap[i] = hit;
      if (nrm) {
        nOut2[hit * 3] += nrm.getX(i); nOut2[hit * 3 + 1] += nrm.getY(i); nOut2[hit * 3 + 2] += nrm.getZ(i);
      }
    }
  }
  if (nOut === pos.count) return g;   // already welded
  // average the merged normals
  for (var v = 0; v < nOut; v++) {
    var l = Math.sqrt(nOut2[v * 3] * nOut2[v * 3] + nOut2[v * 3 + 1] * nOut2[v * 3 + 1] + nOut2[v * 3 + 2] * nOut2[v * 3 + 2]);
    if (l > 1e-8) { nOut2[v * 3] /= l; nOut2[v * 3 + 1] /= l; nOut2[v * 3 + 2] /= l; }
    else { nOut2[v * 3] = 0; nOut2[v * 3 + 1] = 1; nOut2[v * 3 + 2] = 0; }
  }
  var ng = new THREE.BufferGeometry();
  ng.setAttribute('position', new THREE.Float32BufferAttribute(pOut, 3));
  ng.setAttribute('normal', new THREE.Float32BufferAttribute(nOut2, 3));
  if (uv) ng.setAttribute('uv', new THREE.Float32BufferAttribute(uOut, 2));
  var old = g.index.array, ix = new Uint32Array(old.length);
  for (var t2 = 0; t2 < old.length; t2++) ix[t2] = remap[old[t2]];
  ng.setIndex(new THREE.BufferAttribute(ix, 1));
  // keep every other attribute the caller may have put on the geometry
  for (var key in g.attributes) {
    if (key === 'position' || key === 'normal' || key === 'uv') continue;
    ng.setAttribute(key, g.attributes[key]);
  }
  return ng;
}
// the node transform is baked in by the caller; here the mesh is turned into the
// canonical frame (nose at z = +0.5, back at +Y, length 1) and centred on its body
export function prepareRealFishGeometry(src) {
  var g = src.clone();
  g.applyMatrix4(fishFrameMatrix(detectFishAxes(g)));
  g.computeBoundingBox();
  var bb = g.boundingBox;
  var len = bb.max.z - bb.min.z || 1, s = 1 / len;
  g.translate(-(bb.max.x + bb.min.x) / 2, -(bb.max.y + bb.min.y) / 2, -(bb.max.z + bb.min.z) / 2);
  g.scale(s, s, s);
  g.computeBoundingBox();
  // four of the five scans ship UNNORMALISED normals (a clownfish vertex carries
  // [345.9, 148.0, -0.98]): the exporter scaled the mesh but not its normals, so
  // every face ends up lit as if it pointed the same way. Put them back on the
  // unit sphere before the weld averages them.
  var nrm0 = g.attributes.normal;
  if (nrm0) {
    var na = nrm0.array;
    for (var q = 0; q < na.length; q += 3) {
      var l = Math.sqrt(na[q] * na[q] + na[q + 1] * na[q + 1] + na[q + 2] * na[q + 2]);
      if (l > 1e-8 && l !== 1) { na[q] /= l; na[q + 1] /= l; na[q + 2] /= l; }
      else if (l <= 1e-8) { na[q] = 0; na[q + 1] = 1; na[q + 2] = 0; }
    }
    nrm0.needsUpdate = true;
  }
  // ---- weld the scan ----
  // four of the five GLBs come out of their exporter UNWELDED: every triangle owns
  // its own three vertices (a vertex is used by exactly one triangle), so the normals
  // can never be averaged and every face shades as its own flat plate - the fish
  // renders as a pile of shards instead of a body. Weld by position and average the
  // normals: the surface becomes continuous and the fish reads as solid.
  g = weldByPosition(g);
  g.computeBoundingBox();
  var pos = g.attributes.position, n = pos.count, h = (g.boundingBox.max.y - g.boundingBox.min.y) || 1;
  // assets rebuilt by tools/rebuild_fish.py carry the exact fin mask (fins are separate mesh
  // components there); anything else falls back to counting layers across the thickness
  var fin = g.attributes._fin ? g.attributes._fin.array : finMaskOf(g);
  // every asset in assets/ is authored nose at +Z and back at +Y, so no flip is needed
  var data = new Float32Array(n * 4), finCount = 0;
  for (var i = 0; i < n; i++) {
    data[i * 4] = 1.0;
    data[i * 4 + 1] = fin[i];
    data[i * 4 + 2] = clamp(0.5 + pos.getY(i) / h, 0, 1);
    data[i * 4 + 3] = 0;
    finCount += fin[i];
  }
  g.setAttribute('aData', new THREE.BufferAttribute(data, 4));
  g.deleteAttribute('color');
  g.computeBoundingSphere();
  g.userData.finShare = finCount / n;
  return g;
}

function wrapPi(a) { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; }
// cheap repeatable 0..1 from two numbers (turn timing, lane changes); no Math.random, so a run is reproducible
function hash2(a, b) { var s = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453; return s - Math.floor(s); }

export function FishSchool(rand, opts) {
  opts = opts || {};
  var COUNT = opts.count || 30;
  var uniforms = { uTime: { value: 0 } };
  var causU = (opts.uniforms && opts.uniforms.uCaus) || { value: 1.0 };
  var sharedU = opts.uniforms || {};
  var MID_Z = BEAM_Z + 1.5, MID_Y = -H_FLOOR + 3.0;
  var Y_LO = -H_FLOOR + 0.9, Y_HI = MID_Y + 2.3;          // depth band the school keeps to
  var X_HARD = 2.4, Z_LO = MID_Z - 4.8, Z_HI = MID_Z + 3.4, Y_HARD_LO = -H_FLOOR + 0.75, Y_HARD_HI = MID_Y + 3.0;

  var texU = { uDetail: { value: null }, uPatch: { value: null } };
  var mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.42, metalness: 0.0, side: THREE.DoubleSide });
  mat.userData.hasTex = false;
  var KOI_HEAD = 'attribute vec3 aColA; attribute vec3 aColB; attribute float aSeed; attribute vec3 aPatW; varying vec4 vData; varying vec3 vColA; varying vec3 vColB; varying float vSeed; varying vec3 vPatW; varying vec3 vWPos;' + NL;
  var KOI_FRAG_HEAD = 'uniform sampler2D uDetail; uniform sampler2D uPatch; uniform float uTime; uniform float uCaus; varying vec4 vData; varying vec3 vColA; varying vec3 vColB; varying float vSeed; varying vec3 vPatW; varying vec3 vWPos;' + NL + NOISE_GLSL + NL;
  var KOI_FLAT = [
    'vec3 koi = vColA;',
    'koi *= mix(1.12, 0.90, max(vData.b, 0.0));',
    'koi = mix(koi, koi * 1.22 + 0.05, vData.g * (0.30 + 0.70 * vData.a));',
    'float kSatK = dot(koi, vec3(0.2126, 0.7152, 0.0722));',
    'koi = max(mix(vec3(kSatK), koi, 1.25), vec3(0.0));',
    'diffuseColor.rgb = koi * mix(0.05, 1.0, vData.r);',
    'float kScale = 1.0;'
  ];
  var KOI_TEX = [
    'vec3 koiDet = texture2D(uDetail, vBumpMapUv).rgb;',
    'vec3 koiPat = texture2D(uPatch, vBumpMapUv + vec2(0.0, vSeed)).rgb;',
    'float koiEye = step(vData.b, -0.5);',
    'float koiPatch = smoothstep(0.47, 0.53, dot(koiPat, vPatW) + 0.24 * (vData.b - 0.5)) * (1.0 - vData.g);',
    'vec3 koi = mix(vColA, vColB, koiPatch);',
    'koi *= mix(1.12, 0.90, max(vData.b, 0.0));',
    'koi *= mix(1.0, koiDet.g, 0.9);',
    'koi = mix(koi, koi * 1.22 + 0.05, vData.g * (0.30 + 0.70 * vData.a));',
    'koi = mix(koi, mix(vec3(0.012, 0.012, 0.016), vec3(1.0, 0.72, 0.22), koiDet.b), koiEye);',
    'float kSatK = dot(koi, vec3(0.2126, 0.7152, 0.0722));',
    'koi = max(mix(vec3(kSatK), koi, 1.25), vec3(0.0));',
    'diffuseColor.rgb = koi * mix(0.05, 1.0, vData.r);',
    'float kScale = 0.60 + 0.60 * koiDet.r;   // each scale catches the light on its own'
  ];
  // reflected light: the shaft overhead, the lit sand below, the mossy walls; a glint off the key light on the upper flank
  var KOI_REFL = [
    'vec3 kN = inverseTransformDirection(normal, viewMatrix);',
    'vec3 kV = normalize(cameraPosition - vWPos);',
    'vec3 kR = reflect(-kV, kN);',
    'float kShf = 1.0 - smoothstep(1.6, 3.4, length(vec2(vWPos.x, (vWPos.z - ' + MID_Z.toFixed(2) + ') * 0.75)));   // inside the shaft',
    'float kF = 0.05 + 0.95 * pow(1.0 - clamp(dot(kN, kV), 0.0, 1.0), 5.0);',
    'vec3 kEnv = vec3(1.30, 1.36, 0.98) * pow(clamp(kR.y, 0.0, 1.0), 5.0) * (0.15 + 1.5 * kShf)',   // a narrow band of the shaft on the back
    '          + vec3(0.75, 0.55, 0.28) * pow(clamp(-kR.y, 0.0, 1.0), 2.0) * (0.10 + 0.45 * kShf)',   // lit sand on the belly
    '          + vec3(0.030, 0.085, 0.040) * (1.0 - abs(kR.y));',
    'float kGlint = pow(clamp(dot(kR, normalize(vec3(0.0, 0.99, -0.15))), 0.0, 1.0), 60.0) * kShf;',
    'float kCz = min(kCaustic(vWPos) * kShf * uCaus, 1.0);',
    'totalEmissiveRadiance += ((min(kEnv * kF, vec3(0.6)) + vec3(1.25, 1.25, 1.0) * kGlint * 0.38) * mix(1.0, 0.4, vData.g)',
    '  + koi * vec3(0.95, 1.0, 0.72) * kCz * 0.16 * (0.25 + 0.75 * max(kN.y, 0.0))) * kScale;',
  ].join(NL);
  mat.onBeforeCompile = function (sh) {
    sh.uniforms.uTime = uniforms.uTime;
    sh.uniforms.uCaus = causU;
    sh.uniforms.uCausTex = sharedU.uCausTex;
    sh.uniforms.uLPos = sharedU.uLPos;
    sh.uniforms.uLDir = sharedU.uLDir;
    sh.uniforms.uDetail = texU.uDetail;
    sh.uniforms.uPatch = texU.uPatch;
    sh.vertexShader = SWIM_HEAD + KOI_HEAD +
      sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>' + NL + SWIM_VERT + NL + 'vData = aData; vColA = aColA; vColB = aColB; vSeed = aSeed; vPatW = aPatW; vWPos = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;');
    sh.fragmentShader = KOI_FRAG_HEAD + sh.fragmentShader
      .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>' + NL + 'if (!(dot(normal, normal) > 0.25)) normal = nonPerturbedNormal;   // an extrapolated edge pixel can make the bump normal degenerate')
      .replace('#include <color_fragment>', '#include <color_fragment>' + NL + (mat.userData.hasTex ? KOI_TEX : KOI_FLAT).join(NL))
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>' + NL + 'totalEmissiveRadiance += koi * mix(0.07, 0.26, vData.g) * (1.0 - step(vData.b, -0.5));' + NL + KOI_REFL)
      .replace('#include <lights_fragment_end>', '#include <lights_fragment_end>' + NL + 'reflectedLight.directSpecular = reflectedLight.directSpecular / (1.0 + reflectedLight.directSpecular * 1.8);' + NL + 'vec3 kCap = diffuseColor.rgb * 1.9 + 0.05; reflectedLight.directDiffuse = kCap * (1.0 - exp(-reflectedLight.directDiffuse / kCap));   // soft caps: no white-hot fish next to a point light');
    mat.userData.shader = sh;
  };
  mat.customProgramCacheKey = function () { return mat.userData.hasTex ? 'koi-tex' : 'koi-flat'; };
  var depthMat = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide });
  depthMat.onBeforeCompile = function (sh) {
    sh.vertexShader = SWIM_HEAD + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>' + NL + SWIM_VERT);
  };

  var colA = new Float32Array(COUNT * 3), colB = new Float32Array(COUNT * 3);
  var scales = new Float32Array(COUNT);
  var SPECIES_ID = new Int32Array(COUNT).fill(0);   // which mesh each instance uses; setReal() splits the school across them
  // the real fish is 1 long, 0.45 tall and 0.14 wide once scaled to unit length: half length A, half height B, half width C
  var A = new Float32Array(COUNT), B = new Float32Array(COUNT), C = new Float32Array(COUNT);
  for (var i = 0; i < COUNT; i++) {
    // reference palette: saturated orange / gold / red-orange, some with pale patches
    var t = rand(), a, b;
    if (t < 0.45) a = [1.00, 0.26, 0.02];
    else if (t < 0.80) a = [1.00, 0.44, 0.05];
    else a = [0.90, 0.22, 0.03];
    var u = rand();
    if (u < 0.55) b = a;
    else if (u < 0.85) b = [1.00, 0.70, 0.34];
    else b = [0.72, 0.10, 0.02];
    colA[i * 3] = a[0]; colA[i * 3 + 1] = a[1]; colA[i * 3 + 2] = a[2];
    colB[i * 3] = b[0]; colB[i * 3 + 1] = b[1]; colB[i * 3 + 2] = b[2];
    scales[i] = (opts.scaleBase || 1.25) + rand() * (opts.scaleVar || 0.65);
    var pr = opts.proportions || [];
    var pp = pr[SPECIES_ID[i]] || [0.46, 0.215, 0.085];   // half length / height / width of the unit-length mesh
    A[i] = pp[0] * scales[i]; B[i] = pp[1] * scales[i]; C[i] = pp[2] * scales[i];
  }
  var seeds = new Float32Array(COUNT), patW = new Float32Array(COUNT * 3);
  for (var i = 0; i < COUNT; i++) {
    seeds[i] = rand();
    var pw = [rand() * 0.3, rand() * 0.3, rand() * 0.3];
    pw[Math.floor(rand() * 3)] = 0.8 + rand() * 0.2;
    var psum = pw[0] + pw[1] + pw[2];
    patW[i * 3] = pw[0] / psum; patW[i * 3 + 1] = pw[1] / psum; patW[i * 3 + 2] = pw[2] / psum;
  }
  // per-frame state: tail-beat phase, beat amplitude, turn bend
  var beat = new Float32Array(COUNT), amp = new Float32Array(COUNT), bend = new Float32Array(COUNT);
  for (var i = 0; i < COUNT; i++) { beat[i] = rand() * 6.283; amp[i] = 1; }
  var tint = new Float32Array(COUNT * 3);
  for (var i = 0; i < COUNT; i++) {
    // the same species does not come off a production line: a little lighter or darker, a little warmer or greener
    var tv = 0.80 + rand() * 0.30, tw = rand(), tg = rand();
    tint[i * 3] = tv * (0.94 + 0.10 * tw); tint[i * 3 + 1] = tv * (0.96 + 0.06 * tg); tint[i * 3 + 2] = tv * (1.04 - 0.12 * tw);
  }
  var inst = {
    aTint: new THREE.InstancedBufferAttribute(tint, 3),
    aColA: new THREE.InstancedBufferAttribute(colA, 3),
    aColB: new THREE.InstancedBufferAttribute(colB, 3),
    aSeed: new THREE.InstancedBufferAttribute(seeds, 1),
    aPatW: new THREE.InstancedBufferAttribute(patW, 3),
    aBeat: new THREE.InstancedBufferAttribute(beat, 1),
    aAmp: new THREE.InstancedBufferAttribute(amp, 1),
    aBend: new THREE.InstancedBufferAttribute(bend, 1)
  };
  inst.aBeat.setUsage(THREE.DynamicDrawUsage);
  inst.aAmp.setUsage(THREE.DynamicDrawUsage);
  inst.aBend.setUsage(THREE.DynamicDrawUsage);
  function attach(g) {
    for (var k in inst) g.setAttribute(k, inst[k]);
    return g;
  }

  // ---- the real fish material: the model's own colour / normal / roughness maps, plus what the water does to it ----
  var realMat = null, realDepth = null;
  function buildRealMaterial(maps) {
    // Two kinds of asset land here.  The rebuilt ones (tools/rebuild_fish.py) carry no ORM maps
    // and bake their fin translucency into the map's alpha, so they blend and must not be
    // metallic (without a metalnessMap, metalness 1 turns the fish into chrome).  The
    // photo-textured barramundi keeps its ORM maps and its alpha cut-out.
    var blend = !!maps.blend;
    var rm = new THREE.MeshStandardMaterial({ map: maps.map, normalMap: maps.normalMap || null, roughnessMap: maps.roughnessMap || null,
      metalnessMap: maps.metalnessMap || null, aoMap: maps.aoMap || null,
      roughness: maps.roughnessMap ? 1.0 : 0.46, metalness: maps.metalnessMap ? 1.0 : 0.0,
      alphaTest: blend ? 0.02 : 0.5, transparent: blend, side: THREE.DoubleSide });
    rm.normalScale.set(1.0, 1.0);
    var R_HEAD = 'attribute vec3 aTint; attribute float aSeed; varying vec3 vTint; varying float vSeed; varying vec4 vData; varying vec3 vWPos;' + NL;
    var R_FRAG_HEAD = 'uniform float uTime; uniform float uCaus; varying vec3 vTint; varying float vSeed; varying vec4 vData; varying vec3 vWPos;' + NL + NOISE_GLSL + NL;
    var R_COLOR = [
      'diffuseColor.rgb *= vTint;',
      'float kSatL = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));',
      'diffuseColor.rgb = max(mix(vec3(kSatL), diffuseColor.rgb, 1.28), vec3(0.0));',
      // the reference's goldfish come in several colour ways (orange, red-white, pale gold).  Our
      // school shares one baked texture, so a third of the fish go pale gold here instead.
      'float kPale = smoothstep(0.64, 0.88, vSeed);',
      'diffuseColor.rgb = mix(diffuseColor.rgb, vec3(kSatL * 0.55 + 0.36, kSatL * 0.50 + 0.29, kSatL * 0.34 + 0.13), kPale * 0.45);',
      'diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * 1.10 + 0.012, vData.g);'   // fins are thin and let the light through
    ].join(NL);
    var R_LIGHT = [
      'vec3 kN = inverseTransformDirection(normal, viewMatrix);',
      'vec3 kV = normalize(cameraPosition - vWPos);',
      'vec3 kR = reflect(-kV, kN);',
      'float kShf = 1.0 - smoothstep(2.2, 8.5, length(vec2(vWPos.x, (vWPos.z - ' + MID_Z.toFixed(2) + ') * 0.75)));',
      'float kF = 0.04 + 0.96 * pow(1.0 - clamp(dot(kN, kV), 0.0, 1.0), 5.0);',
      'vec3 kEnv = vec3(1.05, 1.18, 1.05) * pow(clamp(kR.y, 0.0, 1.0), 4.0) * (0.22 + 1.3 * kShf)',   // the bright surface overhead
      '          + vec3(0.70, 0.58, 0.34) * pow(clamp(-kR.y, 0.0, 1.0), 2.0) * (0.12 + 0.45 * kShf)',   // the lit sand below
      '          + vec3(0.020, 0.060, 0.060) * (1.0 - abs(kR.y));',
      'float kGlint = pow(clamp(dot(kR, -uLDir), 0.0, 1.0), 50.0) * kShf;',
      'float kCz = min(kCaustic(vWPos) * kShf * uCaus, 1.0);',
      // a fish in open water is lit from all around and always carries a rim of it: without the
      // floor the school sinks into the canyon and reads as silhouettes
      'float kRim = pow(1.0 - clamp(dot(kN, kV), 0.0, 1.0), 2.6);',
      'totalEmissiveRadiance += diffuseColor.rgb * (0.30 + 0.55 * kRim);',
      'reflectedLight.directSpecular += min(kEnv * kF, vec3(0.5)) + vec3(1.2, 1.2, 1.05) * kGlint * 0.30;',
      'reflectedLight.directDiffuse += diffuseColor.rgb * vec3(0.95, 1.0, 0.72) * kCz * 0.50 * (0.25 + 0.75 * max(kN.y, 0.0));',
      'vec3 kCap = diffuseColor.rgb * 1.7 + 0.05; reflectedLight.directDiffuse = kCap * (1.0 - exp(-reflectedLight.directDiffuse / kCap));',
      'reflectedLight.directSpecular = reflectedLight.directSpecular / (1.0 + reflectedLight.directSpecular * 1.8);'
    ].join(NL);
    rm.onBeforeCompile = function (sh) {
      sh.uniforms.uTime = uniforms.uTime;
      sh.uniforms.uCaus = causU;
      sh.uniforms.uCausTex = sharedU.uCausTex;
      sh.uniforms.uLPos = sharedU.uLPos;
      sh.uniforms.uLDir = sharedU.uLDir;
      sh.vertexShader = SWIM_HEAD + R_HEAD +
        sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>' + NL + SWIM_VERT + NL + 'vData = aData; vTint = aTint; vSeed = aSeed; vWPos = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;');
      sh.fragmentShader = R_FRAG_HEAD + sh.fragmentShader
        .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>' + NL + 'if (!(dot(normal, normal) > 0.25)) normal = nonPerturbedNormal;   // an extrapolated edge pixel can make the tangent frame degenerate')
        .replace('#include <color_fragment>', '#include <color_fragment>' + NL + R_COLOR)
        .replace('#include <lights_fragment_end>', '#include <lights_fragment_end>' + NL + R_LIGHT);
      rm.userData.shader = sh;
    };
    rm.customProgramCacheKey = function () { return 'fish-real'; };
    var rd = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide, map: maps.map, alphaTest: 0.5 });
    rd.onBeforeCompile = function (sh) {
      sh.vertexShader = SWIM_HEAD + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>' + NL + SWIM_VERT);
    };
    return [rm, rd];
  }

  var mesh = new THREE.InstancedMesh(attach(opts.geometry || fallbackFishGeometry()), mat, COUNT);
  mesh.customDepthMaterial = depthMat;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;

  // ---- steering state: each fish swims along its own heading, turns at a limited rate, beats its tail as fast as it swims ----
  // DIR = which way it is crossing the shaft (+1 / -1); LANE and YT = the depth lane and level it drifts back to
  var P = [], H = [];
  var S = new Float32Array(COUNT), W = new Float32Array(COUNT), YAW = new Float32Array(COUNT), PITCH = new Float32Array(COUNT);
  var BANK = new Float32Array(COUNT), YERR = new Float32Array(COUNT), CRUISE = new Float32Array(COUNT), EFF = new Float32Array(COUNT);
  var DIR = new Float32Array(COUNT), LANE = new Float32Array(COUNT), YT = new Float32Array(COUNT), NEXT = new Float32Array(COUNT), TURNZ = new Float32Array(COUNT), FLIPT = new Float32Array(COUNT).fill(-10);
  var push = new Float32Array(COUNT * 3);
  // ---- a mind of its own: every fish is born with a temperament and changes its mind as it goes ----
  // MOOD: 0 cruise, 1 slow glide, 2 rest (hover, almost still), 3 dart
  var MOOD_CRUISE = 0, MOOD_SLOW = 1, MOOD_REST = 2, MOOD_DART = 3;
  var MOOD = new Uint8Array(COUNT), MOOD_END = new Float32Array(COUNT), MOOD_N = new Int32Array(COUNT);
  var LAZY = new Float32Array(COUNT), SPURT = new Float32Array(COUNT), BOLD = new Float32Array(COUNT), SOCIAL = new Float32Array(COUNT), WANDER = new Float32Array(COUNT);
  var RHY = new Float32Array(COUNT), RPH = new Float32Array(COUNT);   // its own burst-and-glide rhythm: rate and phase
  var SP_MIX = opts.speciesMix || [1, 1, 1, 1, 1];   // weights: how many of each species end up in the school
  function rollSpecies() {
    var wsum = 0; for (var q0 = 0; q0 < SP_MIX.length; q0++) wsum += SP_MIX[q0];
    if (!(wsum > 0)) return 0;   // all-zero weights: everyone stays species 0
    var pick = rand() * wsum, acc = 0;
    for (var q1 = 0; q1 < SP_MIX.length; q1++) { acc += SP_MIX[q1]; if (pick < acc) return q1; }
    return SP_MIX.length - 1;
  }
  for (var k0 = 0; k0 < COUNT; k0++) SPECIES_ID[k0] = rollSpecies();
  for (var k = 0; k < COUNT; k++) {
    var ang = rand() * Math.PI * 2, r = rand() * 1.4;
    P.push(new THREE.Vector3(Math.sin(ang) * r * 1.2, MID_Y - 1.8 + rand() * 3.6, MID_Z + Math.cos(ang) * r * 1.1));
    YAW[k] = (rand() < 0.5 ? 1 : -1) * (Math.PI / 2 + (rand() - 0.5) * 0.5);
    H.push(new THREE.Vector3(Math.sin(YAW[k]), 0, Math.cos(YAW[k])));
    DIR[k] = YAW[k] > 0 ? 1 : -1;
    S[k] = 0.3;
    var spd = (opts.speeds || [])[SPECIES_ID[k]] || 0.32;
    CRUISE[k] = spd * (0.75 + rand() * 0.5);   // body lengths per second at a stroll: real fish idle at a fraction of a length a second
    LANE[k] = clamp((P[k].z - MID_Z) / 2.6, -1, 1);
    YT[k] = clamp(P[k].y, Y_LO, Y_HI);
    NEXT[k] = 8 + rand() * 30;
    TURNZ[k] = -0.55;
    LAZY[k] = rand(); SPURT[k] = rand(); BOLD[k] = rand(); SOCIAL[k] = 0.25 + rand() * 1.15; WANDER[k] = rand();
    RHY[k] = 0.30 + rand() * 0.45; RPH[k] = rand() * 6.283;
    MOOD[k] = MOOD_CRUISE; MOOD_END[k] = 1 + rand() * 12; MOOD_N[k] = 0;
  }

  var dummy = new THREE.Object3D();
  var des = new THREE.Vector3(), nA = new THREE.Vector3(), nB = new THREE.Vector3(), nC = new THREE.Vector3();
  var sepV = new THREE.Vector3(), sepD = new THREE.Vector3();
  var attractor = new THREE.Vector3(0, MID_Y, MID_Z);
  var attractorW = 0;
  var food = [];
  var group = new THREE.Group();
  group.add(mesh);
  

  function wallLimit(y) { return Math.max(0.8, slotHalfWidth(y) - 1.0); }   // the V closes toward the sand: a 1.25 margin left them a tube
  // how far the body of fish i reaches from its centre along a unit direction (an ellipsoid: long, tall, thin)
  function ellR(i, ux, uy, uz) {
    var hh = H[i], f = ux * hh.x + uy * hh.y + uz * hh.z;
    var qx = -hh.z, qz = hh.x, ql = Math.sqrt(qx * qx + qz * qz) || 1;
    var sd = (ux * qx + uz * qz) / ql;
    return 1 / Math.sqrt((f * f) / (A[i] * A[i]) + (uy * uy) / (B[i] * B[i]) + (sd * sd) / (C[i] * C[i]));
  }
  function maxOverlap() {
    var worst = 0, pairs = 0;
    for (var i = 0; i < COUNT; i++) for (var j = i + 1; j < COUNT; j++) {
      var d = sepD.subVectors(P[j], P[i]), l = d.length();
      if (l < 0.0001) { pairs++; worst = Math.max(worst, A[i] + A[j]); continue; }
      var ov = ellR(i, d.x / l, d.y / l, d.z / l) + ellR(j, -d.x / l, -d.y / l, -d.z / l) - l;
      if (ov > 0.02) pairs++;
      if (ov > worst) worst = ov;
    }
    return { max: worst, pairs: pairs };
  }
  // turn around: cross the other way, mostly arcing through the far side so the school stays side-on to the lens;
  // pick a new lane and level on the way
  function flip(i, t) {
    DIR[i] = -DIR[i];
    FLIPT[i] = t;
    var h1 = hash2(i + 1, t), h2 = hash2(i * 3.7, t * 1.3), h3 = hash2(i * 7.1, t * 0.7);
    NEXT[i] = t + 14 + 30 * h1;
    TURNZ[i] = h2 < 0.75 ? -0.55 : 0.45;
    LANE[i] = clamp(LANE[i] + (h3 - 0.5) * 0.9, -1, 1);
    YT[i] = clamp(YT[i] + (h1 - 0.5) * 1.4, Y_LO, Y_HI);
  }

  // ---- what this fish feels like doing now, and for how long ----
  // the dice are hash2(i, n): repeatable per fish and per mood change, never Math.random
  function pickMood(i, t) {
    var n = ++MOOD_N[i];
    var h1 = hash2(i * 1.37 + n * 5.11, 3.7), h2 = hash2(i * 2.93 + n * 1.73, 9.1), h3 = hash2(i * 4.19 + n * 2.71, 5.3);
    var lazy = LAZY[i], spurt = SPURT[i];
    var wRest = 0.06 + 0.42 * lazy, wSlow = 0.22 + 0.18 * lazy, wDart = 0.11 + 0.40 * spurt, wCruise = 0.55;
    if (MOOD[i] === MOOD_DART) { wDart = 0; wSlow += 0.35; wRest *= 0.4; }   // after a bolt it catches its breath
    else if (MOOD[i] === MOOD_REST) { wRest *= 0.35; wCruise += 0.25; }       // it has rested long enough
    var pick = h1 * (wRest + wSlow + wDart + wCruise), m = MOOD_CRUISE;
    if (pick < wRest) m = MOOD_REST; else if (pick < wRest + wSlow) m = MOOD_SLOW; else if (pick < wRest + wSlow + wDart) m = MOOD_DART;
    MOOD[i] = m;
    MOOD_END[i] = t + (m === MOOD_REST ? 4 + 11 * h2 : m === MOOD_SLOW ? 3 + 8 * h2 : m === MOOD_DART ? 0.6 + 1.1 * h2 : 6 + 15 * h2);
    if (m === MOOD_DART) {
      // a dart goes somewhere: a new lane and level, and now and then straight back the other way
      LANE[i] = clamp(LANE[i] + (h3 - 0.5) * 1.1, -1, 1);
      YT[i] = clamp(YT[i] + (hash2(i * 7.7 + n, 2.2) - 0.5) * 1.2, Y_LO, Y_HI);
      if (h3 < 0.28) flip(i, t);
      // panic spreads: the fish beside it may bolt too, each according to its own nerves
      for (var j = 0; j < COUNT; j++) {
        if (j === i || MOOD[j] === MOOD_DART) continue;
        if (sepD.subVectors(P[j], P[i]).lengthSq() > 2.6) continue;
        if (hash2(j * 3.3 + n, i * 1.9 + 0.7) < 0.25 + 0.55 * SPURT[j]) { MOOD[j] = MOOD_DART; MOOD_END[j] = t + 0.05 + 0.35 * hash2(j * 5.1, n); MOOD_N[j]++; }
      }
    } else if (m === MOOD_CRUISE && WANDER[i] > 0.55 && h3 < WANDER[i] - 0.3) {
      // the restless ones drift off to another lane or level on their own
      LANE[i] = clamp(LANE[i] + (h2 - 0.5) * 1.0, -1, 1);
      YT[i] = clamp(YT[i] + (hash2(i * 9.1 + n, 6.4) - 0.5) * 1.3, Y_LO, Y_HI);
    }
  }

  var api = {
    group: group, mesh: mesh, attractor: attractor,
    shared: inst,   // the per-fish attributes as the whole school sees them (indexed by fish, not by species slot)
    setGeometry: function (g) { mesh.geometry = attach(g); },
    setTextures: function (detail, patch) {
      texU.uDetail.value = detail; texU.uPatch.value = patch;
      mat.bumpMap = detail; mat.bumpScale = 1.2;
      mat.userData.hasTex = !!(detail && patch);
      mat.needsUpdate = true;
    },
    setProportions: function (pr) {
      for (var i = 0; i < COUNT; i++) {
        var pp = pr[SPECIES_ID[i]] || [0.46, 0.215, 0.085];
        A[i] = pp[0] * scales[i]; B[i] = pp[1] * scales[i]; C[i] = pp[2] * scales[i];
      }
    },
    // the real fish: one entry per species [{geometry, maps}]; the school is split across them
    setReal: function (list) {
      // tall fish (angelfish, tangs) own the mid-water; the small clownfish keep to the rockwork
      for (var i0 = 0; i0 < COUNT; i0++) {
        if (SPECIES_ID[i0] === 0) continue;
        YT[i0] = clamp(YT[i0] + 0.9, Y_LO, Y_HI);
        LANE[i0] = clamp(LANE[i0] * 0.7, -1, 1);
      }
      // deal the school across whatever species setReal actually sees — the roll happens here, not at
      // construction: the app may register fewer models than the mix assumed, and every species in the
      // list must end up with members.
      SP_MIX = new Array(list.length).fill(1);   // one weight each: every species that made it into the roster gets members
      // every species in the roster must end up with at least one member: a pure weighted roll
      // leaves empty species behind (a species with nobody is dropped from the scene entirely).
      // so the first fish of each species is dealt by hand, and only the rest are rolled.
      for (var i5 = 0; i5 < COUNT; i5++) SPECIES_ID[i5] = i5 < list.length ? i5 : rollSpecies();
      var bySp = [];
      for (var k5 = 0; k5 < list.length; k5++) bySp.push([]);
      for (var i6 = 0; i6 < COUNT; i6++) { var si6 = Math.min(list.length - 1, SPECIES_ID[i6]); bySp[si6].push(i6); }
      var meshes = [];
      for (var k2 = 0; k2 < list.length; k2++) {
        if (!bySp[k2].length) continue;
        var pair = buildRealMaterial(list[k2].maps);
        var g = list[k2].geometry;
        // an InstancedMesh reads instance attributes at the SLOT index, so this species gets its own
        // copies of the per-fish attributes reordered to its slots; update() writes both orders.
        var nS = bySp[k2].length, maps = {};
        for (var key in inst) {
          var src = inst[key], w = src.itemSize;
          var arr = new Float32Array(nS * w);
          for (var q = 0; q < nS; q++) {
            var fi = bySp[k2][q];
            for (var c = 0; c < w; c++) arr[q * w + c] = src.array[fi * w + c];
          }
          var at = new THREE.InstancedBufferAttribute(arr, w);
          if (key === 'aBeat' || key === 'aAmp' || key === 'aBend') at.setUsage(THREE.DynamicDrawUsage);
          maps[key] = at; g.setAttribute(key, at);
        }
        var mm = new THREE.InstancedMesh(g, pair[0], COUNT);
        mm.count = 0; mm.frustumCulled = false; mm.castShadow = true; mm.receiveShadow = true;
        mm.customDepthMaterial = pair[1];
        group.add(mm);
        var map = new Int32Array(COUNT).fill(-1);
        for (var q2 = 0; q2 < nS; q2++) map[bySp[k2][q2]] = q2;
        mm.userData.slotMap = map; mm.userData.perm = bySp[k2].slice(); mm.count = nS;
        mm.userData.rt = { kind: 'fish' };
        meshes.push(mm);
      }
      mesh.visible = false;   // the placeholder school mesh stands down
      api.speciesNames = list.map(function (x) { return x.name || ''; });

      api.real = true; api.meshes = meshes;
    },
    // the reference site's goldfish: one body mesh and one fin mesh, both instanced, sharing the
    // school's steering and its per-fish tail beat / turn.  Its own shader does the bending.
    setRefFish: function (ref) {
      if (!ref) return false;
      var parts = [
        { g: ref.bodyGeometry, m: ref.bodyMaterial, depth: ref.depthMaterial, shadow: true },
        { g: ref.finGeometry, m: ref.finMaterial, depth: null, shadow: false }
      ];
      var perm = [], variant = new Float32Array(COUNT), seed = new Float32Array(COUNT);
      for (var i = 0; i < COUNT; i++) {
        perm.push(i);
        // the reference's four colour ways: plain orange, red and white, pale gold, scarlet
        var r = rand();
        variant[i] = r < 0.55 ? 0 : (r < 0.80 ? 1 : (r < 0.92 ? 2 : 3));
        seed[i] = i * 17.91 + 4.3;
      }
      var meshes = [];
      for (var k = 0; k < parts.length; k++) {
        var g = parts[k].g.clone();
        ['aBeat', 'aAmp', 'aBend'].forEach(function (nm) {
          g.setAttribute(nm, new THREE.InstancedBufferAttribute(new Float32Array(COUNT), 1).setUsage(THREE.DynamicDrawUsage));
        });
        g.setAttribute('aVariant', new THREE.InstancedBufferAttribute(variant, 1));
        g.setAttribute('aSeed', new THREE.InstancedBufferAttribute(seed, 1));
        var mm = new THREE.InstancedMesh(g, parts[k].m, COUNT);
        mm.count = COUNT; mm.frustumCulled = false;
        mm.castShadow = parts[k].shadow; mm.receiveShadow = false;
        if (parts[k].depth) mm.customDepthMaterial = parts[k].depth;
        mm.userData.slotMap = null; mm.userData.perm = perm;
        // the WebGPU ray tracer draws these with its own two pipelines (body / fins)
        mm.userData.rt = { kind: k === 0 ? 'refish' : 'reffin' };
        group.add(mm); meshes.push(mm);
      }
      mesh.visible = false;
      // the colour way per fish, in the school's shared attribute set: the WebGPU path reads it from there
      inst.aVariant = new THREE.InstancedBufferAttribute(variant, 1);
      api.speciesNames = ['goldfish'];
      api.refShadow = ref.bodyMaterial.uniforms;
      api.real = true; api.meshes = meshes;
      return true;
    },
    setAttractor: function (p, w) { attractor.copy(p); attractorW = w; },
    dropFood: function (p) { food.push({ p: p.clone(), life: 1.0 }); },
    // debug: per-fish heading / speed / turn rate
    state: function () { return { P: P, H: H, S: S, W: W, YAW: YAW, PITCH: PITCH, BANK: BANK, DIR: DIR, MOOD: MOOD, MOOD_END: MOOD_END, LAZY: LAZY, SPURT: SPURT, BOLD: BOLD, SOCIAL: SOCIAL, A: A }; },
    overlap: maxOverlap,
    update: function (dt, t) {
      uniforms.uTime.value = t;
      var k7 = 1 - Math.exp(-dt * 7), k2 = 1 - Math.exp(-dt * 2.5), k5 = 1 - Math.exp(-dt * 5), k3 = 1 - Math.exp(-dt * 3), k4 = 1 - Math.exp(-dt * 4);
      for (var i = 0; i < COUNT; i++) {
        var p = P[i], h = H[i];
        if (t >= MOOD_END[i]) pickMood(i, t);
        var mood = MOOD[i];
        // ---- school: stay loosely together, line up with the neighbours, keep a body length apart ----
        des.set(0, 0, 0);
        var coh = 0, ali = 0;
        for (var j = 0; j < COUNT; j++) {
          if (j === i) continue;
          nC.subVectors(P[j], p);
          if (nC.lengthSq() < 6.0) { nA.add(P[j]); nB.add(H[j]); coh++; ali++; }
        }
        var soc = SOCIAL[i] * (mood === MOOD_REST ? 0.15 : mood === MOOD_DART ? 0.4 : 1);
        if (coh) des.addScaledVector(nA.divideScalar(coh).sub(p), 0.05 * soc);
        if (ali) des.addScaledVector(nB.divideScalar(ali), 0.18 * soc);
        sepV.set(0, 0, 0);
        push[i * 3] = 0; push[i * 3 + 1] = 0; push[i * 3 + 2] = 0;
        var finMin = opts.finMin || 1.0, finMax = opts.finMax || 1.6;   // soft spacing: about a body length apart
        var slow = 0;
        var rx = -h.z, rz = h.x, rl = Math.sqrt(rx * rx + rz * rz) || 1; rx /= rl; rz /= rl;   // this fish's right, level with the water
        for (var j2 = 0; j2 < COUNT; j2++) {
          if (j2 === i) continue;
          var d = sepD.subVectors(P[j2], p);   // from me to the other fish
          var l = d.length();
          if (l < 0.0001) continue;
          if (l < finMin) sepV.addScaledVector(d, -1.4 / (l * l));
          else if (l < finMax) sepV.addScaledVector(d, -1.0 / (l * l));
          // ---- bodies: each fish is an ellipsoid (half length A, half height B, half width C), not a ball ----
          var ux = d.x / l, uy = d.y / l, uz = d.z / l;
          var ov = ellR(i, ux, uy, uz) + ellR(j2, -ux, -uy, -uz) - l;   // how far the two bodies overlap along the line of centres
          if (ov > 0) { var kk = ov * 0.5 / l; push[i * 3] -= d.x * kk; push[i * 3 + 1] -= d.y * kk; push[i * 3 + 2] -= d.z * kk; }
          // ---- and look where it is in my own frame: go round it, over it or under it, and ease off if it is dead ahead ----
          var ahead = d.x * h.x + d.y * h.y + d.z * h.z;
          var reach = (A[i] + A[j2]) * 2.2;
          if (ahead > 0 && ahead < reach) {
            var side = d.x * rx + d.z * rz;
            if (Math.abs(side) < (C[i] + C[j2]) * 2.6 && Math.abs(d.y) < (B[i] + B[j2]) * 1.6) {
              var wgt = 1 - ahead / reach, sg = side >= 0 ? -1 : 1;   // it is on my right: pass on the left
              des.x += rx * sg * wgt * 1.3; des.z += rz * sg * wgt * 1.3;
              des.y += (d.y >= 0 ? -1 : 1) * wgt * 0.55;
              if (Math.abs(side) < (C[i] + C[j2]) * 1.2 && ahead < (A[i] + A[j2]) * 1.3) slow = Math.max(slow, wgt);
            }
          }
        }
        des.addScaledVector(sepV, 0.26);
        // ---- the pointer and food override the route ----
        var boost = 0, pullX = 0;
        var bold = 0.30 + 0.95 * BOLD[i];   // the bold come at once, the shy barely notice
        var tgt = nA.subVectors(attractor, p), dl = tgt.length();
        if (attractorW > 0 && dl > 0.01) {
          des.addScaledVector(tgt, attractorW * bold * clamp(dl / 3.5, 0.2, 1.5) / dl);
          var near = attractorW * bold * clamp(dl / 3.0, 0, 1);
          boost = near * 0.45;   // the pointer makes the fish turn at once, but it does not make them race
          pullX = tgt.x / dl * near;
        }
        for (var f = 0; f < food.length; f++) {
          var fd = nB.subVectors(food[f].p, p), fl = fd.length();
          if (fl < 5.0 && fl > 0.05) {
            des.addScaledVector(fd, 1.15 / fl); boost = Math.max(boost, clamp(1.3 - fl / 4.0, 0, 1)); pullX += fd.x / fl * boost;
            if (mood === MOOD_REST || mood === MOOD_SLOW) { MOOD[i] = MOOD_CRUISE; MOOD_END[i] = t + 3 + 5 * hash2(i * 2.1, t); mood = MOOD_CRUISE; }   // food wakes it up
          }
        }
        // ---- own route: cross the shaft toward DIR, drifting back to its own lane and level ----
        des.x += (DIR[i] * 0.9 + Math.sin(t * 0.37 + i * 2.1) * 0.12 + Math.sin(t * 0.91 + i * 5.3) * 0.05) * (mood === MOOD_REST ? 0.2 : 1);
        des.z += (MID_Z + LANE[i] * 3.3 - p.z) * 0.30 + Math.cos(t * 0.29 + i * 1.3) * 0.12;
        des.y += (YT[i] - p.y) * 0.30 + Math.sin(t * 0.53 + i * 1.7) * 0.06;
        // ---- turn around at the wall, when the pointer pulls the other way, or now and then for no reason ----
        var la = S[i];
        var ax = p.x + h.x * la * 0.3, lim = wallLimit(p.y);
        var pulled = pullX * DIR[i] > 0.30;   // the pointer or food lies ahead
        if (pulled) { /* keep going */ }
        else if ((DIR[i] > 0 && ax > lim - 0.45) || (DIR[i] < 0 && ax < -lim + 0.45)) flip(i, t);
        else if ((mood !== MOOD_REST && t > NEXT[i]) || (pullX * DIR[i] < -0.45 && t - FLIPT[i] > 2.5)) flip(i, t);
        des.z += TURNZ[i] * clamp((Math.abs(YERR[i]) - 0.5) / 0.8, 0, 1);   // the arc of the U-turn
        // ---- depth and level limits, with a look-ahead so the turn starts in time ----
        var ay = p.y + h.y * la, az = p.z + h.z * la;
        if (ay < -H_FLOOR + 1.0) des.y += (-H_FLOOR + 1.0 - ay) * 2.0 + 0.4;
        if (ay > MID_Y + 2.7) des.y -= (ay - MID_Y - 2.7) * 2.0 + 0.4;
        if (az < MID_Z - 4.5) des.z += (MID_Z - 4.5 - az) * 2.0 + 0.5;
        if (az > MID_Z + 3.1) des.z -= (az - MID_Z - 3.1) * 2.0 + 0.5;
        // ---- heading: limited turn rate with inertia, so every change of direction is an arc ----
        var err = wrapPi(Math.atan2(des.x, des.z) - YAW[i]);
        YERR[i] = err;
        // CRUISE is the speed of a fish of the old size (1.3 long).  A smaller fish swims slower in
        // world units, so it covers the same body lengths a second: same motion, bigger-looking space.
        var kS = scales[i] / 1.3;
        var maxW = Math.min(2.4 / scales[i], Math.max(0.8, S[i] / (0.30 * kS)));
        W[i] += (clamp(err * 2.4, -maxW, maxW) - W[i]) * k7;
        YAW[i] += W[i] * dt;
        PITCH[i] += (clamp(Math.atan2(des.y, Math.hypot(des.x, des.z)), -0.42, 0.42) - PITCH[i]) * k2;
        var cp = Math.cos(PITCH[i]);
        h.set(Math.sin(YAW[i]) * cp, Math.sin(PITCH[i]), Math.cos(YAW[i]) * cp);
        // ---- speed: burst and glide, ease off in a hard turn ----
        var e = 0.5 + 0.5 * Math.sin(t * RHY[i] + RPH[i]);   // every fish keeps its own rhythm
        EFF[i] += (e * e - EFF[i]) * k3;
        var sT = CRUISE[i] * kS * (0.50 + 0.70 * EFF[i]);
        if (mood === MOOD_SLOW) sT *= 0.36;
        else if (mood === MOOD_REST) sT = CRUISE[i] * kS * 0.035;                  // hovering: almost still, fins sculling
        else if (mood === MOOD_DART) sT = CRUISE[i] * kS * (2.3 + 1.7 * SPURT[i]);  // a bolt
        sT += boost * 0.7 * kS;
        sT *= 1 - 0.45 * slow;   // a fish dead ahead: ease off instead of ramming it
        if (Math.abs(W[i]) > 1.2) sT *= 0.85;
        var rate = sT > S[i] ? (mood === MOOD_DART ? 6.5 : 2.2) : (mood === MOOD_REST ? 0.9 : 1.1);
        S[i] += (sT - S[i]) * (1 - Math.exp(-dt * rate));
        p.addScaledVector(h, S[i] * dt);
        p.x += push[i * 3]; p.y += push[i * 3 + 1]; p.z += push[i * 3 + 2];
        // ---- hard limits: the fish may not leave the water ----
        var nx = 0, nz = 0;
        if (p.x > X_HARD || p.x < -X_HARD) { p.x = clamp(p.x, -X_HARD, X_HARD); nx = p.x > 0 ? 1 : -1; }
        if (p.z > Z_HI) { p.z = Z_HI; nz = 1; }
        if (p.z < Z_LO) { p.z = Z_LO; nz = -1; }
        if ((nx !== 0 || nz !== 0) && h.x * nx + h.z * nz > 0) {   // still heading out: turn in at once
          W[i] = clamp(wrapPi(Math.atan2(-nx, -nz) - YAW[i]) * 5, -maxW, maxW);
          if (nx !== 0 && DIR[i] * nx > 0) flip(i, t);
        }
        if (p.y < Y_HARD_LO) { p.y = Y_HARD_LO; if (PITCH[i] < 0) PITCH[i] = 0; }
        if (p.y > Y_HARD_HI) { p.y = Y_HARD_HI; if (PITCH[i] > 0) PITCH[i] = 0; }
        // ---- body: the tail beats faster the faster the fish swims, and goes quiet in a glide ----
        beat[i] += dt * 6.2832 * (0.60 + 2.2 * S[i] / scales[i]);   // tail-beat frequency in Hz: about one beat a second at a stroll
        if (beat[i] > 62.8318) beat[i] -= 62.8318;
        var ampT = 0.40 + 0.55 * EFF[i] + 0.25 * boost;
        if (mood === MOOD_REST) ampT = 0.13 + 0.06 * EFF[i];   // sculling, not swimming
        else if (mood === MOOD_DART) ampT = 1.25;
        amp[i] += (ampT - amp[i]) * k4;
        bend[i] = clamp(W[i] * 0.16, -0.42, 0.42);
        BANK[i] += (clamp(-W[i] * 0.20, -0.5, 0.5) - BANK[i]) * k5;
        // lookAt takes a world-space TARGET, so aim at position + heading; the model's nose is +Z
        dummy.position.copy(p);
        dummy.lookAt(p.x + h.x, p.y + h.y, p.z + h.z);
        dummy.rotation.z += BANK[i];
        dummy.scale.setScalar(scales[i]);
        dummy.updateMatrix();
        for (var mi = 0; mi < api.meshes.length; mi++) {
          var smap = api.meshes[mi].userData.slotMap;
          var slot = smap ? smap[i] : i;
          if (slot >= 0) api.meshes[mi].setMatrixAt(slot, dummy.matrix);
        }
      }
      inst.aBeat.needsUpdate = true;
      inst.aAmp.needsUpdate = true;
      inst.aBend.needsUpdate = true;
      for (var mi2 = 0; mi2 < api.meshes.length; mi2++) {
        var mm2 = api.meshes[mi2];
        if (mm2.count > 0) mm2.instanceMatrix.needsUpdate = true;
        if (!api.real) continue;
        // mirror the live per-fish values into this species' reordered attribute copies
        var perm = mm2.userData.perm, ga = mm2.geometry.attributes;
        for (var q3 = 0; q3 < perm.length; q3++) {
          var fi = perm[q3];
          ga.aBeat.array[q3] = beat[fi]; ga.aAmp.array[q3] = amp[fi]; ga.aBend.array[q3] = bend[fi];
        }
        ga.aBeat.needsUpdate = true; ga.aAmp.needsUpdate = true; ga.aBend.needsUpdate = true;
      }
      for (var fi = food.length - 1; fi >= 0; fi--) {
        food[fi].life -= dt * 0.18;
        food[fi].p.y -= dt * 0.25;
        if (food[fi].life <= 0) food.splice(fi, 1);
      }
    }
    ,foodCount: function () { return food.length; }
    ,pelletCounts: function () { return [0, 0, food.length]; }
  };
  api.meshes = [mesh];
  mesh.userData.slotMap = null;
  var origSetMatrix = null;
  api.update(0.016, 0);
  return api;
}
