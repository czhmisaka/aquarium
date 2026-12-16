// ---- aquascaping: dead driftwood branches, scattered twigs and mossy boulders ----
// Built once (merged into a single mesh) with its own RNG so it does not disturb the random stream of
// the walls, foliage or the school.  The branch tubes are generated along curved spines and taper to
// a tip; colour is bark brown with green algae/moss on the upward faces.  The WebGL material is patched
// with the same world-space detail map as the stones, and the WebGPU ray tracer treats the mesh as
// stone (triplanar detail + moss), so both pipelines light it the same way.
import * as THREE from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { H_FLOOR } from './config.js';
import { clamp, lerp, smoothstep, fbm, mulberry32 } from './util.js';
import { floorHeight, patchSurface } from './environment.js';

var MOSS_COL = [0.080, 0.125, 0.032];

function Builder() {
  this.pos = []; this.nrm = []; this.col = []; this.mos = []; this.uv = []; this.idx = [];
}
Builder.prototype.vcount = function () { return this.pos.length / 3; };

// a tapered, slightly gnarled tube along a Catmull-Rom spine
function addLimb(B, pts, r0, r1, radial, pal, mossAmt, seed, rng) {
  var curve = new THREE.CatmullRomCurve3(pts, false, 'catmullrom', 0.5);
  var segs = clamp(Math.round(pts.length * 3), 6, 18);
  var frames = curve.computeFrenetFrames(segs, false);
  var base = B.vcount();
  for (var i = 0; i <= segs; i++) {
    var t = i / segs, P = curve.getPointAt(t);
    var r = lerp(r0, r1, Math.pow(t, 0.78));
    var N = frames.normals[i], Bn = frames.binormals[i];
    for (var j = 0; j < radial; j++) {
      var a = j / radial * Math.PI * 2;
      var cs = Math.cos(a), sn = Math.sin(a);
      var nx = N.x * cs + Bn.x * sn, ny = N.y * cs + Bn.y * sn, nz = N.z * cs + Bn.z * sn;
      // bark: a little spiral ridge and lumpiness, tapering to nothing at the tip
      var lump = 1 + (0.09 * Math.sin(a * 4 + t * 10 + seed) + 0.10 * (fbm(P.x * 6.0 + seed, P.y * 6.0, P.z * 6.0, 2) - 0.5)) * (1 - 0.55 * t);
      var rr = r * lump;
      var px = P.x + nx * rr, py = P.y + ny * rr, pz = P.z + nz * rr;
      var kn = fbm(px * 3.1 + seed * 0.3, py * 3.1, pz * 3.1, 3);
      var k = 0.70 + 0.62 * kn;
      var tc = [lerp(pal[0][0], pal[1][0], t) * k, lerp(pal[0][1], pal[1][1], t) * k, lerp(pal[0][2], pal[1][2], t) * k];
      // moss creeps over the upper faces and in damp pockets
      var m = clamp(mossAmt * (smoothstep(0.05, 0.85, ny) * (0.35 + 0.65 * kn) + 0.18 * smoothstep(0.55, 0.85, fbm(px * 4.3, py * 4.3 + 3.0, pz * 4.3, 2))), 0, 1);
      tc[0] = lerp(tc[0], MOSS_COL[0], m); tc[1] = lerp(tc[1], MOSS_COL[1], m); tc[2] = lerp(tc[2], MOSS_COL[2], m);
      B.pos.push(px, py, pz);
      var nl = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
      B.nrm.push(nx / nl, ny / nl, nz / nl);
      B.col.push(tc[0], tc[1], tc[2]);
      B.mos.push(m);
      B.uv.push(t, j / radial);
    }
  }
  for (var i2 = 0; i2 < segs; i2++) {
    for (var j2 = 0; j2 < radial; j2++) {
      var a0 = base + i2 * radial + j2, b0 = base + i2 * radial + (j2 + 1) % radial;
      var c0 = base + (i2 + 1) * radial + j2, d0 = base + (i2 + 1) * radial + (j2 + 1) % radial;
      B.idx.push(a0, b0, c0, b0, d0, c0);
    }
  }
}

// a recursive limb: a curved spine plus 2-3 side branches at random stations along it
function grow(B, rng, origin, dir, len, rad, depth, pal, mossAmt, seed, budget) {
  if (budget.n > 70 || rad < 0.008) return;
  budget.n++;
  var pts = [origin.clone()];
  var p = origin.clone(), d = dir.clone().normalize();
  var n = 5;
  for (var i = 1; i <= n; i++) {
    d.x += (rng() - 0.5) * 0.50;
    d.y += (rng() - 0.5) * 0.26 + 0.10;
    d.z += (rng() - 0.5) * 0.50;
    d.normalize();
    p = p.clone().addScaledVector(d, len / n);
    pts.push(p.clone());
  }
  addLimb(B, pts, rad, Math.max(0.004, rad * 0.36), 6, pal, mossAmt, seed, rng);
  if (depth > 0) {
    var curve = new THREE.CatmullRomCurve3(pts, false, 'catmullrom', 0.5);
    var nb = 2 + (rng() < 0.45 ? 1 : 0);
    for (var k = 0; k < nb; k++) {
      var t = 0.34 + 0.52 * rng();
      var bp = curve.getPointAt(t);
      var tan = curve.getTangentAt(t);
      var side = new THREE.Vector3().crossVectors(tan, new THREE.Vector3(0, 1, 0));
      if (side.lengthSq() < 1e-4) side.set(1, 0, 0);
      side.normalize();
      var sgn = rng() < 0.5 ? -1 : 1;
      var nd = tan.clone().multiplyScalar(0.35).addScaledVector(side, sgn * (0.70 + 0.55 * rng()))
        .add(new THREE.Vector3(0, 0.10 + 0.35 * rng(), 0)).normalize();
      grow(B, rng, bp, nd, len * (0.40 + 0.24 * rng()), Math.max(0.007, rad * (0.42 + 0.20 * rng())), depth - 1, pal, mossAmt, seed + 1.7, budget);
    }
  }
}

function addRock(B, rng, x, z, sx, sy, sz, tint, mossAmt, detail) {
  var geo = new THREE.IcosahedronGeometry(1, detail);
  geo.deleteAttribute('uv'); geo.deleteAttribute('normal');
  geo = mergeVertices(geo, 1e-4);
  var p = geo.attributes.position;
  for (var i = 0; i < p.count; i++) {
    var vx = p.getX(i), vy = p.getY(i), vz = p.getZ(i);
    var k = 0.74 + 0.48 * fbm(vx * 1.35 + 3.0, vy * 1.35 + 7.0, vz * 1.35 + 11.0, 3);
    p.setXYZ(i, vx * k, vy * k, vz * k);
  }
  geo.computeVertexNormals();
  var y = -H_FLOOR + floorHeight(x, z) + sy * 0.18;
  var M = new THREE.Matrix4().compose(new THREE.Vector3(x, y, z),
    new THREE.Quaternion().setFromEuler(new THREE.Euler((rng() - 0.5) * 0.5, rng() * 6.283, (rng() - 0.5) * 0.5)), new THREE.Vector3(sx, sy, sz));
  var NM = new THREE.Matrix3().getNormalMatrix(M);
  var pos = geo.attributes.position, nrm = geo.attributes.normal, base = B.vcount();
  var v = new THREE.Vector3(), nv = new THREE.Vector3();
  for (var j = 0; j < pos.count; j++) {
    v.set(pos.getX(j), pos.getY(j), pos.getZ(j)).applyMatrix4(M);
    nv.set(nrm.getX(j), nrm.getY(j), nrm.getZ(j)).applyMatrix3(NM).normalize();
    var kn = fbm(v.x * 2.7 + 5.0, v.y * 2.7, v.z * 2.7, 3);
    var k = 0.78 + 0.5 * kn;
    var m = clamp(mossAmt * (smoothstep(-0.05, 0.80, nv.y) * (0.35 + 0.65 * kn) + 0.20 * smoothstep(0.52, 0.84, fbm(v.x * 4.1, v.y * 4.1 + 2.0, v.z * 4.1, 2))), 0, 1);
    var r = lerp(tint[0] * k, MOSS_COL[0], m), g = lerp(tint[1] * k, MOSS_COL[1], m), b = lerp(tint[2] * k, MOSS_COL[2], m);
    B.pos.push(v.x, v.y, v.z); B.nrm.push(nv.x, nv.y, nv.z);
    B.col.push(r, g, b); B.mos.push(m); B.uv.push((v.x + v.z) * 0.12, v.y * 0.16);
  }
  var ix = geo.index ? geo.index.array : null;
  if (ix) { for (var t = 0; t < ix.length; t++) B.idx.push(base + ix[t]); }
  else { for (var t2 = 0; t2 < pos.count; t2++) B.idx.push(base + t2); }
  geo.dispose();
}

export function makeAquascape(uniforms, quality) {
  var rng = mulberry32(0x0d1f7a11);
  var B = new Builder();
  var budget = { n: 0 };
  var palDark = [[0.105, 0.076, 0.045], [0.190, 0.140, 0.086]];
  var palGrey = [[0.135, 0.118, 0.088], [0.235, 0.205, 0.155]];

  function sandY(x, z) { return -H_FLOOR + floorHeight(x, z); }
  function cluster(x, z, dir, len, rad, depth, pal, mossAmt) {
    var y = sandY(x, z) - 0.12;
    grow(B, rng, new THREE.Vector3(x, y, z), dir, len, rad, depth, pal, mossAmt, rng() * 8, budget);
  }

  // ---- dead branches rooted at the foot of the walls ----
  cluster(-1.88, -2.4, new THREE.Vector3(-0.04, 0.92, -0.20), 1.95, 0.105, 2, palDark, 0.55);
  cluster(1.62, -3.6, new THREE.Vector3(-0.20, 0.90, -0.10), 1.50, 0.090, 2, palDark, 0.50);   // leans in over the sand, clear of the school
  cluster(-1.70, -7.6, new THREE.Vector3(0.10, 0.86, -0.30), 1.15, 0.055, 1, palGrey, 0.40);
  cluster(1.58, -8.4, new THREE.Vector3(0.12, 0.88, -0.20), 0.95, 0.045, 1, palGrey, 0.35);
  // ---- a fallen log lying on the bed at the back of the pool ----
  cluster(-1.05, -10.9, new THREE.Vector3(1.0, 0.10, 0.20), 1.95, 0.125, 2, palDark, 0.60);
  // a short broken stump beside it
  cluster(0.72, -11.4, new THREE.Vector3(0.15, 0.95, 0.05), 0.62, 0.090, 1, palGrey, 0.55);

  // ---- twigs dropped on the sand, mostly near the edges so the centre stays a clear path ----
  for (var i = 0; i < 14; i++) {
    var side = rng() < 0.5 ? -1 : 1;
    var tx = side * (1.05 + rng() * 0.75), tz = lerp(-8.8, 1.2, rng());
    var ty = sandY(tx, tz) + 0.018;
    var ang = rng() * 6.283, dl = 0.012 + rng() * 0.02;
    var p0 = new THREE.Vector3(tx, ty, tz);
    var p1 = new THREE.Vector3(tx + Math.cos(ang) * dl, ty + 0.005 + rng() * 0.01, tz + Math.sin(ang) * dl);
    var p2 = new THREE.Vector3(tx + Math.cos(ang) * dl * 2.1, ty + 0.002, tz + Math.sin(ang) * dl * 2.1);
    addLimb(B, [p0, p1, p2], 0.011 + rng() * 0.008, 0.003, 5, palGrey, 0.15, 3.1 * i, rng);
  }

  // ---- a few larger mossy boulders: they break up the flat sand and frame the bed ----
  addRock(B, rng, -1.48, -5.4, 0.42, 0.30, 0.38, [0.165, 0.150, 0.125], 0.65, quality >= 1 ? 3 : 2);
  addRock(B, rng, 1.52, -1.1, 0.36, 0.26, 0.32, [0.180, 0.165, 0.140], 0.55, quality >= 1 ? 3 : 2);
  addRock(B, rng, 0.88, -9.9, 0.30, 0.20, 0.27, [0.150, 0.140, 0.120], 0.50, quality >= 1 ? 3 : 2);
  addRock(B, rng, -0.62, -12.4, 0.44, 0.28, 0.38, [0.155, 0.143, 0.122], 0.60, quality >= 1 ? 3 : 2);

  var geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(B.pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(B.nrm, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(B.col, 3));
  geo.setAttribute('aMoss', new THREE.Float32BufferAttribute(B.mos, 1));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(B.uv, 2));
  geo.setIndex(B.idx);
  geo.computeVertexNormals();   // smooth normals across the tube rings / boulder shells
  geo.computeBoundingSphere();

  var mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.82, metalness: 0.0, side: THREE.DoubleSide });
  patchSurface(mat, uniforms, { kind: 'pebble', moss: true, bump: '0.055', n1: '3.4', n2: '10.5', lo: '0.55', hi: '1.05',
    r0: '0.58', r1: '0.96', s1: '2.2', s2: '6.5', cav0: '0.52', cav1: '1.12', nstr: '1.25', caus: '0.55', cin: '2.4', cout: '8.0',
    plumA: '0.27506', plumB: '0.27732', pamtA: '0.70', pamtB: '0.90' });
  var mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  mesh.userData.rt = { kind: 'stone' };
  mesh.userData.tris = B.idx.length / 3;
  return mesh;
}
