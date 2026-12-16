// ---- bake the Three.js scene into what the WebGPU renderer draws (interleaved vertices, instances) and traces (triangle soups) ----
import * as THREE from 'three';
import { buildBVH, packTriangles } from './bvh.js';

export var VERT_FLOATS = 15;   // pos3, nrm3, col3, extra4, uv2
export var INST_FLOATS = 23;   // mat4 (16), colour (3), params (4)
export var MAT = { ROCK: 1, SAND: 2, STONE: 3, LEAF: 4, FISH: 10 };

function get3(a, i, out, o) { out[o] = a.getX(i); out[o + 1] = a.getY(i); out[o + 2] = a.getZ(i); }

// ---- one drawable: vertices, indices and instances of a tagged object ----
export function bakeDrawable(obj) {
  var kind = obj.userData.rt.kind, g = obj.geometry, pos = g.attributes.position, n = pos.count;
  if (!g.attributes.normal) g.computeVertexNormals();
  var nrm = g.attributes.normal, col = g.attributes.color, uv = g.attributes.uv;
  var moss = g.attributes.aMoss, leafUv = g.attributes.aLeafUv, data = g.attributes.aData;
  var eye = g.attributes.eye, fdata = g.attributes.finData;   // the reference fish: body eye flag / fin (type, side, count)
  var v = new Float32Array(n * VERT_FLOATS);
  for (var i = 0; i < n; i++) {
    var o = i * VERT_FLOATS;
    get3(pos, i, v, o);
    // the scans ship unnormalised normals: normalise them here or every face of
    // every fish is lit as if it pointed the same way
    var nx = nrm.getX(i), ny = nrm.getY(i), nz = nrm.getZ(i);
    var nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (nl > 1e-8 && nl !== 1) { nx /= nl; ny /= nl; nz /= nl; }
    else if (nl <= 1e-8) { nx = 0; ny = 1; nz = 0; }
    v[o + 3] = nx; v[o + 4] = ny; v[o + 5] = nz;
    if (col) { get3(col, i, v, o + 6); } else { v[o + 6] = v[o + 7] = v[o + 8] = 1; }
    if (moss) v[o + 9] = moss.getX(i);
    if (leafUv) { v[o + 9] = leafUv.getX(i); v[o + 10] = leafUv.getY(i); }
    if (data) { v[o + 9] = data.getX(i); v[o + 10] = data.getY(i); v[o + 11] = data.getZ(i); v[o + 12] = data.getW(i); }
    if (eye) v[o + 9] = eye.getX(i);
    if (fdata) { v[o + 9] = fdata.getX(i); v[o + 10] = fdata.getY(i); v[o + 11] = fdata.getZ(i); }
    if (uv) { v[o + 13] = uv.getX(i); v[o + 14] = uv.getY(i); }
  }
  var index = g.index ? Uint32Array.from(g.index.array) : Uint32Array.from({ length: n }, function (_, k) { return k; });
  // ---- instances ----
  var im = obj.isInstancedMesh ? obj.instanceMatrix.array : null, ic = obj.instanceColor ? obj.instanceColor.array : null;
  var count = obj.isInstancedMesh ? obj.count : 1;
  var inst = new Float32Array(count * INST_FLOATS);
  var mw = obj.isInstancedMesh ? null : obj.matrixWorld.elements;
  var shell = g.attributes.aShell, sway = g.attributes.aSway, phase = g.attributes.aPhase;
  for (var k = 0; k < count; k++) {
    var w = k * INST_FLOATS, src = im ? k * 16 : 0, e = im || mw;
    for (var q = 0; q < 16; q++) inst[w + q] = e[src + q];
    if (ic) { inst[w + 16] = ic[k * 3]; inst[w + 17] = ic[k * 3 + 1]; inst[w + 18] = ic[k * 3 + 2]; } else { inst[w + 16] = inst[w + 17] = inst[w + 18] = 1; }
    if (kind === 'shell') { inst[w + 19] = shell.getX(k); inst[w + 20] = obj.userData.rt.len; inst[w + 21] = obj.userData.rt.freq; }
    if (kind === 'leaf' || kind === 'ribbon') { inst[w + 19] = sway.getX(k); inst[w + 20] = phase.getX(k); }
  }
  return { kind: kind, obj: obj, verts: v, index: index, inst: inst, instCount: count, vertexCount: n };
}

// ---- what the ray tracer sees: a world-space triangle soup for the static scene, one local-space soup per fish species ----
export function buildSoups(drawables) {
  var dyn = [];
  for (var d = 0; d < drawables.length; d++) {
    var k = drawables[d].kind;
    if (k === 'rock' || k === 'sand' || k === 'stone' || k === 'pebble' || k === 'leaf' || k === 'ribbon') dyn.push(drawables[d]);
  }
  var total = 0;
  for (var i = 0; i < dyn.length; i++) {
    var dd = dyn[i];
    total += (dd.kind === 'leaf' ? 2 : dd.index.length / 3) * dd.instCount;
  }
  var pos = new Float32Array(total * 9), col = new Float32Array(total * 3), mat = new Float32Array(total), n = 0;
  var SAND = [0.67, 0.60, 0.40];
  var P = new THREE.Vector3(), M = new THREE.Matrix4();
  function put(v, vi, m, r, g, b, id) {
    P.set(v[vi * VERT_FLOATS], v[vi * VERT_FLOATS + 1], v[vi * VERT_FLOATS + 2]).applyMatrix4(m);
    pos[n * 9] = P.x; pos[n * 9 + 1] = P.y; pos[n * 9 + 2] = P.z;
    col[n * 3] = r; col[n * 3 + 1] = g; col[n * 3 + 2] = b; mat[n] = id; n++;
  }
  for (var i2 = 0; i2 < dyn.length; i2++) {
    var d2 = dyn[i2], v = d2.verts, ix = d2.index, kind = d2.kind;
    var id = kind === 'rock' ? MAT.ROCK : (kind === 'sand' ? MAT.SAND : (kind === 'pebble' || kind === 'stone' ? MAT.STONE : MAT.LEAF));
    for (var k2 = 0; k2 < d2.instCount; k2++) {
      M.fromArray(d2.inst, k2 * INST_FLOATS);
      var ic = [d2.inst[k2 * INST_FLOATS + 16], d2.inst[k2 * INST_FLOATS + 17], d2.inst[k2 * INST_FLOATS + 18]];
      if (kind === 'leaf') {   // a leaf is 12 triangles; the tracer only needs its kite: base, the two widest points, tip
        var pts = [1, 3, 5, 10];
        var tri = [0, 1, 2, 1, 3, 2];
        for (var t = 0; t < 6; t++) put(v, pts[tri[t]], M, ic[0], ic[1], ic[2], id);
        continue;
      }
      for (var t2 = 0; t2 < ix.length; t2 += 3) {
        var a = ix[t2] * VERT_FLOATS, b = ix[t2 + 1] * VERT_FLOATS, c = ix[t2 + 2] * VERT_FLOATS;
        var r = (v[a + 6] + v[b + 6] + v[c + 6]) / 3 * ic[0], g = (v[a + 7] + v[b + 7] + v[c + 7]) / 3 * ic[1], bl = (v[a + 8] + v[b + 8] + v[c + 8]) / 3 * ic[2];
        if (kind === 'sand') { r *= SAND[0]; g *= SAND[1]; bl *= SAND[2]; }
        put(v, ix[t2], M, r, g, bl, id); put(v, ix[t2 + 1], M, r, g, bl, id); put(v, ix[t2 + 2], M, r, g, bl, id);
      }
    }
  }
  var bvh = buildBVH(pos, 4);
  var tris = packTriangles(pos, bvh.order, col, mat, null);
  var nodeChunks = [bvh.nodes], triChunks = [tris], species = [], nodeBase = bvh.count, triBase = total;
  // ---- fish species: the same mesh in local space (unit length, nose at +z) for every individual ----
  for (var f = 0; f < drawables.length; f++) {
    var fd = drawables[f];
    if (fd.kind !== 'fish' && fd.kind !== 'refish' && fd.kind !== 'reffin') continue;
    var fv = fd.verts, fi = fd.index, fn = fi.length / 3;
    var fpos = new Float32Array(fn * 9), fuv = new Float32Array(fn * 6), fmat = new Float32Array(fn);
    for (var t3 = 0; t3 < fn; t3++) {
      for (var c2 = 0; c2 < 3; c2++) {
        var vi = fi[t3 * 3 + c2] * VERT_FLOATS;
        fpos[t3 * 9 + c2 * 3] = fv[vi]; fpos[t3 * 9 + c2 * 3 + 1] = fv[vi + 1]; fpos[t3 * 9 + c2 * 3 + 2] = fv[vi + 2];
        fuv[t3 * 6 + c2 * 2] = fv[vi + 13]; fuv[t3 * 6 + c2 * 2 + 1] = fv[vi + 14];
      }
      fmat[t3] = MAT.FISH + species.length;
    }
    var fb = buildBVH(fpos, 4);
    var ftris = packTriangles(fpos, fb.order, null, fmat, fuv);
    for (var o = 0; o < fb.nodes.length; o += 8) if (fb.nodes[o + 7] > 0) fb.nodes[o + 3] += triBase;
    nodeChunks.push(fb.nodes); triChunks.push(ftris);
    species.push({ root: nodeBase, tris: fn, obj: fd.obj });
    nodeBase += fb.count; triBase += fn;
  }
  function concat(chunks) {
    var len = 0, i3;
    for (i3 = 0; i3 < chunks.length; i3++) len += chunks[i3].length;
    var out = new Float32Array(len), at = 0;
    for (i3 = 0; i3 < chunks.length; i3++) { out.set(chunks[i3], at); at += chunks[i3].length; }
    return out;
  }
  return { nodes: concat(nodeChunks), tris: concat(triChunks), species: species, staticTris: total, staticNodes: bvh.count };
}
