// ---- tileable surface detail maps, generated once at start-up ----
// per texel: R,G = tangent-space normal xy, B = height, A = grain / albedo variation
import * as THREE from 'three';

function rng(seed) {
  var a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) | 0;
    var t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function sm(a, b, x) { var t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }

// periodic value noise: `per` lattice cells across the tile, so every octave wraps cleanly
function lattice(per, seed) { var r = rng(seed), t = new Float32Array(per * per); for (var i = 0; i < t.length; i++) t[i] = r(); return t; }
function fbmTile(size, per0, oct, seed, ridged) {
  var out = new Float32Array(size * size), amp = 0.5, norm = 0;
  for (var o = 0; o < oct; o++) {
    var per = per0 << o, lat = lattice(per, seed + o * 101), sc = per / size;
    for (var y = 0; y < size; y++) {
      var fy = y * sc, iy = Math.floor(fy), ty = fy - iy, sy = ty * ty * (3 - 2 * ty);
      var y0 = (iy % per) * per, y1 = ((iy + 1) % per) * per;
      for (var x = 0; x < size; x++) {
        var fx = x * sc, ix = Math.floor(fx), tx = fx - ix, sx = tx * tx * (3 - 2 * tx);
        var x0 = ix % per, x1 = (ix + 1) % per;
        var a = lat[y0 + x0], b = lat[y0 + x1], c = lat[y1 + x0], d = lat[y1 + x1];
        var v = a + (b - a) * sx + (c - a + (a - b - c + d) * sx) * sy;
        if (ridged) { v = 1 - Math.abs(v * 2 - 1); v *= v; }
        out[y * size + x] += v * amp;
      }
    }
    norm += amp; amp *= 0.5;
  }
  for (var i = 0; i < out.length; i++) out[i] /= norm;
  return out;
}
function normalise(h) {
  var lo = Infinity, hi = -Infinity;
  for (var i = 0; i < h.length; i++) { if (h[i] < lo) lo = h[i]; if (h[i] > hi) hi = h[i]; }
  var k = 1 / Math.max(hi - lo, 1e-6);
  for (var j = 0; j < h.length; j++) h[j] = (h[j] - lo) * k;
  return h;
}
function pack(size, height, albedo, strength) {
  var data = new Uint8Array(size * size * 4);
  for (var y = 0; y < size; y++) {
    var ym = ((y - 1 + size) % size) * size, yp = ((y + 1) % size) * size, y0 = y * size;
    for (var x = 0; x < size; x++) {
      var xm = (x - 1 + size) % size, xp = (x + 1) % size;
      var dx = (height[y0 + xm] - height[y0 + xp]) * strength;
      var dy = (height[ym + x] - height[yp + x]) * strength;
      var l = 1 / Math.sqrt(dx * dx + dy * dy + 1);
      var i = (y0 + x) * 4;
      data[i] = Math.round((dx * l * 0.5 + 0.5) * 255);
      data[i + 1] = Math.round((dy * l * 0.5 + 0.5) * 255);
      data[i + 2] = Math.round(Math.min(1, Math.max(0, height[y0 + x])) * 255);
      data[i + 3] = Math.round(Math.min(1, Math.max(0, albedo[y0 + x])) * 255);
    }
  }
  var tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 8;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

// sand: wind ripples (crests along u), a soft dune base, and grain
function sandMaps(size) {
  var n = size * size, h = new Float32Array(n), a = new Float32Array(n);
  var base = fbmTile(size, 5, 5, 11, false), warp = fbmTile(size, 3, 3, 23, false);
  var grain = fbmTile(size, Math.min(96, size >> 2), 2, 37, false), patch = fbmTile(size, 7, 3, 53, false);
  var r = rng(77);
  for (var y = 0; y < size; y++) {
    for (var x = 0; x < size; x++) {
      var i = y * size + x;
      var ph = (y / size * 9 + (warp[i] - 0.5) * 1.8) * 6.2831853;
      var rip = Math.pow(0.5 + 0.5 * Math.sin(ph), 1.5);
      var g = r();
      h[i] = base[i] * 0.40 + rip * 0.34 + grain[i] * 0.14 + g * 0.12;
      a[i] = grain[i] * 0.55 + g * 0.25 + patch[i] * 0.20;
    }
  }
  return pack(size, normalise(h), a, 5.0);
}

// rock: ridged relief, horizontal strata, thin cracks, pits
function rockMaps(size) {
  var n = size * size, h = new Float32Array(n), a = new Float32Array(n);
  var rid = fbmTile(size, 4, 6, 5, true), mid = fbmTile(size, 9, 4, 9, false), warp = fbmTile(size, 3, 3, 31, false);
  var crk = fbmTile(size, 5, 5, 41, false), fine = fbmTile(size, Math.min(64, size >> 2), 2, 47, false);
  var r = rng(91);
  for (var y = 0; y < size; y++) {
    for (var x = 0; x < size; x++) {
      var i = y * size + x;
      var strata = 0.5 + 0.5 * Math.sin((y / size * 7 + (warp[i] - 0.5) * 1.5) * 6.2831853);
      var crack = 1 - sm(0.0, 0.03, Math.abs(crk[i] - 0.5));
      var pit = sm(0.70, 0.86, mid[i]);
      h[i] = rid[i] * 0.50 + strata * 0.14 + mid[i] * 0.20 + fine[i] * 0.10 + r() * 0.06 - crack * 0.30 - pit * 0.10;
      a[i] = fine[i] * 0.5 + r() * 0.2 + mid[i] * 0.3;
    }
  }
  return pack(size, normalise(h), a, 6.0);
}

export function makeDetailTextures(size) {
  size = size || 512;
  return { sand: sandMaps(size), rock: rockMaps(size) };
}
