// ---- tiny helpers (ES module) ----
export function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }
export function lerp(a, b, t) { return a + (b - a) * t; }
export function smoothstep(a, b, x) { var t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }
export function mulberry32(seed) {
  var a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    var t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
// integer hash -> [0,1)
export function hash3(x, y, z) {
  var n = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453123;
  return n - Math.floor(n);
}
// smooth value noise, period-free
export function vnoise(x, y, z) {
  var xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  var xf = x - xi, yf = y - yi, zf = z - zi;
  var u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf), w = zf * zf * (3 - 2 * zf);
  function h(a, b, c) { return hash3(xi + a, yi + b, zi + c); }
  var c000 = h(0, 0, 0), c100 = h(1, 0, 0), c010 = h(0, 1, 0), c110 = h(1, 1, 0);
  var c001 = h(0, 0, 1), c101 = h(1, 0, 1), c011 = h(0, 1, 1), c111 = h(1, 1, 1);
  var x00 = c000 + (c100 - c000) * u, x10 = c010 + (c110 - c010) * u;
  var x01 = c001 + (c101 - c001) * u, x11 = c011 + (c111 - c011) * u;
  var y0 = x00 + (x10 - x00) * v, y1 = x01 + (x11 - x01) * v;
  return y0 + (y1 - y0) * w;
}
export function fbm(x, y, z, oct) {
  oct = oct || 4;
  var a = 0.5, f = 1, sum = 0, norm = 0;
  for (var i = 0; i < oct; i++) {
    sum += a * vnoise(x * f, y * f, z * f);
    norm += a; a *= 0.5; f *= 2.02;
  }
  return sum / norm;
}
// ridged noise for rock faces
export function ridge(x, y, z, oct) {
  oct = oct || 4;
  var a = 0.5, f = 1, sum = 0, norm = 0;
  for (var i = 0; i < oct; i++) {
    var n = 1 - Math.abs(vnoise(x * f, y * f, z * f) * 2 - 1);
    sum += a * n * n; norm += a; a *= 0.5; f *= 2.03;
  }
  return sum / norm;
}
