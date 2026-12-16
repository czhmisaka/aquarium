// ---- WGSL for the WebGPU renderer: rasterised G-buffer, then real ray tracing (BVH traversal in a compute shader) ----
// The frame uniform block, shared by every module.
export var HEADER = `
struct Frame {
  viewProj: mat4x4f,
  invViewProj: mat4x4f,
  camPos: vec4f,     // xyz, w = time
  sunPos: vec4f,     // xyz, w = cos(outer)
  sunDir: vec4f,     // xyz (light -> target), w = cos(inner)
  sunCol: vec4f,     // rgb * intensity, w = water y
  res: vec4f,        // w, h, 1/w, 1/h
  fog: vec4f,        // rgb, w = density
  misc: vec4f,       // x = ao radius, y = ao on, z = reflection on, w = fish instance count
  vol: vec4f,        // rgb = in-scatter colour, w = density
  hemiSky: vec4f, hemiGnd: vec4f, ambient: vec4f,
  pl0: vec4f, pl1: vec4f, pl2: vec4f,
  plc0: vec4f, plc1: vec4f, plc2: vec4f,
  fillDir: vec4f, fillCol: vec4f, fill2Dir: vec4f, fill2Col: vec4f,
  absorb: vec4f,     // rgb, w unused
  proj: vec4f,       // near, far, pixels per unit at distance 1, unused
  grade: vec4f,      // exposure, bloom, vignette, grain
  wide: vec4f,       // the broad halo around the beam: outer cos, inner cos, weight
  wakeA: array<vec4f, 12>,   // fish wake: xyz = position, w = body half-length
  wakeB: array<vec4f, 12>,   // heading xyz, w = speed
  dustMin: vec4f,    // the sediment field's box: min corner, w unused
  dustInv: vec4f,    // 1 / its size
};
const PI = 3.14159265;
const POOLZ = -5.5;
`;

export var LIGHTING = `
fn kHash(p: vec3f) -> f32 { return fract(sin(dot(p, vec3f(127.1, 311.7, 74.7))) * 43758.5453123); }
fn kNoise(p: vec3f) -> f32 {
  let i = floor(p); var f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(kHash(i), kHash(i + vec3f(1.0, 0.0, 0.0)), f.x), mix(kHash(i + vec3f(0.0, 1.0, 0.0)), kHash(i + vec3f(1.0, 1.0, 0.0)), f.x), f.y),
             mix(mix(kHash(i + vec3f(0.0, 0.0, 1.0)), kHash(i + vec3f(1.0, 0.0, 1.0)), f.x), mix(kHash(i + vec3f(0.0, 1.0, 1.0)), kHash(i + vec3f(1.0, 1.0, 1.0)), f.x), f.y), f.z);
}
// the same caustic field the WebGL path renders into a texture, evaluated directly
fn causticUV(p: vec2f, time: f32) -> f32 {
  let TAU = 6.28318530718;
  var q = p * TAU; q = q - floor(q / TAU) * TAU - 250.0;
  var i = q; var c = 1.0; let inten = 0.005;
  for (var n = 0; n < 5; n++) {
    let t = time * (1.0 - (3.5 / f32(n + 1)));
    i = q + vec2f(cos(t - i.x) + sin(t + i.y), sin(t - i.y) + cos(t + i.x));
    c += 1.0 / length(vec2f(q.x / (sin(i.x + t) / inten), q.y / (cos(i.y + t) / inten)));
  }
  c /= 5.0; c = 1.17 - pow(c, 1.4);
  return pow(abs(c), 8.0);
}
fn kCaustic(P: vec3f) -> f32 {
  let cl = F.sunDir.xz / min(F.sunDir.y, -0.05);
  return causticUV((P.xz - F.sunPos.xz - (P.y - F.sunPos.y) * cl) * 0.16, F.camPos.w * 0.55);
}
fn sunCone(P: vec3f) -> f32 { let L = normalize(P - F.sunPos.xyz); return smoothstep(F.sunPos.w, F.sunDir.w, dot(L, F.sunDir.xyz)); }
fn shaft(P: vec3f) -> f32 { return 1.0 - smoothstep(2.6, 9.5, length(vec2f(P.x, (P.z - POOLZ) * 0.75))); }
fn pointLight(pl: vec4f, c: vec3f, decay: f32, P: vec3f, N: vec3f) -> vec3f {
  let d = pl.xyz - P; let dist = max(length(d), 1e-3);
  var att = 1.0 / max(pow(dist, decay), 0.01);
  let w = clamp(1.0 - pow(dist / pl.w, 4.0), 0.0, 1.0); att *= w * w;
  return c * att * max(dot(N, d / dist), 0.0);
}
fn ambientIrr(N: vec3f, P: vec3f) -> vec3f {
  var l = mix(F.hemiGnd.rgb, F.hemiSky.rgb, N.y * 0.5 + 0.5) + F.ambient.rgb;
  l += pointLight(F.pl0, F.plc0.rgb, 1.6, P, N) + pointLight(F.pl1, F.plc1.rgb, 2.0, P, N) + pointLight(F.pl2, F.plc2.rgb, 2.0, P, N);
  l += F.fillCol.rgb * max(dot(N, F.fillDir.xyz), 0.0) + F.fill2Col.rgb * max(dot(N, F.fill2Dir.xyz), 0.0);
  return l;
}
fn bumpN(P: vec3f, N: vec3f, h: f32, s: f32) -> vec3f {
  let sx = dpdx(P); let sy = dpdy(P);
  let r1 = cross(sy, N); let r2 = cross(N, sx);
  let det = dot(sx, r1);
  let g = sign(det) * (dpdx(h) * r1 + dpdy(h) * r2);
  return normalize(abs(det) * N - s * g);
}
fn specGGX(N: vec3f, V: vec3f, L: vec3f, rough: f32, f0: f32) -> f32 {
  let H = normalize(V + L);
  let a = rough * rough; let a2 = a * a;
  let ndh = max(dot(N, H), 0.0); let ndl = max(dot(N, L), 0.0); let ndv = max(dot(N, V), 1e-3); let vdh = max(dot(V, H), 0.0);
  let d = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / (PI * d * d);
  let k = (rough + 1.0) * (rough + 1.0) / 8.0;
  let G = (ndl / (ndl * (1.0 - k) + k)) * (ndv / (ndv * (1.0 - k) + k));
  let Fr = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
  return D * G * Fr / (4.0 * ndv * ndl + 1e-4) * ndl;
}
// the sky as seen from under water: blue at the rim of Snell's window, white overhead, the sun's disc in the middle
fn skyColor(dir: vec3f) -> vec3f {
  let up = clamp(dir.y, 0.0, 1.0);
  var sky = mix(vec3f(0.42, 0.70, 0.92), vec3f(1.0, 1.0, 0.96), pow(up, 0.55)) * 0.75;
  let sd = max(dot(dir, -F.sunDir.xyz), 0.0);
  sky += vec3f(1.0, 0.94, 0.80) * (pow(sd, 1200.0) * 45.0 + pow(sd, 90.0) * 1.7 + pow(sd, 10.0) * 0.26);
  return sky;
}
`;

export var FULLSCREEN = `
struct VO { @builtin(position) p: vec4f, @location(0) uv: vec2f };
@vertex fn vsFull(@builtin(vertex_index) vi: u32) -> VO {
  let x = f32((vi << 1u) & 2u); let y = f32(vi & 2u);
  var o: VO; o.p = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); o.uv = vec2f(x, y); return o;
}
`;

// ---- G-buffer: three targets (lit without the sun, sun only, normal + roughness) ----
export var GBUF = `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var uSamp: sampler;
@group(0) @binding(2) var uDet: texture_2d<f32>;
@group(0) @binding(3) var uPhoto: texture_2d<f32>;
@group(1) @binding(0) var uTex0: texture_2d<f32>;
@group(1) @binding(1) var uTex1: texture_2d<f32>;
@group(1) @binding(2) var uTex2: texture_2d<f32>;

struct VIn {
  @location(0) pos: vec3f, @location(1) nrm: vec3f, @location(2) col: vec3f, @location(3) extra: vec4f, @location(4) uv: vec2f,
  @location(5) m0: vec4f, @location(6) m1: vec4f, @location(7) m2: vec4f, @location(8) m3: vec4f,
  @location(9) icol: vec3f, @location(10) ipar: vec4f,
};
struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) wp: vec3f, @location(1) wn: vec3f, @location(2) col: vec3f, @location(3) extra: vec4f, @location(4) uv: vec2f,
};
struct GOut { @location(0) amb: vec4f, @location(1) sun: vec4f, @location(2) nrm: vec4f };
// @@LIGHTING@@

fn instMat(v: VIn) -> mat4x4f { return mat4x4f(v.m0, v.m1, v.m2, v.m3); }
// normals of an instance with a non-uniform scale: the cofactor matrix is the inverse transpose times the determinant
fn nrmMat(M: mat4x4f, n: vec3f) -> vec3f {
  let c0 = M[0].xyz; let c1 = M[1].xyz; let c2 = M[2].xyz;
  let r = cross(c1, c2) * n.x + cross(c2, c0) * n.y + cross(c0, c1) * n.z;
  return normalize(r) * sign(dot(c0, cross(c1, c2)));
}

fn baseOut(v: VIn) -> VOut {
  let M = instMat(v);
  var o: VOut;
  let wp = M * vec4f(v.pos, 1.0);
  o.clip = F.viewProj * wp; o.wp = wp.xyz; o.wn = nrmMat(M, v.nrm);
  o.col = v.col * v.icol; o.extra = v.extra; o.uv = v.uv;
  return o;
}
// fish wake sampled at a world point: radial push beside the body + trailing vortex street behind
fn lfWake(wp: vec3f, t: f32) -> vec3f {
  var f = vec3f(0.0);
  for (var i = 0u; i < 12u; i = i + 1u) {
    let a = F.wakeA[i]; let b = F.wakeB[i];
    if (b.w < 0.03) { continue; }
    let r = wp - a.xyz;
    if (dot(r, r) > 16.0) { continue; }
    let along = dot(r, b.xyz);
    let perp = r - b.xyz * along;
    let q = length(perp);
    let R = 0.42 + 1.05 * a.w;
    let str = min(b.w / 0.75, 1.5);
    let side = normalize(cross(b.xyz, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-4, 0.0, 0.0));
    let pd = perp / max(q, 1e-3);
    let nearG = exp(-(q * q) / (R * R)) * exp(-max(along, 0.0) * max(along, 0.0) / (R * R));
    f += pd * (str * 0.95 * nearG);
    let behind = 1.0 - smoothstep(-0.30, 0.20, along);
    let Lw = 1.15 + 1.0 * R + 0.5 * str;
    let Rw = R * (0.85 + 0.45 * max(-along, 0.0));
    let g2 = exp(-(q * q) / (Rw * Rw)) * exp(along / Lw) * behind;
    let ph = along * 5.2 - t * (4.2 + 2.8 * str) + f32(i) * 1.9;
    f += side * (str * 1.05 * sin(ph) * g2);
    f += pd * (str * 0.45 * cos(ph) * g2);
  }
  return f;
}
@vertex fn vs_static(v: VIn) -> VOut { return baseOut(v); }
@vertex fn vs_shell(v: VIn) -> VOut {
  var o = baseOut(v);
  let wp = vec4f(v.pos + v.nrm * (v.ipar.x * v.ipar.y), 1.0);
  o.clip = F.viewProj * wp; o.wp = wp.xyz;
  o.extra = vec4f(v.extra.x, v.ipar.x, v.ipar.z, 0.0);   // moss, which shell layer, strand frequency
  return o;
}
@vertex fn vs_leaf(v: VIn) -> VOut {
  var o = baseOut(v);
  let lf = v.pos.z * v.pos.z * v.ipar.x;
  var p = v.pos;
  p.y += sin(F.camPos.w * 1.25 + v.ipar.y) * 0.085 * lf;
  p.x += sin(F.camPos.w * 0.85 + v.ipar.y * 1.7) * 0.045 * lf;
  let M = instMat(v);
  let w0 = M * vec4f(v.pos, 1.0);
  let fl = lfWake(w0.xyz, F.camPos.w);
  let c0 = M[0].xyz; let c1 = M[1].xyz;
  p.x += dot(fl, c0) / dot(c0, c0) * (lf * 0.10);
  p.y += dot(fl, c1) / dot(c1, c1) * (lf * 0.10);
  let wp = M * vec4f(p, 1.0);
  o.clip = F.viewProj * wp; o.wp = wp.xyz;
  return o;
}
@vertex fn vs_fish(v: VIn) -> VOut {
  var o = baseOut(v);
  var p = v.pos;
  let bodyT = clamp(0.5 - p.z, 0.0, 1.0);
  let kTail = smoothstep(0.18, 1.0, bodyT);
  p.x += sin(v.ipar.x - bodyT * 5.4) * (0.010 + 0.092 * kTail) * v.ipar.y;
  p.x += sin(v.ipar.x * 1.9 - p.z * 9.0) * 0.011 * v.extra.y * v.ipar.y;
  p.x += v.ipar.z * p.z * p.z;
  let wp = instMat(v) * vec4f(p, 1.0);
  o.clip = F.viewProj * wp; o.wp = wp.xyz;
  return o;
}

// everything a surface gets before the ray tracer adds shadow, occlusion and reflection
fn shadeSurface(P: vec3f, N: vec3f, V: vec3f, albedo: vec3f, rough: f32, moss: f32, wet: f32, caus: f32, sheen: f32, cls: f32) -> GOut {
  let L = -F.sunDir.xyz;
  let cone = sunCone(P);
  let ndl = max(dot(N, L), 0.0);
  let shf = shaft(P);
  var sun = albedo * F.sunCol.rgb * (ndl * cone / PI);
  sun += F.sunCol.rgb * specGGX(N, V, L, rough, 0.04) * cone;
  sun += albedo * vec3f(0.95, 1.0, 0.72) * min(kCaustic(P), 1.0) * shf * caus;
  var amb = albedo * ambientIrr(N, P) / PI;
  let rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.4);
  let rk = vec3f(0.85, 1.0, 0.55) * rim * 1.8 * moss;
  sun += sun * rk; amb += amb * rk;
  let R = reflect(-V, N);
  let Fw = 0.04 + 0.96 * pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 5.0);
  let Ew = vec3f(1.30, 1.36, 0.98) * pow(clamp(R.y, 0.0, 1.0), 3.0) * (0.2 + 1.6 * shf) + vec3f(0.80, 0.66, 0.38) * pow(clamp(-R.y, 0.0, 1.0), 1.5) * 0.5 + vec3f(0.03, 0.085, 0.04) * (1.0 - abs(R.y));
  amb += Ew * Fw * wet * sheen;
  var o: GOut;
  o.amb = vec4f(amb, cls); o.sun = vec4f(sun, 0.0); o.nrm = vec4f(N * 0.5 + 0.5, rough);
  return o;
}

@fragment fn fs_rock(v: VOut) -> GOut {
  let P = v.wp;
  let toCam = F.camPos.xyz - P; let dist = length(toCam); let V = toCam / dist;
  var N = normalize(v.wn);
  if (dot(N, V) < 0.0) { N = -N; }
  let wn = kNoise(P * 2.3) * 0.62 + kNoise(P * 7.1) * 0.38;
  let strata = sin(P.y * 5.2 + kNoise(P * 0.45) * 6.0);
  var kh = kNoise(P * 3.1) * 0.55 + strata * 0.22;
  let kMoss = clamp(v.extra.x + (kNoise(P * 2.3) - 0.5) * 0.45, 0.0, 1.0);
  let kNear = 1.0 - smoothstep(8.0, 20.0, dist);
  let kFuzz = kNoise(P * 11.0) * 0.6 + kNoise(P * 27.0) * 0.4;
  kh += (kFuzz - 0.5) * 0.6 * kMoss * kNear;
  var albedo = v.col * (1.0 + (kFuzz - 0.5) * 0.45 * kMoss * kNear);
  let kWet = smoothstep(0.50, 0.72, kNoise(P * 1.3 + 7.0)) * (1.0 - kMoss);
  let Wp = vec3f(P.x * 0.8 + P.z * 0.6, P.y, P.z * 0.8 - P.x * 0.6);
  let d1 = textureSample(uDet, uSamp, P.zy * 0.31);
  let d2 = textureSample(uDet, uSamp, Wp.zy * 1.15);
  var tn = (d1.xy * 2.0 - 1.0) + (d2.xy * 2.0 - 1.0) * 0.8;
  tn *= 1.0 - 0.75 * kMoss;
  let kH = d1.b * 0.45 + d2.b * 0.55;
  let kA = 0.5 * (d1.a + d2.a);
  albedo *= mix(0.38, 1.20, kH) * (0.72 + 0.56 * kA);
  // the reference site's own riverbank photograph, tiled over the rock: the walls are
  // roughly planar in zy, so the photo is projected the same way the detail map is, and the
  // tiling is mirrored so it has no seam to give the repetition away
  let kSide = select(0.0, 1.0, P.x > 0.0);
  let kPU = abs(fract(P.zy * 0.16) * 2.0 - 1.0);
  let kPV = vec2f(kSide * 0.5 + kPU.x * 0.5, kPU.y);
  let kPh = textureSample(uPhoto, uSamp, kPV).rgb;
  // the photograph is albedo only (its baked sunlight was divided out), so it modulates the
  // rock by VALUE: the light and shade structure is what makes rock look photographed.
  // Dividing it by one overall mean would tint it - the blue channel of a green riverbank
  // is a fifth of the red - and that cast would compound the rock's own green.
  let kPl = dot(kPh, vec3f(0.2126, 0.7152, 0.0722));
  let kRef = mix(0.27506, 0.27732, kSide);
  let kVal = kPl / kRef;
  let kHue = clamp(kPh / max(kPl, 1e-3), vec3f(0.4), vec3f(1.8));
  let kMod = mix(vec3f(kVal), kVal * kHue, 0.30);
  albedo *= mix(vec3f(1.0), kMod, mix(0.64, 0.82, kSide));
  var rough = mix(0.60, 1.0, wn);
  rough = clamp(rough + (0.5 - kH) * 0.22, 0.08, 1.0);
  rough = mix(rough, 0.46, kWet);
  N = bumpN(P, N, kh, 0.10 * (1.0 - smoothstep(16.0, 32.0, dist)));
  N = normalize(vec3f(N.x, tn.y * 1.5 + N.y, tn.x * 1.5 + N.z));
  return shadeSurface(P, N, V, albedo, rough, kMoss, kWet, 1.0, 0.8, 0.0);
}

@fragment fn fs_sand(v: VOut) -> GOut {
  let P = v.wp;
  let toCam = F.camPos.xyz - P; let dist = length(toCam); let V = toCam / dist;
  var N = normalize(v.wn);
  let wn = kNoise(P * 9.0) * 0.62 + kNoise(P * 31.0) * 0.38;
  let rip = sin((P.x * 0.7 + P.z * 2.4) * 2.6 + kNoise(P * 0.7) * 5.5);
  let kh = rip * 0.5;
  let Wp = vec3f(P.x * 0.8 + P.z * 0.6, P.y, P.z * 0.8 - P.x * 0.6);
  let d1 = textureSample(uDet, uSamp, P.xz * 0.45);
  let d2 = textureSample(uDet, uSamp, Wp.xz * 2.7);
  let tn = (d1.xy * 2.0 - 1.0) + (d2.xy * 2.0 - 1.0) * 0.8;
  let kH = d1.b * 0.45 + d2.b * 0.55;
  let kA = d1.a;
  var albedo = vec3f(0.4824, 0.432, 0.288) * v.col * mix(0.78, 1.08, kH) * (0.72 + 0.56 * kA);
  let rough = clamp(mix(0.90, 1.0, wn) + (0.5 - kH) * 0.22, 0.08, 1.0);
  N = bumpN(P, N, kh, 0.05);
  N = normalize(vec3f(tn.x * 0.9 + N.x, N.y, tn.y * 0.9 + N.z));
  var o = shadeSurface(P, N, V, albedo, rough, 0.0, 0.0, 0.5, 0.0, 0.0);
  let kSpark = smoothstep(0.80, 0.95, kA) * smoothstep(0.35, 0.80, kNoise(P * 9.0 + 3.0)) * shaft(P) * (1.0 - smoothstep(10.0, 22.0, dist));
  o.amb = vec4f(o.amb.rgb + albedo * vec3f(1.0, 0.97, 0.85) * kSpark * 1.6, 0.0);
  return o;
}

// pebbles and the mossy stone: the detail map projected along all three axes
fn fs_tri(v: VOut, mossy: bool) -> GOut {
  let P = v.wp;
  let toCam = F.camPos.xyz - P; let dist = length(toCam); let V = toCam / dist;
  var N = normalize(v.wn);
  if (dot(N, V) < 0.0) { N = -N; }
  let wn = kNoise(P * 3.1) * 0.62 + kNoise(P * 9.7) * 0.38;
  let strata = sin(P.y * 5.2 + kNoise(P * 0.45) * 6.0);
  var kh = kNoise(P * 3.1) * 0.55 + strata * 0.22;
  var kMoss = 0.0;
  if (mossy) {
    kMoss = clamp(v.extra.x + (kNoise(P * 2.3) - 0.5) * 0.45, 0.0, 1.0);
    let kFuzz = kNoise(P * 11.0) * 0.6 + kNoise(P * 27.0) * 0.4;
    kh += (kFuzz - 0.5) * 0.6 * kMoss;
  }
  let kWet = select(0.45 + 0.55 * smoothstep(0.35, 0.70, kNoise(P * 2.1 + 3.0)), smoothstep(0.50, 0.72, kNoise(P * 1.3 + 7.0)) * (1.0 - kMoss), mossy);
  let Wp = vec3f(P.x * 0.8 + P.z * 0.6, P.y, P.z * 0.8 - P.x * 0.6);
  let s1 = select(2.6, 1.6, mossy); let s2 = select(7.0, 4.5, mossy);
  let AX = textureSample(uDet, uSamp, P.zy * s1); let AY = textureSample(uDet, uSamp, P.xz * s1); let AZ = textureSample(uDet, uSamp, P.xy * s1);
  let BX = textureSample(uDet, uSamp, Wp.zy * s2); let BY = textureSample(uDet, uSamp, Wp.xz * s2); let BZ = textureSample(uDet, uSamp, Wp.xy * s2);
  var bw = pow(abs(N), vec3f(4.0)); bw /= bw.x + bw.y + bw.z;
  let Tx = (AX.xy * 2.0 - 1.0) + (BX.xy * 2.0 - 1.0) * 0.8;
  let Ty = (AY.xy * 2.0 - 1.0) + (BY.xy * 2.0 - 1.0) * 0.8;
  let Tz = (AZ.xy * 2.0 - 1.0) + (BZ.xy * 2.0 - 1.0) * 0.8;
  let kH = mix(mix(AX.b, AY.b, bw.y), AZ.b, bw.z) * 0.45 + mix(mix(BX.b, BY.b, bw.y), BZ.b, bw.z) * 0.55;
  let kA = mix(mix(BX.a, BY.a, bw.y), BZ.a, bw.z);
  var albedo = v.col * mix(0.50, 1.12, kH) * (0.72 + 0.56 * kA);
  var rough = mix(0.42, 0.85, wn);
  rough = clamp(rough + (0.5 - kH) * 0.22, 0.08, 1.0);
  rough = mix(rough, 0.46, kWet);
  N = bumpN(P, N, kh, 0.03);
  let Wx = vec3f(Tx * 1.1 + N.zy, N.x); let Wy = vec3f(Ty * 1.1 + N.xz, N.y); let Wz = vec3f(Tz * 1.1 + N.xy, N.z);
  N = normalize(Wx.zyx * bw.x + Wy.xzy * bw.y + Wz.xyz * bw.z);
  return shadeSurface(P, N, V, albedo, rough, kMoss, kWet, select(0.7, 0.8, mossy), 1.0, 0.0);
}
@fragment fn fs_pebble(v: VOut) -> GOut { return fs_tri(v, false); }
@fragment fn fs_stone(v: VOut) -> GOut { return fs_tri(v, true); }

fn kHash2(p: vec2f) -> vec2f {
  var p3 = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973)); p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}
fn kWorley(p: vec2f) -> vec3f {
  let i = floor(p); let f = fract(p); var d = 8.0; var id = vec2f(0.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let g = vec2f(f32(x), f32(y)); let o = kHash2(i + g); let r = g + o - f; let dd = dot(r, r);
    if (dd < d) { d = dd; id = o; }
  } }
  return vec3f(sqrt(d), id);
}
@fragment fn fs_shell(v: VOut) -> GOut {
  let P = v.wp;
  let toCam = F.camPos.xyz - P; let dist = length(toCam); let V = toCam / dist;
  var N = normalize(v.wn);
  if (dot(N, V) < 0.0) { N = -N; }
  let kMoss = clamp(v.extra.x + (kNoise(P * 2.3) - 0.5) * 0.45, 0.0, 1.0);
  let kReach = mix(1.0, 0.28, smoothstep(7.0, 18.0, dist));
  let kLen = max(kMoss * (0.55 + 0.45 * kNoise(P * 5.3)) * kReach, 0.001);
  let kT = v.extra.y / kLen;
  if (v.extra.x < 0.12 || kMoss < 0.10 || kT > 1.0) { discard; }   // only the moss patches carry fuzz
  let Q = select(P.xz, P.zy, abs(v.wn.x) > 0.55);
  let kw = kWorley(Q * 26.0 * v.extra.z);
  let kStrand = (1.0 - kw.x) * (0.70 + 0.60 * kw.y);
  if (kStrand < kT * 0.84 + 0.10) { discard; }
  var albedo = v.col * mix(0.50, 1.75, kT);
  albedo = mix(albedo, albedo * vec3f(1.20, 1.12, 0.70) + vec3f(0.006, 0.014, 0.0), kT * 0.7);
  var o = shadeSurface(P, N, V, albedo, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
  let kRim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.0);
  let rk = vec3f(0.80, 1.0, 0.50) * kRim * 1.5 * kT;
  o.amb = vec4f(o.amb.rgb + o.amb.rgb * rk, 0.0); o.sun = vec4f(o.sun.rgb + o.sun.rgb * rk, 0.0);
  return o;
}

@fragment fn fs_leaf(v: VOut) -> GOut {
  let P = v.wp;
  let V = normalize(F.camPos.xyz - P);
  var N = normalize(v.wn);
  if (dot(N, V) < 0.0) { N = -N; }
  let lv = abs(v.extra.x - 0.5) * 2.0;
  let mid = smoothstep(0.18, 0.0, lv);
  let vein = smoothstep(0.24, 0.0, abs(fract(v.extra.y * 6.0 - lv * 1.6) - 0.5)) * (1.0 - smoothstep(0.55, 1.0, lv));
  let albedo = v.col * (1.0 - 0.26 * mid - 0.10 * vein) * (0.86 + 0.22 * v.extra.y);
  var o = shadeSurface(P, N, V, albedo, 0.55, 0.0, 0.0, 0.0, 0.0, 2.0);
  // leaves glow when the light is behind them
  let back = max(dot(-N, -F.sunDir.xyz), 0.0) * sunCone(P);
  o.sun = vec4f(o.sun.rgb + albedo * F.sunCol.rgb * vec3f(1.05, 1.04, 0.55) * back * 0.8 / PI, 0.0);
  o.amb = vec4f(o.amb.rgb + albedo * vec3f(0.02, 0.06, 0.01), 2.0);
  return o;
}

fn perturb(N: vec3f, P: vec3f, uv: vec2f, tn: vec3f) -> vec3f {
  let dp1 = dpdx(P); let dp2 = dpdy(P); let duv1 = dpdx(uv); let duv2 = dpdy(uv);
  let dp2perp = cross(dp2, N); let dp1perp = cross(N, dp1);
  let T = dp2perp * duv1.x + dp1perp * duv2.x; let B = dp2perp * duv1.y + dp1perp * duv2.y;
  let invmax = inverseSqrt(max(dot(T, T), dot(B, B)));
  return normalize(T * (tn.x * invmax) + B * (tn.y * invmax) + N * tn.z);
}
@fragment fn fs_fish(v: VOut) -> GOut {
  // the real fish material: base colour (sRGB), tangent-space normal, roughness (G channel)
  // every sample happens before the discard, so the derivatives perturb() takes stay uniform
  let base = textureSample(uTex0, uSamp, v.uv);
  let nrmT = textureSample(uTex1, uSamp, v.uv).xyz * 2.0 - 1.0;
  let orm = textureSample(uTex2, uSamp, v.uv);
  let P = v.wp;
  let V = normalize(F.camPos.xyz - P);
  var N = normalize(v.wn);
  if (dot(N, V) < 0.0) { N = -N; }
  N = perturb(N, P, v.uv, vec3f(nrmT.x, -nrmT.y, nrmT.z));
  var albedo = base.rgb * v.col;
  let fSatL = dot(albedo, vec3f(0.2126, 0.7152, 0.0722));
  albedo = max(mix(vec3f(fSatL), albedo, 1.28), vec3f(0.0));
  albedo = mix(albedo, albedo * 1.10 + 0.012, v.extra.y);
  let rough = clamp(orm.g * 0.9, 0.08, 1.0);
  var o = shadeSurface(P, N, V, albedo, rough, 0.0, 0.0, 0.0, 0.0, 0.0);
  let R = reflect(-V, N);
  let shf = 1.0 - smoothstep(2.2, 8.5, length(vec2f(P.x, (P.z - POOLZ) * 0.75)));
  let kF = 0.04 + 0.96 * pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 5.0);
  let kEnv = vec3f(1.05, 1.18, 1.05) * pow(clamp(R.y, 0.0, 1.0), 4.0) * (0.22 + 1.3 * shf) + vec3f(0.70, 0.58, 0.34) * pow(clamp(-R.y, 0.0, 1.0), 2.0) * (0.12 + 0.45 * shf) + vec3f(0.020, 0.060, 0.060) * (1.0 - abs(R.y));
  let glint = pow(clamp(dot(R, -F.sunDir.xyz), 0.0, 1.0), 50.0) * shf;
  var amb = o.amb.rgb + albedo * 0.08 + min(kEnv * kF, vec3f(0.5));
  var sun = o.sun.rgb + vec3f(1.2, 1.2, 1.05) * glint * 0.30;
  let cap = albedo * 1.7 + 0.05;
  sun = cap * (1.0 - exp(-sun / cap));   // soft caps: no white-hot fish next to a point light
  sun = sun / (1.0 + sun * 1.8);
  o.amb = vec4f(amb, 0.0); o.sun = vec4f(sun, 0.0);
  // the rebuilt assets bake their fin translucency into the map's alpha (0.3 at the fin tips):
  // a G-buffer cannot blend, so the fins are kept whole here and read a little heavier than in
  // the WebGL path, which does blend them
  if (base.a < 0.05) { discard; }
  return o;
}

@fragment fn fs_pellet(v: VOut) -> GOut {
  let P = v.wp;
  let V = normalize(F.camPos.xyz - P);
  var N = normalize(v.wn);
  if (dot(N, V) < 0.0) { N = -N; }
  return shadeSurface(P, N, V, vec3f(0.69, 0.22, 0.04), 0.9, 0.0, 0.0, 0.0, 0.0, 0.0);
}

fn kH(p: vec2f) -> f32 {
  let t = F.camPos.w;
  var h = kNoise(vec3f(p * 1.1 + vec2f(t * 0.11, t * 0.07), t * 0.05)) * 0.60
       + kNoise(vec3f(p * 2.9 - vec2f(t * 0.14, t * 0.05), 4.0 + t * 0.08)) * 0.28
       + kNoise(vec3f(p * 6.7 + vec2f(t * 0.22, -t * 0.17), 9.0)) * 0.12;
  for (var i = 0u; i < 12u; i = i + 1u) {
    let a = F.wakeA[i]; let b = F.wakeB[i];
    if (b.w < 0.03) { continue; }
    let d = p - a.xz; let q = length(d);
    let dy = a.y - F.sunCol.w;
    let up = exp(-(dy * dy) / 6.0);
    let amp = min(b.w / 0.75, 1.5) * up;
    let R = 0.9 + 0.9 * a.w;
    h += amp * sin(q * 6.5 - t * (5.0 + 2.2 * b.w) + f32(i) * 1.9) * exp(-(q * q) / (R * R)) * 0.14;
  }
  return h;
}
// the water surface only writes its rippled normal: the ray tracer decides what it shows (mirror or sky)
@fragment fn fs_water(v: VOut) -> GOut {
  let p = v.wp.xz; let e = 0.06;
  let h0 = kH(p); let hx = kH(p + vec2f(e, 0.0)); let hz = kH(p + vec2f(0.0, e));
  let n = normalize(vec3f(-(hx - h0) / e * 0.55, -1.0, -(hz - h0) / e * 0.55));
  var o: GOut; o.amb = vec4f(0.0, 0.0, 0.0, 1.0); o.sun = vec4f(0.0); o.nrm = vec4f(n * 0.5 + 0.5, 0.0);
  return o;
}

// ---- the reference site's goldfish, ported from the GLSL in src/refish.js ----
// The mesh is authored with its length on +x (nose at +0.5), back on +y, thickness on z.  The school
// swims nose-first along +z, so the model's (x, y, z) becomes (-z, y, x) -- a rotation, not a mirror.
fn vHash2(p: vec2f) -> f32 { var p3 = fract(vec3f(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
fn vNoise2(p: vec2f) -> f32 {
  let i = floor(p); var f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(vHash2(i), vHash2(i + vec2f(1.0, 0.0)), f.x), mix(vHash2(i + vec2f(0.0, 1.0)), vHash2(i + vec2f(1.0, 1.0)), f.x), f.y);
}
fn s2l(c: vec3f) -> vec3f { return pow(c, vec3f(2.2)); }
fn rBend(p0: vec3f, beat: f32, amp: f32, bend: f32) -> vec3f {
  var p = p0;
  let s = max(0.0, 0.09 - p.x);
  let phase = beat - 3.65 * s;
  let pw = clamp(amp, 0.0, 1.0);
  let flex = 0.117 + 0.173 * pw;
  let side = s * (0.36 + 0.48 * s) * flex * sin(phase);
  let turn = bend * s * s * 0.33;
  var theta = flex * (0.36 + s) * sin(phase) - s * (0.36 + 0.45 * s) * 3.65 * flex * cos(phase) + 0.66 * bend * s;
  theta = clamp(theta, -0.96, 0.96);
  p.x += 0.48 * s * (turn * turn + 0.29 * flex * flex) + p.z * sin(theta);
  p.z = cos(theta) * p.z + side + turn;
  let breath = sin(F.camPos.w * 5.7 + beat * 0.18);
  let face = smoothstep(0.43, 0.49, p.x);
  p.z *= 1.0 + (0.013 + 0.015 * breath) * exp(-240.0 * (p.x - 0.21) * (p.x - 0.21));
  p.y -= face * (1.0 - smoothstep(-0.012, 0.003, p.y)) * (0.003 * (1.0 + breath));
  p.x += face * (0.003 * breath);
  return p;
}
fn rOurs(p: vec3f) -> vec3f { return vec3f(-p.z, p.y, p.x); }

@vertex fn vs_refish(v: VIn) -> VOut {
  var o: VOut;
  let p = rBend(v.pos, v.ipar.x, v.ipar.y, v.ipar.z);
  let M = instMat(v);
  let q = rOurs(p);
  let wp = M * vec4f(q, 1.0);
  o.clip = F.viewProj * wp; o.wp = wp.xyz;
  o.wn = nrmMat(M, rOurs(v.nrm));
  o.col = vec3f(v.pos.x, v.pos.y, v.icol.x);        // local position for the nacre's masks + the per-fish seed
  o.extra = vec4f(v.extra.x, v.ipar.w, 0.0, 0.0);   // eye flag, colour way
  o.uv = v.uv;
  return o;
}

@fragment fn fs_refish(v: VOut) -> GOut {
  let P = v.wp;
  let V = normalize(F.camPos.xyz - P);
  var N = normalize(v.wn);
  if (dot(N, V) < 0.0) { N = -N; }
  let lx = v.col.x; let ly = v.col.y; let seed = v.col.z * 13.0;
  let variant = v.extra.y;
  let base = textureSample(uTex0, uSamp, v.uv).rgb;
  var albedo = base;
  var rough = 0.18;   // glossier: the sunlight glints off the scales
  if (v.extra.x > 0.5) {
    // the procedural eye of the reference: a radial iris, a dark lens, a wet highlight
    let q = (v.uv - 0.5) * 2.0;
    let r = length(q);
    let lens = 1.0 - smoothstep(0.522, 0.604, r);
    let ring = sin(58.0 * atan2(q.y, q.x)) * 0.077 + vNoise2(q * 18.0) * 0.29;
    var iris = mix(vec3f(0.28, 0.072, 0.012), vec3f(1.0, 0.616, 0.195), clamp(ring + 0.35 - 0.36 * q.y, 0.0, 1.0));
    iris += vec3f(0.34, 0.24, 0.10) * exp(-500.0 * (r - 0.596) * (r - 0.596));
    iris *= 1.0 - 0.6 * smoothstep(0.72, 0.96, r);
    var eye = mix(iris, vec3f(0.021, 0.013, 0.017), lens);
    eye += vec3f(0.098, 0.132, 0.17) * smoothstep(0.04, 0.36, q.y) * lens;
    albedo = s2l(eye);
    rough = 0.08;
  } else {
    // the reference's four colour ways: plain orange, red-and-white, pale gold, scarlet
    let shine = dot(base, vec3f(0.36, 0.50, 0.14));
    let pigment = max(0.0, base.r - 0.57 * base.b);
    let map = vec2f(lx, ly);
    let stipple = vNoise2(map * 55.0 + seed);
    let dapple = vNoise2(map * 6.0 + seed) + 0.3 * vNoise2(map * 13.0) + 0.14 * stipple;
    let pearl = vec3f(1.0, 0.984, 0.94) * (0.099 + 0.914 * shine) + vec3f(0.049, 0.086, 0.102);
    if (variant > 0.5 && variant < 1.5) {
      let mask = smoothstep(0.629, 0.707, dapple + 0.29 * smoothstep(0.26, 0.39, map.x) + 0.25 * map.y);
      albedo = mix(pearl, base * vec3f(1.0, 0.73, 0.76), mask);
    } else if (variant > 1.5 && variant < 2.5) {
      albedo = mix(vec3f(base.r, base.g * 1.2 + 0.122 * pigment, base.b + 0.115), pearl, 0.27);
    } else if (variant > 2.5) {
      albedo = base * vec3f(1.02, 0.65, 0.75);
      albedo = mix(albedo, pearl, 0.8 * smoothstep(0.78, 0.95, dapple - 0.39 * map.y));
    }
    let dorsal = smoothstep(0.835, 0.994, N.y) * smoothstep(0.035, 0.165, ly);
    let breaks = vNoise2(vec2f(lx * 31.0, ly * 28.0) + seed);
    albedo = mix(albedo, albedo * 0.65 + vec3f(0.33, 0.158, 0.04) * (0.76 + breaks * 0.38), dorsal);
    // the pale root of the tail
    let root = 1.0 - smoothstep(-0.502, -0.449, lx);
    var cbase = vec3f(0.93, 0.29, 0.043);
    if ((variant > 0.5 && variant < 1.5) || variant > 2.5) { cbase = vec3f(0.928, 0.18, 0.041); }
    albedo = mix(albedo, s2l(cbase), root * 0.79);
  }
  var o = shadeSurface(P, N, V, albedo, rough, 0.0, 0.0, 0.30, 0.0, 0.0);
  // the reference lights its fish with a floor, so they glow in dark water; the tracer's ambient alone
  // left them muddy brown.  Same idea, a third of the way: albedo * 0.24 on top of the ambient term.
  o.amb = vec4f(o.amb.rgb + albedo * 0.24, 0.0);
  return o;
}

fn vBandInt(x: f32, w: f32) -> f32 { let xx = x + w * 0.5; return floor(xx) * w + min(fract(xx), w); }
fn vFinBand(x: f32, w: f32, foot: f32) -> f32 { let dx = max(0.052, foot); return (vBandInt(x + 0.5 * dx, w) - vBandInt(x - 0.5 * dx, w)) / dx; }

@vertex fn vs_reffin(v: VIn) -> VOut {
  var o: VOut;
  let r = v.uv.x; let s = v.uv.y;
  let ft = v.extra.x; let side = v.extra.y;
  var p = v.pos;
  let beat = v.ipar.x - 1.55 * r;
  let drift = 2.13 * F.camPos.w + 0.64 * v.ipar.x;
  let pw = clamp(v.ipar.y, 0.0, 1.0);
  if (ft < 0.5) {
    let sweep = sin(beat - 0.7 + 0.9 * s);
    let wave = sin(1.6 * beat - 1.0 * r + 7.5 * s + 0.55 * side);
    let veil = r * r * (0.74 + pw * 0.26);
    p.z += veil * (0.036 * wave + side * 0.033 * sweep + 0.023 * sin(drift - r * 4.1));
    p.y += veil * (0.024 * sweep - 0.013 * side * wave + 0.012 * sin(drift - r * 3.0 + s * 6.0));
    p.x += veil * (0.014 * wave + 0.03 * abs(v.ipar.z));
    p.y += r * (0.04 - p.y) * (0.105 + 0.12 * cos(beat) * pw);
  } else if (ft < 1.5) {
    p.z += r * (0.011 * sin(beat - 2.5 * s) + 0.019 * v.ipar.z);
    p.y -= r * (0.003 + 0.014 * pw) * (1.0 - s);
  } else if (ft < 2.5) {
    let stroke = drift + 0.95 * v.ipar.x - 1.27 * r + side * 0.44;
    let spread = (0.39 - 0.09 * pw) * sin(stroke) + side * 0.26 * v.ipar.z;
    let swing = 0.27 * cos(stroke - 0.41) - 0.16 * pw;
    var vv = vec2f(p.x - 0.214, p.z * side - 0.106);
    let cs = cos(spread); let sn = sin(spread);
    vv = vec2f(cs * vv.x - sn * vv.y, sn * vv.x + cs * vv.y);
    p.z = side * (0.106 + vv.y);
    let q = vec2f(vv.x, p.y + 0.101);
    let c2 = cos(swing); let s2 = sin(swing);
    p.xy = vec2f(0.214, -0.101) + vec2f(c2 * q.x - s2 * q.y, s2 * q.x + c2 * q.y);
    p.y += 0.011 * r * r * sin(stroke + 4.0 * s);
  } else {
    p.z += r * (0.017 * sin(beat + side - s) + side * 0.018 * cos(drift - r));
    p.y += r * (0.011 * cos(beat) + 0.013 * pw);
  }
  let q2 = rOurs(rBend(p, v.ipar.x, v.ipar.y, v.ipar.z));
  let M = instMat(v);
  let wp = M * vec4f(q2, 1.0);
  o.clip = F.viewProj * wp; o.wp = wp.xyz;
  o.wn = vec3f(0.0, 1.0, 0.0);
  o.col = vec3f(0.0, 0.0, v.icol.x);
  o.extra = vec4f(ft, side, v.extra.z, v.ipar.w);
  o.uv = v.uv;
  return o;
}

@fragment fn fs_reffin(v: VOut) -> GOut {
  let r = v.uv.x; let s = v.uv.y;
  let ft = v.extra.x; let side = v.extra.y; let cnt = v.extra.z; let variant = v.extra.w;
  let isTail = 1.0 - step(0.5, ft);
  let isDorsal = 1.0 - step(0.5, abs(ft - 1.0));
  let cell = s * cnt + 0.04 * sin(s * 13.0 + r * 1.6) + 0.032 * sin(r * 6.1 - s * 25.0);
  let split = 0.245 * smoothstep(0.32, 0.78, r + 0.065 * sin(22.0 * s));
  let dx = fwidth(cell);
  let thickness = mix(0.18, 0.057, r);
  let rays = min(1.0, vFinBand(cell - split, thickness, dx) + vFinBand(cell + split, thickness, dx));
  let threads = vFinBand(cell * 4.0 + 0.33 * r, 0.12, dx * 4.0);
  let leading = min(s, mix(1.0, 1.0 - s, isTail));
  let spine = 1.0 - smoothstep(0.002, 0.017 + min(0.02, fwidth(s) * 0.5), leading);
  let rib = min(1.0, rays * 0.82 + threads * 0.23 + spine * 0.72);
  let fringe = 0.083 * sin(25.0 * s + 1.9 * r + side) + 0.051 * sin(46.0 * s - r * 3.0) * exp(-dx) + 0.027 * sin(16.0 * cell) * exp(-4.0 * dx);
  let redWhite = 1.0 - step(0.35, abs(variant - 1.0));
  let pale = 1.0 - step(0.35, abs(variant - 2.0));
  let scarlet = step(2.5, variant);
  let edge = r + fringe + 0.12 * redWhite - 0.1 * isDorsal - 0.11 * isTail;
  let clear = smoothstep(0.39, 0.94, edge - rib * 0.095);
  var base = mix(vec3f(0.92, 0.245, 0.021), vec3f(1.0, 0.455, 0.042), smoothstep(0.08, 0.70, r));
  base = mix(base, vec3f(0.99, 0.72, 0.29), pale * 0.77);
  base = mix(base, vec3f(0.91, 0.145, 0.048), scarlet * 0.76 + redWhite * 0.84);
  let film = mix(base, vec3f(1.0, 0.912, 0.789), clear);
  let bone = mix(vec3f(1.0, 0.69, 0.224), vec3f(1.0, 0.983, 0.922), clear + 0.14 * pale);
  let folds = 0.53 * sin(39.0 * s + 2.3 * r) + 0.27 * sin(72.0 * s - 3.2 * r) + 0.2 * sin(24.0 * s + 3.0 * r);
  let marbling = vNoise2(vec2f(s * 45.0, r * 6.0)) - 0.5;
  var color = mix(film, bone, rib * (0.68 + 0.11 * folds + 0.13 * marbling));
  color *= 1.0 + 0.076 * folds + 0.08 * marbling;
  var alpha = mix(0.83, 0.28, smoothstep(0.08, 1.0, r)) + 0.33 * rib;
  alpha -= clear * 0.12 + isTail * 0.081;
  alpha += (0.106 * folds + 0.09 * marbling) * r;
  alpha *= 1.0 - 0.21 * smoothstep(0.966, 1.0, r);
  // the G-buffer has no blending: cut the thin clear margin away instead
  if (alpha < 0.34) { discard; }
  let P = v.wp;
  let V = normalize(F.camPos.xyz - P);
  var N = normalize(cross(dpdx(v.wp), dpdy(v.wp)));
  if (dot(N, V) < 0.0) { N = -N; }
  return shadeSurface(P, N, V, s2l(color), 0.55, 0.0, 0.0, 0.30, 0.0, 0.0);
}
`;

// ---- the ray tracer: BVH traversal over the static scene and over every fish ----
export var TRACE = `
struct Node { bmin: vec3f, a: f32, bmax: vec3f, b: f32 };
struct Tri { v0: vec3f, mat: f32, e1: vec3f, pad0: f32, e2: vec3f, pad1: f32, col: vec3f, pad2: f32, uv0: vec2f, uv1: vec2f, uv2: vec2f, pad3: vec2f };
struct Inst { inv: mat4x4f, c: vec4f, root: vec4f };
struct Hit { t: f32, tri: i32, inst: i32, u: f32, v: f32 };
// @@LIGHTING@@

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> tris: array<Tri>;
@group(0) @binding(3) var<storage, read> insts: array<Inst>;
@group(0) @binding(4) var tDepth: texture_depth_2d;
@group(0) @binding(5) var tNrm: texture_2d<f32>;
@group(0) @binding(6) var tAmb: texture_2d<f32>;
@group(0) @binding(7) var tAux: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(8) var tRefl: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var<storage, read> bubs: array<vec4f>;          // 2 vec4 per bubble: (xyz, r), (shape, alpha, seed, 0)
@group(0) @binding(10) var tBub: texture_storage_2d<rgba16float, write>;

fn ign(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }
fn cosDir(N: vec3f, u1: f32, u2: f32) -> vec3f {
  let r = sqrt(u1); let a = 6.2831853 * u2;
  let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(N.x) > 0.9);
  let T = normalize(cross(up, N)); let B = cross(N, T);
  return normalize(T * (r * cos(a)) + B * (r * sin(a)) + N * sqrt(max(0.0, 1.0 - u1)));
}

fn triTest(ti: u32, ro: vec3f, rd: vec3f, tmax: f32, h: ptr<function, Hit>) -> bool {
  let t = tris[ti];
  let p = cross(rd, t.e2);
  let det = dot(t.e1, p);
  if (abs(det) < 1e-12) { return false; }
  let inv = 1.0 / det;
  let s = ro - t.v0;
  let u = dot(s, p) * inv;
  if (u < 0.0 || u > 1.0) { return false; }
  let q = cross(s, t.e1);
  let v = dot(rd, q) * inv;
  if (v < 0.0 || u + v > 1.0) { return false; }
  let tt = dot(t.e2, q) * inv;
  if (tt > 1e-4 && tt < tmax) { (*h).t = tt; (*h).tri = i32(ti); (*h).u = u; (*h).v = v; return true; }
  return false;
}

// stack-based traversal, near child first; a hit in anyHit mode is reported with tri = -2
fn traceBVH(root: u32, ro: vec3f, rd: vec3f, tmax: f32, anyHit: bool) -> Hit {
  var h: Hit; h.t = tmax; h.tri = -1; h.inst = -1; h.u = 0.0; h.v = 0.0;
  let inv = 1.0 / select(rd, vec3f(1e-8), abs(rd) < vec3f(1e-8));
  var stack: array<u32, 48>;
  var sp = 0;
  var node = root;
  loop {
    let n = nodes[node];
    let t0 = (n.bmin - ro) * inv; let t1 = (n.bmax - ro) * inv;
    let tsm = min(t0, t1); let tbg = max(t0, t1);
    let tn = max(max(tsm.x, tsm.y), max(tsm.z, 0.0));
    let tf = min(min(tbg.x, tbg.y), min(tbg.z, h.t));
    if (tn <= tf) {
      if (n.b > 0.0) {
        let first = u32(n.a); let cnt = u32(n.b);
        for (var i = 0u; i < cnt; i++) {
          if (triTest(first + i, ro, rd, h.t, &h) && anyHit) { h.tri = -2; return h; }
        }
      } else {
        let axis = i32(-n.b) - 1;
        let right = u32(n.a);
        let left = node + 1u;
        var nearN = left; var farN = right;
        if (rd[axis] < 0.0) { nearN = right; farN = left; }
        stack[sp] = farN; sp += 1;
        node = nearN;
        continue;
      }
    }
    if (sp == 0) { break; }
    sp -= 1; node = stack[sp];
  }
  return h;
}

fn traceAll(ro: vec3f, rd: vec3f, tmax: f32, anyHit: bool) -> Hit {
  var h = traceBVH(0u, ro, rd, tmax, anyHit);
  if (anyHit && h.tri == -2) { return h; }
  let n = u32(F.misc.w);
  for (var i = 0u; i < n; i++) {
    let I = insts[i];
    let oc = ro - I.c.xyz;
    let b = dot(oc, rd);
    let disc = b * b - (dot(oc, oc) - I.c.w * I.c.w);
    if (disc < 0.0) { continue; }
    let sq = sqrt(disc);
    if (-b + sq < 0.0 || -b - sq > h.t) { continue; }
    let lo = (I.inv * vec4f(ro, 1.0)).xyz;
    let ld = (I.inv * vec4f(rd, 0.0)).xyz;
    let lh = traceBVH(u32(I.root.x), lo, ld, h.t, anyHit);
    if (anyHit) { if (lh.tri == -2) { h.t = lh.t; h.tri = -2; return h; } }
    else if (lh.tri >= 0 && lh.t < h.t) { h = lh; h.inst = i32(i); }
  }
  return h;
}

// what a reflected ray sees: flat-shaded surface, the sun, the ambient, then the water between
fn shadeHit(h: Hit, ro: vec3f, rd: vec3f, fogc: vec3f) -> vec3f {
  let t = tris[h.tri];
  var N = normalize(cross(t.e1, t.e2));
  if (dot(N, rd) > 0.0) { N = -N; }
  let P = ro + rd * h.t;
  var ndl = max(dot(N, -F.sunDir.xyz), 0.0);
  if (t.mat > 3.5 && t.mat < 4.5) { ndl = max(ndl, 0.6 * max(dot(-N, -F.sunDir.xyz), 0.0)); }   // leaves let light through
  var c = t.col * (F.sunCol.rgb * ndl * sunCone(P) * 0.85 / PI + ambientIrr(N, P) / PI);
  return mix(fogc, c, exp(-h.t * h.t * F.fog.w * F.fog.w));
}

// colour of a ray that leaves a bubble and goes off into the tank: real BVH hit, or up through the surface
fn traceColor(ro: vec3f, rd: vec3f) -> vec3f {
  let h = traceAll(ro, rd, 70.0, false);
  if (h.tri >= 0) { return shadeHit(h, ro, rd, F.fog.rgb); }
  if (rd.y > 0.01) {
    let tw = (F.sunCol.w - ro.y) / rd.y;
    let Td = refract(rd, vec3f(0.0, -1.0, 0.0), 1.333);
    if (Td.y > 0.02) { return mix(F.fog.rgb, skyColor(Td), exp(-tw * tw * F.fog.w * F.fog.w)); }
  }
  return F.fog.rgb;
}

// an air bubble: analytic sphere, Snell twice, Fresnel, total internal reflection; the rays it bends are
// traced into the same BVH as everything else, so the window really shows what is behind it, bent.
fn bubbleColor(ro: vec3f, rd: vec3f, tmax: f32) -> vec4f {
  let n = u32(F.absorb.w);
  var best = tmax; var bi = -1; var bcov = 0.0;
  for (var i = 0u; i < n; i = i + 1u) {
    let c = bubs[i * 2u];
    let oc = ro - c.xyz;
    let b = dot(oc, rd);
    let d2 = dot(oc, oc) - b * b;
    let R = c.w;
    let disc = R * R - d2;
    if (disc < 0.0) { continue; }
    let t = -b - sqrt(disc);
    if (t > 0.02 && t < best) {
      let pxw = t / F.proj.z;                                   // world size of one pixel at the bubble
      let cov = clamp((R - sqrt(max(d2, 0.0))) / pxw * 0.5 + 0.5, 0.0, 1.0);
      best = t; bi = i32(i); bcov = cov;
    }
  }
  if (bi < 0) { return vec4f(0.0); }
  let iu = u32(bi);
  let cb = bubs[iu * 2u]; let mb = bubs[iu * 2u + 1u];
  let C = cb.xyz; let R = cb.w;
  let alpha = clamp(mb.y, 0.0, 1.0);
  let P1 = ro + rd * best;
  let n1 = normalize(P1 - C);
  let V = normalize(ro - P1);
  let toSun = -F.sunDir.xyz;
  let lit = 0.16 + 0.84 * shaft(P1) * (0.35 + 0.75 * sunCone(P1));
  // droplets from a burst: small bright beads, not refracting spheres
  if (mb.z >= 1.0) {
    let nhb = max(dot(n1, normalize(toSun + V)), 0.0);
    let bc = vec3f(0.84, 1.0, 0.96) * (0.30 + 0.85 * lit) + vec3f(1.0, 0.97, 0.90) * pow(nhb, 30.0) * 1.2 * lit;
    return vec4f(bc, clamp(bcov * alpha, 0.0, 1.0));
  }
  let cosi = clamp(dot(-rd, n1), 0.0, 1.0);
  var Fr = 0.02 + 0.98 * pow(1.0 - cosi, 5.0);            // Schlick, water -> air (F is the Frame uniform)
  let Rr = reflect(rd, n1);
  let colR = traceColor(P1 + n1 * 0.01, Rr);
  let T1 = refract(rd, n1, 1.33);
  var colT = colR;
  var n2 = n1;
  var T2 = rd; var thru = 0.0;
  if (dot(T1, T1) > 0.25) {
    let chord = -2.0 * dot(P1 - C, T1);
    let P2 = P1 + T1 * chord;
    n2 = normalize(P2 - C);
    T2 = refract(T1, -n2, 0.752);                         // air -> water
    if (dot(T2, T2) > 0.25) { colT = traceColor(P2 + n2 * 0.01, normalize(T2)); thru = 1.0; }
    else { Fr = 1.0; }
  } else { Fr = 1.0; }                                    // total internal reflection at entry: a mirror
  // every term here is a ray: the mirror band is the scene traced along the reflected ray, the window is the
  // scene traced along the ray that went through.  Nothing is painted on.
  var col = mix(colT, colR, Fr);
  col *= exp(-max(best - 5.0, 0.0) * F.absorb.rgb);      // the water between the eye and the bubble
  // the sun: its mirror image on the near wall (a tight dot with a glow), and the sun seen through the bubble
  let Hv = normalize(toSun + V);
  let nh = max(dot(n1, Hv), 0.0);
  var gl = pow(nh, 600.0) * 30.0 + pow(nh, 70.0) * 3.2 + pow(nh, 14.0) * 0.55;
  gl += pow(max(dot(normalize(T2 + vec3f(0.0, 0.0, 1e-4)), toSun), 0.0), 140.0) * 3.0 * thru;
  col += vec3f(1.0, 0.97, 0.88) * gl * (0.30 + 0.70 * lit);
  return vec4f(col, clamp(bcov * alpha, 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn rtMain(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(tAux);
  if (gid.x >= size.x || gid.y >= size.y) { return; }
  let c = vec2i(gid.xy);
  let depth = textureLoad(tDepth, c, 0);
  if (depth >= 0.99999) {
    textureStore(tAux, c, vec4f(1.0, 1.0, 0.0, 1.0)); textureStore(tRefl, c, vec4f(0.0)); textureStore(tBub, c, vec4f(0.0)); return;
  }
  let uv = (vec2f(gid.xy) + 0.5) * F.res.zw;
  let wp4 = F.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  let P = wp4.xyz / wp4.w;
  let bro = F.camPos.xyz;
  let brd = normalize(P - bro);
  let bres = bubbleColor(bro, brd, distance(bro, P));      // bubbles in front of the shaded surface
  let nr = textureLoad(tNrm, c, 0);
  let N = normalize(nr.xyz * 2.0 - 1.0);
  let cls = textureLoad(tAmb, c, 0).a;
  let V = normalize(F.camPos.xyz - P);
  let n1 = ign(vec2f(gid.xy)); let n2 = ign(vec2f(gid.xy) + vec2f(17.0, 31.0)); let n3 = ign(vec2f(gid.xy) + vec2f(59.0, 13.0));
  var aux = vec3f(1.0, 1.0, 0.0);
  var refl = vec3f(0.0);
  let toSun = -F.sunDir.xyz;
  if (cls > 0.5 && cls < 1.5) {
    // the water surface seen from below: a mirror outside Snell's window, the sky inside it
    let cosI = clamp(dot(N, V), 0.0, 1.0);
    let sinT2 = 1.777 * (1.0 - cosI * cosI);
    let trans = 1.0 - smoothstep(0.80, 1.0, sinT2);
    let R = reflect(-V, N);
    // the water under a sunlit sky is not black. A grazing mirror ray runs a long way
    // through the pool before it finds anything, and the light that gets there and back
    // is scattered by the water itself, so the mirror fades into the colour of the
    // sunlight IN the water - the same colour and density the shafts carry - and not
    // into the near-black distance fog, which was a black lid over the tank.
    let mc = F.vol.rgb * F.vol.w;
    var env = mc;
    let hr = traceAll(P + N * 0.02, R, 70.0, false);
    if (hr.tri >= 0) { env = shadeHit(hr, P, R, mc); }
    // the lit pool has no surface of its own to be mirrored: add its glow along the reflected ray,
    // the way the WebGL water shader does, or the surface reads as a black lid over the tank
    let ax = vec2f(0.0, POOLZ) - P.xz;
    let sg = clamp(dot(ax, R.xz) / max(dot(R.xz, R.xz), 1e-4), 0.0, 30.0);
    let clg = P.xz + R.xz * sg - vec2f(0.0, POOLZ);
    env += vec3f(0.55, 0.62, 0.50) * exp(-dot(clg, clg) / 3.2) * 0.10 * exp(-sg * 0.04);
    let Td = refract(-V, N, 1.333);
    var sky = vec3f(0.0);
    if (Td.y > 0.02) { sky = skyColor(Td); }
    refl = mix(env, sky, trans);
    aux = vec3f(1.0, 1.0, 1.0);
  } else {
    // sun shadow: one ray per pixel into a small cone, so the edge of every shadow is soft after the blur
    let sd = normalize(toSun + (vec3f(n1, n2, n3) - 0.5) * 0.03);
    let hs = traceAll(P + N * 0.02 + toSun * 0.02, sd, 90.0, true);
    if (hs.tri != -1) { aux.x = 0.0; }
    // ambient occlusion: one cosine-weighted ray, short range
    if (F.misc.y > 0.5) {
      let d = cosDir(N, n1, n2);
      let ha = traceAll(P + N * 0.03, d, F.misc.x, true);
      aux.y = select(1.0, pow(clamp(ha.t / F.misc.x, 0.0, 1.0), 1.5), ha.tri != -1);
    }
    // reflection: a real ray for anything glossy enough to show one
    if (F.misc.z > 0.5 && nr.w < 0.62) {
      let R = reflect(-V, N);
      let rj = normalize(R + (vec3f(n2, n3, n1) - 0.5) * nr.w * nr.w * 1.3);
      var col = F.fog.rgb;
      let hr = traceAll(P + N * 0.02, rj, 70.0, false);
      if (hr.tri >= 0) { col = shadeHit(hr, P, rj, F.fog.rgb); }
      else if (rj.y > 0.01) {
        let tw = (F.sunCol.w - P.y) / rj.y;
        let Td = refract(rj, vec3f(0.0, -1.0, 0.0), 1.333);
        if (Td.y > 0.02) { col = mix(F.fog.rgb, skyColor(Td), exp(-tw * tw * F.fog.w * F.fog.w)); }
      }
      let Fw = 0.04 + 0.96 * pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 5.0);
      let gloss = 1.0 - nr.w;
      aux.z = clamp(Fw * gloss * gloss * 1.5, 0.0, 1.0);
      refl = col;
    }
  }
  textureStore(tAux, c, vec4f(aux, 1.0));
  textureStore(tRefl, c, vec4f(refl, 1.0));
  textureStore(tBub, c, bres);
}
`;

// ---- volumetric light: ray-marched, with a real shadow ray at every step ----
export var VOLUME = `
struct Node { bmin: vec3f, a: f32, bmax: vec3f, b: f32 };
struct Tri { v0: vec3f, mat: f32, e1: vec3f, pad0: f32, e2: vec3f, pad1: f32, col: vec3f, pad2: f32, uv0: vec2f, uv1: vec2f, uv2: vec2f, pad3: vec2f };
struct Inst { inv: mat4x4f, c: vec4f, root: vec4f };
struct Hit { t: f32, tri: i32, inst: i32, u: f32, v: f32 };
// @@LIGHTING@@

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> tris: array<Tri>;
@group(0) @binding(3) var<storage, read> insts: array<Inst>;
@group(0) @binding(4) var tDepth: texture_depth_2d;
@group(0) @binding(5) var tNoise: texture_3d<f32>;
@group(0) @binding(6) var uSamp: sampler;
@group(0) @binding(7) var tVol: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var tDust: texture_3d<f32>;      // suspended sediment: r = silt, g = sand

fn ign(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }

fn triTest(ti: u32, ro: vec3f, rd: vec3f, tmax: f32, h: ptr<function, Hit>) -> bool {
  let t = tris[ti];
  let p = cross(rd, t.e2);
  let det = dot(t.e1, p);
  if (abs(det) < 1e-12) { return false; }
  let inv = 1.0 / det;
  let s = ro - t.v0;
  let u = dot(s, p) * inv;
  if (u < 0.0 || u > 1.0) { return false; }
  let q = cross(s, t.e1);
  let v = dot(rd, q) * inv;
  if (v < 0.0 || u + v > 1.0) { return false; }
  let tt = dot(t.e2, q) * inv;
  if (tt > 1e-4 && tt < tmax) { (*h).t = tt; (*h).tri = i32(ti); (*h).u = u; (*h).v = v; return true; }
  return false;
}
fn traceBVH(root: u32, ro: vec3f, rd: vec3f, tmax: f32) -> bool {
  var h: Hit; h.t = tmax; h.tri = -1; h.inst = -1; h.u = 0.0; h.v = 0.0;
  let inv = 1.0 / select(rd, vec3f(1e-8), abs(rd) < vec3f(1e-8));
  var stack: array<u32, 48>;
  var sp = 0;
  var node = root;
  loop {
    let n = nodes[node];
    let t0 = (n.bmin - ro) * inv; let t1 = (n.bmax - ro) * inv;
    let tsm = min(t0, t1); let tbg = max(t0, t1);
    let tn = max(max(tsm.x, tsm.y), max(tsm.z, 0.0));
    let tf = min(min(tbg.x, tbg.y), min(tbg.z, h.t));
    if (tn <= tf) {
      if (n.b > 0.0) {
        let first = u32(n.a); let cnt = u32(n.b);
        for (var i = 0u; i < cnt; i++) { if (triTest(first + i, ro, rd, h.t, &h)) { return true; } }
      } else {
        let axis = i32(-n.b) - 1;
        let right = u32(n.a);
        let left = node + 1u;
        var nearN = left; var farN = right;
        if (rd[axis] < 0.0) { nearN = right; farN = left; }
        stack[sp] = farN; sp += 1;
        node = nearN;
        continue;
      }
    }
    if (sp == 0) { break; }
    sp -= 1; node = stack[sp];
  }
  return false;
}
// is the path from P toward the sun clear? (static scene and every fish)
fn lit(P: vec3f) -> bool {
  let rd = -F.sunDir.xyz;
  if (traceBVH(0u, P, rd, 90.0)) { return false; }
  let n = u32(F.misc.w);
  for (var i = 0u; i < n; i++) {
    let I = insts[i];
    let oc = P - I.c.xyz;
    let b = dot(oc, rd);
    let disc = b * b - (dot(oc, oc) - I.c.w * I.c.w);
    if (disc < 0.0) { continue; }
    let sq = sqrt(disc);
    if (-b + sq < 0.0 || -b - sq > 90.0) { continue; }
    let lo = (I.inv * vec4f(P, 1.0)).xyz;
    let ld = (I.inv * vec4f(rd, 0.0)).xyz;
    if (traceBVH(u32(I.root.x), lo, ld, 90.0)) { return false; }
  }
  return true;
}

@compute @workgroup_size(8, 8, 1)
fn volMain(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(tVol);
  if (gid.x >= size.x || gid.y >= size.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(size);
  let depth = textureLoad(tDepth, vec2i(uv * F.res.xy), 0);
  let wp4 = F.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, min(depth, 0.9999), 1.0);
  let ro = F.camPos.xyz;
  let ray = wp4.xyz / wp4.w - ro;
  let len = min(length(ray), 40.0);
  let rd = normalize(ray);
  let stepLen = len / f32(STEPS);
  let jitter = ign(vec2f(gid.xy));
  let time = F.camPos.w;
  var acc = vec3f(0.0);
  var accD = vec3f(0.0);
  var trans = 1.0;
  for (var i = 0; i < STEPS; i++) {
    let P = ro + rd * (f32(i) + jitter) * stepLen;
    if (P.y > F.sunCol.w) { continue; }
    let cone = sunCone(P);
    // the sun's edge spills into a wide soft glow around the beam; it is not occluded,
    // so it is what makes the shafts read as light in the water and not as a hard cone
    let cd = dot(normalize(P - F.sunPos.xyz), F.sunDir.xyz);
    let wide = smoothstep(F.wide.x, F.wide.y, cd) * F.wide.z;
    var vis = 1.0;
    if (cone > 0.0 && !lit(P)) { vis = 0.0; }
    // the suspended sediment: bright where the beam passes through it, dim elsewhere, and it hides what is behind it
    let dq = (P - F.dustMin.xyz) * F.dustInv.xyz;
    if (dq.x > 0.0 && dq.x < 1.0 && dq.y > 0.0 && dq.y < 1.0 && dq.z > 0.0 && dq.z < 1.0) {
      let dn = textureSampleLevel(tDust, uSamp, dq, 0.0);
      let wisp = 0.30 + 0.95 * textureSampleLevel(tNoise, uSamp, P * 0.23 + vec3f(time * 0.021, -time * 0.034, time * 0.017), 0.0).r
                      + 0.55 * textureSampleLevel(tNoise, uSamp, P * 0.61 - vec3f(time * 0.043, time * 0.027, -time * 0.019), 0.0).r;
      let rho = (dn.r * 4.0 + dn.g * 2.2) * wisp * 1.8;
      if (rho > 0.02) {
        let tintD = exp(-(F.sunCol.w - P.y) * vec3f(0.075, 0.022, 0.030));
        let litD = F.sunCol.rgb * (vis * cone + wide) * 0.085 + vec3f(0.300, 0.310, 0.200) * (0.45 + 0.55 * dn.b);
        accD += trans * rho * tintD * vec3f(0.86, 0.74, 0.50) * litD * stepLen;
        trans *= exp(-rho * stepLen);
      }
    }
    if (cone <= 0.0 && wide <= 0.0) { continue; }
    let cl = F.sunDir.xz / min(F.sunDir.y, -0.05);
    let cuv = P.xz - F.sunPos.xz - (P.y - F.sunPos.y) * cl;
    let beam = kNoise(vec3f(cuv * 1.3, time * 0.12));   // the broad shafts the ripples focus the light into
    let streak = 0.04 + 1.0 * min(kCaustic(P), 1.6) + 1.6 * smoothstep(0.35, 0.85, beam);
    let n1 = textureSampleLevel(tNoise, uSamp, P * 0.030 + vec3f(0.0, time * 0.012, time * 0.006), 0.0).r;
    let n2 = textureSampleLevel(tNoise, uSamp, P * 0.095 + vec3f(time * 0.010, 0.0, 0.0), 0.0).r;
    let dens = F.vol.w * (0.30 + 1.15 * n1 + 0.55 * n2);
    let tint = exp(-(F.sunCol.w - P.y) * vec3f(0.075, 0.022, 0.030));
    let phase = 0.55 + 1.7 * pow(max(dot(-F.sunDir.xyz, -rd), 0.0), 4.0);
    acc += trans * tint * (vis * cone * streak + wide) * dens * phase * stepLen;   // the dust in front of the shaft dims it
  }
  textureStore(tVol, gid.xy, vec4f(F.vol.rgb * acc + accD, trans));
}
`;

// ---- depth-aware blur of the traced shadow and occlusion ----
export var BLUR = `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var tAux: texture_2d<f32>;
@group(0) @binding(2) var tDepth: texture_depth_2d;
fn linZ(d: f32) -> f32 { return (2.0 * F.proj.x * F.proj.y) / (F.proj.y + F.proj.x - (2.0 * d - 1.0) * (F.proj.y - F.proj.x)); }
@fragment fn fsBlur(v: VO) -> @location(0) vec4f {
  let c = vec2i(v.p.xy);
  let dc = linZ(textureLoad(tDepth, c, 0));
  var sum = vec2f(0.0); var wsum = 0.0;
  for (var j = -2; j < 2; j++) { for (var i = -2; i < 2; i++) {
    let q = clamp(c + vec2i(i, j), vec2i(0), vec2i(F.res.xy) - 1);
    let d = linZ(textureLoad(tDepth, q, 0));
    let w = max(0.0, 1.0 - abs(d - dc) / (0.04 * dc + 0.02));
    sum += textureLoad(tAux, q, 0).xy * w; wsum += w;
  } }
  return vec4f(sum / max(wsum, 1e-4), 0.0, 1.0);
}
`;

// ---- put the picture together: ambient * occlusion + sun * shadow + reflection, then water, then the shafts ----
export var COMPOSITE = `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var uSamp: sampler;
@group(0) @binding(2) var tAmb: texture_2d<f32>;
@group(0) @binding(3) var tSun: texture_2d<f32>;
@group(0) @binding(4) var tAux: texture_2d<f32>;
@group(0) @binding(5) var tAuxB: texture_2d<f32>;
@group(0) @binding(6) var tRefl: texture_2d<f32>;
@group(0) @binding(7) var tVol: texture_2d<f32>;
@group(0) @binding(8) var tDepth: texture_depth_2d;
@group(0) @binding(9) var tBub: texture_2d<f32>;
@fragment fn fsComp(v: VO) -> @location(0) vec4f {
  let c = vec2i(v.p.xy);
  let depth = textureLoad(tDepth, c, 0);
  var col = F.fog.rgb;
  if (depth < 0.99999) {
    let amb = textureLoad(tAmb, c, 0); let sun = textureLoad(tSun, c, 0);
    let ab = textureLoad(tAuxB, c, 0); let aw = textureLoad(tAux, c, 0);
    col = amb.rgb * ab.y + sun.rgb * ab.x + textureLoad(tRefl, c, 0).rgb * aw.z;
    let wp4 = F.invViewProj * vec4f(v.uv.x * 2.0 - 1.0, 1.0 - v.uv.y * 2.0, depth, 1.0);
    let vd = distance(F.camPos.xyz, wp4.xyz / wp4.w);
    col *= exp(-max(vd - 5.0, 0.0) * F.absorb.rgb);   // water takes the red out with distance
    // the surface is seen through the lit water, so it fogs into the same in-scatter
    // the shafts carry, not into the black distance fog
    let wcls = amb.a;
    let fogc = select(F.fog.rgb, F.vol.rgb * F.vol.w, wcls > 0.5 && wcls < 1.5);
    col = mix(fogc, col, exp(-vd * vd * F.fog.w * F.fog.w));
  }
  // bubbles: the ray tracer's colour, composited analytically (the alpha carries the silhouette coverage)
  let bb = textureLoad(tBub, c, 0);
  col = mix(col, bb.rgb, bb.a);
  let vv = textureSampleLevel(tVol, uSamp, v.uv, 0.0);
  col = col * clamp(vv.a, 0.0, 1.0) + vv.rgb;   // the sediment hides what is behind it
  return vec4f(col, 1.0);
}
`;

// ---- drifting motes and bubbles: additive quads, depth-tested against the G-buffer ----
export var POINTS = `
@group(0) @binding(0) var<uniform> F: Frame;

struct PIn { @location(0) pos: vec3f, @location(1) par: vec2f };
struct POut { @builtin(position) clip: vec4f, @location(0) uv: vec2f, @location(1) a: f32 };
const QUAD = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0));
@vertex fn vsPoints(v: PIn, @builtin(vertex_index) vi: u32) -> POut {
  let t = F.camPos.w;
  var p = v.pos;
  var alpha = 1.0;
  if (v.par.y > 0.0) {
    let span = F.sunCol.w + 6.0;
    let yy = p.y + t * v.par.y + 6.0;
    let y = yy - floor(yy / span) * span - 6.0;
    p.y = y; p.x += sin(t * 0.8 + y * 0.4) * 0.18;
    alpha = smoothstep(-6.0, -5.2, y) * smoothstep(F.sunCol.w, F.sunCol.w - 0.7, y);
  } else {
    p.x += sin(t * 0.2 + p.z * 0.7) * 0.45; p.y += sin(t * 0.15 + p.x * 0.5) * 0.35;
    let beam = smoothstep(2.7, 0.4, length(vec2f(p.x, p.z - POOLZ)));
    alpha = (0.06 + 0.94 * beam) * (0.40 + 0.60 * sin(t * 1.3 + p.x * 3.0 + p.y * 1.7));
  }
  var o: POut;
  var cp = F.viewProj * vec4f(p, 1.0);
  let px = max(v.par.x * F.proj.z / max(cp.w, 0.01), 1.5);
  cp.x += QUAD[vi].x * px / F.res.x * cp.w; cp.y += QUAD[vi].y * px / F.res.y * cp.w;
  o.clip = cp; o.uv = QUAD[vi]; o.a = alpha;
  return o;
}
@fragment fn fsSnow(v: POut) -> @location(0) vec4f {
  let d = length(v.uv);
  if (d > 1.0) { discard; }
  return vec4f(vec3f(0.95, 0.97, 0.86) * (1.0 - d) * 0.55 * max(v.a, 0.0), 1.0);
}
@fragment fn fsBubble(v: POut) -> @location(0) vec4f {
  let d = length(v.uv);
  if (d > 1.0) { discard; }
  let rim = smoothstep(1.0, 0.76, d) - smoothstep(0.76, 0.52, d);
  return vec4f(vec3f(0.92, 0.96, 0.88) * (rim * 0.8 + 0.04) * v.a, 1.0);
}
// suspended sand dust: soft warm sprites, lit by the shaft; alpha-blended over the finished frame
struct DOut { @builtin(position) clip: vec4f, @location(0) uv: vec2f, @location(1) a: f32, @location(2) lit: f32 };
@vertex fn vsDust(v: PIn, @builtin(vertex_index) vi: u32) -> DOut {
  var o: DOut;
  var cp = F.viewProj * vec4f(v.pos, 1.0);
  let px = max(v.par.x * F.proj.z / max(cp.w, 0.01), 1.5);
  cp.x += QUAD[vi].x * px / F.res.x * cp.w; cp.y += QUAD[vi].y * px / F.res.y * cp.w;
  let shf = 1.0 - smoothstep(2.4, 8.2, length(vec2f(v.pos.x, (v.pos.z - POOLZ) * 0.75)));
  o.clip = cp; o.uv = QUAD[vi]; o.a = v.par.y * exp(-cp.w * cp.w * 0.00040); o.lit = 0.14 + 0.86 * shf;
  return o;
}
@fragment fn fsDust(v: DOut) -> @location(0) vec4f {
  let d = length(v.uv);
  if (d > 1.0) { discard; }
  let soft = smoothstep(1.0, 0.18, d);
  let a = soft * v.a;
  if (a < 0.002) { discard; }
  let col = mix(vec3f(0.16, 0.15, 0.11), vec3f(0.92, 0.79, 0.52), v.lit);
  return vec4f(col, a);
}
`;

// ---- bloom pyramid and the final grade ----
export var BLOOM = `
struct BUni { texel: vec4f };
@group(0) @binding(0) var<uniform> B: BUni;
@group(0) @binding(1) var uSamp: sampler;
@group(0) @binding(2) var tSrc: texture_2d<f32>;
@group(0) @binding(3) var tHigh: texture_2d<f32>;
@fragment fn fsDown(v: VO) -> @location(0) vec4f {
  let o = B.texel.xy;
  var c = textureSampleLevel(tSrc, uSamp, v.uv + vec2f(-1.0, -1.0) * o, 0.0).rgb + textureSampleLevel(tSrc, uSamp, v.uv + vec2f(1.0, -1.0) * o, 0.0).rgb
        + textureSampleLevel(tSrc, uSamp, v.uv + vec2f(-1.0, 1.0) * o, 0.0).rgb + textureSampleLevel(tSrc, uSamp, v.uv + vec2f(1.0, 1.0) * o, 0.0).rgb;
  c *= 0.25;
  if (B.texel.z > 0.5) {
    c = clamp(c, vec3f(0.0), vec3f(24.0));
    let br = max(c.r, max(c.g, c.b));
    var soft = clamp(br - 0.85 + 0.5, 0.0, 1.0); soft = soft * soft * 0.5;
    c *= max(soft, br - 0.85) / max(br, 1e-4);
  }
  return vec4f(c, 1.0);
}
@fragment fn fsUp(v: VO) -> @location(0) vec4f {
  let o = B.texel.xy;
  var up = textureSampleLevel(tSrc, uSamp, v.uv, 0.0).rgb * 4.0;
  up += (textureSampleLevel(tSrc, uSamp, v.uv + vec2f(o.x, 0.0), 0.0).rgb + textureSampleLevel(tSrc, uSamp, v.uv - vec2f(o.x, 0.0), 0.0).rgb
       + textureSampleLevel(tSrc, uSamp, v.uv + vec2f(0.0, o.y), 0.0).rgb + textureSampleLevel(tSrc, uSamp, v.uv - vec2f(0.0, o.y), 0.0).rgb) * 2.0;
  up += textureSampleLevel(tSrc, uSamp, v.uv + o, 0.0).rgb + textureSampleLevel(tSrc, uSamp, v.uv - o, 0.0).rgb
      + textureSampleLevel(tSrc, uSamp, v.uv + vec2f(o.x, -o.y), 0.0).rgb + textureSampleLevel(tSrc, uSamp, v.uv + vec2f(-o.x, o.y), 0.0).rgb;
  return vec4f(textureSampleLevel(tHigh, uSamp, v.uv, 0.0).rgb + up / 16.0, 1.0);
}
`;

export var FINAL = `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var uSamp: sampler;
@group(0) @binding(2) var tScene: texture_2d<f32>;
@group(0) @binding(3) var tBloom: texture_2d<f32>;
fn RRTAndODTFit(v: vec3f) -> vec3f { let a = v * (v + 0.0245786) - 0.000090537; let b = v * (0.983729 * v + 0.4329510) + 0.238081; return a / b; }
fn aces(c: vec3f) -> vec3f {
  const I = mat3x3f(vec3f(0.59719, 0.07600, 0.02840), vec3f(0.35458, 0.90834, 0.13383), vec3f(0.04823, 0.01566, 0.83777));
  const O = mat3x3f(vec3f(1.60475, -0.10208, -0.00327), vec3f(-0.53108, 1.10813, -0.07276), vec3f(-0.07367, -0.00605, 1.07602));
  return clamp(O * RRTAndODTFit(I * c), vec3f(0.0), vec3f(1.0));
}
fn hash12(p: vec2f) -> f32 { var p3 = fract(vec3f(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
fn toSRGB(c: vec3f) -> vec3f { return mix(c * 12.92, 1.055 * pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055, step(vec3f(0.0031308), c)); }
@fragment fn fsFinal(v: VO) -> @location(0) vec4f {
  var hdr = textureSampleLevel(tScene, uSamp, v.uv, 0.0).rgb;
  let bloom = textureSampleLevel(tBloom, uSamp, v.uv, 0.0).rgb;
  if (any(hdr != hdr) || any(bloom != bloom)) { hdr = vec3f(0.0); }
  var col = hdr + bloom * F.grade.y;
  col = aces(col * F.grade.x / 0.6);
  let l = dot(col, vec3f(0.2126, 0.7152, 0.0722));
  col = mix(vec3f(l), col, 1.12);
  col = mix(col, col * col * (3.0 - 2.0 * col), 0.30);
  col *= mix(vec3f(0.93, 1.0, 0.97), vec3f(1.03, 1.0, 0.94), smoothstep(0.05, 0.75, l));
  var q = v.uv - vec2f(0.5, 0.47);
  q.x *= mix(1.0, F.res.x / F.res.y, 0.35);
  col *= mix(1.0 - F.grade.z, 1.0, smoothstep(0.88, 0.30, length(q * vec2f(1.0, 1.08))));
  col = toSRGB(clamp(col, vec3f(0.0), vec3f(1.0)));
  col = clamp((col - 0.12) * 1.24 + 0.12, vec3f(0.0), vec3f(1.0));   // display-space contrast around the mid-tone
  col += (hash12(v.p.xy + fract(F.camPos.w) * 311.0) - 0.5) * F.grade.w;
  return vec4f(col, 1.0);
}
`;
