// ---- HDR post pipeline: scene -> volumetric light (shadow-map ray march) -> bloom -> filmic grade ----
import * as THREE from 'three';
import { NL } from './config.js';

var VERT = 'varying vec2 vUv; void main(){ vUv = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }';

// 32^3 tileable value noise: one fetch per ray-march step instead of eight hashes
function makeNoise3D(n) {
  var data = new Uint8Array(n * n * n);
  var seed = 1234567;
  for (var i = 0; i < data.length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    data[i] = seed >>> 24;
  }
  var tex = new THREE.Data3DTexture(data, n, n, n);
  tex.format = THREE.RedFormat;
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = tex.wrapT = tex.wrapR = THREE.RepeatWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

function fsMat(frag, uniforms, defines) {
  return new THREE.ShaderMaterial({
    vertexShader: VERT, fragmentShader: frag, uniforms: uniforms, defines: defines || {},
    depthTest: false, depthWrite: false, blending: THREE.NoBlending, toneMapped: false
  });
}

var VOL_FRAG = [
  'precision highp sampler3D;',
  '#include <packing>',
  'uniform sampler2D tDepth; uniform sampler3D tNoise; uniform sampler2D tShadow;',
  'uniform mat4 uProjInv; uniform mat4 uCamWorld; uniform mat4 uShadowMatrix;',
  'uniform vec3 uCamPos; uniform vec3 uLightPos; uniform vec3 uLightDir; uniform vec3 uLightCol;',
  'uniform float uCosOuter; uniform float uCosInner; uniform float uSN; uniform float uSF;',
  'uniform vec3 uWide;',
  'uniform float uShadowMode; uniform float uTime; uniform float uDensity; uniform float uMaxDist; uniform float uDecay;',
  'uniform sampler2D tCaus; uniform float uWaterY; uniform float uFrontZ; uniform float uHalfW;',
  'uniform sampler3D tDust; uniform vec3 uDustMin; uniform vec3 uDustInv; uniform float uDustOn;',   // the suspended sediment's density field
  'varying vec2 vUv;',
  'float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }',
  'float linDepth(float z){ return (2.0 * uSN * uSF) / (uSF + uSN - (2.0 * z - 1.0) * (uSF - uSN)); }',
  'void main(){',
  '  float depth = texture2D(tDepth, vUv).r;',
  '  vec4 vp = uProjInv * vec4(vUv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);',
  '  vp /= vp.w;',
  '  vec3 wp = (uCamWorld * vp).xyz;',
  '  vec3 ray = wp - uCamPos;',
  '  float len = length(ray);',
  '  vec3 dir = ray / max(len, 1e-4);',
  '  len = min(len, uMaxDist);',
  '  float stepLen = len / float(STEPS);',
  '  float jitter = ign(gl_FragCoord.xy);',
  '  vec3 acc = vec3(0.0);',
  '  vec3 accD = vec3(0.0); float trans = 1.0;',   // the sediment: light it scatters, and how much of the scene it hides
  '  for (int i = 0; i < STEPS; i++) {',
  '    vec3 P = uCamPos + dir * (float(i) + jitter) * stepLen;',
  '    if (P.y > uWaterY || P.z > uFrontZ || abs(P.x) > uHalfW) continue;',   // the shaft only exists inside the water
  '    vec3 L = P - uLightPos;',
  '    float d = length(L);',
  '    vec3 Ln = L / max(d, 1e-4);',
  '    float cd = dot(Ln, uLightDir);',
  '    float cone = smoothstep(uCosOuter, uCosInner, cd);',
  '    float wide = smoothstep(uWide.x, uWide.y, cd) * uWide.z;',
  '    float vis = 1.0;',
  '    if (cone > 0.0) {',
  '      vec4 sc = uShadowMatrix * vec4(P, 1.0);',
  '      vec3 s = sc.xyz / sc.w;',
  '      if (sc.w > 0.0 && s.x > 0.0 && s.x < 1.0 && s.y > 0.0 && s.y < 1.0 && s.z < 1.0) {',
  '        vec4 t = texture2D(tShadow, s.xy);',
  '        float sd = uShadowMode > 0.5 ? t.r : unpackRGBAToDepth(t);',
  '        // 4-tap PCF: a binary shadow here turned every hanging stem into a hard vertical bar in the beam',
  '        float lz = linDepth(s.z);',
  '        vis = 0.0;',
  '        for (int k = 0; k < 4; k++) {',
  '          vec2 duv = vec2(k == 0 || k == 2 ? -1.0 : 1.0, k < 2 ? -1.0 : 1.0) * 0.022;',
  '          vec4 t2 = texture2D(tShadow, s.xy + duv);',
  '          float sd2 = uShadowMode > 0.5 ? t2.r : unpackRGBAToDepth(t2);',
  '          vis += smoothstep(lz - 0.30, lz - 0.02, linDepth(sd2));',
  '        }',
  '        vis *= 0.25;',
  '      }',
  '    }',
  '    vec2 cl = uLightDir.xz / min(uLightDir.y, -0.05);',
  '    vec2 cuv = P.xz - uLightPos.xz - (P.y - uLightPos.y) * cl;',
'    float streak = 0.04 + 1.0 * min(textureLod(tCaus, cuv * 0.21, 0.0).r, 1.6) + 1.6 * textureLod(tCaus, cuv * 0.063 + 0.37, 2.5).r;',   // fine filaments plus the broad beams they merge into
  '    float atten = 1.0 / max(pow(d, uDecay), 1.0);',
  '    float cosT = dot(Ln, -dir);',
  '    float phase = 0.55 + 1.7 * pow(max(cosT, 0.0), 4.0);',
  '    float n1 = texture(tNoise, P * 0.030 + vec3(0.0, uTime * 0.012, uTime * 0.006)).r;',
  '    float n2 = texture(tNoise, P * 0.095 + vec3(uTime * 0.010, 0.0, 0.0)).r;',
  '    float dens = uDensity * (0.30 + 1.15 * n1 + 0.55 * n2);',
  '    vec3 tint = exp(-(uWaterY - P.y) * vec3(0.058, 0.020, 0.058));',   // the water takes the red out of the light on the way down
'    acc += trans * tint * (vis * cone * streak + wide) * atten * phase * dens * stepLen;   // dust in front of the shaft dims it: volumetric self-shadow',
  '    if (uDustOn > 0.5) {',
  '      vec3 dq = (P - uDustMin) * uDustInv;',
  '      if (dq.x > 0.0 && dq.x < 1.0 && dq.y > 0.0 && dq.y < 1.0 && dq.z > 0.0 && dq.z < 1.0) {',
  '        vec4 dn = texture(tDust, dq);',
  '        float wisp = 0.30 + 0.95 * texture(tNoise, P * 0.23 + vec3(uTime * 0.021, -uTime * 0.034, uTime * 0.017)).r',
  '                       + 0.55 * texture(tNoise, P * 0.61 - vec3(uTime * 0.043, uTime * 0.027, -uTime * 0.019)).r;',
  '        float rho = (dn.r * 4.0 + dn.g * 2.2) * wisp * 1.8;',   // optical density per unit length: silt weighs 4, sand 2.2, times how strongly this sediment scatters
  '        if (rho > 0.02) {',
  '          vec3 lit = uLightCol * (vis * cone * streak + wide) * atten * phase * 2.4 + vec3(0.300, 0.310, 0.200) * (0.45 + 0.55 * dn.b);',   // shade from the voxel field dims the ambient part near rock and bed
  '          accD += trans * rho * tint * vec3(0.86, 0.74, 0.50) * lit * stepLen;',
  '          trans *= exp(-rho * stepLen);',
  '        }',
  '      }',
  '    }',
  '  }',
  '  if (any(isnan(acc)) || any(isinf(acc))) acc = vec3(0.0);',
  '  if (any(isnan(accD)) || any(isinf(accD))) accD = vec3(0.0);',
  '  gl_FragColor = vec4(uLightCol * acc + accD, trans);',
  '}'
].join(NL);

// the animated caustic pattern, rendered once per frame into a small tileable texture that surfaces and light shafts sample
var CAUS_FRAG = [
  'precision highp float;',
  'uniform float uTime; varying vec2 vUv;',
  'float kCaustic(vec2 uv, float time){',
  '  const float TAU = 6.28318530718;',
  '  vec2 p = mod(uv * TAU, TAU) - 250.0; vec2 i = p; float c = 1.0; float inten = 0.005;',
  '  for (int n = 0; n < 5; n++) {',
  '    float t = time * (1.0 - (3.5 / float(n + 1)));',
  '    i = p + vec2(cos(t - i.x) + sin(t + i.y), sin(t - i.y) + cos(t + i.x));',
  '    c += 1.0 / length(vec2(p.x / (sin(i.x + t) / inten), p.y / (cos(i.y + t) / inten)));',
  '  }',
  '  c /= 5.0; c = 1.17 - pow(c, 1.4);',
  '  return pow(abs(c), 8.0);',
  '}',
  // 0.55 made the light race across the sand and through the shafts; 0.21 is a slow drift
  'void main(){ gl_FragColor = vec4(vec3(kCaustic(vUv, uTime * 0.21)), 1.0); }'
].join(NL);

var BLUR_FRAG = [
  'uniform sampler2D tSrc; uniform vec2 uDir; varying vec2 vUv;',
  'void main(){',
  '  vec4 c = texture2D(tSrc, vUv) * 0.227027;',
  '  c += (texture2D(tSrc, vUv + uDir * 1.3846) + texture2D(tSrc, vUv - uDir * 1.3846)) * 0.316216;',
  '  c += (texture2D(tSrc, vUv + uDir * 3.2308) + texture2D(tSrc, vUv - uDir * 3.2308)) * 0.070270;',
  '  gl_FragColor = c;',   // alpha carries the sediment's transmittance through the blur
  '}'
].join(NL);

// half-resolution ambient occlusion from the depth buffer (normals are reconstructed from depth)
var AO_FRAG = [
  'uniform sampler2D tDepth; uniform mat4 uProjInv; uniform mat4 uProj; uniform vec2 uTexel; uniform float uRadius; uniform float uIntensity;',
  'varying vec2 vUv;',
  'vec3 vpos(vec2 uv){ float d = texture2D(tDepth, uv).r; vec4 p = uProjInv * vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0); return p.xyz / p.w; }',
  'float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }',
  'void main(){',
  '  float d0 = texture2D(tDepth, vUv).r;',
  '  if (d0 >= 0.99999) { gl_FragColor = vec4(1.0); return; }',
  '  vec3 P = vpos(vUv);',
  '  vec3 Pr = vpos(vUv + vec2(uTexel.x, 0.0)), Pl = vpos(vUv - vec2(uTexel.x, 0.0));',
  '  vec3 Pu = vpos(vUv + vec2(0.0, uTexel.y)), Pd = vpos(vUv - vec2(0.0, uTexel.y));',
  '  vec3 dx = abs(Pr.z - P.z) < abs(P.z - Pl.z) ? Pr - P : P - Pl;',
  '  vec3 dy = abs(Pu.z - P.z) < abs(P.z - Pd.z) ? Pu - P : P - Pd;',
  '  vec3 N = normalize(cross(dx, dy));',
  '  float rUv = uRadius * uProj[1][1] * 0.5 / max(-P.z, 0.1);',
  '  float aspect = uProj[1][1] / uProj[0][0];',
  '  float jitter = ign(gl_FragCoord.xy) * 6.2831853;',
  '  float R2 = uRadius * uRadius;',
  '  float acc = 0.0;',
  '  for (int i = 0; i < AO_SAMPLES; i++) {',
  '    float fi = (float(i) + 0.5) / float(AO_SAMPLES);',
  '    float a = jitter + float(i) * 2.399963;',
  '    vec2 o = vec2(cos(a), sin(a)) * rUv * sqrt(fi);',
  '    o.x /= aspect;',
  '    vec3 v = vpos(vUv + o) - P;',
  '    float vv = dot(v, v);',
  '    float vn = dot(v, N);',
  '    float f = max(R2 - vv, 0.0);',
  '    acc += f * f * f * max((vn - 0.03) / (vv + 0.02), 0.0);',
  '  }',
  '  float A = max(0.0, 1.0 - acc * uIntensity * 5.0 / (R2 * R2 * R2 * float(AO_SAMPLES)));',
  '  gl_FragColor = vec4(vec3(A), 1.0);',
  '}'
].join(NL);

// depth-aware separable blur so the occlusion does not bleed across silhouettes
var AOBLUR_FRAG = [
  'uniform sampler2D tSrc; uniform sampler2D tDepth; uniform vec2 uDir; uniform float uSN; uniform float uSF; varying vec2 vUv;',
  'float lin(float z){ return (2.0 * uSN * uSF) / (uSF + uSN - (2.0 * z - 1.0) * (uSF - uSN)); }',
  'void main(){',
  '  float dc = lin(texture2D(tDepth, vUv).r);',
  '  float sum = texture2D(tSrc, vUv).r * 0.22, w = 0.22;',
  '  for (int i = -3; i <= 3; i++) {',
  '    if (i == 0) continue;',
  '    vec2 uv = vUv + uDir * float(i) * 1.5;',
  '    float d = lin(texture2D(tDepth, uv).r);',
  '    float wi = 0.16 * max(0.0, 1.0 - abs(d - dc) / (0.05 * dc + 0.04));',
  '    sum += texture2D(tSrc, uv).r * wi; w += wi;',
  '  }',
  '  gl_FragColor = vec4(vec3(sum / w), 1.0);',
  '}'
].join(NL);

// 13-tap downsample; the first level also folds in the light shafts and applies a soft threshold
var DOWN_FRAG = [
  'uniform sampler2D tSrc; uniform sampler2D tVol; uniform vec2 uTexel; uniform float uFirst; uniform float uThreshold; varying vec2 vUv;',
  'vec3 s(vec2 o){ return texture2D(tSrc, vUv + o * uTexel).rgb; }',
  'void main(){',
  '  vec3 a = s(vec2(-2.0, 2.0)), b = s(vec2(0.0, 2.0)), c = s(vec2(2.0, 2.0));',
  '  vec3 d = s(vec2(-2.0, 0.0)), e = s(vec2(0.0, 0.0)), f = s(vec2(2.0, 0.0));',
  '  vec3 g = s(vec2(-2.0, -2.0)), h = s(vec2(0.0, -2.0)), i = s(vec2(2.0, -2.0));',
  '  vec3 j = s(vec2(-1.0, 1.0)), k = s(vec2(1.0, 1.0)), l = s(vec2(-1.0, -1.0)), m = s(vec2(1.0, -1.0));',
  '  vec3 col = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;',
  '  if (uFirst > 0.5) {',
  '    col += texture2D(tVol, vUv).rgb;',
  '    col = clamp(col, 0.0, 24.0);',
  '    if (any(isnan(col)) || any(isinf(col))) col = vec3(0.0);',   // one bad pixel must not spread through the bloom pyramid
  '    float br = max(col.r, max(col.g, col.b));',
  '    float soft = clamp(br - uThreshold + 0.5, 0.0, 1.0); soft = soft * soft * 0.5;',
  '    col *= max(soft, br - uThreshold) / max(br, 1e-4);',
  '  }',
  '  gl_FragColor = vec4(col, 1.0);',
  '}'
].join(NL);

var UP_FRAG = [
  'uniform sampler2D tLow; uniform sampler2D tHigh; uniform vec2 uTexel; uniform float uRadius; varying vec2 vUv;',
  'void main(){',
  '  vec2 o = uTexel * uRadius;',
  '  vec3 up = texture2D(tLow, vUv).rgb * 4.0;',
  '  up += (texture2D(tLow, vUv + vec2(o.x, 0.0)).rgb + texture2D(tLow, vUv - vec2(o.x, 0.0)).rgb + texture2D(tLow, vUv + vec2(0.0, o.y)).rgb + texture2D(tLow, vUv - vec2(0.0, o.y)).rgb) * 2.0;',
  '  up += texture2D(tLow, vUv + o).rgb + texture2D(tLow, vUv - o).rgb + texture2D(tLow, vUv + vec2(o.x, -o.y)).rgb + texture2D(tLow, vUv + vec2(-o.x, o.y)).rgb;',
  '  gl_FragColor = vec4(texture2D(tHigh, vUv).rgb + up / 16.0, 1.0);',
  '}'
].join(NL);

var COMP_FRAG = [
  'uniform sampler2D tScene; uniform sampler2D tVol; uniform sampler2D tBloom; uniform sampler2D tDepth; uniform sampler2D tAo; uniform sampler2D tBub;',
  'uniform sampler2D tBack; uniform mat4 uBackVP; uniform mat4 uProjInv; uniform mat4 uCamWorld; uniform vec4 uBack;',
  'uniform float uHabOn;',
  'uniform float uExposure; uniform float uBloom; uniform float uTime; uniform float uVig; uniform float uGrain; uniform float uSat; uniform float uDebug;',
  'uniform float uAo; uniform float uCA; uniform vec3 uAbsorb; uniform float uSN; uniform float uSF;',
  'uniform vec2 uRes; varying vec2 vUv;',
  'vec3 RRTAndODTFit(vec3 v){ vec3 a = v * (v + 0.0245786) - 0.000090537; vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081; return a / b; }',
  'vec3 aces(vec3 c){',
  '  const mat3 I = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);',
  '  const mat3 O = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);',
  '  c = I * c; c = RRTAndODTFit(c); c = O * c; return clamp(c, 0.0, 1.0);',
  '}',
  'float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }',
  'float hash12(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }',
  'vec3 toSRGB(vec3 c){ return mix(c * 12.92, 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }',
  'void main(){',
  '  vec2 ca = (vUv - 0.5) * uCA;',
  '  vec3 hdr = vec3(texture2D(tScene, vUv + ca).r, texture2D(tScene, vUv).g, texture2D(tScene, vUv - ca).b);',
  '  float ao = texture2D(tAo, vUv).r;',
  '  float zz = texture2D(tDepth, vUv).r;',
  '  float vd = (2.0 * uSN * uSF) / (uSF + uSN - (2.0 * zz - 1.0) * (uSF - uSN));',
  '  hdr *= mix(1.0, ao, uAo) * exp(-max(vd - 5.0, 0.0) * uAbsorb);   // contact occlusion + water absorbs red first',
  // far field: the photograph, projected from the rest pose of the camera, takes over from the
  // procedural canyon as it recedes.  It is a matte painting, so the deep end is a place with
  // plants in it instead of a hole full of fog.  uBack = (start, end, gain, virtual distance).
  '  if (uBack.z > 0.0) {',
  '    vec4 kWp = uProjInv * vec4(vUv * 2.0 - 1.0, zz * 2.0 - 1.0, 1.0);',
  '    kWp /= kWp.w;',
  '    vec3 kW = (uCamWorld * kWp).xyz;',
  '    float kFar = smoothstep(uBack.x, uBack.y, length(kW - uCamWorld[3].xyz));',
  '    if (kFar > 0.002) {',
  '      vec4 kBc = uBackVP * vec4(kW, 1.0);',
  '      vec2 kBuv = kBc.xy / max(kBc.w, 1e-4) * 0.5 + 0.5;',
  // the matte painting only covers the deep water it was painted for.  Beyond its frame the old
  // clamp repeated the photograph's bright top-left corner (leaves and sun) across the upper
  // water: many hard vertical stripes.  Stay inside the photograph, and stay under the surface.
  '      float kIn = smoothstep(0.0, 0.08, kBuv.x) * (1.0 - smoothstep(0.92, 1.0, kBuv.x))',
  '                * smoothstep(0.0, 0.08, kBuv.y) * (1.0 - smoothstep(0.92, 1.0, kBuv.y))',
  '                * (1.0 - smoothstep(-0.4, 0.7, kW.y));',
  '      kFar *= kIn;',
  '      if (kFar > 0.002) {',
  '        vec3 kBph = texture2D(tBack, clamp(kBuv, 0.002, 0.998)).rgb;',
  '        hdr = mix(hdr, kBph * uBack.z * exp(-max(uBack.w - 5.0, 0.0) * uAbsorb), kFar);',
  '      }',
  '    }',
  '  }',
  '  if (any(isnan(hdr)) || any(isinf(hdr))) hdr = vec3(0.0);',
  // the bubbles are drawn after the scene, because they refract it: premultiplied over the picture
  '  vec4 kb = texture2D(tBub, vUv);',
  '  if (any(isnan(kb)) || any(isinf(kb))) kb = vec4(0.0);',
  '  hdr = hdr * (1.0 - kb.a) + kb.rgb;',
  '  vec4 vol4 = texture2D(tVol, vUv);',
  '  vec3 vol = vol4.rgb;',
  '  if (any(isnan(vol)) || any(isinf(vol))) vol = vec3(0.0);',
  '  hdr *= clamp(vol4.a, 0.0, 1.0);',   // the sediment hides what is behind it
  '  vec3 bloom = texture2D(tBloom, vUv).rgb;',
  '  if (uDebug > 0.5) {',
  '    if (uDebug < 1.5) { float z = texture2D(tDepth, vUv).r; gl_FragColor = vec4(toSRGB(vec3(pow(z, 40.0))), 1.0); return; }',
  '    if (uDebug < 2.5) { gl_FragColor = vec4(toSRGB(aces(vol * uExposure)), 1.0); return; }',
  '    if (uDebug < 3.5) { gl_FragColor = vec4(toSRGB(aces(bloom * uBloom * uExposure / 0.6)), 1.0); return; }',
  '    gl_FragColor = vec4(toSRGB(aces(hdr * uExposure / 0.6)), 1.0); return;',
  '  }',
  '  vec3 col = hdr + vol + bloom * uBloom;',
  '  col = aces(col * uExposure / 0.6);',
  '  float l = dot(col, vec3(0.2126, 0.7152, 0.0722));',
  '  col = mix(vec3(l), col, uSat);',
  '  col = mix(col, col * col * (3.0 - 2.0 * col), 0.30);',
  '  col *= mix(vec3(0.95, 1.0, 0.90), vec3(1.04, 1.0, 0.87), smoothstep(0.05, 0.75, l));',
  '  vec2 q = vUv - vec2(0.5, 0.47);',
  '  q.x *= mix(1.0, uRes.x / uRes.y, 0.35);',
  '  col *= mix(1.0 - uVig, 1.0, smoothstep(0.88, 0.30, length(q * vec2(1.0, 1.08))));',
  '  col = toSRGB(clamp(col, 0.0, 1.0));',
  '  col = clamp((col - 0.12) * 1.24 + 0.12, 0.0, 1.0);',   // display-space contrast around the tank's own mid-tone: deeper shadows and brighter highlights, same overall brightness
  '  col += (hash12(gl_FragCoord.xy + fract(uTime) * 311.0) - 0.5) * uGrain;',
  '  col += (ign(gl_FragCoord.xy) - 0.5) / 255.0;',
  // portrait runs on the habitat, which draws the reference site's photograph and its light in
  // display space and stores it linearised: hand those pixels to the screen untouched, or the
  // picture comes out tone-mapped and hazy instead of itself
  '  if (uHabOn > 0.5) {',
  '    vec3 exact = toSRGB(clamp(texture2D(tScene, vUv).rgb, 0.0, 1.0));',
  '    col = mix(col, exact, step(0.9995, zz));',
  '  }',
  '  gl_FragColor = vec4(col, 1.0);',
  '}'
].join(NL);

export function createPost(renderer, opts) {
  opts = opts || {};
  var quality = opts.quality || 1;
  var key = opts.key;
  var floatOK = renderer.capabilities.isWebGL2 &&
    (renderer.extensions.has('EXT_color_buffer_float') || renderer.extensions.has('EXT_color_buffer_half_float'));
  var ctype = floatOK ? THREE.HalfFloatType : THREE.UnsignedByteType;
  var samples = opts.msaa === 0 ? 0 : 4;   // MSAA 4x at every quality: thin fins and leaf edges alias without it
  var LEVELS = 5;
  var W = 1, H = 1;
  var rtScene = null, rtBub = null, rtVolA = null, rtVolB = null, rtAoA = null, rtAoB = null, downs = [], ups = [];
  var stats = { tris: 0, calls: 0 };
  // planar reflection for the water surface: the scene rendered from the camera mirrored about the water plane
  var refl = opts.reflect || null, rtRefl = null;
  var reflCam = new THREE.PerspectiveCamera(), reflVP = new THREE.Matrix4();
  var vA = new THREE.Vector3(), vB = new THREE.Vector3(), vC = new THREE.Vector3();

  var tri = new THREE.BufferGeometry();
  tri.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
  var fsCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  var fsMesh = new THREE.Mesh(tri, null);
  fsMesh.frustumCulled = false;
  var fsScene = new THREE.Scene();
  fsScene.add(fsMesh);
  function pass(mat, target) {
    fsMesh.material = mat;
    renderer.setRenderTarget(target);
    renderer.render(fsScene, fsCam);
  }

  var volMat = fsMat(VOL_FRAG, {
    tDepth: { value: null }, tNoise: { value: makeNoise3D(32) }, tShadow: { value: null },
    uProjInv: { value: new THREE.Matrix4() }, uCamWorld: { value: new THREE.Matrix4() }, uShadowMatrix: { value: new THREE.Matrix4() },
    uCamPos: { value: new THREE.Vector3() }, uLightPos: { value: new THREE.Vector3() }, uLightDir: { value: new THREE.Vector3(0, -1, 0) },
    uLightCol: { value: new THREE.Color(1, 1, 1) }, uCosOuter: { value: 0.99 }, uCosInner: { value: 0.995 },
    uSN: { value: 1 }, uSF: { value: 40 }, uShadowMode: { value: 0 }, uTime: { value: 0 },
    uWide: { value: new THREE.Vector3(Math.cos(0.34), Math.cos(0.10), 0.05) },
    uDensity: { value: 1.0 }, uMaxDist: { value: 46 }, uDecay: { value: 0.8 },
    tCaus: { value: null }, uWaterY: { value: 1e3 }, uFrontZ: { value: 1e3 }, uHalfW: { value: 1e3 },
    tDust: { value: null }, uDustMin: { value: new THREE.Vector3() }, uDustInv: { value: new THREE.Vector3(1, 1, 1) }, uDustOn: { value: 0 }
  }, { STEPS: quality >= 1 ? 30 : 16 });
  // 256 left the caustic 41 texels per world unit, three times coarser than the screen: the light spots on
  // the sand were blurry.  1024 puts it ahead of the pixel grid.
  var causSize = opts.quality >= 1 ? 1024 : 512;
  var causRT = new THREE.WebGLRenderTarget(causSize, causSize, { type: ctype, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter,
    depthBuffer: false, stencilBuffer: false, generateMipmaps: true });
  causRT.texture.wrapS = causRT.texture.wrapT = THREE.RepeatWrapping;
  var causMat = fsMat(CAUS_FRAG, { uTime: { value: 0 } });
  var blurMat = fsMat(BLUR_FRAG, { tSrc: { value: null }, uDir: { value: new THREE.Vector2() } });
  var downMat = fsMat(DOWN_FRAG, { tSrc: { value: null }, tVol: { value: null }, uTexel: { value: new THREE.Vector2() }, uFirst: { value: 0 }, uThreshold: { value: 0.85 } });
  var upMat = fsMat(UP_FRAG, { tLow: { value: null }, tHigh: { value: null }, uTexel: { value: new THREE.Vector2() }, uRadius: { value: 1.0 } });
  var aoMat = fsMat(AO_FRAG, {
    tDepth: { value: null }, uProjInv: { value: new THREE.Matrix4() }, uProj: { value: new THREE.Matrix4() },
    uTexel: { value: new THREE.Vector2() }, uRadius: { value: 0.55 }, uIntensity: { value: 1.0 }
  }, { AO_SAMPLES: quality >= 1 ? 12 : 8 });
  var aoBlurMat = fsMat(AOBLUR_FRAG, { tSrc: { value: null }, tDepth: { value: null }, uDir: { value: new THREE.Vector2() }, uSN: { value: 0.1 }, uSF: { value: 120 } });
  var compMat = fsMat(COMP_FRAG, {
    tScene: { value: null }, tVol: { value: null }, tBloom: { value: null }, tDepth: { value: null }, tAo: { value: null }, tBub: { value: null },
    tBack: { value: null }, uBackVP: { value: new THREE.Matrix4() }, uProjInv: { value: new THREE.Matrix4() },
    uHabOn: { value: 0 },
    uCamWorld: { value: new THREE.Matrix4() }, uBack: { value: new THREE.Vector4(16, 34, 0, 26) },
    uExposure: { value: 0.88 }, uBloom: { value: 0.14 }, uTime: { value: 0 }, uVig: { value: 0.38 }, uGrain: { value: 0.016 },
    uSat: { value: 1.06 }, uDebug: { value: 0 }, uRes: { value: new THREE.Vector2(1, 1) },
    // uCA 0.003 smeared the bottom of the frame into colour fringes
    uAo: { value: 0.9 }, uCA: { value: 0.0010 }, uAbsorb: { value: new THREE.Vector3(0.022, 0.007, 0.026) }, uSN: { value: 0.1 }, uSF: { value: 120 }
  });

  function newRT(w, h) {
    return new THREE.WebGLRenderTarget(w, h, { type: ctype, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, stencilBuffer: false });
  }
  function disposeAll() {
    if (rtScene) { if (rtScene.depthTexture) rtScene.depthTexture.dispose(); rtScene.dispose(); }
    if (rtVolA) rtVolA.dispose();
    if (rtVolB) rtVolB.dispose();
    if (rtAoA) rtAoA.dispose();
    if (rtAoB) rtAoB.dispose();
    if (rtRefl) rtRefl.dispose();
    downs.forEach(function (r) { r.dispose(); });
    ups.forEach(function (r) { r.dispose(); });
  }
  var bub = null;
  function setBubbles(points) { bub = points; if (points) points.layers.set(1); }
  // the sediment's density field (a 3D texture, RG = silt / sand) and the box it covers
  function setDust(tex, grid) {
    var vu = volMat.uniforms;
    vu.tDust.value = tex; vu.uDustOn.value = tex ? 1 : 0;
    if (tex) { vu.uDustMin.value.set(grid.x0, grid.y0, grid.z0); vu.uDustInv.value.set(1 / (grid.nx * grid.h), 1 / (grid.ny * grid.h), 1 / (grid.nz * grid.h)); }
  }
  function setSize(w, h) {
    W = Math.max(2, w | 0); H = Math.max(2, h | 0);
    disposeAll();
    rtScene = new THREE.WebGLRenderTarget(W, H, {
      type: ctype, samples: samples, depthBuffer: true, stencilBuffer: false,
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthTexture: new THREE.DepthTexture(W, H)
    });
    if (refl) rtRefl = new THREE.WebGLRenderTarget(Math.max(2, W >> 1), Math.max(2, H >> 1), {
      type: ctype, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: true, stencilBuffer: false });
    // the bubbles are drawn here after the scene: they refract it, so they cannot be in it
    rtBub = new THREE.WebGLRenderTarget(W, H, { type: ctype, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, stencilBuffer: false });
    var hw = Math.max(1, W >> 1), hh = Math.max(1, H >> 1);
    rtVolA = newRT(hw, hh);
    rtVolB = newRT(hw, hh);
    rtAoA = newRT(hw, hh);
    rtAoB = newRT(hw, hh);
    downs = []; ups = [];
    var bw = hw, bh = hh;
    for (var i = 0; i < LEVELS; i++) {
      downs.push(newRT(bw, bh));
      ups.push(newRT(bw, bh));
      bw = Math.max(1, bw >> 1); bh = Math.max(1, bh >> 1);
    }
    compMat.uniforms.uRes.value.set(W, H);
  }

  var lightTarget = new THREE.Vector3();
  function render(scene, camera, t) {
    if (refl && rtRefl) {
      camera.updateMatrixWorld();
      camera.getWorldPosition(vA);
      camera.getWorldDirection(vB);
      vC.set(0, 1, 0).applyQuaternion(camera.quaternion);
      var h = refl.waterY;
      reflCam.fov = camera.fov; reflCam.aspect = camera.aspect; reflCam.near = camera.near; reflCam.far = camera.far;
      reflCam.updateProjectionMatrix();
      reflCam.position.set(vA.x, 2 * h - vA.y, vA.z);
      reflCam.up.set(vC.x, -vC.y, vC.z);
      reflCam.lookAt(vA.x + vB.x, 2 * h - (vA.y + vB.y), vA.z + vB.z);
      reflCam.updateMatrixWorld();
      reflVP.set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1).multiply(reflCam.projectionMatrix).multiply(reflCam.matrixWorldInverse);
      refl.uMat.value.copy(reflVP);
      refl.uTex.value = rtRefl.texture;
      for (var ri = 0; ri < refl.hide.length; ri++) refl.hide[ri].visible = false;
      renderer.shadowMap.autoUpdate = false; renderer.shadowMap.needsUpdate = true;   // one shadow pass per frame, shared by both views
      renderer.setRenderTarget(rtRefl);
      renderer.render(scene, reflCam);
      for (var rj = 0; rj < refl.hide.length; rj++) refl.hide[rj].visible = true;
    }
    renderer.info.reset();
    causMat.uniforms.uTime.value = t;
    pass(causMat, causRT);
    renderer.setRenderTarget(rtScene);
    renderer.render(scene, camera);
    stats.tris = renderer.info.render.triangles;
    if (bub) {
      // the bubbles, on their own layer, into their own target: they read the scene they are not part of
      var bu = bub.material.uniforms;
      bu.tScene.value = rtScene.texture; bu.tDepth.value = rtScene.depthTexture;
      bu.uRes.value.set(W, H); bu.uProj.value.copy(camera.projectionMatrix);
      var ac = renderer.autoClear, mask = camera.layers.mask, bg = scene.background;
      renderer.autoClear = false; camera.layers.set(1);
      scene.background = null;   // a Color background force-clears the target even when autoClear is off (alpha 1 over the whole frame)
      renderer.setRenderTarget(rtBub); renderer.setClearColor(0x000000, 0); renderer.clear();
      renderer.render(scene, camera);
      scene.background = bg;
      renderer.autoClear = ac; camera.layers.mask = mask;
    }
    stats.calls = renderer.info.render.calls;

    var ao = aoMat.uniforms;
    ao.tDepth.value = rtScene.depthTexture;
    ao.uProjInv.value.copy(camera.projectionMatrixInverse);
    ao.uProj.value.copy(camera.projectionMatrix);
    ao.uTexel.value.set(1 / W, 1 / H);
    pass(aoMat, rtAoA);
    var ab = aoBlurMat.uniforms;
    ab.tDepth.value = rtScene.depthTexture; ab.uSN.value = camera.near; ab.uSF.value = camera.far;
    ab.tSrc.value = rtAoA.texture; ab.uDir.value.set(1 / rtAoA.width, 0);
    pass(aoBlurMat, rtAoB);
    ab.tSrc.value = rtAoB.texture; ab.uDir.value.set(0, 1 / rtAoA.height);
    pass(aoBlurMat, rtAoA);

    var u = volMat.uniforms;
    u.tDepth.value = rtScene.depthTexture;
    u.uProjInv.value.copy(camera.projectionMatrixInverse);
    u.uCamWorld.value.copy(camera.matrixWorld);
    u.uCamPos.value.setFromMatrixPosition(camera.matrixWorld);
    u.uTime.value = t;
    u.tCaus.value = causRT.texture;
    var sh = key.shadow;
    if (sh && sh.map) {
      u.tShadow.value = sh.map.depthTexture || sh.map.texture;
      u.uShadowMode.value = sh.map.depthTexture ? 1 : 0;
      u.uShadowMatrix.value.copy(sh.matrix);
      u.uSN.value = sh.camera.near;
      u.uSF.value = sh.camera.far;
    }
    key.getWorldPosition(u.uLightPos.value);
    key.target.getWorldPosition(lightTarget);
    u.uLightDir.value.copy(lightTarget).sub(u.uLightPos.value).normalize();
    u.uCosOuter.value = Math.cos(key.angle);
    u.uCosInner.value = Math.cos(key.angle * (1 - key.penumbra));
    u.uDecay.value = key.decay;
    pass(volMat, rtVolA);
    blurMat.uniforms.tSrc.value = rtVolA.texture;
    blurMat.uniforms.uDir.value.set(1 / rtVolA.width, 0);
    pass(blurMat, rtVolB);
    blurMat.uniforms.tSrc.value = rtVolB.texture;
    blurMat.uniforms.uDir.value.set(0, 1 / rtVolA.height);
    pass(blurMat, rtVolA);

    var d = downMat.uniforms;
    d.tSrc.value = rtScene.texture; d.tVol.value = rtVolA.texture; d.uTexel.value.set(1 / W, 1 / H); d.uFirst.value = 1;
    pass(downMat, downs[0]);
    d.uFirst.value = 0;
    for (var i = 1; i < LEVELS; i++) {
      d.tSrc.value = downs[i - 1].texture;
      d.uTexel.value.set(1 / downs[i - 1].width, 1 / downs[i - 1].height);
      pass(downMat, downs[i]);
    }
    var up = upMat.uniforms;
    for (var j = LEVELS - 2; j >= 0; j--) {
      var low = j === LEVELS - 2 ? downs[LEVELS - 1] : ups[j + 1];
      up.tLow.value = low.texture;
      up.tHigh.value = downs[j].texture;
      up.uTexel.value.set(1 / low.width, 1 / low.height);
      pass(upMat, ups[j]);
    }

    var c = compMat.uniforms;
    c.tScene.value = rtScene.texture;
    c.tBub.value = rtBub ? rtBub.texture : null;
    c.tVol.value = rtVolA.texture;
    c.tBloom.value = ups[0].texture;
    c.tDepth.value = rtScene.depthTexture;
    c.tAo.value = rtAoA.texture;
    c.uSN.value = camera.near; c.uSF.value = camera.far;
    c.uProjInv.value.copy(camera.projectionMatrixInverse);
    c.uCamWorld.value.copy(camera.matrixWorld);
    c.uTime.value = t;
    pass(compMat, null);
  }

  function setSamples(n) { samples = n; }

  return { render: render, setSize: setSize, setSamples: setSamples, stats: stats, floatOK: floatOK, caustic: causRT.texture,
    get samples() { return samples; },
    vol: volMat.uniforms, composite: compMat.uniforms, setBubbles: setBubbles, setDust: setDust };
}
