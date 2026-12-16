// ---- the water surface seen from below: the sky and the sun inside Snell's window, a rippling mirror outside it ----
import * as THREE from 'three';
import { NL, WATER_Y, Z_NEAR, Z_FAR, BEAM_Z } from './config.js';
import { NOISE_GLSL } from './environment.js';

var VERT = 'varying vec3 vWP; void main(){ vec4 wp = modelMatrix * vec4(position, 1.0); vWP = wp.xyz; gl_Position = projectionMatrix * viewMatrix * wp; }';
var POOL_Z = (BEAM_Z + 1.5).toFixed(2);

function surfaceMaterial(shared) {
  return new THREE.ShaderMaterial({
    uniforms: { uTime: shared.uTime, uLPos: shared.uLPos, uLDir: shared.uLDir, uCausTex: shared.uCausTex, uWakeA: shared.uWakeA, uWakeB: shared.uWakeB,
      uRipple: shared.uRipple || { value: [0, 1, 2, 3, 4, 5, 6, 7].map(function () { return new THREE.Vector4(0, 0, -100, 0); }) },
      uFog: { value: new THREE.Color(0x0d2a1c) }, uFogD: { value: 0.030 },   // keep in step with scene.fog: olive, not teal
      tRefl: shared.uRefl, uReflMat: shared.uReflMat },
    vertexShader: VERT,
    fragmentShader: [
      'uniform float uTime; uniform vec3 uFog; uniform float uFogD; uniform sampler2D tRefl; uniform mat4 uReflMat;',   // uLPos / uLDir / uCausTex come with NOISE_GLSL
      'uniform vec4 uRipple[8];   // (x, z, start time, strength): where a bubble just burst',
      'uniform vec4 uWakeA[12]; uniform vec4 uWakeB[12];',
      'varying vec3 vWP;',
      NOISE_GLSL,
      'float kWake(vec2 p){',
      '  float s = 0.0;',
      '  for (int i = 0; i < 12; i++) {',
      '    vec4 a = uWakeA[i]; vec4 b = uWakeB[i];',
      '    if (b.w < 0.03) continue;',
      '    vec2 d = p - a.xz; float q = length(d);',
      '    float dy = a.y - ' + WATER_Y.toFixed(2) + ';',
      '    float up = exp(-(dy * dy) / 6.0);',
      '    float amp = min(b.w / 0.75, 1.5) * up;',
      '    float R = 0.9 + 0.9 * a.w;',
      '    s += amp * sin(q * 6.5 - uTime * (5.0 + 2.2 * b.w) + float(i) * 1.9) * exp(-(q * q) / (R * R));',
      '  }',
      '  return s;',
      '}',
      // a burst sends a capillary ring across the surface: about 4 cm between crests, travelling at about 10 cm/s
      'float kRip(vec2 p){',
      '  float s = 0.0;',
      '  for (int i = 0; i < 8; i++) {',
      '    vec4 w = uRipple[i];',
      '    float age = uTime - w.z;',
      '    if (w.w <= 0.0 || age < 0.0 || age > 3.2) continue;',
      '    float x = length(p - w.xy) - 1.1 * pow(age, 0.8);',
      '    s += w.w * exp(-1.5 * age - x * x * 8.0) * cos(x * 15.0);',
      '  }',
      '  return s;',
      '}',
      'float kH(vec2 p){',
      '  return kNoise(vec3(p * 1.1 + vec2(uTime * 0.068, uTime * 0.043), uTime * 0.031)) * 0.60',
      '       + kNoise(vec3(p * 2.9 - vec2(uTime * 0.086, uTime * 0.031), 4.0 + uTime * 0.049)) * 0.28',
      '       + kNoise(vec3(p * 6.7 + vec2(uTime * 0.135, -uTime * 0.105), 9.0)) * 0.12',
      '       + kWake(p) * 0.14 + kRip(p) * 0.024;',
      '}',
      'void main(){',
      '  vec2 p = vWP.xz;',
      '  float e = 0.06;',
      '  float h0 = kH(p), hx = kH(p + vec2(e, 0.0)), hz = kH(p + vec2(0.0, e));',
      '  vec3 n = normalize(vec3(-(hx - h0) / e * 0.55, -1.0, -(hz - h0) / e * 0.55));',
      '  vec3 V = normalize(cameraPosition - vWP);',
      '  float cosI = clamp(dot(n, V), 0.0, 1.0);',
      '  float sinT2 = 1.777 * (1.0 - cosI * cosI);',
      '  float trans = 1.0 - smoothstep(0.80, 1.0, sinT2);',   // 1 inside Snell's window, 0 where the surface is a mirror
      '  vec3 R = reflect(-V, n);',
      // the mirror image: the scene below, rendered from the mirrored camera and displaced by the ripples
      '  vec4 rc = uReflMat * vec4(vWP, 1.0);',
      '  vec2 ruv = rc.xy / rc.w + vec2(n.x, n.z) * 0.075;',   // 0.115 stretched the bright motes into white dashes
      '  vec3 env = texture2D(tRefl, clamp(ruv, 0.002, 0.998)).rgb;',
      // the lit pool has no surface to be mirrored: add its glow along the reflected ray
      '  vec2 ax = vec2(0.0, ' + POOL_Z + ') - vWP.xz;',
      '  float s = clamp(dot(ax, R.xz) / max(dot(R.xz, R.xz), 1e-4), 0.0, 30.0);',
      '  vec2 cl = vWP.xz + R.xz * s - vec2(0.0, ' + POOL_Z + ');',
      '  env += vec3(0.55, 0.62, 0.50) * exp(-dot(cl, cl) / 3.2) * 0.10 * exp(-s * 0.04);',
      // the window: open sky and the sun, squeezed into a cone by refraction
      '  vec3 Td = refract(-V, n, 1.333);',
      '  float up = clamp(Td.y, 0.0, 1.0);',
      '  vec3 sky = mix(vec3(0.40, 0.56, 0.48), vec3(0.92, 0.94, 0.82), pow(up, 0.55)) * 0.62;',   // a dull green overcast, not a blue sky: the canopy is over this pond
      '  vec3 sunDir = normalize(uLPos - vWP);',
      '  float sd = max(dot(Td, sunDir), 0.0);',
      '  sky += vec3(1.0, 0.94, 0.80) * (pow(sd, 1200.0) * 45.0 + pow(sd, 90.0) * 1.7 + pow(sd, 10.0) * 0.26);',
      '  vec3 col = mix(env, sky, trans);',
      '  float d = length(cameraPosition - vWP);',
      '  col = mix(uFog, col, exp(-d * d * uFogD * uFogD));',
      '  gl_FragColor = vec4(col, 1.0);',
      '}'
    ].join(NL),
    side: THREE.DoubleSide
  });
}

export function makeWater(shared) {
  var L = Z_NEAR - Z_FAR + 24;
  var surf = new THREE.Mesh(new THREE.PlaneGeometry(70, L), surfaceMaterial(shared));
  surf.rotation.x = Math.PI / 2;
  surf.position.set(0, WATER_Y, (Z_NEAR + Z_FAR) / 2);
  surf.name = 'water';
  surf.userData.rt = { kind: 'water' };
  return surf;
}
