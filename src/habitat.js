// ---- the habitat: in portrait the picture is the reference site's own photograph ----
// The reference site does not build a 3D stream at all.  It puts one real photograph behind
// everything and then does all of its lighting *on the photograph*: the sun cone, the strands
// of light, the caustics on the substrate, the water column between the banks, the dark
// recesses, even the soft shadows the fish throw down the light path.  Portrait here runs the
// same way, with the same shader ported over, because a photograph that is only sampled and
// then tone-mapped comes out flat and grey: mean/p10 in the reference's own frame are 0.279 /
// 0.017, and the plain photograph gives about 0.22 / 0.05.
//
// The shader computes a display-space colour (it is written for direct output, like theirs).
// We store it LINEARISED in the HDR target, and the composite pass reads it straight back for
// every pixel nothing was drawn on, so the backdrop reaches the screen untouched.
import * as THREE from 'three';

export var HAB_WIDE = 'assets/photo/mature-wide-VGTVLZPF.webp';
export var HAB_TALL = 'assets/photo/mature-tall-ZVJUMRYX.webp';

// the reference's soft-cover rule: xt = screen aspect / photograph aspect, each axis scaled by
// a fractional power of the mismatch, so the picture is never letterboxed and never stretched
// much either.  0.5625 is the tall shot's aspect, 1.7778 the wide one's.
export function habitatCrop(aspect, portrait) {
  var photoAspect = portrait ? 0.5625 : 1.7778;
  var xt = aspect / photoAspect;
  return [
    0.987 * Math.min(1, Math.pow(xt, portrait ? 0.29 : 0.31)),
    0.987 * Math.min(1, Math.pow(1 / xt, 0.39))
  ];
}

var PRELUDE = [
  'uniform float uTime;',
  'uniform float uAspect;',
  'uniform float uSilt;',
  'uniform vec3 uPlumes[4];',
  'uniform sampler2D uNoise;',
  'uniform vec2 uSun;',
  'uniform vec2 uDrift;',
  'uniform sampler2D uHabitat;',
  'uniform vec2 uCrop;',
  'uniform vec3 uShadows[8];',
  'varying vec2 vHuv;',
  'float noise2(vec2 p) {',
  '  vec2 f = fract(p);',
  '  return texture2D(uNoise, (floor(p) + f * f * (3. - 2. * f) + .5) / 256.).x;',
  '}',
  // the same attenuated sun cone in the water, on the fish and on motes
  'float cone(vec2 uv) {',
  '  float d = 1. - uv.y;',
  '  float a = (uv.x - uSun.x - d * (.54 - uSun.x)) / (.069 + .142 * d);',
  '  return exp(-1.72 * a * a);',
  '}',
  'float rays(vec2 uv) {',
  '  float t = uTime * .31;',
  '  float h = 1.0 - uv.y;',
  '  float r = (uv.x - uSun.x - (.54 - uSun.x) * h) / (.46 + h);',
  '  float soft = noise2(vec2(r * 13. + t * .26, t * .34));',
  '  float middle = noise2(vec2(r * 34. + soft * .86 - t * .48, 31. + t * .32));',
  '  float hard = noise2(vec2(r * 95. + middle * .94 + t * .76, 5. + t * .52));',
  '  float strands = .68 * (soft - .5) + .48 * (middle - .5) + .33 * (hard - .5);',
  '  return cone(uv) * (1.012 + strands * (.89 - .48 * h));',
  '}',
  'float glimmer(vec2 p) {',
  '  float t = uTime * .39;',
  '  vec2 brush = vec2(noise2(p * 3. + vec2(t * .33, -t * .27)), noise2(p * 2.8 - vec2(t * .2, -t * .28)));',
  '  p += (brush - .5) * .35;',
  '  float a = noise2(p * 6.1 + vec2(t * .34, t * .43));',
  '  float b = noise2(p * 5.8 + vec2(77. - t * .36, -t * .28));',
  '  return pow(max(0., 1. - abs(a - b)), 12.);',
  '}',
  // three non-uniform samples of drifting suspended matter along the sightline
  'vec3 scatterWater(vec3 color, vec2 uv, float path, float beam) {',
  '  vec2 p = (uv - .5) * vec2(uAspect, 1.);',
  '  vec2 current = vec2(-.011, .007) * uTime;',
  '  vec2 eddy = vec2(noise2(4.2 * p + current), noise2(4.1 * p + current.yx + 4.)) - .5;',
  '  vec2 s = p + eddy * .045;',
  '  float a = noise2((s + current) * 4.1);',
  '  float b = noise2((s * .9 + current * 1.36) * 8.3 + 73.);',
  '  float d = noise2((p + current * .74) * 21. + a * .75);',
  '  float density = .67 + .45 * a + .26 * b + .16 * d;',
  '  float bottom = 1. - smoothstep(.065, .40, uv.y + .092 * eddy.x);',
  '  float optical = path * density * (.046 + 1.58 * pow(uSilt, 1.47)) * (1. + bottom * .47);',
  '  float dust = 0.;',
  '  for (int i = 0; i < 4; i++) {',
  '    vec3 w = uPlumes[i];',
  '    float age = uTime - w.z;',
  '    if (age > 0. && age < 8.) {',
  '      vec2 delta = (uv - w.xy) * vec2(uAspect, 1.);',
  '      delta.y += age * .022;',
  '      delta.x -= age * .004;',
  '      delta += eddy * min(age * .053, .061);',
  '      delta /= vec2(.018, .013) + sqrt(age) * vec2(.064, .043);',
  '      dust += exp(-dot(delta, delta) * 1.62 - age * .38) * smoothstep(0., .26, age);',
  '    }',
  '  }',
  '  optical += dust * (.12 + uSilt * .36) * (.62 + .78 * d) * min(1., path * 2.7);',
  '  vec3 transmittance = exp(-optical * vec3(1.15, .944, 1.03));',
  '  vec3 veil = mix(vec3(.102, .186, .151), vec3(.306, .327, .224), uSilt);',
  '  veil += vec3(.037, .024, .003) * bottom + .055 * (b - .5);',
  '  veil += vec3(.418, .431, .362) * beam * (.85 + .24 * a);',
  '  veil += dust * vec3(.202, .137, .046);',
  '  return mix(veil, color, transmittance);',
  '}',
  'vec3 toLinear(vec3 c) { return mix(c / 12.92, pow((c + .055) / 1.055, vec3(2.4)), step(vec3(.04045), c)); }'
].join('\n');

var FRAG = [
  'void main() {',
  '  float t = uTime;',
  '  vec2 uv = vHuv;',
  '  vec2 p = (uv - .5) * vec2(uAspect, 1.);',
  '  vec2 st = p * vec2(1., 1.24);',
  '  vec2 motion = vec2(noise2(st * 4. + vec2(t * .21, t * .22)), noise2(st * 4.8 - vec2(t * .13, t * .23))) - .5;',
  '  vec2 fine = vec2(noise2(st * 14. - vec2(t * .39, t * .61)), noise2(st * 11. + vec2(t * .26, -t * .51))) - .5;',
  '  // only the thin upper meniscus refracts: rocks and the planted banks stay in register',
  '  float bank = smoothstep(.223, .482, abs(uv.x - .49));',
  '  float crown = smoothstep(.68, .965, uv.y);',
  '  float slope = 1. - smoothstep(.04, .19, uv.y);',
  '  vec2 warp = vec2(.00062 * sin(t * .93 + st.y * 83. + motion.x * 3.), .00021 * cos(st.x * 21. + t * .82)) * smoothstep(.945, 1., uv.y);',
  '  vec2 coord = .5 + (uv - .5) * uCrop + warp / vec2(uAspect, 1.);',
  '  vec3 c = texture2D(uHabitat, coord).rgb;',
  '  float l = dot(c, vec3(.299, .587, .114));',
  '  float leaves = smoothstep(.02, .24, c.g - c.r * .63) * (.19 + .81 * bank);',
  '  float ray = rays(uv + warp * .75);',
  '  float beam = cone(uv);',
  '  float voidMask = (1. - bank * .94) * (1. - slope * .74);',
  '  float surface = sin(t * 1.12 + motion.y * 1.86 + st.x * 17.);',
  '  vec2 pp = vec2(st.x + .23 * st.y, st.y * 1.1 + min(uv.y - .16, 0.) * 2.35);',
  '  float caustic = glimmer(pp * 1.95);',
  '  // dappled leaf illumination and refracted sunlight on the substrate',
  '  c *= .945 + .16 * motion.x + .045 * surface * crown;',
  '  float stone = bank * .68 + smoothstep(.17, .42, l) * slope;',
  '  c += (.32 * c + .008) * vec3(1., 1., .73) * (leaves * bank + .74 * stone + .32 * crown) * caustic;',
  '  vec3 scattering = vec3(.91, .982, .832);',
  '  float striation = ray - .82 * beam;',
  '  c += scattering * voidMask * (.147 * ray + .122 * striation) * (.8 + .2 * uv.y);',
  '  c += vec3(.92, .96, .8) * pow(ray, 2.) * .045 * smoothstep(.06, .8, uv.y);',
  '  // soft shadows from fish moving through the light path',
  '  float shade = 0.;',
  '  for (int i = 0; i < 8; i++) {',
  '    vec3 f = uShadows[i];',
  '    float below = f.y - uv.y;',
  '    float along = uv.x - f.x - below * (.54 - uSun.x);',
  '    float k = along / (.023 + f.z + max(below, 0.) * .051);',
  '    shade += smoothstep(.00, .046, below) * exp(-k * k * 2.7 - max(0., below) * 8.);',
  '  }',
  '  c *= 1. - min(.25, shade * (.038 + .145 * beam));',
  '  c += scattering * (.012 + .041 * beam) * (motion.x + fine.y * .38) * voidMask;',
  '  c += vec3(.016, .032, .031) * voidMask;',
  '  // the planted banks sit close to the glass; the ravine and the sand behind them are seen',
  '  // through a longer column of water',
  '  float recess = (1. - smoothstep(.13, .395, abs(uv.x - .5) + motion.x * .037));',
  '  float back = recess * (1. - .87 * crown) * (1. - .72 * slope);',
  '  float path = (.085 + .16 * bank * (1. - bank) + 1.19 * back) * (1. - .88 * smoothstep(.38, .95, l));',
  '  c = scatterWater(c, uv, path, ray);',
  '  c *= 1. - .37 * (1. - smoothstep(.04, .31, uv.x)) * (1. - crown * .57);',
  '  gl_FragColor = vec4(toLinear(max(vec3(0.), c)), 1.);',
  '}'
].join('\n');

export function makeHabitat() {
  // the reference drives its noise from a 256^2 random texture: one fetch instead of eight hashes
  var n = 256, data = new Uint8Array(n * n), seed = 9876543;
  for (var i = 0; i < data.length; i++) { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; data[i] = seed >>> 24; }
  var noise = new THREE.DataTexture(data, n, n, THREE.RedFormat);
  // LinearFilter, not Nearest: noise2() offsets the lookup by a smoothed fraction and lets the
  // hardware interpolate between the four corner texels.  With Nearest the same code samples one
  // texel per cell and the whole picture breaks into hard-edged blocks.
  noise.minFilter = noise.magFilter = THREE.LinearFilter;
  noise.wrapS = noise.wrapT = THREE.RepeatWrapping;
  noise.needsUpdate = true;

  var mat = new THREE.ShaderMaterial({
    uniforms: {
      tPhoto: { value: null }, uHabitat: { value: null }, uCrop: { value: new THREE.Vector2(1, 1) },
      uTime: { value: 0 }, uAspect: { value: 1 }, uSilt: { value: 0.45 },
      uNoise: { value: noise }, uSun: { value: new THREE.Vector2(0.3, 1) }, uDrift: { value: new THREE.Vector2() },
      uPlumes: { value: [new THREE.Vector3(0, 0, -15), new THREE.Vector3(0, 0, -15), new THREE.Vector3(0, 0, -15), new THREE.Vector3(0, 0, -15)] },
      uShadows: { value: [new THREE.Vector3(-9, -9, 0), new THREE.Vector3(-9, -9, 0), new THREE.Vector3(-9, -9, 0), new THREE.Vector3(-9, -9, 0),
                           new THREE.Vector3(-9, -9, 0), new THREE.Vector3(-9, -9, 0), new THREE.Vector3(-9, -9, 0), new THREE.Vector3(-9, -9, 0)] }
    },
    // a clip-space quad: covers the viewport whatever the camera does, including the
    // view-offset zoom, and never has to be repositioned
    vertexShader: 'varying vec2 vHuv; void main(){ vHuv = position.xy + 0.5; gl_Position = vec4(position.xy * 2.0, 1.0, 1.0); }',
    fragmentShader: PRELUDE + '\n' + FRAG,
    depthTest: false, depthWrite: false, toneMapped: false
  });
  var mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = -1000;
  mesh.visible = false;
  return { mesh: mesh, uniforms: mat.uniforms };
}

// both photographs, loaded once: crossing the portrait breakpoint then costs nothing
export function loadHabitatPhotos(onReady) {
  var loader = new THREE.TextureLoader();
  var out = { wide: null, tall: null };
  var left = 2;
  function put(key, url) {
    loader.load(url, function (t) {
      // NO colour-space decode: this shader does all of its lighting in display space, exactly like
      // the reference's, and linearising the photograph before it would make every value darker
      // than the maths assumes.  The shader linearises its own result at the very end instead.
      t.colorSpace = THREE.NoColorSpace;
      t.minFilter = THREE.LinearFilter;
      t.magFilter = THREE.LinearFilter;
      t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
      t.anisotropy = 4;
      out[key] = t;
      if (--left === 0 && onReady) onReady(out);
    }, undefined, function () { if (--left === 0 && onReady) onReady(out); });
  }
  put('wide', HAB_WIDE);
  put('tall', HAB_TALL);
  return out;
}
