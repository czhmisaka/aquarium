// ---- the reference site's goldfish, ported ----
// The reference (http://136.0.110.43/aquarium/) swims one fish: a 8,912-vertex body mesh with a
// real photograph on it, a procedural eye, four colour ways, and fins that are generated from
// splines and shaded as translucent rayed tissue.  This module is that fish, unchanged in shape,
// texture and shading, with its lighting adapted to this scene.
//
//   assets/refish_body.bin        the body mesh exactly as the reference ships it
//                                 (uint32 nverts, uint32 nindices, then pos3/nrm3/uv2/eye1 floats,
//                                 then uint16 indices)
//   assets/photo/gold-VXQ4NO5W.webp   the skin photograph
//
// The model is authored with its length on +X (nose at +0.5), back on +Y and thickness on Z.  The
// school here swims nose-first along +Z, so every shader bends in the model's own frame and then
// turns it into ours with (x, y, z) -> (-z, y, x), which is a rotation, not a mirror.
import * as THREE from 'three';

export var REF_BODY_URL = 'assets/refish_body.bin';
export var REF_SKIN_URL = 'assets/photo/gold-VXQ4NO5W.webp';

// ----------------------------------------------------------------------------- geometry
export function buildBodyGeometry(buf) {
  var dv = new DataView(buf);
  var nv = dv.getUint32(0, true), ni = dv.getUint32(4, true);
  var f = new Float32Array(buf, 8, nv * 9);
  var idx = new Uint16Array(buf, 8 + nv * 36, ni);
  var pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3), uv = new Float32Array(nv * 2), eye = new Float32Array(nv);
  for (var i = 0; i < nv; i++) {
    var o = i * 9;
    pos[i * 3] = f[o]; pos[i * 3 + 1] = f[o + 1]; pos[i * 3 + 2] = f[o + 2];
    nrm[i * 3] = f[o + 3]; nrm[i * 3 + 1] = f[o + 4]; nrm[i * 3 + 2] = f[o + 5];
    uv[i * 2] = f[o + 6]; uv[i * 2 + 1] = f[o + 7];
    eye[i] = f[o + 8];
  }
  var g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setAttribute('eye', new THREE.BufferAttribute(eye, 1));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.computeBoundingBox();
  g.computeBoundingSphere();
  return g;
}

// The fins: a ribbon per fin, swept along a Catmull-Rom spine, with a cubic Bezier across it.
// type 0 caudal, 1 dorsal, 2 pelvic, 3 anal, 4 pectoral; uv = (across, along), finData = (type, side, along count).
export function buildFinGeometry() {
  var pos = [], uv = [], fin = [], idx = [];
  var FL = 0, LG = 1, UG = 2, NG = 3, FG = 4, TAU = Math.PI * 2;
  function strip(type, side, along, across, spine, profile) {
    var curve = new THREE.CatmullRomCurve3(spine.map(function (v) { return new THREE.Vector3(v[0], v[1], v[2]); }));
    var d = 4 * along, base = pos.length / 3, pt = new THREE.Vector3();
    for (var v = 0; v <= d; v++) {
      var m = v / d;
      curve.getPoint(m, pt);
      var sp = [pt.x, pt.y, pt.z];
      var c4 = profile(m, sp), p = c4[0], E = c4[1], T = c4[2], S = c4[3];
      var R = (m * along + 0.03 * Math.sin(13 * m)) * TAU;
      var b = (1 - Math.cos(R)) * 0.005 + (type === FL ? 0.023 * Math.pow(Math.sin(23 * m + 0.6 * side), 16) : 0);
      for (var w = 0; w <= across; w++) {
        var P = w / across, y = P - b * Math.pow(P, 6), u = 1 - y;
        var C = u * u * u * p[0] + 3 * u * u * y * E[0] + 3 * u * y * y * T[0] + y * y * y * S[0];
        var N = u * u * u * p[1] + 3 * u * u * y * E[1] + 3 * u * y * y * T[1] + y * y * y * S[1];
        var Z = u * u * u * p[2] + 3 * u * u * y * E[2] + 3 * u * y * y * T[2] + y * y * y * S[2];
        var G = Math.cos(R + 0.6 * P) * (type === FL ? 0.0028 : 0.0011);
        pos.push(C, N, (side || 1) * (Z + G * P));
        uv.push(P, m);
        fin.push(type, side, along);
        if (w && v) {
          var V = base + v * (across + 1) + w, B = V - across - 1;
          idx.push(B - 1, B, V, V, V - 1, B - 1);
        }
      }
    }
  }
  [-1, 1].forEach(function (o) {
    strip(FL, o, 18, 23,
      [[-1.113, .307, .066], [-1.168, .295, .071], [-1.135, .244, .085], [-.952, .124, .113], [-.892, .066, .123], [-.918, .017, .134],
       [-.996, -.046, .165], [-1.101, -.116, .194], [-1.166, -.196, .205], [-1.194, -.286, .207], [-1.159, -.313, .183]],
      function (a, l) {
        l[0] += o * (a - .42) * .071; l[1] += o * (.014 + .012 * Math.sin(a * 9)); l[2] += .028 * Math.sin(a * 14 + o);
        return [[-.451, .087 - .092 * a, .018], [-.605, .128 - .179 * a, .021 + .012 * a],
                [l[0] * .63 - .255, .39 - .65 * a, .061 + .065 * a + .026 * Math.sin(14 * a + .5)], l];
      });
  });
  [-1, 1].forEach(function (o) {
    strip(UG, o, 11, 12,
      [[.118, -.282, .219], [.072, -.298, .24], [.024, -.274, .246], [-.007, -.21, .233], [.001, -.167, .213], [.046, -.136, .19]],
      function (a, l) {
        return [[.227 - .031 * a, -.115 + .045 * a, .089 + .032 * a], [.21 - .067 * a, -.174 + .077 * a, .145 + .029 * a],
                [l[0] + .047, l[1] + .031 * (1 - a), l[2] - .007], l];
      });
  });
  [-1, 1].forEach(function (o) {
    strip(NG, o, 8, 10,
      [[-.155, -.351, .101], [-.2, -.353, .124], [-.233, -.315, .142], [-.237, -.261, .136], [-.206, -.215, .096]],
      function (a, l) {
        return [[-.026 - a * .081, -.192 + .014 * a, .041], [-.052 - a * .102, -.252 + .055 * a, .074],
                [l[0] + .044, l[1] + .008, l[2] + .008], l];
      });
  });
  strip(LG, 0, 15, 15,
    [[-.041, .403, .001], [-.082, .404, .006], [-.143, .375, .003], [-.218, .324, -.008], [-.287, .272, .005], [-.361, .222, .007],
     [-.427, .163, -.01], [-.423, .14, -.009]],
    function (o, a) {
      var l = .105 - .449 * o, c = (.5 + l) * 10, h = [.1, .115, .17, .228, .263, .267, .247, .21], u = Math.floor(c);
      var f = h[u] + (h[u + 1] - h[u]) * (c - u) - .017;
      return [[l, f, 0], [l * .65 + a[0] * .35 + .028 * (1 - o), f * .63 + a[1] * .37 + .015, 0],
              [a[0] + .056 - .03 * o, a[1] - .003, .009 * Math.sin(13 * o)], a];
    });
  strip(FG, 0, 8, 10,
    [[-.411, -.234, .016], [-.455, -.221, .006], [-.458, -.156, -.01], [-.433, -.106, .002], [-.397, -.063, .006]],
    function (o, a) {
      return [[-.221 - .147 * o, -.119 + .079 * o, 0], [-.29 - o * .099, -.177 + .114 * o, .003],
              [a[0] + .044, a[1] + .005, .002], a];
    });
  var g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setAttribute('finData', new THREE.Float32BufferAttribute(fin, 3));
  g.setIndex(idx);
  g.computeBoundingBox();
  g.computeBoundingSphere();
  return g;
}

// ----------------------------------------------------------------------------- shaders
var NL = String.fromCharCode(10);

// the body wave, in the model's own frame: uPhase / uPower / uTurn are per-fish here, driven by
// the school's steering (tail-beat phase, beat amplitude, turn rate)
var BEND = [
  'attribute float aBeat; attribute float aAmp; attribute float aBend; attribute float aVariant; attribute float aSeed;',
  'uniform float uTime;',
  'vec3 bend(vec3 p){',
  '  float s = max(0., .09 - p.x);',
  '  float phase = aBeat - 3.65*s;',
  '  float pw = clamp(aAmp, 0., 1.);',
  '  float flex = .117 + .173*pw;',
  '  float side = s*(.36 + .48*s)*flex*sin(phase);',
  '  float turn = aBend*s*s*.33;',
  '  float theta = flex*(.36 + s)*sin(phase) - s*(.36 + .45*s)*3.65*flex*cos(phase) + .66*aBend*s;',
  '  theta = clamp(theta, -.96, .96);',
  '  p.x += .48*s*(turn*turn + .29*flex*flex) + p.z*sin(theta);',
  '  p.z = cos(theta)*p.z + side + turn;',
  '  float breath = sin(uTime*5.7 + aBeat*.18);',
  '  float face = smoothstep(.43, .49, p.x);',
  '  p.z *= 1. + (.013 + .015*breath)*exp(-240.*(p.x - .21)*(p.x - .21));',
  '  p.y -= face*(1. - smoothstep(-.012, .003, p.y))*(.003*(1. + breath));',
  '  p.x += face*(.003*breath);',
  '  return p;',
  '}',
  'vec3 toOurs(vec3 p){ return vec3(-p.z, p.y, p.x); }'
].join(NL);

var COMMON_FRAG = [
  'uniform sampler2D uNoise; uniform sampler2D uCausTex; uniform vec3 uLPos; uniform vec3 uLDir; uniform float uGain;',
  'uniform sampler2D tShadow; uniform mat4 uShadowMatrix; uniform float uShadowMode; uniform float uSN; uniform float uSF;',
  '#include <packing>',
  // is this point lit by the key light?  same test the volumetric pass uses
  'float kShadowVis(vec3 pos){',
  '  vec4 sc = uShadowMatrix * vec4(pos, 1.0);',
  '  vec3 s = sc.xyz / sc.w;',
  '  if (sc.w <= 0.0 || s.x <= 0.0 || s.x >= 1.0 || s.y <= 0.0 || s.y >= 1.0 || s.z >= 1.0) return 1.0;',
  '  vec4 t = texture2D(tShadow, s.xy);',
  '  float sd = uShadowMode > 0.5 ? t.r : unpackRGBAToDepth(t);',
  '  float lz = (2.0 * uSN * uSF) / (uSF + uSN - (2.0 * s.z - 1.0) * (uSF - uSN));',
  '  float ld = (2.0 * uSN * uSF) / (uSF + uSN - (2.0 * sd - 1.0) * (uSF - uSN));',
  '  return step(lz - 0.09, ld);',
  '}',
  'float noise2(vec2 p){',
  '  vec2 f = fract(p);',
  '  return texture2D(uNoise, (floor(p) + f*f*(3. - 2.*f) + .5)/256.).x;',
  '}',
  'float kCaustic(vec3 P){ vec2 l = uLDir.xz / min(uLDir.y, -0.05); return texture2D(uCausTex, (P.xz - uLPos.xz - (P.y - uLPos.y) * l) * 0.16).r; }',
  // the reference lights its fish against its own photograph (a sun cone at a fixed screen spot).
  // Here the same recipe reads this scene's light shaft and caustics instead, and keeps the floor
  // that makes their fish glow in the dark water: lum ~ .6-.9 of the albedo wherever they are.
  'vec3 fishLight(vec3 srgb, vec3 pos){',
  '  float shf = 1.0 - smoothstep(1.6, 3.4, length(vec2(pos.x, (pos.z - (' + 'MIDZ' + ')) * 0.75)));',
  '  float horizon = 1. - smoothstep(1.2, 4.2, abs(pos.x));',
  '  float nearEye = smoothstep(18., 6., distance(cameraPosition, pos));',
  '  float focus = .12 + .15*nearEye;',
  '  float vis = kShadowVis(pos);',   // under the ferns the sun is cut off
  '  float sun = (.42*shf + horizon*.26) * vis;',
  '  float caustic = kCaustic(pos);',
  '  float lum = .475 + focus + sun*.66 + (.087 + .17*shf)*caustic*vis;',
  '  vec3 color = srgb*vec3(1., .995, .97)*lum;',
  '  color += vec3(.93, 1., .73)*shf*.058;',
  '  vec3 excess = max(color - .817, 0.);',
  '  color -= excess*excess/(.232 + excess);',
  '  float fog = .014 + .11*(1. - nearEye) + shf*(.018 + .072*(1. - nearEye));',
  '  vec3 water = vec3(.082, .178, .104) + shf*vec3(.32, .35, .25);',   // the scene water is olive, not teal: see the photograph in assets/photo
  '  vec3 d = mix(color, water, fog);',
  '  // the pipeline tone-maps everything it draws, so hand it the display colour pre-compensated',
  '  vec3 lin = mix(d/12.92, pow((d + .055)/1.055, vec3(2.4)), step(vec3(.04045), d));',
  '  return lin * uGain;',
  '}'
].join(NL);

var BODY_VERT = [
  'attribute float eye;',
  'varying vec2 vUV; varying vec3 vLocal; varying vec3 vP; varying vec3 vNormal; varying float vEye; varying float vVariant; varying float vSeed;',
  BEND,
  'void main(){',
  '  vec3 p = bend(position);',
  '  vec3 along = (bend(position + vec3(.003, 0., 0.)) - p)/.003;',
  '  vec3 across = (bend(position + vec3(0., 0., .003)) - p)/.003;',
  '  vec3 n = normal.x*cross(vec3(0., 1., 0.), across) + normal.y*cross(across, along) + normal.z*cross(along, vec3(0., 1., 0.));',
  '  vec3 q = toOurs(p);',
  '  vec3 nq = toOurs(n);',
  '  vNormal = normalize(mat3(modelMatrix) * (mat3(instanceMatrix) * nq));',
  '  vLocal = position;',
  '  vUV = uv;',
  '  vEye = eye;',
  '  vVariant = aVariant; vSeed = aSeed;',
  '  vec4 world = modelMatrix * instanceMatrix * vec4(q, 1.);',
  '  vP = world.xyz;',
  '  gl_Position = projectionMatrix * viewMatrix * world;',
  '}'
].join(NL);

var BODY_FRAG = [
  'uniform sampler2D uSkin;',
  'varying vec2 vUV; varying vec3 vLocal; varying vec3 vP; varying vec3 vNormal; varying float vEye; varying float vVariant; varying float vSeed;',
  COMMON_FRAG,
  'void main(){',
  '  vec3 n = normalize(vNormal);',
  '  vec3 v = normalize(cameraPosition - vP);',
  '  vec3 key = normalize(vec3(-.32, .93, .19));',
  '  float rim = pow(1. - max(0., dot(n, v)), 3.);',
  '  float nl = dot(n, key);',
  '  vec3 halfVec = normalize(v + key);',
  '  float nh = max(0., dot(n, halfVec));',
  '  vec3 c;',
  '  if (vEye > .5) {',
  '    vec2 q = (vUV - .5)*2.;',
  '    float r = length(q);',
  '    float lens = 1. - smoothstep(.522, .604, r);',
  '    float ring = sin(58.*atan(q.y, q.x))*.077 + noise2(q*18.)*.29;',
  '    vec3 iris = mix(vec3(.28, .072, .012), vec3(1., .616, .195), ring + .35 - .36*q.y);',
  '    iris += vec3(.34, .24, .10)*exp(-500.*(r - .596)*(r - .596));',
  '    iris *= 1. - .6*smoothstep(.72, .96, r);',
  '    c = mix(iris, vec3(.021, .013, .017), lens);',
  '    c += vec3(.098, .132, .17)*smoothstep(.04, .36, q.y)*lens;',
  '    c += vec3(.96, .99, 1.)*(3.0*pow(nh, 142.) + .42*pow(nh, 28.));',
  '    c += vec3(.38, .46, .5)*rim;',
  '  } else {',
  '    vec3 albedo = texture2D(uSkin, vUV).rgb;',
  '    float shine = dot(albedo, vec3(.36, .50, .14));',
  '    float pigment = max(0., albedo.r - .57*albedo.b);',
  '    vec2 map = vec2(vLocal.x, vLocal.y + .4*abs(vLocal.z));',
  '    float stipple = noise2(map*55. + vSeed);',
  '    float dapple = noise2(map*6. + vSeed) + .3*noise2(map*13.) + .14*stipple;',
  '    vec3 pearl = vec3(1., .984, .94)*(.099 + .914*shine) + vec3(.049, .086, .102);',
  '    if (vVariant > .5 && vVariant < 1.5) {',
  '      float mask = smoothstep(.629, .707, dapple + .29*smoothstep(.26, .39, map.x) + .25*map.y);',
  '      albedo = mix(pearl, albedo*vec3(1., .73, .76), mask);',
  '    } else if (vVariant > 1.5 && vVariant < 2.5) {',
  '      albedo = mix(vec3(albedo.r, albedo.g*1.2 + .122*pigment, albedo.b + .115), pearl, .27);',
  '    } else if (vVariant > 2.5) {',
  '      albedo *= vec3(1.02, .65, .75);',
  '      albedo = mix(albedo, pearl, .8*smoothstep(.78, .95, dapple - .39*map.y));',
  '    }',
  '    float flank = 1. - smoothstep(.15, .245, vLocal.x);',
  '    float dorsal = smoothstep(.835, .994, n.y)*smoothstep(.035, .165, vLocal.y);',
  '    float breaks = noise2(vLocal.xz*vec2(31., 28.) + vSeed);',
  '    albedo = mix(albedo, albedo*.65 + vec3(.33, .158, .04)*(.76 + breaks*.38), dorsal);',
  '    float scale = .035*stipple + .20*smoothstep(.42, .84, shine);',   // more of the flank carries scales that catch the light
  '    vec3 pert = vec3(noise2(map*vec2(49., 25.)), noise2(map*vec2(38., 33.) + 34.), .5) - .5;',
  '    float fleck = pow(max(dot(normalize(n + pert*.66), halfVec), 0.), 26.)*flank;',   // deeper normal jitter, broader glints
  '    float spec = .17*pow(nh, 12.) + .34*pow(nh, 72.) + .20*pow(nh, 260.) + fleck*scale*4.6;',   // stronger broad sheen, a tight glint, and brighter scale flecks
  '    c = albedo*(.844 + .265*nl + .077*smoothstep(.08, .23, vLocal.y));',
  '    c += vec3(1., .898, .627)*spec;',
  '    float root = 1. - smoothstep(-.502, -.449, vLocal.x);',
  '    vec3 base = (vVariant > 1.5 && vVariant < 2.5) ? vec3(.96, .69, .29) : vec3(.93, .29, .043);',
  '    if ((vVariant > .5 && vVariant < 1.5) || vVariant > 2.5) base = vec3(.928, .18, .041);',
  '    c = mix(c, base*(.88 + .13*nl), root*.79);',
  '    c += rim*vec3(.41, .345, .219)*(.46 + .54*nl);',
  '    c += vec3(.014, .046, .044)*(.6 - .4*nl);',
  '    float lip = 1. - smoothstep(.0005, .004, abs(vLocal.y + .001));',
  '    c *= 1. - lip*smoothstep(.466, .495, vLocal.x)*.7;',
  '  }',
  '  gl_FragColor = vec4(fishLight(c, vP), 1.0);',
  '}'
].join(NL);

var FIN_VERT = [
  'attribute vec3 finData;',
  'varying vec2 finUV; varying vec3 finInfo; varying vec3 finWorld; varying float vVariant;',
  BEND,
  'void main(){',
  '  float r = uv.x, s = uv.y;',
  '  float side = finData.y;',
  '  vec3 p = position;',
  '  float beat = aBeat - 1.55*r;',
  '  float drift = 2.13*uTime + 0.64*aBeat;',
  '  float pw = clamp(aAmp, 0., 1.);',
  '  if (finData.x < 0.5) {',
  '    float sweep = sin(beat - 0.7 + 0.9*s);',
  '    float wave = sin(1.6*beat - 1.0*r + 7.5*s + 0.55*side);',
  '    float veil = r*r*(0.74 + pw*0.26);',
  '    p.z += veil*(.036*wave + side*.033*sweep + .023*sin(drift - r*4.1));',
  '    p.y += veil*(.024*sweep - .013*side*wave + .012*sin(drift - r*3.0 + s*6.0));',
  '    p.x += veil*(.014*wave + .03*abs(aBend));',
  '    p.y += r*(.04 - p.y)*(.105 + .12*cos(beat)*pw);',
  '  } else if (finData.x < 1.5) {',
  '    p.z += r*(.011*sin(beat - 2.5*s) + .019*aBend);',
  '    p.y -= r*(.003 + .014*pw)*(1.0 - s);',
  '  } else if (finData.x < 2.5) {',
  '    float stroke = drift + .95*aBeat - 1.27*r + side*.44;',
  '    float spread = (.39 - .09*pw)*sin(stroke) + side*.26*aBend;',
  '    float swing = .27*cos(stroke - .41) - .16*pw;',
  '    vec2 v = vec2(p.x - .214, p.z*side - .106);',
  '    v = mat2(cos(spread), sin(spread), -sin(spread), cos(spread))*v;',
  '    p.z = side*(.106 + v.y);',
  '    vec2 q = vec2(v.x, p.y + .101);',
  '    p.xy = vec2(.214, -.101) + mat2(cos(swing), sin(swing), -sin(swing), cos(swing))*q;',
  '    p.y += .011*r*r*sin(stroke + 4.0*s);',
  '  } else {',
  '    p.z += r*(.017*sin(beat + side - s) + side*.018*cos(drift - r));',
  '    p.y += r*(.011*cos(beat) + .013*pw);',
  '  }',
  '  finUV = uv;',
  '  finInfo = finData;',
  '  vVariant = aVariant;',
  '  vec4 world = modelMatrix * instanceMatrix * vec4(toOurs(bend(p)), 1.0);',
  '  finWorld = world.xyz;',
  '  gl_Position = projectionMatrix * viewMatrix * world;',
  '}'
].join(NL);

var FIN_FRAG = [
  'varying vec2 finUV; varying vec3 finInfo; varying vec3 finWorld; varying float vVariant;',
  COMMON_FRAG,
  'float bandIntegral(float x, float width){ x += width*.5; return floor(x)*width + min(fract(x), width); }',
  'float finBand(float x, float width, float footprint){',
  '  float dx = max(.052, footprint);',
  '  return (bandIntegral(x + .5*dx, width) - bandIntegral(x - .5*dx, width))/dx;',
  '}',
  'void main(){',
  '  float r = finUV.x, s = finUV.y;',
  '  float isTail = 1.0 - step(.5, finInfo.x);',
  '  float isDorsal = 1.0 - step(.5, abs(finInfo.x - 1.0));',
  '  float cell = s*finInfo.z + .04*sin(s*13.0 + r*1.6) + .032*sin(r*6.1 - s*25.0);',
  '  float split = .245*smoothstep(.32, .78, r + .065*sin(22.0*s));',
  '  float dx = fwidth(cell);',
  '  float thickness = mix(.18, .057, r);',
  '  float rays = min(1.0, finBand(cell - split, thickness, dx) + finBand(cell + split, thickness, dx));',
  '  float threads = finBand(cell*4.0 + .33*r, .12, dx*4.0);',
  '  float leading = min(s, mix(1.0, 1.0 - s, isTail));',
  '  float spine = 1.0 - smoothstep(.002, .017 + min(.02, fwidth(s)*.5), leading);',
  '  float rib = min(1.0, rays*.82 + threads*.23 + spine*.72);',
  '  float fringe = .083*sin(25.0*s + 1.9*r + finInfo.y) + .051*sin(46.0*s - r*3.0)*exp(-dx) + .027*sin(16.0*cell)*exp(-4.0*dx);',
  '  float redWhite = 1.0 - step(.35, abs(vVariant - 1.0));',
  '  float pale = 1.0 - step(.35, abs(vVariant - 2.0));',
  '  float scarlet = step(2.5, vVariant);',
  '  float edge = r + fringe + .12*redWhite - .1*isDorsal - .11*isTail;',
  '  float clear = smoothstep(.39, .94, edge - rib*.095);',
  '  vec3 base = mix(vec3(.92, .245, .021), vec3(1.0, .455, .042), smoothstep(.08, .70, r));',
  '  base = mix(base, vec3(.99, .72, .29), pale*.77);',
  '  base = mix(base, vec3(.91, .145, .048), scarlet*.76 + redWhite*.84);',
  '  vec3 film = mix(base, vec3(1., .912, .789), clear);',
  '  vec3 bone = mix(vec3(1., .69, .224), vec3(1., .983, .922), clear + .14*pale);',
  '  float folds = .53*sin(39.*s + 2.3*r) + .27*sin(72.*s - 3.2*r) + .2*sin(24.*s + 3.*r);',
  '  float marbling = noise2(vec2(s*45., r*6.)) - .5;',
  '  vec3 color = mix(film, bone, rib*(.68 + .11*folds + .13*marbling));',
  '  color *= 1. + .076*folds + .08*marbling;',
  '  vec3 n = normalize(cross(dFdx(finWorld), dFdy(finWorld)));',
  '  vec3 view = normalize(cameraPosition - finWorld);',
  '  vec3 key = normalize(vec3(-.29, .89, .35));',
  '  float facing = abs(dot(n, view));',
  '  float gloss = pow(abs(dot(n, normalize(view + key))), 13.0);',
  '  float sheen = .34*gloss + .16*pow(max(0., 1. - facing), 3.);',
  '  color *= .9 + .16*abs(dot(n, key)) + .075*isDorsal;',
  '  color += vec3(1., .91, .79)*(sheen + .12*threads);',
  '  float alpha = mix(.83, .28, smoothstep(.08, 1.0, r)) + .33*rib;',
  '  alpha -= clear*.12 + isTail*.081;',
  '  alpha += (.106*folds + .09*marbling)*r;',
  '  alpha += .145*(1.0 - facing) + sheen*.6 + isDorsal*.055;',
  '  alpha *= 1.0 - .21*smoothstep(.966, 1.0, r);',
  '  gl_FragColor = vec4(fishLight(color, finWorld), clamp(alpha, .04, .945));',
  '}'
].join(NL);

// ----------------------------------------------------------------------------- materials
function noiseTexture() {
  var n = 256, data = new Uint8Array(n * n), seed = 9876543;
  for (var i = 0; i < data.length; i++) { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; data[i] = seed >>> 24; }
  var t = new THREE.DataTexture(data, n, n, THREE.RedFormat);
  // LinearFilter, not Nearest: noise2() offsets the lookup by a smoothed fraction and lets the
  // hardware interpolate between the four corner texels
  t.minFilter = t.magFilter = THREE.LinearFilter;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.needsUpdate = true;
  return t;
}

export function makeRefFishMaterials(shared, skin, midZ) {
  var noise = noiseTexture();
  var common = { uNoise: { value: noise }, uCausTex: shared.uCausTex, uLPos: shared.uLPos, uLDir: shared.uLDir, uGain: { value: 0.92 },
    tShadow: { value: null }, uShadowMatrix: { value: new THREE.Matrix4() }, uShadowMode: { value: 0 }, uSN: { value: 1 }, uSF: { value: 40 } };
  var fragCommon = COMMON_FRAG.replace('MIDZ', midZ.toFixed(3));
  var body = new THREE.ShaderMaterial({
    uniforms: Object.assign({ uSkin: { value: skin }, uTime: shared.uTime }, common),
    vertexShader: BODY_VERT,
    fragmentShader: BODY_FRAG.replace(COMMON_FRAG, fragCommon),
    side: THREE.DoubleSide
  });
  var fins = new THREE.ShaderMaterial({
    uniforms: Object.assign({ uTime: shared.uTime }, common),
    vertexShader: FIN_VERT,
    fragmentShader: FIN_FRAG.replace(COMMON_FRAG, fragCommon),
    side: THREE.DoubleSide, transparent: true, depthWrite: false
  });
  var depth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide });
  depth.onBeforeCompile = function (sh) {
    sh.uniforms.uTime = shared.uTime;
    sh.vertexShader = BEND + NL + sh.vertexShader.replace('#include <begin_vertex>',
      '#include <begin_vertex>' + NL + 'transformed = bend(transformed);' + NL + 'transformed = toOurs(transformed);');
  };
  return { body: body, fins: fins, depth: depth, common: common };
}

// ----------------------------------------------------------------------------- loading
export function loadRefFish(shared, midZ, onReady) {
  var loader = new THREE.TextureLoader();
  Promise.all([
    fetch(REF_BODY_URL).then(function (r) { return r.arrayBuffer(); }),
    new Promise(function (res) {
      loader.load(REF_SKIN_URL, function (t) {
        // no colour-space decode: the shaders work in display space, exactly like the reference's
        t.colorSpace = THREE.NoColorSpace;
        t.minFilter = THREE.LinearMipmapLinearFilter;
        t.magFilter = THREE.LinearFilter;
        t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
        t.anisotropy = 4;
        res(t);
      }, undefined, function () { res(null); });
    })
  ]).then(function (r) {
    if (!r[0] || !r[1]) { if (onReady) onReady(null); return; }
    var bodyGeo = buildBodyGeometry(r[0]), finGeo = buildFinGeometry();
    var mats = makeRefFishMaterials(shared, r[1], midZ);
    if (onReady) onReady({
      bodyGeometry: bodyGeo, finGeometry: finGeo,
      bodyMaterial: mats.body, finMaterial: mats.fins, depthMaterial: mats.depth, common: mats.common,
      // the whole fish, fins included, spans x from -1.2 (tail tip) to +0.5 (nose): half length .85
      proportions: [0.85, 0.27, 0.17]
    });
  }).catch(function () { if (onReady) onReady(null); });
}
