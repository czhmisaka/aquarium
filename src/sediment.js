// ---- suspended sediment: a coarse 3D Navier–Stokes solver with bed erosion, settling and deposition ----
// Pure JS (no three.js): the renderers upload the density field as a 3D texture and the grains as points.
//   * velocity   stable-fluids advection (semi-Lagrangian) + pressure projection (Gauss–Seidel).  The cleft
//                walls and the sand bed are solid cells, so the cloud really does flow around the rock.
//   * sediment   two classes.  Silt stays up for half a minute, sand drops back in a second or two.  Both are
//                advected by the water, settle at their own velocity, diffuse, and are exchanged with the bed:
//                erosion where the bed shear exceeds a threshold, deposition where it does not.
//   * a churn    a short upward jet.  The projection turns it into a starting vortex ring, which is what a
//                real puff does.  Swimming fish drag the water (and the cloud) along with them.
// The grid is about 0.3 units (3 cm) per cell: coarse, but the flow is smooth at that scale and the fine
// structure of the cloud comes from the renderer's noise.
import { H_FLOOR, WATER_Y, wallSurface } from './config.js';
import { clamp, mulberry32, fbm, smoothstep } from './util.js';

export var GRID = { nx: 22, ny: 24, nz: 42, h: 0.3, x0: -3.3, y0: -6.45, z0: -12.3 };   // y now reaches the water surface (0.75 top)
export var GRAIN_MAX = 720;
export var S_MAX = 4.0;          // density (optical, per unit length) at which the 8-bit texture saturates

var W_SILT = 0.055;              // settling velocity of the silt, units per second (about 5 mm/s)
var W_SAND = 0.42;               // the coarse fraction
var K_SILT = 0.030, K_SAND = 0.012;   // turbulent diffusivity
var U_CRIT = 0.75;               // SUSTAINED bed speed above which the sand is picked up
var ERODE = 1.6;                 // erosion rate per unit excess bed speed
var BED_TAU = 0.12;              // the bed needs shear that lasts: an impulse (a stone's splash) does not scour it
var SILT_SHARE = 0.78;           // what fraction of the eroded mass is fine
var DT = 1 / 20;                 // the solver's own time step: 20 Hz is plenty for a cloud this slow
var BED_K = 9;                   // optical density units per unit of sediment volume fraction
var BED_PHI = 0.45;              // porosity of freshly settled silt: bed rise = settled volume / (1 - phi)
var GS = 10;                     // Gauss–Seidel sweeps per step, warm-started from the last pressure field

// the sand surface: the same formula as floorHeight() in environment.js (kept free of three.js here)
function sandY(x, z) {
  var dunes = fbm(x * 0.21, 7.7, z * 0.21, 3), fine = fbm(x * 0.6, 4.1, z * 0.6, 4), bank = smoothstep(1.5, 3.1, Math.abs(x));
  return -H_FLOOR + dunes * 0.46 + fine * 0.32 - 0.34 + bank * bank * 0.72;
}

export function createSediment(seed) {
  var g = GRID, nx = g.nx, ny = g.ny, nz = g.nz, h = g.h, N = nx * ny * nz;
  var PX = nx + 2, PY = ny + 2, PZ = nz + 2, PXY = PX * PY, NP = PX * PY * PZ;
  var rng = mulberry32(seed || 0x5ed1);
  function f32() { return new Float32Array(NP); }
  var u = f32(), v = f32(), w = f32(), p = f32(), div = f32(), s = f32(), c = f32(), t = f32(), tu = f32(), tv = f32(), tw = f32();
  var solid = new Uint8Array(NP), nmask = new Uint8Array(NP);
  var bedJ = new Int8Array(nx * nz), topOpen = new Int8Array(nx * nz);   // the lowest / highest open cell of each column (-1: none)
  var bedD = new Float32Array(nx * nz);      // how far the bed has moved since the start: negative dug out, positive silted up
  var bedSp = new Float32Array(nx * nz);     // the bed speed, smoothed over BED_TAU (what the erosion law looks at)
  var plumes = null;                       // the vents on the bed that are seeping: a stream of air drags the water up with it
  var bedVer = 0, bedAcc = 0;                 // bumped once enough bed has moved that the sand mesh should be rebuilt
  var BEDK = h / (BED_K * (1 - BED_PHI));
  var stats = { churns: 0, steps: 0, peak: 0, grains: 0 };
  var clock = 0, lastT = -1, acc = 0, idle = true, dirty = true, movingFish = false, lastSmax = 0;

  function I(i, j, k) { return (i + 1) + PX * ((j + 1) + PY * (k + 1)); }

  // ---- the tank, voxelised ----
  var open = [], oi = [], oj = [], ok = [];
  for (var k = 0; k < nz; k++) {
    for (var j = 0; j < ny; j++) {
      var y = g.y0 + (j + 0.5) * h;
      for (var i = 0; i < nx; i++) {
        var x = g.x0 + (i + 0.5) * h, z = g.z0 + (k + 0.5) * h;
        var blocked = y < sandY(x, z) || y > WATER_Y || Math.abs(x) > wallSurface(z, y, x >= 0 ? 1 : -1);   // the free surface is a rigid lid
        solid[I(i, j, k)] = blocked ? 1 : 0;
        if (!blocked) { open.push(I(i, j, k)); oi.push(i); oj.push(j); ok.push(k); }
      }
    }
  }
  for (var q = 0; q < NP; q++) {                       // the ghost layer all round is solid: a closed box
    var qi = q % PX, qj = ((q / PX) | 0) % PY, qk = (q / PXY) | 0;
    if (qi === 0 || qi === PX - 1 || qj === 0 || qj === PY - 1 || qk === 0 || qk === PZ - 1) solid[q] = 1;
  }
  var nOpen = open.length, OQ = Int32Array.from(open), OI = Int16Array.from(oi), OJ = Int16Array.from(oj), OK = Int16Array.from(ok);
  for (var n0 = 0; n0 < nOpen; n0++) {                 // which neighbours are open: read once instead of six times per sweep
    var qq = OQ[n0], m = 0;
    if (!solid[qq - 1]) m |= 1; if (!solid[qq + 1]) m |= 2;
    if (!solid[qq - PX]) m |= 4; if (!solid[qq + PX]) m |= 8;
    if (!solid[qq - PXY]) m |= 16; if (!solid[qq + PXY]) m |= 32;
    nmask[qq] = m;
  }
  // ---- the static shade of the tank: how enclosed each cell is by the voxelised rock and bed ----
  // (used by the volumetric pass to dim the ambient part of the suspended sediment near walls and the floor)
  var shade = new Float32Array(NP);
  var kOff = [1, -1, PX, -PX, PXY, -PXY];
  for (var n1 = 0; n1 < nOpen; n1++) {
    var qs = OQ[n1], occ = 0;
    for (var d1 = 0; d1 < 6; d1++) {
      var o1 = qs + kOff[d1];
      if (solid[o1]) occ += 1.0;
      else if (solid[o1 + kOff[d1]]) occ += 0.45;
    }
    shade[qs] = 1 - 0.62 * Math.min(1, occ / 2.2);
  }
  for (var pass = 0; pass < 2; pass++) {
    for (var n2 = 0; n2 < nOpen; n2++) {
      var qb = OQ[n2], mmb = nmask[qb], sm = shade[qb] * 2, cnt = 2;
      if (mmb & 1) { sm += shade[qb - 1]; cnt++; } if (mmb & 2) { sm += shade[qb + 1]; cnt++; }
      if (mmb & 4) { sm += shade[qb - PX]; cnt++; } if (mmb & 8) { sm += shade[qb + PX]; cnt++; }
      if (mmb & 16) { sm += shade[qb - PXY]; cnt++; } if (mmb & 32) { sm += shade[qb + PXY]; cnt++; }
      t[qb] = sm / cnt;
    }
    for (var n3 = 0; n3 < nOpen; n3++) shade[OQ[n3]] = t[OQ[n3]];
  }

  for (var k2 = 0; k2 < nz; k2++) for (var i2 = 0; i2 < nx; i2++) {
    var bj = -1, tj = -1;
    for (var j2 = 0; j2 < ny; j2++) if (!solid[I(i2, j2, k2)]) { bj = j2; break; }
    for (var j3 = ny - 1; j3 >= 0; j3--) if (!solid[I(i2, j3, k2)]) { tj = j3; break; }
    bedJ[i2 + nx * k2] = bj; topOpen[i2 + nx * k2] = tj;
  }

  function samp(a, qx, qy, qz) {
    if (qx < 0.5) qx = 0.5; else if (qx > PX - 1.5) qx = PX - 1.5;
    if (qy < 0.5) qy = 0.5; else if (qy > PY - 1.5) qy = PY - 1.5;
    if (qz < 0.5) qz = 0.5; else if (qz > PZ - 1.5) qz = PZ - 1.5;
    var i = qx | 0, j = qy | 0, k = qz | 0;
    var fx = qx - i, fy = qy - j, fz = qz - k;
    var b = i + PX * (j + PY * k), b1 = b + PX, b2 = b + PXY;
    var a00 = a[b] + (a[b + 1] - a[b]) * fx, a10 = a[b1] + (a[b1 + 1] - a[b1]) * fx;
    var a01 = a[b2] + (a[b2 + 1] - a[b2]) * fx, a11 = a[b2 + PX] + (a[b2 + PX + 1] - a[b2 + PX]) * fx;   // the (j+1, k+1) corner: b2 + PX, not b2 + 1
    var a0 = a00 + (a10 - a00) * fy, a1 = a01 + (a11 - a01) * fy;
    return a0 + (a1 - a0) * fz;
  }
  function sampleWorld(a, x, y, z) { return samp(a, (x - g.x0) / h + 0.5, (y - g.y0) / h + 0.5, (z - g.z0) / h + 0.5); }
  // the bed's height change (world units) at a point: smooth sample of the column map
  function bedAt(x, z) {
    var fx = (x - g.x0) / h - 0.5, fz = (z - g.z0) / h - 0.5;
    if (fx < 0 || fz < 0 || fx > nx - 1.001 || fz > nz - 1.001) return 0;
    var i = fx | 0, k = fz | 0, tx = fx - i, tz = fz - k;
    var a = bedD[i + nx * k], b = bedD[i + 1 + nx * k], c2 = bedD[i + nx * (k + 1)], d = bedD[i + 1 + nx * (k + 1)];
    return (a + (b - a) * tx) * (1 - tz) + (c2 + (d - c2) * tx) * tz;
  }
  var _vel = [0, 0, 0];
  // the water's velocity at a world point (shared scratch array: read it before calling again)
  function velocityAt(x, y, z) { _vel[0] = sampleWorld(u, x, y, z); _vel[1] = sampleWorld(v, x, y, z); _vel[2] = sampleWorld(w, x, y, z); return _vel; }

  // ---- the churn: something heavy lands on the bed (a thrown stone, a fish's snout) ----
  // A stone does not scoop sand, it punches into it: in a few hundredths of a second it shoves the water above
  // the spot straight down, the bed gives way into a bowl, and the displaced water and sand leave around the
  // rim as a crown — outward and up.  The crown is a ring of rising, outward-moving fluid, so the projection
  // rolls it into a vortex ring: the fine dust rises as an expanding ring, not as a blob from the centre.
  var jets = [];
  function churn(x, z, strength) {
    strength = clamp(strength || 1, 0.4, 2);
    var y = sandY(x, z);
    jets.push({
      x: x, y: y + 0.10, z: z, age: 0,
      R: 0.25 + 0.10 * strength,                         // the footprint
      dur: 0.055 + 0.030 * strength,                     // contact time: the stone stops in the sand within a few hundredths of a second
      U: 58 * strength,                                  // the downward shove, velocity units per second
      crater: 0.17 * strength,                           // depth of the bowl it leaves
      crown: 0.20 + 0.12 * strength,                     // how long the rim keeps throwing sand out
      Uc: 70 * strength,                                 // the crown's shove: outward along the bed, with under half of it upward
      src: 26 * strength,                                  // the fine sand the crown lifts (the crown is brief, so the rate is high)
      rim: 0.055 * strength,                             // the ejecta that falls back just outside the bowl
      grains: Math.round(44 + 50 * strength), gAcc: 0, seed: rng() * 9, str: strength
    });
    stats.churns++;
    idle = false;
  }

  // ---- fish: they drag the water with them ----
  var fishA = null, fishB = null;
  function fish(A, B) { fishA = A; fishB = B; }

  // ---- grains: the coarse fraction, as Lagrangian particles riding the grid velocity ----
  var GN = GRAIN_MAX;
  var gx = new Float32Array(GN), gy = new Float32Array(GN), gz = new Float32Array(GN), gvx = new Float32Array(GN), gvy = new Float32Array(GN), gvz = new Float32Array(GN),
    gs = new Float32Array(GN), gl = new Float32Array(GN), ga = new Float32Array(GN), gst = new Uint8Array(GN);
  var gcur = 0;
  function spawnGrain(x, y, z, vx, vy, vz, size, life) {
    var i = -1;
    for (var n = 0; n < GN; n++) { var cc = (gcur + n) % GN; if (!gst[cc]) { i = cc; break; } }
    if (i < 0) return false;
    gcur = (i + 1) % GN;
    gx[i] = x; gy[i] = y; gz[i] = z; gvx[i] = vx; gvy[i] = vy; gvz[i] = vz; gs[i] = size; gl[i] = life; ga[i] = 0; gst[i] = 1;
    return true;
  }
  function stepGrains(dt) {
    // a sand grain has no inertia in water: thrown at 2 units/s it is moving with the water within ~0.04 s
    // (terminal velocity ~0.1 m/s, relaxation time v/g' ~ 5 ms), so the grains ride the crown's jet and fall straight back
    var kd = 1 - Math.exp(-dt * 26), jit = Math.sqrt(2 * K_SAND * dt);
    for (var i = 0; i < GN; i++) {
      if (!gst[i]) continue;
      var x = gx[i], y = gy[i], z = gz[i];
      var tx = sampleWorld(u, x, y, z), ty = sampleWorld(v, x, y, z) - W_SAND, tz = sampleWorld(w, x, y, z);
      gvx[i] += (tx - gvx[i]) * kd; gvy[i] += (ty - gvy[i]) * kd; gvz[i] += (tz - gvz[i]) * kd;
      x += gvx[i] * dt + (rng() - 0.5) * 2 * jit; y += gvy[i] * dt; z += gvz[i] * dt + (rng() - 0.5) * 2 * jit;
      var fy = sandY(x, z) + bedAt(x, z);
      if (y < fy + 0.012) { y = fy + 0.012; gvy[i] = 0; gl[i] -= dt * 3.5; }          // it has landed: it lies there and fades
      var lim = wallSurface(z, y, x >= 0 ? 1 : -1) - 0.06;
      if (x > lim) x = lim; else if (x < -lim) x = -lim;
      gx[i] = x; gy[i] = y; gz[i] = z;
      ga[i] += dt;
      gl[i] -= dt;
      if (gl[i] <= 0) gst[i] = 0;
    }
  }

  function step(dt) {
    stats.steps++;
    clock += dt;
    var n, q, i, j, k, sdt = dt / h;

    // 1. impacts: the shove under the stone, then the crown around its rim
    for (var ji = jets.length - 1; ji >= 0; ji--) {
      var J = jets[ji];
      J.age += dt;
      if (J.age > J.dur + J.crown) { jets.splice(ji, 1); continue; }
      var R = J.R, R2 = R * R, Rr = 1.30 * R, Rr2 = Rr * Rr, Rc = 1.25 * R, Rc2 = Rc * Rc;
      var sh = J.age < J.dur ? 1 - J.age / J.dur : 0;                                   // the shove
      var tc = J.age - J.dur * 0.5;
      var cr = tc > 0 ? smoothstep(0.0, 0.025, tc) * Math.exp(-tc / (J.crown * 0.35)) : 0;   // the crown: out fast, then dying away
      var reach = 3.4 * R;
      var i0 = Math.max(0, Math.floor((J.x - reach - g.x0) / h)), i1 = Math.min(nx - 1, Math.ceil((J.x + reach - g.x0) / h));
      var j0 = Math.max(0, Math.floor((J.y - 0.45 - g.y0) / h)), j1 = Math.min(ny - 1, Math.ceil((J.y + 1.9 - g.y0) / h));
      var k0 = Math.max(0, Math.floor((J.z - reach - g.z0) / h)), k1 = Math.min(nz - 1, Math.ceil((J.z + reach - g.z0) / h));
      for (k = k0; k <= k1; k++) for (j = j0; j <= j1; j++) for (i = i0; i <= i1; i++) {
        q = I(i, j, k);
        if (solid[q]) continue;
        var cxp = g.x0 + (i + 0.5) * h, cyp = g.y0 + (j + 0.5) * h, czp = g.z0 + (k + 0.5) * h;
        var ddx = cxp - J.x, ddy = cyp - J.y, ddz = czp - J.z;
        var bed = j <= bedJ[i + nx * k] + 1;
        if (sh > 0) {
          var G = Math.exp(-(ddx * ddx + ddy * ddy + ddz * ddz) / R2) * sh;
          if (G > 1e-3) v[q] -= J.U * G * dt;                                             // the stone pushes the water down
          if (bed) {                                                                      // and the bed gives way under it
            var cd = J.crater * sh * dt / J.dur * Math.exp(-(ddx * ddx + ddz * ddz) / Rc2);
            bedD[i + nx * k] -= cd; bedAcc += cd;
          }
        }
        if (cr > 0) {
          var rh2 = ddx * ddx + ddz * ddz, rh = Math.sqrt(rh2);
          // the displaced water leaves along the bed, radially outward: a low ring that spreads, not a column that climbs.
          // (The band hugs the bed: water thrown up from a wall is mostly turned by the wall itself, and sand has no inertia.)
          var ring = Math.exp(-((rh - Rr) * (rh - Rr)) / (0.55 * Rr2)) * Math.exp(-((ddy - 0.15) * (ddy - 0.15)) / 0.16) * cr;
          var ringBed = Math.exp(-((rh - Rr) * (rh - Rr)) / (0.55 * Rr2)) * Math.exp(-(ddy * ddy) / 0.30) * cr;   // the sand it picks up on the way
          if (ring > 1e-3) {
            var ox = rh > 1e-3 ? ddx / rh : 0, oz = rh > 1e-3 ? ddz / rh : 0;
            u[q] += J.Uc * ring * ox * dt; v[q] += J.Uc * 0.42 * ring * dt; w[q] += J.Uc * ring * oz * dt;
            if (bed) {
              // a ragged crown: noise in the bed plane makes the rim uneven, so the sheet is not a clean ring
              var rag = 0.55 + 0.9 * fbm(cxp * 2.6 + J.seed, cyp * 5.0, czp * 2.6 + J.seed * 1.7, 2);
              var ss = J.src * ringBed * rag * dt;
              s[q] += ss; c[q] += ss * 0.35;
              var jd = ss * 1.35 * BEDK; bedD[i + nx * k] -= jd; bedAcc += jd;
              var rr2 = (rh - 1.95 * Rc) * (rh - 1.95 * Rc);
              var rd = J.rim * cr * dt / J.crown * Math.exp(-rr2 / (0.65 * Rc2)); bedD[i + nx * k] += rd; bedAcc += rd;
            }
          }
        }
      }
      // the coarse grains are thrown out of the rim in a cone, all within the first tenth of a second
      if (J.age < 0.14) {
        J.gAcc += J.grains * dt / 0.11;
        var ng = Math.floor(J.gAcc); J.gAcc -= ng;
        for (var gi = 0; gi < ng; gi++) {
          var an = rng() * 6.2832, rr = (0.85 + 0.95 * rng()) * R;
          var gx = J.x + Math.cos(an) * rr, gz = J.z + Math.sin(an) * rr;
          var sp = (0.50 + 1.10 * rng()) * J.str, up = (0.25 + 0.75 * rng()) * J.str;   // the kick dies in the water almost at once
          if (spawnGrain(gx, sandY(gx, gz) + 0.03, gz, Math.cos(an) * sp, up, Math.sin(an) * sp, 0.010 + 0.020 * rng(), 1.0 + 1.8 * rng())) stats.grains++;
        }
      }
    }
    // 1b. the bubble plumes: the air rises, the water follows it up in a widening cone, and the fine sediment with it
    if (plumes) for (var pi = 0; pi < plumes.length; pi++) {
      var PL = plumes[pi];
      if (PL.quiet || !(PL.y < -H_FLOOR + 1.2)) continue;
      var pR = 0.42, pH = 4.2;
      var pi0 = Math.max(0, Math.floor((PL.x - 1.8 - g.x0) / h)), pi1 = Math.min(nx - 1, Math.ceil((PL.x + 1.8 - g.x0) / h));
      var pj0 = Math.max(0, Math.floor((PL.y - g.y0) / h)), pj1 = Math.min(ny - 1, Math.ceil((PL.y + pH - g.y0) / h));
      var pk0 = Math.max(0, Math.floor((PL.z - 1.8 - g.z0) / h)), pk1 = Math.min(nz - 1, Math.ceil((PL.z + 1.8 - g.z0) / h));
      for (k = pk0; k <= pk1; k++) for (j = pj0; j <= pj1; j++) for (i = pi0; i <= pi1; i++) {
        q = I(i, j, k);
        if (solid[q]) continue;
        var pdx = g.x0 + (i + 0.5) * h - PL.x, pdz = g.z0 + (k + 0.5) * h - PL.z, pdy = g.y0 + (j + 0.5) * h - PL.y;
        var pw = 1.0 + 0.30 * pdy;
        var gp = Math.exp(-(pdx * pdx + pdz * pdz) / (pR * pR * pw * pw)) * Math.max(0, 1.0 - pdy / pH);
        if (gp < 0.02) continue;
        v[q] += (0.50 - v[q]) * gp * 2.2 * dt;
      }
    }
    // 2. the fish: the body drags the water forward, and behind it the wake is the same vortex street that
    //    FLOW_GLSL lfWake gives the leaves and the surface (mirrored here: one field, one set of fish).
    movingFish = false;
    if (fishA) {
      var tt = clock, WK = 0.38;
      for (var f = 0; f < fishA.length / 4; f++) {
        var sp = fishB[f * 4 + 3];
        if (sp < 0.05) continue;
        movingFish = true;
        var fx = fishA[f * 4], fy2 = fishA[f * 4 + 1], fz = fishA[f * 4 + 2], fh = fishA[f * 4 + 3];
        var hx0 = fishB[f * 4], hy0 = fishB[f * 4 + 1], hz0 = fishB[f * 4 + 2];
        var str = Math.min(sp / 0.75, 1.5), R = 0.42 + 1.05 * fh, R2 = R * R;
        var sl = Math.sqrt(hz0 * hz0 + hx0 * hx0) || 1, sidex = -hz0 / sl, sidez = hx0 / sl;   // cross(heading, up)
        var bx0 = fx - hx0 * 0.9, by0 = fy2 - hy0 * 0.9, bz0 = fz - hz0 * 0.9;   // the box sits slightly behind the fish
        var fi0 = Math.max(0, Math.floor((bx0 - 2.0 - g.x0) / h)), fi1 = Math.min(nx - 1, Math.ceil((bx0 + 2.0 - g.x0) / h));
        var fj0 = Math.max(0, Math.floor((by0 - 2.0 - g.y0) / h)), fj1 = Math.min(ny - 1, Math.ceil((by0 + 2.0 - g.y0) / h));
        var fk0 = Math.max(0, Math.floor((bz0 - 2.0 - g.z0) / h)), fk1 = Math.min(nz - 1, Math.ceil((bz0 + 2.0 - g.z0) / h));
        var Lw = 1.15 + R + 0.5 * str, fwd = sp * 0.45;
        for (k = fk0; k <= fk1; k++) for (j = fj0; j <= fj1; j++) for (i = fi0; i <= fi1; i++) {
          q = I(i, j, k);
          if (solid[q]) continue;
          var ex = g.x0 + (i + 0.5) * h - fx, ey = g.y0 + (j + 0.5) * h - fy2, ez = g.z0 + (k + 0.5) * h - fz;
          var al = ex * hx0 + ey * hy0 + ez * hz0;
          if (al > 0.85 || al < -2.85) continue;
          var qx = ex - hx0 * al, qy = ey - hy0 * al, qz = ez - hz0 * al;
          var qq2 = qx * qx + qy * qy + qz * qz;
          var Rw = R * (0.85 + 0.45 * (al < 0 ? -al : 0));
          if (qq2 > 7.0 * Rw * Rw) continue;                 // the wake has died out by three radii; skip the exps
          var r2 = ex * ex + ey * ey + ez * ez;
          if (r2 > 16) continue;
          var qq = Math.sqrt(qq2) + 1e-3;
          var nearG = Math.exp(-qq2 / R2) * Math.exp(-(al > 0 ? al * al : 0) / R2);
          var behind = 1 - smoothstep(-0.30, 0.20, al);
          var g2 = Math.exp(-qq2 / (Rw * Rw)) * Math.exp(al / Lw) * behind;
          var ph = al * 5.2 - tt * (4.2 + 2.8 * str) + f * 1.9;
          var amp = str * g2, pd = str * 0.95 * nearG + 0.45 * amp * Math.cos(ph), rlx = 3.0 * dt;
          var ux = hx0 * fwd * Math.exp(-r2 / 0.6) + (qx / qq) * pd * WK + sidex * (1.05 * amp * Math.sin(ph)) * WK;
          var uy = hy0 * fwd * Math.exp(-r2 / 0.6) + (qy / qq) * pd * WK;
          var uz = hz0 * fwd * Math.exp(-r2 / 0.6) + (qz / qq) * pd * WK + sidez * (1.05 * amp * Math.sin(ph)) * WK;
          u[q] += (ux - u[q]) * rlx; v[q] += (uy - v[q]) * rlx; w[q] += (uz - w[q]) * rlx;
        }
      }
    }
    // 3. advect the velocity
    for (n = 0; n < nOpen; n++) {
      q = OQ[n];
      var bx = OI[n] + 1 - u[q] * sdt, by = OJ[n] + 1 - v[q] * sdt, bz = OK[n] + 1 - w[q] * sdt;
      tu[q] = samp(u, bx, by, bz); tv[q] = samp(v, bx, by, bz); tw[q] = samp(w, bx, by, bz);
    }
    for (n = 0; n < nOpen; n++) { q = OQ[n]; u[q] = tu[q]; v[q] = tv[q]; w[q] = tw[q]; }
    // 4. project: make it incompressible
    for (n = 0; n < nOpen; n++) {
      q = OQ[n];
      var mm = nmask[q];
      div[q] = -0.5 * h * (((mm & 2) ? u[q + 1] : 0) - ((mm & 1) ? u[q - 1] : 0) + ((mm & 8) ? v[q + PX] : 0) - ((mm & 4) ? v[q - PX] : 0) + ((mm & 32) ? w[q + PXY] : 0) - ((mm & 16) ? w[q - PXY] : 0));
    }
    for (var it = 0; it < GS; it++) {
      for (n = 0; n < nOpen; n++) {
        q = OQ[n];
        var m = nmask[q], pc = p[q], sum = div[q];
        sum += (m & 1) ? p[q - 1] : pc; sum += (m & 2) ? p[q + 1] : pc;
        sum += (m & 4) ? p[q - PX] : pc; sum += (m & 8) ? p[q + PX] : pc;
        sum += (m & 16) ? p[q - PXY] : pc; sum += (m & 32) ? p[q + PXY] : pc;
        p[q] = sum * 0.16666667;
      }
    }
    var ih = 0.5 / h;
    for (n = 0; n < nOpen; n++) {
      q = OQ[n];
      var m2 = nmask[q], pc2 = p[q];
      u[q] -= ih * (((m2 & 2) ? p[q + 1] : pc2) - ((m2 & 1) ? p[q - 1] : pc2));
      v[q] -= ih * (((m2 & 8) ? p[q + PX] : pc2) - ((m2 & 4) ? p[q - PX] : pc2));
      w[q] -= ih * (((m2 & 32) ? p[q + PXY] : pc2) - ((m2 & 16) ? p[q - PXY] : pc2));
    }
    // 5. sediment: advect, settle, diffuse
    for (n = 0; n < nOpen; n++) {
      q = OQ[n];
      var sx = OI[n] + 1 - u[q] * sdt, sy = OJ[n] + 1 - v[q] * sdt, sz = OK[n] + 1 - w[q] * sdt;
      t[q] = samp(s, sx, sy, sz); div[q] = samp(c, sx, sy, sz);
    }
    for (n = 0; n < nOpen; n++) { q = OQ[n]; s[q] = t[q]; c[q] = div[q]; }
    var fs = W_SILT * sdt, fc = W_SAND * sdt;
    for (k = 0; k < nz; k++) for (i = 0; i < nx; i++) {
      for (j = ny - 1; j >= 0; j--) {
        q = I(i, j, k);
        if (solid[q]) continue;
        var fl = s[q] * fs, flc = c[q] * fc;
        s[q] -= fl; c[q] -= flc;
        if (j > 0 && !solid[q - PX]) { s[q - PX] += fl; c[q - PX] += flc; }      // otherwise it has reached the bed: deposited
        else { var dp = (fl + flc) * BEDK; bedD[i + nx * k] += dp; bedAcc += dp; }   // the settled silt builds the bed back up
      }
    }
    var ks = K_SILT * dt / (h * h), kc = K_SAND * dt / (h * h);
    for (n = 0; n < nOpen; n++) {
      q = OQ[n];
      var a = s[q], b = c[q], m3 = nmask[q];
      var na = ((m3 & 1) ? s[q - 1] : a) + ((m3 & 2) ? s[q + 1] : a) + ((m3 & 4) ? s[q - PX] : a) + ((m3 & 8) ? s[q + PX] : a) + ((m3 & 16) ? s[q - PXY] : a) + ((m3 & 32) ? s[q + PXY] : a) - 6 * a;
      var nb = ((m3 & 1) ? c[q - 1] : b) + ((m3 & 2) ? c[q + 1] : b) + ((m3 & 4) ? c[q - PX] : b) + ((m3 & 8) ? c[q + PX] : b) + ((m3 & 16) ? c[q - PXY] : b) + ((m3 & 32) ? c[q + PXY] : b) - 6 * b;
      t[q] = a + ks * na; div[q] = b + kc * nb;
    }
    var mass = 0, smax = 0;
    for (n = 0; n < nOpen; n++) {
      q = OQ[n];
      s[q] = t[q] < 0 ? 0 : t[q]; c[q] = div[q] < 0 ? 0 : div[q];
      if (s[q] > S_MAX) s[q] = S_MAX;
      if (c[q] > S_MAX) c[q] = S_MAX;
      mass += s[q] + c[q];
      if (s[q] > smax) smax = s[q];
    }
    // 6. the bed: erosion where the water runs fast enough
    for (k = 0; k < nz; k++) for (i = 0; i < nx; i++) {
      var jb = bedJ[i + nx * k];
      if (jb < 0) continue;
      q = I(i, jb, k);
      var col = i + nx * k;
      var sp = Math.sqrt(u[q] * u[q] + v[q] * v[q] + w[q] * w[q]);
      bedSp[col] += (sp - bedSp[col]) * (1 - Math.exp(-dt / BED_TAU));
      if (bedSp[col] > U_CRIT && bedD[col] > -0.95) {      // no more sand to give once the hollow is a hand deep
        var e = ERODE * (bedSp[col] - U_CRIT) * dt;
        s[q] += e * SILT_SHARE; c[q] += e * (1 - SILT_SHARE);
        var ed = e * dt * BEDK; bedD[i + nx * k] -= ed; bedAcc += ed;
        if (rng() < e * 2.2) spawnGrain(g.x0 + (i + rng()) * h, sandY(g.x0 + (i + 0.5) * h, g.z0 + (k + 0.5) * h) + 0.03, g.z0 + (k + rng()) * h, (rng() - 0.5) * 0.4, 0.3 + 0.9 * rng(), (rng() - 0.5) * 0.4, 0.010 + 0.016 * rng(), 1.0 + 1.4 * rng());
      }
      // the box has a lid and two open ends: whatever reaches them leaves the quiet water and thins out
      for (j = jb; j < ny; j++) { s[I(i, j, 0)] *= 0.80; s[I(i, j, nz - 1)] *= 0.80; }
      var jt = topOpen[i + nx * k];
      if (jt >= 0) { s[I(i, jt, k)] *= 0.92; c[I(i, jt, k)] *= 0.92; }   // at the surface the cloud spreads and thins out
    }
    stepGrains(dt);
    lastSmax = smax;
    for (var col = 0; col < nx * nz; col++) {
      if (bedD[col] < -0.95) bedD[col] = -0.95; else if (bedD[col] > 0.70) bedD[col] = 0.70;
    }
    if (bedAcc > 0.35) { bedVer++; bedAcc = 0; }
    if (mass > stats.peak) stats.peak = mass;
    if (smax < 0.004 && jets.length === 0) {
      s.fill(0); c.fill(0);
      if (!movingFish) { u.fill(0); v.fill(0); w.fill(0); p.fill(0); idle = true; }   // clear water and still fish: stop stepping
      else idle = false;                                                              // the fish keep the wake field alive for bubbles and grains
    } else idle = false;
  }

  // advance to the scene's absolute time, in fixed steps; false when the water is clear and nothing was done
  function stepTo(t) {
    if (lastT < 0) { lastT = t; return false; }
    var dt = t - lastT;
    if (!(dt > 0)) return false;
    lastT = t;
    if (idle) { acc = 0; return false; }
    if (dt > 0.25) dt = 0.25;
    acc += dt;
    // clear water: only the fish wake is alive, and 12 Hz of that is plenty; a suspended cloud gets the full 20 Hz
    var stepDt = (lastSmax < 0.004 && jets.length === 0) ? 1 / 12 : DT;
    var n = 0;
    while (acc >= stepDt && n < 2) { step(stepDt); acc -= stepDt; n++; }
    if (n === 2 && acc > stepDt) acc = 0;             // cannot keep up: drop the backlog rather than spiral
    if (n) dirty = true;
    return n > 0;
  }

  // the density field as 8-bit RG (silt, sand) for a 3D texture
  function fillDensity(bytes) {
    var k3 = 255 / S_MAX;
    for (var k = 0; k < nz; k++) for (var j = 0; j < ny; j++) for (var i = 0; i < nx; i++) {
      var q = I(i, j, k), n = 4 * (i + nx * (j + ny * k));
      var a = s[q] * k3, b = c[q] * k3;
      bytes[n] = a > 255 ? 255 : a; bytes[n + 1] = b > 255 ? 255 : b;
      bytes[n + 2] = shade[q] > 1 ? 255 : shade[q] * 255;      // ambient shade, for the volumetric pass
      bytes[n + 3] = 0;
    }
  }

  // the coarse grains as points
  function fillGrains(pos, siz, alv) {
    var n = 0;
    for (var i = 0; i < GN; i++) {
      if (!gst[i]) continue;
      pos[n * 3] = gx[i]; pos[n * 3 + 1] = gy[i]; pos[n * 3 + 2] = gz[i];
      siz[n] = gs[i];
      alv[n] = Math.min(1, ga[i] / 0.08) * Math.min(1, gl[i] / 0.5);
      n++;
    }
    return n;
  }

  return {
    grid: g, total: GN, s: s, c: c, u: u, v: v, w: w, solid: solid, stats: stats, grainX: gx, grainY: gy, grainZ: gz, grainSt: gst,
    churn: churn, fish: fish, plume: function (list) { plumes = list; }, velocityAt: velocityAt, bedAt: bedAt, bedD: bedD, step: stepTo, stepFixed: step, fillDensity: fillDensity, fillGrains: fillGrains,
    get idle() { return idle; }, get dirty() { return dirty; }, get bedVer() { return bedVer; }, clearDirty: function () { dirty = false; },
    counts: function () {
      var m = 0, n = 0, mx = 0;
      for (var i = 0; i < GN; i++) if (gst[i]) n++;
      for (var q = 0; q < NP; q++) { m += s[q] + c[q]; if (s[q] > mx) mx = s[q]; }
      return { mass: m, smax: mx, grains: n, jets: jets.length, idle: idle, steps: stats.steps };
    }
  };
}
