// ---- air bubbles: a small CPU model of a rising plume ----
// Pure JS, no three.js: the physics can be run and counted without a renderer.
// makeBubbles() in environment.js owns the THREE.Points and the shader; this file owns the motion:
//   * buoyancy     terminal speed grows with the radius; the path is a helix (small ones tight, large ones wide)
//   * expansion    the volume grows as the pressure falls on the way to the surface
//   * break-up     a bubble above R_SPLIT necks, then splits into 2-3; volume is kept, the children scatter
//   * coalescence  two small bubbles that touch merge into one; volume is kept
//   * burst        at the surface a bubble flattens, fades and throws a ring of spray, and a vent releases a new one
import { H_FLOOR, WATER_Y, Z_PLANT, BEAM_Z, wallSurface } from './config.js';
import { clamp, lerp, mulberry32, fbm, smoothstep } from './util.js';

export var BUBBLE_MAX = 260;          // rising bubbles that live the whole life (zigzag, break up, merge, linger, burst)
export var MICRO_MAX = 200;           // the fine stream every vent carries: 1-2 mm bubbles that climb straight and are gone
export var DROPLET_MAX = 84;          // spray beads left by a burst (hard cap)
export var TOTAL_MAX = BUBBLE_MAX + MICRO_MAX + DROPLET_MAX;   // 544 instances in all

var GROW = 2.6;                       // volume ratio between the floor and the surface
// One scene unit is about ten centimetres (a goldfish is 0.7-1.0 long).  A river bed does not put out
// ping-pong balls: it lets go 2-6 mm bubbles in streams, and now and then a 1-2 cm one that swells on the
// sand first and breaks up on the way up.  So: radius 0.006-0.066 at the floor (1.2-13 mm across),
// with the mass of the distribution at the small end.
var R_MIN = 0.006, R_SPAN = 0.046, R_POW = 3.0;   // radius at the floor: median 2.4 mm across, the largest 1 cm
var R_SPLIT = 0.036;                  // above this radius (at the current depth, about 7 mm across) a bubble can break up
var R_MERGE = 0.022;                  // only the small ones (under about 4 mm across) coalesce
var POP_TIME = 0.16;                  // seconds spent flattening at the surface before the burst
var SPAN = WATER_Y + H_FLOOR;
var PARK_Y = -1000;                   // where unused slots sit: far below the sand, so the WebGPU path never draws them

export function growth(y) { return Math.cbrt(1 + GROW * clamp((y + H_FLOOR) / SPAN, 0, 1)); }
// terminal speed of a clean bubble in water (Clift-Grace-Weber, 0.5-10 mm): about 12 cm/s at 0.5 mm,
// 25 at 2 mm, 30 at 5 mm, 35 at 1 cm -- three or four times what a goldfish cruises at.  In scene units
// (1 = 10 cm), with 0.8 for the surfactants a planted tank always has.
export function termSpeed(r) { return 0.8 * 3.6 * (1 - Math.exp(-r / 0.0058)); }

// the sand surface: the same formula as floorHeight() in environment.js, repeated here to keep this module free of three.js
function sandY(x, z) {
  var dunes = fbm(x * 0.21, 7.7, z * 0.21, 3), fine = fbm(x * 0.6, 4.1, z * 0.6, 4), bank = smoothstep(1.5, 3.1, Math.abs(x));
  return -H_FLOOR + dunes * 0.46 + fine * 0.32 - 0.34 + bank * bank * 0.72;
}

// draw exactly as many values from the scene's generator as the first implementation did (5 per bubble),
// so whatever is built after makeBubbles() (the fish school) still sees the same random stream
function seedFrom(rand, count) {
  var s = 0x9e3779b9 | 0;
  for (var i = 0; i < count * 5; i++) s = (Math.imul(s, 31) + Math.floor(rand() * 1e6)) | 0;
  return s >>> 0;
}

export function createBubbleSim(rand, count, opts) {
  opts = opts || {};
  var N = BUBBLE_MAX + MICRO_MAX, T = TOTAL_MAX;
  var rng = mulberry32(opts.seed !== undefined ? opts.seed : seedFrom(rand, count));
  function f32() { return new Float32Array(T); }
  var px = f32(), py = f32(), pz = f32(), vx = f32(), vy = f32(), vz = f32(), r0 = f32(), ph = f32(), om = f32(), ah = f32(), ox = f32(), oz = f32(),
    dx = f32(), dz = f32(), age = f32(), wob = f32(), wph = f32(), popT = f32(), splitT = f32(), splitDur = f32(),
    alpha = f32(), seed = f32(), life = f32(), dist = f32(), growR = f32(), growT = f32();
  var st = new Uint8Array(T);         // 0 free, 1 rising, 2 floating at the surface (then bursting), 3 spray, 4 swelling on the bed
  var gen = new Uint8Array(T), kids = new Uint8Array(T), micro = new Uint8Array(T);
  var ripples = [];                   // the last bursts: the ring each one sends across the surface (x, z, time, strength)
  for (var ri = 0; ri < 8; ri++) ripples.push({ x: 0, z: 0, t: -100, s: 0 });
  var ripCursor = 0;
  var order = new Uint16Array(T), cand = new Uint16Array(N);
  var stats = { released: 0, splits: 0, merges: 0, pops: 0, sprays: 0, peak: 0, peakSpray: 0 };
  var clock = 0, cursor = 0, dcursor = 0, lastT = -1;

  // ---- vents: where the air comes out.  Most sit in the lit pool, the rest along the cleft; nothing nearer than the plants
  var vents = [];
  for (var v = 0; v < Math.max(1, count); v++) {
    var pool = rng() < 0.62;
    var z = pool ? BEAM_Z + 1.5 + (rng() * 2 - 1) * 1.6 : lerp(-15.0, -1.5, rng());
    var low = rng() < 0.6;
    var y = low ? -H_FLOOR + 0.3 : lerp(-4.7, -2.3, rng());
    var lim = Math.min(wallSurface(z, y, z > 0 ? 1 : -1) - 0.5, pool ? 1.7 : 2.2);
    var x = (rng() * 2 - 1) * Math.max(0.2, lim);
    if (low) y = sandY(x, z) + 0.03;
    // an episode model: a vent seeps for a second or two (a stream of uneven bubbles), then goes quiet.
    // the old fixed metronome (one bubble every few seconds) read as a machine.
    vents.push({ x: x, y: y, z: z, every: 2.6 + 3.6 * rng(), timer: rng() * 2.0, big: rng() < 0.25,
      quiet: rng() < 0.45, phaseEnd: 1.0 + 4.0 * rng() });
  }
  var events = [];   // scheduled spawns: a puff of bubbles leaves the sand over a second or so
  var flowAt = null;  // the water's velocity field (sediment.js): the bubble is carried by the jit and the fish
  function setFlow(fn) { flowAt = fn; }

  function spawn(x, y, z, r, g, ux, uy, uz, a) {
    for (var n = 0; n < N; n++) {
      var i = (cursor + n) % N;
      if (st[i]) continue;
      cursor = (i + 1) % N;
      var rr = r * growth(y);
      px[i] = x; py[i] = y; pz[i] = z; vx[i] = ux; vy[i] = uy; vz[i] = uz; r0[i] = r; ox[i] = x; oz[i] = z;
      ph[i] = rng() * 6.2832;
      // the frequency of the path instability: a few Hz for mm bubbles, slower for big ones; tiny ones are
      // damped out by the velocity lag, so they climb straight (which is how they really behave)
      om[i] = 6.2832 * clamp(1.4 + 0.11 / rr, 1.4, 8.0) * (0.75 + 0.5 * rng());
      ah[i] = rr * (1.2 + 2.8 * rng());
      dx[i] = (rng() - 0.5) * 0.09; dz[i] = (rng() - 0.5) * 0.09;
      age[i] = a; wob[i] = 0; wph[i] = rng() * 6.2832; popT[i] = 0; splitT[i] = -1; splitDur[i] = 1; gen[i] = g; kids[i] = 0;
      alpha[i] = Math.min(1, a / 0.35); seed[i] = rng() * 0.999; st[i] = 1; micro[i] = 0;
      return i;
    }
    return -1;
  }

  // one bubble breaks into 2-3.  The lobes leave the parent while it is still necking: they fade in as
  // it flattens and fades out, so the break reads as a dumbbell pulling apart rather than a pop-and-replace.
  // Each child keeps a third (or a half) of the volume, the velocity, and a kick apart.
  function splitOffspring(i) {
    var n = kids[i], r = r0[i] * growth(py[i]);
    if (n < 2) return;
    var rr = r0[i] / Math.cbrt(n), X = px[i], Y = py[i], Z = pz[i], VX = vx[i], VY = vy[i], VZ = vz[i], g = gen[i] + 1;
    for (var c = 0; c < n; c++) {
      var t = c - (n - 1) / 2;                                        // -0.5, 0.5   or   -1, 0, 1
      var kick = (t === 0 ? 0 : (t > 0 ? 1 : -1)) * (0.32 + 0.26 * rng());
      var j = spawn(X + t * r * 0.78, Y - Math.abs(t) * r * 0.18 + (rng() - 0.5) * r * 0.12, Z + t * r * 0.24, rr, g,
        VX + kick + (rng() - 0.5) * 0.07, VY * 0.92, VZ + (rng() - 0.5) * 0.07, 0);   // age 0: they fade in as the parent fades out
      if (j < 0) break;
      wob[j] = 0.24;                                                  // the children are still ringing from the break
    }
    stats.splits++;
  }

  function merge(ia, ib) {
    var k = r0[ia] >= r0[ib] ? ia : ib, o = k === ia ? ib : ia;
    var vk = r0[k] * r0[k] * r0[k], vo = r0[o] * r0[o] * r0[o], w = vo / (vk + vo);
    px[k] += (px[o] - px[k]) * w; py[k] += (py[o] - py[k]) * w; pz[k] += (pz[o] - pz[k]) * w;
    vx[k] += (vx[o] - vx[k]) * w; vy[k] += (vy[o] - vy[k]) * w; vz[k] += (vz[o] - vz[k]) * w;
    r0[k] = Math.cbrt(vk + vo);
    wob[k] = Math.min(0.22, wob[k] + 0.13);
    age[k] = Math.max(age[k], 0.35);
    gen[k] = 0;                                                       // the merged bubble may break up again later
    st[o] = 0;
    stats.merges++;
  }

  // the burst: a ring of spray thrown outward just under the surface
  function spray(i, r) {
    var n = clamp(Math.round(3 + r * 45), 4, 8), made = 0;
    for (var c = 0; c < n; c++) {
      var j = -1;
      for (var q = 0; q < T - N; q++) { var c2 = N + (dcursor + q) % (T - N); if (!st[c2]) { j = c2; break; } }
      if (j < 0) break;
      dcursor = (j - N + 1) % (T - N);
      var a = (c + rng()) / n * 6.2832, sp = (0.35 + 0.75 * rng()) * (0.7 + r * 7);
      px[j] = px[i] + Math.cos(a) * r * 0.85; py[j] = WATER_Y - 0.015 - rng() * 0.03; pz[j] = pz[i] + Math.sin(a) * r * 0.85;
      vx[j] = Math.cos(a) * sp; vy[j] = 0.15 + 0.3 * rng(); vz[j] = Math.sin(a) * sp;
      r0[j] = 0.006 + 0.010 * rng(); life[j] = 0.25 + 0.22 * rng(); age[j] = 0; alpha[j] = 1;
      seed[j] = 1 + rng() * 0.999; wob[j] = 0; wph[j] = 0; splitT[j] = -1; st[j] = 3;
      made++;
    }
    stats.sprays += made;
  }

  function advance(dt) {
    clock += dt;
    var i, alive = 0, malive = 0, sprays = 0;
    for (i = 0; i < N; i++) if (st[i]) { if (micro[i]) malive++; else alive++; }
    for (i = N; i < T; i++) if (st[i]) sprays++;

    // a scheduled puff (from churned sand, or a vent's second breath): a few bubbles leave over a short moment
    for (var e = events.length - 1; e >= 0; e--) {
      if (events[e].t > clock) continue;
      var ev = events[e]; events.splice(e, 1);
      if (alive >= BUBBLE_MAX - 2) continue;
      if (spawn(ev.x, ev.y, ev.z, ev.r, 0, 0, ev.uy, 0, 0) >= 0) { alive++; stats.released++; }
    }

    for (var v = 0; v < vents.length; v++) {
      var vt = vents[v];
      vt.phaseEnd -= dt;
      if (vt.phaseEnd <= 0) {                                  // flip between seeping and resting
        vt.quiet = !vt.quiet;
        vt.phaseEnd = vt.quiet ? vt.every * (0.65 + 0.7 * rng()) : 1.2 + 2.8 * rng();
        vt.timer = vt.quiet ? 0.2 + rng() * 1.0 : rng() * 0.25;
      }
      if (vt.quiet) continue;
      vt.timer -= dt;
      if (vt.timer > 0) continue;
      vt.timer = 0.04 + 0.20 * rng();                          // a stream: uneven gaps, not a metronome
      var jx = (rng() - 0.5) * 0.3, jz = (rng() - 0.5) * 0.3;
      // the fine stream: a few 1-2 mm bubbles leave with every breath of the vent
      var nm = 1 + Math.floor(rng() * 3);
      for (var mi = 0; mi < nm; mi++) {
        if (malive >= MICRO_MAX - 4) break;
        var mj = spawn(vt.x + jx + (rng() - 0.5) * 0.22, vt.y + rng() * 0.03, vt.z + jz + (rng() - 0.5) * 0.22, 0.0045 + 0.0060 * rng(), 0, 0, 0.05 + 0.10 * rng(), 0, 0);
        if (mj >= 0) { micro[mj] = 1; malive++; stats.released++; stats.micro = (stats.micro || 0) + 1; }
      }
      if (alive >= BUBBLE_MAX - 4) continue;
      // the big ones do not leave at once: they swell on the sand as a dome, then let go
      if (vt.big && rng() < 0.05) {
        var gj = spawn(vt.x + jx * 0.3, vt.y, vt.z + jz * 0.3, R_MIN, 0, 0, 0, 0, 0);
        // the ones that swell on the sand: 6-12 mm across at the floor, up to 16 mm at the surface
        if (gj >= 0) { st[gj] = 4; growR[gj] = 0.030 + 0.030 * rng(); growT[gj] = 0.7 + 0.9 * rng(); alive++; stats.released++; stats.domes = (stats.domes || 0) + 1; }
        continue;
      }
      // a stream is mostly small ones, two or three to a breath
      for (var nb = 0; nb < 1 + (rng() < 0.5 ? 1 : 0) + (rng() < 0.2 ? 1 : 0); nb++) {
        if (alive >= BUBBLE_MAX - 4) break;
        var rad = R_MIN + R_SPAN * Math.pow(rng(), R_POW);
        var jx2 = (rng() - 0.5) * 0.34, jz2 = (rng() - 0.5) * 0.34;
        if (spawn(vt.x + jx2, vt.y + rng() * 0.03, vt.z + jz2, rad, 0, 0, 0.12 + 0.2 * rng(), 0, 0) >= 0) { alive++; stats.released++; }
      }
      // now and then a little cluster follows the first one up, the way a vent the size of a pin-prick burps
      if (rad < 0.070 && alive < BUBBLE_MAX - 4 && rng() < 0.34) {
        var extra = 1 + Math.floor(rng() * 3);
        for (var c = 0; c < extra; c++) {
          var a2 = rng() * 6.2832, off = 0.06 + 0.13 * rng();
          events.push({ t: clock + 0.06 + 0.42 * rng(), x: vt.x + jx + Math.cos(a2) * off, y: vt.y + rng() * 0.04, z: vt.z + jz + Math.sin(a2) * off,
            r: clamp(rad * (0.45 + 0.55 * rng()), R_MIN, 0.040), uy: 0.10 + 0.2 * rng() });
        }
      }
    }

    var k1 = 1 - Math.exp(-dt / 0.26), k2 = 1 - Math.exp(-dt / 0.07), kd = Math.exp(-dt / 0.42), kdrag = Math.exp(-dt * 3.4);
    for (i = 0; i < T; i++) {
      var s = st[i];
      if (s === 0) continue;
      if (s === 3) {                                                  // spray: thrown out, slowed by the water, gone in half a second
        vx[i] *= kdrag; vy[i] *= kdrag; vz[i] *= kdrag;
        px[i] += vx[i] * dt; py[i] = Math.min(py[i] + vy[i] * dt, WATER_Y - 0.012); pz[i] += vz[i] * dt;
        age[i] += dt;
        var q = age[i] / life[i];
        if (q >= 1) st[i] = 0; else alpha[i] = 1 - q * q;
        continue;
      }
      var r = r0[i] * growth(py[i]);
      if (s === 1) {
        // the water's own motion (the churn's jet, the fish) carries the bubble; its rise is relative to that water
        var fwx = 0, fwy = 0, fwz = 0;
        if (flowAt) { var fv = flowAt(px[i], py[i], pz[i]); fwx = fv[0]; fwy = fv[1]; fwz = fv[2]; }
        // its rise speed breathes with the wobble (a wobbling bubble has more drag), so it never climbs like a lift
        var vterm = termSpeed(r) * (1 + 0.10 * smoothstep(0.011, 0.034, r) * Math.sin(ph[i] * 1.7 + 0.8) + 0.045 * Math.sin(wph[i] * 1.3 + i));
        vy[i] += (vterm + fwy * 0.85 - vy[i]) * k1;
        // the path instability of a rising bubble: below ~1.2 mm the surface tension keeps the path straight;
        // bigger ones zigzag, with a sharpening wave (flat strokes, quick reversals) rather than a sine, and the
        // frequency falls as the bubble grows; the plane turns slowly and the amplitude breathes
        ph[i] += om[i] * (0.50 + 0.50 * r0[i] / r) * dt;
        var reg = smoothstep(0.011, 0.034, r);
        var br = 0.55 + 0.45 * Math.sin(clock * 0.29 + ph[i] * 0.13 + pz[i] * 0.6 + i * 1.7);
        var th = 0.7 * Math.sin(clock * 0.11 + px[i] * 0.3 + i * 0.9);
        var cs = Math.cos(th), sn = Math.sin(th);
        var zz = Math.tanh(2.0 * Math.sin(ph[i])) / 0.9640;   // sharpened zigzag
        var a1 = zz * br, a2 = 0.55 * Math.cos(ph[i] * 0.83 + 0.7) * br;   // incommensurate axes: never closes into a circle
        // the stream meanders as a whole (bubbles from the same vent share the phase: spawn position in ox/oz),
        // and each bubble wanders a little on its own (a slow random drift, not a constant offset)
        var mx = 0.13 * Math.sin(clock * 0.31 + oz[i] * 1.9 + py[i] * 0.55) + 0.06 * Math.sin(clock * 0.73 + ox[i] * 2.3 + pz[i] * 0.9);
        var mz = 0.13 * Math.cos(clock * 0.27 + ox[i] * 1.7 + py[i] * 0.50) + 0.06 * Math.sin(clock * 0.67 + oz[i] * 2.1 + px[i] * 0.9);
        dx[i] += (rng() - 0.5) * 0.20 * dt; dx[i] *= 1 - 0.30 * dt;
        dz[i] += (rng() - 0.5) * 0.20 * dt; dz[i] *= 1 - 0.30 * dt;
        var tx = (a1 * cs - a2 * sn) * ah[i] * om[i] * reg + dx[i] + mx + fwx;
        var tz = (a1 * sn + a2 * cs) * ah[i] * om[i] * reg + dz[i] + mz + fwz;
        vx[i] += (tx - vx[i]) * k2; vz[i] += (tz - vz[i]) * k2;
        px[i] += vx[i] * dt; py[i] += vy[i] * dt; pz[i] += vz[i] * dt;
        age[i] += dt; alpha[i] = Math.min(1, age[i] / 0.35);
        wob[i] *= kd; wph[i] += (16 - 45 * r) * dt;
        // stay inside the cleft and behind the planted foreground
        var lim = wallSurface(pz[i], py[i], px[i] > 0 ? 1 : -1) - r * 1.5 - 0.10;
        if (px[i] > lim) { px[i] = lim; vx[i] = -Math.abs(vx[i]) * 0.35; } else if (px[i] < -lim) { px[i] = -lim; vx[i] = Math.abs(vx[i]) * 0.35; }
        if (pz[i] > Z_PLANT - 2.2) { pz[i] = Z_PLANT - 2.2; vz[i] = -Math.abs(vz[i]) * 0.35; }   // a big bubble right in front of the lens fills the frame
        if (splitT[i] >= 0) {
          splitT[i] -= dt;
          if (splitT[i] < 0) st[i] = 0;                               // the neck has let go; the lobes have been leaving all along
        } else if (!micro[i] && gen[i] < 2 && r > R_SPLIT && age[i] > 0.5 && rng() < 1 - Math.exp(-(gen[i] ? 0.16 : 0.42) * (0.3 + 10 * (r - R_SPLIT)) * dt)) {
          splitDur[i] = splitT[i] = 0.24 + 0.14 * rng();              // the neck forms, then it lets go
          kids[i] = rng() < 0.6 ? 2 : 3;
          splitOffspring(i);
        }
        if (st[i] === 1 && py[i] >= WATER_Y - r * 0.5) {
          st[i] = 2; popT[i] = 0;
          // it floats as a dome while the film drains: a few tenths of a second for a big one, about a second for a small one
          life[i] = micro[i] ? 0.05 + 0.10 * rng() : 0.10 + rng() * (0.25 + 9.0 * r);
        }
      } else if (s === 4) {                                           // swelling on the bed as a dome before it lets go
        age[i] += dt;
        var gq = Math.min(1, age[i] / growT[i]);
        r0[i] = growR[i] * Math.cbrt(0.06 + 0.94 * gq);               // the volume grows steadily
        alpha[i] = Math.min(1, age[i] / 0.25);
        wob[i] = 0.10 * (1 - gq) + 0.02; wph[i] += 9 * dt;
        if (gq >= 1) { st[i] = 1; vy[i] = 0.25; vx[i] = (rng() - 0.5) * 0.12; vz[i] = (rng() - 0.5) * 0.12; age[i] = 0.3; }
        continue;
      } else {                                                        // s === 2: floating under the surface, then bursting
        if (life[i] > 0) {
          life[i] -= dt;
          py[i] = WATER_Y - r * 0.45;
          px[i] += vx[i] * dt * 0.25; pz[i] += vz[i] * dt * 0.25;
          vx[i] *= kdrag; vz[i] *= kdrag;
          alpha[i] = Math.min(1, alpha[i] + dt * 4.0);
          if (life[i] <= 0) popT[i] = 0;
        } else {
          popT[i] += dt;
          py[i] = Math.min(py[i] + vy[i] * dt * 0.3, WATER_Y - r * 0.12);
          alpha[i] = Math.max(0, 1 - Math.pow(popT[i] / POP_TIME, 1.6));
          if (popT[i] >= POP_TIME) {
            if (!micro[i]) {
              spray(i, r);
              var rp = ripples[ripCursor]; ripCursor = (ripCursor + 1) % ripples.length;
              rp.x = px[i]; rp.z = pz[i]; rp.t = clock; rp.s = clamp(0.35 + r * 9.0, 0.35, 1.3);
            }
            st[i] = 0; stats.pops++;
          }
        }
      }
    }

    // coalescence: the wake of one small bubble draws a neighbour in, and touching is enough to merge
    var m = 0;
    for (i = 0; i < N; i++) if (st[i] === 1 && !micro[i] && splitT[i] < 0 && r0[i] * growth(py[i]) < R_MERGE) cand[m++] = i;
    for (var a = 0; a < m; a++) {
      var ia = cand[a];
      if (st[ia] !== 1) continue;
      var ra = r0[ia] * growth(py[ia]);
      for (var b = a + 1; b < m; b++) {
        var ib = cand[b];
        if (st[ib] !== 1) continue;
        var rb = r0[ib] * growth(py[ib]);
        var ex = px[ib] - px[ia], ey = py[ib] - py[ia], ez = pz[ib] - pz[ia];
        var touch = (ra + rb) * 0.85, reach = Math.max((ra + rb) * 3.2, 0.25), d2 = ex * ex + ey * ey + ez * ez;
        if (d2 > reach * reach) continue;
        var d = Math.sqrt(d2) + 1e-5;
        if (d > touch) {
          if (age[ia] < 3.0 || age[ib] < 3.0) continue;                 // a bubble has to find its own path before a wake can pull it
          var pull = 0.90 * (1 - (d - touch) / (reach - touch)) * dt / d;
          px[ia] += ex * pull; py[ia] += ey * pull; pz[ia] += ez * pull;
          px[ib] -= ex * pull; py[ib] -= ey * pull; pz[ib] -= ez * pull;
        } else if (rng() < 1 - Math.exp(-3.0 * dt)) { merge(ia, ib); break; }
      }
    }
    if (alive > stats.peak) stats.peak = alive;
    if (sprays > stats.peakSpray) stats.peakSpray = sprays;
  }

  // advance to the scene's absolute time; several render passes share one frame, so only a moving clock steps the model
  function step(t) {
    if (lastT < 0) lastT = t;
    var dt = t - lastT;
    if (!(dt > 0)) return false;
    lastT = t;
    if (dt > 1.5) dt = 1.5;
    var n = Math.max(1, Math.ceil(dt / 0.04)), h = dt / n;
    for (var k = 0; k < n; k++) advance(h);
    return true;
  }

  // release a cluster at (x, y, z): a disturbed patch of the bed lets a handful of pockets go, unevenly timed
  function puff(x, y, z, strength) {
    strength = clamp(strength || 1, 0.3, 2);
    var n = Math.round(4 + 9 * strength), made = 0;
    for (var k = 0; k < n; k++) {
      var a = rng() * 6.2832, rr = Math.pow(rng(), 0.7) * (0.10 + 0.20 * strength);
      events.push({ t: clock + 0.03 + rng() * (0.25 + 0.75 * strength),
        x: x + Math.cos(a) * rr, y: y + rng() * 0.05, z: z + Math.sin(a) * rr * 0.85,
        r: R_MIN + R_SPAN * Math.pow(rng(), R_POW) * (0.5 + 0.5 * strength), uy: 0.08 + 0.24 * rng() });
      made++;
    }
    stats.puffs = (stats.puffs || 0) + 1;
    return made;
  }

  // flatten the model to its current radius
  function radius(i) { return r0[i] * growth(py[i]); }
  // shape: 0 = sphere, > 0 = wider than tall
  function shape(i, r) {
    if (st[i] === 3) return 0.12;
    if (st[i] === 4) return 0.40 + 0.06 * Math.sin(wph[i]);           // a dome sitting on the sand
    var s = 0.02 + 1.7 * r + (0.035 + 0.75 * r + 0.8 * wob[i]) * Math.sin(wph[i]) + (0.018 + 0.30 * r) * Math.sin(wph[i] * 1.9 + 0.7);   // two beats: the outline breathes, never frozen
    if (splitT[i] >= 0) { var q = 1 - splitT[i] / splitDur[i]; s += 0.46 * q * q; }   // flattening as the neck stretches
    if (st[i] === 2) s += life[i] > 0 ? 0.30 : 0.30 + 0.38 * popT[i] / POP_TIME;
    return s;
  }

  // write the live instances, far ones first, into the attribute arrays of the THREE.Points
  function fill(cam, pos, size, spd, misc) {
    var n = 0, i, k, cx = 0, cy = 0, cz = 0;
    if (cam) { cx = cam.position.x; cy = cam.position.y; cz = cam.position.z; }
    for (i = 0; i < T; i++) {
      if (!st[i]) continue;
      order[n++] = i;
      if (cam) { var ex = px[i] - cx, ey = py[i] - cy, ez = pz[i] - cz; dist[i] = ex * ex + ey * ey + ez * ez; }
    }
    if (cam) {                                                        // insertion sort, back to front
      for (k = 1; k < n; k++) {
        var o = order[k], dv = dist[o];
        for (var j = k - 1; j >= 0 && dist[order[j]] < dv; j--) order[j + 1] = order[j];
        order[j + 1] = o;
      }
    }
    for (k = 0; k < n; k++) {
      i = order[k];
      var r = radius(i);
      pos[k * 3] = px[i]; pos[k * 3 + 1] = py[i]; pos[k * 3 + 2] = pz[i];
      size[k] = r; spd[k] = st[i] === 3 ? 0 : Math.max(vy[i], 0.05);
      // a necking bubble fades out over its last fifth of a second while the lobes fade in at its sides
      misc[k * 3] = shape(i, r); misc[k * 3 + 1] = alpha[i] * (splitT[i] >= 0 ? Math.max(0.15, splitT[i] / splitDur[i]) : 1); misc[k * 3 + 2] = seed[i];
    }
    for (k = n; k < T; k++) {
      pos[k * 3] = 0; pos[k * 3 + 1] = PARK_Y; pos[k * 3 + 2] = 0;
      size[k] = 0; spd[k] = 0; misc[k * 3] = 0; misc[k * 3 + 1] = 0; misc[k * 3 + 2] = 0;
    }
    return n;
  }

  // settle the plume before the first frame, so the scene opens on a steady state rather than on an empty column
  for (var w = 0; w < 1100; w++) advance(0.04);

  return {
    total: T, bubbleMax: N, dropletMax: T - N, stats: stats, vents: vents, events: events, ripples: ripples,
    now: function () { return clock; },
    step: step, fill: fill, puff: puff, setFlow: setFlow,
    snapshot: function () {
      var out = [];
      for (var i = 0; i < T; i++) if (st[i]) out.push({ i: i, st: st[i], x: px[i], y: py[i], z: pz[i], r: radius(i), r0: r0[i], vy: vy[i], gen: gen[i], shape: shape(i, radius(i)), alpha: alpha[i] });
      return out;
    },
    counts: function () {
      var b = 0, s = 0;
      for (var i = 0; i < T; i++) if (st[i]) { if (st[i] === 3) s++; else b++; }
      return { bubbles: b, spray: s, total: b + s };
    }
  };
}
