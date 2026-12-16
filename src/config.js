// ---- shared layout of the rock cleft under open water, plus the shape functions everything else samples ----
import { clamp, fbm, ridge, smoothstep, lerp } from './util.js';

export const NL = String.fromCharCode(10);

export const H_FLOOR = 6;          // sand floor sits at y = -H_FLOOR
export const TOP_Y = 18;           // top of the open cleft the walls lean toward
export const Z_NEAR = 10;          // the walls start behind the camera
export const Z_FAR = -46;          // deep end of the cleft, lost in the haze
export const Z_PLANT = 3.0;        // nothing grows nearer than this to the lens
export const BEAM_Z = -7;          // axis of the light shaft
export const WALL_X = 3.05;        // wall plane distance from the centre line
export const WATER_Y = 0.55;       // water surface
export const ROCK_TOP = 0.28;      // the rock walls end just under the surface
export const FLOW_N = 12;           // number of fish wake sources the flow shaders read per vertex

// the sun: far above the surface and a little behind the scene, so its rays come down almost parallel and lean toward the lens
// The sun stands well to the left, as it does in the reference photograph.  Straight overhead it ran
// parallel to the walls, so a plant growing out of the rock cast only a sliver of shadow on it;
// at 19 degrees off vertical the fronds throw their shadows down the rock face.
export const SUN_POS = [-13, 32, BEAM_Z - 4.0];
export const SUN_AIM = [0, -H_FLOOR, BEAM_Z + 1.5];

// The cleft is a V: widest under the surface, closing down to a narrow strip of sand, so the frame
// reads as an inverted triangle.  (It used to lean the other way - overhanging - which made the floor
// the widest part of the picture and left a lot of bare sand.)
export function slotHalfWidth(y) {
  var t = clamp((y + H_FLOOR) / (ROCK_TOP + H_FLOOR), 0, 1);   // 0 at the sand, 1 at the rim
  return WALL_X * (0.58 + 0.58 * Math.pow(t, 0.85));           // 1.77 at the sand -> 3.54 at the rim
}

// side = -1 (left) / +1 (right) / 0 (the old symmetric wall).  The two walls were mirror images of one
// function until now; each gets its own noise seeds so the cleft opens and pinches independently.
export function wallRelief(z, y, side) {
  var s = (side || 0) * 4.7;
  var n1 = ridge(z * 0.13, y * 0.17, 3.1 + s, 4);      // big crags
  var n2 = fbm(z * 0.45, y * 0.60, 11.3 + s, 4);        // medium lumps
  var crev = fbm(z * 1.40, y * 0.12, 21.0 + s, 3);      // vertical cracks
  return (n1 - 0.42) * 1.7 + (n2 - 0.5) * 0.8 + (crev - 0.5) * 0.7;
}

// The strata: river rock stands in ledges, and the cleft is not a constant slot.  Three shapes, all of
// them large compared with wallRelief()'s crags, which is what the walls were missing:
//   bays     the cleft opens into alcoves and pinches shut again every dozen metres
//   ledges   a shelf at -4.3 and a cornice at -2.0, both wandering up and down along z
//   talus    the wall flares out to meet the sand instead of standing on it
function ledgeShape(z, y, side) {
  var sd = side || 0;
  var warp = (fbm(z * 0.085, 5.5, 71.0 + sd * 9.0, 3) - 0.5) * 0.9;   // the ledge lines rise and fall along the cleft
  var shelf = -4.30 - 0.55 * sd;      // the left wall's shelf sits lower than the right's
  var l = 0;
  l += 0.34 * (smoothstep(shelf - 0.36, shelf - 0.10, y + warp) - smoothstep(shelf + 0.24, shelf + 0.44, y + warp));   // shelf
  l -= 0.30 * (smoothstep(-2.34, -2.10, y + warp * 1.3) - smoothstep(-1.34, -1.06, y + warp * 1.3));   // cornice
  l += 0.90 * smoothstep(-5.30, -6.15, y);                  // talus skirt
  return l;
}

// distance of the rock face from the centre line (unsigned): the cleft, opened out toward the lens
export function wallSurface(z, y, side) {
  var sd = side || 0;
  var base = slotHalfWidth(y) + wallRelief(z, y, sd);
  base += (fbm(z * 0.052, 3.7, 41.0 + sd * 13.0, 3) - 0.5) * 1.15;      // bays
  base += ledgeShape(z, y, sd);
  return base + 1.5 * smoothstep(-4.0, 8.0, z);   // the mouth of the cleft opens toward the lens, but less than before: it fought the V
}

// inward-pointing wall normal at (z, y) for side = -1 (left) / +1 (right)
export function wallNormal(side, z, y) {
  var e = 0.12;
  var fz = (wallSurface(z + e, y, side) - wallSurface(z - e, y, side)) / (2 * e);
  var fy = (wallSurface(z, y + e, side) - wallSurface(z, y - e, side)) / (2 * e);
  var nx = -side, ny = fy, nz = fz;
  var l = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
  return [nx / l, ny / l, nz / l];
}
