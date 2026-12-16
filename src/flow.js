// ---- water flow / fish wake ----
// A lightweight Lagrangian wake field: every fish carries its heading, speed and body size into the
// shaders, and the shaders evaluate the flow it leaves around and behind itself:
//   * beside the body the water is pushed out of the way (a radial push)
//   * behind it a vortex street trails: alternating side-to-side waves that die off with distance
//   * the wake field is sampled by the foliage (leaves and grass bend and spring back) and by the
//     water surface (rings spread out over the top when a fish swims through the shaft)
// The model is pure JS so both renderers share the same numbers.
// One "wake" = 2 vec4:  A = (x, y, z, body half-length),  B = (heading x, heading y, heading z, speed).
import { FLOW_N } from './config.js';

export var WAKE_N = FLOW_N;
export { FLOW_N };

export function createFlow() {
  var A = new Float32Array(FLOW_N * 4), B = new Float32Array(FLOW_N * 4);
  function update(t, state) {
    var P = state.P, H = state.H, S = state.S, sizes = state.A || state.scales || null;
    for (var i = 0; i < FLOW_N; i++) {
      var o = i * 4;
      if (P && i < P.length && S && S[i] > 0.03) {
        var p = P[i], h = H[i];
        A[o] = p.x; A[o + 1] = p.y; A[o + 2] = p.z; A[o + 3] = sizes ? sizes[i] : 0.46;
        B[o] = h.x; B[o + 1] = h.y; B[o + 2] = h.z; B[o + 3] = S[i];
      } else {
        A[o] = 0; A[o + 1] = 0; A[o + 2] = 0; A[o + 3] = 0;
        B[o] = 0; B[o + 1] = 0; B[o + 2] = 0; B[o + 3] = 0;
      }
    }
  }
  return { A: A, B: B, update: update };
}
