// ---- BVH for software ray tracing on the GPU (WebGPU storage buffers) ----
// Node layout, 8 floats (32 bytes), depth first, the left child is always the next node:
//   [minx, miny, minz, A,  maxx, maxy, maxz, B]
//   B > 0 : leaf, B triangles starting at slot A
//   B < 0 : inner node, split axis = -B, right child index = A
// The triangles are reordered by `order` so that a leaf's slots are contiguous.
export function buildBVH(pos, maxLeaf) {
  var n = (pos.length / 9) | 0;
  maxLeaf = maxLeaf || 4;
  var tmin = new Float32Array(n * 3), tmax = new Float32Array(n * 3), cen = new Float32Array(n * 3);
  for (var t = 0; t < n; t++) {
    var o = t * 9;
    for (var a = 0; a < 3; a++) {
      var p0 = pos[o + a], p1 = pos[o + 3 + a], p2 = pos[o + 6 + a];
      var lo = Math.min(p0, p1, p2), hi = Math.max(p0, p1, p2);
      tmin[t * 3 + a] = lo; tmax[t * 3 + a] = hi; cen[t * 3 + a] = (lo + hi) * 0.5;
    }
  }
  var order = new Uint32Array(n);
  for (var i = 0; i < n; i++) order[i] = i;
  var nodes = new Float32Array(Math.max(1, 2 * n) * 8);
  var count = 0, BINS = 12;
  var binCount = new Uint32Array(BINS), binMin = new Float32Array(BINS * 3), binMax = new Float32Array(BINS * 3);
  var rightArea = new Float32Array(BINS), rightCnt = new Uint32Array(BINS);
  function area(dx, dy, dz) { return dx * dy + dy * dz + dz * dx; }

  function rec(start, end, depth) {
    var idx = count++, o = idx * 8;
    var mnx = Infinity, mny = Infinity, mnz = Infinity, mxx = -Infinity, mxy = -Infinity, mxz = -Infinity;
    var cnx = Infinity, cny = Infinity, cnz = Infinity, cxx = -Infinity, cxy = -Infinity, cxz = -Infinity;
    for (var i = start; i < end; i++) {
      var t = order[i] * 3;
      if (tmin[t] < mnx) mnx = tmin[t]; if (tmin[t + 1] < mny) mny = tmin[t + 1]; if (tmin[t + 2] < mnz) mnz = tmin[t + 2];
      if (tmax[t] > mxx) mxx = tmax[t]; if (tmax[t + 1] > mxy) mxy = tmax[t + 1]; if (tmax[t + 2] > mxz) mxz = tmax[t + 2];
      if (cen[t] < cnx) cnx = cen[t]; if (cen[t + 1] < cny) cny = cen[t + 1]; if (cen[t + 2] < cnz) cnz = cen[t + 2];
      if (cen[t] > cxx) cxx = cen[t]; if (cen[t + 1] > cxy) cxy = cen[t + 1]; if (cen[t + 2] > cxz) cxz = cen[t + 2];
    }
    nodes[o] = mnx; nodes[o + 1] = mny; nodes[o + 2] = mnz; nodes[o + 4] = mxx; nodes[o + 5] = mxy; nodes[o + 6] = mxz;
    var cnt = end - start;
    if (cnt <= maxLeaf) { nodes[o + 3] = start; nodes[o + 7] = cnt; return idx; }
    var ex = cxx - cnx, ey = cxy - cny, ez = cxz - cnz;
    var axis = ex >= ey && ex >= ez ? 0 : (ey >= ez ? 1 : 2);
    var lo = axis === 0 ? cnx : (axis === 1 ? cny : cnz), ext = axis === 0 ? ex : (axis === 1 ? ey : ez);
    var mid = start;
    if (ext > 1e-9 && depth < 44) {
      var k = BINS / ext * 0.9999;
      for (var b = 0; b < BINS; b++) { binCount[b] = 0; binMin[b * 3] = binMin[b * 3 + 1] = binMin[b * 3 + 2] = Infinity; binMax[b * 3] = binMax[b * 3 + 1] = binMax[b * 3 + 2] = -Infinity; }
      for (var i2 = start; i2 < end; i2++) {
        var t2 = order[i2] * 3, b2 = Math.min(BINS - 1, ((cen[t2 + axis] - lo) * k) | 0);
        binCount[b2]++;
        for (var a = 0; a < 3; a++) { if (tmin[t2 + a] < binMin[b2 * 3 + a]) binMin[b2 * 3 + a] = tmin[t2 + a]; if (tmax[t2 + a] > binMax[b2 * 3 + a]) binMax[b2 * 3 + a] = tmax[t2 + a]; }
      }
      var ax = Infinity, ay = Infinity, az = Infinity, bx = -Infinity, by = -Infinity, bz = -Infinity, c = 0;
      for (var b3 = BINS - 1; b3 > 0; b3--) {
        if (binCount[b3]) {
          ax = Math.min(ax, binMin[b3 * 3]); ay = Math.min(ay, binMin[b3 * 3 + 1]); az = Math.min(az, binMin[b3 * 3 + 2]);
          bx = Math.max(bx, binMax[b3 * 3]); by = Math.max(by, binMax[b3 * 3 + 1]); bz = Math.max(bz, binMax[b3 * 3 + 2]);
        }
        c += binCount[b3]; rightCnt[b3] = c; rightArea[b3] = c ? area(bx - ax, by - ay, bz - az) : 0;
      }
      ax = ay = az = Infinity; bx = by = bz = -Infinity; c = 0;
      var best = Infinity, bestBin = -1;
      for (var b4 = 0; b4 < BINS - 1; b4++) {
        if (binCount[b4]) {
          ax = Math.min(ax, binMin[b4 * 3]); ay = Math.min(ay, binMin[b4 * 3 + 1]); az = Math.min(az, binMin[b4 * 3 + 2]);
          bx = Math.max(bx, binMax[b4 * 3]); by = Math.max(by, binMax[b4 * 3 + 1]); bz = Math.max(bz, binMax[b4 * 3 + 2]);
        }
        c += binCount[b4];
        if (c === 0 || rightCnt[b4 + 1] === 0) continue;
        var cost = c * area(bx - ax, by - ay, bz - az) + rightCnt[b4 + 1] * rightArea[b4 + 1];
        if (cost < best) { best = cost; bestBin = b4; }
      }
      if (bestBin >= 0) {
        var i3 = start, j3 = end - 1;
        while (i3 <= j3) {
          var tb = Math.min(BINS - 1, ((cen[order[i3] * 3 + axis] - lo) * k) | 0);
          if (tb <= bestBin) i3++;
          else { var tmp = order[i3]; order[i3] = order[j3]; order[j3] = tmp; j3--; }
        }
        mid = i3;
      }
    }
    if (mid === start || mid === end) mid = (start + end) >> 1;   // no usable split: halve anyway, the boxes stay valid
    rec(start, mid, depth + 1);
    var right = rec(mid, end, depth + 1);
    nodes[o + 3] = right; nodes[o + 7] = -(axis + 1);
    return idx;
  }
  if (n > 0) rec(0, n, 0);
  return { nodes: nodes.slice(0, count * 8), order: order, count: count };
}

// 24 floats per triangle: v0, mat | e1, 0 | e2, 0 | colour, 0 | uv0, uv1, uv2, 0, 0
// `slotOf` maps an original triangle index to its material id (or a function of it); `triOffset` is added to every leaf slot
// when several BVHs share one triangle buffer.
export function packTriangles(pos, order, col, mat, uv, triOffset) {
  var n = order.length, out = new Float32Array(n * 24);
  for (var s = 0; s < n; s++) {
    var t = order[s], o = t * 9, w = s * 24;
    var ax = pos[o], ay = pos[o + 1], az = pos[o + 2], bx = pos[o + 3], by = pos[o + 4], bz = pos[o + 5], cx = pos[o + 6], cy = pos[o + 7], cz = pos[o + 8];
    out[w] = ax; out[w + 1] = ay; out[w + 2] = az; out[w + 3] = mat ? mat[t] : 0;
    out[w + 4] = bx - ax; out[w + 5] = by - ay; out[w + 6] = bz - az; out[w + 7] = 0;
    out[w + 8] = cx - ax; out[w + 9] = cy - ay; out[w + 10] = cz - az; out[w + 11] = 0;
    out[w + 12] = col ? col[t * 3] : 0.5; out[w + 13] = col ? col[t * 3 + 1] : 0.5; out[w + 14] = col ? col[t * 3 + 2] : 0.5; out[w + 15] = 0;
    if (uv) { out[w + 16] = uv[t * 6]; out[w + 17] = uv[t * 6 + 1]; out[w + 18] = uv[t * 6 + 2]; out[w + 19] = uv[t * 6 + 3]; out[w + 20] = uv[t * 6 + 4]; out[w + 21] = uv[t * 6 + 5]; }
  }
  return out;
}

// leaf slots in `nodes` index the packed triangle buffer: shift them when the triangles are appended after another set
export function offsetLeaves(nodes, triOffset, nodeOffset) {
  for (var o = 0; o < nodes.length; o += 8) if (nodes[o + 7] > 0) nodes[o + 3] += triOffset;
  return nodes;
}
