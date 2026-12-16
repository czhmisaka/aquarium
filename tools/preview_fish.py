#!/usr/bin/env python3
"""Render a side view of a fish GLB with its texture, for checking rebuild_fish.py.

Usage: python3 tools/preview_fish.py out.png a.glb [b.glb ...]
"""
import io
import json
import os
import struct
import sys

import numpy as np
from PIL import Image


def load_glb(path):
    b = open(path, 'rb').read()
    clen, _ = struct.unpack_from('<II', b, 12)
    j = json.loads(b[20:20 + clen])
    bs = 20 + clen + 8

    def acc(i):
        a = j['accessors'][i]
        bv = j['bufferViews'][a['bufferView']]
        off = bs + bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        ct = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[a['componentType']]
        nc = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
        return np.frombuffer(b, dtype=ct, count=a['count'] * nc, offset=off).reshape(a['count'], nc)

    P, U, N, I = [], [], [], []
    for m in j['meshes']:
        for p in m['primitives']:
            base = sum(len(x) for x in P)
            P.append(acc(p['attributes']['POSITION']).astype(np.float64))
            U.append(acc(p['attributes']['TEXCOORD_0']).astype(np.float64))
            N.append(acc(p['attributes']['NORMAL']).astype(np.float64))
            I.append(acc(p['indices']).reshape(-1, 3).astype(np.int64) + base)
    tex = None
    for im in j.get('images', []):
        bv = j['bufferViews'][im['bufferView']]
        off = bs + bv.get('byteOffset', 0)
        tex = Image.open(io.BytesIO(b[off:off + bv['byteLength']])).convert('RGBA')
        break
    return np.vstack(P), np.vstack(U), np.vstack(N), np.vstack(I), tex


def render(path, W=900, H=520):
    P, U, N, I, tex = load_glb(path)
    ext = P.max(0) - P.min(0)
    o = np.argsort(-ext)
    aL, aH, aT = int(o[0]), int(o[1]), int(o[2])
    cen = (P.max(0) + P.min(0)) / 2
    sc = 0.86 * W / max(ext[aL], 1e-9)
    sx = (P[:, aL] - cen[aL]) * sc + W / 2
    sy = H / 2 - (P[:, aH] - cen[aH]) * sc
    T = np.asarray(tex).astype(np.float32) / 255.0
    th, tw = T.shape[:2]
    img = np.zeros((H, W, 3), np.float32)
    alpha = np.zeros((H, W), np.float32)
    depth = np.full((H, W), -1e9, np.float32)
    order = np.argsort(P[I].mean(axis=1)[:, aT])
    for t in order:
        a, b, c = I[t]
        x0, x1, x2 = sx[a], sx[b], sx[c]
        y0, y1, y2 = sy[a], sy[b], sy[c]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            continue
        minx, maxx = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 1, W - 1)
        miny, maxy = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 1, H - 1)
        if maxx < minx or maxy < miny:
            continue
        X, Y = np.meshgrid(np.arange(minx, maxx + 1) + 0.5, np.arange(miny, maxy + 1) + 0.5)
        w0 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / den
        w1 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / den
        w2 = 1 - w0 - w1
        m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not m.any():
            continue
        u = w0 * U[a, 0] + w1 * U[b, 0] + w2 * U[c, 0]
        v = w0 * U[a, 1] + w1 * U[b, 1] + w2 * U[c, 1]
        px = np.clip((u * tw).astype(int), 0, tw - 1)
        py = np.clip((v * th).astype(int), 0, th - 1)      # glTF: v runs down the image
        texel = T[py, px]
        z = w0 * P[a, aT] + w1 * P[b, aT] + w2 * P[c, aT]
        sub = depth[miny:maxy + 1, minx:maxx + 1]
        win = m & (z > sub) & (texel[..., 3] > 0.03)
        sub[win] = z[win]
        img[miny:maxy + 1, minx:maxx + 1][win] = texel[..., :3][win]
        alpha[miny:maxy + 1, minx:maxx + 1][win] = texel[..., 3][win]
    bg = np.zeros((H, W, 3), np.float32)
    bg[..., 0], bg[..., 1], bg[..., 2] = 0.04, 0.16, 0.17
    out = bg * (1 - alpha[..., None]) + img * alpha[..., None]
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8), 'RGB')


if __name__ == '__main__':
    out = sys.argv[1]
    files = sys.argv[2:]
    tiles = [render(f) for f in files]
    sheet = Image.new('RGB', (sum(t.width for t in tiles), tiles[0].height), (0, 0, 0))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width
    sheet.save(out)
    print('wrote', out, sheet.size)
