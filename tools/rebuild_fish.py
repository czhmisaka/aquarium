#!/usr/bin/env python3
"""Rebuild the low-poly fish GLBs into smooth, textured assets.

The five fish in assets/ are low-poly game scans: 268-576 triangles and a 32x32
palette texture, so on screen they are flat lozenges with triangle fins.  This
tool keeps each species' own shape and gives it

  * Loop-subdivided geometry (2 levels) with smooth normals, so the silhouette
    has no facets and MSAA has something to work with,
  * its own UV layout: the body is unwrapped as a tube (length x angle around the
    spine, seam on the belly) so it fills most of the texture, every fin gets a
    cell of its own, and the eye gets one too,
  * a 1024x1024 texture baked into that layout: scales, countershading, mottling
    and a lateral line on the body, rays and a translucent falloff on the fins,
    and a painted eye,
  * a `_fin` vertex attribute holding the exact fin mask (fins are separate mesh
    components, so this is known exactly instead of guessed by counting layers
    across the thickness).

Usage: python3 tools/rebuild_fish.py [--only name,name] [--levels 2] [--size 1024]
Reads assets/orig/<name>.glb (the original is copied there the first time) and
writes assets/<name>.glb.
"""
import io
import json
import math
import os
import struct
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.normpath(os.path.join(HERE, '..', 'assets'))
ORIG = os.path.join(ASSETS, 'orig')

# ---- per-species look -------------------------------------------------------------
# back / flank / belly are the three countershading bands, fin / fin_tip the fin
# gradient, patch a white blotch amount, spots a dark speckle amount, ns the number
# of scales along the body, rays the fin ray count, fin_alpha the (root, tip) opacity
SPEC = {
    'goldfish': dict(back=(0.84, 0.26, 0.03), flank=(0.98, 0.50, 0.08), belly=(1.00, 0.74, 0.34),
                     fin=(1.00, 0.52, 0.12), fin_tip=(1.00, 0.80, 0.46),
                     patch=0.30, patch_col=(1.0, 0.95, 0.86), spots=0.0, spot_col=(0.2, 0.1, 0.05),
                     ns=30, scale=0.50, mottle=0.10, rays=44, fin_alpha=(0.93, 0.40)),
    'trout': dict(back=(0.36, 0.39, 0.25), flank=(0.80, 0.62, 0.56), belly=(0.95, 0.92, 0.86),
                  fin=(0.60, 0.45, 0.38), fin_tip=(0.86, 0.70, 0.62),
                  patch=0.0, patch_col=(1, 1, 1), spots=0.60, spot_col=(0.14, 0.12, 0.08),
                  ns=38, scale=0.38, mottle=0.14, rays=50, fin_alpha=(0.92, 0.46)),
    'kingfish': dict(back=(0.16, 0.29, 0.39), flank=(0.60, 0.70, 0.74), belly=(0.94, 0.96, 0.96),
                     fin=(0.16, 0.25, 0.31), fin_tip=(0.42, 0.54, 0.60),
                     patch=0.0, patch_col=(1, 1, 1), spots=0.0, spot_col=(0, 0, 0),
                     ns=42, scale=0.32, mottle=0.08, rays=58, fin_alpha=(0.92, 0.50)),
    'piranha': dict(back=(0.32, 0.35, 0.40), flank=(0.58, 0.60, 0.64), belly=(0.84, 0.34, 0.15),
                    fin=(0.32, 0.18, 0.16), fin_tip=(0.62, 0.30, 0.20),
                    patch=0.0, patch_col=(1, 1, 1), spots=0.25, spot_col=(0.10, 0.10, 0.12),
                    ns=32, scale=0.42, mottle=0.10, rays=42, fin_alpha=(0.93, 0.46)),
    # barramundi already ships a real photo texture: only the geometry is rebuilt
    'barramundi': dict(keep=True, levels=1, ns=36, scale=0.30, rays=54, fin_alpha=(0.92, 0.50)),
}

# texture layout, as fractions of the texture height (v runs DOWN, glTF style)
BODY_TOP = 0.016        # first row of the body tube
BODY_H = 0.527          # its height: u along the body, v around the spine
BODY_PAD = 0.055        # a copy of the tube's first rows, for the triangles that
                        # straddle the belly seam and unwrap past its end
FIN_TOP = 0.610         # first row of the fin cells (and the eye cell)
COLS = 4


# ----------------------------------------------------------------------------- io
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


def write_glb(path, P, N, UV, FIN, I, tex, blend=True):
    """A minimal GLB: one mesh, one material, one PNG base-colour texture."""
    buf = bytearray()
    views = []

    def add(data, target=None):
        while len(buf) % 4:
            buf.append(0)
        v = {'buffer': 0, 'byteOffset': len(buf), 'byteLength': len(data)}
        if target:
            v['target'] = target
        views.append(v)
        buf.extend(data)
        return len(views) - 1

    def f32(a):
        return np.ascontiguousarray(a, dtype='<f4').tobytes()

    small = len(P) < 65536
    vP = add(f32(P), 34962)
    vN = add(f32(N), 34962)
    vU = add(f32(UV), 34962)
    vF = add(f32(FIN), 34962)
    idx = np.ascontiguousarray(I.reshape(-1), dtype='<u2' if small else '<u4').tobytes()
    vI = add(idx, 34963)
    bio = io.BytesIO()
    tex.save(bio, 'PNG', optimize=True)
    vT = add(bio.getvalue())

    lo, hi = P.min(0), P.max(0)
    gltf = {
        'asset': {'version': '2.0', 'generator': 'rebuild_fish.py'},
        'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0, 'name': 'fish'}],
        'meshes': [{'primitives': [{
            'attributes': {'POSITION': 0, 'NORMAL': 1, 'TEXCOORD_0': 2, '_FIN': 3},
            'indices': 4, 'material': 0, 'mode': 4}]}],
        'materials': [{'name': 'fish', 'doubleSided': True,
                       'alphaMode': 'BLEND' if blend else 'MASK', 'alphaCutoff': 0.5,
                       'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0.0,
                                                'roughnessFactor': 0.55}}],
        'textures': [{'source': 0, 'sampler': 0}],
        'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}],
        'images': [{'bufferView': vT, 'mimeType': 'image/png', 'name': 'baseColor'}],
        'accessors': [
            {'bufferView': vP, 'componentType': 5126, 'count': len(P), 'type': 'VEC3',
             'min': [float(x) for x in lo], 'max': [float(x) for x in hi]},
            {'bufferView': vN, 'componentType': 5126, 'count': len(N), 'type': 'VEC3'},
            {'bufferView': vU, 'componentType': 5126, 'count': len(UV), 'type': 'VEC2'},
            {'bufferView': vF, 'componentType': 5126, 'count': len(FIN), 'type': 'SCALAR'},
            {'bufferView': vI, 'componentType': 5123 if small else 5125,
             'count': int(I.size), 'type': 'SCALAR'},
        ],
        'bufferViews': views,
        'buffers': [{'byteLength': len(buf)}],
    }
    while len(buf) % 4:
        buf.append(0)
    gltf['buffers'][0]['byteLength'] = len(buf)
    js = json.dumps(gltf, separators=(',', ':')).encode()
    js += b' ' * ((4 - len(js) % 4) % 4)
    out = bytearray()
    out += struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(buf))
    out += struct.pack('<II', len(js), 0x4E4F534A) + js
    out += struct.pack('<II', len(buf), 0x004E4942) + bytes(buf)
    open(path, 'wb').write(bytes(out))


# ------------------------------------------------------------------- mesh basics
def canonical(P):
    """Length -> +Z, height -> +Y, thickness -> X, centred, unit length.

    Same frame the page derives at load time (src/fish.js detectFishAxes), baked
    here so the asset is already in it.  The permutation is made a proper rotation,
    never a mirror, so the normals keep their handedness.
    """
    ext = P.max(0) - P.min(0)
    o = np.argsort(-ext)
    aL, aH, aT = int(o[0]), int(o[1]), int(o[2])
    perm = [aT, aH, aL]
    sign = -1.0 if perm in ([1, 0, 2], [0, 2, 1], [2, 1, 0]) else 1.0   # keep det = +1
    Q = np.stack([sign * P[:, aT], P[:, aH], P[:, aL]], axis=1)
    lo, hi = Q.min(0), Q.max(0)
    return (Q - (lo + hi) / 2) / ((hi - lo)[2] or 1.0)


def weld(P, tol):
    key = np.round(P / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)


def components(Iw, nv):
    parent = np.arange(nv)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in Iw:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[rc] = ra
    return np.array([find(x) for x in Iw[:, 0]])


def loop_subdivide(V, F):
    """One level of Loop subdivision on a welded triangle mesh."""
    nv = len(V)
    m = len(F)
    E = np.vstack([np.sort(F[:, [0, 1]], axis=1), np.sort(F[:, [1, 2]], axis=1),
                   np.sort(F[:, [2, 0]], axis=1)])
    uniq, inv = np.unique(E, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    ne = len(uniq)
    opp = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    e_opp = [[] for _ in range(ne)]
    for k in range(3 * m):
        e_opp[inv[k]].append(int(opp[k]))
    a, b = uniq[:, 0], uniq[:, 1]
    mid = np.zeros((ne, 3))
    nbr = [set() for _ in range(nv)]
    for e in range(ne):
        i, j = int(a[e]), int(b[e])
        nbr[i].add(j)
        nbr[j].add(i)
        o = e_opp[e]
        if len(o) == 2:
            mid[e] = 0.375 * (V[i] + V[j]) + 0.125 * (V[o[0]] + V[o[1]])
        else:
            mid[e] = 0.5 * (V[i] + V[j])          # boundary edge
    newV = np.zeros((nv, 3))
    for i in range(nv):
        n = len(nbr[i])
        if n < 3:
            newV[i] = V[i]
            continue
        beta = 0.1875 if n == 3 else (0.625 - (0.375 + 0.25 * np.cos(2 * np.pi / n)) ** 2) / n
        newV[i] = (1 - n * beta) * V[i] + beta * V[list(nbr[i])].sum(0)
    V2 = np.vstack([newV, mid])
    m01, m12, m20 = nv + inv[:m], nv + inv[m:2 * m], nv + inv[2 * m:]
    F2 = np.vstack([np.stack([F[:, 0], m01, m20], axis=1), np.stack([F[:, 1], m12, m01], axis=1),
                    np.stack([F[:, 2], m20, m12], axis=1), np.stack([m01, m12, m20], axis=1)])
    return V2, F2


def smooth_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    l = np.linalg.norm(N, axis=1, keepdims=True)
    return np.where(l > 1e-12, N / np.maximum(l, 1e-12), np.array([0.0, 1.0, 0.0]))


# ---------------------------------------------------------------------- noise
def hash3(a, b, c):
    v = np.sin(a * 12.9898 + b * 78.233 + c * 37.719) * 43758.5453
    return v - np.floor(v)


def vnoise3(p):
    """Value noise on an (..., 3) array of coordinates, 0..1."""
    i = np.floor(p)
    f = p - i
    f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        wx = f[..., 0] if dx else 1 - f[..., 0]
        for dy in (0, 1):
            wy = f[..., 1] if dy else 1 - f[..., 1]
            for dz in (0, 1):
                wz = f[..., 2] if dz else 1 - f[..., 2]
                out = out + wx * wy * wz * hash3(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz)
    return out


def fbm3(p):
    return 0.55 * vnoise3(p) + 0.28 * vnoise3(p * 2.03 + 11.7) + 0.17 * vnoise3(p * 4.1 + 3.3)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ rasterising
def rasterize(UVc, attrs, W, H, wrap_v=False):
    """Per-texel interpolation of per-corner attributes over a WxH island buffer.

    UVc are island-local pixel coordinates (u * W, v * H).  With wrap_v the rows wrap,
    which is what the body tube needs: its belly seam is the top and bottom row.
    """
    cov = np.zeros((H, W), bool)
    out = {k: np.zeros((H, W, v.shape[2]), np.float32) for k, v in attrs.items()}
    for t in range(len(UVc)):
        (x0, y0), (x1, y1), (x2, y2) = UVc[t]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            continue
        minx, maxx = max(int(np.floor(min(x0, x1, x2))), 0), min(int(np.ceil(max(x0, x1, x2))), W - 1)
        miny, maxy = int(np.floor(min(y0, y1, y2))), int(np.ceil(max(y0, y1, y2)))
        if maxx < minx or maxy < miny:
            continue
        X, Y = np.meshgrid(np.arange(minx, maxx + 1) + 0.5, np.arange(miny, maxy + 1) + 0.5)
        w0 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / den
        w1 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not inside.any():
            continue
        Wt = np.clip(np.stack([w0, w1, w2], axis=-1), 0, 1)
        Wt /= np.maximum(Wt.sum(-1, keepdims=True), 1e-9)
        rows = np.arange(miny, maxy + 1)
        cols = np.arange(minx, maxx + 1)
        if wrap_v:
            rows = rows % H
        elif miny < 0 or maxy > H - 1:
            keep = (rows >= 0) & (rows <= H - 1)
            rows = rows[keep]
            inside = inside[keep]
            Wt = Wt[keep]
            if not inside.any():
                continue
        # one fancy-index assignment: out[k][rows, cols][inside] = ... would write into a copy
        rr, cc = np.meshgrid(rows, cols, indexing='ij')
        for k, v in attrs.items():
            out[k][rr[inside], cc[inside]] = np.tensordot(Wt, v[t], axes=([-1], [0]))[inside]
        cov[rr[inside], cc[inside]] = True
    return out, cov


def dilate(img, cov, passes=10):
    img = img.copy()
    cov = cov.copy()
    for _ in range(passes):
        acc = np.zeros_like(img)
        cnt = np.zeros(cov.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            sh = np.roll(np.roll(img, dy, 0), dx, 1)
            sc = np.roll(np.roll(cov, dy, 0), dx, 1)
            acc += sh * sc[..., None]
            cnt += sc
        grow = (~cov) & (cnt > 0)
        img[grow] = acc[grow] / cnt[grow][:, None]
        cov |= grow
    return img


# ------------------------------------------------------------------- the rebuild
def rebuild(name, levels=2, size=1024):
    spec = SPEC[name]
    levels = spec.get('levels', levels)
    src = os.path.join(ASSETS, name + '.glb')
    if not os.path.exists(os.path.join(ORIG, name + '.glb')):
        os.makedirs(ORIG, exist_ok=True)
        open(os.path.join(ORIG, name + '.glb'), 'wb').write(open(src, 'rb').read())
    src = os.path.join(ORIG, name + '.glb')
    P, U, N, I, tex = load_glb(src)
    P = canonical(P)

    # weld by position: the scans ship unwelded (one vertex per triangle corner)
    inv = weld(P, 1e-4)
    Pw = np.zeros((inv.max() + 1, 3))
    Pw[inv] = P
    Iw = inv[I]
    comp = components(Iw, len(Pw))
    cids = sorted(set(comp.tolist()), key=lambda c: -(comp == c).sum())

    # ---- classify: the biggest component is the body, small symmetric pairs on the
    # head are the eyes, everything else is a fin
    body_c = cids[0]
    body_pts = Pw[np.unique(Iw[comp == body_c])]
    eye_c, fin_c = [], []
    for c in cids[1:]:
        pts = Pw[np.unique(Iw[comp == c])]
        d = np.linalg.norm(pts[:, None, :] - body_pts[None, :, :], axis=2).min()
        ext = pts.max(0) - pts.min(0)
        if pts[:, 2].mean() > 0.30 and ext.max() < 0.12 and d < 0.05:
            eye_c.append(c)
        else:
            fin_c.append(c)

    # ---- subdivide the welded mesh, carrying the corner UVs and the component id
    UVc = U[I]
    V, F = Pw, Iw
    for _ in range(levels):
        V, F = loop_subdivide(V, F)
        uv0, uv1, uv2 = UVc[:, 0], UVc[:, 1], UVc[:, 2]
        u01, u12, u20 = (uv0 + uv1) / 2, (uv1 + uv2) / 2, (uv2 + uv0) / 2
        UVc = np.concatenate([np.stack([uv0, u01, u20], axis=1), np.stack([uv1, u12, u01], axis=1),
                              np.stack([uv2, u20, u12], axis=1), np.stack([u01, u12, u20], axis=1)], axis=0)
        comp = np.concatenate([comp, comp, comp, comp])
    Ns = smooth_normals(V, F)

    isfin = np.zeros(len(V))
    iseye = np.zeros(len(V))
    for c in fin_c:
        isfin[np.unique(F[comp == c])] = 1.0
    for c in eye_c:
        iseye[np.unique(F[comp == c])] = 1.0
    body_v = np.unique(F[comp == body_c])
    body_now = V[body_v]

    if spec.get('keep'):
        # barramundi: a real photo texture already, so only the geometry is rebuilt
        key = np.concatenate([F.reshape(-1, 1), np.round(UVc.reshape(-1, 2) * 8192).astype(np.int64)], axis=1)
        _, first, invv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        corner = first
        out_tex = tex
        Pout, Nout = V[F.reshape(-1)[corner]], Ns[F.reshape(-1)[corner]]
        UVout = UVc.reshape(-1, 2)[corner]
        FINout = isfin[F.reshape(-1)[corner]]
        Iout = invv.reshape(-1).reshape(-1, 3)
        write_glb(os.path.join(ASSETS, name + '.glb'), Pout, Nout, UVout, FINout, Iout, out_tex, blend=False)
        return dict(name=name, verts=len(Pout), tris=len(Iout), kb=os.path.getsize(os.path.join(ASSETS, name + '.glb')) / 1024,
                    eyes=len(eye_c), fins=len(fin_c), ns=spec['ns'], nt=0, keep=True)

    # ---- UV layout -----------------------------------------------------------------
    # body: a tube, u along the length, v around the spine, seam on the belly
    cen = body_now.mean(0)
    yc = float(cen[1])
    zlo, zhi = float(body_now[:, 2].min()), float(body_now[:, 2].max())
    theta = np.arctan2(V[:, 0], V[:, 1] - yc)                 # 0 on the back, +-pi on the belly
    bu = (zhi - V[:, 2]) / max(zhi - zlo, 1e-9)
    bv = 0.5 + theta / (2 * np.pi)
    r0 = int(round(BODY_TOP * size))
    body_h = int(round(BODY_H * size))
    body_w = size
    pad = int(round(BODY_PAD * size))
    fin_top = int(round(FIN_TOP * size))
    fin_h = size - fin_top
    UVbody = np.stack([bu[F] * body_w, bv[F] * body_h], axis=-1)
    # a triangle that straddles the belly seam has to be unwrapped before it is drawn
    span = UVbody[..., 1].max(-1) - UVbody[..., 1].min(-1)
    for t in np.where(span > body_h * 0.5)[0]:
        lo = UVbody[t, :, 1] < body_h * 0.5
        UVbody[t, lo, 1] += body_h

    # fins: one cell each, u = distance along the fin, v = angle around its root
    ncells = len(fin_c) + 1
    rows = int(math.ceil(ncells / COLS))
    cell_w, cell_h = size // COLS, fin_h // rows
    fin_uv = np.zeros((len(F), 3, 2))
    fin_par = np.zeros((len(V), 2))                            # r, phi
    for k, c in enumerate(fin_c):
        vid = np.unique(F[comp == c])
        pts = V[vid]
        d = np.linalg.norm(pts[:, None, :] - body_now[None, :, :], axis=2).min(1)
        root = pts[d <= np.percentile(d, 12)].mean(0)
        far = pts[d >= np.percentile(d, 60)].mean(0)
        axis = far - root
        axis /= max(np.linalg.norm(axis), 1e-9)
        _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
        e2 = np.cross(vt[2], axis)
        e2 /= max(np.linalg.norm(e2), 1e-9)
        rel = pts - root
        along = rel @ axis
        across = rel @ e2
        r = np.clip(along / max(along.max(), 1e-9), 0, 1)
        ph = np.arctan2(across, np.maximum(along, 1e-6))
        core = r > 0.25
        pmin, pmax = (ph[core].min(), ph[core].max()) if core.any() else (-1.0, 1.0)
        if pmax - pmin < 0.2:
            pmin, pmax = pmin - 0.1, pmax + 0.1
        phn = np.clip((ph - pmin) / (pmax - pmin), 0, 1)
        fin_par[vid, 0] = r
        fin_par[vid, 1] = ph
        fmask = np.where(comp == c)[0]
        idx = np.full(len(V), -1)
        idx[vid] = np.arange(len(vid))
        q = idx[F[fmask]]                                     # (faces, 3) local vertex ids
        fin_uv[fmask, :, 0] = (0.04 + 0.92 * r[q]) * cell_w
        fin_uv[fmask, :, 1] = (0.06 + 0.88 * phn[q]) * cell_h

    # eye: a planar side view into the last cell
    eye_uv = np.zeros((len(F), 3, 2))
    eye_cell = len(fin_c)
    ecx, ecy = eye_cell % COLS, eye_cell // COLS
    for c in eye_c:
        fmask = np.where(comp == c)[0]
        vid = np.unique(F[fmask])
        pts = V[vid]
        ec = pts.mean(0)
        rad = max(np.linalg.norm((pts - ec)[:, 1:], axis=1).max(), 1e-6)
        idx = np.full(len(V), -1)
        idx[vid] = np.arange(len(vid))
        q = idx[F[fmask]]
        rel = pts[q] - ec
        eye_uv[fmask, :, 0] = (0.5 + 0.44 * rel[..., 2] / rad) * cell_w
        eye_uv[fmask, :, 1] = (0.5 + 0.44 * rel[..., 1] / rad) * cell_h

    # ---- bake the body band ---------------------------------------------------------
    H = float(np.ptp(body_now[:, 1]))
    T = float(np.ptp(body_now[:, 0]))
    ns = spec['ns']
    body_len = max(zhi - zlo, 1e-9)
    # one scale is as long as it is tall: the count around the spine follows from that
    nt = max(8, int(round(np.pi * (H + T) / 2 / (body_len / ns))))
    bmask = comp == body_c
    out, cov = rasterize(UVbody[bmask], {
        'pos': V[F[bmask]].astype(np.float32), 'th': theta[F[bmask]][..., None].astype(np.float32)},
        body_w, body_h, wrap_v=True)
    pos, th = out['pos'], out['th'][..., 0]
    z = pos[..., 2]
    tnorm = th / (2 * np.pi) + 0.5                               # 0..1 around, 0.5 on the back
    s = (zhi - z) / body_len * ns                                # scale rows, 0 at the nose
    t = tnorm * nt
    # Scales are a staggered lattice shaded by the distance to the two nearest lattice
    # points: F2 - F1 is zero on the border between two scales, which is what makes
    # them read as overlapping plates instead of dots.
    j0 = np.floor(t)
    f1 = np.full(s.shape, 1e9, np.float32)
    f2 = np.full(s.shape, 1e9, np.float32)
    ci = np.zeros(s.shape, np.float32)
    cj = np.zeros(s.shape, np.float32)
    for dj in (-1.0, 0.0, 1.0):
        j = j0 + dj
        off = 0.5 * np.mod(j, 2.0)
        i0 = np.floor(s - off + 0.5)
        for di in (-1.0, 0.0, 1.0):
            ii = i0 + di
            d = np.hypot(s - (ii + off), t - j)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            ci = np.where(closer, ii + off, ci)
            cj = np.where(closer, j, cj)
            f1 = np.where(closer, d, f1)
    edge = 1.0 - smoothstep(0.0, 0.22, f2 - f1)                  # 1 on the border
    rear = smoothstep(-0.30, 0.45, s - ci)                       # the exposed rear rim
    cellrnd = hash3(ci, cj, 3.0)
    hl = np.exp(-(f1 * f1) * 7.0)
    headfade = smoothstep(0.06, 0.20, s / ns)                    # no scales on the head
    bellyfade = smoothstep(-0.75, -0.25, np.cos(th))
    k = spec['scale'] * headfade * bellyfade
    shade = 1 - k * (0.30 * edge + 0.12 * rear * edge) + k * 0.14 * (cellrnd - 0.5) + k * 0.10 * hl

    # countershading: back / flank / belly
    cs = np.cos(th)                                              # +1 back .. -1 belly
    back = np.array(spec['back'])
    flank = np.array(spec['flank'])
    belly = np.array(spec['belly'])
    w_back = smoothstep(0.15, 0.85, cs)
    w_belly = smoothstep(0.15, 0.85, -cs)
    col = flank[None, None, :] * (1 - w_back[..., None]) + back * w_back[..., None]
    col = col * (1 - w_belly[..., None]) + belly * w_belly[..., None]
    # mottling and the lateral line, both periodic around the spine
    p3 = np.stack([z * 9.0, np.cos(th) * 2.4, np.sin(th) * 2.4], axis=-1)
    col = col * (1 + spec['mottle'] * 2.0 * (fbm3(p3) - 0.5))[..., None]
    lat = np.exp(-((pos[..., 1] - (yc + 0.08 * H)) / (0.04 * H + 1e-6)) ** 2) * headfade
    col = col * (1 - 0.14 * lat)[..., None]
    # white blotches (the goldfish look)
    if spec['patch'] > 0:
        pm = fbm3(np.stack([z * 4.2 + 7.0, np.cos(th) * 1.9, np.sin(th) * 1.9], axis=-1))
        patch = smoothstep(0.62, 0.70, pm) * spec['patch'] * headfade
        col = col * (1 - patch[..., None]) + np.array(spec['patch_col']) * patch[..., None]
    # dark speckles (the trout look)
    if spec['spots'] > 0:
        sp = fbm3(np.stack([z * 26.0, np.cos(th) * 7.0, np.sin(th) * 7.0], axis=-1))
        spot = smoothstep(0.60, 0.68, sp) * spec['spots'] * smoothstep(-0.2, 0.5, cs)
        col = col * (1 - spot[..., None]) + np.array(spec['spot_col']) * spot[..., None]
    col = col * shade[..., None]
    body_rgba = np.dstack([np.clip(col, 0, 1), np.ones((body_h, body_w), np.float32)]).astype(np.float32)
    body_rgba = dilate(body_rgba, cov, passes=6)

    # ---- bake the fin cells ---------------------------------------------------------
    tex = np.zeros((size, size, 4), np.float32)
    tex[..., :3] = 0.5
    tex[..., 3] = 1.0
    tex[r0:r0 + body_h, :] = body_rgba
    tex[r0 + body_h:r0 + body_h + pad, :] = body_rgba[:pad]      # the seam's wrapped rows
    for k, c in enumerate(fin_c):
        fmask = np.where(comp == c)[0]
        o, cv = rasterize(fin_uv[fmask], {'par': fin_par[F[fmask]].astype(np.float32)}, cell_w, cell_h)
        r_, ph_ = o['par'][..., 0], o['par'][..., 1]
        rays = 0.5 + 0.5 * np.sin(ph_ * spec['rays'])
        rays2 = 0.5 + 0.5 * np.sin(ph_ * spec['rays'] * 2.7 + 1.3)
        rib = np.clip(0.72 * rays + 0.28 * rays2, 0, 1) * smoothstep(0.04, 0.30, r_)
        tip = smoothstep(0.0, 1.0, r_)
        fcol = np.array(spec['fin'])[None, None, :] * (1 - tip[..., None]) + np.array(spec['fin_tip']) * tip[..., None]
        fcol = fcol * (0.80 + 0.34 * rib)[..., None]
        a0, a1 = spec['fin_alpha']
        fa = (a0 + (a1 - a0) * tip) * (0.78 + 0.22 * rib) - 0.12 * smoothstep(0.82, 1.0, r_)
        cell = np.dstack([np.clip(fcol, 0, 1), np.clip(fa, 0.06, 1.0)]).astype(np.float32)
        cell = dilate(cell, cv, passes=8)
        x0, y0 = (k % COLS) * cell_w, (k // COLS) * cell_h
        tex[fin_top + y0:fin_top + y0 + cell_h, x0:x0 + cell_w] = cell
    # the eye cell
    emask = np.isin(comp, eye_c)
    if emask.any():
        # local coordinates inside the cell, -1..1 around the eye centre
        ccx, ccy = 0.5 * cell_w, 0.5 * cell_h
        gx = (np.arange(cell_w) + 0.5 - ccx) / (0.44 * cell_w)
        gy = (np.arange(cell_h) + 0.5 - ccy) / (0.44 * cell_h)
        ex, ey = np.meshgrid(gx, gy)
        er = np.sqrt(ex * ex + ey * ey)
        iris = np.array([0.80, 0.56, 0.16])
        ecol = np.where((er < 0.48)[..., None], np.array([0.02, 0.02, 0.03]),
                        np.where((er < 0.84)[..., None], iris, np.array([0.09, 0.06, 0.04])))
        ring = np.exp(-((er - 0.84) / 0.07) ** 2)
        ecol = ecol * (1 - 0.5 * ring[..., None]) + np.array([0.96, 0.82, 0.46]) * 0.30 * ring[..., None]
        spec_hi = np.exp(-(((ex - 0.30) ** 2 + (ey - 0.30) ** 2) / 0.020))
        ecol = np.clip(ecol + spec_hi[..., None] * 0.95, 0, 1)
        cell = np.dstack([ecol, np.ones((cell_h, cell_w), np.float32)]).astype(np.float32)
        x0, y0 = ecx * cell_w, ecy * cell_h
        tex[fin_top + y0:fin_top + y0 + cell_h, x0:x0 + cell_w] = cell
    img = Image.fromarray((np.clip(tex, 0, 1) * 255 + 0.5).astype(np.uint8), 'RGBA')

    # ---- final UVs, glTF style: v runs DOWN the image, so v = row / size -------------
    UVfinal = np.zeros((len(F), 3, 2))
    UVfinal[bmask, :, 0] = UVbody[bmask, :, 0] / size
    UVfinal[bmask, :, 1] = (r0 + UVbody[bmask, :, 1]) / size
    for k, c in enumerate(fin_c):
        fmask = comp == c
        cx, cy = k % COLS, k // COLS
        UVfinal[fmask, :, 0] = (cx * cell_w + fin_uv[fmask, :, 0]) / size
        UVfinal[fmask, :, 1] = (fin_top + cy * cell_h + fin_uv[fmask, :, 1]) / size
    if emask.any():
        UVfinal[emask, :, 0] = (ecx * cell_w + eye_uv[emask, :, 0]) / size
        UVfinal[emask, :, 1] = (fin_top + ecy * cell_h + eye_uv[emask, :, 1]) / size

    # ---- emit: one vertex per (position, uv) so the UV seams survive
    key = np.concatenate([F.reshape(-1, 1), np.round(UVfinal.reshape(-1, 2) * 16384).astype(np.int64)], axis=1)
    _, first, invv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    corner = first
    Pout = V[F.reshape(-1)[corner]]
    Nout = Ns[F.reshape(-1)[corner]]
    UVout = UVfinal.reshape(-1, 2)[corner]
    FINout = isfin[F.reshape(-1)[corner]]
    Iout = invv.reshape(-1).reshape(-1, 3)
    dst = os.path.join(ASSETS, name + '.glb')
    write_glb(dst, Pout, Nout, UVout, FINout, Iout, img)
    return dict(name=name, verts=len(Pout), tris=len(Iout), kb=os.path.getsize(dst) / 1024,
                eyes=len(eye_c), fins=len(fin_c), ns=ns, nt=nt, keep=False)


if __name__ == '__main__':
    args = sys.argv[1:]
    only, levels, size = None, 2, 1024
    i = 0
    while i < len(args):
        if args[i] == '--only':
            only = args[i + 1].split(',')
            i += 2
        elif args[i] == '--levels':
            levels = int(args[i + 1])
            i += 2
        elif args[i] == '--size':
            size = int(args[i + 1])
            i += 2
        else:
            i += 1
    for nm in (only or list(SPEC.keys())):
        r = rebuild(nm, levels, size)
        print('%-11s verts=%6d tris=%6d %7.0f KB  eyes=%d fins=%d  scales %dx%d%s'
              % (r['name'], r['verts'], r['tris'], r['kb'], r['eyes'], r['fins'], r['ns'], r['nt'],
                 '  (photo texture kept)' if r.get('keep') else ''))
