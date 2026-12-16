"""Build the koi for the tank, headless:  blender -b --python make_koi.py

Cage -> Subdivision Surface (level 1) -> per-vertex data -> assets/koi.glb,
assets/koi_detail.png, assets/koi_patch.png + Cycles previews.

Vertex data is NOT colour; the three.js shader reads it as raw data:
  COLOR_0.r = ambient occlusion (1 open, 0 occluded)
  COLOR_0.g = fin mask (1 on fins and barbels)
  COLOR_0.b = dorsoventral gradient (1 back .. 0 belly, -1 marks the eye)
  COLOR_0.a = fin edge fade (0 at the root .. 1 at the outer edge)
  TEXCOORD_0 = atlas uv

Textures (same atlas as the uv):
  koi_detail.png  R = height (scales, fin rays, gill rim), G = albedo modulation, B = eye iris
  koi_patch.png   R,G,B = three koi patch fields, periodic along the body so every fish can
                  sample its own slice (the shader shifts v per instance and thresholds it)
"""
import bpy, bmesh, math, os, struct, random
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = '/home/kaititech/ai/aquarium'
OUT_GLB = os.path.join(ROOT, 'assets', 'koi.glb')
OUT_DETAIL = os.path.join(ROOT, 'assets', 'koi_detail.png')
OUT_PATCH = os.path.join(ROOT, 'assets', 'koi_patch.png')
OUT_DIR = os.path.join(ROOT, 'blender')
os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
random.seed(7)

# ---- uv atlas (u right, v up) ----
PAD = 0.006
def rect(u0, v0, u1, v1):
    return (u0 + PAD, v0 + PAD, u1 - PAD, v1 - PAD)
R_BODY = rect(0.0, 0.0, 0.75, 1.0)        # u = around the body (seam on the belly), v = nose -> peduncle
R_CAUDAL = rect(0.75, 0.5, 1.0, 1.0)      # u = across the rays, v = root -> tip
R_DORSAL = rect(0.75, 0.25, 1.0, 0.5)
R_PECT = rect(0.75, 0.125, 0.875, 0.25)
R_PELV = rect(0.875, 0.125, 1.0, 0.25)
R_EYE = rect(0.75, 0.0, 0.875, 0.125)
R_BARB = rect(0.875, 0.0, 1.0, 0.125)

# ---- proportions: nose at y = -0.5, tail tip at y = +0.5, body ends at the caudal peduncle ----
LB = 0.76
HH = 0.092
HW = 0.060
Y0 = -0.5
H_PTS = [(0.00, 0.13), (0.04, 0.36), (0.10, 0.60), (0.18, 0.81), (0.28, 0.95), (0.38, 1.00), (0.50, 0.96),
         (0.62, 0.84), (0.74, 0.66), (0.86, 0.46), (0.95, 0.32), (1.00, 0.27)]
W_PTS = [(0.00, 0.15), (0.04, 0.40), (0.10, 0.66), (0.18, 0.86), (0.28, 0.98), (0.38, 1.00), (0.50, 0.93),
         (0.62, 0.80), (0.74, 0.62), (0.86, 0.42), (0.95, 0.28), (1.00, 0.20)]
def hermite(pts, s):
    n = len(pts)
    if s <= pts[0][0]: return pts[0][1]
    if s >= pts[-1][0]: return pts[-1][1]
    i = 0
    while not (pts[i][0] <= s <= pts[i + 1][0]): i += 1
    s0, v0 = pts[i]; s1, v1 = pts[i + 1]
    def slope(j):
        if j == 0: return (pts[1][1] - pts[0][1]) / (pts[1][0] - pts[0][0])
        if j == n - 1: return (pts[-1][1] - pts[-2][1]) / (pts[-1][0] - pts[-2][0])
        return (pts[j + 1][1] - pts[j - 1][1]) / (pts[j + 1][0] - pts[j - 1][0])
    m0, m1 = slope(i), slope(i + 1)
    h = s1 - s0; t = (s - s0) / h
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * v0 + (t ** 3 - 2 * t ** 2 + t) * h * m0 +
            (-2 * t ** 3 + 3 * t ** 2) * v1 + (t ** 3 - t ** 2) * h * m1)
def lerp(a, b, t): return a + (b - a) * t
def sstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)
def zc(s): return 0.010 * math.sin(math.pi * min(1.0, s * 1.1)) - 0.006 * (1.0 - s) ** 2
def hh(s): return HH * hermite(H_PTS, s)
def ww(s): return HW * hermite(W_PTS, s)
def top(s): return zc(s) + hh(s)
def bot(s): return zc(s) - 0.90 * hh(s)
def sy(y): return min(1.0, max(0.0, (y - Y0) / LB))

def body_point(s, th):
    sx, cz = math.sin(th), math.cos(th)
    gill = 1.0 + 0.050 * sstep(0.13, 0.20, s) * (1.0 - sstep(0.215, 0.250, s))      # gill cover swell
    flat = 1.0 - 0.10 * (1.0 - sstep(0.0, 0.26, s)) * max(0.0, cz) ** 2             # flatter head top
    x = ww(s) * sx * (1.0 - 0.14 * max(0.0, cz)) * gill
    z = zc(s) + hh(s) * cz * (1.0 if cz > 0 else 0.90) * flat
    return Vector((x, Y0 + s * LB, z))

bpy.ops.wm.read_factory_settings(use_empty=True)
bm = bmesh.new()
uv_layer = bm.loops.layers.uv.new('UVMap')
fin_layer = bm.verts.layers.float_color.new('findata')    # (fin, edge, eye, 1)
def mark(v, fin, edge, eye=0.0): v[fin_layer] = (fin, edge, eye, 1.0)
def face_uv(vs, uvs):
    f = bm.faces.new(vs)
    for l, uv in zip(f.loops, uvs):
        l[uv_layer].uv = uv
    return f
def grid(points, edge_fn, r):
    rows = len(points); cols = len(points[0])
    vs = [[bm.verts.new(p) for p in row] for row in points]
    for rr in range(rows):
        for cc in range(cols):
            mark(vs[rr][cc], 1.0, edge_fn(rr, cc))
    def uv(rr, cc):
        return (lerp(r[0], r[2], cc / (cols - 1)), lerp(r[1], r[3], rr / (rows - 1)))
    for rr in range(rows - 1):
        for cc in range(cols - 1):
            face_uv([vs[rr][cc], vs[rr][cc + 1], vs[rr + 1][cc + 1], vs[rr + 1][cc]],
                    [uv(rr, cc), uv(rr, cc + 1), uv(rr + 1, cc + 1), uv(rr + 1, cc)])
    return vs

# ---- body cage ----
NA, NS = 20, 24
rings = []; svals = []
for i in range(NS + 1):
    s = (i / NS) ** 1.15
    svals.append(s)
    ring = []
    for j in range(NA):
        v = bm.verts.new(body_point(s, 2 * math.pi * j / NA)); mark(v, 0.0, 0.0); ring.append(v)
    rings.append(ring)
nose = bm.verts.new((0, Y0 - 0.008, zc(0) - 0.006)); mark(nose, 0.0, 0.0)
tailc = bm.verts.new((0, Y0 + LB + 0.004, zc(1))); mark(tailc, 0.0, 0.0)
def body_uv(s, k):
    return (lerp(R_BODY[0], R_BODY[2], k / NA), lerp(R_BODY[1], R_BODY[3], s))
for i in range(NS):
    for j in range(NA):
        k = (j - NA // 2) % NA; j2 = (j + 1) % NA
        face_uv([rings[i][j], rings[i][j2], rings[i + 1][j2], rings[i + 1][j]],
                [body_uv(svals[i], k), body_uv(svals[i], k + 1), body_uv(svals[i + 1], k + 1), body_uv(svals[i + 1], k)])
for j in range(NA):
    k = (j - NA // 2) % NA; j2 = (j + 1) % NA
    face_uv([nose, rings[0][j2], rings[0][j]],
            [body_uv(0.0, k + 0.5), body_uv(svals[0], k + 1), body_uv(svals[0], k)])
    face_uv([tailc, rings[NS][j], rings[NS][j2]],
            [body_uv(1.0, k + 0.5), body_uv(svals[NS], k), body_uv(svals[NS], k + 1)])

# ---- caudal fin: forked, with ray ridges ----
ROWS, COLS = 10, 19
yr = Y0 + 0.965 * LB
pts = []
for r in range(ROWS):
    t = r / (ROWS - 1)
    row = []
    for c in range(COLS):
        u = -1.0 + 2.0 * c / (COLS - 1)
        ytip = 0.478 - 0.140 * (1.0 - abs(u) ** 1.9)
        ztip = 0.128 * u * (1.0 - 0.10 * (1.0 - u * u))
        y = lerp(yr, ytip, t ** 0.92)
        z = zc(1) + lerp(u * 0.020, ztip, t ** 0.72)
        ray = (0.0018 if c % 2 == 0 else -0.0018) * sstep(0.08, 0.45, t)
        x = 0.008 * math.sin(u * 2.5 + 0.4) * t * t + ray
        row.append(Vector((x, y, z)))
    pts.append(row)
grid(pts, lambda r, c: max(r / (ROWS - 1), abs(-1.0 + 2.0 * c / (COLS - 1)) ** 3 * 0.8), R_CAUDAL)

# ---- dorsal and anal fins: low sails along the back / belly ----
def sail(s0, s1, sign, hmax, ncol, sweep, nrow, corr, r):
    rows = []
    for rr in range(nrow):
        t = rr / (nrow - 1)
        row = []
        for c in range(ncol):
            u = c / (ncol - 1)
            s = lerp(s0, s1, u)
            shp = lerp(0.55, 1.0, sstep(0.0, 0.18, u)) * lerp(1.0, 0.40, sstep(0.25, 1.0, u))
            base = (top(s) if sign > 0 else bot(s)) - sign * 0.020
            hgt = hmax * shp * t
            x = corr * (1.0 if c % 2 == 0 else -1.0) * t
            row.append(Vector((x, Y0 + s * LB + sweep * t * shp, base + sign * hgt)))
        rows.append(row)
    grid(rows, lambda rr, c: rr / (nrow - 1), r)
sail(0.33, 0.72, 1.0, 0.062, 13, 0.030, 5, 0.0012, R_DORSAL)
sail(0.70, 0.79, -1.0, 0.052, 7, 0.035, 4, 0.0010, R_PELV)

# ---- paired fins: fan paddles that grow out of the flank ----
def paddle(sgn, base, d, c, length, halfw, rows, cols, corr, r):
    d = Vector(d).normalized()
    c = Vector(c); c = (c - d * c.dot(d)).normalized()
    n = d.cross(c)
    b = Vector(base) - Vector((sgn * 0.026, 0.010, -0.014))
    pts = []
    for rr in range(rows):
        t = rr / (rows - 1)
        hw = halfw * math.sin(math.pi * (0.10 + 0.82 * t)) ** 0.75
        row = []
        for cc in range(cols):
            u = -1.0 + 2.0 * cc / (cols - 1)
            row.append(b + d * (length * t) + c * (u * hw) + n * (corr * (1.0 if cc % 2 == 0 else -1.0) * t))
        pts.append(row)
    grid(pts, lambda rr, cc: max((rr / (rows - 1)) ** 1.5, abs(-1.0 + 2.0 * cc / (cols - 1)) * (0.3 + 0.7 * rr / (rows - 1))), r)
sB = 0.27
paddle(1, (0.050, Y0 + sB * LB, zc(sB) - 0.45 * hh(sB)), (0.60, 0.62, -0.50), (0.15, -0.55, -0.82), 0.140, 0.046, 7, 7, 0.0010, R_PECT)
paddle(-1, (-0.050, Y0 + sB * LB, zc(sB) - 0.45 * hh(sB)), (-0.60, 0.62, -0.50), (-0.15, -0.55, -0.82), 0.140, 0.046, 7, 7, 0.0010, R_PECT)
sP = 0.50
paddle(1, (0.020, Y0 + sP * LB, bot(sP) + 0.004), (0.30, 0.62, -0.72), (0.20, -0.60, -0.75), 0.078, 0.022, 5, 7, 0.0008, R_PELV)
paddle(-1, (-0.020, Y0 + sP * LB, bot(sP) + 0.004), (-0.30, 0.62, -0.72), (-0.20, -0.60, -0.75), 0.078, 0.022, 5, 7, 0.0008, R_PELV)

# ---- barbels: the whiskers that make a koi read as a koi ----
def barbel(base, d, length, r0, r1, nseg=4, sides=4):
    d = Vector(d).normalized()
    t = d.orthogonal().normalized(); b = d.cross(t)
    vs = []
    for k in range(nseg + 1):
        f = k / nseg
        rad = lerp(r0, r1, f)
        cen = Vector(base) + d * (length * f)
        ring = []
        for i in range(sides):
            ang = 2 * math.pi * i / sides
            v = bm.verts.new(cen + (t * math.cos(ang) + b * math.sin(ang)) * rad)
            mark(v, 1.0, f); ring.append(v)
        vs.append(ring)
    def uv(a, bb):
        return (lerp(R_BARB[0], R_BARB[2], a / sides), lerp(R_BARB[1], R_BARB[3], bb / nseg))
    for rr in range(nseg):
        for cc in range(sides):
            c2 = (cc + 1) % sides
            face_uv([vs[rr][cc], vs[rr][c2], vs[rr + 1][c2], vs[rr + 1][cc]],
                    [uv(cc, rr), uv(cc + 1, rr), uv(cc + 1, rr + 1), uv(cc, rr + 1)])
sM = 0.012
for sgn in (1, -1):
    barbel(Vector((sgn * ww(sM) * 0.55, Y0 + sM * LB, zc(sM) - 0.010)), (sgn * 0.35, -0.75, -0.55), 0.040, 0.0030, 0.0012)
    barbel(Vector((sgn * ww(sM) * 0.50, Y0 + sM * LB * 0.6, zc(0) + 0.004)), (sgn * 0.45, -0.80, -0.15), 0.022, 0.0022, 0.0010)

# ---- eyes ----
EYE_R = 0.0105
for sgn in (1, -1):
    sE = 0.085
    cen = Vector((sgn * ww(sE) * 0.80, Y0 + sE * LB, zc(sE) + 0.22 * hh(sE)))
    res = bmesh.ops.create_uvsphere(bm, u_segments=8, v_segments=6, radius=EYE_R)
    faces = set()
    for v in res['verts']:
        v.co += cen; mark(v, 0.0, 0.0, 1.0)
        for f in v.link_faces: faces.add(f)
    for f in faces:
        for l in f.loops:
            e = (l.vert.co - cen) / EYE_R
            l[uv_layer].uv = (lerp(R_EYE[0], R_EYE[2], 0.5 + 0.5 * e.y), lerp(R_EYE[1], R_EYE[3], 0.5 + 0.5 * e.z))

bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
me = bpy.data.meshes.new('koi')
bm.to_mesh(me); bm.free()
ob = bpy.data.objects.new('koi', me)
bpy.context.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob
ob.select_set(True)
mod = ob.modifiers.new('subsurf', 'SUBSURF')
mod.levels = 1; mod.render_levels = 1
bpy.ops.object.modifier_apply(modifier='subsurf')
for p in me.polygons: p.use_smooth = True
me.update()

# ---- per-vertex data on the subdivided mesh ----
nv = len(me.vertices)
fd = me.color_attributes['findata'].data
verts = [v.co.copy() for v in me.vertices]
norms = [v.normal.copy() for v in me.vertices]
bvh = BVHTree.FromPolygons(verts, [tuple(p.vertices) for p in me.polygons])
random.seed(11)
dirs = []
for _ in range(20):
    u1, u2 = random.random(), random.random()
    r = math.sqrt(u1); ph = 2 * math.pi * u2
    dirs.append(Vector((r * math.cos(ph), r * math.sin(ph), math.sqrt(max(0.0, 1.0 - u1)))))
def occlusion(o, n):
    t = n.orthogonal().normalized(); b = n.cross(t)
    acc = 0.0
    for d in dirs:
        wd = t * d.x + b * d.y + n * d.z
        hit = bvh.ray_cast(o, wd, 0.09)
        if hit[0] is not None: acc += 1.0 - hit[3] / 0.09
    return 1.0 - acc / len(dirs)

col = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
for i in range(nv):
    co, n = verts[i], norms[i]
    fin, edge, eye = fd[i].color[0], fd[i].color[1], fd[i].color[2]
    s = sy(co.y)
    dorsal = 0.5
    if eye > 0.5:
        ao, dorsal = 1.0, -1.0
    elif fin < 0.5:
        out = Vector((co.x, 0.0, co.z - zc(s)))
        if n.dot(out) < 0: n = -n
        hb, ht = 0.90 * hh(s), hh(s)
        dorsal = min(1.0, max(0.0, (co.z - zc(s) + hb) / (hb + ht)))
        ao = occlusion(co + n * 0.002, n) * (0.80 + 0.20 * sstep(-0.9, 0.2, n.z))
    else:
        ao = max(occlusion(co + n * 0.002, n), occlusion(co - n * 0.002, -n))
        ao = 0.45 + 0.55 * ao
    col.data[i].color = (max(0.0, min(1.0, ao)), min(1.0, max(0.0, fin)), dorsal, min(1.0, max(0.0, edge)))
me.color_attributes.remove(me.color_attributes['findata'])
me.color_attributes.active_color = me.color_attributes['Col']
me.color_attributes.render_color_index = me.color_attributes.find('Col')
me.update()

tri = sum(len(p.vertices) - 2 for p in me.polygons)
bb = [min(v[i] for v in verts) for i in range(3)] + [max(v[i] for v in verts) for i in range(3)]
print('KOI verts', nv, 'tris', tri, 'bbox', [round(x, 4) for x in bb])

# ---- export ----
props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
kw = dict(filepath=OUT_GLB, export_format='GLB', use_selection=True, export_apply=True, export_yup=True,
          export_normals=True, export_texcoords=True, export_tangents=False, export_materials='NONE',
          export_animations=False, export_skins=False, export_morph=False)
for k, v in (('export_vertex_color', 'ACTIVE'), ('export_all_vertex_colors', False),
             ('export_active_vertex_color_when_no_material', True), ('export_colors', True)):
    if k in props: kw[k] = v
bpy.ops.export_scene.gltf(**kw)
with open(OUT_GLB, 'rb') as f:
    raw = f.read()
jl = struct.unpack_from('<I', raw, 12)[0]
gj = json.loads(raw[20:20 + jl]) if False else __import__('json').loads(raw[20:20 + jl])
for p in gj['meshes'][0]['primitives']:
    print('KOI prim attrs', {k: (gj['accessors'][v]['type'], gj['accessors'][v]['componentType']) for k, v in p['attributes'].items()})
    print('KOI indices', gj['accessors'][p['indices']]['count'])

# ---- textures ----
W = H = 1024
det = np.zeros((H, W, 3), np.float32)
det[..., 0] = 0.5
det[..., 1] = 1.0
def local(r):
    x0, x1 = int(round(r[0] * W)), int(round(r[2] * W))
    y0, y1 = int(round(r[1] * H)), int(round(r[3] * H))
    a = (np.arange(x0, x1) + 0.5 - x0) / (x1 - x0)
    b = (np.arange(y0, y1) + 0.5 - y0) / (y1 - y0)
    A, B = np.meshgrid(a.astype(np.float32), b.astype(np.float32))
    return A, B, (slice(y0, y1), slice(x0, x1))

# body: overlapping scales (each scale covers the ones behind it), smooth head, gill rim, lateral line
A, B, sl = local(R_BODY)
NC, NR = 12, 26
X = A * NC; Y = B * NR
best_y = np.full(X.shape, 1e9, np.float32)
best_d = np.zeros(X.shape, np.float32)
xi = np.floor(X).astype(np.int64); yi = np.floor(Y).astype(np.int64)
for di in range(-2, 3):
    for dj in range(-3, 4):
        i = xi + di; j = yi + dj
        qx = i + 0.5; qy = j + 0.5 + 0.5 * (i % 2)
        dx = (X - qx) / 0.98; dy = (Y - qy) / 1.20
        d2 = dx * dx + dy * dy
        better = (d2 < 1.0) & (qy < best_y)
        best_y = np.where(better, qy, best_y)
        best_d = np.where(better, np.sqrt(d2), best_d)
d = np.clip(best_d, 0.0, 1.0)
h = 0.28 + 0.72 * d ** 1.6
rim = np.clip((d - 0.70) / 0.30, 0.0, 1.0)
alb = 1.0 - 0.42 * rim ** 1.6 + 0.06 * (1.0 - np.clip(d / 0.55, 0.0, 1.0))
edge_b = 0.205 + 0.040 * np.sin(np.pi * A)
sm = np.clip((B - edge_b) / 0.035, 0.0, 1.0)
sm = sm * sm * (3.0 - 2.0 * sm)
h = 0.5 + (h - 0.5) * sm
alb = 1.0 + (alb - 1.0) * sm
gd = (B - edge_b) / 0.010
alb = alb - 0.26 * np.exp(-gd * gd)
h = h + 0.20 * np.exp(-((B - edge_b + 0.012) / 0.010) ** 2)
for a0 in (0.25, 0.75):
    dots = ((np.cos(B * NR * 2.0 * np.pi) > 0.25) & (np.abs(A - a0) < 0.006) & (B > edge_b + 0.02)).astype(np.float32)
    alb = alb - 0.18 * dots
mouth = np.exp(-((B - 0.014) / 0.012) ** 2) * (np.minimum(A, 1.0 - A) < 0.10)
alb = alb - 0.55 * mouth
for a0 in (0.40, 0.60):
    nost = np.exp(-(((A - a0) / 0.012) ** 2 + ((B - 0.050) / 0.010) ** 2))
    alb = alb - 0.45 * nost
det[sl][..., 0] = np.clip(h, 0.0, 1.0)
det[sl][..., 1] = np.clip(alb, 0.0, 1.0)
det[sl][..., 2] = 0.0

# fins: rays + membrane
def fin_tex(r, nray, root_dark=0.22):
    A, B, sl = local(r)
    ray = 0.5 + 0.5 * np.cos(2.0 * np.pi * A * nray)
    ridge = ray ** 2.0
    h = 0.32 + 0.68 * ridge
    alb = 0.72 + 0.28 * ridge
    alb = alb * (1.0 - root_dark * np.clip(1.0 - B / 0.20, 0.0, 1.0) ** 2)
    alb = alb * (1.0 - 0.07 * (0.5 + 0.5 * np.cos(2.0 * np.pi * B * 24.0)) * ridge)
    det[sl][..., 0] = h
    det[sl][..., 1] = np.clip(alb, 0.0, 1.0)
    det[sl][..., 2] = 0.0
fin_tex(R_CAUDAL, 18)
fin_tex(R_DORSAL, 12)
fin_tex(R_PECT, 6)
fin_tex(R_PELV, 6)

# eye: pupil black, golden iris ring
A, B, sl = local(R_EYE)
rr = np.sqrt((A - 0.5) ** 2 + (B - 0.5) ** 2) * 2.0
iris = np.clip((rr - 0.40) / 0.10, 0.0, 1.0) * np.clip((0.92 - rr) / 0.10, 0.0, 1.0)
det[sl][..., 0] = 0.1 + 0.9 * np.clip(1.0 - rr, 0.0, 1.0) ** 0.5
det[sl][..., 1] = 1.0
det[sl][..., 2] = iris * (0.55 + 0.45 * np.clip((rr - 0.46) / 0.4, 0.0, 1.0))
A, B, sl = local(R_BARB)
det[sl][..., 0] = 0.5
det[sl][..., 1] = 0.92
det[sl][..., 2] = 0.0

# patch fields: periodic value noise, so a per-instance v shift gives every fish its own pattern
PW = PH = 512
def pnoise(fx, fy, seed):
    rng = np.random.default_rng(seed)
    g = rng.random((fy, fx)).astype(np.float32)
    x = (np.arange(PW) + 0.5) / PW * fx
    y = (np.arange(PH) + 0.5) / PH * fy
    xi = np.floor(x).astype(np.int64); yi = np.floor(y).astype(np.int64)
    xf = (x - xi).astype(np.float32); yf = (y - yi).astype(np.float32)
    sx = xf * xf * (3 - 2 * xf); sy = yf * yf * (3 - 2 * yf)
    x0 = xi % fx; x1 = (xi + 1) % fx; y0 = yi % fy; y1 = (yi + 1) % fy
    a = g[np.ix_(y0, x0)]; b = g[np.ix_(y0, x1)]; c = g[np.ix_(y1, x0)]; d = g[np.ix_(y1, x1)]
    top = a + (b - a) * sx[None, :]
    bot = c + (d - c) * sx[None, :]
    return top + (bot - top) * sy[:, None]
pat = np.zeros((PH, PW, 3), np.float32)
for ch, seed in enumerate((3, 17, 29)):
    n = 0.58 * pnoise(4, 4, seed) + 0.28 * pnoise(8, 8, seed + 1) + 0.14 * pnoise(16, 16, seed + 2)
    n = (n - n.mean()) / (n.std() + 1e-6) * 0.20 + 0.5
    pat[..., ch] = np.clip(n, 0.0, 1.0)
pat[:, int(round(0.75 * PW)):] = 0.0

def save_png(arr, path):
    import zlib
    a = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    rows = a[::-1]                      # png rows run top-down, our row 0 is v = 0
    raw = b''.join(bytes([0]) + row.tobytes() for row in rows)
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    png = (bytes([137, 80, 78, 71, 13, 10, 26, 10]) +
           chunk(b'IHDR', struct.pack('>IIBBBBB', a.shape[1], a.shape[0], 8, 2, 0, 0, 0)) +
           chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))
    with open(path, 'wb') as f:
        f.write(png)
    print('KOI tex', path, os.path.getsize(path))
save_png(det, OUT_DETAIL)
save_png(pat, OUT_PATCH)

# ---- previews (Cycles, CPU) ----
det_img = bpy.data.images.load(OUT_DETAIL); det_img.colorspace_settings.name = 'Non-Color'
pat_img = bpy.data.images.load(OUT_PATCH); pat_img.colorspace_settings.name = 'Non-Color'
mat = bpy.data.materials.new('koi_preview'); mat.use_nodes = True
nt = mat.node_tree; nodes = nt.nodes; links = nt.links
bsdf = nodes['Principled BSDF']
uvn = nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'UVMap'
tdet = nodes.new('ShaderNodeTexImage'); tdet.image = det_img
links.new(uvn.outputs['UV'], tdet.inputs['Vector'])
mp = nodes.new('ShaderNodeMapping'); mp.inputs['Location'].default_value = (0.0, 0.37, 0.0)
links.new(uvn.outputs['UV'], mp.inputs['Vector'])
tpat = nodes.new('ShaderNodeTexImage'); tpat.image = pat_img
links.new(mp.outputs['Vector'], tpat.inputs['Vector'])
sd = nodes.new('ShaderNodeSeparateColor'); links.new(tdet.outputs['Color'], sd.inputs['Color'])
sp = nodes.new('ShaderNodeSeparateColor'); links.new(tpat.outputs['Color'], sp.inputs['Color'])
mr = nodes.new('ShaderNodeMapRange'); mr.interpolation_type = 'SMOOTHSTEP'
mr.inputs['From Min'].default_value = 0.47; mr.inputs['From Max'].default_value = 0.53
links.new(sp.outputs['Red'], mr.inputs['Value'])
mix = nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'
mix.inputs[6].default_value = (1.0, 0.30, 0.03, 1); mix.inputs[7].default_value = (1.0, 0.80, 0.58, 1)
links.new(mr.outputs['Result'], mix.inputs[0])
mul = nodes.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'; mul.inputs[0].default_value = 1.0
links.new(mix.outputs[2], mul.inputs[6]); links.new(sd.outputs['Green'], mul.inputs[7])
attr = nodes.new('ShaderNodeAttribute'); attr.attribute_name = 'Col'; attr.attribute_type = 'GEOMETRY'
sc = nodes.new('ShaderNodeSeparateColor'); links.new(attr.outputs['Color'], sc.inputs['Color'])
lt = nodes.new('ShaderNodeMath'); lt.operation = 'LESS_THAN'; lt.inputs[1].default_value = -0.5
links.new(sc.outputs['Blue'], lt.inputs[0])
eyecol = nodes.new('ShaderNodeMix'); eyecol.data_type = 'RGBA'
eyecol.inputs[6].default_value = (0.01, 0.01, 0.012, 1); eyecol.inputs[7].default_value = (1.0, 0.72, 0.22, 1)
links.new(sd.outputs['Blue'], eyecol.inputs[0])
eyemix = nodes.new('ShaderNodeMix'); eyemix.data_type = 'RGBA'
links.new(lt.outputs[0], eyemix.inputs[0]); links.new(mul.outputs[2], eyemix.inputs[6]); links.new(eyecol.outputs[2], eyemix.inputs[7])
mul2 = nodes.new('ShaderNodeMix'); mul2.data_type = 'RGBA'; mul2.blend_type = 'MULTIPLY'; mul2.inputs[0].default_value = 1.0
links.new(eyemix.outputs[2], mul2.inputs[6]); links.new(sc.outputs['Red'], mul2.inputs[7])
links.new(mul2.outputs[2], bsdf.inputs['Base Color'])
bump = nodes.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = 0.55; bump.inputs['Distance'].default_value = 0.012
links.new(sd.outputs['Red'], bump.inputs['Height']); links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
bsdf.inputs['Roughness'].default_value = 0.38
me.materials.append(mat)

world = bpy.data.worlds.new('w'); world.use_nodes = True; bpy.context.scene.world = world
bg = world.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.03, 0.035, 0.04, 1)
def aim(o, target=(0, 0, 0)):
    o.rotation_euler = (Vector(target) - o.location).to_track_quat('-Z', 'Y').to_euler()
def light(name, kind, loc, energy, size=1.0):
    ld = bpy.data.lights.new(name, kind); ld.energy = energy
    if kind == 'AREA': ld.size = size
    o = bpy.data.objects.new(name, ld); o.location = loc; aim(o); bpy.context.collection.objects.link(o)
light('key', 'SUN', (-1.2, -0.5, 1.6), 3.2)
light('fill', 'AREA', (-1.5, 0.8, -0.6), 40.0, 2.0)
light('rim', 'AREA', (1.2, 0.9, 0.8), 30.0, 1.5)

sc = bpy.context.scene
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 64; sc.cycles.use_denoising = False
sc.render.threads_mode = 'FIXED'; sc.render.threads = 24
sc.render.resolution_x = 960; sc.render.resolution_y = 540; sc.render.resolution_percentage = 100
cam = bpy.data.cameras.new('cam'); cam.type = 'ORTHO'; cam.ortho_scale = 1.25
if os.environ.get('KOI_DEBUG'):
    shots = {'fin': (-0.75, -0.05, -0.30)}
    cam.ortho_scale = 0.42
camo = bpy.data.objects.new('cam', cam); bpy.context.collection.objects.link(camo); sc.camera = camo
if not os.environ.get('KOI_DEBUG'):
    shots = {'side': (-2.0, 0.0, 0.0), '34': (-1.3, -1.1, 0.55), 'top': (0.0, 0.0, 2.0)}
for name, loc in shots.items():
    camo.location = loc; aim(camo)
    if name == 'top': camo.rotation_euler = (0.0, 0.0, math.pi / 2)
    sc.render.filepath = os.path.join(OUT_DIR, 'preview_%s.png' % name)
    bpy.ops.render.render(write_still=True)
    print('KOI preview', sc.render.filepath)
print('KOI DONE', OUT_GLB, os.path.getsize(OUT_GLB))
