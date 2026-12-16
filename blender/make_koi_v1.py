"""Build the koi for the tank, headless:  blender -b --python make_koi.py

Cage -> Subdivision Surface (level 1) -> per-vertex data -> assets/koi.glb + Cycles previews.
Vertex data is NOT colour; the three.js shader reads it as raw data:
  COLOR_0.r = ambient occlusion (1 open, 0 occluded; 0 on the eyes)
  COLOR_0.g = fin mask (1 on fins)
  COLOR_0.b = dorsoventral gradient (1 back .. 0 belly)
  COLOR_0.a = fin edge fade (0 at the root .. 1 at the outer edge)
  TEXCOORD_0.x = koi patch mask (0 base colour, 1 patch colour)
"""
import bpy, bmesh, math, os, json, struct, random
from mathutils import Vector, noise
from mathutils.bvhtree import BVHTree

ROOT = '/home/kaititech/ai/aquarium'
OUT_GLB = os.path.join(ROOT, 'assets', 'koi.glb')
OUT_DIR = os.path.join(ROOT, 'blender')
os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
random.seed(7)

# ---- proportions: nose at y = -0.5, tail tip at y = +0.5, body ends at the caudal peduncle ----
LB = 0.76
HH = 0.090
HW = 0.058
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

bpy.ops.wm.read_factory_settings(use_empty=True)
bm = bmesh.new()
fin_layer = bm.verts.layers.float_color.new('findata')    # (fin, edge, eye, 1)
def mark(v, fin, edge, eye=0.0): v[fin_layer] = (fin, edge, eye, 1.0)

def grid(points, edge_fn):
    vs = []
    for r, row in enumerate(points):
        vr = []
        for c, p in enumerate(row):
            v = bm.verts.new(p)
            mark(v, 1.0, edge_fn(r, c))
            vr.append(v)
        vs.append(vr)
    for r in range(len(vs) - 1):
        for c in range(len(vs[0]) - 1):
            bm.faces.new((vs[r][c], vs[r][c + 1], vs[r + 1][c + 1], vs[r + 1][c]))
    return vs

# ---- body cage ----
NA, NS = 12, 14
rings = []
for i in range(NS + 1):
    s = (i / NS) ** 1.2
    ring = []
    for j in range(NA):
        th = 2 * math.pi * j / NA
        sx, cz = math.sin(th), math.cos(th)
        x = ww(s) * sx * (1.0 - 0.14 * max(0.0, cz))
        z = zc(s) + hh(s) * cz * (1.0 if cz > 0 else 0.90)
        v = bm.verts.new((x, Y0 + s * LB, z)); mark(v, 0.0, 0.0); ring.append(v)
    rings.append(ring)
nose = bm.verts.new((0, Y0 - 0.006, zc(0))); mark(nose, 0.0, 0.0)
tailc = bm.verts.new((0, Y0 + LB + 0.004, zc(1))); mark(tailc, 0.0, 0.0)
for i in range(NS):
    for j in range(NA):
        bm.faces.new((rings[i][j], rings[i][(j + 1) % NA], rings[i + 1][(j + 1) % NA], rings[i + 1][j]))
for j in range(NA):
    bm.faces.new((nose, rings[0][(j + 1) % NA], rings[0][j]))
    bm.faces.new((tailc, rings[NS][j], rings[NS][(j + 1) % NA]))

# ---- caudal fin: forked, flowing ----
ROWS, COLS = 6, 7
yr = Y0 + 0.97 * LB
pts = []
for r in range(ROWS):
    t = r / (ROWS - 1)
    row = []
    for c in range(COLS):
        u = -1.0 + 2.0 * c / (COLS - 1)
        ytip = 0.475 - 0.130 * (1.0 - abs(u) ** 1.9)
        ztip = 0.118 * u * (1.0 - 0.10 * (1.0 - u * u))
        y = lerp(yr, ytip, t ** 0.92)
        z = zc(1) + lerp(u * 0.022, ztip, t ** 0.72)
        x = 0.008 * math.sin(u * 2.5 + 0.4) * t * t
        row.append(Vector((x, y, z)))
    pts.append(row)
grid(pts, lambda r, c: max(r / (ROWS - 1), abs(-1.0 + 2.0 * c / (COLS - 1)) ** 3 * 0.8))

# ---- dorsal and anal fins: low sails along the back / belly ----
def sail(s0, s1, sign, hmax, ncol, sweep):
    rows = []
    for r in range(3):
        row = []
        for c in range(ncol):
            t = c / (ncol - 1)
            s = lerp(s0, s1, t)
            shp = lerp(0.72, 1.0, sstep(0.0, 0.25, t)) * lerp(1.0, 0.30, sstep(0.30, 1.0, t))
            base = (top(s) if sign > 0 else bot(s)) - sign * 0.020
            hgt = hmax * shp * (r / 2.0)
            row.append(Vector((0.0, Y0 + s * LB + sweep * (r / 2.0) * shp, base + sign * hgt)))
        rows.append(row)
    grid(rows, lambda r, c: r / 2.0)
sail(0.34, 0.72, 1.0, 0.058, 8, 0.030)
sail(0.70, 0.79, -1.0, 0.050, 4, 0.035)

# ---- paired fins: paddles that grow out of the flank ----
def paddle(sgn, base, d, c, length, halfw, rows=5):
    d = Vector(d).normalized()
    c = Vector(c); c = (c - d * c.dot(d)).normalized()
    b = Vector(base) - Vector((sgn * 0.026, 0.010, -0.014))
    pts = []
    for r in range(rows):
        t = r / (rows - 1)
        hw = halfw * math.sin(math.pi * (0.08 + 0.84 * t)) ** 0.8
        pts.append([b + d * (length * t) + c * (u * hw) for u in (-1.0, 0.0, 1.0)])
    grid(pts, lambda r, c2: max((r / (rows - 1)) ** 1.5, abs(-1.0 + c2) * (0.3 + 0.7 * r / (rows - 1))))
sB = 0.27
paddle(1, (0.050, Y0 + sB * LB, zc(sB) - 0.45 * hh(sB)), (0.60, 0.62, -0.50), (0.15, -0.55, -0.82), 0.135, 0.042)
paddle(-1, (-0.050, Y0 + sB * LB, zc(sB) - 0.45 * hh(sB)), (-0.60, 0.62, -0.50), (-0.15, -0.55, -0.82), 0.135, 0.042)
sP = 0.50
paddle(1, (0.020, Y0 + sP * LB, bot(sP) + 0.004), (0.30, 0.62, -0.72), (0.20, -0.60, -0.75), 0.075, 0.021, 4)
paddle(-1, (-0.020, Y0 + sP * LB, bot(sP) + 0.004), (-0.30, 0.62, -0.72), (-0.20, -0.60, -0.75), 0.075, 0.021, 4)

# ---- eyes: small dark beads ----
for sgn in (1, -1):
    sE = 0.085
    res = bmesh.ops.create_uvsphere(bm, u_segments=6, v_segments=4, radius=0.0085)
    for v in res['verts']:
        v.co += Vector((sgn * ww(sE) * 0.80, Y0 + sE * LB, zc(sE) + 0.22 * hh(sE)))
        mark(v, 0.0, 0.0, 1.0)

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
pat = [0.0] * nv
for i in range(nv):
    co, n = verts[i], norms[i]
    fin, edge, eye = fd[i].color[0], fd[i].color[1], fd[i].color[2]
    s = sy(co.y)
    dorsal = 0.5
    if fin < 0.5 and eye < 0.5:
        out = Vector((co.x, 0.0, co.z - zc(s)))
        if n.dot(out) < 0: n = -n
        hb, ht = 0.90 * hh(s), hh(s)
        dorsal = min(1.0, max(0.0, (co.z - zc(s) + hb) / (hb + ht)))
        ao = occlusion(co + n * 0.002, n) * (0.80 + 0.20 * sstep(-0.9, 0.2, n.z))
        p = noise.noise(Vector((co.x * 3.6 + 3.1, co.y * 2.0 + 1.7, co.z * 3.6 + 9.2)))
        p += 0.45 * noise.noise(Vector((co.x * 8.0, co.y * 4.5 + 7.0, co.z * 8.0)))
        head = 1.0 - sstep(0.02, 0.30, s)
        pat[i] = sstep(0.02, 0.10, p + 0.45 * (dorsal - 0.50) + 0.85 * head)
    elif fin >= 0.5:
        ao = max(occlusion(co + n * 0.002, n), occlusion(co - n * 0.002, -n))
        ao = 0.45 + 0.55 * ao
    else:
        ao = 0.0
    col.data[i].color = (max(0.0, min(1.0, ao)), min(1.0, max(0.0, fin)), dorsal, min(1.0, max(0.0, edge)))
me.color_attributes.remove(me.color_attributes['findata'])
me.color_attributes.active_color = me.color_attributes['Col']
me.color_attributes.render_color_index = me.color_attributes.find('Col')
uvl = me.uv_layers.new(name='UVMap')
for li, loop in enumerate(me.loops):
    uvl.data[li].uv = (pat[loop.vertex_index], 0.0)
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
gj = json.loads(raw[20:20 + jl])
for p in gj['meshes'][0]['primitives']:
    print('KOI prim attrs', {k: (gj['accessors'][v]['type'], gj['accessors'][v]['componentType'], gj['accessors'][v].get('normalized')) for k, v in p['attributes'].items()})
    print('KOI indices', gj['accessors'][p['indices']]['count'])

# ---- previews (Cycles, CPU) ----
mat = bpy.data.materials.new('koi_preview'); mat.use_nodes = True
nt = mat.node_tree; nodes = nt.nodes; links = nt.links
bsdf = nodes['Principled BSDF']
attr = nodes.new('ShaderNodeAttribute'); attr.attribute_name = 'Col'; attr.attribute_type = 'GEOMETRY'
sep = nodes.new('ShaderNodeSeparateColor'); links.new(attr.outputs['Color'], sep.inputs['Color'])
uvn = nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'UVMap'
sepx = nodes.new('ShaderNodeSeparateXYZ'); links.new(uvn.outputs['UV'], sepx.inputs['Vector'])
mix = nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'
mix.inputs[6].default_value = (1.0, 0.33, 0.04, 1); mix.inputs[7].default_value = (1.0, 0.86, 0.70, 1)
links.new(sepx.outputs['X'], mix.inputs[0])
mul = nodes.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'; mul.inputs[0].default_value = 1.0
links.new(mix.outputs[2], mul.inputs[6]); links.new(sep.outputs['Red'], mul.inputs[7])
links.new(mul.outputs[2], bsdf.inputs['Base Color'])
bsdf.inputs['Roughness'].default_value = 0.45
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
