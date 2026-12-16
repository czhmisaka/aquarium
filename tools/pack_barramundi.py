#!/usr/bin/env python3
"""Repack Khronos' BarramundiFish.glb (CC0) into a small asset: 1024^2 textures, fins alpha-masked, double sided.
usage: python3 tools_pack_barramundi.py /path/to/BarramundiFish.glb assets/barramundi.glb"""
import array, io, json, struct, sys
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
f = open(src, 'rb'); f.read(12)
clen, _ = struct.unpack('<II', f.read(8)); j = json.loads(f.read(clen))
blen, _ = struct.unpack('<II', f.read(8)); b = f.read(blen)

img_views = {im['bufferView'] for im in j['images']}
keep = bytearray()
remap = {}
for i, bv in enumerate(j['bufferViews']):
    if i in img_views:
        continue
    while len(keep) % 4:
        keep.append(0)
    remap[i] = len(keep)
    off = bv.get('byteOffset', 0)
    keep += b[off:off + bv['byteLength']]

for i, bv in enumerate(j['bufferViews']):
    if i in remap:
        bv['byteOffset'] = remap[i]

new_images = []
for k, im in enumerate(j['images']):
    bv = j['bufferViews'][im['bufferView']]
    off = bv.get('byteOffset', 0)
    img = Image.open(io.BytesIO(b[off:off + bv['byteLength']]))
    if k == 0:
        img = img.resize((SIZE, SIZE), Image.LANCZOS)          # base colour keeps its alpha: the fins are cut out of it
        out, mime = io.BytesIO(), 'image/png'
        img.save(out, 'PNG', optimize=True)
    elif k == 1:
        img = img.convert('RGB').resize((SIZE, SIZE), Image.LANCZOS)   # occlusion / roughness / metallic
        out, mime = io.BytesIO(), 'image/jpeg'
        img.save(out, 'JPEG', quality=90, subsampling=0)
    else:
        img = img.convert('RGB').resize((SIZE, SIZE), Image.LANCZOS)   # tangent-space normal map
        out, mime = io.BytesIO(), 'image/png'
        img.save(out, 'PNG', optimize=True)
    data = out.getvalue()
    while len(keep) % 4:
        keep.append(0)
    j['bufferViews'].append({'buffer': 0, 'byteOffset': len(keep), 'byteLength': len(data)})
    keep += data
    new_images.append({'bufferView': len(j['bufferViews']) - 1, 'mimeType': mime, 'name': ['baseColor', 'orm', 'normal'][k]})
    print(k, mime, len(data))
j['images'] = new_images
while len(keep) % 4:
    keep.append(0)
j['buffers'] = [{'byteLength': len(keep)}]
for m in j['materials']:
    m['alphaMode'] = 'MASK'
    m['alphaCutoff'] = 0.5
    m['doubleSided'] = True
j['asset']['copyright'] = 'Barramundi Fish (c) 2017 Microsoft, CC0 1.0 - Khronos glTF-Sample-Assets'
js = json.dumps(j, separators=(',', ':')).encode()
while len(js) % 4:
    js += b' '
total = 12 + 8 + len(js) + 8 + len(keep)
with open(dst, 'wb') as o:
    o.write(struct.pack('<4sII', b'glTF', 2, total))
    o.write(struct.pack('<II', len(js), 0x4E4F534A)); o.write(js)
    o.write(struct.pack('<II', len(keep), 0x004E4942)); o.write(bytes(keep))
print('wrote', dst, total)
