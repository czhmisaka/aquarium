// ---- WebGPU renderer: rasterised G-buffer, then real ray tracing against a BVH in a compute shader ----
import * as THREE from 'three';
import { bakeDrawable, buildSoups, VERT_FLOATS, INST_FLOATS } from './scene.js';
import { HEADER, LIGHTING, FULLSCREEN, GBUF, TRACE, VOLUME, BLUR, COMPOSITE, POINTS, BLOOM, FINAL } from './wgsl.js';
import { FLOW_N } from '../config.js';

var U = GPUBufferUsage, T = GPUTextureUsage, S = GPUShaderStage;

// RGBA8 mip chain by box filter
function mipChain(data, w, h) {
  var levels = [{ data: data, w: w, h: h }];
  while (w > 1 || h > 1) {
    var nw = Math.max(1, w >> 1), nh = Math.max(1, h >> 1), src = levels[levels.length - 1], out = new Uint8Array(nw * nh * 4);
    for (var y = 0; y < nh; y++) for (var x = 0; x < nw; x++) {
      var x0 = Math.min(w - 1, x * 2), x1 = Math.min(w - 1, x * 2 + 1), y0 = Math.min(h - 1, y * 2), y1 = Math.min(h - 1, y * 2 + 1);
      for (var c = 0; c < 4; c++) {
        out[(y * nw + x) * 4 + c] = (src.data[(y0 * w + x0) * 4 + c] + src.data[(y0 * w + x1) * 4 + c] + src.data[(y1 * w + x0) * 4 + c] + src.data[(y1 * w + x1) * 4 + c] + 2) >> 2;
      }
    }
    levels.push({ data: out, w: nw, h: nh }); w = nw; h = nh;
  }
  return levels;
}
function texFromPixels(device, data, w, h, format) {
  var levels = mipChain(data, w, h);
  var tex = device.createTexture({ size: [w, h, 1], format: format, mipLevelCount: levels.length, usage: T.TEXTURE_BINDING | T.COPY_DST });
  for (var i = 0; i < levels.length; i++) {
    device.queue.writeTexture({ texture: tex, mipLevel: i }, levels[i].data, { bytesPerRow: levels[i].w * 4, rowsPerImage: levels[i].h }, [levels[i].w, levels[i].h, 1]);
  }
  return tex;
}
function texFromImage(device, img, format) {
  var w = img.width, h = img.height, levels = 1 + Math.floor(Math.log2(Math.max(w, h)));
  var tex = device.createTexture({ size: [w, h, 1], format: format, mipLevelCount: levels, usage: T.TEXTURE_BINDING | T.COPY_DST | T.RENDER_ATTACHMENT });
  var cw = w, ch = h;
  for (var i = 0; i < levels; i++) {
    var c = document.createElement('canvas'); c.width = cw; c.height = ch;
    var g = c.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(img, 0, 0, cw, ch);
    device.queue.copyExternalImageToTexture({ source: c }, { texture: tex, mipLevel: i }, [cw, ch]);
    cw = Math.max(1, cw >> 1); ch = Math.max(1, ch >> 1);
  }
  return tex;
}
function solidTex(device, r, g, b, a) { return texFromPixels(device, new Uint8Array([r, g, b, a]), 1, 1, 'rgba8unorm'); }

export async function createRTRenderer(opts) {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  var adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no WebGPU adapter');
  var problemsSeeded = [];
  // Chrome's SwiftShader backend sometimes hands out a device that dies straight away ("A valid external Instance
  // reference no longer exists") — keep asking until one sticks. The dead ones are dropped without ever being handed
  // to the canvas, so nothing else notices.
  var device = null;
  for (var attempt = 0; attempt < 8 && !device; attempt++) {
    if (attempt) { adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); if (!adapter) throw new Error('no WebGPU adapter'); }
    var dtry = await adapter.requestDevice();
    var earlyLost = await Promise.race([
      dtry.lost.then(function (info) { return info.reason + ': ' + (info.message || ''); }),
      new Promise(function (res) { setTimeout(function () { res(null); }, 1500); })
    ]);
    var probeRes = 'skip';
    if (true) {   // health check: is this candidate's queue alive at all?
      try {
        var pb1 = dtry.createBuffer({ size: 16, usage: U.COPY_DST | U.COPY_SRC });
        dtry.queue.writeBuffer(pb1, 0, new Float32Array([7,8,9,10]));
        var pb2 = dtry.createBuffer({ size: 16, usage: U.MAP_READ | U.COPY_DST });
        var pe = dtry.createCommandEncoder(); pe.copyBufferToBuffer(pb1, 0, pb2, 0, 16); dtry.queue.submit([pe.finish()]);
        probeRes = await Promise.race([pb2.mapAsync(GPUMapMode.READ).then(function () { return 'ok'; }), new Promise(function (r) { setTimeout(function () { r('timeout'); }, 8000); })]);
      } catch (e) { probeRes = 'err: ' + String(e).slice(0, 80); }
    }
    if (probeRes === 'ok') {   // second probe on the same device, right away
      try {
        var pb3 = dtry.createBuffer({ size: 16, usage: U.COPY_DST | U.COPY_SRC });
        dtry.queue.writeBuffer(pb3, 0, new Float32Array([1,2,3,4]));
        var pb4 = dtry.createBuffer({ size: 16, usage: U.MAP_READ | U.COPY_DST });
        var pe2 = dtry.createCommandEncoder(); pe2.copyBufferToBuffer(pb3, 0, pb4, 0, 16); dtry.queue.submit([pe2.finish()]);
        probeRes += ' then2=' + await Promise.race([pb4.mapAsync(GPUMapMode.READ).then(function () { return 'ok'; }), new Promise(function (r) { setTimeout(function () { r('timeout'); }, 8000); })]);
      } catch (e) { probeRes += ' err: ' + String(e).slice(0, 60); }
    }
    problemsSeeded.push('attempt ' + attempt + ' earlyLost=' + (earlyLost || 'no') + ' probe=' + probeRes);
    if (earlyLost) { try { dtry.destroy(); } catch (e) {} }
    else device = dtry;
  }
  if (!device) throw new Error('every WebGPU device died on creation');
  var canvas = opts.canvas, camera = opts.camera, L = opts.lights;
  // offscreen: grade the final image into a texture instead of the canvas. A headless browser kills the device on the
  // first canvas present, so this is the only way to see what the ray tracer actually produces there.
  var offscreen = !!opts.offscreen, presentTex = null;
  var format = navigator.gpu.getPreferredCanvasFormat();
  var context = null;
  if (!offscreen) {
    context = canvas.getContext('webgpu');
    if (!context) throw new Error('no WebGPU canvas context');
    context.configure({ device: device, format: format, alphaMode: 'opaque' });
  }
  var gpuInfo = adapter.info || {};
  var problems = problemsSeeded;

  device.addEventListener('uncapturederror', function (e) { if (problems.length < 20) problems.push(e.error ? e.error.message : String(e)); });

  // ---- the scene, baked ----
  // the world matrices have to be current BEFORE baking: makeFloor puts the sand at
  // mesh.position.y = -H_FLOOR and makeWater rotates + offsets the surface, so a stale
  // matrixWorld bakes the floor at y=0 (the pool disappears) and the water plane upright.
  opts.scene.updateMatrixWorld(true);
  var pts = [], objs = [];
  opts.scene.traverse(function (o) {
    if (!o.userData || !o.userData.rt || !o.geometry) return;
    if (o.visible === false) return;   // the placeholder school stands down once the real species are in
    if (o.isPoints) pts.push(o); else if (o.isMesh) objs.push(o);
  });
  var drawables = objs.map(bakeDrawable);
  var t0 = performance.now();
  var soups = buildSoups(drawables);
  var buildMs = performance.now() - t0;
  var triTotal = 0;
  for (var d = 0; d < drawables.length; d++) {
    var dr = drawables[d];
    dr.vbuf = device.createBuffer({ size: dr.verts.byteLength, usage: U.VERTEX | U.COPY_DST, mappedAtCreation: true });
    new Float32Array(dr.vbuf.getMappedRange()).set(dr.verts); dr.vbuf.unmap();
    // SwiftShader (headless software WebGPU) appears to lose mappedAtCreation vertex content; re-write it through the queue.
    device.queue.writeBuffer(dr.vbuf, 0, dr.verts);
    dr.ibuf = device.createBuffer({ size: Math.max(4, dr.index.byteLength), usage: U.INDEX, mappedAtCreation: true });
    new Uint32Array(dr.ibuf.getMappedRange()).set(dr.index); dr.ibuf.unmap();
    dr.instBuf = device.createBuffer({ size: Math.max(92, dr.inst.byteLength), usage: U.VERTEX | U.COPY_DST | U.COPY_SRC, mappedAtCreation: true });
    new Float32Array(dr.instBuf.getMappedRange()).set(dr.inst); dr.instBuf.unmap();
    var isRefFish = dr.kind === 'refish' || dr.kind === 'reffin';
    dr.dyn = dr.kind === 'fish' || dr.kind === 'pellet' || isRefFish;
    if (dr.dyn) dr.instData = new Float32Array(dr.inst.length);
    dr.species = -1;
    for (var s = 0; s < soups.species.length; s++) if (soups.species[s].obj === dr.obj) dr.species = s;
    // a fish mesh draws only its own species' instances, at remapped slots
    dr.live = dr.instCount;
    if (dr.kind === 'fish' || isRefFish) {
      // a species mesh carries its own copies reordered by slot; the live values are the school-wide ones, by fish
      var srcA = opts.fishShared || dr.obj.geometry.attributes;
      dr.srcAttrs = { aTint: srcA.aTint, aBeat: srcA.aBeat, aAmp: srcA.aAmp, aBend: srcA.aBend, aVariant: srcA.aVariant };
    }
    triTotal += dr.index.length / 3 * dr.instCount;
  }
  var nodeBuf = device.createBuffer({ size: soups.nodes.byteLength, usage: U.STORAGE, mappedAtCreation: true });
  new Float32Array(nodeBuf.getMappedRange()).set(soups.nodes); nodeBuf.unmap();
  var triBuf = device.createBuffer({ size: soups.tris.byteLength, usage: U.STORAGE, mappedAtCreation: true });
  new Float32Array(triBuf.getMappedRange()).set(soups.tris); triBuf.unmap();
  var MAXFISH = 64;
  var rtInstData = new Float32Array(MAXFISH * 24);
  var rtInstBuf = device.createBuffer({ size: rtInstData.byteLength, usage: U.STORAGE | U.COPY_DST });
  // live air bubbles: two vec4 per instance, uploaded from the same CPU model the WebGL path steps
  var BUB_MAX = 544;   // 260 rising + 200 micro + 84 spray beads: the whole CPU model, nothing dropped
  var bubData = new Float32Array(BUB_MAX * 8);
  var bubBuf = device.createBuffer({ size: bubData.byteLength, usage: U.STORAGE | U.COPY_DST });
  var bubObj = null, bubSim = null;
  var uniData = new Float32Array(132 + FLOW_N * 8 + 8);   // Frame + wakeA[FLOW_N] + wakeB[FLOW_N] + dustMin + dustInv
  var uniBuf = device.createBuffer({ size: uniData.byteLength, usage: U.UNIFORM | U.COPY_DST });

  // ---- textures that do not change with the size ----
  var sampRepeat = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 4 });
  var sampClamp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  var detRock = texFromPixels(device, opts.detail.rock.image.data, opts.detail.rock.image.width, opts.detail.rock.image.height, 'rgba8unorm');
  var detSand = texFromPixels(device, opts.detail.sand.image.data, opts.detail.sand.image.width, opts.detail.sand.image.height, 'rgba8unorm');
  // the borrowed photograph: sRGB, so the GPU converts it to linear on sample like the fish maps
  var photoTex = opts.photo ? texFromImage(device, opts.photo, 'rgba8unorm-srgb') : solidTex(device, 128, 128, 128, 255);
  var flatN = solidTex(device, 128, 128, 255, 255), flatO = solidTex(device, 255, 140, 0, 255), white = solidTex(device, 255, 255, 255, 255);
  var noiseN = 32, nd = new Uint8Array(noiseN * noiseN * noiseN), seed = 1234567;
  for (var i = 0; i < nd.length; i++) { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; nd[i] = seed >>> 24; }
  var noiseTex = device.createTexture({ size: [noiseN, noiseN, noiseN], dimension: '3d', format: 'r8unorm', usage: T.TEXTURE_BINDING | T.COPY_DST });
  device.queue.writeTexture({ texture: noiseTex }, nd, { bytesPerRow: noiseN, rowsPerImage: noiseN }, [noiseN, noiseN, noiseN]);
  var fishTex = [];
  for (var f = 0; f < drawables.length; f++) {
    var fk = drawables[f].kind;
    if (fk !== 'fish' && fk !== 'refish' && fk !== 'reffin') continue;
    var m = drawables[f].obj.material;
    var skinImg = m.uniforms && m.uniforms.uSkin && m.uniforms.uSkin.value ? m.uniforms.uSkin.value.image : null;
    fishTex[drawables[f].species] = {
      base: skinImg ? texFromImage(device, skinImg, 'rgba8unorm-srgb') : (m.map && m.map.image ? texFromImage(device, m.map.image, 'rgba8unorm-srgb') : white),
      nrm: m.normalMap && m.normalMap.image ? texFromImage(device, m.normalMap.image, 'rgba8unorm') : flatN,
      orm: m.roughnessMap && m.roughnessMap.image ? texFromImage(device, m.roughnessMap.image, 'rgba8unorm') : flatO
    };
  }
  // motes and bubbles
  var pointSets = [];
  var dustObj = null, dustSim = null;
  for (var p = 0; p < pts.length; p++) {
    if (pts[p].userData.rt && pts[p].userData.rt.kind === 'bubble') { bubObj = pts[p]; bubSim = pts[p].userData.sim || null; continue; }
    if (pts[p].userData.rt && pts[p].userData.rt.kind === 'dust') { dustObj = pts[p]; dustSim = pts[p].userData.sim || null; continue; }
    var pg = pts[p].geometry, pa = pg.attributes.position, ps = pg.attributes.aSize, pb = pg.attributes.aSpd, n = pa.count, data = new Float32Array(n * 5);
    for (var k = 0; k < n; k++) { data[k * 5] = pa.getX(k); data[k * 5 + 1] = pa.getY(k); data[k * 5 + 2] = pa.getZ(k); data[k * 5 + 3] = ps ? ps.getX(k) : 0.03; data[k * 5 + 4] = pb ? pb.getX(k) : 0; }
    var buf = device.createBuffer({ size: data.byteLength, usage: U.VERTEX, mappedAtCreation: true });
    new Float32Array(buf.getMappedRange()).set(data); buf.unmap();
    pointSets.push({ buf: buf, count: n, kind: pts[p].userData.rt.kind });
  }

  // suspended sand: same CPU model as the WebGL path, uploaded each frame into its own vertex buffer
  var dustBuf = null, dustData = null, dustCount = 0, DUST_MAX = 900;
  var dustTex = null, dustRGBA = null;
  var sandDr = null, bedVer = -1;
  for (var sd = 0; sd < drawables.length; sd++) if (drawables[sd].kind === 'sand') sandDr = drawables[sd];
  if (dustSim) {
    DUST_MAX = dustSim.total;
    dustData = new Float32Array(DUST_MAX * 5);
    dustBuf = device.createBuffer({ size: dustData.byteLength, usage: U.VERTEX | U.COPY_DST });
    // the density field as a 3D texture (r = silt, g = sand); the volumetric pass ray-marches it
    var dg0 = dustSim.grid;
    dustTex = device.createTexture({ size: [dg0.nx, dg0.ny, dg0.nz], dimension: '3d', format: 'rgba8unorm', usage: T.TEXTURE_BINDING | T.COPY_DST });
    dustRGBA = new Uint8Array(dg0.nx * dg0.ny * dg0.nz * 4);
  }

  // ---- shaders ----
  var MARK = '// @@LIGHTING@@';
  // the volume pass samples the beam along the view ray: more steps = smoother shafts
  var volSteps = (opts.quality || 1) >= 1 ? 30 : 16;
  async function module(code, label) {
    var m = device.createShaderModule({ code: code, label: label });
    var info2 = await m.getCompilationInfo();
    var errs = [];
    for (var i = 0; i < info2.messages.length; i++) if (info2.messages[i].type === 'error') errs.push(label + ':' + info2.messages[i].lineNum + ':' + info2.messages[i].linePos + ' ' + info2.messages[i].message);
    if (errs.length) throw new Error('WGSL compile error: ' + errs.join(' | '));
    return m;
  }
  var mods = await Promise.all([
    module(HEADER + GBUF.replace(MARK, LIGHTING), 'gbuffer'),
    module(HEADER + TRACE.replace(MARK, LIGHTING), 'trace'),
    module(HEADER + 'const STEPS = ' + volSteps + ';\n' + VOLUME.replace(MARK, LIGHTING), 'volume'),
    module(HEADER + FULLSCREEN + BLUR, 'blur'),
    module(HEADER + FULLSCREEN + COMPOSITE, 'composite'),
    module(HEADER + POINTS, 'points'),
    module(FULLSCREEN + BLOOM, 'bloom'),
    module(HEADER + FULLSCREEN + FINAL, 'final')
  ]);
  var mG = mods[0], mRT = mods[1], mVol = mods[2], mBlur = mods[3], mComp = mods[4], mPts = mods[5], mBloom = mods[6], mFinal = mods[7];

  // ---- pipelines ----
  var g0Layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: S.VERTEX | S.FRAGMENT, buffer: { type: 'uniform' } },
    { binding: 1, visibility: S.FRAGMENT, sampler: { type: 'filtering' } },
    { binding: 2, visibility: S.FRAGMENT, texture: { sampleType: 'float' } },
    { binding: 3, visibility: S.FRAGMENT, texture: { sampleType: 'float' } }] });
  var g1Layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: S.FRAGMENT, texture: { sampleType: 'float' } },
    { binding: 1, visibility: S.FRAGMENT, texture: { sampleType: 'float' } },
    { binding: 2, visibility: S.FRAGMENT, texture: { sampleType: 'float' } }] });
  var g0Rock = device.createBindGroup({ layout: g0Layout, entries: [{ binding: 0, resource: { buffer: uniBuf } }, { binding: 1, resource: sampRepeat }, { binding: 2, resource: detRock.createView() }, { binding: 3, resource: photoTex.createView() }] });
  var g0Sand = device.createBindGroup({ layout: g0Layout, entries: [{ binding: 0, resource: { buffer: uniBuf } }, { binding: 1, resource: sampRepeat }, { binding: 2, resource: detSand.createView() }, { binding: 3, resource: photoTex.createView() }] });
  var vLayout = [
    { arrayStride: VERT_FLOATS * 4, stepMode: 'vertex', attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }, { shaderLocation: 2, offset: 24, format: 'float32x3' },
      { shaderLocation: 3, offset: 36, format: 'float32x4' }, { shaderLocation: 4, offset: 52, format: 'float32x2' }] },
    { arrayStride: INST_FLOATS * 4, stepMode: 'instance', attributes: [
      { shaderLocation: 5, offset: 0, format: 'float32x4' }, { shaderLocation: 6, offset: 16, format: 'float32x4' }, { shaderLocation: 7, offset: 32, format: 'float32x4' },
      { shaderLocation: 8, offset: 48, format: 'float32x4' }, { shaderLocation: 9, offset: 64, format: 'float32x3' }, { shaderLocation: 10, offset: 76, format: 'float32x4' }] }
  ];
  var gTargets = [{ format: 'rgba16float' }, { format: 'rgba16float' }, { format: 'rgba8unorm' }];
  var gDepth = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' };
  var layPlain = device.createPipelineLayout({ bindGroupLayouts: [g0Layout] });
  var layFish = device.createPipelineLayout({ bindGroupLayouts: [g0Layout, g1Layout] });
  function gPipe(vs, fs, layout) {
    return device.createRenderPipeline({ layout: layout, vertex: { module: mG, entryPoint: vs, buffers: vLayout }, fragment: { module: mG, entryPoint: fs, targets: gTargets },
      primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: gDepth });
  }
  var pipes = {
    rock: gPipe('vs_static', 'fs_rock', layPlain), sand: gPipe('vs_static', 'fs_sand', layPlain), pebble: gPipe('vs_static', 'fs_pebble', layPlain),
    stone: gPipe('vs_static', 'fs_stone', layPlain), shell: gPipe('vs_shell', 'fs_shell', layPlain), leaf: gPipe('vs_leaf', 'fs_leaf', layPlain),
    ribbon: gPipe('vs_leaf', 'fs_leaf', layPlain), pellet: gPipe('vs_static', 'fs_pellet', layPlain), water: gPipe('vs_static', 'fs_water', layPlain),
    fish: gPipe('vs_fish', 'fs_fish', layFish),
    refish: gPipe('vs_refish', 'fs_refish', layFish), reffin: gPipe('vs_reffin', 'fs_reffin', layFish)
  };
  var rtPipe = device.createComputePipeline({ layout: 'auto', compute: { module: mRT, entryPoint: 'rtMain' } });
  var volPipe = device.createComputePipeline({ layout: 'auto', compute: { module: mVol, entryPoint: 'volMain' } });
  var blurPipe = device.createRenderPipeline({ layout: 'auto', vertex: { module: mBlur, entryPoint: 'vsFull' }, fragment: { module: mBlur, entryPoint: 'fsBlur', targets: [{ format: 'rgba8unorm' }] }, primitive: { topology: 'triangle-list' } });
  var compPipe = device.createRenderPipeline({ layout: 'auto', vertex: { module: mComp, entryPoint: 'vsFull' }, fragment: { module: mComp, entryPoint: 'fsComp', targets: [{ format: 'rgba16float' }] }, primitive: { topology: 'triangle-list' } });
  var addBlend = { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } };
  // one explicit layout shared by both point pipelines: with layout:'auto' each pipeline gets its own implicit
  // layout, and a bind group made from one of them is rejected by the other, which invalidates the whole frame
  var ptsLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: S.VERTEX | S.FRAGMENT, buffer: { type: 'uniform' } }] });
  var ptsPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [ptsLayout] });
  function ptsPipe(fs) {
    return device.createRenderPipeline({ layout: ptsPipeLayout, vertex: { module: mPts, entryPoint: 'vsPoints', buffers: [{ arrayStride: 20, stepMode: 'instance', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x2' }] }] },
      fragment: { module: mPts, entryPoint: fs, targets: [{ format: 'rgba16float', blend: addBlend }] }, primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' } });
  }
  var snowPipe = ptsPipe('fsSnow'), bubblePipe = ptsPipe('fsBubble');
  // dust is alpha-blended, not additive: it both scatters shaft light and veils what is behind it
  var alphaBlend = { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
  var dustPipe = device.createRenderPipeline({ layout: ptsPipeLayout, vertex: { module: mPts, entryPoint: 'vsDust', buffers: [{ arrayStride: 20, stepMode: 'instance', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x2' }] }] },
    fragment: { module: mPts, entryPoint: 'fsDust', targets: [{ format: 'rgba16float', blend: alphaBlend }] }, primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' } });
  var ptsGroup = device.createBindGroup({ layout: ptsLayout, entries: [{ binding: 0, resource: { buffer: uniBuf } }] });
  var downPipe = device.createRenderPipeline({ layout: 'auto', vertex: { module: mBloom, entryPoint: 'vsFull' }, fragment: { module: mBloom, entryPoint: 'fsDown', targets: [{ format: 'rgba16float' }] }, primitive: { topology: 'triangle-list' } });
  var upPipe = device.createRenderPipeline({ layout: 'auto', vertex: { module: mBloom, entryPoint: 'vsFull' }, fragment: { module: mBloom, entryPoint: 'fsUp', targets: [{ format: 'rgba16float' }] }, primitive: { topology: 'triangle-list' } });
  var finalPipe = device.createRenderPipeline({ layout: 'auto', vertex: { module: mFinal, entryPoint: 'vsFull' }, fragment: { module: mFinal, entryPoint: 'fsFinal', targets: [{ format: format }] }, primitive: { topology: 'triangle-list' } });
  var fishGroups = [];
  for (var s2 = 0; s2 < fishTex.length; s2++) {
    if (!fishTex[s2]) continue;
    fishGroups[s2] = device.createBindGroup({ layout: g1Layout, entries: [{ binding: 0, resource: fishTex[s2].base.createView() }, { binding: 1, resource: fishTex[s2].nrm.createView() }, { binding: 2, resource: fishTex[s2].orm.createView() }] });
  }

  // ---- size-dependent textures and bind groups ----
  var W = 0, H = 0, tex = {}, groups = {}, bloomUni = [], bloomDown = [], bloomUp = [];
  function mkTex(w, h, fmt, usage) { return device.createTexture({ size: [Math.max(1, w), Math.max(1, h), 1], format: fmt, usage: usage }); }
  var deviceGone = false;
  device.lost.then(function (info) { deviceGone = true; if (String(info.message || '').indexOf('external Instance') < 0) problems.push('device lost: ' + info.reason + ' ' + (info.message || '')); });
  device.onuncapturederror = function (e) { if (problems.length < 20) problems.push('uncaptured: ' + (e.error && e.error.message ? e.error.message : String(e))); };

  function setSize(w, h) {
    if (w === W && h === H) return;
    var first = !W;   // no textures to release on the very first sizing
    W = w; H = h;
    if (!first) for (var k in tex) { if (Array.isArray(tex[k])) tex[k].forEach(function (t) { t.destroy(); }); else tex[k].destroy(); }
    var RT = T.RENDER_ATTACHMENT | T.TEXTURE_BINDING, ST = T.STORAGE_BINDING | T.TEXTURE_BINDING;
    var RTC = RT;
    tex.amb = mkTex(w, h, 'rgba16float', RTC); tex.sun = mkTex(w, h, 'rgba16float', RTC); tex.nrm = mkTex(w, h, 'rgba8unorm', RT); tex.depth = mkTex(w, h, 'depth32float', RTC);
    tex.aux = mkTex(w, h, 'rgba8unorm', ST); tex.auxB = mkTex(w, h, 'rgba8unorm', RT); tex.refl = mkTex(w, h, 'rgba16float', ST);
    tex.vol = mkTex(w >> 2, h >> 2, 'rgba16float', ST); tex.hdr = mkTex(w, h, 'rgba16float', RT);
    tex.bub = mkTex(w, h, 'rgba16float', ST);
    tex.down = []; tex.up = [];
    for (var i = 0; i < 4; i++) { tex.down.push(mkTex(w >> (i + 1), h >> (i + 1), 'rgba16float', RT)); if (i < 3) tex.up.push(mkTex(w >> (i + 1), h >> (i + 1), 'rgba16float', RT)); }
    // the canvas backing store follows the render size; WebGL does this in setSize, WebGPU leaves it to us
    canvas.width = w; canvas.height = h;
    if (offscreen) { if (presentTex) presentTex.destroy(); presentTex = device.createTexture({ size: [w, h, 1], format: format, usage: T.RENDER_ATTACHMENT | T.COPY_SRC }); }
    var v = function (t) { return t.createView(); };
    groups.rt = device.createBindGroup({ layout: rtPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: uniBuf } }, { binding: 1, resource: { buffer: nodeBuf } }, { binding: 2, resource: { buffer: triBuf } }, { binding: 3, resource: { buffer: rtInstBuf } },
      { binding: 4, resource: v(tex.depth) }, { binding: 5, resource: v(tex.nrm) }, { binding: 6, resource: v(tex.amb) }, { binding: 7, resource: v(tex.aux) }, { binding: 8, resource: v(tex.refl) }, { binding: 9, resource: { buffer: bubBuf } }, { binding: 10, resource: v(tex.bub) }] });
    groups.vol = device.createBindGroup({ layout: volPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: uniBuf } }, { binding: 1, resource: { buffer: nodeBuf } }, { binding: 2, resource: { buffer: triBuf } }, { binding: 3, resource: { buffer: rtInstBuf } },
      { binding: 4, resource: v(tex.depth) }, { binding: 5, resource: noiseTex.createView() }, { binding: 6, resource: sampRepeat }, { binding: 7, resource: v(tex.vol) }, { binding: 8, resource: dustTex.createView() }] });
    groups.blur = device.createBindGroup({ layout: blurPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniBuf } }, { binding: 1, resource: v(tex.aux) }, { binding: 2, resource: v(tex.depth) }] });
    groups.comp = device.createBindGroup({ layout: compPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: uniBuf } }, { binding: 1, resource: sampClamp }, { binding: 2, resource: v(tex.amb) }, { binding: 3, resource: v(tex.sun) }, { binding: 4, resource: v(tex.aux) },
      { binding: 5, resource: v(tex.auxB) }, { binding: 6, resource: v(tex.refl) }, { binding: 7, resource: v(tex.vol) }, { binding: 8, resource: v(tex.depth) }, { binding: 9, resource: v(tex.bub) }] });
    groups.final = device.createBindGroup({ layout: finalPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniBuf } }, { binding: 1, resource: sampClamp }, { binding: 2, resource: v(tex.hdr) }, { binding: 3, resource: v(tex.up[0]) }] });
    // bloom: one small uniform per step
    while (bloomUni.length < 7) bloomUni.push(device.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST }));
    bloomDown = []; bloomUp = [];
    var src = tex.hdr, sw = w, sh = h;
    for (var j = 0; j < 4; j++) {
      device.queue.writeBuffer(bloomUni[j], 0, new Float32Array([1 / sw, 1 / sh, j === 0 ? 1 : 0, 0]));
      bloomDown.push(device.createBindGroup({ layout: downPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: bloomUni[j] } }, { binding: 1, resource: sampClamp }, { binding: 2, resource: v(src) }] }));
      src = tex.down[j]; sw = Math.max(1, sw >> 1); sh = Math.max(1, sh >> 1);
    }
    for (var u = 2; u >= 0; u--) {
      var low = u === 2 ? tex.down[3] : tex.up[u + 1], lw = Math.max(1, w >> (u + 2)), lh = Math.max(1, h >> (u + 2));
      device.queue.writeBuffer(bloomUni[4 + (2 - u)], 0, new Float32Array([1 / lw, 1 / lh, 0, 0]));
      bloomUp.push({ u: u, group: device.createBindGroup({ layout: upPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: bloomUni[4 + (2 - u)] } }, { binding: 1, resource: sampClamp }, { binding: 2, resource: v(low) }, { binding: 3, resource: v(tex.down[u]) }] }) });
    }
  }

  // ---- per frame ----
  var viewProj = new THREE.Matrix4(), invViewProj = new THREE.Matrix4(), zfix = new THREE.Matrix4().set(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0.5, 0.5, 0, 0, 0, 1);
  var M = new THREE.Matrix4(), Mi = new THREE.Matrix4(), sunDir = new THREE.Vector3(), tmpV = new THREE.Vector3();
  var settings = { ao: true, reflect: true };
  function set4(o, x, y, z, w) { uniData[o] = x; uniData[o + 1] = y; uniData[o + 2] = z; uniData[o + 3] = w; }
  function setC(o, c, w) { uniData[o] = c.r; uniData[o + 1] = c.g; uniData[o + 2] = c.b; uniData[o + 3] = w; }
  function writeFrame(t) {
    camera.updateMatrixWorld();
    camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
    viewProj.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).premultiply(zfix);
    invViewProj.copy(viewProj).invert();
    uniData.set(viewProj.elements, 0); uniData.set(invViewProj.elements, 16);
    set4(32, camera.position.x, camera.position.y, camera.position.z, t);
    sunDir.copy(L.sunTarget).sub(L.sunPos).normalize();
    set4(36, L.sunPos.x, L.sunPos.y, L.sunPos.z, Math.cos(L.sunAngle));
    set4(40, sunDir.x, sunDir.y, sunDir.z, Math.cos(L.sunAngle * (1 - L.sunPenumbra)));
    set4(44, L.sunColor.r * L.sunIntensity, L.sunColor.g * L.sunIntensity, L.sunColor.b * L.sunIntensity, L.waterY);
    set4(48, W, H, 1 / W, 1 / H);
    setC(52, L.fogColor, L.fogDensity);
    set4(60, L.volColor.r, L.volColor.g, L.volColor.b, L.volDensity);
    setC(64, L.hemiSky, 0); setC(68, L.hemiGround, 0); setC(72, L.ambient, 0);
    for (var i = 0; i < 3; i++) {
      var pl = L.points[i], o = 76 + i * 4, c = 88 + i * 4;
      if (pl) { set4(o, pl.pos.x, pl.pos.y, pl.pos.z, pl.range); set4(c, pl.color.r * pl.intensity, pl.color.g * pl.intensity, pl.color.b * pl.intensity, 0); }
      else { set4(o, 0, -100, 0, 1); set4(c, 0, 0, 0, 0); }
    }
    for (var j = 0; j < 2; j++) {
      var fl = L.fills[j], od = 100 + j * 8;
      if (fl) { tmpV.copy(fl.pos).sub(fl.target).normalize(); set4(od, tmpV.x, tmpV.y, tmpV.z, 0); set4(od + 4, fl.color.r * fl.intensity, fl.color.g * fl.intensity, fl.color.b * fl.intensity, 0); }
      else { set4(od, 0, 1, 0, 0); set4(od + 4, 0, 0, 0, 0); }
    }
    set4(116, L.absorb[0], L.absorb[1], L.absorb[2], 0);
    set4(120, camera.near, camera.far, H / (2 * Math.tan(camera.fov * Math.PI / 360)), 0);
    set4(124, L.exposure, L.bloom, L.vignette, L.grain);
    set4(128, L.wideOuter, L.wideInner, L.wideWeight, 0);
    for (var wi = 0; wi < FLOW_N; wi++) {
      if (opts.flow) {
        set4(132 + wi * 4, opts.flow.A[wi * 4], opts.flow.A[wi * 4 + 1], opts.flow.A[wi * 4 + 2], opts.flow.A[wi * 4 + 3]);
        set4(132 + FLOW_N * 4 + wi * 4, opts.flow.B[wi * 4], opts.flow.B[wi * 4 + 1], opts.flow.B[wi * 4 + 2], opts.flow.B[wi * 4 + 3]);
      } else {
        set4(132 + wi * 4, 0, 0, 0, 0); set4(132 + FLOW_N * 4 + wi * 4, 0, 0, 0, 0);
      }
    }
    var dOff = 132 + FLOW_N * 8;
    if (dustSim) {
      var dg = dustSim.grid;
      set4(dOff, dg.x0, dg.y0, dg.z0, 0); set4(dOff + 4, 1 / (dg.nx * dg.h), 1 / (dg.ny * dg.h), 1 / (dg.nz * dg.h), 0);
    } else { set4(dOff, 0, 0, 0, 0); set4(dOff + 4, 1, 1, 1, 0); }
  }
  function updateFish() {
    var nInst = 0;
    for (var f = 0; f < drawables.length; f++) {
      var dr = drawables[f];
      if (dr.kind === 'pellet') {
        var pm = dr.obj, pn = pm.count;
        for (var q = 0; q < pn; q++) { dr.instData.set(pm.instanceMatrix.array.subarray(q * 16, q * 16 + 16), q * INST_FLOATS); dr.instData[q * INST_FLOATS + 16] = 0.69; dr.instData[q * INST_FLOATS + 17] = 0.22; dr.instData[q * INST_FLOATS + 18] = 0.04; }
        if (pn > 0) device.queue.writeBuffer(dr.instBuf, 0, dr.instData, 0, pn * INST_FLOATS);
        continue;
      }
      if (dr.kind !== 'fish' && dr.kind !== 'refish' && dr.kind !== 'reffin') continue;
      var mesh = dr.obj, n = mesh.count, src = mesh.instanceMatrix.array, ga = mesh.geometry.attributes;
      // the renderer baked this drawable before setReal ran: read the live per-fish values through the school's own attributes
      var perm = mesh.userData.perm;
      if (perm && dr.srcAttrs) ga = dr.srcAttrs;
      // the shared instance attributes are indexed by FISH number (aTint[i]); matrices by SLOT (src[i*16])
      var tint = ga.aTint.array, beat = ga.aBeat.array, amp = ga.aAmp.array, bend = ga.aBend.array, root = soups.species[dr.species].root;
      var variantA = ga.aVariant ? ga.aVariant.array : null;
      dr.live = n;
      for (var i = 0; i < n; i++) {
        var w = i * INST_FLOATS;
        for (var c = 0; c < 16; c++) dr.instData[w + c] = src[i * 16 + c];
        var fi = perm ? perm[i] : i;
        dr.instData[w + 16] = tint[fi * 3]; dr.instData[w + 17] = tint[fi * 3 + 1]; dr.instData[w + 18] = tint[fi * 3 + 2];
        dr.instData[w + 19] = beat[fi]; dr.instData[w + 20] = amp[fi]; dr.instData[w + 21] = bend[fi];
        dr.instData[w + 22] = variantA ? variantA[fi] : 0;   // the reference fish's colour way
        if (nInst < MAXFISH) {
          M.fromArray(src, i * 16); Mi.copy(M).invert();
          var e = M.elements, r = nInst * 24;
          rtInstData.set(Mi.elements, r);
          rtInstData[r + 16] = e[12]; rtInstData[r + 17] = e[13]; rtInstData[r + 18] = e[14];
          rtInstData[r + 19] = 1.74 * Math.sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);   // 3x cull radius
          rtInstData[r + 20] = root;
          nInst++;
        }
      }
      device.queue.writeBuffer(dr.instBuf, 0, dr.instData, 0, n * INST_FLOATS);
    }
    if (nInst > 0) device.queue.writeBuffer(rtInstBuf, 0, rtInstData, 0, nInst * 24);
    return nInst;
  }
  function pass(encoder, target, load) {
    return encoder.beginRenderPass({ colorAttachments: [{ view: target, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: load || 'clear', storeOp: 'store' }] });
  }

  var frameBusy = false;   // one frame in flight at a time: the GPU has to finish before the next one is encoded, otherwise the queue grows without bound and readbacks never land
  async function render(t) {
    if (deviceGone || frameBusy) return;
    frameBusy = true;
    try {
    opts.scene.updateMatrixWorld(true);   // the school group and meshes may not have been touched since boot: bake world matrices before reading instanceMatrix
    var nFish = updateFish();
    uniData[56] = L.aoRadius; uniData[57] = settings.ao ? 1 : 0; uniData[58] = settings.reflect ? 1 : 0; uniData[59] = nFish;
    // step the bubble model and hand the live spheres to the ray tracer
    var nBub = 0;
    if (bubSim) {
      bubSim.step(t);
      var gb = bubObj.geometry.attributes;
      nBub = bubSim.fill(camera, gb.position.array, gb.aSize.array, gb.aSpd.array, gb.aMisc.array);
      if (nBub > BUB_MAX) nBub = BUB_MAX;
      for (var bk = 0; bk < nBub; bk++) {
        bubData[bk * 8] = gb.position.array[bk * 3]; bubData[bk * 8 + 1] = gb.position.array[bk * 3 + 1]; bubData[bk * 8 + 2] = gb.position.array[bk * 3 + 2]; bubData[bk * 8 + 3] = gb.aSize.array[bk];
        bubData[bk * 8 + 4] = gb.aMisc.array[bk * 3]; bubData[bk * 8 + 5] = gb.aMisc.array[bk * 3 + 1]; bubData[bk * 8 + 6] = gb.aMisc.array[bk * 3 + 2]; bubData[bk * 8 + 7] = 0;
      }
      if (nBub) device.queue.writeBuffer(bubBuf, 0, bubData, 0, nBub * 8);
    }
    if (dustSim) {
      dustSim.step(t);
      // the bed moved: re-sample the sand vertices and re-upload them (raster + shading; the traced BVH stays as baked)
      if (opts.applyBed && sandDr && bedVer !== dustSim.bedVer) {
        bedVer = dustSim.bedVer;
        opts.applyBed();
        sandDr.verts = bakeDrawable(sandDr.obj).verts;
        device.queue.writeBuffer(sandDr.vbuf, 0, sandDr.verts);
      }
      if (dustSim.dirty) {
        dustSim.fillDensity(dustRGBA);
        var dgr = dustSim.grid;
        device.queue.writeTexture({ texture: dustTex }, dustRGBA, { bytesPerRow: dgr.nx * 4, rowsPerImage: dgr.ny }, [dgr.nx, dgr.ny, dgr.nz]);
        dustSim.clearDirty();
      }
      var gd = dustObj.geometry.attributes;
      dustCount = dustSim.fillGrains(gd.position.array, gd.aSize.array, gd.aAlpha.array);
      if (dustCount > DUST_MAX) dustCount = DUST_MAX;
      for (var dk = 0; dk < dustCount; dk++) {
        dustData[dk * 5] = gd.position.array[dk * 3]; dustData[dk * 5 + 1] = gd.position.array[dk * 3 + 1]; dustData[dk * 5 + 2] = gd.position.array[dk * 3 + 2];
        dustData[dk * 5 + 3] = gd.aSize.array[dk]; dustData[dk * 5 + 4] = gd.aAlpha.array[dk];
      }
      if (dustCount) device.queue.writeBuffer(dustBuf, 0, dustData, 0, dustCount * 5);
    }
    writeFrame(t);
    uniData[119] = nBub;   // absorb.w is free; writeFrame zeroes it
    device.queue.writeBuffer(uniBuf, 0, uniData);
    var enc = device.createCommandEncoder();

    // 1. G-buffer
    var g = enc.beginRenderPass({ colorAttachments: [
      { view: tex.amb.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
      { view: tex.sun.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
      { view: tex.nrm.createView(), clearValue: { r: 0.5, g: 0.5, b: 1, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: tex.depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    for (var d = 0; d < drawables.length; d++) {
      var dr = drawables[d];
      if (dr.kind === 'water') continue;   // drawn last
      g.setPipeline(pipes[dr.kind]);
      g.setBindGroup(0, dr.kind === 'sand' ? g0Sand : g0Rock);
      if ((dr.kind === 'fish' || dr.kind === 'refish' || dr.kind === 'reffin') && fishGroups[dr.species]) g.setBindGroup(1, fishGroups[dr.species]);
      g.setVertexBuffer(0, dr.vbuf); g.setVertexBuffer(1, dr.instBuf); g.setIndexBuffer(dr.ibuf, 'uint32');
      var instN = dr.kind === 'pellet' ? dr.obj.count : dr.live;
      if (!instN) continue;   // no pellets right now: a zero-instance draw is a warning in WebGPU
      g.drawIndexed(dr.index.length, instN, 0, 0, 0);
    }
    for (var dw = 0; dw < drawables.length; dw++) {
      if (drawables[dw].kind !== 'water') continue;
      var wd = drawables[dw];
      g.setPipeline(pipes.water); g.setBindGroup(0, g0Rock);
      g.setVertexBuffer(0, wd.vbuf); g.setVertexBuffer(1, wd.instBuf); g.setIndexBuffer(wd.ibuf, 'uint32');
      g.drawIndexed(wd.index.length, wd.instCount, 0, 0, 0);
    }
    g.end();
    // 2. ray tracing: shadow, occlusion and reflection rays per pixel
    var c = enc.beginComputePass();
    c.setPipeline(rtPipe); c.setBindGroup(0, groups.rt); c.dispatchWorkgroups(Math.ceil(W / 8), Math.ceil(H / 8), 1);
    c.end();
    // 3. denoise the traced shadow and occlusion
    var b = pass(enc, tex.auxB.createView()); b.setPipeline(blurPipe); b.setBindGroup(0, groups.blur); b.draw(3); b.end();
    // 4. composite, motes
    var cp = pass(enc, tex.hdr.createView()); cp.setPipeline(compPipe); cp.setBindGroup(0, groups.comp); cp.draw(3); cp.end();
    var pp = enc.beginRenderPass({ colorAttachments: [{ view: tex.hdr.createView(), loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: tex.depth.createView(), depthLoadOp: 'load', depthStoreOp: 'store' } });
    pp.setBindGroup(0, ptsGroup);
    for (var ps = 0; ps < pointSets.length; ps++) {
      pp.setPipeline(pointSets[ps].kind === 'bubble' ? bubblePipe : snowPipe);
      pp.setVertexBuffer(0, pointSets[ps].buf); pp.draw(6, pointSets[ps].count, 0, 0);
    }
    if (dustCount) { pp.setPipeline(dustPipe); pp.setVertexBuffer(0, dustBuf); pp.draw(6, dustCount, 0, 0); }
    pp.end();
    
    // 5. bloom

    for (var j = 0; j < 4; j++) { var dp = pass(enc, tex.down[j].createView()); dp.setPipeline(downPipe); dp.setBindGroup(0, bloomDown[j]); dp.draw(3); dp.end(); }
    for (var u = 0; u < bloomUp.length; u++) { var up = pass(enc, tex.up[bloomUp[u].u].createView()); up.setPipeline(upPipe); up.setBindGroup(0, bloomUp[u].group); up.draw(3); up.end(); }
    // 6. grade to the canvas
    var curTex = presentTex;
    if (!offscreen) {
      try { curTex = context.getCurrentTexture(); } catch (e) { if (problems.length < 20) problems.push('getCurrentTexture: ' + e.message); return; }
    }
    var fp = pass(enc, curTex.createView()); fp.setPipeline(finalPipe); fp.setBindGroup(0, groups.final); fp.draw(3); fp.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();   // keep the queue one frame deep
    } finally {
      frameBusy = false;
    }
  }

  return {
    lost: function () { return deviceGone; },
    // read back the instBuf of a fish drawable from the GPU and compare with the CPU-side instanceMatrix
    // copy the G-buffer depth of a 64x64 corner: how many pixels are not background (0.0)?
    // offscreen only: read the graded frame back as RGBA
    readFrame: function () {
      if (!offscreen || !presentTex) return Promise.resolve(null);
      var bpr = Math.ceil(W * 4 / 256) * 256, bgra = format === 'bgra8unorm';
      var buf = device.createBuffer({ size: bpr * H, usage: U.MAP_READ | U.COPY_DST });
      var e = device.createCommandEncoder();
      e.copyTextureToBuffer({ texture: presentTex }, { buffer: buf, bytesPerRow: bpr }, { width: W, height: H });
      device.queue.submit([e.finish()]);
      return buf.mapAsync(GPUMapMode.READ).then(function () {
        var src = new Uint8Array(buf.getMappedRange()), out = new Uint8Array(W * H * 4);
        for (var y = 0; y < H; y++) {
          var row = y * bpr;
          for (var x = 0; x < W; x++) {
            var o = row + x * 4, q = (y * W + x) * 4;
            out[q] = bgra ? src[o + 2] : src[o]; out[q + 1] = src[o + 1]; out[q + 2] = bgra ? src[o] : src[o + 2]; out[q + 3] = 255;
          }
        }
        buf.unmap(); buf.destroy();
  return { w: W, h: H, data: out };
      });
    },
    render: render, setSize: setSize, settings: settings, problems: problems, device: device, context: context,
    stats: { kind: 'webgpu-raytraced', gpu: (gpuInfo.vendor || '?') + ' ' + (gpuInfo.architecture || ''), rasterTris: triTotal, bvhTris: soups.staticTris, bvhNodes: soups.staticNodes, fishSpecies: soups.species.length, bvhBuildMs: Math.round(buildMs) }
  };
}
