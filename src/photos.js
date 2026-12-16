// ---- the reference site's own photographs, borrowed for the rock surfaces ----
// We cut the baked sunlight out of the two riverbank shots (albedo = colour / blurred
// luminance) so only the surface colour is left: our own ray-traced light then decides how
// it reads. One atlas holds both banks side by side - the dark one and the mossy one - and
// the shaders pick their half by the sign of x.
import * as THREE from 'three';

export var PHOTO_URL = 'assets/photo/wall-atlas.png';
export var PHOTO_MEAN = 0.2101;   // the atlas' linear mean (per channel); the shaders divide by each half's own luma mean instead

export function loadPhoto(onReady) {
  var loader = new THREE.TextureLoader();
  loader.load(PHOTO_URL, function (tex) {
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.anisotropy = 4;
    if (onReady) onReady(tex);
  }, undefined, function () { if (onReady) onReady(null); });
}
