// Shrink the character file for shipping: assets_src/character.glb (the export from Blender, untouched)
//   ->  assets/character.glb (what the page and the single-file build load).
// usage: node tools/optimize-glb.mjs [in] [out]
//
// What it does, and what it deliberately leaves alone:
//  · texture: resized to at most 2048 px and stored as WebP (quality 82)
//  · skin weights: 32-bit floats -> 16-bit, each vertex's four weights still summing to exactly 1
//  · normals and UVs: quantized (KHR_mesh_quantization); UVs of untextured materials (the body) are dropped
//  · everything is then meshopt-compressed (EXT_meshopt_compression, lossless on the data above)
//  · POSITIONS STAY 32-bit floats and the skeleton is untouched: the collider hulls (assets/body_hulls.json) and
//    the pin map are defined in the body mesh's own space, and quantized positions would move that space
//  · animations are not resampled: every key is kept as exported
//  · vertex order changes (meshopt reorders for compression); nothing in the page depends on it
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, EXTMeshoptCompression, EXTTextureWebP } from '@gltf-transform/extensions';
import { reorder, quantize } from '@gltf-transform/functions';
import { MeshoptEncoder, MeshoptDecoder } from 'meshoptimizer';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const src = path.resolve(process.argv[2] || path.join(root, 'assets_src', 'character.glb'));
const out = path.resolve(process.argv[3] || path.join(root, 'assets', 'character.glb'));
const TEX_MAX = 2048, TEX_QUALITY = 82;

await MeshoptEncoder.ready; await MeshoptDecoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.encoder': MeshoptEncoder, 'meshopt.decoder': MeshoptDecoder });
const doc = await io.read(src);
const rootEl = doc.getRoot();

// ---- textures -> WebP
for (const tex of rootEl.listTextures()) {
  const before = tex.getImage().byteLength, size = tex.getSize();
  const webp = await sharp(Buffer.from(tex.getImage())).resize(TEX_MAX, TEX_MAX, { fit: 'inside', withoutEnlargement: true }).webp({ quality: TEX_QUALITY, effort: 6 }).toBuffer();
  tex.setImage(new Uint8Array(webp)).setMimeType('image/webp');
  console.log(`texture ${tex.getName() || ''}: ${size?.join('x')} ${tex.getMimeType()} ${(before / 1024).toFixed(0)} KB -> ${tex.getSize()?.join('x')} ${(webp.byteLength / 1024).toFixed(0)} KB`);
}
doc.createExtension(EXTTextureWebP).setRequired(true);

// ---- per primitive: drop UVs nothing reads, weights to 16 bits
const done = new Set();
let dropped = 0, weightVerts = 0;
for (const mesh of rootEl.listMeshes())
  for (const prim of mesh.listPrimitives()) {
    const mat = prim.getMaterial();
    const textured = mat && (mat.getBaseColorTexture() || mat.getNormalTexture() || mat.getOcclusionTexture() || mat.getEmissiveTexture() || mat.getMetallicRoughnessTexture());
    if (!textured) for (const sem of prim.listSemantics()) if (/^TEXCOORD_\d+$/.test(sem)) { prim.setAttribute(sem, null); dropped++; }
    for (const sem of prim.listSemantics()) {
      if (!/^WEIGHTS_\d+$/.test(sem)) continue;
      const acc = prim.getAttribute(sem);
      if (done.has(acc) || acc.getNormalized()) continue;
      done.add(acc);
      const a = acc.getArray(), n = acc.getCount(), q = new Uint16Array(4 * n);
      for (let i = 0; i < n; i++) {
        // scale to 0..65535, then give the rounding remainder to the largest weight so the four sum to exactly 65535
        let sum = 0; for (let c = 0; c < 4; c++) sum += Math.max(0, a[4 * i + c]);
        let tot = 0, big = 0;
        for (let c = 0; c < 4; c++) { const v = Math.round((Math.max(0, a[4 * i + c]) / (sum || 1)) * 65535); q[4 * i + c] = v; tot += v; if (v > q[4 * i + big]) big = c; }
        q[4 * i + big] += 65535 - tot;
      }
      acc.setArray(q).setNormalized(true);
      weightVerts += n;
    }
  }
console.log(`dropped ${dropped} unused UV sets, converted the weights of ${weightVerts} vertices to 16 bits`);

// ---- reorder for compression, quantize normals / UVs (not positions), compress
await doc.transform(
  reorder({ encoder: MeshoptEncoder }),
  quantize({ pattern: /^(NORMAL|TEXCOORD_\d+)$/, quantizeNormal: 12, quantizeTexcoord: 14 }),
);
doc.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.QUANTIZE });

fs.mkdirSync(path.dirname(out), { recursive: true });
await io.write(out, doc);
const a = fs.statSync(src).size, b = fs.statSync(out).size;
console.log(`${path.relative(root, src)} ${(a / 1048576).toFixed(2)} MB -> ${path.relative(root, out)} ${(b / 1048576).toFixed(2)} MB (${((100 * b) / a).toFixed(0)}%)`);
