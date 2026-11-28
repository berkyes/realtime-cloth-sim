// Build a single self-contained HTML file: all JS (incl. three.js) bundled + inlined, all assets embedded.
// usage: node tools/build-single.mjs [outFile]   (default: cloth_sim.html in the project folder)
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.resolve(process.argv[2] || path.join(root, 'cloth_sim.html'));
const rd = (p) => fs.readFileSync(path.join(root, p));

// 1) copy src to a temp dir and point the asset loads at embedded data
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'clothsim-'));
fs.cpSync(path.join(root, 'src'), path.join(tmp, 'src'), { recursive: true });
fs.writeFileSync(path.join(tmp, 'src', 'embedded-assets.js'),
  // the GLB as base64, decoded once at start and handed to GLTFLoader.parseAsync (no network, no data-URI fetch)
  `const b64 = ${JSON.stringify(rd('assets/character.glb').toString('base64'))};\n` +
  'export const CHARACTER_GLB = () => { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return u.buffer; };\n' +
  `export const GROUND_PNG = ${JSON.stringify('data:image/png;base64,' + rd('assets/ground.png').toString('base64'))};\n` +
  `export const BODY_HULLS = ${rd('assets/body_hulls.json').toString('utf8')};\n`);
const mainPath = path.join(tmp, 'src', 'main.js');
let main = fs.readFileSync(mainPath, 'utf8');
const swaps = [
  ["new THREE.TextureLoader().loadAsync('assets/ground.png')", 'new THREE.TextureLoader().loadAsync(EMB.GROUND_PNG)'],
  ["new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync('assets/character.glb')", "new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(EMB.CHARACTER_GLB(), '')"],
  ["fetch('assets/body_hulls.json').then((r) => r.json())", 'Promise.resolve(EMB.BODY_HULLS)'],
];
for (const [a, b] of swaps) {
  if (!main.includes(a)) throw new Error('asset load not found in main.js: ' + a);
  main = main.replace(a, b);
}
main = "import * as EMB from './embedded-assets.js';\n" + main;
fs.writeFileSync(mainPath, main);

// 2) bundle (three resolved from node_modules; ESM output keeps top-level await)
const result = await esbuild.build({
  entryPoints: [mainPath],
  bundle: true,
  format: 'esm',
  minify: true,
  target: 'es2022',
  write: false,
  nodePaths: [path.join(root, 'node_modules')],
  legalComments: 'none',
  logLevel: 'warning',
});
const js = result.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');

// 3) inline into index.html (drop the CDN import map and the external module script)
let html = rd('index.html').toString('utf8');
html = html.replace(/<script type="importmap">[\s\S]*?<\/script>\s*/, '');
const tag = '<script type="module" src="src/main.js"></script>';
if (!html.includes(tag)) throw new Error('main.js script tag not found in index.html');
html = html.replace(tag, () => `<script type="module">${js}</script>`);
fs.writeFileSync(out, html);
fs.rmSync(tmp, { recursive: true, force: true });
console.log(`wrote ${out} (${(fs.statSync(out).size / 1048576).toFixed(2)} MB)`);
