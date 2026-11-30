import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js'; // assets/character.glb is meshopt-compressed (tools/optimize-glb.mjs)
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Skinner, attrToArray, boneKey } from './skinning.js';
import { Cloth, computeNormals } from './cloth.js';
import { weldPieces } from './weld.js';
import { bindToProxy, applyBinding } from './binding.js';
import { HullCollider, FIT_MAX } from './hullCollider.js';
import { createPanel, sliderGroup } from './panel.js';

const params = new URLSearchParams(location.search);

// ------------------------------------------------------------------ tunables (live in the panel)
// defaults = the user's tuned panel settings (2026-11-18)
// shared by both simulated methods
const P = {
  gravity: 1.0,
  damping: 3.7, // velocity damping, 1/s
  // cloth stiffness, 0..1: 1 = the tuned cloth (already close to rigid: stiffer makes no visible difference), 0 = very
  // soft. The solver works with XPBD compliance (the inverse of stiffness), derived from these on a log scale between
  // the soft and the tuned value (see stiffnessToCompliance).
  stretchStiffness: 1, // against stretching along the surface (low = elastic, like jersey; 1 = barely stretches)
  bendStiffness: 0.5, // against folding (low = many small wrinkles, like silk; 1 = big smooth folds)
  stretchCompliance: 0, // derived from stretchStiffness (below)
  bendCompliance: 0, // derived from bendStiffness (below)
  // Coulomb friction for body, ground and self contacts: static grip below staticFriction, kinetic sliding above
  // (each "friction" slider is the kinetic μ of its contact)
  staticFriction: 0.25,
  selfCollide: true, // keep separate layers of the shirt apart
  selfThickness: 0.03, // m minimum distance between layers (proxy edges are ~1.8 cm)
  selfFriction: 0.2,
  selfCompliance: 1.7e-9, // XPBD compliance of the layer-contact constraint (≈ rigid; larger = softer, layers can press closer)
  // fabric thickness. The simulated surface is the inside face: the drawn shirt is pushed outward by this much, and
  // folded layers keep this much more distance (self collision), so the thick shirt never sinks into itself
  shirtThickness: 0,
  // which body hulls each cloth vertex is tested against: 'all in range' | 'first 4 (old)' (see HullCollider.prepare)
  hullSelect: 'all in range',
  // 'follow skin' = every frame each hull grows just enough to contain the bending skin that belongs to it |
  // 'rigid (old)' = the hulls keep their rest shape (see HullCollider.bindSkin)
  hullFit: 'follow skin',
};
// 1 · Animation Driven: the proxy follows its skinned pose (painted _pin map) within limits, plus body contact
// compliance at stiffness 1 (the tuned values) and at stiffness 0 (very soft); in between on a log scale
const STRETCH_C = [1e-4, 1.3e-9], BEND_C = [1e-3, 1.7e-8];
const stiffnessToCompliance = (s, [soft, stiff]) => soft * Math.pow(stiff / soft, Math.min(1, Math.max(0, s)));
P.stretchCompliance = stiffnessToCompliance(P.stretchStiffness, STRETCH_C); P.bendCompliance = stiffnessToCompliance(P.bendStiffness, BEND_C);
const D = {
  substeps: 6,
  bodyGap: 0, // m kept between the cloth and the body hulls
  bodyFriction: 0.18, // how much the body drags the cloth along
  pinStiffness: 364, // XPBD attachment stiffness toward the skinned pose (compliance = 1 / (stiffness · pin²))
  // pin map (see drivenPinMap)
  pinArea: 'collar', // 'collar' = a band along the neckline only | 'shoulders + collar' = the painted shoulder band + collar
  pinSize: 1, // 0 = no pins at all; collar: 1 = 3 cm wide fully pinned band (2 = 6 cm); shoulders: 1 = the painted core
  pinFade: 0.06, // m along the shirt over which the pin fades from 1 to 0
  pinOn: true, // false = no pins at all: nothing holds the collar to the bones (the limits below still apply)
  maxDistance: 0.4, // m a fully free vertex may move away from its skinned position
  // sleeve hold: the sleeve hems may move at most this far from their skinned place (0 = off); see sleeveCap
  sleeveHold: 0.045,
  backstopOn: true,
  backstop: 0.028, // m a vertex may sink behind the skinned surface
  backstopRadius: 0.05, // m sphere backstop radius (0 = flat plane backstop)
};
// 2 · Free Form: no bone weights and no pins: only gravity and contact (with friction) with the body hulls
const F = {
  substeps: 10,
  bodyGap: 0.008, // m kept between cloth and body surface
  bodyFriction: 0.5, // relative to the body's motion: this is what carries the shirt
};
// view
const V = {
  display: 'shirt', // 'shirt' (detailed shirt bound to the proxy) | 'proxy' | 'proxy wire + shirt' | 'pin map'
  // drawing only: vertices of the drawn shirt that end up inside a body hull are moved back to its surface
  // (HullCollider.pushOut). The simulation is not affected.
  shirtPush: 'on',
  pushGapMm: 3, // mm the pushed drawn shirt keeps off the hull surface (the skin can lie right on that surface)
  // drawing only: the shirt is drawn as if this many mm closer to the camera (same place on screen), which hides the
  // last shallow intersections (cloth pinched between two body parts); too much can hide a hand right in front of it
  depthBiasMm: 2,
  // drawing only: each drawn-shirt vertex normal is averaged with its neighbours this many times before drawing.
  // Millimetre bumps show mostly through the lighting; this evens the shading without moving any vertex
  normalSmooth: 4,
  shirtColor: '#f08c00', // tint of the shirt (multiplies its fabric texture; white = the texture as it is)
  // modelled fit: where the shirt was modelled closer to the body than the collision shapes allow (they sit a few mm
  // outside the skin), the part of the cloth held by the pin map may stay that close, in the simulation and in the
  // drawing push-out. Free cloth still collides as usual. 'off' = everything is kept out of the collision shapes
  restFit: 'on',
};
const GROUND_BASE = 8, GROUND_SCALE = 5, GROUND_SIZE = GROUND_BASE * GROUND_SCALE; // 40 m plane; tiles keep their size
const A = { fade: 0, speed: 0.75 };
// The speed slider shows 1 for the fastest playback there is, which really is SPEED_MAX x the clip's own speed; it only
// goes down from there (A.speed is always the real factor).
const SPEED_MAX = 0.75;

// ------------------------------------------------------------------ renderer / scene
// a phone: a small touch screen (MSAA is off there)
const isPhone = matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 820;
// MSAA: off on phones (it costs a phone's GPU much), on elsewhere; ?aa=1 / ?aa=0 forces it
const MSAA = params.has('aa') ? params.get('aa') !== '0' : !isPhone;
const renderer = new THREE.WebGLRenderer({ antialias: MSAA, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const BG = 0x1b1e2b;
const scene = new THREE.Scene();
scene.background = new THREE.Color(BG);
scene.fog = new THREE.Fog(BG, 6, 14);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.45;
scene.add(new THREE.HemisphereLight(0xdfe6ff, 0x2a2d3a, 0.7));
const sun = new THREE.DirectionalLight(0xffffff, 2.4);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -1.6, right: 1.6, top: 2.2, bottom: -0.4, near: 0.5, far: 15 });
sun.shadow.bias = -0.0003;
sun.shadow.normalBias = 0.02;
const SUN_OFFSET = new THREE.Vector3(2.5, 5, 3.5);
scene.add(sun, sun.target);

const camera = new THREE.PerspectiveCamera(35, 1, 0.05, 50);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true;
orbit.dampingFactor = 0.1;
orbit.minDistance = 0.5;
orbit.maxDistance = 9;
orbit.maxPolarAngle = Math.PI * 0.495;

const hud = document.getElementById('hud');

// ------------------------------------------------------------------ assets
const [groundTex, gltf, hullData] = await Promise.all([
  new THREE.TextureLoader().loadAsync('assets/ground.png'),
  new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync('assets/character.glb'),
  fetch('assets/body_hulls.json').then((r) => r.json()), // convex hulls of the body shells, built in Blender
]);
document.getElementById('loading').remove();

// ground: a plane with the tiled texture repeated
groundTex.wrapS = groundTex.wrapT = THREE.RepeatWrapping;
groundTex.colorSpace = THREE.SRGBColorSpace;
groundTex.anisotropy = renderer.capabilities.getMaxAnisotropy();
const ground = new THREE.Mesh(new THREE.PlaneGeometry(GROUND_SIZE, GROUND_SIZE), new THREE.MeshStandardMaterial({ map: groundTex, roughness: 0.92, metalness: 0 }));
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);
// texture repeats 4 times per 8 m of floor (the plane is 40 m, so the tiles keep their size)
const GROUND_REPEAT = 4;
groundTex.repeat.set(GROUND_REPEAT * GROUND_SCALE, GROUND_REPEAT * GROUND_SCALE);

// character
const root = gltf.scene;
scene.add(root);
const meshesOf = (name) => { const out = []; root.getObjectByName(name)?.traverse((o) => o.isSkinnedMesh && out.push(o)); return out; };
const body = meshesOf('Alpha_Surface')[0];
const shirtPieces = meshesOf('tshirt');
// the simulated proxies: the same shirt at up to three resolutions (the "quality" menu top right, or ?proxy=low|med|high)
const simMeshes = { low: meshesOf('tshirt_sim_low')[0], med: meshesOf('tshirt_sim')[0], high: meshesOf('tshirt_sim_high')[0] };
for (const k of Object.keys(simMeshes)) if (!simMeshes[k]) delete simMeshes[k];
if (!body || !shirtPieces.length || !simMeshes.med) throw new Error('character.glb: expected Alpha_Surface, tshirt and tshirt_sim');
root.traverse((o) => { if (o.isSkinnedMesh) { o.castShadow = o.receiveShadow = true; o.frustumCulled = false; } });
for (const m of Object.values(simMeshes)) m.visible = false;
for (const m of shirtPieces) m.material.side = THREE.DoubleSide;
// Shirt thickness, drawing side: the shirt material pushes every vertex outward along its normal by uInflate metres
// (= P.shirtThickness), after skinning, in view space (so it is in world units for both the GPU-skinned shirt and the
// rebuilt one, which share these materials). The physics side is in Cloth.step (self-collision distance).
const shirtInflateU = { value: P.shirtThickness }, shirtDepthBiasU = { value: V.depthBiasMm / 1000 };
for (const mat of new Set(shirtPieces.map((m) => m.material))) {
  mat.onBeforeCompile = (sh) => {
    sh.uniforms.uInflate = shirtInflateU;
    sh.uniforms.uDepthBias = shirtDepthBiasU;
    sh.vertexShader = 'uniform float uInflate;\nuniform float uDepthBias;\n' + sh.vertexShader.replace('#include <project_vertex>', `#include <project_vertex>
      mvPosition.xyz += normalize((modelViewMatrix * vec4(objectNormal, 0.0)).xyz) * uInflate;
      mvPosition.xyz *= max(0.0, 1.0 - uDepthBias / length(mvPosition.xyz)); // toward the camera along the view ray
      gl_Position = projectionMatrix * mvPosition;`);
  };
  mat.customProgramCacheKey = () => 'shirtInflate';
}
root.updateMatrixWorld(true); // rest pose (nothing animated yet)

const bones = body.skeleton.bones;
const hipsBone = bones.find((b) => boneKey(b.name) === 'hips');

// ------------------------------------------------------------------ simulation data
// proxy: the low-poly tshirt_sim, the only simulated mesh. One per quality level, all made now, in the rest pose
// (their rest shapes are needed later, when the level is switched in the middle of an animation). `proxy` is the one
// in use; everything below that is derived from it (the `let`s) is rebuilt by setLevel when the level changes.
const makeProxy = (simMesh) => {
  const proxy = { name: 'proxy', skin: new Skinner(simMesh) };
  proxy.n = proxy.skin.n;
  proxy.tris = Uint32Array.from(simMesh.geometry.index.array);
  proxy.pin = attrToArray(simMesh.geometry.attributes._pin);
  proxy.rest = proxy.skin.update(new Float32Array(3 * proxy.n));
  return proxy;
};
const proxies = Object.fromEntries(Object.entries(simMeshes).map(([k, m]) => [k, makeProxy(m)]));
// (the starting quality: ?proxy=, else 'low' on a phone (the cheapest t-shirt collision detail), else 'med')
let level = proxies[params.get('proxy')] ? params.get('proxy') : isPhone && proxies.low ? 'low' : 'med';
let proxy = proxies[level];

// the detailed (render) shirt: its 4 GLB pieces welded back into one mesh; it is never simulated, only rebuilt from
// the proxy every frame (binding below). Its rest positions are needed for the binding and the body-shrink mask.
const pieceData = shirtPieces.map((m) => ({
  pos: attrToArray(m.geometry.attributes.position), index: m.geometry.index.array,
  joints: attrToArray(m.geometry.attributes.skinIndex), weights: attrToArray(m.geometry.attributes.skinWeight),
}));
const W = weldPieces(pieceData);
const det = { n: W.n };
{
  const pos = new Float32Array(3 * W.n), J = new Uint16Array(4 * W.n), Wt = new Float32Array(4 * W.n);
  for (let i = 0; i < W.n; i++) {
    const pd = pieceData[W.src[2 * i]], v = W.src[2 * i + 1];
    for (let c = 0; c < 3; c++) pos[3 * i + c] = pd.pos[3 * v + c];
    for (let c = 0; c < 4; c++) { J[4 * i + c] = pd.joints[4 * v + c]; Wt[4 * i + c] = pd.weights[4 * v + c]; }
  }
  det.rest = new Skinner(shirtPieces[0], { positions: pos, joints: J, weights: Wt }).update(new Float32Array(3 * W.n));
}

// ---- Animation Driven pin map, computed on the proxy (distances measured ALONG the shirt, smootherstep fades):
// 'collar': a band along the neck opening, pinSize · 3 cm wide, fading out over pinFade onto the chest, back and
//   shoulders.
// 'shoulders + collar', built from the painted _pin map:
//   · shoulders: the painted fully-pinned core (a band over the top of each shoulder) is grown or shrunk by
//     (pinSize − 1) · 6 cm and faded out over pinFade, with distances measured ALONG the shirt (shortest path over the
//     proxy's edges, so the fade follows the cloth and never jumps across the armpit), smootherstep shaped (flat at
//     both ends: no visible edge where it starts or ends)
//   · neckline: half-strength ring around the neck, faded out over half of pinFade
const bindBone = (k) => {
  const sk = body.skeleton, i = sk.bones.findIndex((b) => boneKey(b.name) === k);
  return new THREE.Vector3().setFromMatrixPosition(new THREE.Matrix4().copy(sk.boneInverses[i]).invert());
};
const NECK = bindBone('neck');
const buildProxyEdges = () => { // adjacency with edge lengths (rest shape): [neighbour, length, neighbour, length, ...]
  const adj = Array.from({ length: proxy.n }, () => []), R = proxy.rest, seen = new Set(), T = proxy.tris, n = proxy.n;
  for (let t = 0; t < T.length; t += 3)
    for (let k = 0; k < 3; k++) {
      const a = T[t + k], b = T[t + ((k + 1) % 3)], key = a < b ? a * n + b : b * n + a;
      if (a === b || seen.has(key)) continue;
      seen.add(key);
      const l = Math.hypot(R[3 * a] - R[3 * b], R[3 * a + 1] - R[3 * b + 1], R[3 * a + 2] - R[3 * b + 2]);
      adj[a].push(b, l); adj[b].push(a, l);
    }
  return adj;
};
let proxyEdges = buildProxyEdges();
function surfaceDistance(seed) { // multi-source shortest paths over the proxy's edges (seed: array, 1 = source)
  const n = proxy.n, d = new Float64Array(n).fill(Infinity), heap = [];
  const push = (v, dv) => {
    heap.push([dv, v]);
    for (let i = heap.length - 1; i > 0;) { const j = (i - 1) >> 1; if (heap[j][0] <= heap[i][0]) break; [heap[i], heap[j]] = [heap[j], heap[i]]; i = j; }
  };
  const pop = () => {
    const top = heap[0], last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      for (let i = 0; ;) {
        const l = 2 * i + 1, r = l + 1; let m = i;
        if (l < heap.length && heap[l][0] < heap[m][0]) m = l;
        if (r < heap.length && heap[r][0] < heap[m][0]) m = r;
        if (m === i) break;
        [heap[i], heap[m]] = [heap[m], heap[i]]; i = m;
      }
    }
    return top;
  };
  for (let v = 0; v < n; v++) if (seed[v]) { d[v] = 0; push(v, 0); }
  while (heap.length) {
    const [dv, v] = pop();
    if (dv > d[v]) continue;
    const a = proxyEdges[v];
    for (let k = 0; k < a.length; k += 2) { const w = a[k], nd = dv + a[k + 1]; if (nd < d[w]) { d[w] = nd; push(w, nd); } }
  }
  return d;
}
// signed distance along the shirt to the edge of the painted core (< 0 inside it), computed once
const buildCoreDist = () => {
  const core = Array.from(proxy.pin, (v) => (v >= 0.999 ? 1 : 0)), rest = core.map((c) => 1 - c);
  const dOut = surfaceDistance(core), dIn = surfaceDistance(rest);
  return Float64Array.from(dOut, (d, i) => (core[i] ? -dIn[i] : d));
};
let coreDist = buildCoreDist();
const smoother = (x) => { const t = Math.min(1, Math.max(0, x)); return t * t * t * (t * (6 * t - 15) + 10); };
let coreDepth = -Math.min(...coreDist); // how far the deepest point of the painted core is from its edge
// distance along the shirt from the neck opening: the proxy's boundary loop closest to the neck joint
const buildNeckDist = () => {
  const n = proxy.n, T = proxy.tris, cnt = new Map();
  for (let t = 0; t < T.length; t += 3)
    for (let k = 0; k < 3; k++) {
      const a = T[t + k], b = T[t + ((k + 1) % 3)], key = a < b ? a * n + b : b * n + a;
      cnt.set(key, (cnt.get(key) || 0) + 1);
    }
  const badj = new Map(); // boundary edges -> loops
  for (const [key, c] of cnt) {
    if (c !== 1) continue;
    const a = Math.floor(key / n), b = key % n;
    (badj.get(a) || badj.set(a, []).get(a)).push(b); (badj.get(b) || badj.set(b, []).get(b)).push(a);
  }
  const seen = new Set(), R = proxy.rest; let best = null, bestD = Infinity;
  for (const s0 of badj.keys()) {
    if (seen.has(s0)) continue;
    const loop = [], st = [s0]; seen.add(s0);
    while (st.length) { const v = st.pop(); loop.push(v); for (const w of badj.get(v)) if (!seen.has(w)) { seen.add(w); st.push(w); } }
    let x = 0, y = 0, z = 0; for (const v of loop) { x += R[3 * v]; y += R[3 * v + 1]; z += R[3 * v + 2]; }
    const d = Math.hypot(x / loop.length - NECK.x, y / loop.length - NECK.y, z / loop.length - NECK.z);
    if (d < bestD) { bestD = d; best = loop; }
  }
  const seed = new Uint8Array(n); for (const v of best) seed[v] = 1;
  return surfaceDistance(seed);
};
let neckDist = buildNeckDist();
function drivenPinMap() {
  const n = proxy.n, R = proxy.rest, pin = new Float32Array(n), s = D.pinSize, fade = Math.max(1e-3, D.pinFade);
  if (!D.pinOn || s <= 0) return pin; // pins off, or size 0: no pins at all
  if (D.pinArea === 'collar') {
    // fully pinned band pinSize · 3 cm wide from the neck edge; near 0 the whole band also fades in (no jump at 0)
    const width = s * 0.03, amp = Math.min(1, s / 0.25);
    for (let i = 0; i < n; i++) pin[i] = amp * (1 - smoother((neckDist[i] - width) / fade));
    return pin;
  }
  // edge offset: above 1 the core grows by 6 cm per unit; below 1 it shrinks so that at 0 even its deepest point is a
  // whole fade away from the edge (nothing left)
  const grow = s >= 1 ? (s - 1) * 0.06 : (s - 1) * (coreDepth + fade);
  const collarStrength = 0.5 * Math.min(1, s); // the collar ring fades out with the size too
  for (let i = 0; i < n; i++) {
    const shoulder = 1 - smoother((coreDist[i] - grow) / fade);
    const dn = Math.hypot(R[3 * i] - NECK.x, R[3 * i + 1] - NECK.y, R[3 * i + 2] - NECK.z);
    const collar = collarStrength * (1 - smoother((dn - 0.125) / (0.5 * fade)));
    pin[i] = Math.max(shoulder, collar);
  }
  return pin;
}

// Sleeve hold. With the pins only at the collar the sleeves can slide down past the elbow; a bending arm then pulls the
// sleeve opening wide open (its edges stretched 5x), and since only cloth vertices collide, the arm slips out between
// two of them: the arm "breaks out" of its sleeve, for good in a clip that never restarts the cloth. So the sleeve
// hems get a short leash to their skinned place, shorter than the gap between sleeve and arm (about 6 cm), which
// means no hem vertex can get to the other side of the arm: the ring stays round it. The same leash holds the whole
// length of the sleeve (the arm can go through the sleeve wall higher up in the same way), up to SLEEVE_LEN from the
// hem, and from there grows smoothly to the normal max distance over SLEEVE_FADE, onto the shoulder.
const SLEEVE_LEN = 0.15, SLEEVE_FADE = 0.1;
const buildSleeveDist = () => { // distance along the shirt from the sleeve openings (boundary loops out on the arms)
  const n = proxy.n, T = proxy.tris, R = proxy.rest, count = new Map();
  for (let t = 0; t < T.length; t += 3)
    for (let k = 0; k < 3; k++) { const a = T[t + k], b = T[t + ((k + 1) % 3)], key = a < b ? a * n + b : b * n + a; count.set(key, (count.get(key) || 0) + 1); }
  let cx = 0;
  for (let i = 0; i < n; i++) cx += R[3 * i] / n;
  const seed = new Uint8Array(n);
  for (const [key, c] of count) if (c === 1) for (const v of [Math.floor(key / n), key % n]) if (Math.abs(R[3 * v] - cx) > 0.3) seed[v] = 1; // collar and hem are near the middle
  return surfaceDistance(seed);
};
let sleeveDist = buildSleeveDist();
function sleeveCap() { // per-vertex max distance (m) for the Animation Driven cloth, or null when the hold is off
  if (!(D.sleeveHold > 0)) return null;
  const cap = new Float32Array(proxy.n);
  for (let i = 0; i < proxy.n; i++) cap[i] = D.sleeveHold + Math.max(0, D.maxDistance - D.sleeveHold) * smoother((sleeveDist[i] - SLEEVE_LEN) / SLEEVE_FADE);
  return cap;
}

// the two simulations, both on the proxy. Each keeps its own cloth and its own skinned-pose buffers.
const sim = (name, pin) => ({
  name, pin, cloth: new Cloth({ rest: proxy.rest, tris: proxy.tris, pin }), needsReset: true,
  cand: HullCollider.candidates(proxy.n),
  tPrev: new Float32Array(3 * proxy.n), tCur: new Float32Array(3 * proxy.n), tNrm: new Float32Array(3 * proxy.n),
});
// Modelled fit, simulation side: how much closer than the body gap each proxy vertex may sit = how much closer it was
// modelled (proxy.restOut: its distance outside the collision hulls in the rest pose), scaled by its pin value: the
// held cloth keeps the modelled fit, free cloth (which can slide to where the hull lies right on the skin) does not.
function fitAllow(pin) {
  const ro = proxy.restOut;
  if (!ro || V.restFit !== 'on') return null;
  const a = new Float32Array(proxy.n);
  let any = false;
  for (let i = 0; i < proxy.n; i++) { a[i] = Math.min(FIT_MAX, Math.max(0, D.bodyGap - ro[i]) * pin[i]); if (a[i] > 0) any = true; }
  return any ? a : null;
}
const makeSims = () => {
  const s = {
    driven: sim('Cloth', drivenPinMap()), // pinned around the shoulders and collar, held near the skinned pose
  };
  s.driven.cap = sleeveCap();
  s.driven.allow = fitAllow(s.driven.pin);
  return s;
};
let sims = makeSims();
// pin size / fade changed: new pin map, cloth rebuilt (pinned vertices and constraint lists depend on it), state kept
function rebuildDrivenPins() {
  const s = sims.driven, old = s.cloth;
  s.pin = drivenPinMap();
  s.cloth = new Cloth({ rest: proxy.rest, tris: proxy.tris, pin: s.pin });
  s.cloth.p.set(old.p); s.cloth.prev.set(old.prev); s.cloth.v.set(old.v);
  s.allow = fitAllow(s.pin);
  detFit = buildDetFit();
  updatePinColors();
}

// binding: detailed shirt <- proxy (built once in the rest pose)
const detPos = new Float32Array(3 * W.n), detNrm = new Float32Array(3 * W.n);
function buildBinding() {
  const t0 = performance.now();
  const proxyNrm = computeNormals(proxy.rest, proxy.tris, new Float32Array(3 * proxy.n));
  const binding = bindToProxy(det.rest, proxy.rest, proxy.tris, proxyNrm);
  applyBinding(binding, proxy.rest, proxyNrm, proxy.tris, detPos);
  let bindErr = 0;
  for (let k = 0; k < detPos.length; k++) bindErr = Math.max(bindErr, Math.abs(detPos[k] - det.rest[k]));
  console.log(`binding (${level}): ${W.n} verts -> ${proxy.tris.length / 3} proxy tris in ${(performance.now() - t0).toFixed(0)} ms, rest error ${(bindErr * 1000).toFixed(3)} mm`);
  return binding;
}
let binding = buildBinding();
let t0 = performance.now();

// skinner of the body mesh: supplies the per-bone matrices that move the collision hulls
const bodySkin = new Skinner(body);

// body surface collider
const bodyCol = new HullCollider(hullData, bodySkin); // convex hulls of the body shells, rigid per bone
t0 = performance.now();
{
  // skin vertices the hulls must keep containing when the body bends: those within 15 cm of the shirt's rest box
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], R = proxy.rest;
  for (let k = 0; k < R.length; k++) { lo[k % 3] = Math.min(lo[k % 3], R[k] - 0.15); hi[k % 3] = Math.max(hi[k % 3], R[k] + 0.15); }
  bodyCol.bindSkin([body, ...meshesOf('Alpha_Joints')], lo, hi);
}
console.log(`hull skin fit: ${bodyCol.skinVerts} bending skin verts tracked, in ${(performance.now() - t0).toFixed(0)} ms`);
// modelled fit: how far outside the collision hulls every proxy / drawn-shirt vertex sits in the rest pose (< 0: inside)
for (const p of Object.values(proxies)) p.restOut = bodyCol.restOutside(p.rest);
const detRestOut = bodyCol.restOutside(det.rest);
sims.driven.allow = fitAllow(sims.driven.pin);


// ------------------------------------------------------------------ render meshes for the simulated cloth
const dynGeo = (n, index) => {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * n), 3).setUsage(THREE.DynamicDrawUsage));
  g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(3 * n), 3).setUsage(THREE.DynamicDrawUsage));
  g.setIndex(index);
  return g;
};
const wireMat = new THREE.MeshBasicMaterial({ color: 0x10131c, wireframe: true, transparent: true, opacity: 0.45 });
const shadowed = (m) => { m.castShadow = m.receiveShadow = true; m.frustumCulled = false; return m; };

function makeProxyMeshes(proxy) { // the proxy's own debug views (shaded, wire, pin map)
proxy.geo = dynGeo(proxy.n, new THREE.BufferAttribute(proxy.tris, 1));
proxy.mesh = shadowed(new THREE.Mesh(proxy.geo, new THREE.MeshStandardMaterial({ color: 0xd8dde8, roughness: 0.85, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })));
proxy.wire = new THREE.Mesh(proxy.geo, wireMat);
proxy.wire.frustumCulled = false;
proxy.nrm = new Float32Array(3 * proxy.n);
// pin map view: the proxy coloured by its pin value (grey = free -> orange = follows the bones)
proxy.geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(3 * proxy.n), 3));
proxy.pinMesh = shadowed(new THREE.Mesh(proxy.geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })));
scene.add(proxy.mesh, proxy.wire, proxy.pinMesh);
}
makeProxyMeshes(proxy);
function updatePinColors() {
  const pin = sims[mode]?.pin || sims.driven.pin, col = proxy.geo.attributes.color;
  // grey (free) -> yellow (half) -> orange (fully pinned)
  const C0 = [0.3, 0.33, 0.4], C1 = [0.95, 0.75, 0.12], C2 = [0.95, 0.22, 0.02];
  for (let i = 0; i < proxy.n; i++) {
    const t = pin[i], a = t < 0.5 ? C0 : C1, b = t < 0.5 ? C1 : C2, u = t < 0.5 ? t * 2 : t * 2 - 1;
    col.setXYZ(i, a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u);
  }
  col.needsUpdate = true;
}

// one dynamic mesh per detailed piece, sharing the piece's material, uvs and index
const dyn = shirtPieces.map((m) => {
  const g = dynGeo(m.geometry.attributes.position.count, m.geometry.index);
  g.setAttribute('uv', m.geometry.attributes.uv);
  const mesh = shadowed(new THREE.Mesh(g, m.material));
  scene.add(mesh);
  return { g, mesh };
});
function writePieces(pos, nrm) {
  dyn.forEach((d, pi) => {
    const map = W.map[pi], P_ = d.g.attributes.position, N_ = d.g.attributes.normal, pa = P_.array, na = N_.array;
    for (let i = 0; i < map.length; i++) {
      const k = 3 * map[i];
      pa[3 * i] = pos[k]; pa[3 * i + 1] = pos[k + 1]; pa[3 * i + 2] = pos[k + 2];
      na[3 * i] = nrm[k]; na[3 * i + 1] = nrm[k + 1]; na[3 * i + 2] = nrm[k + 2];
    }
    P_.needsUpdate = N_.needsUpdate = true;
  });
}

// hull debug view: each convex hull drawn in its body-local space and moved with its bone's matrix
const hullGroup = new THREE.Group();
hullGroup.visible = params.get('hulls') === 'on'; // off by default (?hulls=on shows them)
scene.add(hullGroup);
// drawn on top of everything (no depth test), so the colliders can be seen through the shirt
const hullMat = new THREE.MeshBasicMaterial({ color: 0x35e0ff, wireframe: true, transparent: true, opacity: 0.55, depthTest: false, depthWrite: false });
const hullMeshes = bodyCol.hulls.map((h) => {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(h.verts.flat(), 3));
  g.setIndex(h.faces.flat());
  const m = new THREE.Mesh(g, hullMat);
  m.matrixAutoUpdate = false; m.frustumCulled = false; m.renderOrder = 10;
  hullGroup.add(m);
  return m;
});
function updateHullMeshes() {
  if (!hullGroup.visible) return;
  if (mode === 'skinned') bodyCol.update(); // the sims update it themselves
  const A = bodyCol.A;
  hullMeshes.forEach((m, q) => {
    const o = 12 * q;
    m.matrix.set(A[o], A[o + 3], A[o + 6], A[o + 9], A[o + 1], A[o + 4], A[o + 7], A[o + 10], A[o + 2], A[o + 5], A[o + 8], A[o + 11], 0, 0, 0, 1);
    m.matrixWorldNeedsUpdate = true;
  });
}

// ------------------------------------------------------------------ animation (looped)
// The exported clips have their first key at 1/30 s (Blender frame 1), not at 0. The player holds the first pose until
// that key, so at every loop the body stood still for 1/30 s of clip time (a visible hitch in a clip whose last pose
// is its first). Shift every clip so that it starts at 0; its length shrinks by the same amount.
for (const clip of gltf.animations) {
  let first = Infinity;
  for (const t of clip.tracks) first = Math.min(first, t.times[0]);
  if (first > 1e-6 && first < Infinity) {
    // (the loader hands the same time array to every track that shares it: shift each array once)
    for (const times of new Set(clip.tracks.map((t) => t.times))) for (let i = 0; i < times.length; i++) times[i] -= first;
    clip.resetDuration();
  }
}
const mixer = new THREE.AnimationMixer(root);
const actions = Object.fromEntries(gltf.animations.map((c) => [c.name, mixer.clipAction(c).setLoop(THREE.LoopRepeat, Infinity)]));
const animNames = Object.keys(actions);
// Which clips loop seamlessly: the pose at the end is the pose at the start (every track's last key equals its first:
// positions within 2 cm, rotations within 3 degrees). Those run on through the loop; a clip that jumps back (it
// travels, or ends in another pose) restarts the cloth at each loop.
const seamless = Object.fromEntries(gltf.animations.map((c) => {
  let dPos = 0, dRot = 0;
  for (const t of c.tracks) {
    const k = t.getValueSize(), v = t.values, e = v.length - k;
    if (t.name.endsWith('.quaternion')) {
      const dot = Math.abs(v[0] * v[e] + v[1] * v[e + 1] + v[2] * v[e + 2] + v[3] * v[e + 3]);
      dRot = Math.max(dRot, (2 * Math.acos(Math.min(1, dot)) * 180) / Math.PI);
    } else if (t.name.endsWith('.position')) dPos = Math.max(dPos, Math.hypot(v[0] - v[e], v[1] - v[e + 1], v[2] - v[e + 2]) * root.getObjectByName(t.name.split('.')[0]).getWorldScale(new THREE.Vector3()).x);
  }
  console.log(`clip ${c.name}: end vs start ${(dPos * 100).toFixed(1)} cm, ${dRot.toFixed(1)} deg -> ${dPos < 0.02 && dRot < 3 ? 'seamless loop' : 'restarts the cloth each loop'}`);
  return [c.name, dPos < 0.02 && dRot < 3];
}));
let curAction = null, curAnim = 'rest pose';
function playAnim(name, fade = A.fade) {
  curAnim = name;
  const a = actions[name] || null;
  if (a === curAction) return;
  if (a) a.reset().setEffectiveWeight(1).fadeIn(fade).play();
  curAction?.fadeOut(fade); // fading everything out blends back to the rest pose
  curAction = a;
}

// ------------------------------------------------------------------ modes
let mode = 'driven'; // 'skinned' | 'driven' | 'free'
function updateVisibility() {
  const simd = mode !== 'skinned', d = V.display;
  for (const m of shirtPieces) m.visible = !simd;
  // with a wire overlay, push the shaded shirt back in depth so the (nearly coplanar) wires draw on top
  for (const m of shirtPieces) Object.assign(m.material, { polygonOffset: simd && d === 'proxy wire + shirt', polygonOffsetFactor: 2, polygonOffsetUnits: 8 });
  dyn.forEach((x) => { x.mesh.visible = simd && d !== 'proxy' && d !== 'pin map'; });
  proxy.mesh.visible = simd && d === 'proxy';
  proxy.pinMesh.visible = simd && d === 'pin map';
  proxy.wire.visible = simd && d !== 'shirt' && d !== 'pin map';
  if (d === 'pin map') updatePinColors();
}

// ------------------------------------------------------------------ simulation step
let pushed = 0;
// neighbours of every vertex of the drawn (welded) shirt, for the normal smoothing
const detNb = (() => {
  const sets = Array.from({ length: W.n }, () => new Set()), T = W.tris;
  for (let t = 0; t < T.length; t += 3) { const a = T[t], b = T[t + 1], c = T[t + 2]; sets[a].add(b).add(c); sets[b].add(a).add(c); sets[c].add(a).add(b); }
  const start = new Int32Array(W.n + 1), list = [];
  sets.forEach((st, i) => { for (const j of st) list.push(j); start[i + 1] = list.length; });
  return { start, list: Int32Array.from(list), tmp: new Float32Array(3 * W.n) };
})();
function smoothNormals(N, passes) {
  const { start, list, tmp } = detNb, n = W.n;
  for (let p = 0; p < passes; p++) {
    for (let i = 0; i < n; i++) {
      let x = N[3 * i], y = N[3 * i + 1], z = N[3 * i + 2];
      for (let e = start[i], e1 = start[i + 1]; e < e1; e++) { const j = 3 * list[e]; x += N[j]; y += N[j + 1]; z += N[j + 2]; }
      const l = 1 / (Math.sqrt(x * x + y * y + z * z) || 1);
      tmp[3 * i] = x * l; tmp[3 * i + 1] = y * l; tmp[3 * i + 2] = z * l;
    }
    N.set(tmp);
  }
}
// drawn-shirt vertex -> the proxy vertex it hangs closest to (largest barycentric weight in its bound triangle): the
// drawn vertex uses that proxy vertex's candidate hulls for the drawing-only push-out
function buildDetOwner() {
  const detOwner = new Int32Array(W.n);
  for (let i = 0; i < W.n; i++) {
    const t = 3 * binding.tri[i], u = binding.bary[3 * i], v = binding.bary[3 * i + 1], w = binding.bary[3 * i + 2];
    detOwner[i] = proxy.tris[t + (u >= v && u >= w ? 0 : v >= w ? 1 : 2)];
  }
  return detOwner;
}
let detOwner = buildDetOwner();
// modelled fit, drawing side: how held each drawn vertex is = the pin value of the proxy under it (0..1)
function buildDetFit() {
  const pin = sims.driven.pin, T = proxy.tris, B = binding.bary, f = new Float32Array(W.n);
  for (let i = 0; i < W.n; i++) {
    const t = 3 * binding.tri[i];
    f[i] = Math.min(1, Math.max(0, pin[T[t]] * B[3 * i] + pin[T[t + 1]] * B[3 * i + 1] + pin[T[t + 2]] * B[3 * i + 2]));
  }
  return f;
}
let detFit = buildDetFit();
// Quality level: switch the simulated proxy. What depends on the proxy (its edges, the distances along it, the binding
// of the drawn shirt) is built the first time a level is used and kept, so switching back is instant. The cloth itself
// always starts afresh on the new mesh, with the pin map and sleeve hold of the current settings.
const levelCache = { [level]: { proxy, proxyEdges, coreDist, coreDepth, neckDist, sleeveDist, binding, detOwner } };
function setLevel(name) {
  if (!proxies[name] || name === level) return;
  proxy.mesh.visible = proxy.wire.visible = proxy.pinMesh.visible = false;
  level = name;
  if (levelCache[name]) ({ proxy, proxyEdges, coreDist, coreDepth, neckDist, sleeveDist, binding, detOwner } = levelCache[name]);
  else {
    // (in this order: each step uses the ones before it through the variables above)
    proxy = proxies[name];
    proxyEdges = buildProxyEdges();
    coreDist = buildCoreDist(); coreDepth = -Math.min(...coreDist);
    neckDist = buildNeckDist(); sleeveDist = buildSleeveDist();
    binding = buildBinding();
    detOwner = buildDetOwner();
    makeProxyMeshes(proxy);
    levelCache[name] = { proxy, proxyEdges, coreDist, coreDepth, neckDist, sleeveDist, binding, detOwner };
  }
  _camBuf = new Float32Array(3 * proxy.n);
  sims = makeSims(); // (new cloths: they start from the skinned shirt on their first step)
  detFit = buildDetFit();
  updateVisibility();
}
let clothMs = 0, bindMs = 0, resets = 0, simAcc = 0, lastSubsteps = 0;
// One frame of either simulation.
// Animation Driven: the cloth follows the skinned proxy (attachment, max distance, backstop).
// Free Form: the skinned pose is only used as the start shape.
// Both restart from the skinned shirt on mode switch / reset, and on every loop of a clip that does not loop
// seamlessly (tick sets needsReset; see `seamless`).
// Both: a pose jump the cloth cannot follow (clip switched without a blend) snaps it to the skinned pose.
// Fixed substep: every substep is exactly 1 / (60 · substeps) s of ANIMATION time, on any monitor and at any playback
// speed. A frame runs as many whole substeps as fit in the animation time that passed (plus what was left over last
// frame); the remainder waits for the next frame. So a 60 Hz and a 144 Hz display run the very same substeps; the
// cloth trails the body by less than one substep (< 3 ms). Slider value = substeps per 1/60 s of animation.
const PS = {};
function simulate(dt) {
  if (mode === 'skinned') return;
  const s = sims[mode], c = s.cloth, free = mode === 'free', M = free ? F : D;
  const h = 1 / (60 * M.substeps);
  simAcc += dt;
  const n = Math.floor(simAcc / h + 1e-9);
  lastSubsteps = n;
  // less than one substep of animation time so far: nothing to simulate yet (the poses stay where the last step left
  // them, so the next step blends from there)
  if (n === 0 && !s.needsReset) return;
  simAcc -= n * h;
  bodyCol.update();
  [s.tPrev, s.tCur] = [s.tCur, s.tPrev];
  proxy.skin.update(s.tCur);
  if (!free) computeNormals(s.tCur, proxy.tris, s.tNrm);
  let jump = 0;
  if (!s.needsReset) {
    const a = s.tCur, b = s.tPrev;
    for (let k = 0; k < a.length; k += 3) jump = Math.max(jump, Math.abs(a[k] - b[k]) + Math.abs(a[k + 1] - b[k + 1]) + Math.abs(a[k + 2] - b[k + 2]));
  }
  if (s.needsReset || jump > Math.max(0.5, 15 * n * h)) {
    c.reset(s.tCur); s.tPrev.set(s.tCur); bodyCol.snap(); s.needsReset = false; resets++;
  }
  if (n === 0) return; // (reset only)
  Object.assign(PS, P, D, { substeps: n });
  const t = performance.now();
  bodyCol.prepare(c.p, s.cand, 0.06, P.hullSelect !== 'all in range');
  c.step(n * h, free ? null : s, PS, { col: bodyCol, cand: s.cand, thickness: M.bodyGap, friction: M.bodyFriction, allow: free ? null : s.allow });
  clothMs = performance.now() - t;
}

// the cloth currently simulated (or null in skinned mode)
const activeCloth = () => sims[mode]?.cloth || null;

function output() {
  const t = performance.now(), c = activeCloth(), d = V.display;
  if (!c) return;
  const p = c.p;
  computeNormals(p, proxy.tris, proxy.nrm);
  if (d !== 'shirt') { proxy.geo.attributes.position.array.set(p); proxy.geo.attributes.normal.array.set(proxy.nrm); proxy.geo.attributes.position.needsUpdate = proxy.geo.attributes.normal.needsUpdate = true; }
  if (d === 'shirt' || d === 'proxy wire + shirt') {
    applyBinding(binding, p, proxy.nrm, proxy.tris, detPos);
    const fit = V.restFit === 'on' && mode === 'driven';
    pushed = V.shirtPush === 'on' ? bodyCol.pushOut(detPos, detOwner, sims[mode].cand, Math.max(V.pushGapMm / 1000, (mode === 'free' ? F : D).bodyGap), fit ? detRestOut : null, detFit) : 0;
    computeNormals(detPos, W.tris, detNrm);
    if (V.normalSmooth > 0) smoothNormals(detNrm, V.normalSmooth);
    writePieces(detPos, detNrm);
  }
  bindMs = performance.now() - t;
}

// ------------------------------------------------------------------ camera (follows the character)
let follow = true;
const followBtn = document.getElementById('follow');
followBtn.onclick = () => { follow = !follow; followBtn.classList.toggle('on', follow); };
document.getElementById('resetCloth').onclick = () => { for (const s of Object.values(sims)) s.needsReset = true; };
// quality menu: which proxy is simulated
const qualitySel = document.getElementById('quality');
for (const k of ['low', 'med', 'high']) if (proxies[k]) qualitySel.add(new Option(k, k, k === level, k === level));
qualitySel.title = 'Cloth quality: vertices of the simulated shirt (' + Object.keys(proxies).map((k) => `${k} ${proxies[k].n.toLocaleString()}`).join(', ') + '). Lower is faster';
qualitySel.onchange = () => { setLevel(qualitySel.value); qualitySel.blur(); };
const _h = new THREE.Vector3(), _delta = new THREE.Vector3();
// Landscape: the camera follows the hips at a fixed height (the whole character stays in frame).
// Portrait (phone held upright: the view is narrow sideways): the camera follows the SHIRT instead and backs off as far
// as needed for the whole shirt to fit the narrow side, in every pose: a sphere around the shirt as it is drawn now
// (plus however far the camera target is still trailing it) has to fit inside the horizontal view angle.
let _camBuf = new Float32Array(3 * proxy.n);
const _dir = new THREE.Vector3();
let shirtRadius = 0.6;
function shirtCentre(out) { // centre of the shirt's bounding box now -> out; shirtRadius = farthest vertex from it
  const p = activeCloth()?.p || proxy.skin.update(_camBuf);
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let k = 0; k < p.length; k += 3) {
    const x = p[k], y = p[k + 1], z = p[k + 2];
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z;
  }
  out.set((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
  let r2 = 0;
  for (let k = 0; k < p.length; k += 3) { const dx = p[k] - out.x, dy = p[k + 1] - out.y, dz = p[k + 2] - out.z, d = dx * dx + dy * dy + dz * dz; if (d > r2) r2 = d; }
  shirtRadius = Math.sqrt(r2);
  return out;
}
let wasPortrait = false;
let baseDist = 0; // the camera distance the user chose (set below, updated when they zoom); portrait never goes closer than the fit needs
// Portrait camera feel: both the look-at point and the distance move on critically damped springs (no sudden starts
// or stops), and the distance holds the largest recent need instead of pumping with every pose.
const CAM = {
  follow: 0.55, // s, how softly the look-at point trails the shirt
  slack: 0.3, // m, how far the shirt may drift from the look-at point before the follow tightens
  velocity: 0.2, // s, smoothing of the shirt's velocity that leads the look-at point
  zoomOut: 0.3, // s, backing off when the shirt needs more room
  zoomIn: 3, // s, easing back in afterwards
  margin: 1.22, // room kept around the shirt (1 = touching the screen edge)
  hold: 0.12, // m/s, how fast the held distance is let go again
};
const _tv = new THREE.Vector3(), _sv = new THREE.Vector3(), _last = new THREE.Vector3(); // look-at velocity; shirt velocity (smoothed); shirt centre last frame
let _zv = 0, _held = 0; // zoom velocity, held distance need
// critically damped spring toward a goal (the SmoothDamp of game engines): returns [value, velocity]
function damp(cur, goal, vel, time, dt) {
  const w = 2 / time, x = w * dt, e = 1 / (1 + x + 0.48 * x * x + 0.235 * x * x * x), c = cur - goal, t = (vel + w * c) * dt;
  return [goal + (c + t) * e, (vel - w * t) * e];
}
// The camera never follows up and down: the look-at point keeps a fixed height (landscape: 1.05 m; portrait: the
// middle of the shirt in the rest pose) and only moves sideways with the character. A jump or a crouch is covered by
// the portrait zoom (the whole shirt still has to fit), not by moving the camera.
const SHIRT_Y = (() => {
  let lo = Infinity, hi = -Infinity;
  const R = proxies.med.rest;
  for (let k = 1; k < R.length; k += 3) { if (R[k] < lo) lo = R[k]; if (R[k] > hi) hi = R[k]; }
  return (lo + hi) / 2;
})();
function followCam(dt, snap = false) {
  const portrait = camera.aspect < 1;
  if (portrait) { shirtCentre(_h); _h.y = SHIRT_Y; }
  else { hipsBone.getWorldPosition(_h); _h.y = 1.05; }
  if (wasPortrait && !portrait && baseDist > 0) { // turned to landscape: back to the user's own distance
    _dir.subVectors(camera.position, orbit.target);
    camera.position.copy(orbit.target).addScaledVector(_dir, baseDist / (_dir.length() || 1));
  }
  wasPortrait = portrait;
  if (follow || snap) {
    if (!portrait) {
      _delta.subVectors(_h, orbit.target).multiplyScalar(snap ? 1 : 1 - Math.exp(-4 * dt));
      orbit.target.add(_delta);
      camera.position.add(_delta);
    } else {
      // jump with the character when the clip loops back to its start (far away in one frame)
      if (_h.distanceTo(_last) > 0.6) snap = true;
      const T = orbit.target, ox = T.x, oy = T.y, oz = T.z;
      if (snap || !(dt > 0)) { T.copy(_h); _tv.set(0, 0, 0); _sv.set(0, 0, 0); }
      else {
        // the shirt's own (smoothed) velocity leads the goal, so steady travel leaves no lag: the spring then only
        // softens changes of direction and the small bobbing of the shirt's centre
        const k = 1 - Math.exp(-dt / CAM.velocity);
        _sv.x += ((_h.x - _last.x) / dt - _sv.x) * k; _sv.y += ((_h.y - _last.y) / dt - _sv.y) * k; _sv.z += ((_h.z - _last.z) / dt - _sv.z) * k;
        // soft while the shirt is near the look-at point, quicker the farther it gets away (a sudden burst of speed
        // is caught up with before it carries the shirt out of frame)
        const lag = _h.distanceTo(T) / CAM.slack, L = CAM.follow / (1 + lag * lag);
        let r = damp(T.x, _h.x + _sv.x * L, _tv.x, L, dt); T.x = r[0]; _tv.x = r[1];
        r = damp(T.y, _h.y + _sv.y * L, _tv.y, L, dt); T.y = r[0]; _tv.y = r[1];
        r = damp(T.z, _h.z + _sv.z * L, _tv.z, L, dt); T.z = r[0]; _tv.z = r[1];
      }
      _last.copy(_h);
      camera.position.x += T.x - ox; camera.position.y += T.y - oy; camera.position.z += T.z - oz;
      // room needed, exactly: for every shirt vertex, the camera distance at which it is still inside the horizontal
      // and the vertical view angle (its sideways / upward offset from the look-at point over the tangent of that
      // angle, minus how much farther than the look-at point it is), with the margin on the offsets
      _dir.subVectors(camera.position, T);
      const cur = _dir.length() || 1, fx = -_dir.x / cur, fy = -_dir.y / cur, fz = -_dir.z / cur; // view direction
      let rx = -fz, rz = fx; const rl = Math.hypot(rx, rz) || 1; rx /= rl; rz /= rl; // right = forward x up (up = +y)
      const ux = -rz * fy, uy = rz * fx - rx * fz, uz = rx * fy; // up = right x forward
      const tanV = Math.tan((camera.fov * Math.PI) / 360), iH = CAM.margin / (tanV * camera.aspect), iV = CAM.margin / tanV;
      const p = activeCloth()?.p || _camBuf;
      let need = 0;
      for (let k = 0; k < p.length; k += 3) {
        const dx = p[k] - T.x, dy = p[k + 1] - T.y, dz = p[k + 2] - T.z;
        const a = Math.abs(dx * rx + dz * rz) * iH, b = Math.abs(dx * ux + dy * uy + dz * uz) * iV, d = (a > b ? a : b) - (dx * fx + dy * fy + dz * fz);
        if (d > need) need = d;
      }
      // hold the largest need and let it go only slowly (also across the loops of a clip): after the first pass the
      // camera already stands far enough for the widest pose and hardly zooms at all
      _held = Math.max(need, _held - CAM.hold * dt);
      const want = Math.min(orbit.maxDistance, Math.max(baseDist, _held));
      let next = want;
      if (snap || !(dt > 0)) _zv = 0;
      else { const r = damp(cur, want, _zv, want > cur ? CAM.zoomOut : CAM.zoomIn, dt); next = r[0]; _zv = r[1]; }
      // zoom along the ground only, so the camera keeps its height while it backs off or comes closer
      const hl = Math.hypot(_dir.x, _dir.z);
      if (hl > 1e-6) {
        const hd = Math.sqrt(Math.max(next * next - _dir.y * _dir.y, 1e-6)) / hl;
        camera.position.set(T.x + _dir.x * hd, T.y + _dir.y, T.z + _dir.z * hd);
      } else camera.position.copy(T).addScaledVector(_dir, next / cur); // looking straight down
    }
  }
  sun.target.position.copy(orbit.target).setY(0.8);
  sun.position.copy(sun.target.position).add(SUN_OFFSET);
}
hipsBone.getWorldPosition(orbit.target).setY(1.05);
camera.position.copy(orbit.target).add(new THREE.Vector3(1.0, 0.3, 3.4));
orbit.update();
baseDist = camera.position.distanceTo(orbit.target);
orbit.addEventListener('end', () => { baseDist = camera.position.distanceTo(orbit.target); _zv = 0; }); // the user zoomed / orbited

// ------------------------------------------------------------------ panel
let panel = null;
const methods = [
  {
    id: 'driven', label: 'Limits & Visuals',
    desc: 'Where the shirt is pinned, how far it may move, and how it is drawn.',
    params: [
      { key: 'bodyGap', label: 'body gap m', min: 0, max: 0.03, step: 0.001, value: D.bodyGap, title: 'distance kept between the cloth and the body colliders' },
      { key: 'bodyFriction', label: 'body friction', min: 0, max: 1, step: 0.01, value: D.bodyFriction, title: 'kinetic μ: how much the body drags the cloth along' },
      { key: 'pinOn', label: 'pin', options: ['on', 'off'], value: D.pinOn ? 'on' : 'off', title: 'on = the collar is pinned to the body (the sliders below set how). off = no pins: nothing holds the shirt at the neck, only the max distance keeps it near the body' },
      { key: 'pinStiffness', label: 'pin stiffness', min: 0.01, max: 1e4, log: true, value: D.pinStiffness, title: 'XPBD attachment toward the skinned pose: compliance = 1 / (stiffness × pin²). Fully pinned vertices (pin = 1) always follow the bones; this only sets how hard the partly pinned ones are pulled' },
      { key: 'pinSize', label: 'pin area size', min: 0, max: 2, step: 0.05, value: D.pinSize, title: 'width of the fully pinned band along the neckline (1 = 3 cm, 2 = 6 cm); 0 = no pins at all' },
      { key: 'pinFade', label: 'pin fade m', min: 0.01, max: 0.25, step: 0.005, value: D.pinFade, title: 'distance along the shirt over which the pin fades smoothly from fully pinned to free' },
      { key: 'maxDistance', label: 'max distance m', min: 0, max: 2, step: 0.005, value: D.maxDistance, title: 'how far a vertex may move from its skinned position (× (1 − pin))' },
      { key: 'shirtThickness', label: 'shirt thickness m', min: 0, max: 0.02, step: 0.0005, value: P.shirtThickness, title: 'fabric thickness: the drawn shirt is pushed outward by this much (thicker look) and folded layers keep this much more distance in the simulation (self collision), so the thick shirt never sinks into itself' },
      { key: 'pushGapMm', label: 'push-out gap mm', min: 0, max: 10, step: 0.5, value: V.pushGapMm, title: 'drawing only: how far off the body collider surface the pushed shirt vertices are kept. The skin can lie right on that surface, so a few mm keeps the shirt clear of it' },
      { key: 'depthBiasMm', label: 'shirt depth bias mm', min: 0, max: 10, step: 0.5, value: V.depthBiasMm, title: 'drawing only: the shirt is drawn as if this many mm closer to the camera (same place on screen), which hides the last shallow intersections. Keep it small: too much can hide a hand right in front of the shirt' },
      { key: 'normalSmooth', label: 'normal smoothing', min: 0, max: 4, step: 1, value: V.normalSmooth, title: 'drawing only: how many times each shirt normal is averaged with its neighbours before drawing. Evens out millimetre bumps in the shading without moving the surface; 0 = off, more = smoother (big folds stay)' },
    ],
    apply: (all) => {
      // the last four are drawing settings (shirt thickness, V), the rest belong to the simulation (D)
      const { shirtThickness, pushGapMm, depthBiasMm, normalSmooth, ...v } = all;
      P.shirtThickness = shirtInflateU.value = shirtThickness; // (also the layer distance of the self collision)
      Object.assign(V, { pushGapMm, depthBiasMm, normalSmooth });
      shirtDepthBiasU.value = depthBiasMm / 1000;
      const pinOn = v.pinOn === 'on';
      const pinChanged = pinOn !== D.pinOn || v.pinSize !== D.pinSize || v.pinFade !== D.pinFade; // (the pin area is always the collar)
      Object.assign(D, v, { pinOn });
      if (pinChanged) rebuildDrivenPins();
      sims.driven.cap = sleeveCap();
      sims.driven.allow = fitAllow(sims.driven.pin);
    },
  },
];
const initialAnim = actions[params.get('anim')] ? params.get('anim') : actions.butterfly_twirl ? 'butterfly_twirl' : animNames[0];
// animation controls: their own box under the top-right buttons, visible whether or not the panel is open
document.getElementById('animbox').append(sliderGroup([
  { key: 'anim', label: 'animation', options: [...animNames, 'rest pose'], value: initialAnim, title: 'plays the chosen clip in a loop' },
  { key: 'speed', label: 'speed', min: 0, max: 1, step: 0.05, value: A.speed / SPEED_MAX, title: 'playback speed: 1 = normal, lower = slow motion, 0 = everything frozen. The cloth runs on the animation clock, so it reacts the same at any speed' },
  { key: 'shirtColor', label: 'tshirt color', color: true, value: V.shirtColor, title: 'colour of the shirt (tints its fabric texture)' },
], (key, v) => {
  if (key === 'anim') playAnim(v);
  else if (key === 'speed') { A.speed = v * SPEED_MAX; mixer.timeScale = A.speed; }
  else { V.shirtColor = v; for (const mat of new Set(shirtPieces.map((m) => m.material))) mat.color.set(v); }
}));
for (const mat of new Set(shirtPieces.map((m) => m.material))) mat.color.set(V.shirtColor); // the default tint
const sections = [
  {
    label: 'Cloth physics', desc: 'Changes apply live.',
    params: [
      { key: 'substeps', label: 'substeps', min: 1, max: 30, step: 1, value: D.substeps, title: 'simulation steps per 1/60 s of animation: more = stiffer, steadier cloth that sinks into the body less, at proportionally more cost' },
      { key: 'gravity', label: 'gravity', min: 0, max: 20, step: 0.1, value: P.gravity },
      { key: 'damping', label: 'damping /s', min: 0, max: 10, step: 0.05, value: P.damping },
      { key: 'stretchStiffness', label: 'stretch stiffness', min: 0, max: 1, step: 0.01, value: P.stretchStiffness, title: 'how hard the fabric resists stretching along its surface: 1 = the tuned cloth (barely stretches), 0 = very elastic' },
      { key: 'bendStiffness', label: 'bend stiffness', min: 0, max: 1, step: 0.01, value: P.bendStiffness, title: 'how hard the fabric resists folding: 1 = the tuned cloth (bigger, smoother folds), 0 = very soft (many small wrinkles, like silk)' },
      { key: 'selfCollide', label: 'self collision', options: ['on', 'off'], value: P.selfCollide ? 'on' : 'off', title: 'keep separate layers of the shirt (front/back, folds, sleeve walls) from passing through each other' },
      { key: 'selfThickness', label: 'self thickness m', min: 0.003, max: 0.03, step: 0.001, value: P.selfThickness, title: 'minimum distance kept between layers; pairs closer than 2x this at rest are ignored (same panel)' },
      { key: 'selfFriction', label: 'self friction', min: 0, max: 1, step: 0.01, value: P.selfFriction },
      { key: 'selfCompliance', label: 'self compliance', min: 1e-10, max: 1e-3, log: true, value: P.selfCompliance, title: 'XPBD compliance of the layer contact: tiny = rigid, larger = softer (layers can press closer)' },
    ],
    apply: (key, v) => {
      if (key === 'substeps') { D.substeps = v; return; }
      P[key] = key === 'selfCollide' ? v === 'on' : v;
      if (key === 'stretchStiffness') P.stretchCompliance = stiffnessToCompliance(v, STRETCH_C);
      if (key === 'bendStiffness') P.bendCompliance = stiffnessToCompliance(v, BEND_C);
    },
  },
  {
    label: 'View', desc: 'What is drawn; no effect on the physics.',
    params: [
      { key: 'display', label: 'cloth display', options: ['shirt', 'proxy', 'proxy wire + shirt', 'pin map'], value: V.display, title: 'shirt = the detailed shirt rebuilt from the simulated proxy; proxy = the simulated mesh itself; pin map = the proxy coloured by pin (orange = follows the bones, grey = free)' },
      { key: 'showHulls', label: 'show colliders', options: ['off', 'on'], value: hullGroup.visible ? 'on' : 'off', title: 'the convex body colliders the cloth collides with' },
    ],
    apply: (key, v) => {
      if (key === 'display') { V.display = v; updateVisibility(); }
      else if (key === 'showHulls') hullGroup.visible = v === 'on';
    },
  },
];
// ?mode= also accepts the old ids (proxy / high -> driven)
const startMode = 'driven'; // the only mode in the panel (the skinned-only and free-form cards were removed)
panel = createPanel({
  title: 'Cloth settings', methods, sections, initial: startMode,
  onSelect: (m) => {
    mode = m.id;
    if (sims[mode]) sims[mode].needsReset = true;
    updateVisibility();
  },
});
playAnim(initialAnim, 0);
mixer.timeScale = A.speed;

// ------------------------------------------------------------------ layout
const PANEL_W = 400;
function resize() {
  const w = innerWidth, h = innerHeight, docked = w >= 1000;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  // docked panel: shift the projection so the character is centred in the free space right of it
  if (docked) camera.setViewOffset(w, h, -PANEL_W / 2, 0, w, h); else camera.clearViewOffset();
  camera.updateProjectionMatrix();
  panel.layout(docked);
}
addEventListener('resize', resize);
resize();

// ------------------------------------------------------------------ loop
function tick(dt) {
  bodyCol.staticMu = P.staticFriction; bodyCol.followSkin = P.hullFit === 'follow skin';
  const t0 = curAction?.time ?? 0;
  mixer.update(dt);
  // the clip wrapped around to its start: both sims restart from the skinned shirt (each loop starts clean)
  if (curAction && curAction.time < t0 && !seamless[curAnim]) for (const s of Object.values(sims)) s.needsReset = true;
  scene.updateMatrixWorld();
  // the physics runs on the ANIMATION's clock (real time x speed), so the cloth reacts the same to the motion at any
  // playback speed (slower playback = slow motion of the same result, not a floatier cloth)
  simulate(dt * mixer.timeScale);
  output();
  updateHullMeshes();
}
const clock = new THREE.Clock();
let fpsT = 0, frames = 0, fps = 0, cms = 0, bms = 0, cAcc = 0, bAcc = 0;
renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 1 / 30);
  if (!window.dbg?.paused) tick(dt); // dbg.paused: freeze for inspection (dbg.advance still steps)
  followCam(dt);
  orbit.update();
  renderer.render(scene, camera);
  frames++; fpsT += dt; cAcc += clothMs; bAcc += bindMs;
  if (fpsT > 0.5) { fps = frames / fpsT; cms = cAcc / frames; bms = bAcc / frames; frames = 0; fpsT = 0; cAcc = bAcc = 0; }
  const c = activeCloth(), ss = mode === 'free' ? F.substeps : D.substeps;
  hud.textContent = `${fps.toFixed(0)} fps | cloth ${cms.toFixed(2)} ms | bind ${bms.toFixed(2)} ms\n` +
    (c ? `${sims[mode].name}: ${c.n.toLocaleString()} verts, ${c.constraintCount.toLocaleString()} constraints, ${ss} substeps` : 'skinned only (no sim)') +
    `\nanim ${curAnim} ×${(A.speed / SPEED_MAX).toFixed(2)}`;
});

// ------------------------------------------------------------------ test hooks
window.dbg = {
  P, D, F, V, get sims() { return sims; }, bodyCol, get binding() { return binding; }, W, get level() { return level; }, proxies, setLevel: (n) => { setLevel(n); qualitySel.value = level; }, mixer, camera, orbit, get mode() { return mode; }, get lastSubsteps() { return lastSubsteps; }, seamless, get resets() { return resets; }, get pushed() { return pushed; }, normals: () => detNrm, get bindMs() { return bindMs; }, tick: (dt) => tick(dt), select: (id) => panel.select(id), activeCloth,
  // welded detailed-shirt positions currently shown (for clipping tests); null = raw GPU skinning
  detailed: () => (mode === 'skinned' ? null : detPos),
  // deterministic stepping (works even when rAF is throttled): simulate S seconds at 60 Hz, render once
  // one displayed frame without drawing: simulate dt, then move the camera exactly as the render loop does
  frame(dt) { tick(dt); followCam(dt); orbit.update(); },
  get shirtRadius() { return shirtRadius; }, CAM, detRestOut, get detFit() { return detFit; }, shirtPoints: () => activeCloth()?.p || proxy.skin.update(_camBuf),
  advance(sec) {
    const t = performance.now();
    for (let i = 0; i < Math.round(sec * 60); i++) tick(1 / 60);
    followCam(1, true); orbit.update(); renderer.render(scene, camera);
    return { ms: +(performance.now() - t).toFixed(0), ...this.stats() };
  },
  // cloth health: edge stretch, NaNs, how far free vertices sit from their skinned targets
  stats() {
    const c = activeCloth();
    if (!c) return { mode };
    const s = sims[mode], p = c.p; // offset from the skinned pose (Free Form has no target: just informative)
    let maxS = 0, sumS = 0, nan = 0, maxOff = 0;
    for (let k = 0; k < c.stretch.length; k += 2) {
      const a = 3 * c.stretch[k], b = 3 * c.stretch[k + 1];
      const r = Math.hypot(p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]) / c.stretchL[k >> 1];
      maxS = Math.max(maxS, r); sumS += r;
    }
    for (let k = 0; k < p.length; k++) if (!(p[k] === p[k])) nan++;
    for (const i of c.free) maxOff = Math.max(maxOff, Math.hypot(p[3 * i] - s.tCur[3 * i], p[3 * i + 1] - s.tCur[3 * i + 1], p[3 * i + 2] - s.tCur[3 * i + 2]));
    return { mode, maxStretch: +maxS.toFixed(3), meanStretch: +(sumS / (c.stretch.length / 2)).toFixed(4), nan, maxOffsetFromSkin: +maxOff.toFixed(3), resets, clothMs: +clothMs.toFixed(2) };
  },
};
if (params.has('advance')) dbg.advance(+params.get('advance') || 1);
