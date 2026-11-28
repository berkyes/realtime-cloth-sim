// Convex-hull body collider.
// The body (Y Bot) is a set of rigid shells, each bound to one bone. In Blender every shell around the shirt
// area was split per dominant bone and wrapped in a convex hull (simplified to <= ~100 points, then pushed out
// just enough to still enclose the original surface) -> assets/body_hulls.json, in the body mesh's local space.
// Each hull moves rigidly with its bone using the same matrices as the GPU skinning, so it matches the rendered
// body. A point is inside a hull when it is behind all of its face planes; it is pushed out through the face
// it is least deep behind (the exact nearest exit of a convex polytope), to `gap` in front of it.
import { boneKey, Skinner } from './skinning.js';

// candidate hulls kept per point by the per-frame broadphase. 8 is more than any point ever has in range with the
// local-box test below (measured max 7), so no hull a point could be inside is ever dropped.
export const MAXC = 8;
export const FIT_MAX = 0.015; // m: the most a point may sit inside a hull because it was modelled there (restOutside)
const DEEP = 0.004; // m: deeper than this inside a hull, a vertex leaves through the face it entered by, not the nearest one

export class HullCollider {
  // data: parsed body_hulls.json; skinner: Skinner of a body mesh (supplies per-bone matrices)
  constructor(data, skinner) {
    this.skinner = skinner;
    const bones = skinner.mesh.skeleton.bones, idx = new Map(bones.map((b, i) => [boneKey(b.name), i]));
    this.hulls = data.hulls
      .map((h) => {
        const b = idx.get(boneKey(h.bone));
        if (b === undefined) return null;
        const V = h.verts;
        let cx = 0, cy = 0, cz = 0;
        for (const v of V) { cx += v[0]; cy += v[1]; cz += v[2]; }
        cx /= V.length; cy /= V.length; cz /= V.length;
        let r = 0;
        for (const v of V) r = Math.max(r, Math.hypot(v[0] - cx, v[1] - cy, v[2] - cz));
        // bounding box in the hull's own (bone) space: a much tighter range test than the sphere for long hulls (thighs, arms)
        const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
        for (const v of V) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], v[a]); hi[a] = Math.max(hi[a], v[a]); }
        return { bone: b, name: h.bone, N: Float32Array.from(h.normals.flat()), C: Float32Array.from(h.offsets), c: [cx, cy, cz], r, lo, hi, verts: V, faces: h.faces };
      })
      .filter(Boolean);
    const n = (this.n = this.hulls.length);
    this.staticMu = 0; // Coulomb static friction μ (set from the panel)
    this.A = new Float64Array(12 * n); this.Ap = new Float64Array(12 * n); // local -> world (current / previous frame)
    this.Ai = new Float64Array(12 * n); this.Aip = new Float64Array(12 * n); // world -> local
    this.cw = new Float64Array(3 * n); this.rw = new Float64Array(n); this.scale = new Float64Array(n);
    // face offsets: C0 = rest (after bindSkin: grown to enclose the rest skin), Cc / Cp = this / the previous frame
    // (grown to enclose the posed skin when followSkin is on), C = the one in use (blended per substep)
    for (const h of this.hulls) { h.C0 = Float32Array.from(h.C); h.Cc = Float32Array.from(h.C); h.Cp = Float32Array.from(h.C); }
    // face -> faces sharing a vertex with it (for the shallow shortcut in pushOut)
    for (const h of this.hulls) {
      const byVert = h.verts.map(() => []), nf = h.faces.length, start = new Int32Array(nf + 1), list = [];
      h.faces.forEach((f, k) => { for (const v of f) byVert[v].push(k); });
      h.faces.forEach((f, k) => { const set = new Set(); for (const v of f) for (const o of byVert[v]) if (o !== k) set.add(o); list.push(...set); start[k + 1] = list.length; });
      h.adjStart = start; h.adj = Uint16Array.from(list);
    }
    this.followSkin = false; this.skin = null;
    this.update(); this.snap();
  }

  // Follow the skin. The hulls are rigid, one per bone, but the body's skin bends (many vertices are weighted to more
  // than one bone), so in a pose the real skin can stick out of every hull (measured: up to 4 cm at the shoulders).
  // bindSkin (call once, in the rest pose; lo / hi = rest-space box the cloth can reach) gives every skin vertex in the box to the hull it sits in (or nearest to) at rest,
  // among the hulls of the bones that move it. Each frame (update, with followSkin on) every face of a hull is moved
  // out just far enough that the hull still contains its skin vertices in the current pose. Face directions never
  // change (only their offsets, continuously with the pose), so the cached faces and the contact normals stay valid.
  // Vertices that move rigidly with their hull's bone are handled once, at rest.
  bindSkin(meshes, lo, hi, { maxRest = 0.03, minWeight = 0.15, maxGrow = 0.05, also = 0.01 } = {}) {
    this.maxGrow = maxGrow;
    const nh = this.n, Ai = this.Ai, dynOf = this.hulls.map(() => []);
    const orig = this.hulls.map((h) => Float32Array.from(h.C0)); // the hulls as built (distances below are measured to these)
    this.skin = meshes.map((mesh) => {
      const sk = new Skinner(mesh), rest = sk.update(new Float32Array(3 * sk.n)), W = sk.weights, J = sk.joints, dyn = [], dynHull = [];
      for (let v = 0; v < sk.n; v++) {
        const x = rest[3 * v], y = rest[3 * v + 1], z = rest[3 * v + 2];
        if (x < lo[0] || y < lo[1] || z < lo[2] || x > hi[0] || y > hi[1] || z > hi[2]) continue; // only the skin the cloth can reach
        // hull with the smallest outside distance at rest, among the hulls of this vertex's bones (any hull if none)
        let best = Infinity, bq = -1;
        for (let pass = 0; pass < 2 && bq < 0; pass++)
          for (let q = 0; q < nh; q++) {
            const h = this.hulls[q];
            if (pass === 0) { let w = 0; for (let k = 0; k < 4; k++) if (J[4 * v + k] === h.bone) w += W[4 * v + k]; if (w < minWeight) continue; }
            const d = this._outside(q, x, y, z, orig[q]) * this.scale[q];
            if (d < best) { best = d; bq = q; }
          }
        if (bq < 0 || best > maxRest) continue; // not near any hull (lower legs, feet...)
        // ... and every other hull it nearly touches (within `also`). The body is separate shells with recessed joint
        // pieces between them (waist ring, neck, shoulders): the shell rims sit a few mm off the joint hulls, and the
        // cloth could dip into that groove and tuck under a rim. With the rims given to the joint hulls too, those grow
        // flush with the shells and the groove is bridged, in every pose.
        for (let q = 0; q < nh; q++) {
          if (q !== bq) {
            const dx = x - this.cw[3 * q], dy = y - this.cw[3 * q + 1], dz = z - this.cw[3 * q + 2], r = this.rw[q] + also;
            if (dx * dx + dy * dy + dz * dz >= r * r) continue;
            const d = this._outside(q, x, y, z, orig[q]) * this.scale[q];
            if (d > also || d < -0.02) continue; // (deeper than 2 cm inside it: nothing to bridge, not worth tracking)
          }
          const h = this.hulls[q];
          // rest: the hull contains the vertex
          const o = 12 * q, lx = Ai[o] * x + Ai[o + 3] * y + Ai[o + 6] * z + Ai[o + 9], ly = Ai[o + 1] * x + Ai[o + 4] * y + Ai[o + 7] * z + Ai[o + 10], lz = Ai[o + 2] * x + Ai[o + 5] * y + Ai[o + 8] * z + Ai[o + 11];
          for (let k = 0, N = h.N, C = h.C0; k < C.length; k++) { const d = N[3 * k] * lx + N[3 * k + 1] * ly + N[3 * k + 2] * lz; if (d > C[k]) C[k] = d; }
          let wb = 0; for (let k = 0; k < 4; k++) if (J[4 * v + k] === h.bone) wb += W[4 * v + k];
          if (wb < 0.999) { dynHull.push(q); dyn.push(v); } // bends relative to this hull: refit every frame
        }
      }
      const pick = (src, c, Arr) => { const out = new Arr(c * dyn.length); dyn.forEach((v, q) => { for (let j = 0; j < c; j++) out[c * q + j] = src[c * v + j]; }); return out; };
      const sub = new Skinner(mesh, { positions: pick(sk.pos, 3, Float32Array), joints: pick(J, 4, Uint16Array), weights: pick(W, 4, Float32Array) });
      dynHull.forEach((q, i) => dynOf[q].push(i));
      return { sub, hull: Int32Array.from(dynHull), X: new Float32Array(3 * dyn.length), byHull: dynOf.map((a) => Int32Array.from(a.splice(0))) };
    });
    this.skinVerts = this.skin.reduce((a, s) => a + s.sub.n, 0);
    // per tracked vertex: only the faces it could reach (those less than 4 cm in front of it at rest); the others are
    // never tested
    for (const s of this.skin) {
      const X = s.sub.update(s.X), nd = s.sub.n, start = new Int32Array(nd + 1), list = [];
      for (let i = 0; i < nd; i++) {
        const q = s.hull[i], h = this.hulls[q], o = 12 * q, x = X[3 * i], y = X[3 * i + 1], z = X[3 * i + 2], lim = 0.04 / this.scale[q];
        const lx = Ai[o] * x + Ai[o + 3] * y + Ai[o + 6] * z + Ai[o + 9], ly = Ai[o + 1] * x + Ai[o + 4] * y + Ai[o + 7] * z + Ai[o + 10], lz = Ai[o + 2] * x + Ai[o + 5] * y + Ai[o + 8] * z + Ai[o + 11];
        for (let k = 0, N = h.N, C = h.C0; k < C.length; k++) if (C[k] - (N[3 * k] * lx + N[3 * k + 1] * ly + N[3 * k + 2] * lz) < lim) list.push(k);
        start[i + 1] = list.length;
      }
      s.faceStart = start; s.faces = Uint16Array.from(list);
    }
    for (const h of this.hulls) { h.Cc.set(h.C0); h.Cp.set(h.C0); h.C.set(h.C0); }
  }
  // largest face distance of a world point in hull q (> 0 = outside), in the hull's local units
  _outside(q, x, y, z, C) {
    const Ai = this.Ai, o = 12 * q, N = this.hulls[q].N;
    const lx = Ai[o] * x + Ai[o + 3] * y + Ai[o + 6] * z + Ai[o + 9], ly = Ai[o + 1] * x + Ai[o + 4] * y + Ai[o + 7] * z + Ai[o + 10], lz = Ai[o + 2] * x + Ai[o + 5] * y + Ai[o + 8] * z + Ai[o + 11];
    let mx = -Infinity;
    for (let k = 0; k < C.length; k++) { const d = N[3 * k] * lx + N[3 * k + 1] * ly + N[3 * k + 2] * lz - C[k]; if (d > mx) mx = d; }
    return mx;
  }
  // this frame's face offsets (Cc): the rest offsets, grown to contain the posed skin (at most maxGrow)
  _refit() {
    const Ai = this.Ai;
    for (const h of this.hulls) { const t = h.Cp; h.Cp = h.Cc; h.Cc = t; h.Cc.set(h.C0); }
    if (!this.skin || !this.followSkin) return;
    for (const s of this.skin) {
      const X = s.sub.update(s.X);
      for (let q = 0; q < this.n; q++) {
        const list = s.byHull[q];
        if (!list.length) continue;
        const h = this.hulls[q], N = h.N, C = h.Cc, C0 = h.C0, o = 12 * q, cap = this.maxGrow / this.scale[q], fs = s.faceStart, fl = s.faces;
        for (let i = 0; i < list.length; i++) {
          const vi = list[i], v = 3 * vi, x = X[v], y = X[v + 1], z = X[v + 2];
          const lx = Ai[o] * x + Ai[o + 3] * y + Ai[o + 6] * z + Ai[o + 9], ly = Ai[o + 1] * x + Ai[o + 4] * y + Ai[o + 7] * z + Ai[o + 10], lz = Ai[o + 2] * x + Ai[o + 5] * y + Ai[o + 8] * z + Ai[o + 11];
          for (let e = fs[vi], e1 = fs[vi + 1]; e < e1; e++) { const k = fl[e], d = N[3 * k] * lx + N[3 * k + 1] * ly + N[3 * k + 2] * lz; if (d > C[k]) C[k] = d < C0[k] + cap ? d : C0[k] + cap; }
        }
      }
    }
  }

  // read the current pose (call after scene.updateMatrixWorld)
  update() {
    [this.A, this.Ap] = [this.Ap, this.A];
    [this.Ai, this.Aip] = [this.Aip, this.Ai];
    const M = this.skinner.computeMatrices();
    this.hulls.forEach((h, q) => {
      const o = 12 * q, m = 12 * h.bone, A = this.A;
      for (let k = 0; k < 12; k++) A[o + k] = M[m + k];
      invert34(A, o, this.Ai, o);
      const s = Math.hypot(A[o], A[o + 1], A[o + 2]);
      this.scale[q] = s;
      const [x, y, z] = h.c;
      this.cw[3 * q] = A[o] * x + A[o + 3] * y + A[o + 6] * z + A[o + 9];
      this.cw[3 * q + 1] = A[o + 1] * x + A[o + 4] * y + A[o + 7] * z + A[o + 10];
      this.cw[3 * q + 2] = A[o + 2] * x + A[o + 5] * y + A[o + 8] * z + A[o + 11];
      this.rw[q] = h.r * s;
    });
    this._refit();
  }
  // pose jump / cloth reset: no motion to blend across, and the cached faces describe the old cloth position
  snap() { this.Ap.set(this.A); this.Aip.set(this.Ai); for (const h of this.hulls) { h.Cp.set(h.Cc); h.C.set(h.Cc); } this.gen = (this.gen | 0) + 1; }

  // broadphase: for each point, the hulls it is in range of -> cand (Int16Array(n*MAXC), -1 = none).
  // In range = inside the hull's bounding sphere (+margin) AND inside its bone-space box (+margin) in the current or
  // the previous pose. legacy = the old behaviour, kept for comparison: sphere test only and at most the first 4 hulls
  // in list order (which dropped later hulls — spine, right arm, all joint pieces — for about 40% of the points).
  prepare(p, cand, margin = 0.06, legacy = false) {
    const nh = this.n, cw = this.cw, rw = this.rw, hulls = this.hulls, Ai = this.Ai, Aip = this.Aip, scale = this.scale, max = legacy ? 4 : MAXC;
    for (let i = 0, n = cand.length / MAXC; i < n; i++) {
      const x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
      let m = 0;
      for (let q = 0; q < nh && m < max; q++) {
        const dx = x - cw[3 * q], dy = y - cw[3 * q + 1], dz = z - cw[3 * q + 2], r = rw[q] + margin;
        if (dx * dx + dy * dy + dz * dz >= r * r) continue;
        if (!legacy) {
          const h = hulls[q], o = 12 * q, mg = margin / scale[q];
          if (!inBox(Ai, o, x, y, z, h.lo, h.hi, mg) && !inBox(Aip, o, x, y, z, h.lo, h.hi, mg)) continue;
        }
        cand[i * MAXC + m++] = q;
      }
      for (; m < MAXC; m++) cand[i * MAXC + m] = -1;
    }
    return cand;
  }
  static candidates(n) { return new Int16Array(n * MAXC).fill(-1); }

  // Resolve one point against its candidate hulls at substep fraction f1 (f0 = start of the substep).
  // pos: Float64Array(3) in/out. prev*: the point's position at the start of the substep (for friction).
  // Hull matrices at the start (f0) and end (f1) of a substep, blended once for all hulls (call before resolve).
  beginSubstep(f0, f1) {
    const n12 = 12 * this.n;
    if (!this.S1 || this.S1.length !== n12) { this.S1 = new Float64Array(n12); this.S1i = new Float64Array(n12); this.S0 = new Float64Array(n12); this.S0i = new Float64Array(n12); }
    const A = this.A, Ap = this.Ap, Ai = this.Ai, Aip = this.Aip, S1 = this.S1, S1i = this.S1i, S0 = this.S0, S0i = this.S0i;
    for (let k = 0; k < n12; k++) {
      const d = A[k] - Ap[k], di = Ai[k] - Aip[k];
      S1[k] = Ap[k] + d * f1; S0[k] = Ap[k] + d * f0; S1i[k] = Aip[k] + di * f1; S0i[k] = Aip[k] + di * f0;
    }
    // face offsets at the end of the substep (they only differ between frames when the hulls follow the skin)
    for (const h of this.hulls) { const C = h.C, a = h.Cp, b = h.Cc; for (let k = 0, nf = C.length; k < nf; k++) C[k] = a[k] + (b[k] - a[k]) * f1; }
  }
  // DRAWING ONLY: push the points of the drawn (detailed) shirt out of the hulls, in the current pose. The simulated
  // proxy only collides at its vertices, so a stretched proxy triangle can cut across a hull between its corners and
  // carry the drawn shirt under the skin; this moves those drawn vertices back out. The simulation never sees it.
  // P: Float32Array(3n) in/out. owner[j]: the proxy vertex whose candidate hulls (cand, from prepare) point j uses.
  // Soft band: with s = the point's distance outside the hull, it ends at
  //     gap                  for s <= 0        (inside: out to the gap)
  //     gap + s² / (4·gap)   for 0 < s < 2·gap (lifted less and less, nothing at 2·gap)
  // which is smooth (no step where the band ends: a hard "closer than gap -> exactly gap" leaves an edge that crawls
  // over the shirt as it moves, visible as surface jitter) and never lowers a point.
  // The face that last decided each (point, hull) pair is cached; near it only that face and its neighbours are tested.
  // Passes after the first only handle points still inside a hull (hard, to the gap): where two hulls overlap (neck /
  // shoulder), leaving one ends inside the other, and the point has to walk out of both. Returns the points moved.
  // restOut / fit (optional, per point): the modelled fit. restOut[j] = how far outside the hulls point j sits in the
  // rest pose (restOutside), fit[j] = 0..1 how much of that is honoured. Where the shirt was modelled closer to the
  // body than `gap`, the point is only pushed out when it gets closer than it was modelled (every hull counts as
  // shrunk by the difference for that point), instead of always out to `gap`.
  pushOut(P, owner, cand, gap = 0, restOut = null, fit = null) {
    const n = P.length / 3, nh = this.n, A = this.A, Ai = this.Ai, hulls = this.hulls, scale = this.scale;
    let sep = this._psep;
    if (!sep || sep.length !== n * nh) sep = this._psep = new Uint8Array(n * nh);
    else if (sep.gen !== this.gen) sep.fill(0);
    sep.gen = this.gen;
    let moved = 0;
    for (let j = 0; j < n; j++) {
      const base = owner[j] * MAXC;
      if (cand[base] < 0) continue;
      let x = P[3 * j], y = P[3 * j + 1], z = P[3 * j + 2], hit = false;
      const shrink = restOut ? Math.min(FIT_MAX, Math.max(0, gap - restOut[j]) * (fit ? fit[j] : 1)) : 0;
      for (let pass = 0; pass < 6; pass++) {
        let again = false;
        for (let c = 0; c < MAXC; c++) {
          const q = cand[base + c];
          if (q < 0) break;
          const o = 12 * q, h = hulls[q], N = h.N, C = h.Cc, gl = gap / scale[q], slot = j * nh + q, al = shrink / scale[q];
          const band = pass === 0 ? 2 * gl : gl; // how far outside the hull a point is still looked at
          const lx = Ai[o] * x + Ai[o + 3] * y + Ai[o + 6] * z + Ai[o + 9], ly = Ai[o + 1] * x + Ai[o + 4] * y + Ai[o + 7] * z + Ai[o + 10], lz = Ai[o + 2] * x + Ai[o + 5] * y + Ai[o + 8] * z + Ai[o + 11];
          const k0 = sep[slot] - 1;
          let best = -1e9, bk = -1;
          if (k0 >= 0) {
            const s0 = N[3 * k0] * lx + N[3 * k0 + 1] * ly + N[3 * k0 + 2] * lz - C[k0] + al;
            if (s0 >= band) continue;
            if (s0 > -0.004 / scale[q]) {
              // in the band or just under the cached face (the usual case: cloth lying on the hull): only that face
              // and the faces around it can decide, no need to scan the whole hull
              let out = false;
              best = s0; bk = k0;
              for (let e = h.adjStart[k0], e1 = h.adjStart[k0 + 1], adj = h.adj; e < e1; e++) {
                const k = adj[e], s = N[3 * k] * lx + N[3 * k + 1] * ly + N[3 * k + 2] * lz - C[k] + al;
                if (s >= band) { out = true; sep[slot] = k + 1; break; }
                if (s > best) { best = s; bk = k; }
              }
              if (out) continue;
              sep[slot] = bk + 1;
            }
          }
          if (bk < 0) {
            let out = false;
            for (let k = 0, nf = C.length; k < nf; k++) {
              const s = N[3 * k] * lx + N[3 * k + 1] * ly + N[3 * k + 2] * lz - C[k] + al;
              if (s >= band) { out = true; sep[slot] = k + 1; break; }
              if (s > best) { best = s; bk = k; }
            }
            if (out) continue;
            sep[slot] = bk + 1;
          }
          // best = distance outside the hull (< 0 inside), bk = the face that decides it
          let d;
          if (best <= 0 || pass > 0) d = gl - best;
          else { const r = 2 * gl - best; d = (r * r) / (4 * gl); }
          if (!(d > 0)) continue;
          const nx = N[3 * bk], ny = N[3 * bk + 1], nz = N[3 * bk + 2];
          x += (A[o] * nx + A[o + 3] * ny + A[o + 6] * nz) * d; y += (A[o + 1] * nx + A[o + 4] * ny + A[o + 7] * nz) * d; z += (A[o + 2] * nx + A[o + 5] * ny + A[o + 8] * nz) * d;
          hit = true;
          if (best < 0) again = true; // it was inside this hull: the move may have put it inside a neighbour
        }
        if (!again) break;
      }
      if (hit) { P[3 * j] = x; P[3 * j + 1] = y; P[3 * j + 2] = z; moved++; }
    }
    return moved;
  }

  // How far outside the hulls each point of P (world, Float32Array(3n)) is: the smallest distance to any hull's
  // surface it is near, negative inside (deepest hull counts); far from every hull -> `far`. Uses the rest offsets,
  // so call it in the rest pose (after bindSkin): it tells how the shirt was modelled against the collision shapes.
  restOutside(P, far = 0.05) {
    const n = P.length / 3, out = new Float32Array(n).fill(far);
    for (let j = 0; j < n; j++) {
      const x = P[3 * j], y = P[3 * j + 1], z = P[3 * j + 2];
      let best = far;
      for (let q = 0; q < this.n; q++) {
        const dx = x - this.cw[3 * q], dy = y - this.cw[3 * q + 1], dz = z - this.cw[3 * q + 2], r = this.rw[q] + far;
        if (dx * dx + dy * dy + dz * dz > r * r) continue;
        const d = this._outside(q, x, y, z, this.hulls[q].C0) * this.scale[q];
        if (d < best) best = d;
      }
      out[j] = best;
    }
    return out;
  }

  // per candidate array: cache of the face that last decided each (point, hull) pair, stored as face index + 1
  // (0 = none yet). Keyed by hull, not by broadphase slot: slots reshuffle whenever another hull enters or leaves
  // a point's candidate list, and a lost entry would mean losing the side the point came from.
  sepFor(cand) {
    const len = (cand.length / MAXC) * this.n;
    let s = (this._sep ??= new WeakMap()).get(cand);
    if (!s || s.length !== len) { s = new Uint16Array(len); this._sep.set(cand, s); }
    else if (s.gen !== this.gen) s.fill(0);
    s.gen = this.gen;
    return s;
  }

  // Resolve one point against its candidate hulls at the current substep (see beginSubstep).
  // pos: Float64Array(3) in/out; p*: the point at the start of the substep (for friction). Returns true if moved.
  // pv (optional): Float64Array(3) in/out, the point's previous position as the solver uses it for velocity
  // (v = (pos − pv) / h). After a contact it is moved along the normal so the point leaves the surface no faster
  // than the surface itself moves: a deep push-out (a pinch between two hulls, a fast limb) fixes the position but
  // does not turn into velocity, which would fling the cloth off the body.
  // gap may be negative (a point allowed to sit that far inside: the modelled fit, see Cloth.step): every hull then
  // acts as shrunk by that much for this point.
  resolve(i, cand, sep, pos, gap, fr, px, py, pz, pv = null) {
    let moved = false, nc = 0;
    this._cn ??= new Float64Array(4 * MAXC);
    const S1 = this.S1, S1i = this.S1i, S0 = this.S0;
    for (let c = 0; c < MAXC; c++) {
      const q = cand[i * MAXC + c];
      if (q < 0) break;
      const slot = i * this.n + q, o = 12 * q, x = pos[0], y = pos[1], z = pos[2];
      const lx = S1i[o] * x + S1i[o + 3] * y + S1i[o + 6] * z + S1i[o + 9];
      const ly = S1i[o + 1] * x + S1i[o + 4] * y + S1i[o + 7] * z + S1i[o + 10];
      const lz = S1i[o + 2] * x + S1i[o + 5] * y + S1i[o + 8] * z + S1i[o + 11];
      const h = this.hulls[q], N = h.N, C = h.C, gl = gap / this.scale[q];
      // Temporal coherence: the face cached for this point (the one that last separated it, or the one it rests
      // on) almost always still decides. Outside it by more than the gap -> done; outside but within the gap ->
      // the point is resting on that face, keep it at the gap along it. Only otherwise scan every face.
      const k0 = sep[slot] - 1;
      let best = -1e9, bk = -1;
      if (k0 >= 0) {
        const s0 = N[3 * k0] * lx + N[3 * k0 + 1] * ly + N[3 * k0 + 2] * lz - C[k0];
        if (s0 >= gl) continue;
        if (s0 >= Math.min(gl, 0)) { best = s0; bk = k0; }
      }
      if (bk < 0) {
        let out = false;
        for (let k = 0, nf = C.length; k < nf; k++) {
          const s = N[3 * k] * lx + N[3 * k + 1] * ly + N[3 * k + 2] * lz - C[k];
          if (s >= gl) { out = true; sep[slot] = k + 1; break; } // in front of a face by more than the gap: outside this hull
          if (s > best) { best = s; bk = k; }
        }
        if (out) continue;
        // Inside. The nearest face is the right way out of a shallow dip. But a vertex pulled deep in one substep (a
        // sleeve stretched tight round the arm) can be past the middle, and the nearest face is then on the FAR side:
        // the cloth would pass through the limb. Where the vertex was at the start of the substep tells which side
        // it came from: of the faces it was in front of then, the one its path crossed last is where it entered,
        // and it goes back out through that one.
        if (pv && best < Math.min(gl, 0) - DEEP / this.scale[q]) {
          const S0i = this.S0i;
          const ax = S0i[o] * px + S0i[o + 3] * py + S0i[o + 6] * pz + S0i[o + 9];
          const ay = S0i[o + 1] * px + S0i[o + 4] * py + S0i[o + 7] * pz + S0i[o + 10];
          const az = S0i[o + 2] * px + S0i[o + 5] * py + S0i[o + 8] * pz + S0i[o + 11];
          let te = -1, ke = -1, se = 0;
          for (let k = 0, nf = C.length; k < nf; k++) {
            const sp = N[3 * k] * ax + N[3 * k + 1] * ay + N[3 * k + 2] * az - C[k];
            if (sp < gl) continue; // it was already behind this face
            const sc = N[3 * k] * lx + N[3 * k + 1] * ly + N[3 * k + 2] * lz - C[k], t = (sp - gl) / (sp - sc);
            if (t > te) { te = t; ke = k; se = sc; }
          }
          if (ke >= 0) { best = se; bk = ke; }
        }
        sep[slot] = bk + 1; // inside: remember the face it exits through
      }
      moved = true;
      // push out through that face, in world space
      const d = gl - best, nlx = N[3 * bk], nly = N[3 * bk + 1], nlz = N[3 * bk + 2];
      let wx = S1[o] * nlx + S1[o + 3] * nly + S1[o + 6] * nlz, wy = S1[o + 1] * nlx + S1[o + 4] * nly + S1[o + 7] * nlz, wz = S1[o + 2] * nlx + S1[o + 5] * nly + S1[o + 8] * nlz;
      pos[0] += wx * d; pos[1] += wy * d; pos[2] += wz * d;
      if (fr > 0 || pv) {
        // the hull's own motion over this substep at the contact point
        const L = Math.hypot(wx, wy, wz) || 1; wx /= L; wy /= L; wz /= L;
        const qx = lx + nlx * d, qy = ly + nly * d, qz = lz + nlz * d;
        const mx = (S1[o] - S0[o]) * qx + (S1[o + 3] - S0[o + 3]) * qy + (S1[o + 6] - S0[o + 6]) * qz + (S1[o + 9] - S0[o + 9]);
        const my = (S1[o + 1] - S0[o + 1]) * qx + (S1[o + 4] - S0[o + 4]) * qy + (S1[o + 7] - S0[o + 7]) * qz + (S1[o + 10] - S0[o + 10]);
        const mz = (S1[o + 2] - S0[o + 2]) * qx + (S1[o + 5] - S0[o + 5]) * qy + (S1[o + 8] - S0[o + 8]) * qz + (S1[o + 11] - S0[o + 11]);
        if (fr > 0) {
          // friction relative to the hull's own motion at the contact
          const dn = d * L; // how far the contact pushed the point out this substep (world): the "normal force"
          const rx = pos[0] - px - mx, ry = pos[1] - py - my, rz = pos[2] - pz - mz, rn = rx * wx + ry * wy + rz * wz;
          const tx = rx - rn * wx, ty = ry - rn * wy, tz = rz - rn * wz;
          const f = coulomb(Math.hypot(tx, ty, tz), dn, this.staticMu, fr);
          pos[0] -= tx * f; pos[1] -= ty * f; pos[2] -= tz * f;
        }
        if (pv && nc < MAXC) { // contact normal + the surface's own (pushing) motion along it, for the clamp below
          const C4 = this._cn; C4[4 * nc] = wx; C4[4 * nc + 1] = wy; C4[4 * nc + 2] = wz;
          C4[4 * nc + 3] = Math.max(0, mx * wx + my * wy + mz * wz); nc++;
        }
      }
    }
    // No bounce: along each contact normal the point may move away from the surface no faster than the surface
    // itself moves. Applied once to the final motion (pos − pv): each projection only shortens it, so it can only
    // remove velocity, never add any.
    for (let c = 0; c < nc; c++) {
      const C4 = this._cn, wx = C4[4 * c], wy = C4[4 * c + 1], wz = C4[4 * c + 2], lim = C4[4 * c + 3];
      const vn = (pos[0] - pv[0]) * wx + (pos[1] - pv[1]) * wy + (pos[2] - pv[2]) * wz;
      if (vn > lim) { const e = vn - lim; pv[0] += wx * e; pv[1] += wy * e; pv[2] += wz * e; }
    }
    return moved;
  }
}

// point (world) inside the box [lo − m, hi + m] of a hull's local space (M: world -> local, 3x4 at offset o)
function inBox(M, o, x, y, z, lo, hi, m) {
  const lx = M[o] * x + M[o + 3] * y + M[o + 6] * z + M[o + 9];
  if (lx < lo[0] - m || lx > hi[0] + m) return false;
  const ly = M[o + 1] * x + M[o + 4] * y + M[o + 7] * z + M[o + 10];
  if (ly < lo[1] - m || ly > hi[1] + m) return false;
  const lz = M[o + 2] * x + M[o + 5] * y + M[o + 8] * z + M[o + 11];
  return lz >= lo[2] - m && lz <= hi[2] + m;
}

// Coulomb friction for position-based contacts (Macklin et al. 2014): with t = tangential slide this substep and
// dn = normal correction, stick completely if t < μs·dn (static), otherwise remove at most μk·dn of it (kinetic).
// Returns the fraction of the tangential slide to remove.
export function coulomb(t, dn, muS, muK) {
  if (t < 1e-12) return 0;
  if (t < muS * dn) return 1;
  return Math.min(muK * dn / t, 1);
}

// inverse of a 3x4 affine matrix (column-major: 3 columns of the 3x3, then translation)
function invert34(m, o, out, oo) {
  const a = m[o], b = m[o + 3], c = m[o + 6], d = m[o + 1], e = m[o + 4], f = m[o + 7], g = m[o + 2], h = m[o + 5], k = m[o + 8];
  const A = e * k - f * h, B = -(d * k - f * g), C = d * h - e * g, det = a * A + b * B + c * C, id = 1 / det;
  const i00 = A * id, i01 = -(b * k - c * h) * id, i02 = (b * f - c * e) * id;
  const i10 = B * id, i11 = (a * k - c * g) * id, i12 = -(a * f - c * d) * id;
  const i20 = C * id, i21 = -(a * h - b * g) * id, i22 = (a * e - b * d) * id;
  const tx = m[o + 9], ty = m[o + 10], tz = m[o + 11];
  out[oo] = i00; out[oo + 1] = i10; out[oo + 2] = i20;
  out[oo + 3] = i01; out[oo + 4] = i11; out[oo + 5] = i21;
  out[oo + 6] = i02; out[oo + 7] = i12; out[oo + 8] = i22;
  out[oo + 9] = -(i00 * tx + i01 * ty + i02 * tz);
  out[oo + 10] = -(i10 * tx + i11 * ty + i12 * tz);
  out[oo + 11] = -(i20 * tx + i21 * ty + i22 * tz);
}
