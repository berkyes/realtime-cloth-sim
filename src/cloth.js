// Cloth — XPBD cloth with "small steps" (Macklin et al. 2019): many substeps, one constraint pass each,
// λ reset every substep. Engine agnostic (typed arrays only), world units (m), y up.
//
// Animation Driven: every vertex has a skinned TARGET (where the bones put it) and a pin value 0..1 (`_pin`):
//   pin ≈ 1  -> kinematic: the vertex is the target (collar, shoulders, sleeves)
//   pin < 1  -> simulated, held near its target by
//                 · an XPBD attachment constraint to the target, compliance = 1 / (pinStiffness · pin²)
//                 · a max distance: |p − target| ≤ maxDist · (1 − pin)  (and ≤ an optional per-vertex cap, S.cap)
//                 · a backstop: may not sink further than `backstop` behind the skinned surface (along its normal)
//               and pushed out of the body's convex hulls (HullCollider).
// Free Form: no targets at all (S = null), only gravity, constraints and contact.
// Constraints: stretch = every mesh edge, bend = the two vertices opposite each interior edge.

import { coulomb, MAXC } from './hullCollider.js';

export class Cloth {
  constructor({ rest, tris, pin }) {
    const n = (this.n = rest.length / 3);
    this.tris = tris;
    this.pin = pin;
    this.rest = Float32Array.from(rest); // rest shape (self-collision skips pairs that are already close at rest)
    this.p = Float32Array.from(rest);
    this.prev = Float32Array.from(rest);
    this.v = new Float32Array(3 * n);
    this.T = new Float32Array(3 * n); // target at the current substep
    this.w = new Float32Array(n); // inverse mass (0 = kinematic)
    this.moved = new Uint8Array(n); // vertices the last self-collision pass of a substep moved (see step)
    for (let i = 0; i < n; i++) this.w[i] = pin[i] >= 0.999 ? 0 : 1;
    this.free = Int32Array.from({ length: n }, (_, i) => i).filter((i) => this.w[i] > 0);

    // edges and the vertices opposite them
    const edges = new Map();
    const key = (a, b) => (a < b ? a * n + b : b * n + a);
    for (let t = 0; t < tris.length; t += 3)
      for (let k = 0; k < 3; k++) {
        const a = tris[t + k], b = tris[t + ((k + 1) % 3)], o = tris[t + ((k + 2) % 3)];
        if (a === b) continue;
        const kk = key(a, b);
        let e = edges.get(kk);
        if (!e) edges.set(kk, (e = [Math.min(a, b), Math.max(a, b), -1, -1]));
        if (e[2] < 0) e[2] = o; else if (e[3] < 0) e[3] = o;
      }
    const st = [], bd = [], used = new Set(edges.keys()), w = this.w;
    for (const e of edges.values()) {
      if (w[e[0]] + w[e[1]] > 0) st.push(e[0], e[1]);
      if (e[3] >= 0 && e[2] !== e[3]) {
        const kk = key(e[2], e[3]);
        if (!used.has(kk)) { used.add(kk); if (w[e[2]] + w[e[3]] > 0) bd.push(e[2], e[3]); }
      }
    }
    const lengths = (idx) => {
      const L = new Float32Array(idx.length / 2);
      for (let c = 0; c < idx.length; c += 2) {
        const a = 3 * idx[c], b = 3 * idx[c + 1];
        L[c >> 1] = Math.hypot(rest[b] - rest[a], rest[b + 1] - rest[a + 1], rest[b + 2] - rest[a + 2]);
      }
      return L;
    };
    this.stretch = Int32Array.from(st); this.stretchL = lengths(this.stretch);
    this.bend = Int32Array.from(bd); this.bendL = lengths(this.bend);
  }

  get constraintCount() { return (this.stretch.length + this.bend.length) / 2; }

  // snap to a pose (e.g. on start, mode switch, animation loop jump)
  reset(target) {
    this.p.set(target); this.prev.set(target); this.v.fill(0);
  }

  // dt: frame time. S: { tPrev, tCur, tNrm } skinned targets at the start / end of the frame and their normals,
  // or null for a FREE cloth (no targets: no pins, attachment, max distance or backstop).
  // P: parameters (see main.js).
  // body: { col: HullCollider, cand: its per-vertex candidate hulls for this frame, thickness, friction, allow } or null.
  //   allow (optional, per vertex, m): how much closer than `thickness` that vertex may sit (the modelled fit).
  step(dt, S, P, body = null) {
    const ns = Math.max(1, P.substeps | 0), h = dt / ns;
    if (h <= 0) return;
    const n = this.n, p = this.p, prev = this.prev, v = this.v, T = this.T, w = this.w, pin = this.pin, free = this.free;
    const targets = !!S, tP = S?.tPrev, tC = S?.tCur, N = S?.tNrm, cap = S?.cap || null; // cap: optional per-vertex max distance
    const bTh = body?.thickness ?? 0, bFr = body?.friction ?? 0, bp = this._bp || (this._bp = new Float64Array(3)), pv = this._pv || (this._pv = new Float64Array(3));
    const bSep = body ? body.col.sepFor(body.cand) : null, bAl = body?.allow || null;
    const muS = P.staticFriction || 0; // Coulomb friction (body, ground, self): static μ; the friction values are the kinetic μ
    // layers are never closer than this. The simulated surface is the INSIDE face of the fabric (the drawn shirt is
    // pushed outward by shirtThickness), so a layer folded over another must stay a full fabric thickness further away.
    const selfTh = (P.selfThickness || 0) + (P.shirtThickness || 0);
    if (P.selfCollide) this._buildSelfPairs(selfTh); // self-collision broadphase, once per frame
    const g = -P.gravity * h, damp = Math.exp(-P.damping * h), vmax = 20;
    const kAttach = P.pinStiffness, maxD = P.maxDistance, bs = P.backstopOn ? P.backstop : -1, bR = P.backstopRadius || 0;

    for (let s = 0; s < ns; s++) {
      const f1 = (s + 1) / ns, f0 = s / ns;
      // substep target (linear between the two frame poses)
      if (targets) for (let k = 0, m = 3 * n; k < m; k++) T[k] = tP[k] + (tC[k] - tP[k]) * f1;

      // integrate
      for (let i = 0; i < n; i++) {
        const k = 3 * i;
        prev[k] = p[k]; prev[k + 1] = p[k + 1]; prev[k + 2] = p[k + 2];
        if (w[i] === 0) { p[k] = T[k]; p[k + 1] = T[k + 1]; p[k + 2] = T[k + 2]; continue; }
        let vx = v[k] * damp, vy = (v[k + 1] + g) * damp, vz = v[k + 2] * damp;
        const v2 = vx * vx + vy * vy + vz * vz;
        if (v2 > vmax * vmax) { const q = vmax / Math.sqrt(v2); vx *= q; vy *= q; vz *= q; }
        p[k] += vx * h; p[k + 1] += vy * h; p[k + 2] += vz * h;
      }
      // XPBD attachment: zero-length constraint C = |p − T| from each partly pinned vertex to its skinned target
      // (the target has infinite mass). Compliance α = 1 / (pinStiffness · pin²), so with w = 1:
      // Δλ = −C / (1 + α/h²)  ->  p moves toward T by the fraction 1 / (1 + α/h²).
      if (targets && kAttach > 0) {
        const kh2 = kAttach * h * h;
        for (let fi = 0, nf = free.length; fi < nf; fi++) {
          const i = free[fi], pw = pin[i];
          if (pw <= 0) continue;
          const k = 3 * i, s = kh2 * pw * pw, f = s / (1 + s); // = 1 / (1 + α̃), α̃ = α / h² = 1 / (k·pin²·h²)
          p[k] += (T[k] - p[k]) * f; p[k + 1] += (T[k + 1] - p[k + 1]) * f; p[k + 2] += (T[k + 2] - p[k + 2]) * f;
        }
      }

      this._solve(this.stretch, this.stretchL, P.stretchCompliance / (h * h));
      this._solve(this.bend, this.bendL, P.bendCompliance / (h * h));
      if (P.selfCollide) this._selfCollide(selfTh, P.selfFriction, (P.selfCompliance || 0) / (h * h), muS);
      if (body) body.col.beginSubstep(f0, f1);

      // collisions and limits. With a body collider, kinematic (pinned) vertices are pushed out of the body too
      // (like a Shrinkwrap "outside" after the armature), so the pinned shoulders can't clip either.
      for (let fi = 0, nf = body ? n : free.length; fi < nf; fi++) {
        const i = body ? fi : free[fi], k = 3 * i, kin = w[i] === 0;
        let x = p[k], y = p[k + 1], z = p[k + 2];
        // body: push out of the convex hulls of the body shells (+ thickness), with friction relative to the
        // hull's own motion (this is what carries a free shirt)
        if (body && body.cand[MAXC * i] >= 0) {
          bp[0] = x; bp[1] = y; bp[2] = z;
          const th = bAl ? bTh - bAl[i] : bTh;
          if (kin) body.col.resolve(i, body.cand, bSep, bp, th, 0, 0, 0, 0);
          else {
            // pv: the velocity reference, so a deep push-out doesn't become a launch speed (see HullCollider.resolve)
            pv[0] = prev[k]; pv[1] = prev[k + 1]; pv[2] = prev[k + 2];
            if (body.col.resolve(i, body.cand, bSep, bp, th, bFr, prev[k], prev[k + 1], prev[k + 2], pv)) {
              prev[k] = pv[0]; prev[k + 1] = pv[1]; prev[k + 2] = pv[2];
            }
          }
          x = bp[0]; y = bp[1]; z = bp[2];
        }
        if (body && y < bTh) { // ground plane at y = 0
          const dn = bTh - y; y = bTh;
          if (bFr > 0) {
            const tx = x - prev[k], tz = z - prev[k + 2], f = coulomb(Math.hypot(tx, tz), dn, muS, bFr);
            x -= tx * f; z -= tz * f;
          }
        }
        if (!targets || kin) { p[k] = x; p[k + 1] = y; p[k + 2] = z; continue; }
        const Tx = T[k], Ty = T[k + 1], Tz = T[k + 2];
        // backstop: no deeper than `bs` behind the skinned surface
        if (bs >= 0) {
          const nx = N[k], ny = N[k + 1], nz = N[k + 2];
          if (bR > 0) {
            // sphere backstop (as in Unreal's Chaos cloth): a ball of radius bR whose nearest point is `bs` behind the
            // target; the vertex must stay outside it. Inward motion is blocked, sideways sliding near the body is not.
            const cx = Tx - nx * (bs + bR), cy = Ty - ny * (bs + bR), cz = Tz - nz * (bs + bR);
            const ex = x - cx, ey = y - cy, ez = z - cz, e2 = ex * ex + ey * ey + ez * ez;
            if (e2 < bR * bR) {
              if (e2 > 1e-14) { const q = bR / Math.sqrt(e2); x = cx + ex * q; y = cy + ey * q; z = cz + ez * q; }
              else { x = cx + nx * bR; y = cy + ny * bR; z = cz + nz * bR; }
            }
          } else {
            // flat backstop: a plane `bs` behind the target
            const dn = (x - Tx) * nx + (y - Ty) * ny + (z - Tz) * nz;
            if (dn < -bs) { const q = -bs - dn; x += nx * q; y += ny * q; z += nz * q; }
          }
        }
        // max distance from the skinned target
        let md = maxD * (1 - pin[i]);
        if (cap && cap[i] < md) md = cap[i];
        const ex = x - Tx, ey = y - Ty, ez = z - Tz, e2 = ex * ex + ey * ey + ez * ez;
        if (e2 > md * md) { const q = md / Math.sqrt(e2); x = Tx + ex * q; y = Ty + ey * q; z = Tz + ez * q; }
        p[k] = x; p[k + 1] = y; p[k + 2] = z;
      }

      // second, cheap self-collision pass: the body push-out above can squeeze layers back together
      if (P.selfCollide && body) {
        const moved = this.moved;
        moved.fill(0);
        this._selfCollide(selfTh, 0, (P.selfCompliance || 0) / (h * h), 0, moved);
        // The body has the last word. That pass can push a layer into the body (a sleeve wall squeezed between arm and
        // torso, with less room than the layer distance); left until the next substep, the vertex could be past the
        // middle of the arm and get pushed out on the far side: the arm broke out of its sleeve. So every vertex it
        // moved is pushed back out of the body now (position only; same no-bounce rule as the contact pass above).
        for (let i = 0; i < n; i++) {
          if (!moved[i] || w[i] === 0 || body.cand[MAXC * i] < 0) continue;
          const k = 3 * i;
          bp[0] = p[k]; bp[1] = p[k + 1]; bp[2] = p[k + 2];
          pv[0] = prev[k]; pv[1] = prev[k + 1]; pv[2] = prev[k + 2];
          if (body.col.resolve(i, body.cand, bSep, bp, bAl ? bTh - bAl[i] : bTh, 0, prev[k], prev[k + 1], prev[k + 2], pv)) {
            p[k] = bp[0]; p[k + 1] = bp[1]; p[k + 2] = bp[2];
            prev[k] = pv[0]; prev[k + 1] = pv[1]; prev[k + 2] = pv[2];
          }
        }
      }

      const inv = 1 / h;
      for (let k = 0, m = 3 * n; k < m; k++) v[k] = (p[k] - prev[k]) * inv;
    }
  }

  // Self-collision: vertices of different parts of the cloth are kept at least `th` apart (cloth thickness), with
  // friction on their relative sliding. Pairs closer than 2·th in the REST shape are skipped: they are neighbours
  // on the same panel, held by the stretch/bend constraints, not separate layers.
  // Broadphase once per frame (_buildSelfPairs: every pair within 2·th, so layers approaching during the frame are
  // already listed); each substep only walks that short pair list.
  _buildSelfPairs(th) {
    const n = this.n, p = this.p, w = this.w, R = this.rest, cs = 2 * th, inv = 1 / cs;
    if (!this._sStart || this._sCell.length !== n) {
      let size = 1; while (size < 4 * n) size <<= 1;
      this._sMask = size - 1; this._sStart = new Int32Array(size + 1); this._sCur = new Int32Array(size + 1);
      this._sCell = new Int32Array(n); this._sItems = new Int32Array(n);
      this._pairs = new Int32Array(8 * n); this._np = 0;
    }
    const mask = this._sMask, start = this._sStart, cur = this._sCur, cell = this._sCell, items = this._sItems;
    const key = (x, y, z) => ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) & mask;
    start.fill(0);
    for (let i = 0; i < n; i++) {
      const c = key(Math.floor(p[3 * i] * inv), Math.floor(p[3 * i + 1] * inv), Math.floor(p[3 * i + 2] * inv));
      cell[i] = c; start[c + 1]++;
    }
    for (let c = 1; c <= mask + 1; c++) start[c] += start[c - 1];
    cur.set(start);
    for (let i = 0; i < n; i++) items[cur[cell[i]]++] = i;
    const r2 = cs * cs, ex2 = 4 * th * th;
    let pairs = this._pairs, np = 0;
    for (let i = 0; i < n; i++) {
      const cx = Math.floor(p[3 * i] * inv), cy = Math.floor(p[3 * i + 1] * inv), cz = Math.floor(p[3 * i + 2] * inv);
      for (let dz = -1; dz <= 1; dz++)
        for (let dy = -1; dy <= 1; dy++)
          for (let dx = -1; dx <= 1; dx++) {
            const c = key(cx + dx, cy + dy, cz + dz);
            for (let s = start[c], e = start[c + 1]; s < e; s++) {
              const j = items[s];
              if (j <= i || w[i] + w[j] === 0) continue;
              const ki = 3 * i, kj = 3 * j;
              const ex = p[kj] - p[ki], ey = p[kj + 1] - p[ki + 1], ez = p[kj + 2] - p[ki + 2];
              if (ex * ex + ey * ey + ez * ez >= r2) continue;
              const rx = R[kj] - R[ki], ry = R[kj + 1] - R[ki + 1], rz = R[kj + 2] - R[ki + 2];
              if (rx * rx + ry * ry + rz * rz < ex2) continue; // neighbours on the same panel
              if (np + 2 > pairs.length) { const g = new Int32Array(pairs.length * 2); g.set(pairs); pairs = this._pairs = g; }
              pairs[np++] = i; pairs[np++] = j;
            }
          }
    }
    this._np = np;
  }

  // XPBD contact: inequality constraint C = d − th ≥ 0 per listed pair, compliance `at` (= α / h², 0 = rigid):
  // Δλ = −C / (wi + wj + α̃), applied only while C < 0.
  _selfCollide(th, fr, at = 0, muS = 0, moved = null) {
    if (!(th > 0) || !this._pairs) return;
    const p = this.p, prev = this.prev, w = this.w, pairs = this._pairs, th2 = th * th;
    for (let q = 0, m = this._np; q < m; q += 2) {
      const i = pairs[q], j = pairs[q + 1], wi = w[i], wj = w[j], ws = wi + wj;
      const ki = 3 * i, kj = 3 * j;
      const ex = p[kj] - p[ki], ey = p[kj + 1] - p[ki + 1], ez = p[kj + 2] - p[ki + 2], d2 = ex * ex + ey * ey + ez * ez;
      if (d2 >= th2 || d2 < 1e-14) continue;
      const d = Math.sqrt(d2), nx = ex / d, ny = ey / d, nz = ez / d, push = (th - d) / (ws + at);
      p[ki] -= nx * push * wi; p[ki + 1] -= ny * push * wi; p[ki + 2] -= nz * push * wi;
      p[kj] += nx * push * wj; p[kj + 1] += ny * push * wj; p[kj + 2] += nz * push * wj;
      if (moved) { moved[i] = 1; moved[j] = 1; }
      if (fr > 0) {
        // damp the layers' relative sliding this substep
        const vx = (p[kj] - prev[kj]) - (p[ki] - prev[ki]), vy = (p[kj + 1] - prev[kj + 1]) - (p[ki + 1] - prev[ki + 1]), vz = (p[kj + 2] - prev[kj + 2]) - (p[ki + 2] - prev[ki + 2]);
        const vn = vx * nx + vy * ny + vz * nz, ux = vx - vn * nx, uy = vy - vn * ny, uz = vz - vn * nz;
        // Coulomb: limited by how hard the layers were pushed apart (th − d)
        const f = coulomb(Math.hypot(ux, uy, uz), th - d, muS, fr) / ws;
        const tx = ux * f, ty = uy * f, tz = uz * f;
        p[ki] += tx * wi; p[ki + 1] += ty * wi; p[ki + 2] += tz * wi;
        p[kj] -= tx * wj; p[kj + 1] -= ty * wj; p[kj + 2] -= tz * wj;
      }
    }
  }

  // XPBD distance constraints, one Gauss-Seidel pass (λ starts at 0: small-steps form)
  _solve(idx, L, at) {
    const p = this.p, w = this.w;
    for (let c = 0, m = idx.length; c < m; c += 2) {
      const a = idx[c], b = idx[c + 1], wa = w[a], wb = w[b];
      const ka = 3 * a, kb = 3 * b;
      const dx = p[kb] - p[ka], dy = p[kb + 1] - p[ka + 1], dz = p[kb + 2] - p[ka + 2];
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (d < 1e-9) continue;
      const s = -(d - L[c >> 1]) / ((wa + wb + at) * d); // Δλ / d
      p[ka] -= wa * s * dx; p[ka + 1] -= wa * s * dy; p[ka + 2] -= wa * s * dz;
      p[kb] += wb * s * dx; p[kb + 1] += wb * s * dy; p[kb + 2] += wb * s * dz;
    }
  }
}

// Area-weighted vertex normals of a triangle mesh (out: Float32Array(n*3)).
export function computeNormals(p, tris, out) {
  out.fill(0);
  for (let t = 0, m = tris.length; t < m; t += 3) {
    const a = 3 * tris[t], b = 3 * tris[t + 1], c = 3 * tris[t + 2];
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    out[a] += nx; out[a + 1] += ny; out[a + 2] += nz;
    out[b] += nx; out[b + 1] += ny; out[b + 2] += nz;
    out[c] += nx; out[c + 1] += ny; out[c + 2] += nz;
  }
  for (let k = 0, m = out.length; k < m; k += 3) {
    const l = Math.hypot(out[k], out[k + 1], out[k + 2]) || 1;
    out[k] /= l; out[k + 1] /= l; out[k + 2] /= l;
  }
  return out;
}
