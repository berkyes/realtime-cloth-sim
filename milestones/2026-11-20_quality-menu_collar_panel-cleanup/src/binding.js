// Drive a detailed mesh from a simulated proxy mesh.
// At rest, every detailed vertex is attached to its nearest proxy triangle: barycentric coordinates of the
// closest point on it, plus the offset to the vertex expressed in that point's local frame
// (e1 along the triangle's first edge, n = interpolated vertex normal, e2 = n × e1).
// Each frame the vertex is rebuilt from the deformed proxy: p = Σ bary·corners + c1·e1' + c2·e2' + c3·n'.

const K = 10; // candidate triangles per vertex (by centroid distance) tested exactly

export function bindToProxy(detRest, proxyRest, tris, proxyNormals) {
  const n = detRest.length / 3, nt = tris.length / 3;
  const cen = new Float32Array(nt * 3);
  for (let t = 0; t < nt; t++)
    for (let c = 0; c < 3; c++)
      cen[3 * t + c] = (proxyRest[3 * tris[3 * t] + c] + proxyRest[3 * tris[3 * t + 1] + c] + proxyRest[3 * tris[3 * t + 2] + c]) / 3;
  const tri = new Int32Array(n), bary = new Float32Array(3 * n), off = new Float32Array(3 * n);
  const bestT = new Int32Array(K), bestD = new Float64Array(K), out = new Float64Array(3), fr = new Float64Array(9);
  for (let i = 0; i < n; i++) {
    const x = detRest[3 * i], y = detRest[3 * i + 1], z = detRest[3 * i + 2];
    bestD.fill(Infinity);
    for (let t = 0; t < nt; t++) {
      const dx = cen[3 * t] - x, dy = cen[3 * t + 1] - y, dz = cen[3 * t + 2] - z, d = dx * dx + dy * dy + dz * dz;
      if (d >= bestD[K - 1]) continue;
      let k = K - 1;
      while (k > 0 && bestD[k - 1] > d) { bestD[k] = bestD[k - 1]; bestT[k] = bestT[k - 1]; k--; }
      bestD[k] = d; bestT[k] = t;
    }
    let bt = -1, bd = Infinity, bu = 0, bv = 0, bw = 0;
    for (let k = 0; k < K; k++) {
      const t = bestT[k];
      if (bestD[k] === Infinity) break;
      const d = closestOnTri(x, y, z, proxyRest, tris[3 * t], tris[3 * t + 1], tris[3 * t + 2], out);
      if (d < bd) { bd = d; bt = t; bu = out[0]; bv = out[1]; bw = out[2]; }
    }
    tri[i] = bt; bary[3 * i] = bu; bary[3 * i + 1] = bv; bary[3 * i + 2] = bw;
    frame(proxyRest, proxyNormals, tris, bt, bu, bv, bw, fr);
    const ox = x - fr[0], oy = y - fr[1], oz = z - fr[2];
    off[3 * i] = ox * fr[3] + oy * fr[4] + oz * fr[5];
    off[3 * i + 1] = ox * fr[6] + oy * fr[7] + oz * fr[8];
    off[3 * i + 2] = ox * frameN[0] + oy * frameN[1] + oz * frameN[2]; // normal component (frame() set frameN)
  }
  return { n, tri, bary, off };
}

// Rebuild detailed positions (out) from the current proxy positions and vertex normals.
export function applyBinding(B, proxyPos, proxyNormals, tris, out) {
  const fr = _fr, { n, tri, bary, off } = B;
  for (let i = 0; i < n; i++) {
    frame(proxyPos, proxyNormals, tris, tri[i], bary[3 * i], bary[3 * i + 1], bary[3 * i + 2], fr);
    const a = off[3 * i], b = off[3 * i + 1], c = off[3 * i + 2];
    out[3 * i] = fr[0] + a * fr[3] + b * fr[6] + c * frameN[0];
    out[3 * i + 1] = fr[1] + a * fr[4] + b * fr[7] + c * frameN[1];
    out[3 * i + 2] = fr[2] + a * fr[5] + b * fr[8] + c * frameN[2];
  }
  return out;
}

const _fr = new Float64Array(9);
const frameN = new Float64Array(3);

// fr[0..2] = interpolated point, fr[3..5] = e1, fr[6..8] = e2; frameN = interpolated unit normal
function frame(P, N, tris, t, u, v, w, fr) {
  const a = 3 * tris[3 * t], b = 3 * tris[3 * t + 1], c = 3 * tris[3 * t + 2];
  fr[0] = u * P[a] + v * P[b] + w * P[c];
  fr[1] = u * P[a + 1] + v * P[b + 1] + w * P[c + 1];
  fr[2] = u * P[a + 2] + v * P[b + 2] + w * P[c + 2];
  let nx = u * N[a] + v * N[b] + w * N[c], ny = u * N[a + 1] + v * N[b + 1] + w * N[c + 1], nz = u * N[a + 2] + v * N[b + 2] + w * N[c + 2];
  let l = Math.hypot(nx, ny, nz) || 1;
  nx /= l; ny /= l; nz /= l;
  let ex = P[b] - P[a], ey = P[b + 1] - P[a + 1], ez = P[b + 2] - P[a + 2];
  const dn = ex * nx + ey * ny + ez * nz;
  ex -= dn * nx; ey -= dn * ny; ez -= dn * nz;
  l = Math.hypot(ex, ey, ez) || 1;
  ex /= l; ey /= l; ez /= l;
  fr[3] = ex; fr[4] = ey; fr[5] = ez;
  fr[6] = ny * ez - nz * ey; fr[7] = nz * ex - nx * ez; fr[8] = nx * ey - ny * ex;
  frameN[0] = nx; frameN[1] = ny; frameN[2] = nz;
}

// Closest point on triangle (Ericson, Real-Time Collision Detection 5.1.5). Writes barycentrics to out,
// returns the squared distance.
function closestOnTri(px, py, pz, P, ia, ib, ic, out) {
  const a = 3 * ia, b = 3 * ib, c = 3 * ic;
  const abx = P[b] - P[a], aby = P[b + 1] - P[a + 1], abz = P[b + 2] - P[a + 2];
  const acx = P[c] - P[a], acy = P[c + 1] - P[a + 1], acz = P[c + 2] - P[a + 2];
  const apx = px - P[a], apy = py - P[a + 1], apz = pz - P[a + 2];
  let u, v, w;
  const d1 = abx * apx + aby * apy + abz * apz, d2 = acx * apx + acy * apy + acz * apz;
  const bpx = px - P[b], bpy = py - P[b + 1], bpz = pz - P[b + 2];
  const d3 = abx * bpx + aby * bpy + abz * bpz, d4 = acx * bpx + acy * bpy + acz * bpz;
  const cpx = px - P[c], cpy = py - P[c + 1], cpz = pz - P[c + 2];
  const d5 = abx * cpx + aby * cpy + abz * cpz, d6 = acx * cpx + acy * cpy + acz * cpz;
  const vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
  if (d1 <= 0 && d2 <= 0) { u = 1; v = 0; w = 0; }
  else if (d3 >= 0 && d4 <= d3) { u = 0; v = 1; w = 0; }
  else if (vc <= 0 && d1 >= 0 && d3 <= 0) { const s = d1 / (d1 - d3); u = 1 - s; v = s; w = 0; }
  else if (d6 >= 0 && d5 <= d6) { u = 0; v = 0; w = 1; }
  else if (vb <= 0 && d2 >= 0 && d6 <= 0) { const s = d2 / (d2 - d6); u = 1 - s; v = 0; w = s; }
  else if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const s = (d4 - d3) / (d4 - d3 + (d5 - d6)); u = 0; v = 1 - s; w = s; }
  else { const den = 1 / (va + vb + vc); v = vb * den; w = vc * den; u = 1 - v - w; }
  out[0] = u; out[1] = v; out[2] = w;
  const qx = u * P[a] + v * P[b] + w * P[c] - px, qy = u * P[a + 1] + v * P[b + 1] + w * P[c + 1] - py, qz = u * P[a + 2] + v * P[b + 2] + w * P[c + 2] - pz;
  return qx * qx + qy * qy + qz * qz;
}
