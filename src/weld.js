// Weld several mesh pieces (the GLB splits the detailed shirt per material and at UV seams) into one
// vertex set by position, so the cloth is one connected piece and normals are smooth across the seams.
// pieces: [{ pos: Float32Array(n*3), index: Uint32Array }]
// returns { n, map: [Int32Array per piece: piece vertex -> welded vertex], src: Int32Array(n*2) (piece, vertex)
//           of each welded vertex's first occurrence, tris: Uint32Array welded triangles }
export function weldPieces(pieces, eps = 1e-4) {
  const ids = new Map(), src = [], map = [], tris = [];
  const inv = 1 / eps;
  pieces.forEach((pc, pi) => {
    const m = new Int32Array(pc.pos.length / 3);
    for (let i = 0; i < m.length; i++) {
      const key = `${Math.round(pc.pos[3 * i] * inv)},${Math.round(pc.pos[3 * i + 1] * inv)},${Math.round(pc.pos[3 * i + 2] * inv)}`;
      let id = ids.get(key);
      if (id === undefined) { id = src.length / 2; ids.set(key, id); src.push(pi, i); }
      m[i] = id;
    }
    map.push(m);
    for (let t = 0; t < pc.index.length; t += 3) {
      const a = m[pc.index[t]], b = m[pc.index[t + 1]], c = m[pc.index[t + 2]];
      if (a !== b && b !== c && a !== c) tris.push(a, b, c);
    }
  });
  return { n: src.length / 2, map, src: Int32Array.from(src), tris: Uint32Array.from(tris) };
}
