// CPU linear-blend skinning to WORLD space — the same math three.js runs on the GPU for a SkinnedMesh:
//   world = meshWorld · bindMatrixInverse · Σ wᵢ (boneWorldᵢ · boneInverseᵢ) · bindMatrix · pos
// Used to get the skinned (animated) target position of every cloth vertex each frame.
import * as THREE from 'three';

const _a = new THREE.Matrix4(), _m = new THREE.Matrix4();

// "mixamorig:LeftArm" / "mixamorigLeftArm" (three.js strips the colon) -> "leftarm"
export const boneKey = (name) => name.replace(/^mixamorig\d*/i, '').replace(/[^a-z0-9]/gi, '').toLowerCase();

// BufferAttribute -> plain Float32Array (handles interleaved / normalized storage through getX…)
export function attrToArray(attr) {
  const n = attr.count, k = attr.itemSize, out = new Float32Array(n * k);
  const get = [attr.getX, attr.getY, attr.getZ, attr.getW];
  for (let i = 0; i < n; i++) for (let c = 0; c < k; c++) out[i * k + c] = get[c].call(attr, i);
  return out;
}

export class Skinner {
  // mesh: a SkinnedMesh (supplies skeleton, bind matrices and world matrix).
  // Optional arrays override the mesh's own geometry (e.g. a welded copy of several pieces).
  constructor(mesh, { positions, joints, weights, normals } = {}) {
    const g = mesh.geometry;
    this.mesh = mesh;
    this.pos = positions || attrToArray(g.attributes.position);
    this.nrm = normals || (positions || !g.attributes.normal ? null : attrToArray(g.attributes.normal));
    this.n = this.pos.length / 3;
    this.joints = joints || Uint16Array.from(attrToArray(g.attributes.skinIndex));
    this.weights = weights || attrToArray(g.attributes.skinWeight);
    this.M = new Float32Array(mesh.skeleton.bones.length * 12);
  }

  // out: Float32Array(n*3) receives world positions; outN (optional) unit normals.
  // Call after scene.updateMatrixWorld().
  // Per-bone mesh-local -> world matrices (12 floats each, column-major 3x4) for the current pose.
  computeMatrices() {
    const mesh = this.mesh, sk = mesh.skeleton, M = this.M;
    sk.update();
    _a.multiplyMatrices(mesh.matrixWorld, mesh.bindMatrixInverse);
    for (let b = 0, nb = sk.bones.length; b < nb; b++) {
      _m.fromArray(sk.boneMatrices, b * 16).premultiply(_a).multiply(mesh.bindMatrix);
      const e = _m.elements, o = b * 12;
      M[o] = e[0]; M[o + 1] = e[1]; M[o + 2] = e[2];
      M[o + 3] = e[4]; M[o + 4] = e[5]; M[o + 5] = e[6];
      M[o + 6] = e[8]; M[o + 7] = e[9]; M[o + 8] = e[10];
      M[o + 9] = e[12]; M[o + 10] = e[13]; M[o + 11] = e[14];
    }
    return M;
  }

  update(out, outN = null) {
    const M = this.computeMatrices();
    const P = this.pos, J = this.joints, W = this.weights;
    for (let i = 0, n = this.n; i < n; i++) {
      const x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
      let ox = 0, oy = 0, oz = 0;
      for (let k = 0; k < 4; k++) {
        const w = W[4 * i + k];
        if (w === 0) continue;
        const o = J[4 * i + k] * 12;
        ox += w * (M[o] * x + M[o + 3] * y + M[o + 6] * z + M[o + 9]);
        oy += w * (M[o + 1] * x + M[o + 4] * y + M[o + 7] * z + M[o + 10]);
        oz += w * (M[o + 2] * x + M[o + 5] * y + M[o + 8] * z + M[o + 11]);
      }
      out[3 * i] = ox; out[3 * i + 1] = oy; out[3 * i + 2] = oz;
    }
    if (outN && this.nrm) {
      // normals: blend the linear part (fine for the rigid / near-rigid bone transforms of a character)
      const Nr = this.nrm;
      for (let i = 0, n = this.n; i < n; i++) {
        const x = Nr[3 * i], y = Nr[3 * i + 1], z = Nr[3 * i + 2];
        let ox = 0, oy = 0, oz = 0;
        for (let k = 0; k < 4; k++) {
          const w = W[4 * i + k];
          if (w === 0) continue;
          const o = J[4 * i + k] * 12;
          ox += w * (M[o] * x + M[o + 3] * y + M[o + 6] * z);
          oy += w * (M[o + 1] * x + M[o + 4] * y + M[o + 7] * z);
          oz += w * (M[o + 2] * x + M[o + 5] * y + M[o + 8] * z);
        }
        const l = Math.hypot(ox, oy, oz) || 1;
        outN[3 * i] = ox / l; outN[3 * i + 1] = oy / l; outN[3 * i + 2] = oz / l;
      }
    }
    return out;
  }
}
