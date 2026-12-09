// Instanced structural members (truss chords, diagonals, mast legs, purlins): every member is
// one instance of a unit box/cylinder stretched between two points. Whole trusses, towers
// and roof grids become one draw call each.
import {
  BoxGeometry,
  type BufferGeometry,
  CylinderGeometry,
  InstancedMesh,
  type Material,
  Matrix4,
  Quaternion,
  Vector3,
} from 'three/webgpu';

const Z = new Vector3(0, 0, 1);

export class Struts {
  private readonly items: { a: Vector3; b: Vector3; w: number; h: number }[] = [];

  /** member from a to b with cross-section w x h (m) */
  add(a: Vector3, b: Vector3, w: number, h = w): this {
    if (a.distanceToSquared(b) < 1e-8) return this;
    this.items.push({ a: a.clone(), b: b.clone(), w, h });
    return this;
  }

  get length(): number {
    return this.items.length;
  }

  /** Builds one InstancedMesh (round = cylinders, else boxes). */
  build(material: Material, round = false): InstancedMesh {
    const geo: BufferGeometry = round
      ? new CylinderGeometry(0.5, 0.5, 1, 8, 1).rotateX(Math.PI / 2).translate(0, 0, 0.5)
      : new BoxGeometry(1, 1, 1).translate(0, 0, 0.5);
    const mesh = new InstancedMesh(geo, material, Math.max(1, this.items.length));
    const m = new Matrix4();
    const q = new Quaternion();
    const d = new Vector3();
    const s = new Vector3();
    this.items.forEach((it, i) => {
      d.subVectors(it.b, it.a);
      const len = d.length();
      q.setFromUnitVectors(Z, d.divideScalar(len));
      m.compose(it.a, q, s.set(it.w, it.h, len));
      mesh.setMatrixAt(i, m);
    });
    mesh.count = this.items.length;
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    return mesh;
  }
}

/**
 * Triangular (3-chord) truss between two points: chords, verticals and alternating
 * diagonals. `up` orients the triangle; depth = truss height, width = chord spacing.
 */
export function addTruss(
  st: Struts,
  a: Vector3,
  b: Vector3,
  up: Vector3,
  depth: number,
  width: number,
  panel: number,
  chord = 0.18,
  web = 0.09,
): void {
  const dir = new Vector3().subVectors(b, a);
  const len = dir.length();
  dir.divideScalar(len);
  const side = new Vector3().crossVectors(dir, up).normalize().multiplyScalar(width / 2);
  const down = new Vector3().crossVectors(side, dir).normalize().multiplyScalar(-depth);
  const n = Math.max(1, Math.round(len / panel));
  const top1 = (t: number) => a.clone().addScaledVector(dir, t * len).add(side);
  const top2 = (t: number) => a.clone().addScaledVector(dir, t * len).sub(side);
  const bot = (t: number) => a.clone().addScaledVector(dir, t * len).add(down);
  st.add(top1(0), top1(1), chord).add(top2(0), top2(1), chord).add(bot(0), bot(1), chord);
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    st.add(top1(t), top2(t), web).add(top1(t), bot(t), web).add(top2(t), bot(t), web);
    if (i < n) {
      const t2 = (i + 1) / n;
      if (i % 2 === 0) {
        st.add(top1(t), bot(t2), web).add(top2(t), bot(t2), web);
      } else {
        st.add(bot(t), top1(t2), web).add(bot(t), top2(t2), web);
      }
    }
  }
}

/** Square lattice mast from base to top with X bracing; tapers from w0 to w1. */
export function addLatticeMast(st: Struts, base: Vector3, height: number, w0: number, w1: number, panel: number, leg = 0.32, brace = 0.12): void {
  const corners = [
    [1, 1],
    [-1, 1],
    [-1, -1],
    [1, -1],
  ];
  const at = (k: number, z: number) => {
    const t = z / height;
    const w = (w0 + (w1 - w0) * t) / 2;
    return new Vector3(base.x + corners[k][0] * w, base.y + corners[k][1] * w, base.z + z);
  };
  for (let k = 0; k < 4; k++) st.add(at(k, 0), at(k, height), leg);
  const n = Math.max(1, Math.round(height / panel));
  for (let i = 0; i <= n; i++) {
    const z0 = (height * i) / n;
    for (let k = 0; k < 4; k++) {
      const k2 = (k + 1) % 4;
      st.add(at(k, z0), at(k2, z0), brace);
      if (i < n) {
        const z1 = (height * (i + 1)) / n;
        st.add(at(k, z0), at(k2, z1), brace * 0.8);
        st.add(at(k2, z0), at(k, z1), brace * 0.8);
      }
    }
  }
}
