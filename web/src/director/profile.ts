// Clearance-profile rays for the director's scenery probe (scenery.ts). Every profile ray
// starts on the plane y = y0 at a column x = x0 + i·dx and points along -y, so instead of
// raycasting the structure meshes (three tests every triangle of every mesh the ray's
// bounding-sphere check lets through: ~10% of busy CPU in a sprint replay profile), the structure's
// triangles are taken to world space once and binned by the columns they span. A ray then
// tests only the triangles of its column, with three's own Ray.intersectTriangle and the
// same face culling as Mesh.raycast, so the distances match a Raycaster to float precision.
import {
  BackSide,
  type BufferAttribute,
  DoubleSide,
  type InstancedMesh,
  type Layers,
  type Material,
  Matrix4,
  type Mesh,
  Ray,
  Vector3,
} from 'three/webgpu';

const EPS = 1e-7;

export class ProfileCaster {
  /** world-space triangles (9 numbers each), ordered so a hit is a front face when `cull` is set */
  private readonly tri: Float64Array;
  private readonly cull: Uint8Array;
  private readonly zRange: Float64Array;
  private readonly bins = new Map<number, Int32Array>();
  private readonly ray = new Ray();
  private readonly a = new Vector3();
  private readonly b = new Vector3();
  private readonly c = new Vector3();
  private readonly hit = new Vector3();
  readonly triangles: number;

  constructor(
    meshes: readonly Mesh[],
    private readonly x0: number,
    private readonly dx: number,
    layers?: Layers,
  ) {
    const verts: number[] = [];
    const cull: number[] = [];
    const m4 = new Matrix4();
    const inst = new Matrix4();
    const v = [new Vector3(), new Vector3(), new Vector3()];
    for (const mesh of meshes) {
      if (layers && !mesh.layers.test(layers)) continue;
      const im = mesh as unknown as InstancedMesh;
      const count = im.isInstancedMesh ? im.count : 1;
      const pos = mesh.geometry?.getAttribute('position') as BufferAttribute | undefined;
      if (!pos) continue;
      mesh.updateWorldMatrix(true, false);
      for (let n = 0; n < count; n++) {
        if (im.isInstancedMesh) m4.multiplyMatrices(mesh.matrixWorld, im.getMatrixAt(n, inst));
        else m4.copy(mesh.matrixWorld);
        const flip = m4.determinant() < 0;
        forEachTriangle(mesh, (ia, ib, ic, mat) => {
          v[0].fromBufferAttribute(pos, ia).applyMatrix4(m4);
          v[1].fromBufferAttribute(pos, ib).applyMatrix4(m4);
          v[2].fromBufferAttribute(pos, ic).applyMatrix4(m4);
          // Mesh.raycast: BackSide tests (c, b, a) with culling, FrontSide (a, b, c) with
          // culling, DoubleSide (a, b, c) without. A mirrored transform flips the winding.
          const reverse = (mat.side === BackSide) !== flip;
          const order = reverse ? [2, 1, 0] : [0, 1, 2];
          for (const k of order) verts.push(v[k].x, v[k].y, v[k].z);
          cull.push(mat.side === DoubleSide ? 0 : 1);
        });
      }
    }
    this.tri = Float64Array.from(verts);
    this.cull = Uint8Array.from(cull);
    this.triangles = cull.length;
    this.zRange = new Float64Array(this.triangles * 2);
    const lists = new Map<number, number[]>();
    const t = this.tri;
    for (let i = 0; i < this.triangles; i++) {
      const o = i * 9;
      const minX = Math.min(t[o], t[o + 3], t[o + 6]);
      const maxX = Math.max(t[o], t[o + 3], t[o + 6]);
      this.zRange[i * 2] = Math.min(t[o + 2], t[o + 5], t[o + 8]);
      this.zRange[i * 2 + 1] = Math.max(t[o + 2], t[o + 5], t[o + 8]);
      const c0 = Math.ceil((minX - x0) / dx - EPS);
      const c1 = Math.floor((maxX - x0) / dx + EPS);
      for (let col = c0; col <= c1; col++) {
        let l = lists.get(col);
        if (!l) lists.set(col, (l = []));
        l.push(i);
      }
    }
    for (const [col, l] of lists) this.bins.set(col, Int32Array.from(l));
  }

  /**
   * Distance from (x0 + col·dx, y0, z) along -y to the nearest structure triangle within
   * [0, far], or `far` when there is none (what Raycaster.intersectObjects reports).
   */
  cast(col: number, y0: number, z: number, far: number): number {
    const list = this.bins.get(col);
    if (!list) return far;
    const x = this.x0 + col * this.dx;
    const t = this.tri;
    const zr = this.zRange;
    this.ray.origin.set(x, y0, z);
    this.ray.direction.set(0, -1, 0);
    let best = far;
    for (let j = 0; j < list.length; j++) {
      const i = list[j];
      if (z < zr[i * 2] - EPS || z > zr[i * 2 + 1] + EPS) continue;
      const o = i * 9;
      this.a.set(t[o], t[o + 1], t[o + 2]);
      this.b.set(t[o + 3], t[o + 4], t[o + 5]);
      this.c.set(t[o + 6], t[o + 7], t[o + 8]);
      if (!this.ray.intersectTriangle(this.a, this.b, this.c, this.cull[i] === 1, this.hit)) continue;
      const d = this.ray.origin.distanceTo(this.hit);
      if (d <= far && d < best) best = d;
    }
    return best;
  }
}

/** Mesh.raycast's triangle walk: geometry groups (per-group material) and the draw range. */
function forEachTriangle(mesh: Mesh, fn: (a: number, b: number, c: number, mat: Material) => void): void {
  const g = mesh.geometry;
  const material = mesh.material as Material | Material[] | undefined;
  if (!g || !material) return;
  const index = g.getIndex();
  const pos = g.getAttribute('position');
  if (!pos) return;
  const total = index ? index.count : pos.count;
  const at = (k: number) => (index ? index.getX(k) : k);
  const range = g.drawRange;
  const walk = (start: number, end: number, mat: Material) => {
    for (let k = start; k < end; k += 3) fn(at(k), at(k + 1), at(k + 2), mat);
  };
  if (Array.isArray(material)) {
    for (const group of g.groups) {
      const mat = material[group.materialIndex ?? 0];
      if (!mat) continue;
      const start = Math.max(group.start, range.start);
      const end = Math.min(total, group.start + group.count, range.start + range.count);
      walk(start, end, mat);
    }
  } else {
    walk(Math.max(0, range.start), Math.min(total, range.start + range.count), material);
  }
}
