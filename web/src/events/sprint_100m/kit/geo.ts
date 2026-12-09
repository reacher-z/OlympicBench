// Small geometry helpers: collect transformed primitives per material and merge them into
// one BufferGeometry per material (few draw calls, shared across lanes/instances).
import {
  type BufferGeometry,
  CylinderGeometry,
  Euler,
  Matrix4,
  Quaternion,
  Vector3,
} from 'three/webgpu';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

const _m = new Matrix4();
const _q = new Quaternion();
const _s = new Vector3();
const _p = new Vector3();

export class GeoBatch<K extends string> {
  private readonly parts = new Map<K, BufferGeometry[]>();

  /** Adds `geo` (consumed) transformed by position / rotation (Euler XYZ or quaternion) / scale. */
  add(key: K, geo: BufferGeometry, pos: [number, number, number] = [0, 0, 0], rot?: [number, number, number] | Quaternion, scale?: [number, number, number]): this {
    if (rot instanceof Quaternion) _q.copy(rot);
    else if (rot) _q.setFromEuler(new Euler(rot[0], rot[1], rot[2]));
    else _q.identity();
    _m.compose(_p.set(...pos), _q, scale ? _s.set(...scale) : _s.set(1, 1, 1));
    geo.applyMatrix4(_m);
    // merged geometries must agree on attributes: keep position/normal/uv only
    for (const name of Object.keys(geo.attributes)) {
      if (name !== 'position' && name !== 'normal' && name !== 'uv') geo.deleteAttribute(name);
    }
    const g = geo.index ? geo.toNonIndexed() : geo;
    if (g !== geo) geo.dispose();
    const list = this.parts.get(key) ?? [];
    list.push(g);
    this.parts.set(key, list);
    return this;
  }

  /** Adds `geo` transformed by an explicit matrix. */
  addMatrix(key: K, geo: BufferGeometry, m: Matrix4): this {
    geo.applyMatrix4(m);
    return this.add(key, geo);
  }

  build(): Map<K, BufferGeometry> {
    const out = new Map<K, BufferGeometry>();
    for (const [k, list] of this.parts) {
      const merged = list.length === 1 ? list[0] : mergeGeometries(list, false);
      if (!merged) throw new Error(`GeoBatch: could not merge ${k}`);
      if (merged !== list[0]) list.forEach((g) => g.dispose());
      merged.computeBoundingSphere();
      out.set(k, merged);
    }
    this.parts.clear();
    return out;
  }
}

/** A cylinder (radius r) between two points. */
export function tube(a: [number, number, number], b: [number, number, number], r: number, seg = 10): { geo: BufferGeometry; pos: [number, number, number]; rot: Quaternion } {
  const va = new Vector3(...a);
  const vb = new Vector3(...b);
  const dir = vb.clone().sub(va);
  const len = dir.length();
  const geo = new CylinderGeometry(r, r, len, seg, 1, false);
  const rot = new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), dir.normalize());
  const mid = va.add(vb).multiplyScalar(0.5);
  return { geo, pos: [mid.x, mid.y, mid.z], rot };
}
