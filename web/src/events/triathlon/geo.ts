// Small geometry helpers: boxes by extents, merged batches, instanced runs.
import { BoxGeometry, type BufferGeometry, CylinderGeometry, ExtrudeGeometry, type Material, Matrix4, Mesh, Quaternion, Shape, Vector2, Vector3 } from 'three/webgpu';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

/** Box spanning [x0,x1] x [y0,y1] x [z0,z1]. */
export function boxGeo(x0: number, x1: number, y0: number, y1: number, z0: number, z1: number): BufferGeometry {
  const g = new BoxGeometry(Math.max(1e-4, x1 - x0), Math.max(1e-4, y1 - y0), Math.max(1e-4, z1 - z0));
  g.translate((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
  return g;
}

/** One mesh from many geometries (all non-indexed or all indexed; mixed sets are normalised). */
export function merged(parts: BufferGeometry[], material: Material, name: string): Mesh {
  const indexed = parts.every((p) => p.index !== null);
  const list = indexed ? parts : parts.map((p) => (p.index ? p.toNonIndexed() : p));
  const geo = mergeGeometries(list, false);
  for (const p of parts) p.dispose();
  if (!geo) throw new Error(`tri: could not merge ${name}`);
  geo.computeBoundingSphere();
  const m = new Mesh(geo, material);
  m.name = name;
  m.castShadow = true;
  m.receiveShadow = true;
  return m;
}

/** Collects geometry per material key and builds one mesh per key. */
export class Batch {
  private readonly parts = new Map<string, { mat: Material; geos: BufferGeometry[]; shadow: boolean }>();

  add(key: string, mat: Material, geo: BufferGeometry, castShadow = true): void {
    let e = this.parts.get(key);
    if (!e) {
      e = { mat, geos: [], shadow: castShadow };
      this.parts.set(key, e);
    }
    e.geos.push(geo);
  }

  build(prefix: string): Mesh[] {
    const out: Mesh[] = [];
    for (const [key, e] of this.parts) {
      if (!e.geos.length) continue;
      const m = merged(e.geos, e.mat, `${prefix}:${key}`);
      m.castShadow = e.shadow;
      out.push(m);
    }
    this.parts.clear();
    return out;
  }
}

/**
 * Prism along x from x0 to x1 with the cross-section `profile` (points (y, z), counter-clockwise
 * seen from +x): chamfered copings, kerbs, rails.
 */
export function prismX(x0: number, x1: number, profile: [number, number][]): BufferGeometry {
  const shape = new Shape(profile.map(([y, z]) => new Vector2(y, z)));
  const g = new ExtrudeGeometry(shape, { depth: x1 - x0, bevelEnabled: false, steps: 1 });
  // local (x, y, z) = (y, z, along) -> world (along + x0, y, z): a cyclic permutation (det +1)
  g.applyMatrix4(new Matrix4().set(0, 0, 1, x0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1));
  g.clearGroups();
  return g;
}

/** Chamfered bar cross-section over [y0,y1] x [z0,z1] (top edges cut by c). */
export function chamferProfile(y0: number, y1: number, z0: number, z1: number, c: number): [number, number][] {
  return [
    [y0, z0],
    [y1, z0],
    [y1, z1 - c],
    [y1 - c, z1],
    [y0 + c, z1],
    [y0, z1 - c],
  ];
}

/** Round tube between two points. */
export function tubeGeo(a: Vector3, b: Vector3, r: number, seg = 8): BufferGeometry {
  const d = new Vector3().subVectors(b, a);
  const len = d.length();
  const g = new CylinderGeometry(r, r, Math.max(1e-4, len), seg, 1);
  g.applyQuaternion(new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), d.normalize()));
  g.translate((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2);
  return g;
}
