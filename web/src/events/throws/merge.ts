// Static batching for the field dressing: every lane's circle, runway, cage and rails are
// built as many small meshes (posts, caps, feet, lashings, net panels...). Once built they
// never move, so meshes that share a material and shadow flags are baked into one geometry.
// Eight lanes of cages go from several hundred draw calls (plus shadow passes) to a dozen.
import { BufferAttribute, BufferGeometry, Group, type Material, Matrix4, Mesh, type Object3D } from 'three/webgpu';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

interface Bucket {
  material: Material;
  cast: boolean;
  receive: boolean;
  order: number;
  name: string;
  own: boolean;
  geos: BufferGeometry[];
}

function withIndex(g: BufferGeometry): BufferGeometry {
  if (g.index) return g;
  const n = g.attributes.position.count;
  const idx = n > 65535 ? new Uint32Array(n) : new Uint16Array(n);
  for (let i = 0; i < n; i++) idx[i] = i;
  g.setIndex(new BufferAttribute(idx, 1));
  return g;
}

/**
 * Bakes the static meshes under `root` into one mesh per (material, shadow flags, render
 * order, attribute layout), in `root`'s local space. Meshes flagged `userData.keepSeparate`,
 * instanced meshes, multi-material meshes and mirrored transforms are moved over unchanged.
 * Returns the new group; `root` is emptied and the source geometries are disposed.
 */
export function mergeStatic(root: Object3D, name: string): Group {
  root.updateMatrixWorld(true);
  const inv = new Matrix4().copy(root.matrixWorld).invert();
  const rel = new Matrix4();
  const buckets = new Map<string, Bucket>();
  const keep: Mesh[] = [];
  const sources: Mesh[] = [];
  root.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh) return;
    sources.push(m);
  });
  const out = new Group();
  out.name = name;
  for (const m of sources) {
    rel.multiplyMatrices(inv, m.matrixWorld);
    const multi = Array.isArray(m.material);
    if (multi || (m as unknown as { isInstancedMesh?: boolean }).isInstancedMesh || m.userData.keepSeparate || rel.determinant() < 0) {
      keep.push(m);
      continue;
    }
    const g = m.geometry;
    const layout = Object.keys(g.attributes)
      .sort()
      .map((k) => `${k}${g.attributes[k].itemSize}`)
      .join(',');
    const mat = m.material as Material;
    const key = `${mat.uuid}|${m.castShadow ? 1 : 0}${m.receiveShadow ? 1 : 0}|${m.renderOrder}|${layout}`;
    let b = buckets.get(key);
    if (!b) {
      b = { material: mat, cast: m.castShadow, receive: m.receiveShadow, order: m.renderOrder, name: m.name || m.parent?.name || name, own: false, geos: [] };
      buckets.set(key, b);
    }
    if (m.userData.ownMaterial === true) b.own = true;
    const c = withIndex(g.clone());
    c.clearGroups();
    c.applyMatrix4(rel);
    b.geos.push(c);
  }
  for (const b of buckets.values()) {
    const merged = b.geos.length > 1 ? mergeGeometries(b.geos, false) : b.geos[0];
    if (!merged) {
      // incompatible attribute types: fall back to separate meshes in root space
      for (const g of b.geos) out.add(bake(g, b));
      continue;
    }
    if (merged !== b.geos[0]) for (const g of b.geos) g.dispose();
    merged.computeBoundingSphere();
    out.add(bake(merged, b));
  }
  for (const m of keep) {
    rel.multiplyMatrices(inv, m.matrixWorld);
    m.removeFromParent();
    rel.decompose(m.position, m.quaternion, m.scale);
    out.add(m);
  }
  for (const m of sources) {
    if (keep.includes(m)) continue;
    if (m.userData.sharedGeometry !== true) m.geometry.dispose();
    m.removeFromParent();
  }
  return out;
}

function bake(g: BufferGeometry, b: Bucket): Mesh {
  const mesh = new Mesh(g, b.material);
  mesh.castShadow = b.cast;
  mesh.receiveShadow = b.receive;
  mesh.renderOrder = b.order;
  mesh.name = b.name;
  if (b.own) mesh.userData.ownMaterial = true;
  return mesh;
}
