// Lens-proximity dissolve for venue structure. Director rigs orbit and dolly freely, and when a
// camera passes through a mast, a stand rail or a crowd card the frame would fill with one
// flat colour. Every opaque, non-flat venue material gets a screen-space dithered mask that
// thins the surface out over the last few metres in front of the lens; TRAA resolves the
// dither into a soft fade. Ground, water and other flat surfaces keep their full coverage.
import { BackSide, Box3, type Material, type Mesh, NormalBlending, type Object3D } from 'three/webgpu';
import { distance, float, frameId, interleavedGradientNoise, cameraPosition, positionWorld, screenCoordinate, smoothstep, vec2 } from 'three/tsl';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;

export interface NearFadeOptions {
  /** fully dissolved closer than this (m) */
  near?: number;
  /** fully solid beyond this (m) */
  far?: number;
}

/** Collects the materials a near-camera dissolve applies to (opaque, front-or-double sided, on non-flat meshes). */
export function nearFadeMaterials(root: Object3D): Material[] {
  const flat = new Set<Material>();
  const keep = new Set<Material>();
  const box = new Box3();
  root.updateMatrixWorld(true);
  root.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh || !m.geometry) return;
    const mats = (Array.isArray(m.material) ? m.material : [m.material]).filter(Boolean) as Material[];
    if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
    box.copy(m.geometry.boundingBox!).applyMatrix4(m.matrixWorld);
    const sx = box.max.x - box.min.x;
    const sy = box.max.y - box.min.y;
    const sz = box.max.z - box.min.z;
    const isFlat = sz < 0.35 && Math.max(sx, sy) > 2.5 && !(m as { isInstancedMesh?: boolean }).isInstancedMesh;
    for (const mat of mats) {
      if (isFlat || o.userData.noNearFade || mat.userData.noNearFade) flat.add(mat);
      else if (mat.side !== BackSide && mat.blending === NormalBlending && !mat.transparent && mat.depthWrite !== false) keep.add(mat);
    }
  });
  return [...keep].filter((m) => !flat.has(m) && (m as { isNodeMaterial?: boolean }).isNodeMaterial);
}

/** Adds the dissolve to every eligible venue material under root. */
export function applyNearFade(root: Object3D, o: NearFadeOptions = {}): number {
  const near = o.near ?? 0.5;
  const far = o.far ?? 3.0;
  const mats = nearFadeMaterials(root);
  for (const mat of mats) {
    const m = mat as Material & { maskNode: N; userData: Record<string, unknown> };
    if (m.userData.nearFade) continue;
    const d: N = distance(positionWorld, cameraPosition);
    const cover: N = smoothstep(float(near), float(far), d);
    const ign: N = interleavedGradientNoise(screenCoordinate.xy.add(vec2(float(frameId).mod(64).mul(5.588238), 0)));
    const visible: N = cover.greaterThan(ign.mul(0.98).add(0.01));
    m.maskNode = m.maskNode ? (m.maskNode as N).and(visible) : visible;
    m.userData.nearFade = true;
    m.needsUpdate = true;
  }
  return mats.length;
}
