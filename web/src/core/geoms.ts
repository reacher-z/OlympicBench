// Builds three.js meshes for MuJoCo geoms from the .olyr header (MuJoCo size semantics:
// box = half extents, sphere = radius, capsule/cylinder = radius + half length along
// local z, ellipsoid = radii, plane = half extents in local xy, 0 = infinite).
import {
  BoxGeometry,
  type BufferGeometry,
  CapsuleGeometry,
  Color,
  CylinderGeometry,
  type Material,
  Mesh,
  MeshStandardMaterial,
  PlaneGeometry,
  SRGBColorSpace,
  SphereGeometry,
} from 'three/webgpu';
import type { OlyrGeom } from './types';
import { applyMjPose } from '../kinematics/convert';

/** Rendered extent for MuJoCo infinite planes (size 0). */
export const INFINITE_PLANE_HALF = 400;

export interface GeomMaterialOptions {
  roughness?: number;
  metalness?: number;
  polygonOffset?: number;
}

/** MuJoCo's default viewer shows geom groups 0-2; 3-5 are collision/helper groups. */
export function isVisibleGeom(g: OlyrGeom): boolean {
  return (g.group ?? 0) < 3 && (g.rgba?.[3] ?? 1) > 0.001;
}

export function rgbaColor(rgba: OlyrGeom['rgba'], out = new Color()): Color {
  return out.setRGB(rgba[0], rgba[1], rgba[2], SRGBColorSpace);
}

/**
 * Caches geometries by (type, size) and materials by (rgba, options) so many lanes and
 * entrants share GPU resources. Objects it creates are flagged as shared.
 */
export class GeomFactory {
  private readonly geometries = new Map<string, BufferGeometry>();
  private readonly materials = new Map<string, Material>();
  private readonly segments: number;

  constructor(opts: { segments?: number } = {}) {
    this.segments = opts.segments ?? 24;
  }

  geometry(g: Pick<OlyrGeom, 'type' | 'size'>): BufferGeometry | null {
    const s = g.size ?? [];
    const key = `${g.type}:${s.map((v) => v.toFixed(5)).join(',')}`;
    let geo = this.geometries.get(key) ?? null;
    if (geo) return geo;
    const seg = this.segments;
    switch (g.type) {
      case 'box':
        geo = new BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
        break;
      case 'sphere':
        geo = new SphereGeometry(s[0], seg, Math.max(8, seg >> 1));
        break;
      case 'ellipsoid':
        geo = new SphereGeometry(1, seg, Math.max(8, seg >> 1)).scale(s[0], s[1], s[2]);
        break;
      case 'capsule':
        geo = new CapsuleGeometry(s[0], 2 * (s[1] ?? 0), Math.max(4, seg >> 2), seg).rotateX(Math.PI / 2);
        break;
      case 'cylinder':
        geo = new CylinderGeometry(s[0], s[0], 2 * (s[1] ?? 0), seg).rotateX(Math.PI / 2);
        break;
      case 'plane': {
        const hx = s[0] > 0 ? s[0] : INFINITE_PLANE_HALF;
        const hy = s[1] > 0 ? s[1] : INFINITE_PLANE_HALF;
        geo = new PlaneGeometry(2 * hx, 2 * hy);
        break;
      }
      default:
        return null; // meshes come from g1.glb (robot/rig.ts)
    }
    this.geometries.set(key, geo);
    return geo;
  }

  material(rgba: OlyrGeom['rgba'], opts: GeomMaterialOptions = {}): Material {
    const key = `${rgba.map((v) => v.toFixed(3)).join(',')}|${opts.roughness ?? ''}|${opts.metalness ?? ''}|${opts.polygonOffset ?? 0}`;
    let mat = this.materials.get(key);
    if (!mat) {
      const m = new MeshStandardMaterial({
        color: rgbaColor(rgba),
        roughness: opts.roughness ?? 0.75,
        metalness: opts.metalness ?? 0.0,
        transparent: rgba[3] < 0.999,
        opacity: rgba[3],
      });
      if (opts.polygonOffset) {
        m.polygonOffset = true;
        m.polygonOffsetFactor = -opts.polygonOffset;
        m.polygonOffsetUnits = -opts.polygonOffset;
      }
      mat = m;
      this.materials.set(key, mat);
    }
    return mat;
  }

  /**
   * A mesh for a primitive geom placed at its (pos, quat) relative to the parent frame,
   * or null for mesh geoms / invisible geoms.
   */
  mesh(g: OlyrGeom, opts: GeomMaterialOptions & { material?: Material } = {}): Mesh | null {
    if (!isVisibleGeom(g)) return null;
    const geo = this.geometry(g);
    if (!geo) return null;
    const mesh = new Mesh(geo, opts.material ?? this.material(g.rgba, opts));
    mesh.name = g.name || g.type;
    applyMjPose(mesh, g.pos, g.quat);
    mesh.castShadow = g.type !== 'plane';
    mesh.receiveShadow = true;
    mesh.userData.sharedGeometry = true;
    mesh.userData.sharedMaterial = opts.material === undefined;
    mesh.userData.geom = g;
    return mesh;
  }

  dispose(): void {
    for (const g of this.geometries.values()) g.dispose();
    for (const m of this.materials.values()) m.dispose();
    this.geometries.clear();
    this.materials.clear();
  }
}

/** Half extents of a geom's world-aligned bounding box in its parent frame. */
export function geomHalfExtents(g: OlyrGeom): [number, number, number] {
  const s = g.size ?? [];
  let local: [number, number, number];
  switch (g.type) {
    case 'box':
    case 'ellipsoid':
      local = [s[0], s[1], s[2]];
      break;
    case 'sphere':
      local = [s[0], s[0], s[0]];
      break;
    case 'capsule':
      local = [s[0], s[0], s[0] + (s[1] ?? 0)];
      break;
    case 'cylinder':
      local = [s[0], s[0], s[1] ?? 0];
      break;
    case 'plane':
      local = [s[0] > 0 ? s[0] : INFINITE_PLANE_HALF, s[1] > 0 ? s[1] : INFINITE_PLANE_HALF, 0];
      break;
    default:
      local = [s[0] ?? 0, s[1] ?? 0, s[2] ?? 0];
  }
  // rotate the box: |R| * half
  const [w, x, y, z] = g.quat;
  const r = [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
  const out: [number, number, number] = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    out[i] = Math.abs(r[i * 3]) * local[0] + Math.abs(r[i * 3 + 1]) * local[1] + Math.abs(r[i * 3 + 2]) * local[2];
  }
  return out;
}
