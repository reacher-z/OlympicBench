// Detailed hurdle for hurdles_110m, built in the hurdle body frame from the header geoms
// (exact footprint, height and stripe positions) and driven by FK through
// EventScene.equipmentFactory, so knocked hurdles topple exactly as recorded.
//
// Parts: white lacquered top board with black bands painted in the shader at the header's
// stripe positions, brushed-aluminium uprights with telescoping inner tube, collar and
// spring pin, powder-coated steel L-feet with rubber end caps and sliding counterweights,
// board clamps.
import {
  type BufferGeometry,
  Color,
  CylinderGeometry,
  Group,
  type Material,
  Mesh,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  SphereGeometry,
  BoxGeometry,
  type Node,
} from 'three/webgpu';
import { abs, clamp, float, fwidth, max, mix, positionLocal, vec3 } from 'three/tsl';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import type { OlyrBody, OlyrGeom } from '../core/types';
import { GeoBatch } from '../events/sprint_100m/kit/geo';
import { kitMaterial } from '../events/sprint_100m/kit/materials';

type Part = 'board' | 'alu' | 'steel' | 'powder' | 'rubber';

export function isHurdleBody(body: OlyrBody): boolean {
  return body.role === 'equipment' && /^hurdle_\d+$/.test(body.name);
}

/** Geom role inside a hurdle body: `hurdle_3_upright_left` -> `upright_left`. */
export function hurdlePart(body: OlyrBody, g: OlyrGeom): string {
  return g.name.startsWith(`${body.name}_`) ? g.name.slice(body.name.length + 1) : g.name;
}

interface HurdleGeoms {
  parts: Map<Part, BufferGeometry>;
  board: Material;
}

const cache = new Map<string, HurdleGeoms>();

function boardMaterial(stripes: OlyrGeom[]): Material {
  const m = new MeshPhysicalNodeMaterial({ color: new Color('#f4f4f1'), roughness: 0.28, metalness: 0, clearcoat: 0.7, clearcoatRoughness: 0.1 });
  m.name = 'hurdle:board';
  const y = positionLocal.y;
  const fw = max(fwidth(y), float(1e-5));
  let black: Node<'float'> = float(0);
  for (const s of stripes) {
    const cov = clamp(float(s.size[1]).sub(abs(y.sub(s.pos[1]))).div(fw).add(0.5), 0, 1);
    black = max(black, cov);
  }
  m.colorNode = mix(vec3(0.9, 0.9, 0.88), vec3(0.012, 0.013, 0.016), black);
  m.roughnessNode = mix(float(0.26), float(0.34), black);
  return m;
}

function buildGeoms(body: OlyrBody): HurdleGeoms {
  const key = JSON.stringify(body.geoms.map((g) => [hurdlePart(body, g), g.type, g.size, g.pos, g.quat]));
  const hit = cache.get(key);
  if (hit) return hit;
  const b = new GeoBatch<Part>();
  const stripes: OlyrGeom[] = [];
  let boardTop = 0.26;
  let uprightTop = 0.23;
  const uprights: OlyrGeom[] = [];
  for (const g of body.geoms) {
    const part = hurdlePart(body, g);
    const [hx, hy, hz] = g.size;
    const [x, y, z] = g.pos;
    if (part.startsWith('stripe')) {
      stripes.push(g);
    } else if (part === 'topbar') {
      const geo = new RoundedBoxGeometry(2 * hx, 2 * hy, 2 * hz, 3, Math.min(hx, hz) * 0.55);
      b.add('board', geo, [x, y, z]);
      boardTop = z + hz;
      // board clamps over the upright tops
      for (const s of [-1, 1]) {
        const cy = s * (hy - 0.04);
        b.add('steel', new BoxGeometry(2 * hx + 0.008, 0.022, 2 * hz + 0.006), [x, cy, z]);
      }
    } else if (part.startsWith('upright')) {
      uprights.push(g);
      uprightTop = Math.max(uprightTop, z + hz);
    } else if (part.startsWith('base')) {
      b.add('powder', new BoxGeometry(2 * hx - 0.02, 2 * hy, 2 * hz), [x, y, z]);
      for (const s of [-1, 1]) b.add('rubber', new BoxGeometry(0.014, 2 * hy + 0.004, 2 * hz + 0.004), [x + s * (hx - 0.006), y, z + 0.001]);
    } else if (part.startsWith('weight')) {
      b.add('powder', new RoundedBoxGeometry(2 * hx, 2 * hy, 2 * hz, 2, 0.004), [x, y, z]);
      b.add('alu', new CylinderGeometry(0.004, 0.004, 2 * hy + 0.012, 8).rotateX(0), [x, y, z + hz + 0.002]);
    } else {
      b.add('steel', new BoxGeometry(2 * hx, 2 * hy, 2 * hz), [x, y, z]);
    }
  }
  for (const g of uprights) {
    const [hx, , hz] = g.size;
    const [x, y, z] = g.pos;
    const r = hx * 0.95;
    const z0 = z - hz;
    const z1 = z + hz;
    const mid = z0 + (z1 - z0) * 0.55;
    // outer tube (lower), inner telescoping tube (upper), collar + spring pin, base socket
    b.add('alu', new CylinderGeometry(r, r, mid - z0, 16).rotateX(Math.PI / 2), [x, y, (z0 + mid) / 2]);
    b.add('alu', new CylinderGeometry(r * 0.78, r * 0.78, z1 - mid + 0.004, 16).rotateX(Math.PI / 2), [x, y, (mid + z1) / 2]);
    b.add('steel', new CylinderGeometry(r * 1.25, r * 1.25, 0.012, 16).rotateX(Math.PI / 2), [x, y, mid]);
    b.add('rubber', new SphereGeometry(r * 0.55, 10, 8), [x - r * 1.2, y, mid + 0.01]);
    b.add('steel', new BoxGeometry(0.03, 0.03, 0.02), [x, y, z0 + 0.004]);
    void boardTop;
  }
  void uprightTop;
  const out: HurdleGeoms = { parts: b.build(), board: boardMaterial(stripes) };
  cache.set(key, out);
  return out;
}

/** Visual for one hurdle body (attach to the body's Object3D; it follows FK). */
export function buildHurdle(body: OlyrBody): Group {
  const { parts, board } = buildGeoms(body);
  const g = new Group();
  g.name = `hurdle:${body.name}`;
  for (const [part, geo] of parts) {
    const mat = part === 'board' ? board : kitMaterial(part);
    const mesh = new Mesh(geo, mat);
    mesh.name = `${body.name}:${part}`;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.userData.sharedGeometry = true;
    mesh.userData.sharedMaterial = true;
    g.add(mesh);
  }
  return g;
}

/** Steel the bases are painted in (exported for tests/look tweaks). */
export const HURDLE_BASE_MATERIAL = (): MeshStandardNodeMaterial => kitMaterial('steel') as MeshStandardNodeMaterial;
