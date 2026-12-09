// Detailed crossbar (high jump / pole vault) for the FK-driven `crossbar` body: glossy
// fibreglass tube with the header's stripe bands painted in the shader, rounded end
// pieces, all in the body frame so a knocked bar falls exactly as recorded.
import { Color, CylinderGeometry, Group, Mesh, MeshPhysicalNodeMaterial, SRGBColorSpace } from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { abs, float, mix, mx_fractal_noise_float, positionLocal, smoothstep, vec3 } from 'three/tsl';
import type { OlyrBody, OlyrGeom } from '../core/types';
import { applyMjPose } from '../kinematics/convert';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;

const srgb = (g: OlyrGeom) => new Color().setRGB(g.rgba[0], g.rgba[1], g.rgba[2], SRGBColorSpace);

/** Axis (body frame) of a cylinder geom: its local z rotated by the geom quat. */
function cylAxis(g: OlyrGeom): 'x' | 'y' | 'z' {
  const [w, x, y, z] = g.quat;
  const ax = 2 * (x * z + w * y);
  const ay = 2 * (y * z - w * x);
  const az = 1 - 2 * (x * x + y * y);
  const m = Math.max(Math.abs(ax), Math.abs(ay), Math.abs(az));
  return m === Math.abs(ay) ? 'y' : m === Math.abs(ax) ? 'x' : 'z';
}

export function isCrossbarBody(body: OlyrBody): boolean {
  return body.name === 'crossbar' || body.name.startsWith('crossbar');
}

/** Builds the crossbar visual for a crossbar body, or null if it has no rod geom. */
export function buildCrossbar(body: OlyrBody): Group | null {
  const cyl = body.geoms.filter((g) => g.type === 'cylinder' || g.type === 'capsule');
  if (!cyl.length) return null;
  const rod = cyl.reduce((a, b) => ((b.size[1] ?? 0) > (a.size[1] ?? 0) ? b : a));
  const stripes = cyl.filter((g) => g !== rod);
  const axis = cylAxis(rod);
  const r = rod.size[0];
  const half = rod.size[1] ?? 1;
  const group = new Group();
  group.name = 'crossbar-detail';

  const mat = new MeshPhysicalNodeMaterial();
  const base = srgb(rod);
  const p: N = positionLocal;
  const along: N = axis === 'y' ? p.y : axis === 'x' ? p.x : p.z;
  let col: N = vec3(base.r, base.g, base.b);
  for (const s of stripes) {
    const c = srgb(s);
    const center = axis === 'y' ? s.pos[1] : axis === 'x' ? s.pos[0] : s.pos[2];
    const sh = s.size[1] ?? 0.1;
    const k = float(1).sub(smoothstep(sh - 0.003, sh + 0.003, abs(along.sub(center))));
    col = mix(col, vec3(c.r, c.g, c.b), k);
  }
  const fibre = mx_fractal_noise_float(vec3(along.mul(40), p.x.mul(400), p.z.mul(400)), 2, 2, 0.5);
  mat.colorNode = col.mul(fibre.mul(0.035).add(1));
  mat.roughnessNode = float(0.32).add(fibre.mul(0.05));
  mat.clearcoat = 1;
  mat.clearcoatRoughness = 0.08;
  mat.name = 'equipment:crossbar';
  const geo = new CylinderGeometry(r, r, 2 * half, 28, 1, false);
  if (axis === 'x') geo.rotateZ(Math.PI / 2);
  else if (axis === 'z') geo.rotateX(Math.PI / 2);
  const tube = new Mesh(geo, mat);
  tube.position.set(rod.pos[0], rod.pos[1], rod.pos[2]);
  tube.castShadow = true;
  tube.receiveShadow = true;
  tube.name = 'crossbar-rod';
  group.add(tube);

  // end pieces: rounded composite blocks that sit on the pegs
  const endMat = new MeshPhysicalNodeMaterial({ roughness: 0.4, clearcoat: 0.6, clearcoatRoughness: 0.25 });
  for (const g of body.geoms.filter((x) => x.type === 'box')) {
    const c = srgb(g);
    endMat.color = c;
    const s = g.size;
    const m = new Mesh(new RoundedBoxGeometry(2 * s[0], 2 * s[1], 2 * s[2], 3, Math.min(s[0], s[1], s[2]) * 0.45), endMat);
    applyMjPose(m, g.pos, g.quat);
    m.castShadow = true;
    m.receiveShadow = true;
    m.name = g.name;
    group.add(m);
    // short end cap closing the tube
    const cap = new Mesh(new CylinderGeometry(r * 1.06, r * 1.06, 0.012, 20), endMat);
    if (axis === 'x') cap.rotation.z = Math.PI / 2;
    else if (axis === 'z') cap.rotation.x = Math.PI / 2;
    const side = Math.sign(axis === 'y' ? g.pos[1] : axis === 'x' ? g.pos[0] : g.pos[2]) || 1;
    cap.position.set(rod.pos[0], rod.pos[1], rod.pos[2]);
    if (axis === 'y') cap.position.y += side * (half + 0.006);
    else if (axis === 'x') cap.position.x += side * (half + 0.006);
    else cap.position.z += side * (half + 0.006);
    group.add(cap);
  }
  return group;
}
