// Per-mesh material classes for the G1 and the vertex attributes the robot shaders read:
//   oPos  vec3  vertex position in the body frame (x forward, y left, z up at q = 0)
//   oNrm  vec3  vertex normal in the body frame
//   oAng  vec2  in-plane coordinates (m) about the nearest actuator axis: linear in position,
//               so interpolation stays exact (theta = atan(y, x), r = length per fragment)
//   oCurv float signed mean curvature (1/m): + convex edges, - cavities
//   oRing vec4  (r, h, c, k) relative to the nearest actuator axis: radial distance r and
//               axial offset h (m) from the joint anchor, c = |n . axis| (1 on end caps),
//               k = actuator radius estimate (m)
//   tangent vec4 anisotropy direction (mesh frame): circumferential on machined end caps,
//               along the link's principal axis elsewhere (brushed grain)
// Actuators sit on the joint axes, so a body's own hinge plus its children's hinges (in
// the body frame) locate every motor housing; end caps get machined lathe rings.
import { BufferAttribute, type BufferGeometry, Matrix4, Quaternion, SphereGeometry, Vector3 } from 'three/webgpu';
import type { OlyrBody, OlyrGeom } from '../core/types';

export type RobotPart =
  | 'frame' // dark structural aluminum (pelvis, hip pitch motors)
  | 'limb' // anodized aluminum links
  | 'cover' // satin polymer covers
  | 'torso' // chest shell: bib, carbon side pods, status LEDs
  | 'head' // helmet + visor print + accent strip
  | 'shoulder' // shoulder roll link: team panel
  | 'hiproll' // hip roll link (upper thigh cover): team panel over the front and sides
  | 'thigh' // hip yaw link: team panel
  | 'shin' // knee link: carbon shin guard + machined knee cap
  | 'foot' // rubber sole, polymer upper
  | 'hand' // rubber grip
  | 'face' // black glass face plate inside the head ring (added geometry, not in g1.glb)
  | 'hidden';

/** Material class per G1 mesh name (left/right stripped). */
const PART_BY_MESH: Record<string, RobotPart> = {
  pelvis: 'frame',
  pelvis_contour_link: 'cover',
  hip_pitch_link: 'frame',
  hip_roll_link: 'hiproll',
  hip_yaw_link: 'thigh',
  knee_link: 'shin',
  ankle_pitch_link: 'limb',
  ankle_roll_link: 'foot',
  waist_yaw_link: 'limb',
  waist_roll_link: 'limb',
  torso_link: 'torso',
  logo_link: 'hidden', // manufacturer lettering; the race bib covers the chest
  head_link: 'head',
  shoulder_pitch_link: 'frame',
  shoulder_roll_link: 'shoulder',
  shoulder_yaw_link: 'limb',
  elbow_link: 'limb',
  wrist_roll_link: 'limb',
  wrist_pitch_link: 'limb',
  wrist_yaw_link: 'limb',
  hand_palm_link: 'hand',
  hand_thumb_0_link: 'hand',
  hand_thumb_1_link: 'hand',
  hand_thumb_2_link: 'hand',
  hand_middle_0_link: 'hand',
  hand_middle_1_link: 'hand',
  hand_index_0_link: 'hand',
  hand_index_1_link: 'hand',
};

export function partForMesh(mesh: string): RobotPart {
  const key = mesh.replace(/^(left|right)_/, '');
  return PART_BY_MESH[key] ?? 'limb';
}

/** +1 for left-side meshes, -1 for right, 0 for the centre line. */
export function sideOfMesh(mesh: string): number {
  return mesh.startsWith('left_') ? 1 : mesh.startsWith('right_') ? -1 : 0;
}

export interface ActuatorAxis {
  pos: Vector3;
  axis: Vector3;
  radius: number;
}

const q = new Quaternion();

function mjQuat(wxyz: ArrayLike<number>, out = q): Quaternion {
  return out.set(wxyz[1], wxyz[2], wxyz[3], wxyz[0]).normalize();
}

/** Actuator radius by joint name (G1 motor sizes, m). */
function actuatorRadius(bodyName: string): number {
  if (/hip|knee/.test(bodyName)) return 0.05;
  if (/waist/.test(bodyName)) return 0.045;
  if (/shoulder|elbow/.test(bodyName)) return 0.038;
  if (/ankle/.test(bodyName)) return 0.028;
  if (/wrist/.test(bodyName)) return 0.026;
  return 0.016;
}

/** Hinge axes in `body`'s frame: its own joints plus its children's joints. */
export function actuatorAxes(body: OlyrBody, children: readonly OlyrBody[]): ActuatorAxis[] {
  const out: ActuatorAxis[] = [];
  for (const j of body.joints) {
    if (j.type !== 'hinge') continue;
    out.push({ pos: new Vector3(...j.pos), axis: new Vector3(...j.axis).normalize(), radius: actuatorRadius(body.name) });
  }
  for (const c of children) {
    const cq = mjQuat(c.quat, new Quaternion());
    const cp = new Vector3(...c.pos);
    for (const j of c.joints) {
      if (j.type !== 'hinge') continue;
      out.push({
        pos: new Vector3(...j.pos).applyQuaternion(cq).add(cp),
        axis: new Vector3(...j.axis).applyQuaternion(cq).normalize(),
        radius: actuatorRadius(c.name),
      });
    }
  }
  return out;
}

const bakeCache = new Map<string, BufferGeometry>();

/**
 * Signed mean curvature per vertex (1/m, + convex, - concave) from welded neighbour
 * normals: drives edge wear highlights and cavity darkening in the shaders.
 */
export function meshCurvature(geo: BufferGeometry): Float32Array {
  const pos = geo.getAttribute('position');
  const nrm = geo.getAttribute('normal');
  const n = pos.count;
  // weld split vertices (hard creases keep separate normals per side)
  const ids = new Int32Array(n);
  const map = new Map<string, number>();
  let m = 0;
  for (let i = 0; i < n; i++) {
    const k = `${Math.round(pos.getX(i) * 2e4)},${Math.round(pos.getY(i) * 2e4)},${Math.round(pos.getZ(i) * 2e4)}`;
    let id = map.get(k);
    if (id === undefined) {
      id = m++;
      map.set(k, id);
    }
    ids[i] = id;
  }
  const P = new Float64Array(m * 3);
  const N = new Float64Array(m * 3);
  for (let i = 0; i < n; i++) {
    const c = ids[i] * 3;
    P[c] = pos.getX(i);
    P[c + 1] = pos.getY(i);
    P[c + 2] = pos.getZ(i);
    N[c] += nrm.getX(i);
    N[c + 1] += nrm.getY(i);
    N[c + 2] += nrm.getZ(i);
  }
  for (let c = 0; c < m; c++) {
    const l = Math.hypot(N[c * 3], N[c * 3 + 1], N[c * 3 + 2]) || 1;
    N[c * 3] /= l;
    N[c * 3 + 1] /= l;
    N[c * 3 + 2] /= l;
  }
  const K = new Float64Array(m);
  const W = new Float64Array(m);
  const index = geo.getIndex();
  const tris = index ? index.count / 3 : n / 3;
  const vi = (t: number) => (index ? index.getX(t) : t);
  const edge = (a: number, b: number) => {
    if (a === b) return;
    const dx = P[b * 3] - P[a * 3];
    const dy = P[b * 3 + 1] - P[a * 3 + 1];
    const dz = P[b * 3 + 2] - P[a * 3 + 2];
    const l2 = dx * dx + dy * dy + dz * dz;
    if (l2 < 1e-12) return;
    const k = ((N[b * 3] - N[a * 3]) * dx + (N[b * 3 + 1] - N[a * 3 + 1]) * dy + (N[b * 3 + 2] - N[a * 3 + 2]) * dz) / l2;
    K[a] += k;
    W[a] += 1;
    K[b] += k;
    W[b] += 1;
  };
  for (let t = 0; t < tris; t++) {
    const a = ids[vi(t * 3)];
    const b = ids[vi(t * 3 + 1)];
    const c = ids[vi(t * 3 + 2)];
    edge(a, b);
    edge(b, c);
    edge(c, a);
  }
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const c = ids[i];
    out[i] = W[c] ? K[c] / W[c] : 0;
  }
  return out;
}
const X = new Vector3(1, 0, 0);
const Y = new Vector3(0, 1, 0);
const Z = new Vector3(0, 0, 1);

/**
 * A copy of a G1 mesh geometry with oPos/oNrm/oRing baked for its geom pose and actuators.
 * Cached per mesh + pose (the G1 is the same model in every event).
 */
export function bakeRobotGeometry(src: BufferGeometry, mesh: string, geom: OlyrGeom, axes: ActuatorAxis[]): BufferGeometry {
  const key = `${mesh}|${geom.pos.map((v) => v.toFixed(5)).join(',')}|${geom.quat.map((v) => v.toFixed(5)).join(',')}`;
  const hit = bakeCache.get(key);
  if (hit) return hit;
  const geo = src.clone();
  if (!geo.getAttribute('normal')) geo.computeVertexNormals();
  const pos = geo.getAttribute('position');
  const nrm = geo.getAttribute('normal');
  const n = pos.count;
  const m = new Matrix4().compose(new Vector3(...geom.pos), mjQuat(geom.quat, new Quaternion()), new Vector3(1, 1, 1));
  const rq = mjQuat(geom.quat, new Quaternion());
  const rqInv = rq.clone().invert();
  const oPos = new Float32Array(n * 3);
  const oNrm = new Float32Array(n * 3);
  const oRing = new Float32Array(n * 4);
  const oAng = new Float32Array(n * 2);
  const tan = new Float32Array(n * 4);
  const e1 = new Vector3();
  const e2 = new Vector3();
  const v = new Vector3();
  const nv = new Vector3();
  const d = new Vector3();
  const t = new Vector3();
  for (let i = 0; i < n; i++) {
    v.fromBufferAttribute(pos, i).applyMatrix4(m);
    oPos.set([v.x, v.y, v.z], i * 3);
  }
  const link = principalAxis(oPos);
  for (let i = 0; i < n; i++) {
    v.set(oPos[i * 3], oPos[i * 3 + 1], oPos[i * 3 + 2]);
    nv.fromBufferAttribute(nrm, i).applyQuaternion(rq).normalize();
    oNrm.set([nv.x, nv.y, nv.z], i * 3);
    let best = Infinity;
    let r = 1;
    let h = 1;
    let c = 0;
    let k = 0;
    let ax: ActuatorAxis | null = null;
    for (const a of axes) {
      d.subVectors(v, a.pos);
      const hh = d.dot(a.axis);
      const rr = Math.sqrt(Math.max(0, d.lengthSq() - hh * hh));
      // prefer the axis whose housing (cylinder of radius k) contains the vertex
      const score = Math.max(0, rr - a.radius) + Math.max(0, Math.abs(hh) - a.radius * 1.4) + 0.25 * d.length();
      if (score < best) {
        best = score;
        r = rr;
        h = hh;
        c = Math.abs(nv.dot(a.axis));
        k = a.radius;
        ax = a;
      }
    }
    oRing.set([r, h, c, k], i * 4);
    let onCap = false;
    if (ax) {
      // in-plane coordinates about the axis in a stable basis (bolt circles on the end caps);
      // unnormalized so the hub of a triangle fan interpolates exactly
      const pick = Math.abs(ax.axis.x) < 0.6 ? X : Math.abs(ax.axis.y) < 0.6 ? Y : Z;
      e1.crossVectors(ax.axis, pick).normalize();
      e2.crossVectors(ax.axis, e1);
      d.subVectors(v, ax.pos);
      oAng.set([d.dot(e1), d.dot(e2)], i * 2);
      onCap = c > 0.8 && r < k * 1.05 && Math.abs(h) < k * 1.6;
      if (onCap) t.crossVectors(ax.axis, d);
    }
    if (!onCap) t.copy(link);
    // project onto the tangent plane; fall back to any perpendicular direction
    t.addScaledVector(nv, -t.dot(nv));
    if (t.lengthSq() < 1e-10) t.crossVectors(nv, Math.abs(nv.z) < 0.9 ? Z : X);
    t.normalize().applyQuaternion(rqInv);
    tan.set([t.x, t.y, t.z, 1], i * 4);
  }
  geo.setAttribute('oPos', new BufferAttribute(oPos, 3));
  geo.setAttribute('oNrm', new BufferAttribute(oNrm, 3));
  geo.setAttribute('oRing', new BufferAttribute(oRing, 4));
  geo.setAttribute('oAng', new BufferAttribute(oAng, 2));
  geo.setAttribute('oCurv', new BufferAttribute(meshCurvature(geo), 1));
  geo.setAttribute('tangent', new BufferAttribute(tan, 4));
  bakeCache.set(key, geo);
  return geo;
}

/** Unit principal axis (largest variance) of a packed xyz point list. */
export function principalAxis(p: Float32Array): Vector3 {
  const n = p.length / 3;
  let mx = 0;
  let my = 0;
  let mz = 0;
  for (let i = 0; i < n; i++) {
    mx += p[i * 3];
    my += p[i * 3 + 1];
    mz += p[i * 3 + 2];
  }
  mx /= n || 1;
  my /= n || 1;
  mz /= n || 1;
  let xx = 0;
  let xy = 0;
  let xz = 0;
  let yy = 0;
  let yz = 0;
  let zz = 0;
  for (let i = 0; i < n; i++) {
    const x = p[i * 3] - mx;
    const y = p[i * 3 + 1] - my;
    const z = p[i * 3 + 2] - mz;
    xx += x * x;
    xy += x * y;
    xz += x * z;
    yy += y * y;
    yz += y * z;
    zz += z * z;
  }
  const a = new Vector3(0.31, 0.27, 0.91).normalize();
  const b = new Vector3();
  for (let it = 0; it < 32; it++) {
    b.set(xx * a.x + xy * a.y + xz * a.z, xy * a.x + yy * a.y + yz * a.z, xz * a.x + yz * a.y + zz * a.z);
    const l = b.length();
    if (l < 1e-12) return new Vector3(0, 0, 1);
    a.copy(b).divideScalar(l);
  }
  return a;
}

/**
 * Face plate in the head ring (body frame of the body carrying head_link, then mapped into the
 * head mesh frame so it follows the head geom pose): an ellipsoid that fills the space under the
 * helmet and behind the face ring, so the head reads as a solid form from every side.
 */
export const FACE_CENTER: readonly [number, number, number] = [-0.006, 0, 0.388];
export const FACE_RADII: readonly [number, number, number] = [0.05, 0.052, 0.047];

export function faceplateGeometry(geom: OlyrGeom): BufferGeometry {
  const key = `faceplate|${geom.pos.map((v) => v.toFixed(5)).join(',')}|${geom.quat.map((v) => v.toFixed(5)).join(',')}`;
  const hit = bakeCache.get(key);
  if (hit) return hit;
  const geo = new SphereGeometry(1, 48, 32);
  // SphereGeometry is y-up: rotate so its poles lie on body z
  geo.rotateX(Math.PI / 2);
  geo.scale(FACE_RADII[0], FACE_RADII[1], FACE_RADII[2]);
  geo.translate(FACE_CENTER[0], FACE_CENTER[1], FACE_CENTER[2]);
  geo.computeVertexNormals();
  // body frame -> head mesh frame (the mesh object gets the head geom pose)
  const m = new Matrix4().compose(new Vector3(...geom.pos), mjQuat(geom.quat, new Quaternion()), new Vector3(1, 1, 1));
  const bodyPos = Float32Array.from(geo.getAttribute('position').array as ArrayLike<number>);
  const bodyNrm = Float32Array.from(geo.getAttribute('normal').array as ArrayLike<number>);
  geo.applyMatrix4(m.clone().invert());
  const n = geo.getAttribute('position').count;
  geo.setAttribute('oPos', new BufferAttribute(bodyPos, 3));
  geo.setAttribute('oNrm', new BufferAttribute(bodyNrm, 3));
  const ring = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) ring.set([1, 1, 0, 0.01], i * 4);
  geo.setAttribute('oRing', new BufferAttribute(ring, 4));
  geo.setAttribute('oAng', new BufferAttribute(new Float32Array(n * 2), 2));
  geo.setAttribute('oCurv', new BufferAttribute(new Float32Array(n), 1));
  const tan = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) tan.set([0, 1, 0, 1], i * 4);
  geo.setAttribute('tangent', new BufferAttribute(tan, 4));
  geo.deleteAttribute('uv');
  bakeCache.set(key, geo);
  return geo;
}
