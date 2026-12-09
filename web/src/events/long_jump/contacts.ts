// Contact analysis of a recorded attempt against a horizontal surface patch (sand pit,
// landing mat). Robot surfaces are sampled from the dressed G1 meshes (or from header geom
// boxes when meshes are missing), replayed through exact FK at every recorded frame, and
// every sample inside the patch at surface height becomes an imprint stamp; the first
// touch of each body becomes an impact (spray, dust). Pure function of the replay, so
// seeking and scrubbing reproduce the same sand.
import { Matrix4, type Mesh, Quaternion, Vector3 } from 'three/webgpu';
import type { OlyrGeom } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';

export interface SurfacePatch {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  /** surface height (lane-local z) */
  z: number;
}

export interface Stamp {
  /** broadcast time */
  T: number;
  x: number;
  y: number;
  r: number;
  depth: number;
  rim: number;
}

export interface Impact {
  T: number;
  body: string;
  pos: Vector3;
  vel: Vector3;
  speed: number;
  /** contact points this frame (size of the hit) */
  points: number;
}

export interface ContactResult {
  stamps: Stamp[];
  impacts: Impact[];
  /** broadcast time of the first touch, or null */
  firstTouch: number | null;
}

interface BodySamples {
  id: number;
  name: string;
  /** body-frame xyz triplets */
  pts: Float32Array;
}

const VOXEL = 0.022;

function voxelDownsample(points: number[], voxel: number): Float32Array {
  const seen = new Map<string, [number, number, number, number]>();
  for (let i = 0; i < points.length; i += 3) {
    const k = `${Math.floor(points[i] / voxel)},${Math.floor(points[i + 1] / voxel)},${Math.floor(points[i + 2] / voxel)}`;
    const s = seen.get(k);
    if (s) {
      s[0] += points[i];
      s[1] += points[i + 1];
      s[2] += points[i + 2];
      s[3]++;
    } else seen.set(k, [points[i], points[i + 1], points[i + 2], 1]);
  }
  const out = new Float32Array(seen.size * 3);
  let j = 0;
  for (const s of seen.values()) {
    out[j++] = s[0] / s[3];
    out[j++] = s[1] / s[3];
    out[j++] = s[2] / s[3];
  }
  return out;
}

function boxSamples(g: OlyrGeom, out: number[]): void {
  const s = g.size;
  const hx = s[0] || 0.02;
  const hy = s[1] || hx;
  const hz = s[2] || hx;
  const m = new Matrix4().compose(new Vector3(...g.pos), new Quaternion(g.quat[1], g.quat[2], g.quat[3], g.quat[0]), new Vector3(1, 1, 1));
  const v = new Vector3();
  const steps = [-1, -0.5, 0, 0.5, 1];
  for (const a of steps) for (const b of steps) for (const c of steps) {
    if (Math.abs(a) !== 1 && Math.abs(b) !== 1 && Math.abs(c) !== 1) continue; // surface only
    v.set(a * hx, b * hy, c * hz).applyMatrix4(m);
    out.push(v.x, v.y, v.z);
  }
}

/** Surface samples per robot body, in the body frame. */
export function robotSamples(entrant: Entrant): BodySamples[] {
  const result: BodySamples[] = [];
  const local = new Matrix4();
  const v = new Vector3();
  for (const body of entrant.modelBodies) {
    if (body.role !== 'robot') continue;
    const pts: number[] = [];
    const obj = entrant.bodies[body.id];
    const meshes: Mesh[] = [];
    obj?.traverse((o) => {
      const m = o as Mesh;
      if (m.isMesh && m.geometry?.getAttribute('position') && o !== obj) meshes.push(m);
    });
    if (meshes.length) {
      for (const mesh of meshes) {
        // mesh pose relative to the body object (one or more levels down)
        local.identity();
        let o: typeof mesh.parent = mesh;
        while (o && o !== obj) {
          o.updateMatrix();
          local.premultiply(o.matrix);
          o = o.parent;
        }
        const pos = mesh.geometry.getAttribute('position');
        const stride = Math.max(1, Math.floor(pos.count / 1500));
        for (let i = 0; i < pos.count; i += stride) {
          v.fromBufferAttribute(pos, i).applyMatrix4(local);
          pts.push(v.x, v.y, v.z);
        }
      }
    } else {
      for (const g of body.geoms) if (g.type === 'mesh' || g.type === 'box' || g.type === 'capsule' || g.type === 'sphere') boxSamples(g, pts);
    }
    if (pts.length) result.push({ id: body.id, name: body.name, pts: voxelDownsample(pts, VOXEL) });
  }
  return result;
}

export interface ContactOptions {
  /** contact tolerance above the surface (m) */
  tol?: number;
  /** stamp radius per sample (m) */
  radius?: number;
  /** imprint depth model: base + k * impact speed, clamped to max */
  depthBase?: number;
  depthPerSpeed?: number;
  depthMax?: number;
  /** stamp only every `every` frames for long resting contacts (perf) */
  restEvery?: number;
}

/**
 * Replays every recorded frame through FK and collects stamps/impacts on the patch.
 * Coordinates are lane-local (the entrant's own world frame before the lane transform).
 */
export function analyzeContacts(entrant: Entrant, patch: SurfacePatch, opts: ContactOptions = {}): ContactResult {
  const tol = opts.tol ?? 0.018;
  const r = opts.radius ?? 0.026;
  const dBase = opts.depthBase ?? 0.007;
  const dK = opts.depthPerSpeed ?? 0.009;
  const dMax = opts.depthMax ?? 0.04;
  const restEvery = opts.restEvery ?? 3;
  const samples = robotSamples(entrant);
  const { replay } = entrant;
  const { frames, nq, nFrames, dt } = replay;
  const t0 = replay.header.timing.t0 ?? 0;
  const kin = entrant.kin;
  const poses = kin.createPoses();
  const total = samples.reduce((s, b) => s + b.pts.length / 3, 0);
  const prev = new Float32Array(total * 3);
  const touching = new Uint8Array(total);
  const touchedOnce = new Uint8Array(total);
  const bodyTouching = new Map<number, boolean>();
  const stamps: Stamp[] = [];
  const impacts: Impact[] = [];
  let firstTouch: number | null = null;
  const q = new Quaternion();
  const p = new Vector3();
  const tmp = new Vector3();
  const qpos = new Float64Array(nq);
  for (let k = 0; k < nFrames; k++) {
    for (let i = 0; i < nq; i++) qpos[i] = frames[k * nq + i];
    kin.compute(qpos, poses);
    const T = t0 + k * dt - entrant.anchor;
    let si = 0;
    for (const b of samples) {
      const id = b.id;
      q.set(poses.quat[id * 4 + 1], poses.quat[id * 4 + 2], poses.quat[id * 4 + 3], poses.quat[id * 4]);
      const bx = poses.pos[id * 3];
      const by = poses.pos[id * 3 + 1];
      const bz = poses.pos[id * 3 + 2];
      let hits = 0;
      let hx = 0;
      let hy = 0;
      let hz = 0;
      let vx = 0;
      let vy = 0;
      let vz = 0;
      const n = b.pts.length / 3;
      for (let j = 0; j < n; j++, si++) {
        p.set(b.pts[j * 3], b.pts[j * 3 + 1], b.pts[j * 3 + 2]).applyQuaternion(q);
        p.x += bx;
        p.y += by;
        p.z += bz;
        const inside = p.x > patch.x0 && p.x < patch.x1 && p.y > patch.y0 && p.y < patch.y1 && p.z < patch.z + tol;
        const pvx = k > 0 ? (p.x - prev[si * 3]) / dt : 0;
        const pvy = k > 0 ? (p.y - prev[si * 3 + 1]) / dt : 0;
        const pvz = k > 0 ? (p.z - prev[si * 3 + 2]) / dt : 0;
        prev[si * 3] = p.x;
        prev[si * 3 + 1] = p.y;
        prev[si * 3 + 2] = p.z;
        if (!inside) {
          touching[si] = 0;
          continue;
        }
        const speed = Math.hypot(pvx, pvy, pvz);
        const first = !touching[si];
        touching[si] = 1;
        if (firstTouch === null) firstTouch = T;
        const moving = speed > 0.25;
        if (first || moving || !touchedOnce[si] || k % restEvery === 0) {
          const impactSpeed = first ? Math.max(0, -pvz) + 0.35 * Math.hypot(pvx, pvy) : 0.3 * speed;
          const depth = Math.min(dMax, dBase + dK * impactSpeed);
          stamps.push({ T, x: p.x, y: p.y, r, depth, rim: depth * 0.55 });
        }
        touchedOnce[si] = 1;
        hits++;
        hx += p.x;
        hy += p.y;
        hz += p.z;
        vx += pvx;
        vy += pvy;
        vz += pvz;
      }
      const was = bodyTouching.get(id) ?? false;
      bodyTouching.set(id, hits > 0);
      if (hits > 0 && !was && k > 0) {
        tmp.set(vx / hits, vy / hits, vz / hits);
        impacts.push({ T, body: b.name, pos: new Vector3(hx / hits, hy / hits, patch.z), vel: tmp.clone(), speed: tmp.length(), points: hits });
      }
    }
  }
  stamps.sort((a, b) => a.T - b.T);
  return { stamps, impacts, firstTouch };
}
