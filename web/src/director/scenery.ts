// What the cameras must not look through. The director knows the field of play from the
// recordings, but the venue (ad boards, podium walls, stands, crowd) and the event dressing
// (posts, standards, blocks, cages) are built by other modules. This probe reads the built
// scene graph once per scene:
//
//  - structure: large static meshes (boards, walls, stands, pool walls). Their inner surface on
//    the main-stand (-y) side is sampled as a clearance profile: for a camera at (x, z), the
//    lowest y that is still in front of the structure. Rigs pull cameras in front of it, and a
//    sight line from camera to subject is clear when every point on it is in front of it.
//    Samples are taken lazily per x column and cached, so cost follows the cameras and the
//    result is a pure function of the scene (deterministic for a given T).
//  - props: small static meshes near the field (posts, standards, blocks). Per frame, the
//    sight lines from the camera to the subject are tested against them; the ones in the way
//    are faded (see Fader) instead of moving the camera.
//
// Entrants (robots and their FK-driven equipment) and the director's own graphics are never
// occluders. Flat horizontal meshes (ground, lines, water surfaces), additive or see-through
// materials (light beams, haze, glass), back-faced skies and the scene's skybox are skipped.
import {
  BackSide,
  Box3,
  type BufferGeometry,
  type InstancedMesh,
  type Material,
  type Mesh,
  NormalBlending,
  type Object3D,
  Ray,
  Raycaster,
  Vector3,
} from 'three/webgpu';
import { ProfileCaster } from './profile';

export interface SceneryOptions {
  /** subtrees that never occlude (entrants, director graphics) */
  exclude: Object3D[];
  /** x range the cameras work over */
  x0: number;
  x1: number;
  /** y where the near-side profile rays start (just outside the nearest lane) */
  y0: number;
  /** field-of-play bounds: props are collected inside these (+ margin) */
  field: { min: [number, number, number]; max: [number, number, number] };
}

/** Heights (m) at which the clearance profile is sampled. */
const PROFILE_Z = [0.15, 0.45, 0.8, 1.2, 1.7, 2.3, 3.0, 4.0, 5.2, 6.6, 8.2, 10, 12, 14.5, 17.5, 21, 25, 30, 36];
/** x spacing of profile columns (m). */
const COLUMN_DX = 2.5;
/** distance reported when nothing is hit (m). */
const FAR = 160;
/** cameras keep this far in front of structure (m). */
export const STRUCTURE_MARGIN = 0.45;

interface Prop {
  mesh: Mesh;
  box: Box3;
  /** the prop's assembly (a photo tower, a pair of standards): faded together */
  group: Object3D;
}

/** An assembly is faded as one when it is at most this big (m). */
const GROUP_MAX_XY = 6;
const GROUP_MAX_Z = 7;
const GROUP_MAX_MESHES = 80;

function materialsOf(m: Mesh): Material[] {
  const mat = m.material as Material | Material[] | undefined;
  return Array.isArray(mat) ? mat : mat ? [mat] : [];
}

/** Opaque-looking surface that hides what is behind it. */
function blocksSight(m: Mesh): boolean {
  const mats = materialsOf(m);
  if (!mats.length) return false;
  return mats.some((x) => {
    if (x.visible === false) return false;
    if (x.side === BackSide) return false;
    if (x.blending !== NormalBlending) return false;
    if (x.transparent && x.opacity < 0.65) return false;
    if (x.depthWrite === false) return false;
    if ((x as { transmission?: number }).transmission) return false;
    return true;
  });
}

function triangleCount(g: BufferGeometry): number {
  const idx = g.getIndex();
  const pos = g.getAttribute('position');
  return (idx ? idx.count : pos ? pos.count : 0) / 3;
}

/** Conservative world AABB of a mesh (instanced meshes: all instances). */
export function worldBox(m: Mesh, out: Box3): Box3 {
  const im = m as unknown as InstancedMesh;
  m.updateWorldMatrix(true, false);
  if (im.isInstancedMesh) {
    if (im.boundingBox === null) im.computeBoundingBox();
    out.copy(im.boundingBox!);
  } else {
    const g = m.geometry;
    if (!g) return out.makeEmpty();
    if (g.boundingBox === null) g.computeBoundingBox();
    out.copy(g.boundingBox!);
  }
  return out.applyMatrix4(m.matrixWorld);
}

export class Scenery {
  readonly structure: Mesh[] = [];
  readonly props: Prop[] = [];
  readonly y0: number;
  private readonly members = new Map<Object3D, Mesh[]>();
  private readonly x0: number;
  private readonly columns = new Map<number, Float32Array>();
  private readonly ray = new Raycaster();
  private readonly hits: { distance: number; object?: Object3D }[] = [];
  /** structure that only rises a hand's width off the ground (kerbs, track edges) */
  private readonly low = new Set<Object3D>();
  private readonly v = new Vector3();
  private readonly w = new Vector3();
  private readonly r = new Ray();
  /** structure triangles binned by profile column, built on the first profile ray */
  private caster: ProfileCaster | null = null;
  /** number of profile rays cast so far (diagnostics) */
  raysCast = 0;

  constructor(root: Object3D | null, opts: SceneryOptions) {
    this.y0 = opts.y0;
    this.x0 = opts.x0;
    if (!root) return;
    const excluded = new Set(opts.exclude);
    const box = new Box3();
    const size = new Vector3();
    const f = opts.field;
    const near = new Box3(new Vector3(f.min[0] - 4, f.min[1] - 4, -1), new Vector3(f.max[0] + 4, f.max[1] + 4, 8));
    const visit = (o: Object3D) => {
      if (excluded.has(o) || o.visible === false) return;
      const m = o as Mesh;
      if (m.isMesh && !(o as { isSprite?: boolean }).isSprite && m.geometry && blocksSight(m)) {
        worldBox(m, box);
        if (!box.isEmpty()) {
          box.getSize(size);
          const flat = size.z < 0.05;
          const huge = size.length() > 900;
          if (!flat && !huge) {
            const im = m as unknown as InstancedMesh;
            const big = Math.max(size.x, size.y) > 9 || size.z > 7 || triangleCount(m.geometry) > 6000 || (im.isInstancedMesh && im.count > 1);
            if (big) {
              // crowds sit on the stands that are probed anyway; skipping them keeps rays cheap
              if (!(im.isInstancedMesh && im.count > 64)) this.structure.push(m);
              if (box.max.z < 0.3) this.low.add(m);
            } else if (size.z >= 0.3 && Math.max(size.x, size.y, size.z) >= 0.25 && box.intersectsBox(near)) {
              this.props.push({ mesh: m, box: box.clone(), group: m });
            }
          }
        }
      }
      for (const c of o.children) visit(c);
    };
    visit(root);
    this.groupProps(root, excluded);
  }

  /**
   * Finds each prop's assembly: the highest ancestor below the root that is still prop-sized,
   * so a lattice tower or a pair of standards fades whole when any part of it is in the way.
   */
  private groupProps(root: Object3D, excluded: Set<Object3D>): void {
    const ok = new Map<Object3D, boolean>();
    const box = new Box3();
    const size = new Vector3();
    const fits = (o: Object3D): boolean => {
      let v = ok.get(o);
      if (v === undefined) {
        let meshes = 0;
        let blocked = false;
        o.traverse((c) => {
          if (excluded.has(c)) blocked = true;
          if ((c as Mesh).isMesh) meshes++;
        });
        v = !blocked && meshes <= GROUP_MAX_MESHES;
        if (v) {
          box.setFromObject(o);
          box.getSize(size);
          v = !box.isEmpty() && Math.max(size.x, size.y) <= GROUP_MAX_XY && size.z <= GROUP_MAX_Z;
        }
        ok.set(o, v);
      }
      return v;
    };
    for (const p of this.props) {
      let g: Object3D = p.mesh;
      for (let a = p.mesh.parent; a && a !== root && fits(a); a = a.parent) g = a;
      p.group = g;
      if (this.members.has(g)) continue;
      // every part of the assembly, also the small ones that are not props on their own
      const list: Mesh[] = [];
      g.traverse((c) => {
        const m = c as Mesh;
        if (m.isMesh && c.visible !== false && blocksSight(m)) list.push(m);
      });
      this.members.set(g, list.length ? list : [p.mesh]);
    }
  }

  /** Every mesh the director may fade (each prop's whole assembly), each once. */
  fadeable(): Mesh[] {
    const out = new Set<Mesh>();
    for (const p of this.props) for (const m of this.members.get(p.group) ?? [p.mesh]) out.add(m);
    return [...out];
  }

  /** Distance from y0 toward -y to the first structure at column i (x = x0 + i·dx), height z. */
  private castProfile(i: number, z: number): number {
    if (!this.structure.length) return FAR;
    this.raysCast++;
    this.caster ??= new ProfileCaster(this.structure, this.x0, COLUMN_DX, this.ray.layers);
    return this.caster.cast(i, this.y0, z, FAR);
  }

  private column(i: number): Float32Array {
    let c = this.columns.get(i);
    if (!c) {
      c = new Float32Array(PROFILE_Z.length);
      for (let k = 0; k < PROFILE_Z.length; k++) c[k] = this.castProfile(i, PROFILE_Z[k]);
      this.columns.set(i, c);
    }
    return c;
  }

  /** Horizontal clearance (m) from y0 toward -y at (x, z), bilinear over the samples. */
  clearance(x: number, z: number): number {
    if (!this.structure.length) return FAR;
    const fx = (x - this.x0) / COLUMN_DX;
    const i0 = Math.floor(fx);
    const u = fx - i0;
    const zc = Math.min(Math.max(z, PROFILE_Z[0]), PROFILE_Z[PROFILE_Z.length - 1]);
    let k = 0;
    while (k < PROFILE_Z.length - 2 && PROFILE_Z[k + 1] < zc) k++;
    const t = (zc - PROFILE_Z[k]) / (PROFILE_Z[k + 1] - PROFILE_Z[k]);
    const a = this.column(i0);
    const b = this.column(i0 + 1);
    // continuous in both x and z, so cameras pulled in front of structure never jump
    const da = a[k] + (a[k + 1] - a[k]) * t;
    const db = b[k] + (b[k + 1] - b[k]) * t;
    return da + (db - da) * u;
  }

  /** Most negative y a camera at (x, z) may take and still be in front of the structure. */
  minY(x: number, z: number): number {
    return this.y0 - this.clearance(x, z) + STRUCTURE_MARGIN;
  }

  /** True when the point is in front of the near-side structure. */
  isFree(p: Vector3): boolean {
    return p.y >= this.y0 || p.y >= this.minY(p.x, p.z) - 1e-6;
  }

  /** True when every point of the segment a..b is in front of the near-side structure. */
  segmentClear(a: Vector3, b: Vector3, samples = 14): boolean {
    for (let i = 0; i <= samples; i++) {
      const p = this.v.copy(a).lerp(b, i / samples);
      if (!this.isFree(p)) return false;
    }
    return true;
  }

  /**
   * Slides `cam` toward `subject` along their line until it and the sight line are in front of
   * the structure. Returns the fraction of the original distance kept (1 = unchanged).
   */
  pullIn(cam: Vector3, subject: Vector3): number {
    if (!this.structure.length || (cam.y >= this.y0 && subject.y >= this.y0)) return 1;
    const start = cam.clone();
    if (this.isFree(start) && this.segmentClear(start, subject)) return 1;
    let lo = 0; // fraction known clear (at the subject)
    let hi = 1;
    const p = new Vector3();
    for (let i = 0; i < 18; i++) {
      const mid = (lo + hi) / 2;
      p.copy(subject).lerp(start, mid);
      if (this.isFree(p) && this.segmentClear(p, subject, 8)) lo = mid;
      else hi = mid;
    }
    cam.copy(subject).lerp(start, lo);
    return lo;
  }

  /**
   * Props between the camera and any of the target points (closer than `frac` of the way),
   * and props within `nearLens` metres of the camera. Pure function of the camera and
   * targets: the same T gives the same set.
   */
  propsBetween(cam: Vector3, targets: readonly Vector3[], out: Mesh[], frac = 0.94, nearLens = 2.2): Mesh[] {
    out.length = 0;
    if (!this.props.length) return out;
    // anything right against the lens (a finish post the rail runs past) fills the frame edge
    if (targets.length) {
      for (const p of this.props) {
        if (out.includes(p.mesh) || p.box.distanceToPoint(cam) > nearLens) continue;
        for (const m of this.members.get(p.group) ?? [p.mesh]) if (!out.includes(m)) out.push(m);
      }
    }
    const dir = this.v;
    const hit = this.w;
    for (const t of targets) {
      const len = dir.copy(t).sub(cam).length();
      if (len < 1e-3) continue;
      dir.divideScalar(len);
      this.r.set(cam, dir);
      for (const p of this.props) {
        if (out.includes(p.mesh)) continue;
        if (!this.r.intersectBox(p.box, hit)) continue;
        if (hit.distanceTo(cam) > len * frac) continue;
        // precise test against the mesh triangles
        this.ray.set(cam, dir);
        this.ray.near = 0;
        this.ray.far = len * frac;
        this.hits.length = 0;
        p.mesh.raycast(this.ray, this.hits as never);
        if (!this.hits.length) continue;
        for (const m of this.members.get(p.group) ?? [p.mesh]) if (!out.includes(m)) out.push(m);
      }
    }
    return out;
  }

  /**
   * Share of the sight lines from `cam` to the target points that venue structure or props
   * cut before `frac` of the way (kerb-height structure never counts).
   */
  sightBlocked(cam: Vector3, targets: readonly Vector3[], frac = 0.85): number {
    if (!targets.length) return 0;
    const span = new Box3().setFromPoints([cam, ...targets]).expandByScalar(0.5);
    const box = new Box3();
    const near: Mesh[] = [];
    for (const m of this.structure) if (!this.low.has(m) && worldBox(m, box).intersectsBox(span)) near.push(m);
    for (const p of this.props) if (p.box.intersectsBox(span)) near.push(p.mesh);
    if (!near.length) return 0;
    let blocked = 0;
    const d = this.v;
    for (const t of targets) {
      const len = d.copy(t).sub(cam).length();
      if (len < 1e-3) continue;
      d.divideScalar(len);
      this.ray.set(cam, d);
      this.ray.near = 0;
      this.ray.far = len * frac;
      this.hits.length = 0;
      this.ray.intersectObjects(near, false, this.hits as never);
      if (this.hits.length) blocked++;
    }
    return blocked / targets.length;
  }

  /**
   * Nearest venue surface (structure or prop) hit by rays through the frame — the centre and
   * the four corners inset by `inset` of the half-frame (or a 3x3 grid with `grid`) — within
   * `maxDist` of the lens.
   * Returns the hit distances per ray (Infinity: clear). Only meshes whose bounds come within
   * `maxDist` of the camera are tested, so the cost follows what is near the lens.
   */
  frameHits(pos: Vector3, look: Vector3, fovDeg: number, aspect: number, maxDist: number, inset = 0.1, grid = false): number[] {
    const dirs: [number, number][] = grid
      ? [-1, 0, 1].flatMap((sy) => [-1, 0, 1].map((sx) => [sx, sy] as [number, number]))
      : [
          [0, 0],
          [-1, -1],
          [1, -1],
          [-1, 1],
          [1, 1],
        ];
    const out = dirs.map(() => Infinity);
    const near: Mesh[] = [];
    const box = new Box3();
    for (const m of this.structure) {
      if (worldBox(m, box).distanceToPoint(pos) <= maxDist) near.push(m);
    }
    for (const p of this.props) if (p.box.distanceToPoint(pos) <= maxDist) near.push(p.mesh);
    if (!near.length) return out;
    const f = new Vector3().copy(look).sub(pos).normalize();
    const right = new Vector3(f.y, -f.x, 0);
    if (right.lengthSq() < 1e-8) right.set(1, 0, 0);
    right.normalize();
    const up = new Vector3().crossVectors(right, f);
    const tv = Math.tan((fovDeg * Math.PI) / 360) * (1 - inset);
    const th = tv * aspect;
    const d = new Vector3();
    dirs.forEach(([sx, sy], k) => {
      d.copy(f).addScaledVector(right, sx * th).addScaledVector(up, sy * tv).normalize();
      this.ray.set(pos, d);
      this.ray.near = 0;
      this.ray.far = maxDist;
      this.hits.length = 0;
      this.ray.intersectObjects(near, false, this.hits as never);
      // a ray that reaches a kerb has reached the ground: nothing stands in the way
      for (const h of this.hits) if (!h.object || !this.low.has(h.object)) out[k] = Math.min(out[k], h.distance);
    });
    return out;
  }

  /**
   * True when an overhead element (a gantry, a beam: bottom 1 m or more above the ground) spans
   * most of [y0, y1] across x.
   */
  spansAcross(x: number, y0: number, y1: number): boolean {
    const box = new Box3();
    const need = 0.7 * Math.abs(y1 - y0);
    const lo = Math.min(y0, y1);
    const hi = Math.max(y0, y1);
    const test = (b: Box3) =>
      b.min.z >= 1 && b.min.x <= x + 1.5 && b.max.x >= x - 1.5 && b.max.x - b.min.x < 3 && Math.min(b.max.y, hi) - Math.max(b.min.y, lo) >= need;
    return this.structure.some((m) => test(worldBox(m, box))) || this.props.some((p) => test(p.box));
  }

  /**
   * True when the bottom edge of a camera's frame (left, centre and right rays) reaches the
   * ground without passing through the near-side structure or within `headroom` metres above
   * it (ad-board tops, the crowd on the stands).
   */
  bottomClear(pos: Vector3, look: Vector3, fovDeg: number, aspect: number, headroom = 0): boolean {
    if (!this.structure.length) return true;
    const f = new Vector3().copy(look).sub(pos).normalize();
    const right = new Vector3(f.y, -f.x, 0);
    if (right.lengthSq() < 1e-8) return true;
    right.normalize();
    const up = new Vector3().crossVectors(right, f);
    const tv = Math.tan((fovDeg * Math.PI) / 360);
    const th = tv * aspect;
    const d = new Vector3();
    const p = new Vector3();
    for (const k of [-0.92, 0, 0.92]) {
      d.copy(f).addScaledVector(up, -tv).addScaledVector(right, k * th).normalize();
      let t = 0.3;
      while (t < 140) {
        p.copy(pos).addScaledVector(d, t);
        if (p.z < 0.02 || p.y >= this.y0) break;
        p.z -= headroom;
        if (!this.isFree(p)) return false;
        t += Math.max(0.25, 0.03 * t);
      }
    }
    return true;
  }
}
