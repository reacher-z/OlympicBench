// Vaulting pole: one smooth bending tube through the recorded poses of the 7 FK pole
// segments (centripetal Catmull-Rom through the hinge points), rebuilt in place every
// frame with parallel-transport frames. Fibreglass with clearcoat, grip tape at the top,
// a team-colour vinyl wrap with the entrant's name, and a rubber tip plug.
import {
  BufferAttribute,
  BufferGeometry,
  CatmullRomCurve3,
  CanvasTexture,
  Color,
  Group,
  LinearMipmapLinearFilter,
  Mesh,
  MeshPhysicalNodeMaterial,
  Quaternion,
  RepeatWrapping,
  SRGBColorSpace,
  Vector3,
} from 'three/webgpu';
import { abs, float, fract, mix, mx_fractal_noise_float, smoothstep, step, texture, uv, vec2, vec3 } from 'three/tsl';
import type { BodyPoses, OlyrBody, TeamStyle } from '../core/types';

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type N = any;

export const POLE_SEGMENT = /^pole_seg_(\d+)$/;

export function isPoleBody(body: OlyrBody): boolean {
  return POLE_SEGMENT.test(body.name);
}

interface ControlPoint {
  body: number;
  local: Vector3;
}

/** Capsule end points of a segment's geom in the body frame. */
function capsuleEnds(body: OlyrBody): [Vector3, Vector3, number] | null {
  const g = body.geoms.find((x) => x.type === 'capsule' || x.type === 'cylinder');
  if (!g) return null;
  const q = new Quaternion(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
  const axis = new Vector3(0, 0, 1).applyQuaternion(q).multiplyScalar(g.size[1] ?? 0);
  const c = new Vector3(...g.pos);
  return [c.clone().sub(axis), c.clone().add(axis), g.size[0]];
}

function wrapTexture(team: TeamStyle, name: string): CanvasTexture {
  const W = 2048;
  const H = 64;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  ctx.fillStyle = team.primary;
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = team.secondary;
  ctx.fillRect(0, 0, W, 6);
  ctx.fillRect(0, H - 6, W, 6);
  ctx.fillStyle = 'rgba(255,255,255,0.92)';
  ctx.font = "italic 900 40px 'Barlow Condensed','Oswald','Arial Narrow','DejaVu Sans Condensed',sans-serif";
  ctx.textBaseline = 'middle';
  const text = `${name.toUpperCase()}   ·   `;
  const tw = Math.max(80, ctx.measureText(text).width);
  for (let x = 20; x < W; x += tw) ctx.fillText(text, x, H / 2 + 2);
  const tex = new CanvasTexture(canvas);
  tex.colorSpace = SRGBColorSpace;
  tex.wrapS = RepeatWrapping;
  tex.anisotropy = 8;
  tex.minFilter = LinearMipmapLinearFilter;
  return tex;
}

export class PoleTube {
  readonly mesh: Mesh;
  readonly group = new Group();
  private readonly points: ControlPoint[] = [];
  private readonly curve: CatmullRomCurve3;
  private readonly rings: number;
  private readonly radial: number;
  private readonly radius: number;
  private readonly pos: BufferAttribute;
  private readonly nrm: BufferAttribute;
  private readonly tex: CanvasTexture;
  private readonly material: MeshPhysicalNodeMaterial;
  // scratch
  private readonly P: Vector3[] = [];
  private readonly T: Vector3[] = [];
  private readonly Nn: Vector3[] = [];
  private readonly B: Vector3[] = [];
  private readonly q = new Quaternion();

  /** `segments` are the pole bodies in chain order (pole_seg_0 = grip end). */
  constructor(segments: OlyrBody[], team: TeamStyle, name: string, opts: { rings?: number; radial?: number } = {}) {
    this.rings = opts.rings ?? 72;
    this.radial = opts.radial ?? 14;
    let radius = 0.018;
    segments.forEach((b, i) => {
      const ends = capsuleEnds(b);
      if (!ends) return;
      const [a, c, r] = ends;
      radius = r;
      if (i === 0) {
        // far end from the next segment's joint is the grip end
        const next = segments[1] ? new Vector3(...segments[1].pos) : c;
        const [grip, join] = a.distanceTo(next) > c.distanceTo(next) ? [a, c] : [c, a];
        this.points.push({ body: b.id, local: grip });
        this.points.push({ body: b.id, local: grip.clone().lerp(join, 0.5) });
        this.points.push({ body: b.id, local: join });
      } else {
        const origin = new Vector3(0, 0, 0);
        const far = a.distanceTo(origin) > c.distanceTo(origin) ? a : c;
        this.points.push({ body: b.id, local: far });
      }
    });
    this.radius = radius;
    for (let i = 0; i < this.points.length; i++) this.P.push(new Vector3());
    this.curve = new CatmullRomCurve3(this.P, false, 'centripetal');
    for (let i = 0; i <= this.rings; i++) {
      this.T.push(new Vector3());
      this.Nn.push(new Vector3());
      this.B.push(new Vector3());
    }
    const nv = (this.rings + 1) * (this.radial + 1);
    this.pos = new BufferAttribute(new Float32Array(nv * 3), 3);
    this.nrm = new BufferAttribute(new Float32Array(nv * 3), 3);
    const uvs = new Float32Array(nv * 2);
    for (let i = 0; i <= this.rings; i++) {
      for (let j = 0; j <= this.radial; j++) {
        const k = i * (this.radial + 1) + j;
        uvs[k * 2] = i / this.rings;
        uvs[k * 2 + 1] = j / this.radial;
      }
    }
    const idx: number[] = [];
    for (let i = 0; i < this.rings; i++) {
      for (let j = 0; j < this.radial; j++) {
        const a = i * (this.radial + 1) + j;
        const b = a + this.radial + 1;
        idx.push(a, a + 1, b, b, a + 1, b + 1);
      }
    }
    const geo = new BufferGeometry();
    geo.setAttribute('position', this.pos);
    geo.setAttribute('normal', this.nrm);
    geo.setAttribute('uv', new BufferAttribute(uvs, 2));
    geo.setIndex(idx);
    this.tex = wrapTexture(team, name);
    this.material = this.buildMaterial(team);
    this.mesh = new Mesh(geo, this.material);
    this.mesh.name = 'pole-tube';
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.mesh.frustumCulled = false;
    this.group.add(this.mesh);
  }

  /** Pole length along the control polygon (m). */
  get length(): number {
    let L = 0;
    for (let i = 1; i < this.P.length; i++) L += this.P[i].distanceTo(this.P[i - 1]);
    return L;
  }

  private buildMaterial(team: TeamStyle): MeshPhysicalNodeMaterial {
    const m = new MeshPhysicalNodeMaterial();
    const u: N = uv().x; // 0 grip end -> 1 tip
    const v: N = uv().y;
    const prim = new Color(team.primary);
    const glass = vec3(0.78, 0.8, 0.78);
    const fibre: N = mx_fractal_noise_float(vec3(u.mul(220), v.mul(6), 3), 2, 2, 0.5);
    // grip tape: dark overlapping spiral wraps over the top 22 %
    const spiral = fract(u.mul(70).add(v));
    const tapeEdge = smoothstep(0.0, 0.08, spiral).mul(float(1).sub(smoothstep(0.86, 1.0, spiral)));
    const grip = float(1).sub(step(0.22, u));
    const tape = vec3(0.035, 0.037, 0.04).mul(tapeEdge.mul(0.35).add(0.75));
    // team wrap with repeated name between 30 % and 78 %, fibreglass elsewhere
    const wrapZone = step(0.3, u).mul(float(1).sub(step(0.78, u)));
    const wrapUV = vec2(u.sub(0.3).mul(6.0), v.mul(2).add(0.5).fract());
    const wrapC: N = texture(this.tex, wrapUV).rgb;
    const pin = float(1).sub(smoothstep(0.0015, 0.004, abs(u.sub(0.3)))).add(float(1).sub(smoothstep(0.0015, 0.004, abs(u.sub(0.78)))));
    const body = mix(glass.mul(fibre.mul(0.06).add(0.94)), vec3(prim.r, prim.g, prim.b).mul(0.85), float(0.35));
    let col: N = mix(body, wrapC, wrapZone);
    col = mix(col, vec3(0.95, 0.95, 0.95), pin.clamp(0, 1));
    col = mix(col, tape, grip);
    const tip = step(0.985, u);
    col = mix(col, vec3(0.02, 0.02, 0.022), tip);
    m.colorNode = col;
    m.roughnessNode = mix(mix(float(0.3), float(0.38), wrapZone), float(0.85), grip.max(tip));
    m.clearcoatNode = float(1).sub(grip.max(tip));
    m.clearcoatRoughnessNode = float(0.07);
    m.name = 'equipment:pole';
    return m;
  }

  /** Rebuilds the tube from the segment poses (lane-local frame). */
  update(poses: BodyPoses): void {
    const { pos: P, quat: Q } = poses;
    for (let i = 0; i < this.points.length; i++) {
      const cp = this.points[i];
      const id = cp.body;
      this.q.set(Q[id * 4 + 1], Q[id * 4 + 2], Q[id * 4 + 3], Q[id * 4]);
      this.P[i].copy(cp.local).applyQuaternion(this.q).add(new Vector3(P[id * 3], P[id * 3 + 1], P[id * 3 + 2]));
    }
    this.curve.updateArcLengths();
    const n = this.rings;
    const pts = this.curve.getSpacedPoints(n);
    for (let i = 0; i <= n; i++) {
      const a = pts[Math.max(0, i - 1)];
      const b = pts[Math.min(n, i + 1)];
      this.T[i].subVectors(b, a).normalize();
    }
    // parallel transport frames
    const t0 = this.T[0];
    const ref = Math.abs(t0.z) < 0.9 ? new Vector3(0, 0, 1) : new Vector3(1, 0, 0);
    this.Nn[0].crossVectors(t0, ref).normalize();
    this.B[0].crossVectors(t0, this.Nn[0]).normalize();
    for (let i = 1; i <= n; i++) {
      const v = new Vector3().crossVectors(this.T[i - 1], this.T[i]);
      this.Nn[i].copy(this.Nn[i - 1]);
      if (v.lengthSq() > 1e-12) {
        const ang = Math.acos(Math.min(1, Math.max(-1, this.T[i - 1].dot(this.T[i]))));
        this.Nn[i].applyAxisAngle(v.normalize(), ang);
      }
      this.B[i].crossVectors(this.T[i], this.Nn[i]).normalize();
    }
    const pa = this.pos.array as Float32Array;
    const na = this.nrm.array as Float32Array;
    const R = this.radius;
    for (let i = 0; i <= n; i++) {
      const u = i / n;
      // slight taper toward the tip, rounded plug and grip end caps
      const taper = 1 - 0.18 * u;
      const capA = Math.sqrt(Math.min(1, (u * n) / 1.2));
      const capB = Math.sqrt(Math.min(1, ((1 - u) * n) / 1.2));
      const r = R * taper * Math.min(capA, capB);
      const p = pts[i];
      for (let j = 0; j <= this.radial; j++) {
        const th = (j / this.radial) * Math.PI * 2;
        const c = Math.cos(th);
        const s = Math.sin(th);
        const nx = this.Nn[i].x * c + this.B[i].x * s;
        const ny = this.Nn[i].y * c + this.B[i].y * s;
        const nz = this.Nn[i].z * c + this.B[i].z * s;
        const k = (i * (this.radial + 1) + j) * 3;
        pa[k] = p.x + nx * r;
        pa[k + 1] = p.y + ny * r;
        pa[k + 2] = p.z + nz * r;
        na[k] = nx;
        na[k + 1] = ny;
        na[k + 2] = nz;
      }
    }
    this.pos.needsUpdate = true;
    this.nrm.needsUpdate = true;
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    this.material.dispose();
    this.tex.dispose();
    this.group.removeFromParent();
  }
}
