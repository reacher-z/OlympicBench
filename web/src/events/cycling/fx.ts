// Speed lines: faint air streaks trailing each rider, two per rider (shoulder height and
// rear-wheel hub height). Each streak starts behind the rider's rearmost extent so it never
// crosses the robot or the bike, fades in over its first 0.4 m and out toward the tail, and
// has a soft edge across its width. Length and strength follow the ground speed. Quads are
// rebuilt on the CPU each frame and turned toward the camera.
import { BufferAttribute, BufferGeometry, Color, DynamicDrawUsage, Mesh, type MeshBasicNodeMaterial, SRGBColorSpace, Vector3 } from 'three/webgpu';
import { abs, attribute, smoothstep, vec3 } from 'three/tsl';
import type { Entrant } from '../../entrants/entrant';
import { glowMaterial } from './glow';

interface Anchor {
  body: string;
  /** lift above the body origin (m) */
  dz: number;
  /** start of the streak behind the body origin (m, along the riding direction) */
  back: number;
  width: number;
  len: number;
  alpha: number;
}

export const ANCHORS: Anchor[] = [
  { body: 'torso_link', dz: 0.22, back: 0.55, width: 0.028, len: 1.0, alpha: 0.2 },
  { body: 'rear_wheel', dz: 0.0, back: 0.45, width: 0.022, len: 0.8, alpha: 0.14 },
];
/** trail time window (s): the streak covers the distance travelled in this time */
const WINDOW = 0.16;
const SEGMENTS = 8;
/** fade-in length at the head of a streak (m) */
const FADE_IN = 0.4;

interface Trail {
  entrant: Entrant;
  bodyId: number;
  anchor: Anchor;
  color: Color;
  speed: () => number;
}

/** Alpha along a streak at fraction a (0 head .. 1 tail) of total length L (m). */
export function streakAlpha(a: number, L: number): number {
  const fin = Math.min(1, (a * L) / FADE_IN);
  const s = fin * fin * (3 - 2 * fin);
  return s * Math.pow(1 - a, 1.5);
}

export class SpeedLines {
  readonly mesh: Mesh;
  private readonly trails: Trail[] = [];
  private readonly pos: Float32Array;
  private readonly col: Float32Array;
  private readonly geo = new BufferGeometry();
  private readonly mat: MeshBasicNodeMaterial;
  private readonly p = new Vector3();
  private readonly a = new Vector3();
  private readonly b = new Vector3();
  private readonly side = new Vector3();
  private readonly dir = new Vector3();
  private readonly toCam = new Vector3();

  constructor(entrants: { entrant: Entrant; speed: () => number; color: string }[]) {
    for (const { entrant, speed, color } of entrants) {
      const c = new Color().setStyle(color, SRGBColorSpace).lerp(new Color(1, 1, 1), 0.6);
      for (const anchor of ANCHORS) {
        const id = entrant.kin.bodyIndex(anchor.body);
        if (id < 0) continue;
        this.trails.push({ entrant, bodyId: id, anchor, color: c, speed });
      }
    }
    const nq = Math.max(1, this.trails.length * SEGMENTS);
    this.pos = new Float32Array(nq * 4 * 3);
    this.col = new Float32Array(nq * 4 * 4);
    const edge = new Float32Array(nq * 4);
    const index: number[] = [];
    for (let i = 0; i < nq; i++) {
      const b = i * 4;
      index.push(b, b + 1, b + 2, b + 2, b + 1, b + 3);
      edge.set([1, -1, 1, -1], b);
    }
    const pa = new BufferAttribute(this.pos, 3); // shares this.pos (Float32BufferAttribute would copy)
    pa.setUsage(DynamicDrawUsage);
    const ca = new BufferAttribute(this.col, 4);
    ca.setUsage(DynamicDrawUsage);
    this.geo.setAttribute('position', pa);
    this.geo.setAttribute('trail', ca);
    this.geo.setAttribute('edge', new BufferAttribute(edge, 1));
    this.geo.setIndex(index);
    this.mat = glowMaterial('cycling:speedlines', true);
    const t = attribute('trail', 'vec4');
    const soft = smoothstep(1, 0, abs(attribute('edge', 'float')));
    this.mat.colorNode = vec3(t.x, t.y, t.z).mul(t.w).mul(soft.mul(soft)).mul(1.3);
    this.mesh = new Mesh(this.geo, this.mat);
    this.mesh.name = 'cycling:speedlines';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 6;
  }

  update(camPos: Vector3): void {
    let k = 0;
    for (const tr of this.trails) {
      const v = tr.speed();
      const strength = Math.min(1, Math.max(0, (v - 7) / 9));
      const an = tr.anchor;
      const e = tr.entrant;
      e.worldPosById(tr.bodyId, this.p);
      this.p.z += an.dz;
      // riding direction = the lane root's +x (follows the oval when coasting into a turn)
      const m = e.root.matrixWorld.elements;
      this.dir.set(-m[0], -m[1], 0).normalize();
      const L = v * WINDOW * an.len;
      for (let sgm = 0; sgm < SEGMENTS; sgm++) {
        const a0 = sgm / SEGMENTS;
        const a1 = (sgm + 1) / SEGMENTS;
        this.a.copy(this.p).addScaledVector(this.dir, an.back + L * a0);
        this.b.copy(this.p).addScaledVector(this.dir, an.back + L * a1);
        this.toCam.copy(camPos).sub(this.a).normalize();
        this.side.crossVectors(this.dir, this.toCam).normalize();
        const w0 = an.width * (1 - a0 * 0.6);
        const w1 = an.width * (1 - a1 * 0.6);
        const al0 = strength * an.alpha * streakAlpha(a0, L);
        const al1 = strength * an.alpha * streakAlpha(a1, L);
        const s = this.side;
        const bq = k * 4;
        this.pos.set([this.a.x + s.x * w0, this.a.y + s.y * w0, this.a.z + s.z * w0, this.a.x - s.x * w0, this.a.y - s.y * w0, this.a.z - s.z * w0], bq * 3);
        this.pos.set([this.b.x + s.x * w1, this.b.y + s.y * w1, this.b.z + s.z * w1, this.b.x - s.x * w1, this.b.y - s.y * w1, this.b.z - s.z * w1], (bq + 2) * 3);
        const c = tr.color;
        this.col.set([c.r, c.g, c.b, al0, c.r, c.g, c.b, al0, c.r, c.g, c.b, al1, c.r, c.g, c.b, al1], bq * 4);
        k++;
      }
    }
    this.geo.getAttribute('position').needsUpdate = true;
    this.geo.getAttribute('trail').needsUpdate = true;
  }

  dispose(): void {
    this.mesh.removeFromParent();
    this.geo.dispose();
    this.mat.dispose();
  }
}
