// Couples recorded bodies to the water: probe points on hands, feet, head and torso are
// posed by exact FK at each fixed simulation step, and their motion relative to the still
// surface (z = level) drives ripple drops, foam, splash droplets, spray mist and bubbles.
// Everything is a pure function of broadcast time: per-step random numbers are seeded by
// (entrant, probe, step index).
import { Vector3 } from 'three/webgpu';
import type { BodyPoses, Vec3 } from '../core/types';
import type { Entrant } from '../entrants/entrant';
import { sampleQpos } from '../kinematics/interp';
import { type SplashParticles, dropSize } from './particles';
import type { Drop } from './ripples';

export type ProbeKind = 'hand' | 'foot' | 'head' | 'torso' | 'limb';

export interface ProbeSpec {
  body: string;
  /** offset in the body frame (m) */
  offset: Vec3;
  kind: ProbeKind;
  /** footprint radius on the surface (m) */
  radius: number;
}

/** Probe points on the Unitree G1 (offsets from the header geoms of the G1 meshes). */
export const G1_PROBES: ProbeSpec[] = [
  { body: 'left_hand_middle_1_link', offset: [0.035, 0, 0], kind: 'hand', radius: 0.07 },
  { body: 'right_hand_middle_1_link', offset: [0.035, 0, 0], kind: 'hand', radius: 0.07 },
  { body: 'left_wrist_yaw_link', offset: [0.085, 0, 0], kind: 'hand', radius: 0.08 },
  { body: 'right_wrist_yaw_link', offset: [0.085, 0, 0], kind: 'hand', radius: 0.08 },
  { body: 'left_elbow_link', offset: [0.05, 0, 0], kind: 'limb', radius: 0.07 },
  { body: 'right_elbow_link', offset: [0.05, 0, 0], kind: 'limb', radius: 0.07 },
  { body: 'left_ankle_roll_link', offset: [0.05, 0, -0.03], kind: 'foot', radius: 0.08 },
  { body: 'right_ankle_roll_link', offset: [0.05, 0, -0.03], kind: 'foot', radius: 0.08 },
  { body: 'left_knee_link', offset: [0, 0, -0.1], kind: 'limb', radius: 0.08 },
  { body: 'right_knee_link', offset: [0, 0, -0.1], kind: 'limb', radius: 0.08 },
  { body: 'torso_link', offset: [0.008, 0, 0.385], kind: 'head', radius: 0.12 },
  { body: 'torso_link', offset: [0.0, 0, 0.16], kind: 'torso', radius: 0.17 },
  { body: 'pelvis', offset: [0, 0, -0.05], kind: 'torso', radius: 0.16 },
];

export type Crossing = 'entry' | 'exit' | 'under' | 'air';

/** Classifies a probe's move from z0 to z1 against the surface at `level`. */
export function classifyCrossing(z0: number, z1: number, level: number): Crossing {
  const a = z0 > level;
  const b = z1 > level;
  if (a && !b) return 'entry';
  if (!a && b) return 'exit';
  return b ? 'air' : 'under';
}

/** Small deterministic PRNG (mulberry32) seeded from integers. */
export function rng(...seeds: number[]): () => number {
  let s = 0x9e3779b9;
  for (const v of seeds) s = Math.imul(s ^ (v | 0), 0x85ebca6b) ^ (s >>> 13);
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Source {
  entrant: Entrant;
  index: number;
  ids: number[];
  qpos: Float64Array;
  poses: BodyPoses;
  prev: Float64Array;
  hasPrev: boolean;
}

export interface InteractorSink {
  addDrop(d: Drop): void;
}

export interface InteractorOptions {
  level: number;
  probes?: ProbeSpec[];
  /** particle emission multiplier (tier budget) */
  budget?: number;
}

const tmp = new Vector3();

export class WaterInteractor {
  readonly level: number;
  readonly probes: ProbeSpec[];
  budget: number;
  private sources: Source[] = [];

  constructor(opts: InteractorOptions) {
    this.level = opts.level;
    this.probes = opts.probes ?? G1_PROBES;
    this.budget = opts.budget ?? 1;
  }

  bind(entrants: readonly Entrant[]): void {
    this.sources = entrants.map((entrant, index) => ({
      entrant,
      index,
      ids: this.probes.map((p) => entrant.kin.bodyIndex(p.body)),
      qpos: new Float64Array(entrant.replay.nq),
      poses: entrant.kin.createPoses(),
      prev: new Float64Array(this.probes.length * 3),
      hasPrev: false,
    }));
  }

  /** Forget previous positions (after a seek). */
  resetHistory(): void {
    for (const s of this.sources) s.hasPrev = false;
  }

  /** World position of probe j of a source for the pose currently in `s.poses`. */
  private probeWorld(s: Source, j: number, out: Vector3): Vector3 | null {
    const id = s.ids[j];
    if (id < 0) return null;
    const { pos, quat } = s.poses;
    const o = this.probes[j].offset;
    // rotate the offset by the body quaternion (w, x, y, z): o' = o + w t + q x t, t = 2 q x o
    const w = quat[id * 4];
    const qx = quat[id * 4 + 1];
    const qy = quat[id * 4 + 2];
    const qz = quat[id * 4 + 3];
    const tx = 2 * (qy * o[2] - qz * o[1]);
    const ty = 2 * (qz * o[0] - qx * o[2]);
    const tz = 2 * (qx * o[1] - qy * o[0]);
    out.set(
      pos[id * 3] + o[0] + w * tx + (qy * tz - qz * ty),
      pos[id * 3 + 1] + o[1] + w * ty + (qz * tx - qx * tz),
      pos[id * 3 + 2] + o[2] + w * tz + (qx * ty - qy * tx),
    );
    return out.applyMatrix4(s.entrant.root.matrixWorld);
  }

  /**
   * Poses every source at broadcast time T and emits the water response of the motion
   * since the previous step (h seconds earlier).
   */
  step(T: number, h: number, stepIndex: number, sink: InteractorSink, fx: SplashParticles | null): void {
    for (const s of this.sources) {
      const e = s.entrant;
      sampleQpos(e.replay, e.localTime(T), s.qpos);
      e.kin.compute(s.qpos, s.poses);
      e.root.updateMatrixWorld();
      for (let j = 0; j < this.probes.length; j++) {
        const p = this.probeWorld(s, j, tmp);
        if (!p) continue;
        const k = j * 3;
        if (s.hasPrev) {
          const vx = (p.x - s.prev[k]) / h;
          const vy = (p.y - s.prev[k + 1]) / h;
          const vz = (p.z - s.prev[k + 2]) / h;
          this.respond(s, j, p, s.prev[k + 2], vx, vy, vz, h, stepIndex, sink, fx);
        }
        s.prev[k] = p.x;
        s.prev[k + 1] = p.y;
        s.prev[k + 2] = p.z;
      }
      s.hasPrev = true;
    }
  }

  private respond(
    s: Source,
    j: number,
    p: Vector3,
    z0: number,
    vx: number,
    vy: number,
    vz: number,
    h: number,
    stepIndex: number,
    sink: InteractorSink,
    fx: SplashParticles | null,
  ): void {
    const L = this.level;
    const probe = this.probes[j];
    const speed = Math.hypot(vx, vy, vz);
    if (speed < 1e-3 || speed > 25) return; // still, or a discontinuity
    const hs = Math.hypot(vx, vy);
    const d = p.z - L;
    const kind = probe.kind;
    const cross = classifyCrossing(z0, p.z, L);
    const R = rng(s.index + 1, j + 1, stepIndex);
    const B = this.budget;
    const kindGain = kind === 'hand' ? 1 : kind === 'foot' ? 1.15 : kind === 'head' ? 0.7 : kind === 'torso' ? 0.55 : 0.6;

    if (cross === 'entry' && vz < -0.12) {
      const energy = Math.min(2.5, (Math.abs(vz) * 0.8 + hs * 0.35) * kindGain);
      // the entry churn spreads wider than the crater and starts torn, not as a solid disc
      sink.addDrop({ x: p.x, y: p.y, radius: probe.radius * 2.8, strength: -Math.min(0.03, 0.011 * energy), foam: Math.min(0.7, 0.3 * energy) });
      if (fx) {
        // splash crown: a narrow cone of drops thrown up and a little out around the entry
        const n = Math.round(Math.min(34, 8 + energy * 11) * B);
        const rim = probe.radius * 0.6;
        const lift = 0.6 + 0.4 * Math.min(1, energy);
        for (let i = 0; i < n; i++) {
          const a = (i / Math.max(1, n)) * Math.PI * 2 + R() * 0.6;
          const out = (0.3 + R() * 0.7) * (0.7 + 0.25 * Math.min(1.6, energy));
          const up = (1.3 + R() * 1.4) * lift;
          fx.droplets.spawn(
            p.x + Math.cos(a) * rim,
            p.y + Math.sin(a) * rim,
            L + 0.01,
            vx * 0.15 + Math.cos(a) * out,
            vy * 0.15 + Math.sin(a) * out,
            up,
            0.3 + R() * 0.35,
            dropSize(R(), R()),
          );
        }
        // a few fast central jets
        const nj = Math.round(Math.min(3, energy * 1.5) * B);
        for (let i = 0; i < nj; i++) {
          fx.droplets.spawn(p.x, p.y, L + 0.02, vx * 0.2 + (R() - 0.5) * 0.3, vy * 0.2 + (R() - 0.5) * 0.3, Math.min(2.8, 1.8 + R() * 1.0), 0.4 + R() * 0.3, dropSize(R(), R()));
        }
        // a thin low mist sheet spreading from the entry
        if (energy > 0.5) {
          const nm = R() < 0.5 * B + 0.3 ? 2 : 1;
          for (let i = 0; i < nm; i++) {
            const a = R() * Math.PI * 2;
            fx.mist.spawn(p.x, p.y, L + 0.04, vx * 0.12 + Math.cos(a) * 0.35, vy * 0.12 + Math.sin(a) * 0.35, 0.08 * energy, 0.45 + R() * 0.35, 0.09 + energy * 0.04);
          }
        }
        const nb = Math.round(Math.min(14, 2 + energy * 6) * B);
        for (let i = 0; i < nb; i++) {
          const f = R();
          fx.bubbles.spawn(
            p.x - vx * h * f + (R() - 0.5) * 0.08,
            p.y - vy * h * f + (R() - 0.5) * 0.08,
            L - 0.03 - R() * 0.25,
            vx * 0.25 + (R() - 0.5) * 0.2,
            vy * 0.25 + (R() - 0.5) * 0.2,
            -0.1 * R(),
            1.5 + R() * 2.5,
            0.006 + R() * 0.016,
            R() * 6.28,
          );
        }
      }
      return;
    }

    if (cross === 'exit' && vz > 0.12) {
      const energy = Math.min(2, (vz * 0.7 + hs * 0.25) * kindGain);
      sink.addDrop({ x: p.x, y: p.y, radius: probe.radius * 1.2, strength: Math.min(0.02, 0.007 * energy), foam: 0.18 * energy });
      if (fx) {
        // water shed by the limb as it leaves: drops trail its arc, then fall
        const n = Math.round(Math.min(14, 1 + energy * 7) * B);
        for (let i = 0; i < n; i++) {
          fx.droplets.spawn(
            p.x + (R() - 0.5) * probe.radius,
            p.y + (R() - 0.5) * probe.radius,
            L + 0.02 + R() * Math.max(0, d),
            vx * (0.25 + R() * 0.35) + (R() - 0.5) * 0.2,
            vy * (0.25 + R() * 0.35) + (R() - 0.5) * 0.2,
            Math.min(2.6, vz * (0.4 + R() * 0.5)),
            0.3 + R() * 0.4,
            dropSize(R(), R()),
          );
        }
      }
      return;
    }

    // moving through the top layer of water: wakes, bow waves, kick foam
    const zone = kind === 'torso' ? 0.32 : kind === 'head' ? 0.22 : 0.3;
    if (d < 0.04 && d > -zone && hs > 0.15) {
      const near = 1 - Math.max(0, -d) / zone;
      if (kind === 'torso' || kind === 'head') {
        const ux = vx / hs;
        const uy = vy / hs;
        const r = probe.radius;
        sink.addDrop({ x: p.x + ux * r, y: p.y + uy * r, radius: r * 1.3, strength: 0.0022 * hs * near, foam: 0.009 * hs * near });
        sink.addDrop({ x: p.x - ux * r * 0.6, y: p.y - uy * r * 0.6, radius: r * 1.5, strength: -0.0016 * hs * near, foam: 0.005 * hs * near });
      } else {
        sink.addDrop({ x: p.x, y: p.y, radius: probe.radius * 1.2, strength: -0.0022 * hs * near * kindGain, foam: Math.min(0.16, 0.03 * hs * hs * near * kindGain) });
      }
      // kicks and hard pulls near the surface throw spray
      if (fx && (kind === 'foot' || kind === 'hand') && Math.abs(vz) > 0.55 && d > -0.12) {
        const n = Math.round(R() * 2.4 * Math.min(2, Math.abs(vz)) * B);
        for (let i = 0; i < n; i++) {
          fx.droplets.spawn(
            p.x + (R() - 0.5) * 0.1,
            p.y + (R() - 0.5) * 0.1,
            L + 0.01,
            vx * 0.2 + (R() - 0.5) * 0.4,
            vy * 0.2 + (R() - 0.5) * 0.4,
            Math.min(2.2, 0.7 + R() * 0.8 * Math.min(2, Math.abs(vz))),
            0.3 + R() * 0.3,
            dropSize(R(), R()),
          );
        }
      }
    }

    // fast strokes under water shed air
    if (fx && d < -0.04 && speed > 0.5 && (kind === 'hand' || kind === 'foot')) {
      const pr = Math.min(0.9, 0.22 * speed) * B;
      if (R() < pr) {
        fx.bubbles.spawn(
          p.x + (R() - 0.5) * 0.06,
          p.y + (R() - 0.5) * 0.06,
          p.z,
          vx * 0.2,
          vy * 0.2,
          0.05,
          1.2 + R() * 2,
          0.005 + R() * 0.012,
          R() * 6.28,
        );
      }
    }
  }
}
