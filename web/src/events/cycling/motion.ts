// What a rider does once its recording has ended. The replay stops at the finish mark (or at
// the crash foul), so without this a rider halts dead on the line at full speed, or hangs
// mid-fall at 55 degrees of lean:
//   - coast: a finisher rolls on along the oval (into the banking) at a speed decaying from
//     the recorded end speed, pedalling its last recorded crank revolution in a loop at the
//     matching cadence (track bikes are fixed gear), wheels turning with the distance;
//   - crash: a rider whose replay ends in CRASH_FOUL completes the fall about the wheels'
//     ground contact line until the robot lies on the boards, with a short slide and bounce,
//     wheels spinning down;
//   - hold: anything else keeps its last recorded frame.
// Everything is a pure function of broadcast time T, so paused frames reproduce exactly.
import { Matrix4, Quaternion, Vector3 } from 'three/webgpu';
import type { BodyPoses, OlyrBody, Replay } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { applyBodyPose } from '../../kinematics/convert';
import { sampleQpos } from '../../kinematics/interp';
import type { Oval } from './layout';

/** speed decay time constant of a coasting finisher (s) */
export const COAST_TAU = 3.5;
/** fall completion time from the last recorded lean to the ground (s) */
export const FALL_TIME = 0.38;
/** wheel spin-down time constant after a crash (s) */
const SPIN_TAU = 1.2;
/** final lean of a fallen bike (rad) */
const MAX_LEAN = (88 * Math.PI) / 180;
const WHEEL_R = 0.27;

export type AfterKind = 'coast' | 'crash' | 'hold';

/** Distance rolled Δt seconds after the end at end speed v with decay time tau. */
export function coastDistance(v: number, dt: number, tau = COAST_TAU): number {
  return dt <= 0 ? 0 : v * tau * (1 - Math.exp(-dt / tau));
}

/** Recorded-time phase advanced by a cadence decaying like the speed. */
export function coastPhase(dt: number, tau = COAST_TAU): number {
  return dt <= 0 ? 0 : tau * (1 - Math.exp(-dt / tau));
}

const Z = new Vector3(0, 0, 1);

/**
 * Lane-local -> world matrix for a rider that has rolled `dist` metres along the oval from
 * lane-local end position (xe, ye), in a lane whose centre is at world y = laneY. The rider
 * follows the oval at its own distance from the inner edge, heading along the oval tangent
 * and rolled so it stands normal to the banked boards.
 */
export function coastMatrix(oval: Oval, laneY: number, xe: number, ye: number, dist: number, out = new Matrix4()): Matrix4 {
  const s = xe - oval.p.x0 + dist;
  const u = oval.p.yIn - (laneY + ye);
  const p = oval.at(s, u);
  const e = oval.edge(s);
  const tx = -e.ny;
  const ty = e.nx;
  const heading = Math.atan2(ty, tx);
  // the surface tilt at this u (0 on the flat straight; the lanes' banking in the turns)
  const bank = u >= 0 ? oval.bank(s) : 0;
  const tangent = _t.set(tx, ty, 0);
  const qRoll = _q1.setFromAxisAngle(tangent, -bank);
  const qYaw = _q2.setFromAxisAngle(Z, heading);
  const q = qRoll.multiply(qYaw);
  _m.makeTranslation(-xe, -ye, 0);
  out.makeRotationFromQuaternion(q);
  out.setPosition(p.x, p.y, p.z);
  return out.multiply(_m);
}

const _t = new Vector3();
const _q1 = new Quaternion();
const _q2 = new Quaternion();
const _m = new Matrix4();

/**
 * Largest extra rotation (rad, <= maxAngle) about the axis `k` through `pivot` that keeps
 * every sample point at least `clear` above the floor. Points are lane-local.
 */
export function fallAngle(points: { p: Vector3; clear: number }[], pivot: Vector3, k: Vector3, maxAngle: number, step = Math.PI / 360): number {
  const q = new Quaternion();
  const v = new Vector3();
  let best = 0;
  for (let a = 0; a <= maxAngle + 1e-9; a += step) {
    q.setFromAxisAngle(k, a);
    let ok = true;
    for (const { p, clear } of points) {
      v.copy(p).sub(pivot).applyQuaternion(q).add(pivot);
      if (v.z < clear) {
        ok = false;
        break;
      }
    }
    if (!ok) break;
    best = a;
  }
  return best;
}

interface FreeJoint {
  adr: number;
}

/** A sample point on a body's collision hull (body frame) and the clearance it keeps. */
export interface CrashSample {
  body: number;
  p: Vector3;
  clear: number;
  /** CORE (stops the fall), SOFT (ignored), or a limb chain id */
  chain: number;
}
const CORE = -1;
const SOFT = -2;

/** A limb chain: its body ids and the three joints (qpos addresses) that fold it. */
interface LimbChain {
  id: number;
  adr: number[];
}
interface ChainOffset {
  adr: number[];
  d: number[];
}

const LIMB_CHAINS: [RegExp, string[]][] = [
  [/^left_(hip|knee|ankle)/, ['left_hip_pitch_link', 'left_hip_roll_link', 'left_knee_link']],
  [/^right_(hip|knee|ankle)/, ['right_hip_pitch_link', 'right_hip_roll_link', 'right_knee_link']],
  [/^left_(shoulder|elbow|wrist|hand)/, ['left_shoulder_pitch_link', 'left_shoulder_roll_link', 'left_elbow_link']],
  [/^right_(shoulder|elbow|wrist|hand)/, ['right_shoulder_pitch_link', 'right_shoulder_roll_link', 'right_elbow_link']],
];

function chainOf(b: OlyrBody): number {
  if (b.role !== 'robot') return /crank/.test(b.name) ? SOFT : CORE;
  const i = LIMB_CHAINS.findIndex(([re]) => re.test(b.name));
  return i >= 0 ? i : CORE;
}

/**
 * Hull sample points of every body: capsule end points (clearance = radius), box and mesh
 * bounding-box corners (meshes pulled in to 80 %: their hulls are rounded), wheel rims.
 */
export function crashSamples(bodies: readonly OlyrBody[]): CrashSample[] {
  const out: CrashSample[] = [];
  const q = new Quaternion();
  for (const b of bodies) {
    const chain = chainOf(b);
    // wheels: a thin wheel rolling over about its own contact line stays above the boards
    // until it lies flat; the tolerance absorbs tyre squash and the spoke and disc hulls
    const wheel = /wheel/.test(b.name);
    const add = (p: Vector3, clear: number) => out.push({ body: b.id, p, clear: wheel ? -0.03 : clear, chain });
    for (const g of b.geoms) {
      if (g.type === 'plane') continue;
      q.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
      const c = new Vector3(...g.pos);
      const at = (x: number, y: number, z: number) => new Vector3(x, y, z).applyQuaternion(q).add(c);
      const [a, bb, cc] = g.size;
      if (g.type === 'capsule') {
        add(at(0, 0, bb), a);
        add(at(0, 0, -bb), a);
      } else if (g.type === 'sphere') {
        add(c.clone(), a);
      } else if (g.type === 'ellipsoid' && Math.abs(a - cc) < 1e-6 && bb < 0.25 * a) {
        // a wheel: its rim in the local xz plane
        for (let k = 0; k < 16; k++) add(at(a * Math.cos((k * Math.PI) / 8), 0, a * Math.sin((k * Math.PI) / 8)), 0);
      } else if (g.type === 'cylinder') {
        for (let k = 0; k < 8; k++) for (const h of [-bb, bb]) add(at(a * Math.cos((k * Math.PI) / 4), a * Math.sin((k * Math.PI) / 4), h), 0);
      } else {
        const k = g.type === 'mesh' ? 0.8 : 1;
        const hz = g.type === 'ellipsoid' ? 0.7 : 1;
        for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) add(at(sx * a * k * hz, sy * bb * k * hz, sz * cc * k * hz), 0);
      }
    }
  }
  return out;
}

function limbChains(bodies: readonly OlyrBody[]): LimbChain[] {
  const out: LimbChain[] = [];
  LIMB_CHAINS.forEach(([, names], id) => {
    const adr = names.map((n) => hinge(bodies.find((b) => b.name === n)));
    if (adr.every((a) => a >= 0)) out.push({ id, adr });
  });
  return out;
}

/**
 * Smallest joint offsets (hip or shoulder pitch, roll, knee or elbow) that keep every sample
 * of a limb above the boards once the whole rider is rotated by q about pivot; a coarse grid
 * refined around its best cell. Returns the offsets and the penetration left (m).
 */
function foldLimb(
  e: Entrant,
  qpos0: Float64Array,
  chain: LimbChain,
  samples: CrashSample[],
  pivot: Vector3,
  q: Quaternion,
  world: (s: CrashSample, poses: BodyPoses, out: Vector3) => Vector3,
): { offsets: number[]; penetration: number } {
  if (!samples.length) return { offsets: [0, 0, 0], penetration: 0 };
  const qpos = Float64Array.from(qpos0);
  const P = e.kin.createPoses();
  const v = new Vector3();
  const pen = (d: number[]): number => {
    chain.adr.forEach((adr, k) => (qpos[adr] = qpos0[adr] + d[k]));
    e.kin.compute(qpos, P);
    let worst = 0;
    for (const s of samples) {
      world(s, P, v).sub(pivot).applyQuaternion(q).add(pivot);
      worst = Math.max(worst, s.clear - v.z);
    }
    return worst;
  };
  const p0 = pen([0, 0, 0]);
  if (p0 <= 0) return { offsets: [0, 0, 0], penetration: 0 };
  const cost = (d: number[], p: number) => Math.max(0, p) * 100 + Math.abs(d[0]) + Math.abs(d[1]) + Math.abs(d[2]);
  let best = [0, 0, 0];
  let bestP = p0;
  let bestC = cost(best, p0);
  const search = (c: number[], step: number[], n: number) => {
    for (let i = -n; i <= n; i++)
      for (let j = -n; j <= n; j++)
        for (let k = -n; k <= n; k++) {
          const d = [c[0] + i * step[0], c[1] + j * step[1], c[2] + k * step[2]];
          if (Math.abs(d[0]) > 1.4 || Math.abs(d[1]) > 1.2 || Math.abs(d[2]) > 1.6) continue;
          const p = pen(d);
          const cc = cost(d, p);
          if (cc < bestC) {
            best = d;
            bestP = p;
            bestC = cc;
          }
        }
  };
  search([0, 0, 0], [0.35, 0.3, 0.4], 3);
  search(best, [0.12, 0.1, 0.13], 2);
  search(best, [0.04, 0.035, 0.045], 1);
  return { offsets: best, penetration: Math.max(0, bestP) };
}

const _qa = new Quaternion();

function hinge(b: OlyrBody | undefined): number {
  return b?.joints[0]?.type === 'hinge' ? b.joints[0].qposadr : -1;
}

function frameVal(r: Replay, i: number, adr: number): number {
  return r.frames[Math.min(r.nFrames - 1, Math.max(0, i)) * r.nq + adr];
}

export class AfterMotion {
  readonly kind: AfterKind;
  /** broadcast time at which the recording ends */
  readonly tEnd: number;
  /** recorded end speed along +x (m/s) */
  readonly vEnd: number;
  /** foul code shown over a rider that did not finish (null for finishers) */
  readonly dnf: string | null;
  private readonly tLast: number;
  private readonly tRev: number | null = null;
  private readonly free: FreeJoint[] = [];
  private readonly rootAdr: number = -1;
  private readonly wheels: { adr: number; rate: number; angle: number }[] = [];
  private readonly end = new Vector3();
  // crash
  private readonly pivot = new Vector3();
  private readonly axis = new Vector3(1, 0, 0);
  private readonly heading = new Vector3(1, 0, 0);
  private fall = 0;
  private slide = 0;
  private limbOffsets: ChainOffset[] = [];
  /** lane-local point above the fallen rider (for the DNF tag) */
  readonly tagPoint = new Vector3();
  private readonly qpos: Float64Array;
  private loopEnds: [Float64Array, Float64Array] | null = null;
  private readonly base = new Matrix4();

  constructor(
    readonly entrant: Entrant,
    readonly laneY: number,
    readonly oval: Oval | null,
  ) {
    const r = entrant.replay;
    const h = r.header;
    const bodies = entrant.modelBodies;
    this.base.makeTranslation(0, laneY, 0);
    this.tEnd = entrant.span.end;
    this.tLast = (h.timing.t0 ?? 0) + (r.nFrames - 1) * r.dt;
    this.qpos = new Float64Array(r.nq);
    for (const b of bodies) if (b.joints[0]?.type === 'free') this.free.push({ adr: b.joints[0].qposadr });
    const root = bodies.find((b) => b.role === 'robot' && b.parent === 0);
    this.rootAdr = root?.joints[0]?.type === 'free' ? root.joints[0].qposadr : -1;
    const n = r.nFrames;
    const back = Math.min(10, n - 1);
    this.vEnd = this.rootAdr >= 0 && back > 0 ? (frameVal(r, n - 1, this.rootAdr) - frameVal(r, n - 1 - back, this.rootAdr)) / (back * r.dt) : 0;
    if (this.rootAdr >= 0) this.end.set(frameVal(r, n - 1, this.rootAdr), frameVal(r, n - 1, this.rootAdr + 1), frameVal(r, n - 1, this.rootAdr + 2));
    for (const name of ['rear_wheel', 'front_wheel']) {
      const adr = hinge(bodies.find((b) => b.name === name));
      if (adr < 0) continue;
      const rate = n > 2 ? (frameVal(r, n - 1, adr) - frameVal(r, n - 3, adr)) / (2 * r.dt) : 0;
      this.wheels.push({ adr, rate, angle: frameVal(r, n - 1, adr) });
    }
    const crashed = h.result.fouls.find((f) => /CRASH|FALL/i.test(f.code));
    const finished = h.marks.some((m) => m.kind === 'finish');
    this.dnf = h.result.valid || finished ? null : (h.result.fouls[0]?.code ?? 'DNF');
    if (finished && this.vEnd > 0.5 && oval) {
      this.kind = 'coast';
      const crankAdr = hinge(bodies.find((b) => b.name === 'bike_crank'));
      if (crankAdr >= 0) {
        const c1 = frameVal(r, n - 1, crankAdr);
        for (let i = n - 2; i >= 0; i--) {
          const c = frameVal(r, i, crankAdr);
          if (Math.abs(c1 - c) >= 2 * Math.PI) {
            // interpolate the exact time one crank revolution before the end
            const cn = frameVal(r, i + 1, crankAdr);
            const f = (2 * Math.PI - Math.abs(c1 - cn)) / Math.max(1e-6, Math.abs(cn - c));
            this.tRev = (h.timing.t0 ?? 0) + (i + 1 - f) * r.dt;
            break;
          }
        }
      }
    } else if (crashed) {
      this.kind = 'crash';
      this.analyseCrash();
    } else {
      this.kind = 'hold';
    }
  }

  /**
   * Computes the fall from the last recorded frame: the pivot and axis (the wheels' ground
   * contact line), the final roll (bike and trunk come to rest on the boards: only the frame,
   * wheels, pelvis and torso stop the fall, never a dangling knee or foot), and the joint
   * offsets that fold each limb out of the floor in that resting pose.
   */
  private analyseCrash(): void {
    const e = this.entrant;
    const r = e.replay;
    const bodies = e.modelBodies;
    sampleQpos(r, this.tLast, this.qpos);
    // the bars swing straight as the bike goes down, so both wheels lie in the frame plane
    // and the bike rolls over about one ground line
    const steerAdr = hinge(bodies.find((b) => b.name === 'bike_fork'));
    const steer = steerAdr >= 0 ? -this.qpos[steerAdr] : 0;
    if (steerAdr >= 0) this.qpos[steerAdr] = 0;
    const P: BodyPoses = e.kin.createPoses();
    e.kin.compute(this.qpos, P);
    const pos = (id: number, out: Vector3) => out.set(P.pos[id * 3], P.pos[id * 3 + 1], P.pos[id * 3 + 2]);
    const rot = (id: number) => new Quaternion(P.quat[id * 4 + 1], P.quat[id * 4 + 2], P.quat[id * 4 + 3], P.quat[id * 4]);
    const frame = bodies.find((b) => b.name === 'bike_frame') ?? bodies.find((b) => b.role === 'robot' && b.parent === 0);
    if (!frame) return;
    const qf = rot(frame.id);
    const fwd = new Vector3(1, 0, 0).applyQuaternion(qf);
    const up = new Vector3(0, 0, 1).applyQuaternion(qf);
    this.heading.set(fwd.x, fwd.y, 0).normalize();
    // ground contact of each wheel: lowest point of its rim
    const contacts: Vector3[] = [];
    for (const name of ['rear_wheel', 'front_wheel']) {
      const w = bodies.find((b) => b.name === name);
      if (!w) continue;
      const c = pos(w.id, new Vector3());
      const axle = new Vector3(0, 1, 0).applyQuaternion(rot(w.id));
      const d = new Vector3(0, 0, -1).addScaledVector(axle, axle.z).normalize();
      contacts.push(c.addScaledVector(d, WHEEL_R));
    }
    if (contacts.length === 2) {
      this.pivot.copy(contacts[0]);
      this.axis.copy(contacts[1]).sub(contacts[0]).setZ(0).normalize();
    } else {
      pos(frame.id, this.pivot).setZ(0);
      this.axis.copy(this.heading);
    }
    // rotate toward the side the bike already leans to
    const lean = up.clone().addScaledVector(this.axis, -up.dot(this.axis)).setZ(0);
    if (lean.lengthSq() < 1e-8) lean.set(-this.axis.y, this.axis.x, 0);
    lean.normalize();
    if (new Vector3().crossVectors(this.axis, up).dot(lean) < 0) this.axis.negate();
    const lean0 = Math.acos(Math.min(1, Math.max(-1, up.z)));

    const samples = crashSamples(bodies);
    const world = (s: CrashSample, poses: BodyPoses, out: Vector3) => {
      const id = s.body;
      _qa.set(poses.quat[id * 4 + 1], poses.quat[id * 4 + 2], poses.quat[id * 4 + 3], poses.quat[id * 4]);
      return out.copy(s.p).applyQuaternion(_qa).add(_t.set(poses.pos[id * 3], poses.pos[id * 3 + 1], poses.pos[id * 3 + 2]));
    };
    const maxFall = Math.max(0, MAX_LEAN - lean0);
    // core hull points stop the fall; points already pressed into the boards keep their
    // recorded depth
    const core = samples
      .filter((s) => s.chain === CORE)
      .map((s) => {
        const p = world(s, P, new Vector3());
        return { p, clear: Math.min(s.clear, p.z - 0.004) };
      });
    let fall = fallAngle(core, this.pivot, this.axis, maxFall);
    // fold each limb clear of the floor in the resting pose; if a limb cannot be folded clear
    // (it would have to pass through the bike), the rider rests a little less flat
    const chains = limbChains(bodies);
    let offsets: ChainOffset[] = [];
    for (let iter = 0; iter < 20; iter++) {
      const q = new Quaternion().setFromAxisAngle(this.axis, fall);
      offsets = [];
      let worst = 0;
      for (const c of chains) {
        const res = foldLimb(e, this.qpos, c, samples.filter((s) => s.chain === c.id), this.pivot, q, world);
        if (res.offsets.some((d) => d !== 0)) offsets.push({ adr: c.adr, d: res.offsets });
        worst = Math.max(worst, res.penetration);
      }
      // a hull corner up to 2 cm into the boards is hidden by the rounded robot shell
      if (worst <= 0.02 || fall <= 0.05) break;
      fall = Math.max(0, fall - (1.5 * Math.PI) / 180);
    }
    this.fall = fall;
    if (steer !== 0) offsets.push({ adr: [steerAdr], d: [steer] });
    this.limbOffsets = offsets;
    this.slide = Math.min(0.8, 0.3 + 0.25 * Math.abs(this.vEnd));
    // tag point: above the head after the fall
    const torso = bodies.find((b) => b.name === 'torso_link');
    if (torso) pos(torso.id, this.tagPoint).add(new Vector3(0, 0, 0.42).applyQuaternion(rot(torso.id)));
    else pos(frame.id, this.tagPoint);
    const q = new Quaternion().setFromAxisAngle(this.axis, this.fall);
    this.tagPoint.sub(this.pivot).applyQuaternion(q).add(this.pivot).addScaledVector(this.heading, this.slide);
    this.tagPoint.z = Math.max(this.tagPoint.z, 0.2) + 0.85;
  }

  /** Seconds past the end of the recording at broadcast T (0 before the end). */
  past(T: number): number {
    return Math.max(0, T - this.tEnd);
  }

  /** Ground speed at T (m/s) for a rider past its recording. */
  speedAt(T: number): number {
    const dt = this.past(T);
    if (this.kind === 'coast') return this.vEnd * Math.exp(-dt / COAST_TAU);
    return 0;
  }

  /** Lane-local -> world transform of the entrant at T. */
  matrixAt(T: number, out = new Matrix4()): Matrix4 {
    const dt = this.past(T);
    if (dt <= 0 || this.kind === 'hold') return out.copy(this.base);
    if (this.kind === 'coast' && this.oval) {
      return coastMatrix(this.oval, this.laneY, this.end.x, this.end.y, coastDistance(this.vEnd, dt), out);
    }
    // crash: accelerating fall about the contact line, then a small bounce; slide along
    const u = Math.min(1, dt / FALL_TIME);
    const a = this.fall * u * u;
    const after = dt - FALL_TIME;
    const bounce = after > 0 && after < 0.2 ? 0.03 * Math.sin((Math.PI * after) / 0.2) * (1 - after / 0.2) : 0;
    const slide = this.slide * (1 - Math.exp(-dt / 0.17));
    _q1.setFromAxisAngle(this.axis, a);
    out.makeRotationFromQuaternion(_q1);
    // rotation about the pivot: p' = R (p - c) + c
    _t.copy(this.pivot).applyQuaternion(_q1);
    out.setPosition(this.pivot.x - _t.x + this.heading.x * slide, this.pivot.y - _t.y + this.heading.y * slide, this.pivot.z - _t.z + bounce);
    return out.premultiply(this.base);
  }

  /**
   * Re-poses the entrant for T past its recording: a finisher pedals its last crank turn in a
   * loop at the decaying cadence; wheels keep turning (coast) or spin down (crash). Call after
   * entrant.update(T). Returns false when nothing was changed.
   */
  pose(T: number): boolean {
    const dt = this.past(T);
    if (dt <= 0 || this.kind === 'hold') return false;
    const e = this.entrant;
    const r = e.replay;
    const q = this.qpos;
    if (this.kind === 'coast' && this.tRev !== null) {
      const P = this.tLast - this.tRev;
      const tl = this.tRev + (coastPhase(dt) % P);
      sampleQpos(r, tl, q);
      // remove the forward travel inside the loop: every free body keeps the end position
      // plus its sway about the straight line through the loop's end points
      const w = (tl - this.tRev) / P;
      if (!this.loopEnds) {
        this.loopEnds = [new Float64Array(r.nq), new Float64Array(r.nq)];
        sampleQpos(r, this.tRev, this.loopEnds[0]);
        sampleQpos(r, this.tLast, this.loopEnds[1]);
      }
      const [s0, s1] = this.loopEnds;
      for (const f of this.free) {
        for (let k = 0; k < 3; k++) {
          const a = f.adr + k;
          q[a] = s1[a] + (q[a] - (s0[a] + (s1[a] - s0[a]) * w));
        }
      }
    } else {
      sampleQpos(r, this.tLast, q);
      if (this.kind === 'crash' && this.limbOffsets.length) {
        // limbs fold out of the floor as the rider goes down
        const u = Math.min(1, dt / FALL_TIME);
        const w = u * u * (3 - 2 * u);
        for (const o of this.limbOffsets) o.adr.forEach((adr, k) => (q[adr] += o.d[k] * w));
      }
    }
    const turn = this.kind === 'coast' ? coastPhase(dt) : SPIN_TAU * (1 - Math.exp(-dt / SPIN_TAU));
    for (const wh of this.wheels) q[wh.adr] = wh.angle + wh.rate * turn;
    e.qpos.set(q);
    e.kin.compute(e.qpos, e.poses);
    for (const b of e.kin.bodies) applyBodyPose(e.bodies[b.id], e.poses, b.id);
    return true;
  }

  /** Wheel angular rate (rad/s) at T past the recording, rear wheel. */
  wheelRateAt(T: number): number {
    const dt = this.past(T);
    const w = this.wheels[0]?.rate ?? 0;
    if (this.kind === 'coast') return w * Math.exp(-dt / COAST_TAU);
    if (this.kind === 'crash') return w * Math.exp(-dt / SPIN_TAU);
    return 0;
  }
}
