// Exact MuJoCo forward kinematics (mj_kinematics, engine_core_smooth.c) over the .olyr
// header model. Poses are indexed by MuJoCo body id so they compare 1:1 with data.xpos/xquat.
import type { BodyPoses, MjQuat, OlyrBody, OlyrGeom, OlyrHeader, Vec3 } from '../core/types';
import { axisAngle2Quat, mulQuat, normalize4, rotVecQuat } from './quat';

const JT_FREE = 0;
const JT_BALL = 1;
const JT_SLIDE = 2;
const JT_HINGE = 3;
const JOINT_CODE: Record<string, number> = { free: JT_FREE, ball: JT_BALL, slide: JT_SLIDE, hinge: JT_HINGE };

export class KinematicModel {
  /** max body id + 1 (MuJoCo nbody when every body is listed); world is id 0. */
  readonly nbody: number;
  readonly nq: number;
  /** listed bodies in processing (topological) order */
  readonly bodies: readonly OlyrBody[];
  private readonly byName = new Map<string, number>();
  private readonly byId = new Map<number, OlyrBody>();
  private readonly ids: Int32Array;
  private readonly parents: Int32Array;
  private readonly bpos: Float64Array;
  private readonly bquat: Float64Array;
  private readonly jStart: Int32Array;
  private readonly jCount: Int32Array;
  private readonly jType: Int32Array;
  private readonly jAdr: Int32Array;
  private readonly jAxis: Float64Array;
  private readonly jPos: Float64Array;
  // scratch
  private readonly xanchor = new Float64Array(3);
  private readonly xaxis = new Float64Array(3);
  private readonly vec = new Float64Array(3);
  private readonly qloc = new Float64Array(4);
  private readonly xpos = new Float64Array(3);
  private readonly xquat = new Float64Array(4);

  constructor(model: OlyrHeader['model']) {
    this.nq = model.nq;
    this.bodies = model.bodies;
    const n = model.bodies.length;
    let maxId = 0;
    const seen = new Set<number>([0]);
    let nj = 0;
    for (const b of model.bodies) {
      if (!Number.isInteger(b.id) || b.id <= 0) throw new Error(`body ${b.name}: invalid id ${b.id}`);
      if (seen.has(b.id)) throw new Error(`body ${b.name}: duplicate id ${b.id}`);
      if (!seen.has(b.parent)) {
        throw new Error(`body ${b.name} (id ${b.id}): parent ${b.parent} is not listed before it`);
      }
      seen.add(b.id);
      maxId = Math.max(maxId, b.id);
      if (b.name) this.byName.set(b.name, b.id);
      this.byId.set(b.id, b);
      nj += b.joints.length;
    }
    this.nbody = maxId + 1;
    this.ids = new Int32Array(n);
    this.parents = new Int32Array(n);
    this.bpos = new Float64Array(n * 3);
    this.bquat = new Float64Array(n * 4);
    this.jStart = new Int32Array(n);
    this.jCount = new Int32Array(n);
    this.jType = new Int32Array(nj);
    this.jAdr = new Int32Array(nj);
    this.jAxis = new Float64Array(nj * 3);
    this.jPos = new Float64Array(nj * 3);
    let j = 0;
    model.bodies.forEach((b, i) => {
      this.ids[i] = b.id;
      this.parents[i] = b.parent;
      this.bpos.set(b.pos, i * 3);
      this.bquat.set(b.quat, i * 4);
      normalize4(this.bquat, i * 4);
      this.jStart[i] = j;
      this.jCount[i] = b.joints.length;
      for (const jt of b.joints) {
        const code = JOINT_CODE[jt.type];
        if (code === undefined) throw new Error(`body ${b.name}: unknown joint type ${jt.type}`);
        if (code === JT_FREE && b.joints.length !== 1) throw new Error(`body ${b.name}: free joint must be alone`);
        const width = code === JT_FREE ? 7 : code === JT_BALL ? 4 : 1;
        if (jt.qposadr < 0 || jt.qposadr + width > model.nq) {
          throw new Error(`body ${b.name}: qposadr ${jt.qposadr} out of range for nq ${model.nq}`);
        }
        this.jType[j] = code;
        this.jAdr[j] = jt.qposadr;
        const ax = jt.axis ?? [0, 0, 1];
        const an = Math.hypot(ax[0], ax[1], ax[2]) || 1;
        this.jAxis[j * 3] = ax[0] / an;
        this.jAxis[j * 3 + 1] = ax[1] / an;
        this.jAxis[j * 3 + 2] = ax[2] / an;
        this.jPos.set(jt.pos ?? [0, 0, 0], j * 3);
        j++;
      }
    });
  }

  /** MuJoCo body id for a body name, or -1. */
  bodyIndex(name: string): number {
    return this.byName.get(name) ?? -1;
  }

  body(id: number): OlyrBody | undefined {
    return this.byId.get(id);
  }

  /**
   * Computes world poses of every listed body from qpos (mj_kinematics semantics):
   * free joints set the body pose directly; otherwise body frame = parent * (pos, quat),
   * then joints in order (slide translates along the axis; hinge/ball rotate about the
   * joint anchor). Hinge/slide offsets use qpos - qpos0 with qpos0 = 0 (true for all events).
   */
  compute(qpos: ArrayLike<number>, out: BodyPoses): void {
    const P = out.pos;
    const Q = out.quat;
    P[0] = 0; P[1] = 0; P[2] = 0;
    Q[0] = 1; Q[1] = 0; Q[2] = 0; Q[3] = 0;
    const { xpos, xquat, xanchor, xaxis, vec, qloc } = this;
    for (let i = 0; i < this.ids.length; i++) {
      const id = this.ids[i];
      const js = this.jStart[i];
      const jn = this.jCount[i];
      if (jn === 1 && this.jType[js] === JT_FREE) {
        const a = this.jAdr[js];
        xpos[0] = qpos[a]; xpos[1] = qpos[a + 1]; xpos[2] = qpos[a + 2];
        xquat[0] = qpos[a + 3]; xquat[1] = qpos[a + 4]; xquat[2] = qpos[a + 5]; xquat[3] = qpos[a + 6];
        normalize4(xquat, 0);
      } else {
        const pid = this.parents[i];
        if (pid !== 0) {
          rotVecQuat(xpos, 0, this.bpos, i * 3, Q, pid * 4);
          xpos[0] += P[pid * 3]; xpos[1] += P[pid * 3 + 1]; xpos[2] += P[pid * 3 + 2];
          mulQuat(xquat, 0, Q, pid * 4, this.bquat, i * 4);
        } else {
          xpos[0] = this.bpos[i * 3]; xpos[1] = this.bpos[i * 3 + 1]; xpos[2] = this.bpos[i * 3 + 2];
          xquat[0] = this.bquat[i * 4]; xquat[1] = this.bquat[i * 4 + 1];
          xquat[2] = this.bquat[i * 4 + 2]; xquat[3] = this.bquat[i * 4 + 3];
        }
        for (let j = js; j < js + jn; j++) {
          const a = this.jAdr[j];
          const type = this.jType[j];
          rotVecQuat(xaxis, 0, this.jAxis, j * 3, xquat, 0);
          rotVecQuat(xanchor, 0, this.jPos, j * 3, xquat, 0);
          xanchor[0] += xpos[0]; xanchor[1] += xpos[1]; xanchor[2] += xpos[2];
          if (type === JT_SLIDE) {
            const d = qpos[a];
            xpos[0] += xaxis[0] * d; xpos[1] += xaxis[1] * d; xpos[2] += xaxis[2] * d;
          } else {
            if (type === JT_BALL) {
              qloc[0] = qpos[a]; qloc[1] = qpos[a + 1]; qloc[2] = qpos[a + 2]; qloc[3] = qpos[a + 3];
              normalize4(qloc, 0);
            } else {
              axisAngle2Quat(qloc, 0, this.jAxis, j * 3, qpos[a]);
            }
            mulQuat(xquat, 0, xquat, 0, qloc, 0);
            // correct for off-center rotation
            rotVecQuat(vec, 0, this.jPos, j * 3, xquat, 0);
            xpos[0] = xanchor[0] - vec[0]; xpos[1] = xanchor[1] - vec[1]; xpos[2] = xanchor[2] - vec[2];
          }
        }
        normalize4(xquat, 0);
      }
      P[id * 3] = xpos[0]; P[id * 3 + 1] = xpos[1]; P[id * 3 + 2] = xpos[2];
      Q[id * 4] = xquat[0]; Q[id * 4 + 1] = xquat[1]; Q[id * 4 + 2] = xquat[2]; Q[id * 4 + 3] = xquat[3];
    }
  }

  /** World pose of a geom attached to `bodyId`: body pose * (geom.pos, geom.quat). */
  geomWorld(bodyId: number, geom: OlyrGeom, poses: BodyPoses, outPos: Vec3, outQuat: MjQuat): void {
    rotVecQuat(outPos, 0, geom.pos, 0, poses.quat, bodyId * 4);
    outPos[0] += poses.pos[bodyId * 3];
    outPos[1] += poses.pos[bodyId * 3 + 1];
    outPos[2] += poses.pos[bodyId * 3 + 2];
    mulQuat(outQuat, 0, poses.quat, bodyId * 4, geom.quat, 0);
    normalize4(outQuat, 0);
  }

  /** Allocates a BodyPoses sized for this model (identity everywhere). */
  createPoses(): BodyPoses {
    const quat = new Float64Array(this.nbody * 4);
    for (let i = 0; i < this.nbody; i++) quat[i * 4] = 1;
    return { pos: new Float64Array(this.nbody * 3), quat };
  }
}
