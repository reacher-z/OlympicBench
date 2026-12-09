// An Entrant is one replay placed in a lane: a flat set of body Object3Ds (indexed by
// MuJoCo body id) under a lane-transformed root, posed every frame by exact FK.
import { Group, Matrix4, Object3D, Vector3 } from 'three/webgpu';
import type { BodyPoses, EntrantInfo, OlyrBody } from '../core/types';
import { KinematicModel } from '../kinematics/fk';
import { applyBodyPose } from '../kinematics/convert';
import { frameAt, sampleQpos } from '../kinematics/interp';
import { type EntrantPhase, entrantAnchor, entrantLocalTime, entrantPhase, replaySpan } from './clock';

export class Entrant {
  readonly info: EntrantInfo;
  /** lane root: carries the lane transform; bodies are its direct children */
  readonly root: Group;
  readonly kin: KinematicModel;
  readonly poses: BodyPoses;
  /** one Object3D per body id (id 0 = world, unused ids stay empty and hidden) */
  readonly bodies: Object3D[];
  /** replay time of broadcast T = 0 (sync.t_gun ?? sync.t_start) */
  readonly anchor: number;
  /** interpolated qpos of the last update */
  readonly qpos: Float64Array;
  /** replay time of the last update */
  t = Number.NaN;
  /** body id of the robot's floating base (e.g. pelvis), or of the first listed body */
  readonly rootBodyId: number;
  /** qpos address of the root free joint, or -1 */
  private readonly rootQposAdr: number;
  private readonly tmp = new Vector3();

  constructor(info: EntrantInfo) {
    this.info = info;
    const { replay } = info;
    this.kin = new KinematicModel(replay.header.model);
    this.poses = this.kin.createPoses();
    this.qpos = new Float64Array(replay.nq);
    this.anchor = entrantAnchor(replay);
    this.root = new Group();
    this.root.name = `entrant:${info.lane}:${replay.header.agent.id}`;
    this.root.userData.entrant = this;
    const rootBody =
      this.kin.bodies.find((b) => b.role === 'robot' && b.parent === 0) ?? this.kin.bodies[0];
    this.rootBodyId = rootBody ? rootBody.id : 0;
    const free = rootBody?.joints.length === 1 && rootBody.joints[0].type === 'free' ? rootBody.joints[0] : undefined;
    this.rootQposAdr = free ? free.qposadr : -1;
    this.bodies = [];
    for (let id = 0; id < this.kin.nbody; id++) {
      const o = new Object3D();
      const b = this.kin.body(id);
      o.name = b ? b.name : id === 0 ? 'world' : `unlisted_${id}`;
      o.visible = id === 0 || b !== undefined;
      o.userData.bodyId = id;
      o.userData.role = b?.role;
      this.bodies.push(o);
      this.root.add(o);
    }
  }

  get replay() {
    return this.info.replay;
  }

  /** listed bodies (topological order) */
  get modelBodies(): readonly OlyrBody[] {
    return this.kin.bodies;
  }

  /** Broadcast-time span of this replay: start is <= 0 when there is pre-gun motion. */
  get span(): { start: number; end: number } {
    return replaySpan(this.info.replay, this.anchor);
  }

  localTime(T: number): number {
    return entrantLocalTime(this.info.replay, T, this.anchor);
  }

  phase(T: number): EntrantPhase {
    return entrantPhase(this.info.replay, T, this.anchor);
  }

  setLaneTransform(m: Matrix4): void {
    m.decompose(this.root.position, this.root.quaternion, this.root.scale);
    this.root.updateMatrixWorld(true);
  }

  /** Poses every body for broadcast time T. */
  update(T: number): void {
    const t = this.localTime(T);
    this.t = t;
    sampleQpos(this.info.replay, t, this.qpos);
    this.kin.compute(this.qpos, this.poses);
    for (const b of this.kin.bodies) applyBodyPose(this.bodies[b.id], this.poses, b.id);
  }

  /** Attaches a visual to a body; it inherits the body pose (geom offsets go on `obj`). */
  attach(bodyId: number, obj: Object3D): void {
    const body = this.bodies[bodyId];
    if (!body) throw new Error(`entrant ${this.root.name}: no body ${bodyId}`);
    body.add(obj);
  }

  /** World-space position (scene frame, lane transform applied) of a body's origin. */
  worldPos(bodyName: string, out: Vector3): Vector3 {
    const id = this.kin.bodyIndex(bodyName);
    if (id < 0) throw new Error(`entrant ${this.root.name}: no body named ${bodyName}`);
    return this.worldPosById(id, out);
  }

  worldPosById(id: number, out: Vector3): Vector3 {
    this.root.updateMatrixWorld();
    const p = this.poses.pos;
    return out.set(p[id * 3], p[id * 3 + 1], p[id * 3 + 2]).applyMatrix4(this.root.matrixWorld);
  }

  /**
   * World position of the robot root at broadcast time T read straight from the recorded
   * qpos (no FK, does not touch the current pose). Lets cameras look ahead/behind in time.
   */
  rootPosAt(T: number, out: Vector3): Vector3 {
    if (this.rootQposAdr < 0) return this.worldPosById(this.rootBodyId, out);
    const { frames, nq, nFrames } = this.info.replay;
    const f = frameAt(this.info.replay, this.localTime(T));
    const i0 = Math.min(Math.floor(f), nFrames - 1);
    const i1 = Math.min(i0 + 1, nFrames - 1);
    const u = f - i0;
    const a = i0 * nq + this.rootQposAdr;
    const b = i1 * nq + this.rootQposAdr;
    out.set(
      frames[a] + (frames[b] - frames[a]) * u,
      frames[a + 1] + (frames[b + 1] - frames[a + 1]) * u,
      frames[a + 2] + (frames[b + 2] - frames[a + 2]) * u,
    );
    this.root.updateMatrixWorld();
    return out.applyMatrix4(this.root.matrixWorld);
  }

  /** Lane-local position of a body (no lane transform). */
  localPos(id: number, out: Vector3 = this.tmp): Vector3 {
    const p = this.poses.pos;
    return out.set(p[id * 3], p[id * 3 + 1], p[id * 3 + 2]);
  }

  dispose(): void {
    this.root.traverse((o) => {
      const m = o as Object3D & { geometry?: { dispose(): void }; material?: { dispose(): void } | { dispose(): void }[] };
      if (o.userData.sharedGeometry !== true) m.geometry?.dispose();
      if (o.userData.sharedMaterial !== true) {
        if (Array.isArray(m.material)) m.material.forEach((x) => x.dispose());
        else m.material?.dispose();
      }
    });
    this.root.removeFromParent();
  }
}
