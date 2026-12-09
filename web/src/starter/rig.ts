// The start official's body: a G1 built by the same rig code and meshes as the entrants
// (robot/rig.ts buildRobot on a synthetic, robot-only Entrant), posed from joint angles
// with the same exact FK. The feet are planted on the stand's deck.
import { Box3, Matrix4, type Object3D } from 'three/webgpu';
import type { GeomFactory } from '../core/geoms';
import type { OlyrBody, OlyrHeader, Replay } from '../core/types';
import { Entrant } from '../entrants/entrant';
import { applyBodyPose } from '../kinematics/convert';
import { type RobotAssets, buildRobot } from '../robot/rig';
import type { Pose } from './poses';

export const OFFICIAL_TEAM = { id: 'official', name: 'Official', primary: '#c8102e', secondary: '#f4f1ea', logo: null };

/** Joint name used by the pose clips: body name without the `_link` suffix. */
export function jointName(body: Pick<OlyrBody, 'name'>): string {
  return body.name.replace(/_link$/, '');
}

function officialReplay(source: OlyrHeader): Replay {
  const bodies = source.model.bodies.filter((b) => b.role === 'robot');
  const header: OlyrHeader = {
    ...source,
    agent: { id: 'official', display_name: 'Starter', provider: 'official', policy_name: 'keyframes', source: 'baseline', preview: false },
    result: { valid: true, raw_score: 0, medal: 'NONE', normalized_score: null, fouls: [], metrics: {} },
    timing: { dt: 0.02, n_frames: 1, t0: 0 },
    sync: { t_start: 0 },
    marks: [],
    model: { nq: source.model.nq, bodies },
    static_geoms: [],
    cameras: [],
    physics: {},
  };
  const frames = new Float32Array(source.model.nq);
  return { header, frames, nq: source.model.nq, nFrames: 1, dt: 0.02, source: 'starter' };
}

export class OfficialRig {
  readonly entrant: Entrant;
  readonly qpos: Float64Array;
  /** joint name -> qpos address (hinges only) */
  readonly adr = new Map<string, number>();
  private readonly rootAdr: number;
  /** pelvis height that puts the soles on z = 0 of the rig root in the stance pose */
  pelvisZ = 0.793;

  constructor(source: OlyrHeader, assets: RobotAssets | null, factory: GeomFactory) {
    const replay = officialReplay(source);
    this.entrant = new Entrant({ replay, team: { ...OFFICIAL_TEAM }, displayName: 'Starter', lane: -1, bib: 0 });
    this.entrant.root.name = 'starter:official';
    this.qpos = new Float64Array(replay.nq);
    let rootAdr = -1;
    for (const b of this.entrant.modelBodies) {
      for (const j of b.joints) {
        if (j.type === 'free') rootAdr = j.qposadr;
        else if (j.type === 'hinge') this.adr.set(jointName(b), j.qposadr);
      }
    }
    this.rootAdr = rootAdr;
    if (rootAdr >= 0) this.qpos[rootAdr + 3] = 1;
    buildRobot(this.entrant, assets, factory);
    this.entrant.root.traverse((o) => {
      o.castShadow = !o.userData.smallPart;
      o.receiveShadow = true;
    });
  }

  get root(): Object3D {
    return this.entrant.root;
  }

  bodyId(name: string): number {
    return this.entrant.kin.bodyIndex(name);
  }

  body(name: string): Object3D {
    const id = this.bodyId(name);
    if (id < 0) throw new Error(`starter rig: no body ${name}`);
    return this.entrant.bodies[id];
  }

  has(name: string): boolean {
    return this.bodyId(name) >= 0;
  }

  /** Writes joint angles (missing joints keep their value), runs FK and poses the bodies. */
  setPose(pose: Pose): void {
    for (const [k, v] of Object.entries(pose)) {
      const a = this.adr.get(k);
      if (a !== undefined) this.qpos[a] = v;
    }
    if (this.rootAdr >= 0) {
      this.qpos[this.rootAdr] = 0;
      this.qpos[this.rootAdr + 1] = 0;
      this.qpos[this.rootAdr + 2] = this.pelvisZ;
    }
    const e = this.entrant;
    e.kin.compute(this.qpos, e.poses);
    for (const b of e.kin.bodies) applyBodyPose(e.bodies[b.id], e.poses, b.id);
  }

  /** Lifts the pelvis so the lowest point of the feet rests on the root's z = 0. */
  plantFeet(pose: Pose): void {
    this.pelvisZ = 0.793;
    this.setPose(pose);
    const root = this.entrant.root;
    const saved = root.matrix.clone();
    root.matrix.identity();
    root.matrixWorld.identity();
    const box = new Box3();
    for (const name of ['left_ankle_roll_link', 'right_ankle_roll_link']) {
      if (!this.has(name)) continue;
      const foot = this.body(name);
      foot.updateMatrixWorld(true);
      foot.traverse((o) => {
        if ((o as { isMesh?: boolean }).isMesh) box.expandByObject(o, true);
      });
    }
    root.matrix.copy(saved);
    root.updateMatrixWorld(true);
    if (!box.isEmpty()) this.pelvisZ -= box.min.z;
    this.setPose(pose);
  }

  /** Transform of body `name` expressed in the frame of body `frame` (current pose). */
  relative(frame: string, name: string): Matrix4 {
    const f = this.body(frame);
    const b = this.body(name);
    return new Matrix4().copy(f.matrix).invert().multiply(b.matrix);
  }

  dispose(): void {
    this.entrant.dispose();
  }
}
