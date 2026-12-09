// The start official: G1 rig in blazer and cap on a stand, the hand prop for the event's
// signal, keyframed clip, signal FX, broadcast captions/cues on the bus, and a few camera
// framings of the start (close-up, at fire, wide over the shoulder) for the director.
import { type Camera, Group, Matrix4, type PerspectiveCamera, Quaternion, Vector3 } from 'three/webgpu';
import type { Bus } from '../core/bus';
import type { GeomFactory } from '../core/geoms';
import type { OlyrHeader, QualityTier } from '../core/types';
import type { RobotAssets } from '../robot/rig';
import type { ResolvedAnchor } from './anchor';
import { type Garment, type KitMaterials, buildKit, createKitMaterials, disposeKit, hideCoveredRobot } from './clothing';
import { type Cue, PREROLL, activeCaption, crossedCues, cuesFor } from './cues';
import { StartFx } from './fx';
import { StarterLights } from './lights';
import { CLIPS, type Clip, type Pose, evalClip } from './poses';
import { type FlagProp, type Prop, type Stand, createFlag, createHornUnit, createPistol, createStand } from './props';
import { OfficialRig } from './rig';
import type { StartSignal } from './signal';
import './events';

export interface StarterOptions {
  header: OlyrHeader;
  assets: RobotAssets | null;
  factory: GeomFactory;
  anchor: ResolvedAnchor;
  signal: StartSignal;
  tier: QualityTier;
  backend: 'webgpu' | 'webgl2';
  /** where the official looks during the start (world), e.g. the middle of the start line */
  target: Vector3;
  /** wind (m/s) for the smoke */
  wind: Vector3;
}

export type StarterShot = 'starter' | 'starter_fire' | 'starter_wide';
export const STARTER_SHOTS: readonly StarterShot[] = ['starter', 'starter_fire', 'starter_wide'];

/** Where the prop sits in the right hand (right_wrist_yaw_link frame). */
const SOCKET: Record<StartSignal, { pos: [number, number, number]; rot: [number, number, number] }> = {
  gun: { pos: [0.138, 0.03, 0.03], rot: [0, 0, 0] },
  horn: { pos: [0.138, 0.03, 0.012], rot: [0, 0, 0] },
  beep: { pos: [0.138, 0.03, 0.012], rot: [0, 0, 0] },
  flag: { pos: [0.13, 0.03, 0.0], rot: [0, Math.PI / 2 + 0.35, 0] },
};

export class Starter {
  readonly group = new Group();
  readonly rig: OfficialRig;
  readonly stand: Stand;
  readonly prop: Prop;
  readonly fx: StartFx;
  readonly lights: StarterLights;
  readonly signal: StartSignal;
  readonly anchor: ResolvedAnchor;
  readonly cues: readonly Cue[];
  readonly preroll: number;
  private readonly clip: Clip;
  private readonly kit: Garment[];
  private readonly mats: KitMaterials;
  private readonly pose: Pose = {};
  private readonly target: Vector3;
  private prevT = Number.NaN;
  private readonly tmp = new Vector3();
  private readonly tmp2 = new Vector3();
  private readonly q = new Quaternion();

  constructor(opts: StarterOptions) {
    const { header, assets, factory, anchor, signal } = opts;
    this.signal = signal;
    this.anchor = anchor;
    this.cues = cuesFor(signal);
    this.preroll = PREROLL[signal];
    this.clip = CLIPS[signal];
    this.target = opts.target.clone();
    this.group.name = `starter:${signal}`;
    this.group.position.set(anchor.pos[0], anchor.pos[1], anchor.groundZ);
    this.group.rotation.set(0, 0, anchor.yaw);

    this.stand = createStand(anchor.standHeight, signal === 'flag' ? 'JUDGE' : 'START');
    this.group.add(this.stand.group);
    this.lights = new StarterLights({ tier: opts.tier, deck: this.stand.height, gain: signal === 'gun' ? 1 : 0.8 });
    this.group.add(this.lights.group);

    this.rig = new OfficialRig(header, assets, factory);
    this.rig.plantFeet(evalClip(this.clip, -1e3, {}));
    this.rig.root.position.set(0.04, 0, this.stand.height);
    this.group.add(this.rig.root);

    this.mats = createKitMaterials();
    // fit the kit in the relaxed stance (arms down) so sleeves and shell measure true
    this.kit = buildKit(this.rig, assets, this.mats);
    for (const g of this.kit) this.rig.body(g.body).add(g.object);
    if (assets) hideCoveredRobot(this.rig);

    this.prop = signal === 'gun' ? createPistol() : signal === 'flag' ? createFlag() : createHornUnit();
    const sock = SOCKET[signal];
    this.prop.group.position.set(...sock.pos);
    this.prop.group.rotation.set(...sock.rot);
    const hand = this.rig.has('right_wrist_yaw_link') ? 'right_wrist_yaw_link' : 'torso_link';
    this.rig.body(hand).add(this.prop.group);

    const pulses = this.cues.filter((c) => c.key === 'count').map((c) => c.T);
    this.fx = new StartFx({ signal, wind: opts.wind, soft: opts.tier !== 'low', pulses });
    // the fx live in world space: record the signal origin from the pose at T = 0
    this.applyPose(0);
    this.group.updateMatrixWorld(true);
    this.fx.setOrigin(this.muzzleWorld(this.tmp), this.muzzleDir(this.tmp2));
    if (signal === 'gun') {
      // where the muzzle travels through the recoil, for smoke emitted after the flash
      const track: Vector3[] = [];
      for (let k = 0; k <= 40; k++) {
        this.applyPose(k * 0.01);
        this.group.updateMatrixWorld(true);
        track.push(this.muzzleWorld(new Vector3()));
      }
      this.fx.setTrack(track, 0.01);
    }
    this.applyPose(-this.preroll);
  }

  /** Adds the starter and its world-space FX to a scene. */
  addTo(scene: Group | import('three/webgpu').Scene): void {
    scene.add(this.group, this.fx.group);
  }

  private applyPose(T: number): void {
    evalClip(this.clip, T, this.pose);
    this.rig.setPose(this.pose);
    // sleeve creases deepen as each elbow folds (G1 elbow ~1.5 rad is a straight arm)
    for (const side of ['left', 'right'] as const) {
      const e = this.pose[`${side}_elbow`];
      if (e !== undefined && this.mats) this.mats.sleeve[side].bend.value = Math.min(1, Math.max(0, (1.35 - e) / 2.1));
    }
  }

  muzzleWorld(out: Vector3): Vector3 {
    this.prop.muzzle.updateWorldMatrix(true, false);
    return out.setFromMatrixPosition(this.prop.muzzle.matrixWorld);
  }

  /** Bore / prop axis in world space (pistol +x, horn and flag +z). */
  muzzleDir(out: Vector3): Vector3 {
    this.prop.muzzle.updateWorldMatrix(true, false);
    const m = this.prop.muzzle.matrixWorld;
    this.q.setFromRotationMatrix(new Matrix4().extractRotation(m));
    return out.set(this.signal === 'gun' ? 1 : 0, 0, this.signal === 'gun' ? 0 : 1).applyQuaternion(this.q).normalize();
  }

  /** Poses the official for broadcast time T (call before framing a shot on him). */
  updatePose(T: number): void {
    this.applyPose(T);
    this.group.updateMatrixWorld(true);
    if ((this.prop as FlagProp).time) (this.prop as FlagProp).time.value = T;
  }

  /** Signal FX (camera-facing particles), prop/stand glow, and cue events on the bus. */
  updateFx(T: number, camera: Camera, bus: Bus | null, keyDir?: Vector3): void {
    const live = { origin: this.muzzleWorld(this.tmp), dir: this.muzzleDir(this.tmp2) };
    this.fx.update(T, camera, live, keyDir);
    this.prop.glow.value = this.fx.strobe;
    this.stand.glow.value = 1 + 2.5 * this.fx.strobe;
    if (bus) {
      for (const c of crossedCues(this.cues, this.prevT, T)) {
        bus.emit('starter', { cue: c.key, T: c.T, signal: this.signal, count: c.count });
        if (c.text) bus.emit('caption', { key: c.key, text: c.text, T: c.T, hold: c.hold, source: 'starter' });
      }
    }
    this.prevT = T;
  }

  /** Caption on screen at T (for overlays that render from state rather than events). */
  caption(T: number): Cue | null {
    return activeCaption(this.cues, T);
  }

  /** World position of a named body of the official. */
  bodyWorld(name: string, out: Vector3): Vector3 {
    const b = this.rig.body(name);
    b.updateWorldMatrix(true, false);
    return out.setFromMatrixPosition(b.matrixWorld);
  }

  /**
   * Frames a starter shot on `camera` (pure function of T). `starter`: chest-up close-up
   * from the front-right; `starter_fire`: low on the prop hand looking up the barrel;
   * `starter_wide`: over the official's shoulder onto the start.
   */
  frame(shot: StarterShot, T: number, camera: PerspectiveCamera): void {
    const yaw = this.anchor.yaw;
    const fwd = new Vector3(Math.cos(yaw), Math.sin(yaw), 0);
    const left = new Vector3(-Math.sin(yaw), Math.cos(yaw), 0);
    const up = new Vector3(0, 0, 1);
    const chest = this.bodyWorld('torso_link', new Vector3()).addScaledVector(up, 0.24);
    const hand = this.muzzleWorld(new Vector3());
    let fov = 40;
    const pos = new Vector3();
    const look = new Vector3();
    const drift = 0.04 * Math.sin(0.35 * T);
    if (shot === 'starter') {
      // medium close-up from a little below his eye line: cap, raised hand and the lit
      // stands and roof lights behind, belt at the bottom of the frame
      look.copy(chest).lerp(hand, 0.36).addScaledVector(up, -0.02);
      pos.copy(chest).addScaledVector(fwd, 2.45).addScaledVector(left, -1.15 + drift).addScaledVector(up, -0.12);
      fov = 29;
    } else if (shot === 'starter_fire') {
      // three-quarter profile on the gun hand, head and muzzle in frame
      // locked on the muzzle's firing position so recoil and smoke move within the frame
      look.copy(this.fx.origin).lerp(chest, 0.58);
      pos.copy(look).addScaledVector(fwd, 1.55).addScaledVector(left, -1.0 + drift).addScaledVector(up, -0.38);
      fov = 30;
    } else {
      // over the shoulder: behind him and off to his side, the official whole on the right
      // third (cap to deck), the start line and the crouched field across the rest
      const base = this.group.position;
      const toT = this.target.clone().sub(base).setZ(0).normalize();
      const side = new Vector3(-toT.y, toT.x, 0);
      const deck = base.z + this.stand.height;
      pos.copy(base).addScaledVector(toT, -3.7).addScaledVector(side, 1.15 + drift).setZ(deck + 1.5);
      fov = 40;
      const tanV = Math.tan((fov * Math.PI) / 360);
      const tanH = tanV * (camera.aspect || 16 / 9);
      const aim = new Vector3(base.x, base.y, deck + 0.95);
      const aO = Math.atan2(aim.y - pos.y, aim.x - pos.x);
      const psi = aO + Math.atan(0.4 * tanH);
      const horiz = Math.hypot(aim.x - pos.x, aim.y - pos.y);
      const theta = Math.atan2(aim.z - pos.z, horiz) + Math.atan(0.02 * tanV);
      look.set(Math.cos(theta) * Math.cos(psi), Math.cos(theta) * Math.sin(psi), Math.sin(theta)).add(pos);
    }
    camera.position.copy(pos);
    camera.up.set(0, 0, 1);
    camera.lookAt(look);
    if (Math.abs(camera.fov - fov) > 1e-3) {
      camera.fov = fov;
      camera.updateProjectionMatrix();
    }
  }

  dispose(): void {
    this.fx.dispose();
    this.prop.dispose();
    disposeKit(this.kit);
    this.mats.dispose();
    this.stand.dispose();
    this.lights.dispose();
    this.rig.dispose();
    this.group.removeFromParent();
  }
}
