// Triathlon EventScene: the Olympic night final on a city course. Every entrant races its own
// copy of the recorded corridor, side by side along y: a glass swim tank (shared water module:
// ripples, splashes, caustics, underwater look), the T1 carpet and arch, the race road, the T2
// carpet and arch, the run track and one finish gantry spanning every lane. The recordings
// teleport the robot between legs (physics.discontinuities): poses never interpolate across a
// teleport, and the directed broadcast cuts on it.
import { Color, Fog, Matrix4, type Mesh, type Object3D, type PerspectiveCamera, Vector3 } from 'three/webgpu';
import type { EventScene, FieldBounds, KeyMoment, OlyrBody, ShotPlan, StageContext, StarterAnchor } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { BikeDrive, BikeKit } from '../../equipment/bike';
import { MAX_GLOW } from '../../stage/kit/atmosphere';
import { stageRuntime } from '../../stage/plugin';
import type { Stage } from '../../stage/renderer';
import type { PostLook } from '../../postfx/pipeline';
import { postState, setDof, setExposureBias, setFocus as setPostFocus } from '../../postfx';
import type { Water, WaterHost } from '../../water';
import { GenericEventScene } from '../generic';
import { TriCameras, kindForRig } from './cameras';
import { CourseSurfaces } from './course';
import { type Course, type Field, TRI_MAX_LANES, courseFromHeader, fieldOf, inTank, laneY } from './layout';
import { LegTimeline, RootTrack } from './legs';
import { type TriProgram, buildTriProgram, shotAt } from './program';
import { Structures } from './structures';
import { Tanks } from './tank';
import { KEY_DIR, LAMP_COLOR, MOON_DIR, TriVenue } from './venue';

/** Night look of the course (stage post pipeline). */
const LOOK: Partial<PostLook> = {
  exposure: 1.0,
  bloomStrength: 0.6,
  bloomThreshold: 1.15,
  bloomRadius: 0.5,
  flare: 0.22,
  streaks: 0.5,
  vignette: 0.48,
  grain: 0.035,
  grade: 'night',
  godrays: 0.0,
  ssrIntensity: 1.0,
};
const HAZE = { color: new Color('#070b14'), density: 0.0042, falloff: 12, baseZ: 0, glow: 0.022 };
/** Shots close enough to the subject for a shallow depth of field (range in m). */
const DOF: Partial<Record<string, { aperture: number; range: number }>> = {
  bike_moto: { aperture: 2.6, range: 3 },
  run_low: { aperture: 2.2, range: 3 },
  run_chase: { aperture: 2.0, range: 3.5 },
  swim_rail: { aperture: 1.6, range: 4 },
  crash: { aperture: 2.2, range: 3 },
  t1: { aperture: 1.8, range: 4 },
  t2: { aperture: 1.8, range: 4 },
  finish: { aperture: 1.0, range: 9 },
  photo: { aperture: 2.6, range: 3 },
  bike_wide: { aperture: 1.0, range: 8 },
  run_wide: { aperture: 1.0, range: 8 },
};

/** Exposure of each shot kind relative to the venue exposure (a broadcast camera's iris). */
const IRIS: Partial<Record<string, number>> = {
  finish: 0.84,
  photo: 0.9,
  overview: 0.82,
  results: 0.82,
  horn: 0.9,
  bike_top: 0.9,
  swim_top: 0.9,
};

/** Lens vignette of the long-lens shots (the rest keep the venue look). */
const VIGNETTE: Partial<Record<string, number>> = { finish: 0.8, photo: 0.62 };

interface Saved {
  keyDir: Vector3;
  sun: { color: Color; intensity: number };
  hemi: { color: Color; ground: Color; intensity: number };
  background: StageContext['scene']['background'];
  envIntensity: number;
  fog: StageContext['scene']['fog'];
  look: PostLook | null;
}

export class TriathlonScene extends GenericEventScene implements WaterHost {
  /** The plugin's camera-height underwater switch stays off: lateUpdate switches it per tank. */
  readonly water: Water | null = null;
  readonly ownRigs: readonly string[] = ['auto'];
  readonly kit = new BikeKit();
  course: Course = courseFromHeader(null);
  field: Field = fieldOf(this.course, 1);
  program: TriProgram | null = null;
  timelines: LegTimeline[] = [];
  tracks: RootTrack[] = [];
  cams: TriCameras | null = null;
  private stage: Stage | null = null;
  private clock: StageContext['clock'] | null = null;
  private tanks: Tanks | null = null;
  private surfaces: CourseSurfaces | null = null;
  private structures: Structures | null = null;
  private venue: TriVenue | null = null;
  private drives: BikeDrive[] = [];
  private saved: Saved | null = null;
  private hidden: Object3D[] = [];
  private offs: (() => void)[] = [];
  private replayWin: [number, number] | null = null;
  private lastFinish = Number.POSITIVE_INFINITY;
  private readonly focus = new Vector3();
  private focusR = 14;
  /** shot kind the scene placed the camera for this frame (null: another rig has the camera) */
  private kind: string | null = null;
  private dofOn = false;
  private exposureBase: number | null = null;
  private vignette = LOOK.vignette!;
  private readonly dofTarget = new Vector3();

  constructor(id = 'triathlon') {
    super(id);
    this.maxLanes = TRI_MAX_LANES;
    this.environment = 'outdoor';
  }

  override laneTransform(index: number, count: number): Matrix4 {
    return new Matrix4().makeTranslation(0, laneY(index, count), 0);
  }

  equipmentFactory(body: OlyrBody): Object3D | null {
    return this.kit.part(body);
  }

  override async build(ctx: StageContext, entrants: Entrant[]): Promise<void> {
    this.entrants = entrants;
    const stage = ctx as Stage;
    this.stage = stage;
    const n = Math.max(1, entrants.length);
    const header = entrants[0]?.replay.header;
    const c = courseFromHeader(header);
    this.course = c;
    this.field = fieldOf(c, n);
    const ys = this.field.ys;
    entrants.forEach((e, i) => e.setLaneTransform(this.laneTransform(i, n)));

    // leg timelines and teleport-safe root tracks
    this.timelines = entrants.map((e) => new LegTimeline({ header: e.replay.header, nFrames: e.replay.nFrames, dt: e.replay.dt }));
    this.tracks = entrants.map((e, i) => new RootTrack(this.timelines[i], e.replay.frames, e.replay.nq, rootQposAdr(e), ys[i]));
    this.clock = ctx.clock;
    this.buildProgram(-Math.max(0, ctx.clock.preroll));
    const fins = this.timelines.map((t) => t.finishT).filter((t): t is number => t !== null);
    this.lastFinish = fins.length ? Math.max(...fins) : Number.POSITIVE_INFINITY;
    this.cams = new TriCameras({ course: c, field: this.field, tracks: this.tracks, timelines: this.timelines });

    // fallback look without the stage pipeline (the stage replaces it in adoptEnvironment)
    this.saveLighting(stage);
    if (!ctx.scene.fogNode) ctx.scene.fog = new Fog(0x0c1322, 40, 320);
    this.light(stage);

    // the course
    const tanks = new Tanks({ course: c, ys, colors: entrants.map((e) => e.info.team.primary), tier: ctx.tier });
    tanks.build(ctx, entrants, this.timelines);
    tanks.water?.attachFog();
    // the water's planar reflectors must not render into environment captures (cube faces
    // resize their targets mid-frame): the water joins the scene after them (first update)
    if (tanks.water) tanks.water.group.visible = false;
    this.tanks = tanks;
    const surfaces = new CourseSurfaces(c, ys, ctx.tier);
    surfaces.build();
    this.surfaces = surfaces;
    const structures = new Structures({ course: c, ys });
    structures.build();
    this.structures = structures;
    const venue = new TriVenue({ course: c, field: this.field, tier: ctx.tier, entrants });
    venue.build();
    this.venue = venue;
    this.dressing.add(tanks.group, surfaces.group, structures.group, venue.group);
    ctx.scene.add(this.dressing);

    // bikes: team livery and drivetrain
    this.drives = entrants.map((e) => {
      this.kit.applyLivery(e.root, e.info.team);
      return new BikeDrive(e, this.kit);
    });

    // the director's slow-motion replays take the camera; the directed program resumes after
    this.offs.push(
      ctx.bus.on('replay', (p) => (this.replayWin = [p.from, p.to])),
      ctx.bus.on('live', () => (this.replayWin = null)),
    );
  }

  /** The directed program over the clock's span (the pre-start opens on the course overview). */
  private buildProgram(start: number): void {
    const tmp = { x: 0, y: 0, z: 0 };
    this.program = buildTriProgram({ timelines: this.timelines, progress: (i, T) => this.tracks[i].at(T, tmp).x, tail: 2.5, start });
  }

  private saveLighting(stage: Stage): void {
    const rt = stageRuntime();
    this.saved = {
      keyDir: stage.keyDir.clone(),
      sun: { color: stage.sun.color.clone(), intensity: stage.sun.intensity },
      hemi: { color: stage.hemi.color.clone(), ground: stage.hemi.groundColor.clone(), intensity: stage.hemi.intensity },
      background: stage.scene.background,
      envIntensity: stage.scene.environmentIntensity,
      fog: stage.scene.fog,
      look: rt ? { ...rt.post.look } : null,
    };
  }

  /** Floodlit night: a cool key from the main-stand towers (behind the athletes), low navy sky fill. */
  private light(stage: Stage): void {
    stage.keyDir.copy(KEY_DIR);
    stage.sun.color.copy(LAMP_COLOR);
    stage.sun.intensity = 1.85;
    stage.hemi.color.set('#2a3a62');
    stage.hemi.groundColor.set('#141018');
    stage.hemi.intensity = 0.26;
    stage.scene.background = new Color('#050a16');
    stage.scene.environmentIntensity = 0.65;
  }

  /** After every plugin's onScene: replace the stage's dusk park with this course's venue. */
  adoptEnvironment(scene: StageContext['scene']): void {
    const stage = this.stage;
    if (!stage) return;
    // the starter (onScene) has set the pre-start pre-roll by now
    if (this.clock) this.buildProgram(-Math.max(0, this.clock.preroll));
    this.hidden = [];
    scene.traverse((o) => {
      if (o.name.startsWith('venue:') && o !== this.dressing) this.hidden.push(o);
    });
    for (const o of this.hidden) o.visible = false;
    this.light(stage);
    const rt = stageRuntime();
    if (!rt) return;
    rt.atmosphere.set(HAZE);
    this.exposureBase ??= postState.exposureBias;
    const glow = [...(this.structures?.glow ?? []), ...(this.venue?.glow ?? [])];
    rt.atmosphere.setGlowSources(glow.slice(0, MAX_GLOW));
    rt.post.setLook(LOOK);
    rt.post.sunDir = MOON_DIR.clone();
    if (this.venue) {
      try {
        rt.env.capture(scene, this.venue.envProbe, this.entrants.map((e) => e.root), stage.tier === 'ultra' ? 512 : 256);
      } catch (err) {
        console.warn('[triathlon] environment capture failed', err);
      }
    }
    stage.scene.environmentIntensity = 0.65;
  }

  override update(T: number, dt: number): void {
    const wg = this.tanks?.water?.group;
    if (wg && !wg.visible) wg.visible = true;
    // a pose sampled inside the control step of a teleport snaps to its own side of it
    this.entrants.forEach((e, i) => {
      const tl = this.timelines[i];
      if (!tl) return;
      const t = e.localTime(T);
      const s = tl.snapLocal(t);
      if (s !== t) e.update(T + (s - t));
    });
    for (const d of this.drives) d.update();
    this.tanks?.update(T, dt);
    if (this.structures) {
      this.structures.update(T, this.lastFinish);
      this.timelines.forEach((tl, i) => this.structures!.setTape(i, tl.finishT !== null && T >= tl.finishT ? T - tl.finishT : null));
    }
  }

  /** Entrant index for a `<rig>:<lane>` suffix (lane numbers are 1-based). */
  private entrantForLane(lane: string | undefined): number | undefined {
    if (!lane) return undefined;
    const k = Number(lane);
    const i = this.entrants.findIndex((e) => e.info.lane + 1 === k);
    return i >= 0 ? i : undefined;
  }

  cameraRig(rig: string, T: number, _dt: number, camera: PerspectiveCamera): boolean {
    const cams = this.cams;
    const prog = this.program;
    if (!cams || !prog || !this.entrants.length) return false;
    const [base, lane] = rig.split(':');
    if (base === 'auto') {
      const w = this.replayWin;
      if (w && T >= w[0] - 0.1 && T <= w[1] + 0.1) return false;
      if (w) this.replayWin = null;
      const shot = shotAt(prog.shots, T) ?? prog.shots[prog.shots.length - 1];
      if (!shot) return false;
      const p = cams.place(shot.kind, shot.subject, T, shot, camera);
      this.setFocus(p.target, shot.kind, cams.aim);
      return true;
    }
    const subject = this.entrantForLane(lane) ?? (base === 'photo_finish' ? this.nextFinisher(T) : undefined) ?? shotAt(prog.shots, T)?.subject ?? 0;
    const tl = this.timelines[subject];
    if (!tl) return false;
    let kind = kindForRig(base, tl.leg(T), T);
    if (!kind) return false;
    if ((base === 'follow' || base === 'rail') && tl.outT !== null && T > tl.outT - 1.5) kind = 'crash';
    const p = cams.place(kind, subject, T, null, camera);
    this.setFocus(p.target, kind, cams.aim);
    return true;
  }

  /**
   * Subject of the photo-finish camera: held on an entrant from 0.6 s before to 0.4 s after
   * their finish; between finishes the next one to cross (within 4 s), else the latest.
   */
  private nextFinisher(T: number): number | undefined {
    let held: number | undefined;
    let next: number | undefined;
    let last: number | undefined;
    let tn = Infinity;
    let tl0 = -Infinity;
    this.timelines.forEach((tl, i) => {
      const f = tl.finishT;
      if (f === null) return;
      if (held === undefined && T >= f - 0.6 && T <= f + 0.4) held = i;
      if (f > T && f - T < 4 && f < tn) {
        tn = f;
        next = i;
      }
      if (f <= T && T - f < 4 && f > tl0) {
        tl0 = f;
        last = i;
      }
    });
    return held ?? next ?? last;
  }

  private setFocus(target: Vector3, kind: string, subject: { x: number; y: number; z: number }): void {
    this.kind = kind;
    // the lens focuses on the athlete (the aim point may lead them); the photo finish on the line
    if (kind === 'photo') this.dofTarget.copy(target);
    else this.dofTarget.set(subject.x, subject.y, subject.z);
    this.focus.copy(target);
    this.focusR = kind === 'horn' || kind === 'results' || kind === 'overview' ? 34 : kind === 'bike_wide' || kind === 'run_wide' || kind === 'bike_top' || kind === 'swim_top' ? 18 : 12;
  }

  /** The director's prop fading is not used: the course has no small props in front of the lens. */
  fadeOccluders(_objs: Mesh[], _amount: number): void {}

  lateUpdate(T: number, _dt: number, camera: PerspectiveCamera): void {
    const stage = this.stage;
    const w = this.tanks?.water;
    if (stage && w) {
      camera.updateMatrixWorld();
      const p = camera.position;
      const under = inTank(this.course, this.field.ys, p.x, p.y, p.z) && p.z < this.course.waterZ - 0.005;
      w.surface.under.value = under ? 1 : 0;
      w.underwater.setUnder(stage.scene, under, [stage.sun, stage.hemi]);
      w.surface.sunDir.value.copy(KEY_DIR);
    }
    this.venue?.update(T, camera);
    if (stage && this.focus.lengthSq() > 0) stage.setFocus(this.focus, this.focusR);
    // the haze thins toward the finish so the run and the gantry sit on a dark backdrop
    const rt = stageRuntime();
    if (rt) {
      const k = smooth(36, 50, camera.position.x);
      rt.atmosphere.set({ density: HAZE.density * (1 - 0.6 * k), glow: HAZE.glow * (1 - 0.6 * k) });
    }
    // shallow depth of field on close shots of this scene's own program
    const d = this.kind ? DOF[this.kind] : undefined;
    if (d) {
      setPostFocus(this.dofTarget);
      setDof(true, d);
      this.dofOn = true;
    } else if (this.dofOn) {
      setDof(false);
      setPostFocus(null);
      this.dofOn = false;
    }
    // per-shot iris: the long-lens finish and the aerials sit darker than the trackside shots
    if (this.exposureBase !== null) setExposureBias(this.exposureBase * (this.kind ? (IRIS[this.kind] ?? 1) : 1));
    const vig = (this.kind ? VIGNETTE[this.kind] : undefined) ?? LOOK.vignette!;
    if (rt && vig !== this.vignette) {
      rt.post.setLook({ vignette: vig });
      this.vignette = vig;
    }
    this.kind = null;
  }

  override shots(): ShotPlan {
    const keyMoments: KeyMoment[] = [{ T: 0, kind: 'gun' }];
    this.entrants.forEach((e, i) => {
      const tl = this.timelines[i];
      tl?.disc.forEach((d, k) => keyMoments.push({ T: d, kind: k === 0 ? 't1' : 't2', entrant: i }));
      for (const m of e.replay.header.marks) {
        if (m.kind === 'gun') continue;
        keyMoments.push({ T: m.t - e.anchor, kind: m.kind, entrant: i, pos: m.pos });
      }
      if (tl?.outT !== null && tl?.outT !== undefined) keyMoments.push({ T: tl.outT, kind: 'foul', entrant: i });
    });
    keyMoments.sort((a, b) => a.T - b.T);
    return { keyMoments, preferred: ['wide', 'underwater', 'follow', 'overhead', 'rail', 'photo_finish'], trackLength: [this.course.swimStartX, this.course.finishX] };
  }

  starterAnchor(): StarterAnchor {
    const F = this.field;
    const x = this.course.swimStartX + 1.0;
    const y = F.yMin - 0.75;
    const ty = (F.yMin + F.yMax) / 2;
    return { pos: [x, y, 1.2], yaw: Math.atan2(ty - y, 4.5 - x), signal: 'horn' };
  }

  fieldBounds(): FieldBounds {
    const F = this.field;
    return { min: [F.xMin - 1, F.yMin - 1, 0], max: [F.xMax + 1, F.yMax + 1, 3.6] };
  }

  override dispose(): void {
    if (this.exposureBase !== null) setExposureBias(this.exposureBase);
    this.exposureBase = null;
    if (this.vignette !== LOOK.vignette) {
      stageRuntime()?.post.setLook({ vignette: LOOK.vignette });
      this.vignette = LOOK.vignette!;
    }
    if (this.dofOn) {
      setDof(false);
      setPostFocus(null);
      this.dofOn = false;
    }
    for (const off of this.offs) off();
    this.offs = [];
    const stage = this.stage;
    for (const o of this.hidden) o.visible = true;
    this.hidden = [];
    this.tanks?.dispose();
    this.surfaces?.dispose();
    this.structures?.dispose();
    this.venue?.dispose();
    this.tanks = null;
    this.surfaces = null;
    this.structures = null;
    this.venue = null;
    this.drives = [];
    this.kit.dispose();
    if (stage && this.saved) {
      const s = this.saved;
      stage.keyDir.copy(s.keyDir);
      stage.sun.color.copy(s.sun.color);
      stage.sun.intensity = s.sun.intensity;
      stage.hemi.color.copy(s.hemi.color);
      stage.hemi.groundColor.copy(s.hemi.ground);
      stage.hemi.intensity = s.hemi.intensity;
      stage.scene.background = s.background;
      stage.scene.environmentIntensity = s.envIntensity;
      stage.scene.fog = s.fog;
      const rt = stageRuntime();
      if (rt && s.look) rt.post.setLook(s.look);
    }
    this.saved = null;
    this.stage = null;
    this.dressing.removeFromParent();
    this.dressing.clear();
  }
}

function smooth(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/** qpos address of the robot root's free joint (pelvis), else 0. */
function rootQposAdr(e: Entrant): number {
  const root = e.modelBodies.find((b) => b.role === 'robot' && b.parent === 0) ?? e.modelBodies[0];
  const j = root?.joints.length === 1 ? root.joints[0] : undefined;
  return j && j.type === 'free' ? j.qposadr : 0;
}

export default function createTriathlonScene(id: string): EventScene {
  return new TriathlonScene(id);
}
