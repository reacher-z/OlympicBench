// Broadcast director: camera rigs, auto-direction with cut rules, slow-motion replays and
// impact shake. Everything on screen at broadcast time T is a pure function of T (and the
// rig request), so scripted frames are reproducible; only the replay sequence itself is a
// playback behaviour (it seeks the clock back and plays at 0.25x, then returns to live).
//
// Rigs (URL `cam=`): auto (default), replay, wide, rail, low_start, overhead, follow, orbit,
// underwater, photo_finish, implement, free. `<rig>:<lane>` picks the subject by displayed
// lane number (e.g. `follow:3`).
import { MathUtils, type Mesh, PerspectiveCamera, Quaternion, Vector3 } from 'three/webgpu';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { TIMING, resultsTimeFor } from '../broadcast/data';
import { callouts as calloutList, disciplineOf, entrantFacts } from '../broadcast/model';
import type { Bus } from '../core/bus';
import type { CameraRigId, EventScene, OlyrMark } from '../core/types';
import type { Entrant } from '../entrants/entrant';
import type { Stage } from '../stage/renderer';
import { Analysis } from './analysis';
import { CinemaBridge, type CinemaState, type DofRequest, letterboxed } from './cinema';
import { Ghoster, PropFader } from './fade';
import { OrbitPointer } from './input';
import { MarkBoard } from './markers';
import { Scenery } from './scenery';
import {
  type CalloutCue,
  type CoverOptions,
  type Program,
  type ReplaySeq,
  REPLAY_SPEED,
  type Shot,
  TAIL,
  airAt,
  buildProgram,
  shotAt,
} from './program';
import { type CamPose, Rigs, isRigId, makePose } from './rigs';
import { type Impact, type Shake, impactsFor, shakeAt } from './shake';

/** A director mode: a camera rig, or one of the directed modes. */
export type DirectorRig = CameraRigId | 'auto' | 'replay';

export const IMPLEMENTED_RIGS: readonly DirectorRig[] = [
  'auto',
  'replay',
  'wide',
  'rail',
  'low_start',
  'overhead',
  'follow',
  'orbit',
  'underwater',
  'photo_finish',
  'implement',
  'free',
];

export const DEFAULT_RIG: DirectorRig = 'auto';

/** Parses `rig` or `rig:<lane>` (lane is the 1-based displayed lane number). */
export function parseRig(rig: string | undefined): { rig: DirectorRig; lane?: number } {
  const [name, lane] = String(rig ?? '').split(':');
  const r = (IMPLEMENTED_RIGS as readonly string[]).includes(name) ? (name as DirectorRig) : DEFAULT_RIG;
  const n = lane !== undefined && lane !== '' ? Number(lane) : NaN;
  return Number.isInteger(n) && n >= 1 ? { rig: r, lane: n } : { rig: r };
}

export function normalizeRig(rig: string | undefined): DirectorRig {
  return parseRig(rig).rig;
}

interface ActiveReplay {
  seq: ReplaySeq;
  index: number;
  /** live time to return to */
  resume: number;
  /** clock speed before the replay */
  prevSpeed: number;
  /** 'armed': the clock was sent back this frame; 'playing': replay frames on screen */
  phase: 'armed' | 'playing';
}

/** Optional EventScene hooks the director consults (structural, so core/types stays untouched). */
interface DirectorSceneHooks {
  /**
   * Event-specific camera: called with the rig about to render; returning true means the scene
   * placed `camera` for broadcast time T and the director skips its own rig this frame.
   */
  cameraRig?(rig: string, T: number, dt: number, camera: PerspectiveCamera): boolean;
  /** Fades the props in front of the subject (amount 0..1); the director's own fade is skipped. */
  fadeOccluders?(objs: Mesh[], amount: number): void;
  /** The scene draws its own result labels at the marks: the comparison keeps its rings only. */
  providesMarkLabels?: boolean;
  /**
   * Shows or hides the scene's own in-world result labels. The director hides them while its
   * mark comparison (with its own labels) is on air, and shows them again after.
   */
  setMarkLabelsVisible?(visible: boolean): void;
}

/** Shots that are backdrops for a board, not coverage of the action. */
const BACKDROP_VARIANTS = new Set(['results', 'compare', 'lineup']);
/** Motion-blur strength on tracking shots (the subject moves with the camera). */
const TRACKING_BLUR = 0.4;

/** Body points tested for a clear sight line to a subject. */
const SIGHT_BODIES = ['pelvis', 'torso_link', 'left_knee_link', 'right_knee_link', 'left_ankle_roll_link', 'right_ankle_roll_link'];

export class Director {
  /** selected mode (what the camera menu shows) */
  rig: DirectorRig = DEFAULT_RIG;
  /** requested rig string, verbatim (kept in the share link) */
  requested: string = DEFAULT_RIG;
  /** camera rig on screen right now */
  active: CameraRigId = 'wide';
  /** current auto/replay shot, if any */
  shot: Shot | null = null;
  /** entrant the picture is about this frame (-1: the field, a wide, or the free camera) */
  subject = -1;
  /**
   * Lower third the live edit has on air this frame ({T, index} of the call-out), null for
   * none; undefined when the edit does not schedule call-outs (manual cameras, scene-directed
   * events), so the graphics time them and match them to `subject` themselves.
   */
  callout: { T: number; index: number } | null | undefined = undefined;
  /** world point the camera is about (sun shadows follow it) */
  readonly focus = new Vector3();
  spread = 0;
  /** what post-processing should do this frame (letterbox/DOF), for pipelines that pull */
  readonly cinema: CinemaState = { replay: false, letterbox: false, dof: null };
  analysis: Analysis | null = null;
  program: Program | null = null;
  rigs: Rigs | null = null;

  private entrants: Entrant[] = [];
  private scene: EventScene | null = null;
  private impacts: Impact[] = [];
  private board: MarkBoard | null = null;
  private controls: OrbitControls | null = null;
  private readonly pointer: OrbitPointer | null;
  private readonly bridge: CinemaBridge;
  private app: unknown = null;
  private subjectLane: number | undefined;
  private replay: ActiveReplay | null = null;
  /** replays shown during the current pass (cleared when the viewer rewinds before them) */
  private readonly shown = new Set<number>();
  /** replays whose key moment was seen live this pass (armed by bus events) */
  private readonly armed = new Set<number>();
  private manualSpeed: number | null = null;
  private lastT = Number.NaN;
  private lastShotKey = '';
  private readonly pose: CamPose = makePose();
  private readonly shake: Shake = { yaw: 0, pitch: 0, roll: 0 };
  private readonly tmp = new Vector3();
  private readonly offs: (() => void)[] = [];
  private baseDuration = 0;
  private scenery: Scenery | null = null;
  private readonly fader = new PropFader();
  private readonly ghoster: Ghoster;
  private readonly occluders: Mesh[] = [];
  private readonly sight: Vector3[] = Array.from({ length: 56 }, () => new Vector3());
  private readonly tmpDir = new Vector3();
  private readonly dofTarget = new Vector3();
  /** live shots after the venue check (a shot whose frame is blocked is replaced) */
  private readonly guarded = new Map<Shot, Shot>();
  /** rigs the scene's own camera hook has declined (the director's rig renders them) */
  private readonly declined = new Set<string>();
  private readonly guardPose: CamPose = makePose();
  /** last verdict on a scene-placed camera (sceneShotOk) */
  private readonly sceneCheck = { T: Number.NaN, pos: new Vector3(Number.NaN, 0, 0), quat: new Quaternion(), ok: true, logged: Number.NaN };
  private readonly guardCam = new PerspectiveCamera(40, 16 / 9, 0.05, 2000);
  private readonly prevCamPos = new Vector3(Number.NaN, 0, 0);
  private readonly prevCamQuat = new Quaternion();
  /** frames left with motion blur held off after a cut or a seek */
  private blurHold = 0;
  /** the mark comparison / bar line-up (with its mark tags) is on air */
  comparing = false;
  /** performance.now() of the last motion-blur decision */
  private blurAt = 0;
  /** screen rects of the broadcast graphics, for the mark tags (set by the overlay owner) */
  blockers: () => readonly { x0: number; y0: number; x1: number; y1: number }[] = () => [];

  constructor(
    private readonly stage: Stage,
    private readonly bus: Bus,
  ) {
    this.pointer = stage.canvas ? new OrbitPointer(stage.canvas, { az: 0, el: 0, zoom: 1 }) : null;
    this.bridge = new CinemaBridge(() => [this.stage, this.app], stage.container ?? null);
    this.ghoster = new Ghoster(() => this.entrants.map((e) => ({ root: e.root, color: e.info.team.primary })));
    this.offs.push(
      bus.on('finish', (p) => this.armFor(p.entrant, 'finish', p.T)),
      bus.on('mark', (p) => this.armFor(p.entrant, p.mark.kind, this.markT(p.entrant, p.mark))),
    );
  }

  /** Gives the director the app (for postfx lookup among plugins). Called by director/plugin.ts. */
  attach(app: unknown): void {
    this.app = app;
  }

  setEntrants(entrants: Entrant[], scene: EventScene | null): void {
    this.abortReplay(false);
    this.fader.set([]);
    this.ghoster.set([]);
    this.board?.dispose();
    this.board = null;
    this.scenery = null;
    this.entrants = entrants;
    this.scene = scene;
    this.shown.clear();
    this.armed.clear();
    this.guarded.clear();
    this.declined.clear();
    this.comparing = false;
    this.lastT = Number.NaN;
    this.lastShotKey = '';
    if (!entrants.length) {
      this.analysis = null;
      this.program = null;
      this.rigs = null;
      this.impacts = [];
      return;
    }
    const an = new Analysis({ eventId: scene?.id ?? entrants[0].replay.header.event.id, entrants, scene });
    this.analysis = an;
    this.rigs = new Rigs(an);
    try {
      this.rigs.resultsT = resultsTimeFor(entrants);
    } catch {
      this.rigs.resultsT = Infinity;
    }
    if (this.pointer) {
      // share the pointer's orbit state with the new rig set
      Object.assign(this.rigs.orbitInput, { az: 0, el: 0, zoom: 1 });
      this.pointer.input = this.rigs.orbitInput;
    }
    this.program = buildProgram(an, TAIL, this.coverFor(an, entrants));
    // the broadcast runs TIMING.postroll past the last motion (broadcast/plugin.ts)
    const onAir = Math.max(...entrants.map((e) => e.span.end)) + TIMING.postroll;
    this.rigs.resultsT = holdForCompare(this.program, this.rigs.resultsT, onAir);
    this.impacts = impactsFor(an);
    const unit = entrants[0]?.replay.header.event.unit ?? 'm';
    this.board = new MarkBoard(
      an,
      entrants.map((e) => e.info.team.primary),
      entrants.map((e) => e.info.displayName),
      unit,
      !!(scene as (EventScene & DirectorSceneHooks) | null)?.providesMarkLabels,
    );
    this.board.attach(this.stage.scene, this.stage.container ?? null);
    this.scenery = this.buildScenery(an);
    this.rigs.scenery = this.scenery;
    // closing shot after the last recorded frame (results, mark comparison)
    const clock = this.stage.clock;
    this.baseDuration = clock.duration;
    if (clock.duration < this.program.end) clock.setSpan(clock.start, this.program.end);
    this.syncPointer();
  }

  /**
   * Calls `render` once with every material swap the director can make in this scene in
   * place (all props faded, all entrants ghosted), then undoes them, so the faded and ghost
   * pipelines compile with the scene instead of on the first occluded shot or replay.
   */
  prewarmSwaps(render: () => void): void {
    const props = this.scenery?.fadeable() ?? [];
    if (!props.length && !this.entrants.length) return;
    this.fader.set(props);
    this.ghoster.set(this.entrants.map((_, i) => i));
    try {
      render();
    } finally {
      this.fader.set([]);
      this.ghoster.set([]);
    }
  }

  /**
   * Lower-third coverage for the live edit (program.ts coverCallouts): the call-outs the
   * graphics will run, the subject each planned shot frames, and the camera that covers a
   * call-out about someone else. Scene-directed events (triathlon) keep their own edit.
   */
  private coverFor(an: Analysis, entrants: Entrant[]): CoverOptions | undefined {
    if (an.kind === 'tri') return undefined;
    const h = entrants[0]?.replay.header;
    const rigs = this.rigs;
    if (!h || !rigs) return undefined;
    let cues: CalloutCue[];
    try {
      const facts = entrants.map((e, i) => entrantFacts(e.replay, i));
      cues = calloutList(facts, disciplineOf(h), h.event.higher_is_better ?? false);
    } catch (err) {
      console.warn('[director] call-out plan failed; lower thirds run on their own clock', err);
      return undefined;
    }
    const probe = makePose();
    return {
      callouts: cues,
      until: rigs.resultsT,
      subjectAt: (s, t) => {
        if (BACKDROP_VARIANTS.has(s.variant ?? '')) return -1;
        const lb = rigs.letterbox;
        rigs.letterbox = false;
        rigs.pose(s.rig, t, { subject: s.subject, variant: s.variant, t0: s.t0, t1: s.t1 }, probe);
        rigs.letterbox = lb;
        return probe.subject;
      },
      rigFor: (c) => {
        if (an.kind === 'throw') return { rig: c.kind === 'mark' ? 'implement' : 'follow' };
        return { rig: 'rail' };
      },
    };
  }

  /** Reads the built venue and dressing once per scene (see scenery.ts). */
  private buildScenery(an: Analysis): Scenery | null {
    const root = this.stage.scene;
    if (!root || typeof (root as { traverse?: unknown }).traverse !== 'function') return null;
    try {
      const [x0, x1] = [an.bounds.min[0], an.bounds.max[0]];
      return new Scenery(root, {
        exclude: [...this.entrants.map((e) => e.root), ...(this.board ? [this.board.group] : [])],
        x0: Math.min(x0, an.startX) - 40,
        x1: Math.max(x1, an.finishX ?? x1) + 40,
        y0: an.laneMinY - 0.45,
        field: an.bounds,
      });
    } catch (err) {
      console.warn('[director] scene probe failed; cameras ignore the venue', err);
      return null;
    }
  }

  setRig(rig: string): void {
    const parsed = parseRig(rig);
    this.requested = rig;
    if (!(IMPLEMENTED_RIGS as readonly string[]).includes(String(rig).split(':')[0])) {
      console.info(`[director] unknown rig "${rig}", using ${parsed.rig}`);
      this.requested = parsed.rig;
    }
    if (this.replay && parsed.rig !== 'auto') this.abortReplay(false);
    if (this.rig === 'replay' && parsed.rig !== 'replay') this.restoreManualSpeed();
    if (this.rig === 'free' && parsed.rig !== 'free') {
      this.controls?.dispose();
      this.controls = null;
    }
    this.rig = parsed.rig;
    this.subjectLane = parsed.lane;
    if (parsed.rig === 'free' && !this.controls && this.stage.canvas) {
      this.controls = new OrbitControls(this.stage.camera, this.stage.canvas);
      this.controls.enableDamping = true;
      this.controls.target.copy(this.focus).setZ(Math.max(0.6, this.focus.z));
    }
    this.syncPointer();
    this.lastShotKey = '';
    if (isRigId(parsed.rig)) this.bus.emit('shot', { rig: parsed.rig, entrant: this.subjectIndex() });
  }

  /** Entrant the replay on air is about (-1 when none or live). */
  replaySubject = -1;

  /** True while a slow-motion replay is on screen. */
  /**
   * Broadcast T the results board comes up for these entrants (the end card's compare plays
   * first); Infinity when the director is on another line-up.
   */
  resultsTFor(entrants: readonly Entrant[]): number {
    return entrants === this.entrants ? (this.rigs?.resultsT ?? Infinity) : Infinity;
  }

  get inReplay(): boolean {
    return this.replay !== null || this.rig === 'replay';
  }

  private syncPointer(): void {
    if (this.pointer) this.pointer.enabled = this.rig === 'orbit';
  }

  /** Entrant index for the `<rig>:<lane>` subject, if any. */
  private subjectIndex(): number | undefined {
    if (this.subjectLane === undefined) return undefined;
    const i = this.entrants.findIndex((e) => e.info.lane + 1 === this.subjectLane);
    return i >= 0 ? i : undefined;
  }

  private markT(entrant: number, mark: OlyrMark): number {
    const e = this.entrants[entrant];
    return e ? mark.t - e.anchor : mark.t;
  }

  /** Bus: a mark/finish was played through live -> arm replays of that moment. */
  private armFor(entrant: number, kind: string, T: number): void {
    if (this.replay) return;
    this.program?.replays.forEach((r, i) => {
      if (this.shown.has(i)) return;
      const k = r.key;
      const sameEntrant = k.entrant === undefined || k.entrant === entrant;
      const kindOk = k.kind === kind || (k.kind === 'landing' && kind === 'landing_mark') || k.kind === 'foul';
      if (sameEntrant && kindOk && T >= r.from - 0.5 && T <= r.trigger + 1e-6) this.armed.add(i);
    });
  }

  // ------------------------------------------------------------- replays

  private enterReplay(index: number, seq: ReplaySeq): void {
    const clock = this.stage.clock;
    this.replay = { seq, index, resume: seq.trigger, prevSpeed: clock.speed, phase: 'armed' };
    this.shown.add(index);
    this.armed.delete(index);
    clock.seek(seq.from);
    clock.speed = seq.speed;
    clock.playing = true;
    this.bus.emit('replay', { from: seq.from, to: seq.to, speed: seq.speed });
    console.info(`[director] replay ${seq.key.kind} of lane ${(this.entrants[seq.subject]?.info.lane ?? seq.subject) + 1}: T ${seq.from.toFixed(2)}..${seq.to.toFixed(2)} at ${seq.speed}x`);
  }

  private exitReplay(): void {
    const r = this.replay;
    if (!r) return;
    const clock = this.stage.clock;
    this.replay = null;
    if (clock.speed === r.seq.speed) clock.speed = r.prevSpeed;
    clock.seek(r.resume);
    clock.playing = r.resume < clock.duration;
    this.bus.emit('live', { T: r.resume });
  }

  /** Leaves a replay without returning to live time (viewer scrubbed or switched rigs). */
  private abortReplay(emit = true): void {
    const r = this.replay;
    if (!r) return;
    this.replay = null;
    const clock = this.stage.clock;
    if (clock.speed === r.seq.speed) clock.speed = r.prevSpeed;
    if (emit) this.bus.emit('live', { T: clock.T });
  }

  private restoreManualSpeed(): void {
    if (this.manualSpeed !== null && this.stage.clock.speed === REPLAY_SPEED) this.stage.clock.speed = this.manualSpeed;
    this.manualSpeed = null;
  }

  /**
   * Auto mode bookkeeping: arm/enter/leave replays. Returns the replay to render, 'entering' on
   * the frame the clock is sent back (live poses still on screen), or null for live.
   */
  private stepReplays(T: number): ActiveReplay | 'entering' | null {
    const prog = this.program;
    if (!prog) return null;
    const prev = this.lastT;
    const clock = this.stage.clock;
    const r = this.replay;
    if (r) {
      const { from, to } = r.seq;
      if (r.phase === 'armed') {
        if (T >= from - 1e-3 && T <= to + 1e-3) r.phase = 'playing';
        else {
          this.abortReplay();
          return null;
        }
      } else if (T < from - 0.05 || T > to + 0.6) {
        this.abortReplay();
        return null;
      }
      if (r.phase === 'playing' && T >= to - 1e-4 && prev <= T) {
        this.exitReplay(); // this frame still shows the replay's last angle
      }
      return r;
    }
    // live: rewinding re-enables replays of moments ahead of the playhead
    if (!Number.isNaN(prev) && T < prev - 1e-6) {
      prog.replays.forEach((s, i) => {
        if (T < s.key.T) {
          this.shown.delete(i);
          this.armed.delete(i);
        }
      });
    }
    const stepping = !Number.isNaN(prev) && T > prev && T - prev < 0.5;
    if (!stepping) return null;
    for (let i = 0; i < prog.replays.length; i++) {
      const s = prog.replays[i];
      if (this.shown.has(i)) continue;
      // moments without a bus event (e.g. a fall) arm when played through
      if (prev < s.key.T && s.key.T <= T) this.armed.add(i);
      if (this.armed.has(i) && prev < s.trigger && s.trigger <= T && (clock.playing || T >= clock.duration)) {
        this.enterReplay(i, s);
        return 'entering'; // render live this frame; the replay starts next frame
      }
    }
    return null;
  }

  /** The replay sequence for the manual `replay` mode at T (the one containing T, else nearest). */
  private replayFor(T: number): ReplaySeq | null {
    const reps = this.program?.replays ?? [];
    if (!reps.length) return null;
    let best = reps[0];
    let bd = Infinity;
    for (const r of reps) {
      const d = T < r.from ? r.from - T : T > r.to ? T - r.to : 0;
      if (d < bd) {
        bd = d;
        best = r;
      }
    }
    return best;
  }

  // -------------------------------------------------------------- update

  update(T: number, dt: number): void {
    const cam = this.stage.camera;
    const an = this.analysis;
    const rigs = this.rigs;
    if (!an || !rigs) {
      this.idle(T);
      this.lastT = T;
      return;
    }
    rigs.aspect = cam.aspect || 16 / 9;
    const pose = this.pose;
    let replayOn = false;
    let replaySubject = -1;
    let comparing = false;
    let shot: Shot | null = null;
    let entering = false;

    if (this.rig === 'auto') {
      const r = this.stepReplays(T);
      entering = r === 'entering';
      if (r === 'entering') {
        // the clock was just sent back; this frame still shows live poses, so hold the live
        // shot that led into the trigger (never a frame of the shot after it)
        const prog = this.program!;
        const hold = Number.isNaN(this.lastT) ? T : Math.min(this.lastT, T);
        shot = this.guard(shotAt(prog.shots, hold) ?? null);
      } else if (r) {
        shot = shotAt(r.seq.shots, T) ?? null;
        replayOn = true;
        replaySubject = r.seq.subject;
      } else {
        shot = this.guard(shotAt(this.program!.shots, T) ?? null);
      }
    } else if (this.rig === 'replay') {
      const seq = this.replayFor(T);
      const clock = this.stage.clock;
      if (seq) {
        if (clock.playing) {
          if (clock.speed !== REPLAY_SPEED) {
            this.manualSpeed ??= clock.speed;
            clock.speed = REPLAY_SPEED;
          }
          if (T < seq.from - 1e-3 || T >= seq.to - 1e-4) clock.seek(seq.from); // loop the moment
        }
        const tt = Math.min(Math.max(T, seq.from), seq.to);
        shot = shotAt(seq.shots, tt) ?? null;
        replaySubject = seq.subject;
      }
      replayOn = !!seq;
    }

    let placedByScene = false;
    // a scene that directs itself (triathlon) places the live auto camera from its own edit;
    // replays and the hold frame on entering one stay with the director
    const hooks0 = this.scene as (EventScene & DirectorSceneHooks) | null;
    if (this.rig === 'auto' && !replayOn && hooks0?.cameraRig && !entering) {
      try {
        placedByScene = !!hooks0.cameraRig('auto', T, dt, cam);
      } catch (err) {
        console.warn('[director] scene auto camera failed', err);
        placedByScene = false;
      }
      // the scene's own edit still has to show a robot: a frame walled off by the venue, or
      // with the action under the graphics, goes to the chase camera instead
      if (placedByScene && !this.sceneShotOk(T, cam)) {
        placedByScene = false;
        const sub = shot?.subject ?? an.leaderAt(T);
        shot = { t0: shot?.t0 ?? T, t1: shot?.t1 ?? T + 1, rig: 'follow', subject: sub, label: 'guard' };
      }
    }
    if (placedByScene) {
      this.active = shot?.rig ?? 'wide';
      pose.focus = null;
      pose.subject = shot?.subject ?? -1;
      this.focus.copy(cam.position).add(this.tmpDir.set(0, 0, -12).applyQuaternion(cam.quaternion));
    } else if (this.rig === 'free') {
      this.controls?.update(dt);
      this.active = 'free';
      this.focus.copy(this.controls?.target ?? this.focus);
      pose.focus = null;
      pose.subject = -1;
    } else {
      let rig: CameraRigId;
      let params: { subject?: number; variant?: string; t0?: number; t1?: number };
      if (shot) {
        rig = shot.rig;
        params = { subject: shot.subject, variant: shot.variant, t0: shot.t0, t1: shot.t1 };
      } else {
        rig = isRigId(this.rig) ? this.rig : 'wide';
        params = { subject: this.subjectIndex() };
      }
      rigs.letterbox = replayOn;
      rigs.pose(rig, T, params, pose);
      comparing = rigs.comparing;
      this.active = rigs.resolve(rig, params);
      const hooks = this.scene as (EventScene & DirectorSceneHooks) | null;
      try {
        // the head-on finish camera goes to scenes as 'finish' (an event's own finish-line rig)
        const sceneRig = params.variant === 'finishwide' ? 'finish' : this.active;
        placedByScene = !comparing && !!hooks?.cameraRig?.(sceneRig, T, dt, cam);
        if (!placedByScene && !comparing) this.declined.add(sceneRig);
      } catch (err) {
        console.warn('[director] scene cameraRig failed', err);
        placedByScene = false;
      }
      if (placedByScene) {
        this.focus.copy(pose.focus ?? pose.look);
      } else {
        this.applyPose(T, pose);
        this.focus.copy(pose.focus ?? pose.look);
      }
    }
    this.shot = shot;
    this.subject = replayOn ? replaySubject : this.rig === 'free' ? -1 : pose.subject;
    if (this.rig === 'auto' && !replayOn && this.program?.airs) {
      const a = airAt(this.program.airs, T);
      // a guarded shot can land on someone else: the lower third waits for its entrant
      this.callout = a && (this.subject < 0 || this.subject === a.index) ? { T: a.T, index: a.index } : null;
    } else this.callout = undefined;

    this.replaySubject = replayOn ? replaySubject : -1;
    // replays: the replayed attempt alone, the others as ghosts
    this.ghoster.set(replayOn && replaySubject >= 0 ? this.entrants.map((_, i) => i).filter((i) => i !== replaySubject) : []);
    // props between the lens and the subject fade out
    this.updateOccluders(replayOn ? replaySubject : pose.subject);

    const el = this.stage.container ?? this.stage.canvas;
    const wasComparing = this.comparing;
    this.comparing = comparing && !replayOn;
    if (this.comparing !== wasComparing && !(hooks0?.providesMarkLabels ?? false)) {
      try {
        hooks0?.setMarkLabelsVisible?.(!this.comparing);
      } catch (err) {
        console.warn('[director] scene setMarkLabelsVisible failed', err);
      }
    }
    // the results board names everyone: the mark tags leave with its entrance, the rings stay
    this.board?.update(comparing, cam, el?.clientWidth ?? 0, el?.clientHeight ?? 0, this.safeBlockers(), T < rigs.resultsT);

    // cinema: letterbox + DOF on the subject during replays
    this.cinema.replay = replayOn;
    this.cinema.letterbox = replayOn && letterboxed(cam.aspect || 16 / 9);
    this.cinema.speed = REPLAY_SPEED;
    this.cinema.dof = replayOn && pose.focus && !placedByScene ? this.dofFor(pose) : null;
    this.cinema.motionBlur = this.blurFor(T, pose, placedByScene, shot);
    this.bridge.apply(this.cinema);

    // shadows follow the action
    const [lo, hi] = an.packX(T);
    this.spread = Math.max(hi - lo, an.laneMaxY - an.laneMinY) / 2;
    const radius = comparing ? Math.max(12, (an.bounds.max[0] - an.bounds.min[0]) / 2 + 4) : this.spread + 6;
    this.stage.setFocus(this.focus, MathUtils.clamp(radius, 6, 45));

    const key = `${this.active}|${shot?.subject ?? ''}|${shot?.variant ?? ''}|${replayOn ? 'R' : ''}`;
    if (key !== this.lastShotKey) {
      this.lastShotKey = key;
      if (this.active !== 'free') this.bus.emit('shot', { rig: this.active, entrant: shot?.subject ?? this.subjectIndex() });
    }
    this.lastT = T;
  }

  /**
   * Checks a camera the scene placed itself: some robot must be in the frame with at most
   * 40 % of its sight lines (pelvis, head, feet) cut by venue geometry, and no more than half
   * of it below 80 % of the frame height (where the lower third and the dock sit). The
   * verdict is kept until the scene cuts (the lens jumps) or 0.25 s of broadcast time passes.
   */
  private sceneShotOk(T: number, cam: PerspectiveCamera): boolean {
    if (T < 0 || !this.entrants.length) return true;
    const c = this.sceneCheck;
    const jumped = cam.position.distanceTo(c.pos) > 2.5 || cam.quaternion.angleTo(c.quat) > 0.3;
    if (!jumped && Math.abs(T - c.T) < 0.25) return c.ok;
    c.pos.copy(cam.position);
    c.quat.copy(cam.quaternion);
    c.T = T;
    cam.updateMatrixWorld(true);
    cam.updateProjectionMatrix();
    const ok = this.entrants.some((_, i) => this.robotClear(cam, i, T, true, true));
    if (!ok && c.logged !== Math.floor(T)) {
      c.logged = Math.floor(T);
      console.info(`[director] scene camera at T ${T.toFixed(2)} shows no robot clearly; chase camera instead`);
    }
    c.ok = ok;
    return ok;
  }

  /**
   * Whether entrant i reads clearly through `cam` (matrices current): at least two of its
   * pelvis, head and feet inside the frame, at most 40 % of those sight lines cut by venue
   * geometry short of 85 % of the way, and (with `bottom`) no more than half of it below 80 %
   * of the frame height. `live`: the robot's pose this frame; otherwise (or when the body is
   * not posed) its recorded root at broadcast time T (planned shots).
   */
  private robotClear(cam: PerspectiveCamera, i: number, T: number, bottom: boolean, live = false): boolean {
    const e = this.entrants[i];
    const pts = [this.sight[0], this.sight[1], this.sight[2]];
    let posed = false;
    if (live) {
      try {
        e.worldPos('pelvis', pts[0]);
        e.worldPos('torso_link', pts[1]).z += 0.35;
        e.worldPos('left_ankle_roll_link', pts[2]);
        posed = [pts[0], pts[1], pts[2]].every((p) => Number.isFinite(p.x + p.y + p.z));
      } catch {
        posed = false;
      }
    }
    if (!posed) {
      const tr = this.analysis?.tracks[i];
      if (!tr) return false;
      tr.rootAt(T, pts[0]);
      pts[1].copy(pts[0]).setZ(pts[0].z + 0.6);
      pts[2].copy(pts[0]).setZ(0.08);
    }
    const v = this.tmp;
    let y0 = Infinity;
    let y1 = -Infinity;
    let inside = 0;
    for (const p of pts) {
      v.copy(p).applyMatrix4(cam.matrixWorldInverse);
      if (v.z > -0.2) continue;
      v.applyMatrix4(cam.projectionMatrix);
      if (Math.abs(v.x) > 1 || Math.abs(v.y) > 1) continue;
      inside++;
      const fy = (1 - v.y) / 2;
      y0 = Math.min(y0, fy);
      y1 = Math.max(y1, fy);
    }
    if (inside < 2) return false;
    if (bottom) {
      const below = y1 > 0.8 ? (y1 - Math.max(0.8, y0)) / Math.max(1e-3, y1 - y0) : 0;
      if (below > 0.5 || y0 > 0.8) return false;
    }
    return !this.scenery || this.scenery.sightBlocked(cam.position, pts, 0.85) <= 0.4;
  }

  /** The overlay's graphics rects, never throwing. */
  private safeBlockers(): readonly { x0: number; y0: number; x1: number; y1: number }[] {
    try {
      return this.blockers();
    } catch {
      return [];
    }
  }

  /**
   * Motion blur for this frame: none on a cut or a seek (the velocity buffer still holds the
   * previous camera), less on tracking shots so the subject the camera follows stays crisp,
   * and a fixed 1/120 s shutter: frames that take longer than 1/60 s scale the per-frame
   * velocity down so slow frames do not smear into multi-exposures.
   */
  private blurFor(T: number, pose: CamPose, placedByScene: boolean, shot: Shot | null): number {
    const now = typeof performance !== 'undefined' ? performance.now() : 0;
    const wall = this.blurAt > 0 ? (now - this.blurAt) / 1000 : 1 / 60;
    this.blurAt = now;
    const shutter = Math.round(MathUtils.clamp(1 / 60 / Math.max(wall, 1e-3), 0, 1) * 20) / 20;
    const cam = this.stage.camera;
    const seek = !Number.isNaN(this.lastT) && Math.abs(T - this.lastT) > 0.25;
    const jump = Number.isNaN(this.prevCamPos.x) || cam.position.distanceTo(this.prevCamPos) > 2.5 || cam.quaternion.angleTo(this.prevCamQuat) > 0.3;
    this.prevCamPos.copy(cam.position);
    this.prevCamQuat.copy(cam.quaternion);
    if (seek || jump) this.blurHold = 2;
    if (this.blurHold > 0) {
      this.blurHold--;
      return 0;
    }
    const tracking = placedByScene ? (shot?.subject ?? -1) >= 0 : pose.subject >= 0;
    return shutter * (tracking || this.active === 'follow' || this.active === 'rail' ? TRACKING_BLUR : 1);
  }

  /**
   * Venue check of a live shot, once per shot: when the frame at its start, middle or end has
   * structure right against the lens or shows none of the entrants, the shot becomes a chase
   * camera on the leader (or its own subject).
   */
  private guard(shot: Shot | null): Shot | null {
    if (!shot) return null;
    const cached = this.guarded.get(shot);
    if (cached) return cached;
    let out = shot;
    const an = this.analysis;
    const scene = this.scene as (EventScene & DirectorSceneHooks) | null;
    // a rig the scene places itself is the scene's business; until the scene has declined a
    // rig once, the check waits (and is not cached)
    const sceneRig = shot.variant === 'finishwide' ? 'finish' : shot.rig;
    if (scene?.cameraRig && !this.declined.has(sceneRig)) return shot;
    if (an && this.rigs && !BACKDROP_VARIANTS.has(shot.variant ?? '') && shot.rig !== 'follow') {
      const mid = (shot.t0 + shot.t1) / 2;
      const bad = [shot.t0 + 0.05, mid, shot.t1 - 0.05].some((t) => this.blocked(shot, t));
      if (bad) {
        out = { ...shot, rig: 'follow', variant: undefined, subject: shot.subject ?? an.leaderAt(mid), label: `${shot.label ?? shot.rig}>follow` };
        console.info(`[director] ${shot.rig}${shot.variant ? ':' + shot.variant : ''} at T ${shot.t0.toFixed(2)} is blocked by the venue; chase camera instead`);
      }
    }
    this.guarded.set(shot, out);
    return out;
  }

  /** True when a shot's frame at T is inside venue geometry or frames none of the entrants. */
  private blocked(shot: Shot, T: number): boolean {
    const an = this.analysis!;
    const rigs = this.rigs!;
    const pose = this.guardPose;
    rigs.letterbox = false;
    rigs.pose(shot.rig, T, { subject: shot.subject, variant: shot.variant, t0: shot.t0, t1: shot.t1 }, pose);
    const scn = this.scenery;
    if (scn) {
      const hits = scn.frameHits(pose.pos, pose.look, pose.fov, rigs.aspect, 4);
      if (hits[0] < 3 || hits.filter((h) => h < 4).length > 2) return true;
    }
    const cam = this.guardCam;
    cam.up.set(0, 0, 1);
    cam.fov = pose.fov;
    cam.aspect = rigs.aspect;
    cam.updateProjectionMatrix();
    cam.position.copy(pose.pos);
    cam.lookAt(pose.look);
    cam.updateMatrixWorld(true);
    // the subject (or, on a wide, any robot) must read clearly: in frame and not walled off
    if (pose.subject >= 0) return !this.robotClear(cam, pose.subject, T, true);
    return !an.tracks.some((t) => this.robotClear(cam, t.index, T, false));
  }

  /** Fades the dressing between the camera and the subject (or the whole field). */
  private updateOccluders(subject: number): void {
    const scn = this.scenery;
    const hooks = this.scene as (EventScene & DirectorSceneHooks) | null;
    if (!scn || this.rig === 'free' || !this.entrants.length) {
      this.fader.set([]);
      return;
    }
    const who = subject >= 0 && this.entrants[subject] ? [this.entrants[subject]] : this.entrants.slice(0, 8);
    const pts: Vector3[] = [];
    let k = 0;
    for (const e of who) {
      for (const name of SIGHT_BODIES) {
        if (k >= this.sight.length) break;
        try {
          const p = e.worldPos(name, this.sight[k]);
          if (name === 'torso_link') p.z += 0.3;
          if (Number.isFinite(p.x)) pts.push(this.sight[k++]);
        } catch {
          /* body not in this model */
        }
      }
    }
    const camPos = this.stage.camera.position;
    scn.propsBetween(camPos, pts, this.occluders);
    if (hooks?.fadeOccluders) {
      this.fader.set([]);
      try {
        hooks.fadeOccluders(this.occluders, this.occluders.length ? 1 : 0);
      } catch (err) {
        console.warn('[director] scene fadeOccluders failed', err);
      }
    } else this.fader.set(this.occluders);
  }

  private dofFor(pose: CamPose): DofRequest {
    const target = this.dofTarget.copy(pose.focus!);
    const e = pose.subject >= 0 ? this.entrants[pose.subject] : undefined;
    if (e) {
      try {
        e.worldPos('torso_link', target);
      } catch {
        target.copy(pose.focus!);
      }
    }
    const d = pose.pos.distanceTo(target);
    // long lenses: shallower depth of field; keep the whole athlete sharp
    const depth = MathUtils.clamp(d * 0.1 * (pose.fov / 30), 0.9, 4);
    return { enabled: true, focusDistance: d, focalLength: depth, bokehScale: 1.5, target };
  }

  private applyPose(T: number, pose: CamPose): void {
    const cam = this.stage.camera;
    cam.up.set(0, 0, 1);
    cam.position.copy(pose.pos);
    cam.lookAt(pose.look);
    if (pose.shake > 0 && this.impacts.length) {
      const s = shakeAt(T, this.impacts, pose.pos, pose.fov, pose.shake, this.shake);
      cam.rotateY(s.yaw);
      cam.rotateX(s.pitch);
      cam.rotateZ(s.roll + pose.roll);
    } else if (pose.roll) cam.rotateZ(pose.roll);
    if (Math.abs(cam.fov - pose.fov) > 1e-4) {
      cam.fov = pose.fov;
      cam.updateProjectionMatrix();
    }
  }

  /** No entrants: slow orbit around the origin. */
  private idle(T: number): void {
    const cam = this.stage.camera;
    const th = -1.25 + 0.1 * T;
    cam.up.set(0, 0, 1);
    cam.position.set(6 * Math.cos(th), 6 * Math.sin(th), 2.2);
    cam.lookAt(this.tmp.set(0, 0, 0.8));
    if (Math.abs(cam.fov - 40) > 1e-4) {
      cam.fov = 40;
      cam.updateProjectionMatrix();
    }
    this.focus.set(0, 0, 0.8);
    this.subject = -1;
    this.callout = undefined;
    this.cinema.replay = false;
    this.cinema.letterbox = false;
    this.cinema.dof = null;
    this.bridge.apply(this.cinema);
  }

  /** Recording duration before the director's closing tail (for tools that need it). */
  get dataDuration(): number {
    return this.baseDuration;
  }

  /** Closing tail added after the recordings (s). */
  static readonly TAIL = TAIL;

  dispose(): void {
    this.abortReplay(false);
    this.restoreManualSpeed();
    this.fader.dispose();
    this.ghoster.dispose();
    this.controls?.dispose();
    this.controls = null;
    this.pointer?.dispose();
    this.bridge.dispose();
    this.board?.dispose();
    this.board = null;
    this.offs.forEach((f) => f());
    this.offs.length = 0;
  }
}

/** The mark comparison / bar line-up plays this long before the results board covers it (s). */
export const COMPARE_HOLD = 3.4;

/**
 * Results time for a program: a field event's closing compare (or line-up) gets COMPARE_HOLD
 * seconds on its own before the board, while the board keeps 3 s before the broadcast ends
 * at `end`.
 */
export function holdForCompare(program: Program, resultsT: number, end = program.end): number {
  const last = program.shots[program.shots.length - 1];
  if (!last || (last.variant !== 'compare' && last.variant !== 'lineup')) return resultsT;
  return Math.max(resultsT, Math.min(last.t0 + COMPARE_HOLD, end - 3));
}
