// Camera rigs. Each rig maps (scene analysis, broadcast time T, shot params) to a camera pose
// and is a pure function of its inputs. Screen direction: the course runs along +x and every
// rig sits on the -y side of the action (the main-stand side), so athletes always travel
// left -> right on screen; head-on, behind and overhead rigs stay on the axis or on that side.
//
// When the venue is known (Scenery), rigs respect it: cameras are pulled in front of ad boards,
// podium walls and stands (keeping the subject's size in frame by narrowing the lens), the
// main-stand camera sits on the stand surface, and sight lines to the subject clear the
// structure. Props in the way (posts, standards) are faded by the director, not avoided here.
import { PerspectiveCamera, Vector3 } from 'three/webgpu';
import type { CameraRigId } from '../core/types';
import type { Analysis, EntrantTrack } from './analysis';
import { letterboxed } from './cinema';
import type { Scenery } from './scenery';
import { clamp, fovForHeight, fovForWidth, smoothstep, springAt, tanHalfH } from './smooth';

export interface CamPose {
  pos: Vector3;
  look: Vector3;
  /** vertical field of view (deg) */
  fov: number;
  roll: number;
  /** what the lens is focused on (DOF subject), when the shot has one */
  focus: Vector3 | null;
  /** multiplier for impact shake (0 = locked-off) */
  shake: number;
  /** entrant the shot is about (-1: the whole field) */
  subject: number;
}

export interface RigParams {
  /** entrant the shot is about (defaults to the analysis hero) */
  subject?: number;
  /** rig-specific framing variant */
  variant?: string;
  /** shot start / end (broadcast time) for rigs that animate across a shot */
  t0?: number;
  t1?: number;
}

/** Screen x fraction (from the left) where the leader sits on tracking shots: room ahead. */
export const LEAD_FRACTION = 0.38;
/** Longest focal length used by rail shots (vertical fov, deg): telephoto compression. */
export const RAIL_MAX_FOV = 17;
/** Rail camera height on track races (m): above the heads so lanes separate. */
export const RAIL_Z = 1.85;
/** Compare shot: the marks fit inside this part of the frame (fractions from the top-left). */
export const SAFE = { x0: 0.18, x1: 0.95, y0: 0.1, y1: 0.88 };
/** Mark comparison: marks stay above the control dock with room for their tags (push-in included). */
const COMPARE_SAFE = { x0: 0.06, x1: 0.7, y0: 0.26, y1: 0.84 };
/** Portrait: the standings sit on top, the marks take the middle band. */
const COMPARE_SAFE_PORTRAIT = { x0: 0.06, x1: 0.94, y0: 0.4, y1: 0.78 };
/** Picture aspect inside the replay letterbox. */
export const LETTERBOX_ASPECT = 2.39;
/** Standing height of the robot (m): framing of close shots. */
export const ROBOT_H = 1.32;
/** Smallest robot on a race wide, as a fraction of the frame height. */
export const WIDE_MIN_ROBOT = 0.11;
/** Farthest the mark comparison pulls back behind the results board (m from the marks). */
export const MAX_COMPARE_DIST = 60;
/** Robot height a race wide aims for when the far stands cannot fill the top of the frame. */
export const WIDE_ROBOT = 0.16;
/**
 * Bottom edge of the results board as a fraction of the frame height, following its CSS
 * (broadcast/styles.css .ob-board): centred between the bugs (top 130u) and the frame bottom,
 * header + column labels + footer 184u, rows 70u (58u above six entrants), u = 1/1080 of a
 * 16:9 frame.
 */
export function boardBottom(n: number, aspect: number): number {
  const u = Math.min(aspect / (16 / 9), 1) / 1080;
  const top = 130 * u;
  const avail = 1 - top - 12 / 1080;
  const rh = Math.min((n > 6 ? 58 : 70) * u, (avail - 184 * u) / Math.max(1, n));
  const content = 184 * u + n * rh;
  return top + (avail + content) / 2;
}

export function makePose(): CamPose {
  return { pos: new Vector3(), look: new Vector3(), fov: 40, roll: 0, focus: null, shake: 1, subject: -1 };
}

const RIG_IDS: readonly CameraRigId[] = [
  'wide', 'rail', 'low_start', 'overhead', 'follow', 'orbit', 'underwater', 'photo_finish', 'implement', 'free',
];

export function isRigId(s: string): s is CameraRigId {
  return (RIG_IDS as readonly string[]).includes(s);
}

/** User orbit state (drag / wheel on the canvas); zero = the default deterministic orbit. */
export interface OrbitInput {
  az: number;
  el: number;
  zoom: number;
}

const DEG = Math.PI / 180;

export class Rigs {
  aspect = 16 / 9;
  readonly orbitInput: OrbitInput = { az: 0, el: 0, zoom: 1 };
  /** venue structure, when the scene graph is known */
  scenery: Scenery | null = null;
  private readonly a = new Vector3();
  private readonly b = new Vector3();
  private readonly c = new Vector3();
  private readonly d = new Vector3();
  private readonly e = new Vector3();
  private readonly probe = new PerspectiveCamera(40, 16 / 9, 0.05, 2000);

  /** true when the last pose was the end-of-event mark comparison */
  comparing = false;
  /** the replay letterbox is on: shots are composed inside the 2.39:1 picture */
  letterbox = false;
  /** broadcast T the results board comes up (compare shots make room for it) */
  resultsT = Infinity;
  /** results-backdrop poses chosen per shot (structure checks run once per shot) */
  private readonly backdrops = new Map<number, number>();

  constructor(readonly an: Analysis) {
    this.probe.up.set(0, 0, 1);
  }

  /** Fraction of the frame height that is picture (the rest is letterbox). */
  get vis(): number {
    return this.letterbox && letterboxed(this.aspect) ? clamp(this.aspect / LETTERBOX_ASPECT, 0.3, 1) : 1;
  }

  /** Vertical fov showing `height` metres of picture at `dist` (inside the letterbox). */
  private fovVis(height: number, dist: number): number {
    return fovForHeight(height / this.vis, dist);
  }

  /** The rig that actually renders a request (e.g. underwater without water -> rail). */
  resolve(rig: CameraRigId, p: RigParams = {}): CameraRigId {
    const an = this.an;
    if (rig === 'underwater' && an.waterZ === undefined) return 'rail';
    if (rig === 'implement' && !an.track(p.subject)?.impl) return 'follow';
    return rig;
  }

  pose(rig: CameraRigId, T: number, p: RigParams, out: CamPose): CamPose {
    this.comparing = false;
    out.roll = 0;
    out.focus = null;
    out.shake = 1;
    out.subject = p.subject ?? -1;
    const r = this.resolve(rig, p);
    this.poseRig(r, T, p, out);
    if (this.aspect < 1 && r !== 'implement' && r !== 'orbit') this.portraitSubject(T, out);
    return out;
  }

  /**
   * Portrait frames: a shot about one robot keeps it at least ~45 % of the frame height (the
   * landscape compositions are wide; a phone held upright would shrink the robot to a speck),
   * centred on it.
   */
  private portraitSubject(T: number, out: CamPose): void {
    if (this.comparing || out.subject < 0) return;
    const tr = this.an.tracks[out.subject];
    if (!tr) return;
    const c = tr.rootAt(T, this.e);
    c.z = Math.max(0.35, c.z - 0.05);
    const dist = out.pos.distanceTo(c);
    const frame = ROBOT_H / 0.42;
    const max = fovForHeight(frame, dist);
    if (out.fov <= max) return;
    out.fov = max;
    // a little below the centre line, clear of the standings at the top
    out.look.copy(c).setZ(c.z + 0.06 * frame);
  }

  private poseRig(rig: CameraRigId, T: number, p: RigParams, out: CamPose): CamPose {
    switch (rig) {
      case 'wide':
        return this.wide(T, p, out);
      case 'rail':
        return this.rail(T, p, out);
      case 'low_start':
        return this.lowStart(T, p, out);
      case 'overhead':
        return this.overhead(T, p, out);
      case 'follow':
        return this.follow(T, p, out);
      case 'underwater':
        return this.underwater(T, p, out);
      case 'photo_finish':
        return this.photoFinish(T, p, out);
      case 'implement':
        return this.implement(T, p, out);
      case 'orbit':
      case 'free':
      default:
        return this.orbit(T, p, out);
    }
  }

  // ---------------------------------------------------------------- helpers

  private get racing(): boolean {
    const k = this.an.kind;
    return k === 'race' || k === 'swim' || k === 'tri';
  }

  /** Field events laid out as parallel copies far enough apart to put a camera between them. */
  private get spreadField(): boolean {
    return !this.racing && this.an.lanePitch >= 2.6;
  }

  /** The course has flights of hurdles (FK-driven equipment of the entrants). */
  private get hasHurdles(): boolean {
    return this.an.tracks.some((t) => Array.isArray(t.physics.hurdle_xs) && (t.physics.hurdle_xs as unknown[]).length > 0);
  }

  private subjectTrack(p: RigParams): EntrantTrack | undefined {
    return this.an.track(p.subject);
  }

  /** y of the near edge of the field of play (camera side). */
  private get nearY(): number {
    const an = this.an;
    const lanePad = an.kind === 'race' || an.kind === 'tri' ? 0.7 : an.kind === 'swim' ? 1.3 : 1.6;
    return an.laneMinY - lanePad;
  }

  /** Course x range (races: start..finish; field: bounds). */
  private courseX(): [number, number] {
    const an = this.an;
    if (this.racing && an.finishX !== undefined) return [Math.min(an.startX, an.finishX), Math.max(an.startX, an.finishX)];
    return [an.bounds.min[0], an.bounds.max[0]];
  }

  /** Height the action happens at: hips on land, the surface in the pool. */
  private actionZ(T: number, i?: number): number {
    const an = this.an;
    if (an.waterZ !== undefined && (an.kind === 'swim' || (an.kind === 'tri' && an.inWater(i ?? an.hero, T)))) {
      return an.waterZ - 0.05;
    }
    return an.hipZ;
  }

  private segmentOf(T: number, p: RigParams): { lo?: number; hi?: number } {
    const tr = this.subjectTrack(p);
    if (!tr || !tr.disc.length) return {};
    const [lo, hi] = tr.segment(T);
    return { lo: Number.isFinite(lo) ? lo : undefined, hi: Number.isFinite(hi) ? hi - 1e-3 : undefined };
  }

  /**
   * Keeps the camera in front of the venue structure with a clear sight line to `subject`;
   * when it has to move closer, the lens widens/narrows so the subject keeps its size.
   */
  private settle(out: CamPose, subject: Vector3, keepSize = true): void {
    const scn = this.scenery;
    if (!scn) return;
    const before = out.pos.distanceTo(subject);
    const lookOff = this.e.copy(out.look).sub(subject);
    const kept = scn.pullIn(out.pos, subject);
    if (kept >= 0.999 || before < 1e-3) return;
    const after = out.pos.distanceTo(subject);
    if (keepSize) {
      const t = Math.tan((out.fov * DEG) / 2) * (before / Math.max(0.3, after));
      out.fov = clamp((2 * Math.atan(t)) / DEG, 4, 75);
    }
    out.look.copy(subject).add(lookOff.multiplyScalar(after / before));
  }

  /**
   * Moves the camera toward `subject` (height and view direction kept) until the bottom edge
   * of the frame clears the venue structure by `headroom` (ad-board tops, the crowd in the
   * rows below a stand camera), so no out-of-focus slab sits across the foot of the frame.
   */
  private clearBottom(out: CamPose, subject: Vector3, headroom: number, maxY: number, keepSize = true): void {
    const scn = this.scenery;
    if (!scn || scn.bottomClear(out.pos, out.look, out.fov, this.aspect, headroom)) return;
    const start = out.pos.clone();
    const look0 = out.look.clone();
    const fov0 = out.fov;
    const dir = new Vector3(subject.x - start.x, subject.y - start.y, 0);
    const horiz = dir.length();
    dir.divideScalar(horiz);
    // never into the field of play: stop at maxY (and 2 m short of the subject)
    let maxMove = Math.max(0, horiz - 2);
    if (dir.y > 1e-3) maxMove = Math.min(maxMove, Math.max(0, (maxY - start.y) / dir.y));
    if (maxMove < 0.05) return;
    const d0 = start.distanceTo(subject);
    const place = (frac: number) => {
      const m = frac * maxMove;
      out.pos.copy(start).addScaledVector(dir, m);
      out.look.copy(look0).addScaledVector(dir, m);
      out.fov = fov0;
      if (keepSize) {
        const t = Math.tan((fov0 * DEG) / 2) * (d0 / Math.max(0.3, out.pos.distanceTo(subject)));
        out.fov = clamp((2 * Math.atan(t)) / DEG, 4, 62);
      }
    };
    place(1);
    if (!scn.bottomClear(out.pos, out.look, out.fov, this.aspect, headroom)) {
      // nowhere clear on this line: keep the shot as composed
      place(0);
      return;
    }
    let lo = 0;
    let hi = 1;
    for (let i = 0; i < 12; i++) {
      const mid = (lo + hi) / 2;
      place(mid);
      if (scn.bottomClear(out.pos, out.look, out.fov, this.aspect, headroom)) hi = mid;
      else lo = mid;
    }
    place(hi);
  }

  /**
   * Points the camera so `target` sits `frac` of the way down the picture (inside the
   * letterbox when it is on), on the frame's vertical centre line. Keeps pos and fov.
   */
  private aimAt(out: CamPose, target: Vector3, frac: number): void {
    const dx = target.x - out.pos.x;
    const dy = target.y - out.pos.y;
    const yaw = Math.atan2(dy, dx);
    const pt = Math.atan2(target.z - out.pos.z, Math.hypot(dx, dy));
    const V = out.fov * DEG * this.vis;
    const pitch = pt + (frac - 0.5) * V;
    out.look.set(
      out.pos.x + Math.cos(yaw) * Math.cos(pitch) * 10,
      out.pos.y + Math.sin(yaw) * Math.cos(pitch) * 10,
      out.pos.z + Math.sin(pitch) * 10,
    );
  }

  /** Centre (fraction from the top) of the band between the results board and the dock. */
  belowBoard(): number {
    const b = this.boardSafe();
    return (b.y0 + b.y1) / 2;
  }

  /**
   * Band of the frame below the results board (compare shots fit their marks into it), at
   * least 22% of the frame tall so the venue keeps its scale behind the board: with a long
   * board the marks tuck under its last rows.
   */
  boardSafe(): typeof SAFE {
    if (this.aspect < 1) return { x0: 0.06, x1: 0.94, y0: 0.7, y1: 0.9 };
    // the control dock, when it is up, holds the bottom tenth of the frame
    const y1 = 0.9;
    const y0 = Math.min(boardBottom(this.an.count, this.aspect) + 0.015, y1 - 0.22);
    return { x0: 0.06, x1: 0.94, y0, y1 };
  }

  // ------------------------------------------------------------------- rigs

  /** High camera in the main stand: fixed position on a long track, pans and zooms on the pack. */
  wide(T: number, p: RigParams, out: CamPose): CamPose {
    const an = this.an;
    if (p.variant === 'lineup') return this.lineup(T, p, out);
    if (p.variant === 'results' && this.racing) return this.resultsWide(T, p, out);
    const [x0, x1] = this.courseX();
    const mid = (x0 + x1) / 2;
    const focus = springAt(
      (t, o) => {
        const [lo, hi] = this.racing ? this.an.packX(t) : [this.an.bounds.min[0] + 1, this.an.bounds.max[0] - 1];
        const fx = this.racing ? lo + (hi - lo) * 0.62 : (lo + hi) / 2;
        return o.set(fx, an.centerY, an.kind === 'swim' ? an.hipZ : 0.6);
      },
      T,
      1.3,
      this.a,
    );
    const [lo, hi] = this.racing ? an.packX(T) : [an.bounds.min[0], an.bounds.max[0]];
    const width = clamp(hi - lo + 8, this.racing ? 11 : 16, 48);
    const standX = mid + (focus.x - mid) * 0.45;
    // land races: a jib on the infield looks back across the track, so the main stand and its
    // crowd fill the picture behind the pack
    if (an.kind === 'race' && this.scenery && this.infieldWide(focus, width, standX, out)) {
      out.shake = 0.4;
      return out;
    }
    let H = clamp(10.5 + 0.3 * an.laneHalfSpan, 10.5, 15);
    // on the stand surface when the venue is known (camera platform 1.8 m above the seats),
    // else a fixed distance back from the field
    let camY = this.nearY - (28 + an.laneHalfSpan * 0.8);
    const scn = this.scenery;
    if (scn) {
      const surface = scn.y0 - scn.clearance(standX, H - 1.8);
      if (surface > scn.y0 - 150) camY = Math.max(camY, surface + 0.2);
      camY = Math.min(camY, this.nearY - 6);
    }
    const compose = (y: number) => {
      out.pos.set(standX, y, H);
      const dist = Math.hypot(focus.x - standX, focus.y - y);
      const eSub = Math.atan2(focus.z - H, dist);
      const eFar = Math.atan2(3 - H, dist + 70);
      // the pack fits across the frame; the far stands and lights fill the top of the frame
      // when that keeps every robot at least WIDE_MIN_ROBOT of the frame tall, else the lens
      // closes in on the pack (robots WIDE_ROBOT tall) instead of opening onto bare infield;
      // the pack sits 55-64% down the frame
      const slant = Math.hypot(dist, H - focus.z);
      const fit = clamp(fovForWidth(width, slant, this.aspect), 12, 40) * DEG;
      const robotCap = 2 * Math.atan(ROBOT_H / (2 * WIDE_MIN_ROBOT * slant));
      const stands = (eFar - eSub) / 0.52;
      const close = 2 * Math.atan(ROBOT_H / (2 * WIDE_ROBOT * slant));
      const V = clamp(Math.max(fit, stands <= robotCap ? stands : close), 10 * DEG, 52 * DEG);
      const e = clamp(eFar - 0.3 * V, eSub + 0.05 * V, eSub + 0.14 * V);
      const yaw = Math.atan2(focus.y - y, focus.x - standX);
      out.look.set(standX + Math.cos(yaw) * Math.cos(e) * 10, y + Math.sin(yaw) * Math.cos(e) * 10, H + Math.sin(e) * 10);
      out.fov = V / DEG;
    };
    compose(camY);
    // the rows below a stand camera stay out of the frame (crowd ~1.3 m above the seats): the
    // camera moves out over the front of the stand until they do
    if (scn && !scn.bottomClear(out.pos, out.look, out.fov, this.aspect, 1.4)) {
      const yMax = this.nearY - 6;
      let lo = camY;
      let hi = Math.max(camY, yMax);
      compose(hi);
      if (scn.bottomClear(out.pos, out.look, out.fov, this.aspect, 1.4)) {
        for (let i = 0; i < 12; i++) {
          const mid = (lo + hi) / 2;
          compose(mid);
          if (scn.bottomClear(out.pos, out.look, out.fov, this.aspect, 1.4)) hi = mid;
          else lo = mid;
        }
      }
      compose(hi);
    }
    // pulled out close to the field, a stand-height platform looks straight down at the
    // infield: drop it to jib height so the far stands stay in the top of the frame
    const near = Math.hypot(focus.x - standX, focus.y - out.pos.y);
    if (Math.atan2(H - focus.z, near) > 30 * DEG) {
      const y = out.pos.y;
      const H0 = H;
      H = Math.max(4.5, focus.z + near * Math.tan(24 * DEG));
      compose(y);
      if (scn && (!scn.isFree(out.pos) || !scn.bottomClear(out.pos, out.look, out.fov, this.aspect, 1.4))) {
        H = H0;
        compose(y);
      }
    }
    out.shake = 0.5;
    return out;
  }

  /**
   * Race wide from a jib on the infield 13 m inside the far lane, 5.2 m up, looking toward the
   * main stand: robots WIDE_ROBOT of the frame tall (or the whole pack across it), the pack 60%
   * down the frame. False when venue dressing sits within 12 m of the lens.
   */
  private infieldWide(focus: Vector3, width: number, x: number, out: CamPose): boolean {
    const an = this.an;
    const H = 5.2;
    const y = an.laneMaxY + 0.7 + 13;
    out.pos.set(x, y, H);
    const dist = Math.hypot(focus.x - x, focus.y - y);
    const slant = Math.hypot(dist, H - focus.z);
    const fit = clamp(fovForWidth(width, slant, this.aspect), 12, 40) * DEG;
    const close = 2 * Math.atan(ROBOT_H / (2 * WIDE_ROBOT * slant));
    const V = clamp(Math.max(fit, close), 10 * DEG, 40 * DEG);
    const e = Math.atan2(focus.z - H, dist) + 0.1 * V;
    const yaw = Math.atan2(focus.y - y, focus.x - x);
    out.look.set(x + Math.cos(yaw) * Math.cos(e) * 10, y + Math.sin(yaw) * Math.cos(e) * 10, H + Math.sin(e) * 10);
    out.fov = V / DEG;
    return this.scenery!.frameHits(out.pos, out.look, out.fov, this.aspect, 12, 0.1, true).every((h) => h > 12);
  }

  /** End card of vertical jumps: in front of the mats, every lane's bar side by side. */
  private lineup(T: number, p: RigParams, out: CamPose): CamPose {
    const an = this.an;
    this.comparing = true;
    const x = this.keyX();
    const span = an.laneMaxY - an.laneMinY + 4.5;
    const t0 = p.t0 ?? an.end;
    const push = 1 - 0.06 * smoothstep(t0, t0 + 5, T);
    const D = (span / 2 / Math.tan(17 * DEG) / this.aspect + 3.5) * push;
    // eye level with the bars: uprights and bars side by side across the frame with the
    // stadium behind them; once the results board is up the bars drop into the band below it
    out.pos.set(x + D, an.centerY - 0.12 * D, 1.4);
    const bars = this.c.set(x, an.centerY, 0.8);
    out.fov = clamp(fovForWidth(span, out.pos.distanceTo(bars), this.aspect), 16, 50);
    const board = smoothstep(this.resultsT - 0.4, this.resultsT + 1.1, T);
    // bars 64% down the frame: the stands and lights above them, the mark tags over the bars
    this.aimAt(out, bars, 0.64 + (this.belowBoard() - 0.64) * board);
    out.shake = 0;
    out.subject = -1;
    return out;
  }

  /** Tracking dolly beside the subject, telephoto on races, leader framed with lead room. */
  rail(T: number, p: RigParams, out: CamPose): CamPose {
    const an = this.an;
    const tight = p.variant === 'tight';
    const z = this.actionZ(T, p.subject);
    const seg = this.segmentOf(T, p);
    const leaderMode = this.racing && p.subject === undefined;
    // x and lane (y) of who we track: the leader on races (lane changes are spring-smoothed
    // into a gentle re-frame), the subject otherwise
    const s = springAt(
      (t, o) => {
        if (leaderMode) return o.set(an.leaderX(t), an.leaderY(t), 0);
        const tr = this.subjectTrack(p);
        return o.set(tr ? tr.rootAt(t, this.d).x : 0, tr?.laneY ?? an.centerY, 0);
      },
      T,
      tight ? 3.2 : 2.4,
      this.a,
      seg,
    );
    out.subject = leaderMode ? an.leaderAt(T) : (this.subjectTrack(p)?.index ?? -1);
    const subjY = s.y;
    const water = an.waterZ !== undefined && z > an.hipZ + 0.2;
    let camY: number;
    let camZ: number;
    let lookZ: number;
    let height: number;
    let fovMax = RAIL_MAX_FOV;
    if (water) {
      camY = an.laneMinY - 4.2;
      camZ = (an.waterZ ?? 1.4) + 0.75;
      lookZ = z - 0.05;
      height = 2.6;
    } else if (this.spreadField) {
      // between the subject's lane and the next one toward the stand: nothing between the
      // lens and the athlete, the other lanes behind them (a running steadicam)
      const pitch = an.lanePitch;
      const nearest = subjY - an.laneMinY < 0.3;
      const off = nearest ? clamp(0.62 * pitch, 2.4, 4.2) : clamp(0.5 * pitch, 1.9, 3.6);
      camY = subjY - off;
      // replay close-up: chest height, the whole robot inside the picture
      camZ = tight ? 1.3 : 1.75;
      lookZ = tight ? ROBOT_H / 2 : 0.9;
      height = tight ? ROBOT_H + 0.9 : 2.6;
      fovMax = 52;
    } else {
      // outside the near lane on a long lens, a little above the hips so lanes separate; the
      // replay close-up drops to chest height so the far stands back the robot, head to feet
      // inside the letterboxed picture
      const back = Math.max(tight ? 4.5 : 5.5, 2.4 * an.laneHalfSpan);
      camY = this.nearY - back;
      camZ = tight ? 1.2 : RAIL_Z;
      lookZ = tight ? ROBOT_H / 2 : 0.98;
      height = tight ? ROBOT_H + 0.85 : this.racing ? 2.7 : 3.2;
    }
    // a replay close-up follows the body up (a vault, a jump): centred on the pelvis once it
    // rises above standing height
    if (tight && !water && !leaderMode) {
      const tr0 = this.subjectTrack(p);
      if (tr0) {
        const bz = springAt((t, o) => tr0.rootAt(t, o), T, 5, this.e, seg).z;
        lookZ = Math.max(lookZ, bz - 0.1);
      }
    }
    // a robot down on the track: the frame drops to the body lying there, which would sit
    // under the lower third at the hip-height aim
    if (!tight && !water && !leaderMode) {
      const tr0 = this.subjectTrack(p);
      const rz = tr0 ? springAt((t, o) => tr0.rootAt(t, o), T, 3, this.e, seg).z : 1;
      const down = 1 - smoothstep(0.3, 0.55, rz);
      if (down > 0) {
        lookZ += (Math.max(0.3, rz + 0.3) - lookZ) * down;
        height += (Math.min(height, 2.1) - height) * down;
      }
    }
    if (this.aspect < 1) {
      // portrait: the standings hold the top and the dock the bottom of the frame, so a
      // wider lens keeps the robot whole in the middle of the picture
      fovMax *= 1.6;
      height += 1.0;
      lookZ -= 0.3;
    }
    // the replay close-up on the long lens stands far enough back to hold `height` (with only
    // one or two lanes the lane offset alone puts the lens too close)
    if (tight && !water && !this.spreadField) {
      camY = Math.min(camY, subjY - height / this.vis / 2 / Math.tan(((fovMax / this.vis) * DEG) / 2));
    }
    const dist = Math.max(1.5, subjY - camY);
    out.fov = clamp(this.fovVis(height, dist), 6, fovMax / this.vis);
    const halfW = dist * tanHalfH(out.fov, this.aspect);
    const lead = tight ? 0.44 : this.racing ? LEAD_FRACTION : 0.43;
    const lookX = s.x + (0.5 - lead) * 2 * halfW;
    out.look.set(lookX, subjY, lookZ);
    out.pos.set(lookX + 0.05 * dist, camY, camZ);
    const tr = this.subjectTrack(p);
    if (tight || this.spreadField) out.focus = tr ? tr.rootAt(T, new Vector3()) : null;
    this.settle(out, this.b.set(s.x, subjY, water ? z : 0.6));
    if (!water && !this.spreadField) this.clearBottom(out, this.b, 0.12, this.nearY - 1.4);
    out.shake = 0.6;
    return out;
  }

  /** Ground-level camera in front of the start line looking back at the blocks (head-on). */
  lowStart(T: number, p: RigParams, out: CamPose): CamPose {
    const an = this.an;
    const tr = this.subjectTrack(p);
    if (p.variant === 'finishwide') {
      // live finish: head-on from beyond the line on a long lens, every lane in the frame
      const x = an.finishX ?? this.keyX();
      const z = this.actionZ(T);
      const span = an.laneMaxY - an.laneMinY + 2.6;
      const back = clamp(11 + span, 13, 22);
      out.pos.set(x + back, an.centerY - 0.5, z + 0.75);
      out.look.set(x - 2.5, an.centerY, z + 0.05);
      out.fov = clamp(fovForWidth(span, back + 2.5, this.aspect), 7, 30);
      out.subject = -1;
      out.focus = this.d.set(x - 1, an.centerY, z).clone();
      out.shake = 0.5;
      return out;
    }
    if (p.variant === 'finish' || p.variant === 'pit') {
      // replay angle: low and head-on beyond the line / pit, on the subject's lane
      const x = p.variant === 'finish' ? (an.finishX ?? this.keyX()) : this.keyX(p.subject);
      const y = tr?.laneY ?? an.centerY;
      const z = this.actionZ(T, p.subject);
      const finish = p.variant === 'finish';
      const back = finish ? 15 : 9;
      out.pos.set(x + back, y - (finish ? 1.6 : 1.2), Math.max(0.3, z + (finish ? 0.55 : -0.1)));
      // the pit: aimed at the middle of the body (the landing ends low in the sand)
      out.look.set(x - (finish ? 1.2 : 0.6), y, finish ? z + 0.1 : ROBOT_H / 2);
      out.fov = (finish ? 11 : 17) / this.vis;
      out.focus = tr ? tr.rootAt(T, new Vector3()) : null;
      out.subject = tr?.index ?? -1;
      out.shake = 0.8;
      return out;
    }
    const x0 = this.racing ? an.startX : this.startXField();
    const z = this.actionZ(T, p.subject);
    const dist = 8.5;
    if (this.hasHurdles) {
      // the flights between the lens and the blocks: from above the hurdle rails, so they cross
      // the frame below the robots' feet instead of in front of their hips
      out.pos.set(x0 + dist, an.centerY - 0.9, 1.05);
      out.look.set(x0 + 0.3, an.centerY, 0.42);
    } else {
      out.pos.set(x0 + dist, an.centerY - 0.9, Math.max(0.2, z - 0.55));
      out.look.set(x0 + 0.3, an.centerY, z + 0.2);
    }
    out.fov = clamp(fovForWidth(2 * an.laneHalfSpan + 2.2, dist, this.aspect), 9, 34);
    out.subject = -1;
    out.shake = 1;
    return out;
  }

  /** Spidercam: high behind the action on the stand side, looking down the course. */
  overhead(T: number, p: RigParams, out: CamPose): CamPose {
    const an = this.an;
    const marks = an.landingMarks();
    const fieldOver = (an.kind === 'hjump' || an.kind === 'throw') && marks.length > 0;
    const lastLand = fieldOver ? Math.max(...an.tracks.map((t) => t.landing?.T ?? -Infinity)) : Infinity;
    if (p.variant === 'compare' || (p.variant === undefined && fieldOver && T > lastLand + 0.4)) {
      return this.compare(T, p, out);
    }
    const f = springAt(
      (t, o) => {
        if (this.racing) {
          const [lo, hi] = an.packX(t);
          return o.set(Math.max(lo, hi - 6) * 0.4 + hi * 0.6, an.centerY, an.hipZ * 0.5);
        }
        return an.centroid(t, o).setZ(0.3);
      },
      T,
      1.1,
      this.a,
    );
    // high behind the pack on the stand side, looking down the course and across the field;
    // tilted so the far stands and the lights fill the top fifth of the frame
    const h = clamp(7.5 + an.laneHalfSpan * 0.5, 7.5, 11);
    const back = 2 * h;
    const yaw = 30 * DEG;
    out.pos.set(f.x - Math.cos(yaw) * back, f.y - Math.sin(yaw) * back, h);
    // never further behind the start than a few metres (outside the hall / stadium end)
    const [cx0] = this.courseX();
    if (out.pos.x < cx0 - 4) out.pos.x = cx0 - 4;
    const yawNow = Math.atan2(f.y - out.pos.y, f.x - out.pos.x);
    const flat = Math.hypot(f.x - out.pos.x, f.y - out.pos.y);
    const eSub = Math.atan2(f.z - h, flat);
    // the top edge ~3 deg above the horizon, the pack ~2/3 of the way down
    const V = clamp((3 * DEG - eSub) / 0.66, 36 * DEG, 56 * DEG);
    const e = eSub + 0.16 * V;
    out.look.set(
      out.pos.x + Math.cos(yawNow) * Math.cos(e) * 10,
      out.pos.y + Math.sin(yawNow) * Math.cos(e) * 10,
      h + Math.sin(e) * 10,
    );
    out.fov = V / DEG;
    out.subject = -1;
    this.settle(out, this.b.copy(f));
    out.shake = 0.3;
    return out;
  }

  /**
   * End of field events: every landing mark (and where each attempt started) seen from high
   * behind the throwing circles / take-off boards looking down-range, fitted left of the
   * standings with the far stands across the top; slow push in.
   */
  compare(T: number, p: RigParams, out: CamPose): CamPose {
    this.comparing = true;
    const an = this.an;
    const pts: Vector3[] = [];
    for (const m of an.landingMarks()) pts.push(m.pos.clone().setZ(0.1));
    for (const t of an.tracks) pts.push(t.rootAt(t.takeoffT ?? t.releaseT ?? t.T0, new Vector3()).setZ(0.2));
    if (pts.length < 2) {
      pts.push(new Vector3(an.bounds.min[0], an.bounds.min[1], 0), new Vector3(an.bounds.max[0], an.bounds.max[1], 0));
    }
    // from behind the throwing circles / take-off boards on the main-stand side, looking
    // down-range: the far stands and the boards fill the top of the frame, every mark lies
    // left of the standings column
    const pitch = 22 * DEG;
    const yaw = 25 * DEG;
    const fov = 44;
    const along = (e: number) => new Vector3(Math.cos(e) * Math.cos(yaw), Math.cos(e) * Math.sin(yaw), -Math.sin(e)).normalize();
    const dir = along(pitch);
    const t0 = p.t0 ?? an.end;
    const push = 1 - 0.06 * smoothstep(t0, t0 + 5, T);
    this.fitPoints(pts, dir, fov, this.aspect < 1 ? COMPARE_SAFE_PORTRAIT : COMPARE_SAFE, out);
    // a lone mark beside its thrower (a foul in the circle) still gets a ~12 m frame
    if (out.pos.distanceTo(out.look) < 12) out.pos.copy(out.look).addScaledVector(dir, -12);
    out.pos.sub(out.look).multiplyScalar(push).add(out.look);
    // the results board takes the middle of the frame: the camera cranes down to a lower
    // angle and lays the marks out in the band below it
    const board = smoothstep(this.resultsT - 0.3, this.resultsT + 1.4, T);
    if (board > 0) {
      const dir2 = along(14 * DEG);
      const pos1 = out.pos.clone();
      const look1 = out.look.clone();
      this.fitPoints(pts, dir2, fov, this.boardSafe(), out);
      // 12..60 m from the marks: a long sector keeps the stands at scale behind the board
      // rather than becoming an aerial of the whole bowl; its marks' centre stays in the band
      // and the farthest ones tuck under the board
      const c = new Vector3();
      for (const q of pts) c.add(q);
      c.divideScalar(pts.length);
      const d = out.pos.distanceTo(c);
      if (d < 12 || d > MAX_COMPARE_DIST) {
        out.pos.copy(c).addScaledVector(dir2, -clamp(d, 12, MAX_COMPARE_DIST));
        out.fov = fov;
        this.aimAt(out, c, this.belowBoard());
      }
      out.pos.lerpVectors(pos1, out.pos, board);
      out.look.lerpVectors(look1, out.look, board);
    }
    out.fov = fov;
    out.subject = -1;
    out.shake = 0;
    return out;
  }

  /**
   * Places a camera looking along `dir` so every point projects inside `safe` (fractions of the
   * frame), centred in it. Writes pos/look.
   */
  private fitPoints(pts: Vector3[], dir: Vector3, fov: number, safe: typeof SAFE, out: CamPose): void {
    const cam = this.probe;
    cam.fov = fov;
    cam.aspect = this.aspect;
    cam.updateProjectionMatrix();
    const target = new Vector3();
    for (const q of pts) target.add(q);
    target.divideScalar(pts.length);
    let R = 30;
    for (const q of pts) R = Math.max(R, q.distanceTo(target) * 2.2);
    // safe rect in NDC
    const sx0 = safe.x0 * 2 - 1;
    const sx1 = safe.x1 * 2 - 1;
    const sy0 = 1 - safe.y1 * 2;
    const sy1 = 1 - safe.y0 * 2;
    const right = new Vector3();
    const up = new Vector3();
    const v = new Vector3();
    for (let it = 0; it < 6; it++) {
      cam.position.copy(target).addScaledVector(dir, -R);
      cam.lookAt(target);
      cam.updateMatrixWorld(true);
      let x0 = Infinity;
      let x1 = -Infinity;
      let y0 = Infinity;
      let y1 = -Infinity;
      for (const q of pts) {
        v.copy(q).project(cam);
        x0 = Math.min(x0, v.x);
        x1 = Math.max(x1, v.x);
        y0 = Math.min(y0, v.y);
        y1 = Math.max(y1, v.y);
      }
      const scale = Math.max((x1 - x0) / (sx1 - sx0), (y1 - y0) / (sy1 - sy0), 0.05);
      // recentre: shift the target by the NDC offset at the target's depth
      const halfH = Math.tan((fov * DEG) / 2) * R;
      const halfW = halfH * this.aspect;
      right.setFromMatrixColumn(cam.matrixWorld, 0);
      up.setFromMatrixColumn(cam.matrixWorld, 1);
      const dx = (x0 + x1) / 2 - (sx0 + sx1) / 2;
      const dy = (y0 + y1) / 2 - (sy0 + sy1) / 2;
      target.addScaledVector(right, dx * halfW).addScaledVector(up, dy * halfH);
      R *= 0.35 + 0.65 * scale;
    }
    out.look.copy(target);
    out.pos.copy(target).addScaledVector(dir, -R);
  }

  /** Chase camera behind (and just to the stand side of) one entrant. */
  follow(T: number, p: RigParams, out: CamPose): CamPose {
    const tr = this.subjectTrack(p);
    if (!tr) return this.orbit(T, p, out);
    out.subject = tr.index;
    if (p.variant === 'release') return this.releaseCam(T, tr, out);
    const seg = this.segmentOf(T, p);
    const s = springAt((t, o) => tr.rootAt(t, o), T, 3.0, this.a, seg);
    const z = this.actionZ(T, tr.index);
    const water = this.an.waterZ !== undefined && z > this.an.hipZ + 0.2;
    const camZ = water ? z + 0.9 : Math.max(0.9, s.z) + 0.75;
    out.pos.set(s.x - 3.4, s.y - 1.35, camZ);
    out.look.set(s.x + 2.4, s.y + 0.2, (water ? z : s.z) + 0.05);
    out.fov = 42;
    out.focus = tr.rootAt(T, new Vector3());
    this.settle(out, this.b.copy(s).setZ(water ? z : Math.max(0.5, s.z)), false);
    out.shake = 1;
    return out;
  }

  /** Close 3/4 front angle on a thrower around the release (replays). */
  private releaseCam(T: number, tr: EntrantTrack, out: CamPose): CamPose {
    const c = tr.rootAt(tr.releaseT ?? T, this.b);
    const s = springAt((t, o) => tr.rootAt(t, o), T, 2.0, this.a);
    out.pos.set(c.x + 2.7, c.y - 3.2, 1.25);
    // aimed at the middle of the body so the whole thrower stays in the (letterboxed) picture
    out.look.set(s.x - 0.1, s.y, Math.max(0.55, s.z - 0.1));
    out.fov = 33 / this.vis;
    out.focus = tr.rootAt(T, new Vector3());
    this.settle(out, this.c.copy(s).setZ(Math.max(0.6, s.z)));
    out.shake = 0.7;
    return out;
  }

  /** User orbit around the action (drag to orbit, wheel to zoom); slow auto-rotation otherwise. */
  orbit(T: number, p: RigParams, out: CamPose): CamPose {
    const an = this.an;
    const f = springAt(
      (t, o) => (p.subject !== undefined ? (an.track(p.subject)?.rootAt(t, o) ?? o.set(0, 0, 0.8)) : an.centroid(t, o)),
      T,
      1.6,
      this.a,
    );
    const [lo, hi] = an.packX(T);
    const spread = Math.max(hi - lo, an.laneMaxY - an.laneMinY);
    const az = -1.25 + 0.12 * T + this.orbitInput.az;
    const el = clamp(0.3 + this.orbitInput.el, 0.04, 1.45);
    const R = (4.8 + spread * 0.9) * this.orbitInput.zoom;
    const lookZ = Math.max(0.6, f.z * 0.9);
    out.look.set(f.x, f.y, lookZ);
    out.pos.set(f.x + R * Math.cos(el) * Math.cos(az), f.y + R * Math.cos(el) * Math.sin(az), lookZ + R * Math.sin(el));
    out.fov = 40;
    out.shake = 0.8;
    return out;
  }

  /** Underwater dolly along the pool below the surface, looking up at the swimmers. */
  underwater(T: number, p: RigParams, out: CamPose): CamPose {
    const an = this.an;
    const wz = an.waterZ ?? 1.4;
    const tr = this.subjectTrack(p);
    const zMax = wz - 0.35;
    if (p.variant === 'wall') {
      const x = (an.finishX ?? 25) - 0.7;
      const y = tr?.laneY ?? an.centerY;
      out.pos.set(x, y - 0.8, clamp(wz - 0.6, 0.35, zMax));
      out.look.set(x - 4, y + 0.1, wz - 0.25);
      out.fov = 58;
      out.focus = tr ? tr.rootAt(T, new Vector3()) : null;
      out.subject = tr?.index ?? -1;
      out.shake = 0.2;
      this.settle(out, this.b.set(x - 1.5, y, wz - 0.2), false);
      out.pos.z = clamp(out.pos.z, 0.35, zMax);
      return out;
    }
    // a camera on a track along the pool floor inside the subject's lane, looking up and across
    const seg = this.segmentOf(T, p);
    const leaderMode = p.subject === undefined;
    const s = springAt(
      (t, o) => {
        if (leaderMode) return o.set(an.leaderX(t), an.leaderY(t), 0);
        const st = this.subjectTrack(p);
        return o.set(st ? st.rootAt(t, this.d).x : 0, st?.laneY ?? an.centerY, 0);
      },
      T,
      2.2,
      this.a,
      seg,
    );
    out.subject = leaderMode ? an.leaderAt(T) : (tr?.index ?? -1);
    const pitch = an.lanePitch || 2.5;
    const across = Math.min(1.0, 0.4 * pitch);
    out.pos.set(s.x - 0.5, s.y - across, clamp(wz - 0.65, 0.35, zMax));
    out.look.set(s.x + 0.3, s.y, wz - 0.25);
    const dist = out.pos.distanceTo(out.look);
    out.fov = clamp(fovForWidth(3.1, dist, this.aspect), 30, 62);
    const st = this.an.track(out.subject);
    out.focus = st?.rootAt(T, new Vector3()) ?? null;
    this.settle(out, this.b.set(s.x, s.y, wz - 0.25), false);
    out.pos.z = clamp(out.pos.z, 0.35, zMax);
    out.shake = 0.2;
    return out;
  }

  /**
   * Finish-line camera. Races: just outside the near edge of the course a little past the
   * line, high on a short tower, looking back down the run-in and across every lane, so the
   * line runs up the frame and the field arrives left to right with nothing between the lens
   * and the lanes (the timing tower and posts stand behind it). Vertical jumps: side-on at the
   * bar of the subject's lane.
   */
  photoFinish(T: number, p: RigParams, out: CamPose): CamPose {
    const an = this.an;
    const x = an.finishX ?? this.keyX(p.subject);
    const wz = an.waterZ;
    const pool = wz !== undefined && an.kind !== 'tri';
    const baseZ = pool ? wz! - 0.1 : 0;
    if (an.kind === 'vjump') {
      // level with the clearance, off the landing side at 35 deg to the bar, the bar and both
      // uprights across the frame; the camera tilts with the body (spring) so the clearance
      // sits 40% down the picture
      const tr = an.track(p.subject);
      const cy = tr?.laneY ?? an.centerY;
      const clear = tr?.marks.find((m) => m.kind === 'clearance' && m.pos);
      const barX = clear?.pos?.x ?? x;
      const clearZ = clear?.pos?.z ?? 1.0;
      const upright = typeof tr?.physics.upright_y === 'number' ? (tr.physics.upright_y as number) : 1.4;
      const R = 7.5;
      const a = 35 * DEG;
      out.pos.set(barX + R * Math.sin(a), cy - R * Math.cos(a), clearZ + 0.15);
      const s = springAt((t, o) => (tr ? tr.rootAt(t, o) : o.set(barX, cy, clearZ)), T, 4, this.a);
      const target = this.c.set(barX + 0.55 * (s.x - barX), cy, s.z);
      out.fov = clamp(fovForWidth(2 * upright + 2.6, R, this.aspect), 10, 50);
      this.aimAt(out, target, 0.45);
      out.subject = tr?.index ?? -1;
      out.focus = tr?.rootAt(T, new Vector3()) ?? null;
      this.settle(out, target.clone());
      out.shake = 0;
      return out;
    }
    // run-in shown before the line: ~1.3 s at the winner's average speed
    const f = an.firstFinishT;
    const len = an.finishX !== undefined ? Math.abs(an.finishX - an.startX) : 20;
    // a replay of one finisher closes in on that lane and its neighbours
    const sub = p.subject !== undefined ? an.track(p.subject) : undefined;
    const runIn = clamp(f !== null && f > 0.5 ? (1.3 * len) / f : 5, 4, 14) * (sub ? 0.6 : 1);
    const ylo = sub ? Math.max(an.laneMinY - 0.65, sub.laneY - 1.7) : an.laneMinY - 0.65;
    const yhi = sub ? Math.min(an.laneMaxY + 0.65, sub.laneY + 1.7) : an.laneMaxY + 0.65;
    // one finisher: a longer lens 6.5 m off its lane, so the robot fills a third of the frame
    const camY = sub && !pool ? Math.min(this.nearY - 1.4, sub.laneY - 6.5) : this.nearY - (pool ? 0.6 : 1.4);
    const camZ = baseZ + (pool ? 3.4 : sub ? 3.0 : 4.4) + 0.12 * runIn;
    out.pos.set(x + 0.25 * runIn + 0.6, camY, camZ);
    const headZ = baseZ + (pool ? 0.5 : 1.55);
    const pts = [
      this.b.set(x - runIn, ylo, baseZ).clone(),
      this.b.set(x + 0.9, ylo, baseZ).clone(),
      this.b.set(x - runIn, yhi, headZ).clone(),
      this.b.set(x + 0.9, yhi, headZ).clone(),
    ];
    out.look.set(0, 0, 0);
    for (const q of pts) out.look.add(q);
    out.look.divideScalar(pts.length);
    out.look.z += 0.15;
    out.fov = this.fovToFit(out.pos, out.look, pts, 0.1, 6, 68);
    out.subject = sub?.index ?? -1;
    if (sub) out.focus = sub.rootAt(T, new Vector3());
    this.settle(out, this.b.set(x - 0.5 * runIn, (ylo + yhi) / 2, baseZ + 0.6));
    out.shake = 0;
    return out;
  }

  /** Vertical fov (deg) that keeps every point inside the frame from pos looking at look. */
  private fovToFit(pos: Vector3, look: Vector3, pts: Vector3[], margin: number, min: number, max: number): number {
    const cam = this.probe;
    cam.position.copy(pos);
    cam.lookAt(look);
    cam.updateMatrixWorld(true);
    const inv = cam.matrixWorldInverse;
    let t = 0;
    for (const q of pts) {
      const v = this.c.copy(q).applyMatrix4(inv);
      const depth = Math.max(0.2, -v.z);
      t = Math.max(t, Math.abs(v.y) / depth / this.vis, Math.abs(v.x) / depth / this.aspect);
    }
    return clamp((2 * Math.atan(t * (1 + margin))) / DEG, min, max);
  }

  /** Closing backdrop behind the results: high past the finish, the course and the bowl. */
  private resultsWide(T: number, p: RigParams, out: CamPose): CamPose {
    const t0 = p.t0 ?? T;
    // the backdrop is chosen once per shot: the first candidate whose frame has no venue
    // structure or dressing within a few metres of the lens (stand walls, aisles, trusses)
    const key = Math.round(t0 * 1000);
    let pick = this.backdrops.get(key);
    if (pick === undefined) {
      pick = this.pickBackdrop(t0);
      this.backdrops.set(key, pick);
    }
    this.backdropPose(pick, T, t0, out);
    out.subject = -1;
    out.shake = 0;
    return out;
  }

  /** Results backdrop candidates, best first (see resultsWide). */
  private backdropPose(k: number, T: number, t0: number, out: CamPose): void {
    const an = this.an;
    const x = an.finishX ?? (an.bounds.min[0] + an.bounds.max[0]) / 2;
    const pool = an.waterZ !== undefined && an.kind === 'swim';
    const baseZ = pool ? an.waterZ! - 0.1 : 0;
    const d = smoothstep(t0, t0 + 8, T);
    const cy = an.centerY;
    switch (k) {
      case 0: // crane over the run-out beyond the line, looking back up the course
        out.pos.set(x + 13 - 1.5 * d, cy - 1.5, baseZ + 8 - 0.6 * d);
        out.look.set(x - 8, cy + 1.5, baseZ + 0.6);
        break;
      case 1: // spidercam high over the course behind the line
        out.pos.set(x + 18 - 2 * d, cy - 0.5, baseZ + 12 - 0.8 * d);
        out.look.set(x - 12, cy + 1, baseZ);
        break;
      case 2: // crane over the outside of the near lane
        out.pos.set(x + 9 - 1.5 * d, this.nearY - 0.4, baseZ + 7.2 - 0.6 * d);
        out.look.set(x - 9, cy + 2.5, baseZ + 0.9);
        break;
      case 3: // high beyond the line on the stand side
        out.pos.set(x + 7 - 1.5 * d, this.nearY - 5.5, baseZ + 6.5 - 0.6 * d);
        out.look.set(x - 7, cy + 1.5, baseZ + 1.6);
        break;
      default: // crane over the course before the line, looking at the finish (gantry) face
        out.pos.set(x - 15 + 1.5 * d, cy - 1.5, baseZ + 6.5 - 0.5 * d);
        out.look.set(x + 2, cy + 0.5, baseZ + 1.2);
    }
    const pts =
      k === 4
        ? [new Vector3(x - 5, an.laneMinY - 0.6, baseZ), new Vector3(x + 3, an.laneMinY - 0.6, baseZ), new Vector3(x + 1, an.laneMaxY + 0.6, baseZ + 2.6)]
        : [new Vector3(x - 12, an.laneMinY - 0.6, baseZ), new Vector3(x + 2, an.laneMinY - 0.6, baseZ), new Vector3(x - 12, an.laneMaxY + 0.6, baseZ + 1.6)];
    out.fov = this.fovToFit(out.pos, out.look, pts, 0.15, 24, 56);
    this.settle(out, this.b.set(x - 4, cy, baseZ + 0.6));
  }

  private pickBackdrop(t0: number): number {
    const scn = this.scenery;
    if (!scn) return 0;
    const probe = makePose();
    // a gantry over the line: the cranes beyond it would look back through its truss
    const x = this.an.finishX;
    const gantry = x !== undefined && scn.spansAcross(x, this.an.laneMinY, this.an.laneMaxY);
    const order = gantry ? [4, 2, 3] : [0, 1, 4, 2, 3];
    let best = order[0];
    let bestScore = -Infinity;
    for (const k of order) {
      // the pose at the middle of its drift
      this.backdropPose(k, t0 + 4, t0, probe);
      // nothing within 15 m of the lens, nothing in the middle of the frame and no near-side
      // wall or stand filling it (at most one of nine rays meets structure within 22 m); the
      // crane facing a gantry has it 14 m out as its subject, so only its first 12 m count
      const reach = k === 4 && gantry ? 12 : 22;
      const hits = scn.frameHits(probe.pos, probe.look, probe.fov, this.aspect, reach, 0.08, true);
      const near = hits.filter((h) => h < reach).length;
      const clear = hits.every((h) => h > Math.min(15, reach)) && near <= 1 && !(hits[4] < reach);
      if (clear) return k;
      const score = hits.reduce((a, h) => a + Math.min(h, reach) / reach, 0);
      if (score > bestScore) {
        bestScore = score;
        best = k;
      }
    }
    return best;
  }

  /**
   * Follows a javelin/discus/shot/hammer from a camera behind and above the throwing area: the
   * thrower fills the frame before release, then the lens opens and tilts with the implement
   * down the sector so the flight and the landing read against the far stand.
   */
  implement(T: number, p: RigParams, out: CamPose): CamPose {
    const tr = this.subjectTrack(p);
    if (!tr || !tr.impl) return this.follow(T, p, out);
    out.subject = tr.index;
    const rel = tr.releaseT ?? tr.T0 + 1;
    const land = tr.landing?.T ?? tr.T1;
    const blend = (t: number) => smoothstep(rel - 0.1, rel + 0.5, t);
    const base = tr.rootAt(Math.min(rel, tr.T1), this.b).clone();
    // discus and hammer are thrown from a cage: shoot over its rim
    const caged = this.an.eventId === 'discus_throw' || this.an.eventId === 'hammer_throw';
    out.pos.set(base.x - (caged ? 6.8 : 6.2), base.y - 2.4, caged ? 4.6 : 3.3);
    const thrower = (t: number, o: Vector3) => {
      const th = tr.rootAt(t, o);
      th.z = Math.max(0.7, th.z + 0.15);
      return th;
    };
    const P1 = springAt(thrower, T, 5, this.c);
    const P2 = springAt(
      (t, o) => {
        const th = thrower(t, this.e);
        const im = tr.implAt(Math.min(Math.max(t, rel), land), o);
        return o.lerpVectors(th, im, blend(t));
      },
      T,
      4,
      this.d,
    );
    // angles of thrower and implement from the lens; the thrower is held above the lower
    // third (62% down the frame) with the implement inside the top 12%, and once the flight
    // outgrows the widest lens the camera stays with the implement
    const ang = (q: Vector3) => {
      const dx = q.x - out.pos.x;
      const dy = q.y - out.pos.y;
      return { yaw: Math.atan2(dy, dx), pitch: Math.atan2(q.z - out.pos.z, Math.hypot(dx, dy)) };
    };
    const a1 = ang(P1);
    const a2 = ang(P2);
    const maxV = (58 * DEG) / this.vis;
    const minV = this.fovVis(2.6, P1.distanceTo(out.pos)) * DEG;
    // (inside the letterbox during replays: Vp is the picture's share of the frame)
    const vis = this.vis;
    const needV = Math.max(0, a2.pitch - a1.pitch) / 0.5 / vis;
    const dyaw = Math.abs(a2.yaw - a1.yaw);
    const needH = dyaw / 0.8;
    const needVfromH = 2 * Math.atan(Math.tan(needH / 2) / this.aspect);
    const V = clamp(Math.max(minV, needV, needVfromH), 12 * DEG, maxV);
    const Vp = V * vis;
    let pitch = a1.pitch + 0.12 * Vp;
    if (a2.pitch > pitch + 0.38 * Vp) pitch = a2.pitch - 0.38 * Vp;
    const H = 2 * Math.atan(Math.tan(V / 2) * this.aspect);
    // clear of the lower third (bottom left): the thrower a little right of centre
    const yaw = a1.yaw + (a2.yaw - a1.yaw) * (needH > H ? 0.8 : 0.5) + 0.07 * H;
    out.fov = V / DEG;
    out.look.set(
      out.pos.x + Math.cos(yaw) * Math.cos(pitch) * 10,
      out.pos.y + Math.sin(yaw) * Math.cos(pitch) * 10,
      out.pos.z + Math.sin(pitch) * 10,
    );
    out.focus = P1.clone();
    this.settle(out, P1);
    out.shake = 0.7;
    return out;
  }

  // ------------------------------------------------------------- geometry

  /** x of the event's key place: landing mark (jumps/throws), bar (vertical jumps), finish. */
  keyX(i?: number): number {
    const an = this.an;
    const tr = an.track(i);
    if (an.finishX !== undefined && this.racing) return an.finishX;
    const m = tr?.marks.find((x) => (x.kind === 'landing_mark' || x.kind === 'clearance' || x.kind === 'landing') && x.pos);
    if (m?.pos) return m.pos.x;
    return (an.bounds.min[0] + an.bounds.max[0]) / 2;
  }

  /** Where field-event athletes begin (min root x at their first frame). */
  private startXField(): number {
    let x = Infinity;
    for (const t of this.an.tracks) x = Math.min(x, t.rootAt(t.T0, this.b).x);
    return Number.isFinite(x) ? x : 0;
  }
}
