// TrackEventScene: the shared home-straight scene for sprint_100m, hurdles_110m and
// race_walk. Re-skins the replay's static geoms at broadcast fidelity (exact start and
// finish lines, lane width and header marks), lays N entrants into the middle lanes of an
// 8-lane straight, and drives event FX (rubber dust, live timing clock) from the replays.
import { Matrix4, type PerspectiveCamera, Vector3 } from 'three/webgpu';
import type {
  CameraRigId,
  EventScene,
  FieldBounds,
  KeyMoment,
  ShotPlan,
  StageContext,
  StarterAnchor,
  Vec3,
} from '../../../core/types';
import type { Entrant } from '../../../entrants/entrant';
import { GenericEventScene } from '../../generic/index';
import { buildStartingBlocks, type BlocksBuild } from './blocks';
import { DustField } from './dust';
import { type FinishBuild, buildFinish, clockText } from './finish';
import {
  type PaintRect,
  type StraightSpec,
  TRACK_LANES,
  blockGeoms,
  laneCenterY,
  laneNumber,
  markerXs,
  paintRects,
  straightFromHeader,
  trackEdges,
} from './layout';
import { type MarkersBuild, buildMarkers } from './markers';
import { type NightRig, buildNightRig } from './night';
import { leaderPosition, photoFinishCamera } from './photofinish';
import { type TrackSurface, buildTrackSurface } from './track';
import { ovalForStraight } from './oval';
import { venueDebug } from './venue/common';
import { PreviewVenue, hasLookdevEnvironment } from './venue/index';

export interface TrackEventConfig {
  id: string;
  /** default lane width / finish when the header lacks them */
  laneWidth: number;
  finishX: number;
  blocks: boolean;
  markerStyle: 'board' | 'pylon';
  finish: 'clock' | 'gantry';
  /** 0..1 */
  wetness: number;
  preferred: CameraRigId[];
}

/** Mark kinds -> director key-moment kinds. */
const MOMENT_KIND: Record<string, string> = {
  hurdle_pass: 'clearance',
  hurdle_knock: 'hurdle_knock',
  finish: 'finish',
  foul: 'foul',
  split: 'split',
};

export class TrackEventScene extends GenericEventScene {
  override maxLanes = TRACK_LANES;
  override environment: EventScene['environment'] = 'stadium';
  readonly cfg: TrackEventConfig;
  straight: StraightSpec;
  protected ctx: StageContext | null = null;
  protected surface: TrackSurface | null = null;
  protected blocks: BlocksBuild | null = null;
  protected finish: FinishBuild | null = null;
  protected markers: MarkersBuild | null = null;
  protected dust: DustField | null = null;
  protected venue: PreviewVenue | null = null;
  protected night: NightRig | null = null;
  /** first finisher (broadcast time + recorded race time), drives the clock */
  protected winner: { T: number; value: number } | null = null;
  protected raceEnd = 0;
  private venueChecked = false;

  constructor(cfg: TrackEventConfig) {
    super(cfg.id);
    this.cfg = cfg;
    this.laneSpacing = cfg.laneWidth;
    this.straight = { laneWidth: cfg.laneWidth, startX: 0, finishX: cfg.finishX, startHalf: 0.03, finishHalf: 0.03 };
  }

  /** Lane number (1..8, painted on the track) of entrant `index` out of `count`. */
  laneNumber(index: number, count: number): number {
    return laneNumber(index, count);
  }

  override laneTransform(index: number, count: number): Matrix4 {
    return new Matrix4().makeTranslation(0, laneCenterY(laneNumber(index, count), this.cfg.laneWidth), 0);
  }

  /** Extra painted marks (hurdle positions...) added by subclasses. */
  protected extraPaint(): PaintRect[] {
    return [];
  }

  /** Subclass dressing (judges...), called after the shared kit is built. */
  protected async buildExtras(_ctx: StageContext, _entrants: Entrant[]): Promise<void> {}

  protected updateExtras(_T: number, _dt: number): void {}

  protected disposeExtras(): void {}

  override async build(ctx: StageContext, entrants: Entrant[]): Promise<void> {
    this.entrants = entrants;
    this.ctx = ctx;
    this.venueChecked = false;
    const header = entrants[0]?.replay.header;
    const st = straightFromHeader(header, { laneWidth: this.cfg.laneWidth, finishX: this.cfg.finishX });
    if (Math.abs(st.laneWidth - this.cfg.laneWidth) > 1e-6) {
      console.warn(`[${this.id}] header lane width ${st.laneWidth} differs from ${this.cfg.laneWidth}; lanes use ${this.cfg.laneWidth}`);
    }
    st.laneWidth = this.cfg.laneWidth;
    this.straight = st;
    const W = st.laneWidth;
    const statics = header?.static_geoms ?? [];
    const { inner, outer } = trackEdges(W);

    const rects = [...paintRects(statics, W), ...this.extraPaint()];
    if (!rects.some((r) => Math.abs(r.cx - st.startX) < 1e-6)) {
      rects.push({ name: 'start_line', cx: st.startX, cy: (inner + outer) / 2, hx: st.startHalf, hy: (inner - outer) / 2, rgb: [0.98, 0.98, 0.98], alpha: 1, perLane: false });
    }
    const startNumX = st.startX - (this.cfg.blocks ? 1.15 : 0.85);
    // with no look-dev stadium, the kit lays the whole oval and its own preview bowl
    const preview = !hasLookdevEnvironment();
    const outerApron = 4.2;
    const oval = preview ? ovalForStraight(inner, (st.startX + st.finishX) / 2) : undefined;
    const webgl = !(ctx.renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend;
    this.surface = buildTrackSurface(
      {
        laneWidth: W,
        x0: st.startX - 45,
        x1: st.finishX + 45,
        innerApron: 1.55,
        outerApron,
        lineHalf: 0.025,
        rects,
        numbers: [
          { x: startNumX, hx: 0.27, hy: Math.min(0.24, W * 0.2), up: 1 },
          { x: st.finishX + 1.2, hx: 0.4, hy: Math.min(0.32, W * 0.27), up: -1 },
        ],
        wetness: this.cfg.wetness,
        oval,
        reflections: preview && !venueDebug().has('norefl') ? 1 : 0,
        // under the look-dev stadium the night rig pools extra light on the straight
        albedoGain: preview || venueDebug().has('nolights') ? undefined : { track: 0.62, grass: 0.5 },
        grassSpecular: preview ? undefined : venueDebug().has('grassspec') ? 1 : 0.2,
        kerbWidth: preview ? undefined : 0.3,
        finishX: st.finishX,
      },
      ctx.tier,
    );
    this.dressing.add(this.surface.group);

    const n = entrants.length;
    if (this.cfg.blocks && n > 0) {
      const lanes = entrants.map((_, i) => laneNumber(i, n));
      this.blocks = buildStartingBlocks(blockGeoms(statics), lanes.map((k) => laneCenterY(k, W)), lanes, 0);
      this.dressing.add(this.blocks.group);
    }

    const finishPostX = this.cfg.finish === 'gantry' ? [st.finishX] : [];
    this.markers = buildMarkers(markerXs(statics), inner, outer, this.cfg.markerStyle, finishPostX);
    this.dressing.add(this.markers.group);

    // under the look-dev stadium the kit's slim lattice photo-finish mast stands on the outer
    // apron in front of the LED boards (the stadium's own box tower is hidden, see update)
    this.finish = buildFinish({ finishX: st.finishX, inner, outer, gantry: this.cfg.finish === 'gantry', towerY: preview ? undefined : outer - 1.45, tripod: preview });
    this.dressing.add(this.finish.group);

    this.dust = new DustField({ capacity: ctx.tier === 'low' ? 300 : 1200, perPuff: ctx.tier === 'low' ? 7 : 14 });
    this.dust.setEntrants(entrants);
    if (!venueDebug().has('nodust')) this.dressing.add(this.dust.sprite);

    // race clock: first valid finisher by broadcast time
    this.winner = null;
    this.raceEnd = 0;
    for (const e of entrants) {
      this.raceEnd = Math.max(this.raceEnd, e.span.end);
      const fin = e.replay.header.marks.find((m) => m.kind === 'finish');
      if (!fin || !e.replay.header.result.valid) continue;
      const T = fin.t - e.anchor;
      const value = fin.value ?? e.replay.header.result.raw_score;
      if (!this.winner || T < this.winner.T) this.winner = { T, value };
    }

    if (!oval) {
      // look-dev stadium: event-local floodlight pools, far-roof rim light and low haze
      this.night = buildNightRig({ startX: st.startX, finishX: st.finishX, inner, outer, tier: ctx.tier, webgl });
      this.dressing.add(this.night.group);
    }
    if (oval) {
      this.venue = new PreviewVenue(ctx, {
        oval,
        trackEdge: inner - outer + outerApron,
        field: { x0: st.startX - 2, x1: st.finishX + 4, y0: outer, y1: inner },
        eventId: this.id,
        entrants,
      });
      this.venue.build();
    }

    await this.buildExtras(ctx, entrants);
    ctx.scene.add(this.dressing);
  }

  override update(T: number, dt: number): void {
    if (!this.venueChecked && this.ctx && this.night) {
      // the finish furniture belongs to the event: the stadium's generic photo-finish box
      // (a 5 m slab right behind the line) gives way to the kit's lattice mast
      this.venueChecked = true;
      const box = this.ctx.scene.getObjectByName('photo-finish');
      if (box) box.visible = false;
    }
    const text = clockText(T, this.winner, this.raceEnd);
    for (const d of this.finish?.displays ?? []) d.set(text);
    this.dust?.update(T);
    this.venue?.update(T);
    this.night?.update(T);
    this.updateExtras(T, dt);
  }

  override shots(): ShotPlan {
    const keyMoments: KeyMoment[] = [];
    if (this.entrants.some((e) => e.replay.header.sync.t_gun !== undefined)) keyMoments.push({ T: 0, kind: 'gun' });
    this.entrants.forEach((e, i) => {
      const off = e.root.position;
      for (const m of e.replay.header.marks) {
        const kind = MOMENT_KIND[m.kind];
        if (!kind) continue;
        const pos: Vec3 | undefined = m.pos ? [m.pos[0] + off.x, m.pos[1] + off.y, m.pos[2] + off.z] : undefined;
        keyMoments.push({ T: m.t - e.anchor, kind, entrant: i, pos });
      }
    });
    keyMoments.push(...this.extraMoments());
    keyMoments.sort((a, b) => a.T - b.T);
    return { keyMoments, preferred: this.cfg.preferred, trackLength: [this.straight.startX, this.straight.finishX] };
  }

  protected extraMoments(): KeyMoment[] {
    return [];
  }

  /**
   * Photo finish from the infield on the finish-line extension, looking across the line at the
   * main stand: nothing stands between the lens and the lanes (the stadium's photo-finish mast
   * on the main-stand side would block the classic view from there). Over the last metres the
   * lens rides with the leading finisher, then settles on the line as the leader dips.
   */
  cameraRig(rig: string, T: number, _dt: number, camera: PerspectiveCamera): boolean {
    if (rig !== 'photo_finish' || this.venue || !this.entrants.length) return false;
    const pose = photoFinishCamera(this.straight.finishX, this.laneSpan(), this.cfg.finish === 'gantry', this.leaderAt(T));
    camera.up.set(0, 0, 1);
    camera.position.copy(pose.pos);
    camera.lookAt(pose.look);
    if (Math.abs(camera.fov - pose.fov) > 1e-4) {
      camera.fov = pose.fov;
      camera.updateProjectionMatrix();
    }
    return true;
  }

  private readonly leaderTmp = new Vector3();
  private readonly leaderPos = new Vector3();

  /** Root position of the leading finisher (every entrant when nobody finished) at T. */
  protected leaderAt(T: number): Vector3 | null {
    return leaderPosition(this.entrants, T, this.leaderPos, this.leaderTmp);
  }

  /** Outer and inner edges (y) of the finishers' lanes (every entrant's when nobody finished). */
  protected laneSpan(): [number, number] {
    const W = this.cfg.laneWidth;
    const n = this.entrants.length;
    const finishers = this.entrants.map((e, i) => (e.replay.header.result.valid ? i : -1)).filter((i) => i >= 0);
    const lanes = finishers.length ? finishers : this.entrants.map((_, i) => i);
    let lo = Infinity;
    let hi = -Infinity;
    for (const i of lanes) {
      const y = laneCenterY(laneNumber(i, n), W);
      lo = Math.min(lo, y - W / 2);
      hi = Math.max(hi, y + W / 2);
    }
    return [lo, hi];
  }

  /**
   * Starter where real starters stand: on the infield, 7.5 m inside lane 1 and 3.5 m behind
   * the start line, facing the blocks (so the stand stays out of every running shot that
   * looks across the straight from the main-stand side).
   */
  starterAnchor(entrants: Entrant[]): StarterAnchor | null {
    if (!entrants.some((e) => e.replay.header.sync.t_gun !== undefined)) return null;
    const pos = starterSpot(this.straight.startX, this.cfg.laneWidth);
    const { inner, outer } = trackEdges(this.cfg.laneWidth);
    const yaw = Math.atan2((inner + outer) / 2 - pos[1], this.straight.startX + 0.5 - pos[0]);
    return { pos, yaw, signal: 'gun' };
  }

  /**
   * The lanes from behind the blocks to the run-out past the finish. The infield edge is
   * lane 1's kerb line exactly: the stadium lays its inner kerb 2 cm beyond it, inside the
   * kit's broad kerb, so the two never show side by side.
   */
  fieldBounds(_entrants: Entrant[]): FieldBounds {
    const { inner, outer } = trackEdges(this.cfg.laneWidth);
    return {
      min: [this.straight.startX - 2, outer - 0.6, 0],
      max: [this.straight.finishX + 4, inner, 1.8],
    };
  }

  override dispose(): void {
    this.disposeExtras();
    this.venue?.dispose();
    this.venue = null;
    this.night?.dispose();
    this.night = null;
    this.surface?.dispose();
    this.blocks?.dispose();
    this.finish?.dispose();
    this.markers?.dispose();
    this.dust?.dispose();
    this.surface = this.blocks = this.finish = this.markers = null;
    this.dust = null;
    this.ctx = null;
    super.dispose();
  }
}

/** Starter stand position (world, feet): infield side of lane 1, behind the start line. */
export function starterSpot(startX: number, laneWidth: number): Vec3 {
  const { inner } = trackEdges(laneWidth);
  return [startX - 3.5, inner + 7.5, 0];
}
