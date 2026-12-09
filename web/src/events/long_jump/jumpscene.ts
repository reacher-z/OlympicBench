// Shared base for the jumps venues (long jump, high jump, pole vault): parallel field of
// play per entrant (design decision (a)), centred lanes on the venue's infield turf,
// projected entrant name graphics, mark flags, starter (flag official) anchor, field bounds
// and a shot plan with takeoff / flight / landing (or clearance) key moments.
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import {
  Color,
  DoubleSide,
  Group,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  type Material,
  type Object3D,
  PlaneGeometry,
  SRGBColorSpace,
  Vector3,
  BoxGeometry,
  Box3,
} from 'three/webgpu';
import { texture, uniform, uv, vec3, float } from 'three/tsl';
import { GenericEventScene } from '../generic';
import { isVisibleGeom } from '../../core/geoms';
import type { FieldBounds, KeyMoment, OlyrGeom, OlyrHeader, OlyrMark, ShotPlan, StageContext, StarterAnchor, Vec3 } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { applyMjPose } from '../../kinematics/convert';
import { canvasTexture, fitText, font, rgba } from './labels';
import { type HardwareKit, hardwareKit } from './hardware';
import { HeightLine, ScreenLabel, type ScreenRect, robotRect } from './heightline';
import { NightRig } from './nightrig';

/** EventMeta.world_record_anchor (src/olympics/events/<id>/event.py): 1000 points. */
export const WR_ANCHOR: Record<string, number> = { long_jump: 2.4, high_jump: 1.72, pole_vault: 1.2 };

export interface Disposable {
  dispose(): void;
}

export interface Rect {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

/** Header colors are sRGB-ish MuJoCo rgba. */
export function headerColor(g: OlyrGeom | undefined, fallback: string): Color {
  if (!g) return new Color(fallback);
  return new Color().setRGB(g.rgba[0], g.rgba[1], g.rgba[2], SRGBColorSpace);
}

/** Runway polyurethane: the header's terracotta, deepened and desaturated as it reads under floodlights. */
export function runwayColor(g: OlyrGeom | undefined): Color {
  const c = headerColor(g, '#b8463a');
  const hsl = { h: 0, s: 0, l: 0 };
  c.getHSL(hsl);
  return new Color().setHSL(hsl.h, hsl.s * 0.78, hsl.l * 0.72);
}

/** Axis-aligned rect of a box geom (lane-local), top z. */
export function boxRect(g: OlyrGeom): Rect & { top: number; bottom: number } {
  return {
    x0: g.pos[0] - g.size[0],
    x1: g.pos[0] + g.size[0],
    y0: g.pos[1] - g.size[1],
    y1: g.pos[1] + g.size[1],
    top: g.pos[2] + (g.size[2] ?? 0),
    bottom: g.pos[2] - (g.size[2] ?? 0),
  };
}

/** Horizontal plane over a rect at height z. */
export function slab(r: Rect, z: number, material: Material, name = 'slab'): Mesh {
  const geo = new PlaneGeometry(r.x1 - r.x0, r.y1 - r.y0).translate((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, z);
  const m = new Mesh(geo, material);
  m.name = name;
  m.receiveShadow = true;
  return m;
}

/** Box mesh at a header geom's exact pose, with an optional size override (half extents). */
export function geomBox(g: OlyrGeom, material: Material, half?: Vec3, round = 0): Mesh {
  const s = half ?? (g.size as Vec3);
  const r = Math.min(round, s[0], s[1], s[2]);
  const geo = r > 0 ? new RoundedBoxGeometry(2 * s[0], 2 * s[1], 2 * s[2], 2, r) : new BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
  const m = new Mesh(geo, material);
  applyMjPose(m, g.pos, g.quat);
  m.name = g.name;
  m.castShadow = true;
  m.receiveShadow = true;
  return m;
}

/** Measuring tape on the approach (-x) face of a standard, from z = 0 to z = height. */
export function scaleTape(height: number, width: number, material: Material): Mesh {
  const geo = new PlaneGeometry(width, height).rotateX(Math.PI / 2).rotateZ(-Math.PI / 2).translate(0, 0, height / 2);
  const m = new Mesh(geo, material);
  m.name = 'scale-tape';
  m.receiveShadow = true;
  return m;
}

export function markTime(e: Entrant, m: OlyrMark): number {
  return m.t - e.anchor;
}

export function easeOut(k: number): number {
  const c = Math.min(1, Math.max(0, k));
  return 1 - (1 - c) ** 3;
}

/**
 * A team colour lifted to at least HSL lightness `minL` so graphics drawn in it read on the
 * night field (OpenAI's near-black primary becomes a neutral grey).
 */
export function legible(hex: string, minL = 0.62): string {
  const c = new Color(hex);
  const hsl = { h: 0, s: 0, l: 0 };
  c.getHSL(hsl, SRGBColorSpace);
  if (hsl.l >= minL) return hex;
  c.setHSL(hsl.h, hsl.s, minL, SRGBColorSpace);
  return `#${c.getHexString()}`;
}

/** Broadcast caption for a foul code from result.fouls. */
export function foulText(code: string | undefined): string {
  const map: Record<string, string> = {
    PIT_MISS_FOUL: 'PIT MISS',
    NO_CROSSING_FOUL: 'NO CLEAN CROSSING',
    UNDER_BAR_FOUL: 'UNDER THE BAR',
    BAR_KNOCKED_FOUL: 'BAR DOWN',
    NO_PLANT_FOUL: 'NO PLANT',
  };
  if (!code) return 'FOUL';
  return map[code] ?? code.replace(/_FOUL$/, '').replace(/_/g, ' ');
}

/** Broadcast time of an entrant's first foul (result.fouls or a foul mark), or null. */
export function foulTime(e: Entrant): number | null {
  const h = e.replay.header;
  const f = h.result.fouls[0];
  if (f && Number.isFinite(f.t)) return f.t - e.anchor;
  const m = h.marks.find((k) => k.kind === 'foul');
  return m ? m.t - e.anchor : null;
}

/** A WR or clearance caption tied to a lane's bar plane. */
interface HeightCaption {
  label: ScreenLabel;
  lane: number;
  z: number;
  /** only the lane nearest the camera shows it */
  single: boolean;
  line: HeightLine | null;
}

export abstract class JumpScene extends GenericEventScene {
  override maxLanes = 8;
  override environment: GenericEventScene['environment'] = 'stadium';
  protected ctx: StageContext | null = null;
  protected header: OlyrHeader | null = null;
  protected lanes: Group[] = [];
  protected readonly disposables: Disposable[] = [];
  protected readonly materials: Material[] = [];
  /** extents of one lane's field of play (lane-local), for bounds and turf holes */
  protected laneExtent: Rect = { x0: -6, x1: 8, y0: -1.6, y1: 1.6 };
  /** max height of anything the action reaches (bounds) */
  protected topZ = 2.5;
  /** shared hardware materials (boards, gauges, cameras) */
  protected kit: HardwareKit | null = null;
  private captions: HeightCaption[] = [];
  private lastReal = 0;
  /** floodlit pools, back lights, shafts and haze over the field */
  protected night: NightRig | null = null;

  constructor(id: string, spacing: number) {
    super(id);
    this.laneSpacing = spacing;
  }

  /** Lanes are centred on y = 0 at `laneSpacing` pitch; lane 0 is the far (+y) lane. */
  override laneTransform(index: number, count: number): Matrix4 {
    return new Matrix4().makeTranslation(0, this.laneY(index, count), 0);
  }

  laneY(index: number, count: number): number {
    return ((count - 1) / 2 - index) * this.laneSpacing + 0;
  }

  protected geom(name: string): OlyrGeom | undefined {
    return this.header?.static_geoms.find((g) => g.name === name);
  }

  protected geoms(prefix: string): OlyrGeom[] {
    return this.header?.static_geoms.filter((g) => g.name.startsWith(prefix)) ?? [];
  }

  protected track<T extends Material>(m: T): T {
    this.materials.push(m);
    return m;
  }

  override async build(ctx: StageContext, entrants: Entrant[]): Promise<void> {
    this.entrants = entrants;
    this.ctx = ctx;
    this.header = entrants[0]?.replay.header ?? null;
    const n = Math.max(1, entrants.length);
    this.lanes = Array.from({ length: n }, (_, i) => {
      const g = new Group();
      g.name = `lane:${i}`;
      g.position.set(0, this.laneY(i, n), 0);
      this.dressing.add(g);
      return g;
    });
    await this.dress(ctx);
    this.buildNight(ctx);
    this.prepareFades();
    this.dressing.traverse((o) => {
      if ((o as Mesh).isMesh && o.userData.sharedMaterial === undefined) o.userData.sharedMaterial = false;
    });
    ctx.scene.add(this.dressing);
  }

  /** Event-specific field of play. */
  protected abstract dress(ctx: StageContext): Promise<void> | void;

  /** Lane-local rects lit as one lane's pool of floodlight (competition area). */
  protected poolRects(): Rect[] {
    const e = this.laneExtent;
    return [{ x0: e.x0 + 0.4, x1: e.x1 - 0.2, y0: e.y0 + 0.35, y1: e.y1 - 0.35 }];
  }

  /** Lane-local x where a lane's light shaft lands (the landing area). */
  protected shaftX(): number | undefined {
    return undefined;
  }

  /** Height of the athletes' action (light aim). */
  protected actionHeight(): number {
    return 1.0;
  }

  private buildNight(ctx: StageContext): void {
    const pools: (Rect & { ax?: number })[] = [];
    for (const lane of this.lanes) {
      for (const r of this.poolRects()) pools.push({ x0: r.x0, x1: r.x1, y0: lane.position.y + r.y0, y1: lane.position.y + r.y1, ax: this.shaftX() });
    }
    this.night = new NightRig({ field: this.boundsRect(), pools, tier: ctx.tier, actionZ: this.actionHeight() });
    this.dressing.add(this.night.group);
  }

  /** Header geoms the event does not dress by name are drawn from the header (fallback). */
  protected dressUnknown(known: (g: OlyrGeom) => boolean): void {
    if (!this.header) return;
    for (const g of this.header.static_geoms) {
      if (!isVisibleGeom(g) || g.type === 'mesh' || known(g)) continue;
      for (const lane of this.lanes) {
        const mesh = this.factory.mesh(g, { roughness: 0.7 });
        if (mesh) lane.add(mesh);
      }
    }
  }

  protected boundsRect(): Rect {
    const n = Math.max(1, this.lanes.length);
    const ys = Array.from({ length: n }, (_, i) => this.laneY(i, n));
    return {
      x0: this.laneExtent.x0,
      x1: this.laneExtent.x1,
      y0: Math.min(...ys) + this.laneExtent.y0,
      y1: Math.max(...ys) + this.laneExtent.y1,
    };
  }

  /**
   * Field of play for venue placement. The jumps area is padded to at least 12.4 m across
   * (officials, boards, flags), which also keeps a one- or two-lane long jump on the infield
   * rather than on the running track.
   */
  fieldBounds(): FieldBounds {
    const b = this.boundsRect();
    const minW = 12.4;
    const cy = (b.y0 + b.y1) / 2;
    const hw = Math.max(minW, b.y1 - b.y0) / 2;
    return { min: [b.x0, cy - hw, 0], max: [b.x1, cy + hw, this.topZ] };
  }

  /** Field official with the start flag beside the far lane, facing the lanes. */
  starterAnchor(): StarterAnchor | null {
    const n = Math.max(1, this.lanes.length);
    const y = this.laneY(0, n) + this.laneSpacing * 0.5 - 0.15;
    const p = this.starterSpot();
    return { pos: [p[0], y + p[1], 0], yaw: -Math.PI / 2, signal: 'flag' };
  }

  /** (x, extra y) of the official relative to the far lane edge. */
  protected starterSpot(): [number, number] {
    return [-0.9, 0];
  }

  /**
   * Projected entrant graphic lying on the field (name + team bar), like broadcast virtual
   * lane graphics. Reads along +x from the camera side (-y).
   */
  protected nameGraphic(e: Entrant, rect: Rect, z: number): Mesh {
    const W = 1024;
    const H = 192;
    const team = e.info.team;
    const tex = canvasTexture(W, H, (ctx) => {
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = team.primary;
      ctx.fillRect(0, 22, 14, H - 44);
      ctx.fillStyle = '#ffffff';
      const name = e.info.displayName.toUpperCase();
      fitText(ctx, name, W - 230, 104, 800);
      ctx.fillText(name, 40, 120);
      ctx.font = font(48, 600);
      ctx.fillStyle = rgba('#ffffff', 0.75);
      const sub = e.replay.header.agent.preview ? 'PREVIEW DATA' : `LANE ${e.info.lane + 1}`;
      ctx.fillText(sub, 42, 172);
      ctx.font = font(150, 900, true);
      ctx.fillStyle = rgba(team.primary, 0.95);
      ctx.textAlign = 'right';
      ctx.fillText(String(e.info.lane + 1), W - 20, 150);
    });
    const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: DoubleSide });
    const t = texture(tex, uv());
    m.colorNode = t.rgb.mul(vec3(1.0, 1.0, 1.0)).mul(float(1.25));
    m.opacityNode = t.a.mul(0.9);
    m.polygonOffset = true;
    m.polygonOffsetFactor = -4;
    m.polygonOffsetUnits = -4;
    m.toneMapped = false;
    this.track(m);
    this.disposables.push(tex);
    const mesh = slab(rect, z, m, `name:${e.info.lane}`);
    mesh.receiveShadow = false;
    mesh.renderOrder = 1;
    return mesh;
  }

  /**
   * Red foul caption printed on the ground beside the take-off area ("FOUL · PIT MISS"),
   * reads along +x from the camera side; `reveal` fades it in.
   */
  protected foulTab(code: string | undefined, rect: Rect, z: number): { mesh: Mesh; reveal: ReturnType<typeof uniform> } {
    const W = 1024;
    const H = 160;
    const text = `FOUL  ·  ${foulText(code)}`;
    const tex = canvasTexture(W, H, (ctx) => {
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = rgba('#d8261c', 0.94);
      ctx.beginPath();
      ctx.moveTo(0, 14);
      ctx.lineTo(W - 40, 14);
      ctx.lineTo(W, H / 2);
      ctx.lineTo(W - 40, H - 14);
      ctx.lineTo(0, H - 14);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 14, 12, H - 28);
      ctx.textBaseline = 'middle';
      const size = fitText(ctx, text, W - 110, 96, 900);
      ctx.font = font(size, 900, true);
      ctx.fillText(text, 40, H / 2 + 4);
    });
    const reveal = uniform(0);
    const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: DoubleSide });
    const t = texture(tex, uv());
    m.colorNode = t.rgb.mul(float(1.35));
    m.opacityNode = t.a.mul(reveal);
    m.polygonOffset = true;
    m.polygonOffsetFactor = -4;
    m.polygonOffsetUnits = -4;
    m.toneMapped = false;
    this.track(m);
    this.disposables.push(tex);
    const mesh = slab(rect, z, m, 'foul-tab');
    mesh.receiveShadow = false;
    mesh.renderOrder = 1;
    return { mesh, reveal };
  }

  /** Shared hardware material kit (created on first use, disposed with the scene). */
  protected hardware(): HardwareKit {
    if (!this.kit) {
      this.kit = hardwareKit();
      this.disposables.push(this.kit);
    }
    return this.kit;
  }

  /**
   * Registers a height caption for a lane's bar plane. `single` captions (the WR) are shown
   * only on the lane nearest the camera; the others hide when they get too small to read.
   */
  protected caption(lane: number, z: number, text: string, color: string, single: boolean, line: HeightLine | null): ScreenLabel {
    const label = new ScreenLabel({ text, color, height: 0.12, minPx: single ? 20 : 16, hidePx: single ? 0 : 10, intensity: single ? 2.4 : 2.0 });
    this.dressing.add(label.mesh);
    this.disposables.push(label);
    this.captions.push({ label, lane, z, single, line });
    return label;
  }

  /** World x of the bar plane and the |y| of the standards (lane-local) for captions. */
  protected captionStandard(): { x: number; y: number } {
    return { x: 0, y: 1.45 };
  }

  private readonly _cam = new Vector3();
  private readonly _p = new Vector3();
  private readonly _q = new Vector3();
  private readonly _r = new Vector3();
  private readonly _s = new Vector3();
  private readonly _t = new Vector3();
  /** robot screen rects (pool, one per entrant) and the ones in front of the camera this frame */
  private readonly occPool: ScreenRect[] = [];
  private readonly occ: ScreenRect[] = [];

  /**
   * Anchor of a lane's caption for this camera: its camera-side standard, 0.25 m toward the
   * lens, at height z. Returns the horizontal distance from the lens to that standard.
   */
  private captionAnchor(lane: number, z: number, camPos: Vector3, out: Vector3): number {
    const L = this.lanes[lane];
    if (!L) return Infinity;
    const st = this.captionStandard();
    const a = this._p.set(st.x, L.position.y + st.y, 0);
    const b = this._q.set(st.x, L.position.y - st.y, 0);
    const near = a.distanceToSquared(camPos) < b.distanceToSquared(camPos) ? a : b;
    const dx = camPos.x - near.x;
    const dy = camPos.y - near.y;
    const d = Math.hypot(dx, dy) || 1;
    out.set(near.x + (dx / d) * 0.25, near.y + (dy / d) * 0.25, z + 0.11);
    return d;
  }

  /** Places the captions for this frame (call from update). */
  protected updateCaptions(): void {
    const ctx = this.ctx;
    if (!ctx || !this.captions.length) return;
    const now = performance.now();
    const dt = this.lastReal ? Math.min(0.2, (now - this.lastReal) / 1000) : 0;
    this.lastReal = now;
    const cam = ctx.camera;
    cam.updateMatrixWorld();
    const camPos = cam.getWorldPosition(this._cam);
    const H = ctx.renderer.domElement.clientHeight || 1080;
    const occ = this.occ;
    occ.length = 0;
    for (let i = 0; i < this.entrants.length; i++) {
      const r = (this.occPool[i] ??= { x0: 0, x1: 0, y0: 0, y1: 0, depth: 0 });
      if (robotRect(cam, this.entrants[i], r)) occ.push(r);
    }
    const st = this.captionStandard();
    // nearest lane in view for single captions
    let best = -1;
    let bestD = Infinity;
    const v = this._t;
    for (let i = 0; i < this.lanes.length; i++) {
      const d = this.captionAnchor(i, 1, camPos, v);
      v.project(cam);
      const inView = Math.abs(v.x) < 0.92 && Math.abs(v.y) < 0.92 && v.z < 1;
      if (inView && d < bestD) {
        bestD = d;
        best = i;
      }
    }
    for (const c of this.captions) {
      let shown = (c.line ? c.line.group.visible : true) && (!c.single || c.lane === best);
      // a caption floating right at the lens (its standard is out of the shot) is dropped
      if (shown && this.captionAnchor(c.lane, c.z, camPos, c.label.anchor) < 2.6) shown = false;
      c.label.enabled = shown;
      c.label.update(cam, H, occ, dt);
      if (!c.label.mesh.visible) continue;
      // set beside the standard, on its outer side, so the post and its scale stay in view
      const L = this.lanes[c.lane];
      const mid = this._r.set(st.x, L.position.y, c.z).project(cam).x;
      const ax = this._s.copy(c.label.anchor).project(cam).x;
      const right = this._r.set(1, 0, 0).applyQuaternion(cam.quaternion);
      const m = c.label.mesh;
      m.position.addScaledVector(right, (ax >= mid ? 1 : -1) * (m.scale.x * 0.5 + m.scale.y * 0.3));
      m.updateMatrixWorld();
    }
    // a clearance close to the WR height would print over the WR caption: stack them
    const up = this._p.set(0, 1, 0).applyQuaternion(cam.quaternion);
    for (const a of this.captions) {
      if (!a.single || !a.label.mesh.visible) continue;
      const ra = a.label.rect(cam);
      for (const b of this.captions) {
        if (b.single || b.lane !== a.lane || !b.label.mesh.visible) continue;
        const rb = b.label.rect(cam);
        if (rb.x0 >= ra.x1 || rb.x1 <= ra.x0) continue;
        const gap = 0.15 * (ra.y1 - ra.y0);
        const need = b.z >= a.z ? ra.y1 + gap - rb.y0 : rb.y1 - (ra.y0 - gap);
        if (need <= 0) continue;
        const ndcH = rb.y1 - rb.y0 || 1;
        const shift = (need / ndcH) * b.label.mesh.scale.y * (b.z >= a.z ? 1 : -1);
        b.label.mesh.position.addScaledVector(up, shift);
        b.label.mesh.updateMatrixWorld();
      }
    }
  }

  // -- shot plan ------------------------------------------------------------------------

  /** Broadcast time of the apex of the root body between two broadcast times. */
  protected apex(e: Entrant, Ta: number, Tb: number): { T: number; pos: Vec3 } {
    const v = new Vector3();
    let best = { T: Ta, z: -Infinity, pos: [0, 0, 0] as Vec3 };
    const steps = Math.max(2, Math.round((Tb - Ta) / 0.02));
    for (let i = 0; i <= steps; i++) {
      const T = Ta + ((Tb - Ta) * i) / steps;
      e.rootPosAt(T, v);
      if (v.z > best.z) best = { T, z: v.z, pos: [v.x, v.y, v.z] };
    }
    return { T: best.T, pos: best.pos };
  }

  /** Mark kinds that end the flight (landing / landing_mark), per event. */
  protected landingKinds = ['landing_mark', 'landing'];

  override shots(): ShotPlan {
    const km: KeyMoment[] = [{ T: 0, kind: 'start' }];
    const v = new Vector3();
    let end = 0;
    this.entrants.forEach((e, i) => {
      const marks = e.replay.header.marks;
      const take = marks.find((m) => m.kind === 'takeoff' || m.kind === 'release');
      const land = marks.find((m) => this.landingKinds.includes(m.kind));
      for (const m of marks) {
        const T = markTime(e, m);
        const kind = m.kind === 'landing_mark' ? 'landing' : m.kind === 'release' ? 'takeoff' : m.kind;
        const pos = m.pos ? (e.root.localToWorld(v.set(m.pos[0], m.pos[1], m.pos[2])).toArray() as Vec3) : undefined;
        km.push({ T, kind, entrant: i, pos });
      }
      if (take && land) {
        const a = this.apex(e, markTime(e, take), markTime(e, land));
        km.push({ T: a.T, kind: 'flight', entrant: i, pos: a.pos });
      }
      end = Math.max(end, e.span.end);
    });
    if (this.entrants.length) km.push({ T: Math.max(0, end - 0.6), kind: 'overview' });
    km.sort((a, b) => a.T - b.T);
    return { keyMoments: km, preferred: ['rail', 'follow', 'low_start', 'overhead', 'wide', 'orbit'], trackLength: this.actionRange() };
  }

  /** Lane-local x range where the action happens (rail cameras). */
  protected actionRange(): [number, number] {
    return [-1, 3];
  }

  override update(_T: number, _dt: number): void {
    if (this.night && this.ctx) this.night.update(this.ctx.scene, performance.now() / 1000);
    this.applyWetEnv();
  }

  private wetEnvFor: unknown = null;

  /**
   * Wet surfaces reflect the captured venue at a reduced share (`userData.wetEnv`), so a wet
   * patch shows the bright lamps as sharp highlights rather than a milky veil of the stands.
   */
  private applyWetEnv(): void {
    const env = this.ctx?.scene.environment ?? null;
    if (!env || env === this.wetEnvFor) return;
    this.wetEnvFor = env;
    for (const m of this.materials) {
      const k = m.userData.wetEnv as number | undefined;
      if (k === undefined) continue;
      const pm = m as Material & { envMap: unknown; envMapIntensity: number };
      pm.envMap = env;
      pm.envMapIntensity = k;
      m.needsUpdate = true;
    }
  }

  // -- establishing cameras ---------------------------------------------------------------

  /**
   * Framing of the establishing rigs: camera azimuth around the field (deg, 0 = +x, -90 =
   * the main stand), pitch below the horizon (deg), vertical lens (deg), share of the frame
   * width the lanes span, and where the field's centre sits (NDC y, negative = below centre).
   */
  protected establishing(rig: 'wide' | 'overhead'): { az: number; pitch: number; fov: number; span: number; y: number } {
    return rig === 'wide' ? { az: -112, pitch: 11, fov: 30, span: 0.72, y: -0.26 } : { az: -142, pitch: 34, fov: 34, span: 0.78, y: -0.08 };
  }

  private readonly _fit = { right: new Vector3(), up: new Vector3(), dir: new Vector3(), t: new Vector3(), v: new Vector3() };

  /**
   * Places `camera` looking along a fixed direction so the field of play spans `span` of the
   * frame width (or fits its height), centred horizontally with its centre at NDC `y`.
   */
  private fitField(camera: import('three/webgpu').PerspectiveCamera, o: { az: number; pitch: number; fov: number; span: number; y: number }, T: number): void {
    const r = this.boundsRect();
    const pts: Vector3[] = [];
    for (const x of [r.x0, r.x1]) for (const y of [r.y0, r.y1]) for (const z of [0, 1.6]) pts.push(new Vector3(x, y, z));
    const D = Math.PI / 180;
    // a slow drift keeps the locked-off wide alive
    const az = (o.az + 2.5 * Math.sin(T * 0.11)) * D;
    const p = o.pitch * D;
    const { right, up, dir, t, v } = this._fit;
    dir.set(-Math.cos(p) * Math.cos(az), -Math.cos(p) * Math.sin(az), -Math.sin(p));
    right.set(dir.y, -dir.x, 0).normalize();
    up.crossVectors(right, dir).normalize();
    const aspect = camera.aspect || 16 / 9;
    const tanV = Math.tan((o.fov * D) / 2);
    const tanH = tanV * aspect;
    t.set(0, 0, 0);
    for (const q of pts) t.add(q);
    t.divideScalar(pts.length);
    let R = 40;
    for (let it = 0; it < 10; it++) {
      let x0 = Infinity;
      let x1 = -Infinity;
      let y0 = Infinity;
      let y1 = -Infinity;
      for (const q of pts) {
        v.copy(q).sub(t).addScaledVector(dir, R);
        const z = Math.max(0.5, v.dot(dir));
        const nx = v.dot(right) / (z * tanH);
        const ny = v.dot(up) / (z * tanV);
        x0 = Math.min(x0, nx);
        x1 = Math.max(x1, nx);
        y0 = Math.min(y0, ny);
        y1 = Math.max(y1, ny);
      }
      const scale = Math.max((x1 - x0) / (2 * o.span), (y1 - y0) / 1.3, 0.05);
      t.addScaledVector(right, ((x0 + x1) / 2) * tanH * R).addScaledVector(up, ((y0 + y1) / 2 - o.y) * tanV * R);
      R *= 0.35 + 0.65 * scale;
    }
    camera.up.set(0, 0, 1);
    camera.position.copy(t).addScaledVector(dir, -R);
    camera.lookAt(v.copy(camera.position).add(dir));
    if (Math.abs(camera.fov - o.fov) > 1e-4) {
      camera.fov = o.fov;
      camera.updateProjectionMatrix();
    }
  }

  /** Director hook: the jumps place their own establishing cameras (wide, overhead). */
  cameraRig(rig: string, T: number, _dt: number, camera: import('three/webgpu').PerspectiveCamera): boolean {
    if ((rig !== 'wide' && rig !== 'overhead') || !this.lanes.length) return false;
    this.fitField(camera, this.establishing(rig), T);
    return true;
  }

  // -- props in front of the subject ----------------------------------------------------

  private readonly fadedProps = new Map<Mesh, Material | Material[]>();
  private readonly fadeClones = new Map<Material, Material>();
  private readonly _box = new Box3();
  private tallProps: { mesh: Mesh; box: Box3; parts: Mesh[] }[] | null = null;

  /**
   * Static dressing meshes that stand up off the ground (world boxes, built once), each with
   * the small parts mounted on it or at its foot (base plate, pads, bolts, pegs).
   */
  private collectTallProps(): { mesh: Mesh; box: Box3; parts: Mesh[] }[] {
    const all: { mesh: Mesh; box: Box3 }[] = [];
    this.dressing.updateMatrixWorld(true);
    for (const lane of this.lanes) {
      lane.traverse((o) => {
        const m = o as Mesh;
        if (!m.isMesh || !m.visible) return;
        const b = new Box3().setFromObject(m);
        if (!b.isEmpty()) all.push({ mesh: m, box: b });
      });
    }
    const out: { mesh: Mesh; box: Box3; parts: Mesh[] }[] = [];
    const foot = new Box3();
    for (const t of all) {
      const b = t.box;
      if (b.max.z <= 0.95 || b.max.z - b.min.z <= 0.3) continue;
      foot.copy(b).expandByVector(new Vector3(0.2, 0.2, 0));
      const parts = all
        .filter((a) => a !== t && Math.max(a.box.max.x - a.box.min.x, a.box.max.y - a.box.min.y) < 0.9)
        .filter((a) => a.box.min.x < foot.max.x && a.box.max.x > foot.min.x && a.box.min.y < foot.max.y && a.box.max.y > foot.min.y)
        .map((a) => a.mesh);
      out.push({ mesh: t.mesh, box: b, parts });
    }
    return out;
  }

  /** Unlit, dimmed clone of a prop material (shared per source material). */
  private fadeClone(src: Material): Material {
    let c = this.fadeClones.get(src);
    if (!c) {
      // unlit, dimmed body colour: no highlight survives to bloom through the glass
      const col = ((src as { color?: Color }).color ?? new Color('#9aa0a6')).clone().multiplyScalar(0.3);
      const g = new MeshBasicNodeMaterial({ color: col, transparent: true, depthWrite: false, opacity: 0.3 });
      g.side = src.side;
      g.name = 'jumps:faded-prop';
      c = g;
      this.fadeClones.set(src, c);
    }
    return c;
  }

  /**
   * The ghost materials of the field's tall hardware exist from the start, each drawn once
   * by a hidden twin of a prop that uses it, so the prewarm frame compiles their pipelines
   * instead of the first shot that looks through a standard.
   */
  private prepareFades(): void {
    this.tallProps ??= this.collectTallProps();
    const seen = new Set<Material>();
    for (const t of this.tallProps) {
      for (const m of [t.mesh, ...t.parts]) {
        const mats = Array.isArray(m.material) ? m.material : [m.material];
        for (const src of mats) {
          const clone = this.fadeClone(src);
          if (seen.has(clone)) continue;
          seen.add(clone);
          const twin = new Mesh(m.geometry, clone);
          twin.name = 'jumps:fade-warm';
          twin.userData.sharedGeometry = true;
          twin.visible = false;
          twin.position.set(0, 0, -50);
          twin.frustumCulled = false;
          this.dressing.add(twin);
        }
      }
    }
  }

  private readonly wantFade = new Set<Mesh>();
  private hideNow = new Set<Mesh>();
  private hideLast = new Set<Mesh>();

  /**
   * Director hook: the props between the camera and the subject. Low hardware (mats, plant
   * box, boards on the ground) stays solid, since a broadcast frame reads through it; tall
   * hardware (standards, boards on posts, flags) turns into a dim, unlit ghost instead of
   * the director's dither, which sparkles on bright metal under the bloom.
   */
  fadeOccluders(objs: Mesh[], amount: number): void {
    const want = this.wantFade;
    want.clear();
    if (amount > 0) {
      for (const m of objs) {
        this._box.setFromObject(m);
        if (this._box.max.z > 0.95) want.add(m);
      }
    }
    // hardware right at the lens (a standard the camera skims past) would fill the frame
    // with an out-of-focus blur: it is left out of the shot
    const cam = this.ctx?.camera;
    const hide = this.hideNow;
    hide.clear();
    if (cam) {
      this.tallProps ??= this.collectTallProps();
      const p = cam.getWorldPosition(this._cam);
      for (const t of this.tallProps) {
        if (t.box.distanceToPoint(p) >= 1.4) continue;
        hide.add(t.mesh);
        for (const m of t.parts) hide.add(m);
      }
    }
    for (const m of this.hideLast) if (!hide.has(m)) m.visible = true;
    for (const m of hide) m.visible = false;
    this.hideNow = this.hideLast;
    this.hideLast = hide;
    for (const [m, orig] of this.fadedProps) {
      if (want.has(m)) continue;
      m.material = orig;
      this.fadedProps.delete(m);
    }
    for (const m of want) {
      if (this.fadedProps.has(m)) continue;
      const orig = m.material as Material | Material[];
      this.fadedProps.set(m, orig);
      m.material = Array.isArray(orig) ? orig.map((x) => this.fadeClone(x)) : this.fadeClone(orig);
    }
  }

  override dispose(): void {
    this.ctx = null;
    this.fadeOccluders([], 0);
    this.tallProps = null;
    for (const c of this.fadeClones.values()) c.dispose();
    this.fadeClones.clear();
    this.captions = [];
    this.kit = null;
    this.night?.dispose();
    this.night = null;
    for (const d of this.disposables.splice(0)) d.dispose();
    for (const m of this.materials.splice(0)) m.dispose();
    this.dressing.traverse((o: Object3D) => {
      const mesh = o as Mesh;
      if (mesh.isMesh && mesh.userData.sharedGeometry !== true) mesh.geometry?.dispose();
    });
    this.lanes = [];
    this.header = null;
    this.ctx = null;
    super.dispose();
  }
}
