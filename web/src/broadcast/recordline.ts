// Virtual record line: the best score on the bench for this event, laid on the field of
// play in 3D so the robots run over it (depth-tested ground strips under every lane, gold,
// unlit and not tone-mapped so bloom picks it up). Races get a pacer line moving at record
// pace; jumps and throws get a fixed line (or arc, for circle events) at the record
// distance. Only the label plate is HTML: it hangs off the far end of the line and slides
// along it, or flips below, to stay clear of every robot and graphic on screen.
import {
  AdditiveBlending,
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  Group,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  type PerspectiveCamera,
  type Scene,
  Vector3,
} from 'three/webgpu';
import { abs, color, float, oneMinus, pow, smoothstep, uniform, uv } from 'three/tsl';
import type { BroadcastData } from './data';
import { TIMING } from './data';
import { h, setStyle, setText, toggle } from './dom';
import { type Gfx, type GfxFrame, type Rect, overlapArea, show } from './gfx';
import { formatValue, rootXAt } from './model';

function num(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

type Mode = 'pace' | 'line' | 'arc';

/** Pacer timing (broadcast s): hidden off the blocks, faded out after the record time. */
export const PACE = { showAt: 1.5, fadeIn: 0.3, linger: 1.2, fadeOut: 0.4, holderGap: 0.5, holderFade: 0.4 };

/** half-widths (m): a 7 cm painted-looking core and a soft 50 cm halo */
const CORE_HALF = 0.035;
const GLOW_HALF = 0.25;
/** label stem length (CSS px at 1080p, scaled by the unit) */
const LIFT = 40;

/** Triangle strip along a lane-local XY polyline at height z; uv.x runs 0..1 across. */
export function stripGeometry(pts: readonly [number, number][], half: number, z: number): BufferGeometry {
  const n = pts.length;
  const pos = new Float32Array(n * 6);
  const uvs = new Float32Array(n * 4);
  let along = 0;
  for (let i = 0; i < n; i++) {
    const a = pts[Math.max(0, i - 1)];
    const b = pts[Math.min(n - 1, i + 1)];
    let tx = b[0] - a[0];
    let ty = b[1] - a[1];
    const len = Math.hypot(tx, ty) || 1;
    tx /= len;
    ty /= len;
    const [x, y] = pts[i];
    if (i > 0) along += Math.hypot(x - pts[i - 1][0], y - pts[i - 1][1]);
    pos.set([x - ty * half, y + tx * half, z, x + ty * half, y - tx * half, z], i * 6);
    uvs.set([0, along, 1, along], i * 4);
  }
  const index: number[] = [];
  for (let i = 0; i < n - 1; i++) {
    const k = i * 2;
    index.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(pos, 3));
  g.setAttribute('uv', new BufferAttribute(uvs, 2));
  g.setIndex(index);
  g.computeBoundingSphere();
  return g;
}

export class RecordLine implements Gfx {
  readonly el: HTMLDivElement;
  private readonly plate: HTMLDivElement;
  private readonly stem = h('div', 'ob-rec-stem');
  private readonly dot = h('div', 'ob-rec-dot');
  private readonly value = h('b', null, '');
  private readonly mode: Mode | null;
  /** lane-local polyline of the line (pace: at x = 0, moved per frame) */
  private readonly poly: [number, number][] = [];
  private readonly z: number;
  private readonly group = new Group();
  private readonly meshes: Mesh[] = [];
  private readonly opacity = uniform(1);
  private readonly geoms: BufferGeometry[] = [];
  private readonly mats: MeshBasicNodeMaterial[] = [];
  /** entrant index of the record holder's own replay, when it is on stage */
  private readonly holder: number;
  private plateW = 0;
  private plateH = 0;
  private measuredAt = -1;
  private readonly v = new Vector3();
  private readonly c = new Vector3();
  private readonly m = new Matrix4();
  private readonly shift = new Matrix4();
  private readonly cands: { x: number; y: number; d: number }[] = [];
  private readonly robots: Rect[] = [];

  constructor(
    private readonly d: BroadcastData,
    scene: Scene | null,
  ) {
    const p = d.physics;
    if (!d.record || !d.entrants.length || d.discipline === 'height') this.mode = null;
    else if (d.discipline === 'race') this.mode = d.course && d.eventId !== 'triathlon' ? 'pace' : null;
    else this.mode = num(p.circle_radius) !== undefined ? 'arc' : 'line';
    const water = num(p.water_z);
    this.z = water !== undefined ? water + 0.012 : 0.006;
    const rec = d.record;
    this.holder = rec
      ? d.entrants.findIndex((e) => e.replay.header.agent.id === rec.entry.agent_id && e.replay.header.seed === rec.entry.seed)
      : -1;
    const v = rec ? formatValue(rec.value, d.unit) : null;
    setText(this.value, v ? `${v.num} ${v.unit}` : '');
    this.plate = h('div', 'ob-rec-plate', h('span', 'ob-rec-key', 'Bench record'), this.value, h('small', null, rec ? rec.holder : ''));
    this.el = h('div', 'ob-rec', this.stem, this.dot, this.plate);
    if (this.mode && rec) {
      this.buildPolyline(rec.value);
      if (scene) this.buildMeshes(scene);
    }
  }

  private buildPolyline(rec: number): void {
    const p = this.d.physics;
    const pts = this.poly;
    if (this.mode === 'pace') {
      const hw = num(p.lane_half_width) ?? (num(p.lane_width) ?? 1.22) / 2;
      pts.push([0, -hw], [0, hw]);
    } else if (this.mode === 'arc') {
      const R = rec + (num(p.circle_radius) ?? 0);
      let half = ((num(p.sector_half_angle_deg) ?? 17.5) * Math.PI) / 180;
      // side-by-side sectors: keep each lane's arc inside its own lane so they read as one line
      const es = this.d.entrants;
      if (es.length >= 2) {
        const spacing = es[0].root.position.distanceTo(es[1].root.position);
        if (spacing > 0.5) half = Math.min(half, Math.asin(Math.min(1, (spacing * 0.47) / R)));
      }
      for (let k = 0; k <= 40; k++) {
        const a = -half + (2 * half * k) / 40;
        pts.push([R * Math.cos(a), R * Math.sin(a)]);
      }
    } else {
      const x = (num(p.takeoff_line_x) ?? num(p.foul_line_x) ?? 0) + rec;
      const pit = Array.isArray(p.pit) ? (p.pit as number[]) : null;
      let y0 = -1.2;
      let y1 = 1.2;
      if (pit && pit.length >= 4) {
        y0 = pit[2];
        y1 = pit[3];
      } else if (num(p.sector_half_angle_deg) !== undefined) {
        const w = Math.min(3, Math.max(0.8, x * Math.tan(((num(p.sector_half_angle_deg) ?? 15) * Math.PI) / 180)));
        y0 = -w;
        y1 = w;
      }
      pts.push([x, y0], [x, y1]);
    }
  }

  private buildMeshes(scene: Scene): void {
    const edge = abs(uv().x.mul(2).sub(1));
    const core = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: DoubleSide });
    core.colorNode = color(0xffc23a);
    core.opacityNode = oneMinus(smoothstep(float(0.6), float(1), edge)).mul(this.opacity);
    // halo: a tinted wash (reads on pale sand) plus an additive bloom-feeding glow (reads at night)
    const wash = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: DoubleSide });
    wash.colorNode = color(0xf0a020);
    wash.opacityNode = pow(oneMinus(edge), float(3)).mul(0.32).mul(this.opacity);
    const glow = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: DoubleSide, blending: AdditiveBlending });
    glow.colorNode = color(0xffaa2e);
    glow.opacityNode = pow(oneMinus(edge), float(2.4)).mul(0.45).mul(this.opacity);
    for (const mat of [core, wash, glow]) {
      mat.toneMapped = false;
      mat.polygonOffset = true;
      mat.polygonOffsetFactor = -1;
      mat.polygonOffsetUnits = -1;
      this.mats.push(mat);
    }
    const coreGeom = stripGeometry(this.poly, CORE_HALF, this.z);
    const glowGeom = stripGeometry(this.poly, GLOW_HALF, this.z - 0.001);
    this.geoms.push(coreGeom, glowGeom);
    for (let i = 0; i < this.d.entrants.length; i++) {
      for (const [g, mat, order] of [
        [glowGeom, wash, 1],
        [glowGeom, glow, 2],
        [coreGeom, core, 3],
      ] as const) {
        const mesh = new Mesh(g, mat);
        mesh.name = `bench-record-line:${i}`;
        mesh.matrixAutoUpdate = false;
        // posed from the lane root each frame (the group sits at the scene origin)
        mesh.matrixWorldAutoUpdate = false;
        mesh.renderOrder = order;
        mesh.frustumCulled = false;
        mesh.castShadow = false;
        mesh.receiveShadow = false;
        mesh.userData.lane = i;
        this.meshes.push(mesh);
        this.group.add(mesh);
      }
    }
    this.group.name = 'bench-record-line';
    this.group.visible = false;
    scene.add(this.group);
  }

  /** Lane-local x offset of the line at T (pace mode), and its opacity 0..1. */
  state(T: number): { x: number; alpha: number } {
    const d = this.d;
    if (!this.mode || !d.record || T >= d.resultsT) return { x: 0, alpha: 0 };
    if (this.mode !== 'pace') return { x: 0, alpha: T >= TIMING.lineupOut ? 1 : 0 };
    const rec = d.record.value;
    const c = d.course!;
    const x = c.start + (c.finish - c.start) * Math.min(1, Math.max(0, T) / rec);
    const clamp01 = (u: number) => Math.min(1, Math.max(0, u));
    let alpha = clamp01((T - PACE.showAt) / PACE.fadeIn) * clamp01((rec + PACE.linger - T) / PACE.fadeOut);
    if (alpha > 0 && this.holder >= 0) {
      const e = d.entrants[this.holder];
      const hx = rootXAt(e.replay, T + d.facts[this.holder].anchor);
      alpha *= clamp01((Math.abs(x - hx) - PACE.holderGap) / PACE.holderFade);
    }
    return { x, alpha };
  }

  update(f: GfxFrame): void {
    const cam = f.camera;
    const { x, alpha } = this.state(f.T);
    this.opacity.value = alpha;
    const on = alpha > 0.01 && !!cam;
    this.group.visible = on;
    // during the mark comparison the record holder's own tag carries the mark: the line
    // stays on the ground, its plate leaves
    if (!on || !cam || f.marks) {
      show(this.el, false);
      return;
    }
    this.cands.length = 0;
    const ends = this.mode === 'arc' ? [0, Math.floor(this.poly.length / 2), this.poly.length - 1] : [0, 1];
    cam.updateMatrixWorld();
    for (let i = 0; i < this.d.entrants.length; i++) {
      const root = this.d.entrants[i].root;
      root.updateMatrixWorld();
      // an event may pin the lane frame while its robot moves on past its recording
      const lane = root.userData.laneFrame as Matrix4 | undefined;
      this.m.copy(lane ?? root.matrixWorld);
      if (this.mode === 'pace') this.m.multiply(this.shift.makeTranslation(x, 0, 0));
      for (const mesh of this.meshes) {
        if (mesh.userData.lane !== i) continue;
        mesh.matrix.copy(this.m);
        mesh.matrixWorld.copy(this.m);
      }
      const pts = this.mode === 'arc' ? ends.map((k) => this.poly[k]) : [this.poly[0], lerp2(this.poly[0], this.poly[1], 0.5), this.poly[1]];
      for (const [px, py] of pts) this.candidate(px, py, cam, f);
    }
    this.placeLabel(f, alpha);
  }

  private candidate(px: number, py: number, cam: PerspectiveCamera, f: GfxFrame): void {
    this.v.set(px, py, this.z).applyMatrix4(this.m);
    const dist = this.v.distanceTo(cam.position);
    if (-this.c.copy(this.v).applyMatrix4(cam.matrixWorldInverse).z <= cam.near) return;
    this.v.project(cam);
    const x = ((this.v.x + 1) / 2) * f.width;
    const y = ((1 - this.v.y) / 2) * f.height;
    if (x < 0 || x > f.width || y < 0 || y > f.height) return;
    this.cands.push({ x, y, d: dist });
  }

  /** Far end of the line first; above, then below; first spot clear of robots and graphics. */
  private placeLabel(f: GfxFrame, alpha: number): void {
    if (!this.cands.length || alpha < 0.3) {
      show(this.el, false);
      return;
    }
    if (this.measuredAt !== f.layout || !this.plateW) {
      this.plateW = this.plate.offsetWidth;
      this.plateH = this.plate.offsetHeight;
      if (this.plateW) this.measuredAt = f.layout;
    }
    const W = f.width;
    const H = f.height;
    const u = Math.max(0.5, Math.min(W / 1920, H / 1080));
    const lift = LIFT * u;
    // title-safe; side boards, bugs, lower third and name tags arrive as obstacles
    const safe: Rect = { x0: W * 0.05, y0: H * 0.05, x1: W * 0.95, y1: Math.min(H * 0.95, H - f.dock - 10) };
    const robots = this.robots;
    robots.length = 0;
    for (const s of f.screens) if (s.visible) robots.push(s.box);
    this.cands.sort((a, b) => b.d - a.d);
    const best = placePlate(this.cands, this.plateW, this.plateH, lift, safe, robots, f.obstacles);
    if (!best) {
      show(this.el, false);
      return;
    }
    show(this.el, true);
    const { r, ax, ay, above } = best;
    setStyle(this.plate, 'transform', `translate(${r.x0.toFixed(1)}px, ${r.y0.toFixed(1)}px)`);
    const top = above ? r.y1 : ay;
    const len = above ? ay - r.y1 : r.y0 - ay;
    setStyle(this.stem, 'transform', `translate(${ax.toFixed(1)}px, ${top.toFixed(1)}px) scaleY(${Math.max(0, len).toFixed(1)})`);
    setStyle(this.dot, 'transform', `translate(${ax.toFixed(1)}px, ${ay.toFixed(1)}px)`);
    toggle(this.el, 'ob-rec--below', !above);
    toggle(this.el, 'ob-rec--pace', this.mode === 'pace');
  }

  dispose(): void {
    this.group.removeFromParent();
    this.geoms.forEach((g) => g.dispose());
    this.mats.forEach((m) => m.dispose());
  }
}

/** A robot may hide at most this share of the plate before the plate steps off air. */
export const PLATE_MAX_COVER = 0.12;

export interface PlateSpot {
  r: Rect;
  ax: number;
  ay: number;
  above: boolean;
}

/**
 * Where the record plate hangs this frame: candidates (points along the line, far end first),
 * above then below each. Other graphics and the title-safe edge are hard limits; robots are
 * soft, and the least covered spot wins. Null (plate off, line stays) when every spot sits on
 * a graphic or a robot would hide more than PLATE_MAX_COVER of it, so the plate never covers
 * the hero on a small screen.
 */
export function placePlate(
  cands: readonly { x: number; y: number; d: number }[],
  w: number,
  hgt: number,
  lift: number,
  safe: Rect,
  robots: readonly Rect[],
  obstacles: readonly Rect[],
): PlateSpot | null {
  let best: PlateSpot | null = null;
  let bestScore = Infinity;
  for (const c of cands) {
    for (const above of [true, false]) {
      const x0 = Math.min(Math.max(c.x - w / 2, safe.x0), safe.x1 - w);
      const y0 = above ? c.y - lift - hgt : c.y + lift;
      const r: Rect = { x0, y0, x1: x0 + w, y1: y0 + hgt };
      let score = 0;
      for (const b of robots) score += overlapArea(r, b);
      for (const b of obstacles) if (overlapArea(r, b) > 0) score += 1e7;
      if (r.y0 < safe.y0 || r.y1 > safe.y1) score += 1e7;
      if (score < bestScore) {
        bestScore = score;
        best = { r, ax: c.x, ay: c.y, above };
      }
      if (score === 0) return best;
    }
  }
  if (!best || bestScore >= 1e7 || bestScore > PLATE_MAX_COVER * w * hgt) return null;
  return best;
}

function lerp2(a: [number, number], b: [number, number], t: number): [number, number] {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}
