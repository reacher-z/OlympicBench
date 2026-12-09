// Virtual graphics for the end-of-event mark comparison (field events), shown only while the
// compare shot is on air:
//  - on the ground: a ring at every valid landing mark in the entrant's team colour (the best
//    valid mark in gold), a ray from where the attempt started, and a distance arc across the
//    sector (throws) or a distance line across the pit (long jump) at that mark's radius;
//    fouled attempts get a red cross and nothing else,
//  - on screen: an HTML tag per mark ("14.82 m  Reference" / "FOUL  Agent B"), projected
//    above the mark every frame, nudged apart so tags never overlap and slid clear of the
//    broadcast graphics; skipped when the event scene labels its marks itself.
// Vertical jumps (no landing marks) tag each crossbar with its cleared height instead.
// Results come from the recordings only (mark value, result.valid), never from geometry.
import {
  BoxGeometry,
  type Camera,
  Color,
  DoubleSide,
  Group,
  Mesh,
  MeshBasicNodeMaterial,
  RingGeometry,
  type Scene,
  Vector3,
} from 'three/webgpu';
import type { Analysis } from './analysis';

const GOLD = '#f2c14e';
const FOUL = '#e5484d';
const LIFT = 0.03;

export interface MarkInfo {
  /** entrant index */
  index: number;
  pos: Vector3;
  value?: number;
  valid: boolean;
  best: boolean;
  /** text on the tag */
  headline: string;
  name: string;
  color: string;
  /** the tag carries the name; in a crowd of landing marks only the top three valid marks do */
  full: boolean;
}

/** landing marks at which the tags shed their names (the standings panel carries them): the
 *  eight-thrower shot put and discus fields; the crossbar tags of the vertical jumps sit in a row */
const CROWD = 6;

function num(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

function fmt(v: number | undefined, unit: string): string {
  if (v === undefined) return '';
  return `${v.toFixed(2)} ${unit}`;
}

/** Every mark the comparison shows, from the recordings. */
export function compareMarks(an: Analysis, names: string[], colors: string[], unit = 'm'): MarkInfo[] {
  const out: MarkInfo[] = [];
  const valids = an.order.filter((i) => an.tracks[i].valid && an.tracks[i].score !== null);
  const best = valids.length ? valids[0] : -1;
  const top = new Set(valids.slice(0, 3));
  const named = (marks: MarkInfo[]) => {
    for (const m of marks) m.full = marks.length < CROWD || top.has(m.index);
    return marks;
  };
  if (an.kind === 'vjump') {
    for (const t of an.tracks) {
      const c = t.marks.find((m) => m.kind === 'clearance' && m.pos);
      const bar = c?.pos ?? null;
      const value = t.valid ? (t.score ?? c?.value) : undefined;
      const pos = bar ? bar.clone() : t.rootAt(t.T1, new Vector3()).setZ(1.0);
      out.push({
        index: t.index,
        pos,
        value,
        valid: t.valid,
        best: t.index === best,
        headline: t.valid ? fmt(value, unit) : 'FOUL',
        name: names[t.index] ?? `Lane ${t.index + 1}`,
        color: colors[t.index] ?? '#ffffff',
        full: true,
      });
    }
    return out;
  }
  for (const m of an.landingMarks()) {
    const t = an.tracks[m.index];
    out.push({
      index: m.index,
      pos: m.pos,
      value: m.value,
      valid: t.valid,
      best: m.index === best,
      headline: t.valid ? fmt(t.score ?? m.value, unit) : 'FOUL',
      name: names[m.index] ?? `Lane ${m.index + 1}`,
      color: colors[m.index] ?? '#ffffff',
      full: true,
    });
  }
  return named(out);
}

export interface ScreenRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export class MarkBoard {
  readonly group = new Group();
  readonly marks: MarkInfo[];
  private readonly rings: Mesh[] = [];
  private readonly crosses: Mesh[] = [];
  private readonly rays: { mesh: Mesh; len: number }[] = [];
  private readonly lines: { mesh: Mesh; len: number }[] = [];
  private readonly arcs: { mesh: Mesh; r: number }[] = [];
  private readonly geoms: (RingGeometry | BoxGeometry)[] = [];
  private readonly mats: MeshBasicNodeMaterial[] = [];
  private tags: HTMLElement[] = [];
  private tagLayer: HTMLElement | null = null;
  private readonly v = new Vector3();
  private shown = false;

  constructor(
    private readonly an: Analysis,
    colors: string[],
    names: string[] = [],
    unit = 'm',
    /** the scene draws the result labels itself: only the ground graphics here */
    private readonly sceneLabels = false,
  ) {
    this.group.name = 'director-mark-board';
    this.group.visible = false;
    this.group.renderOrder = 2;
    this.marks = compareMarks(an, names, colors, unit);
    if (an.kind === 'vjump') return;
    const ring = new RingGeometry(0.66, 1, 48);
    const bar = new BoxGeometry(1, 1, 1);
    this.geoms.push(ring, bar);
    const mat = (color: string, opacity: number) => {
      const m = new MeshBasicNodeMaterial({ color: new Color(color), side: DoubleSide, transparent: true, opacity, depthWrite: false });
      m.toneMapped = false;
      this.mats.push(m);
      return m;
    };
    for (const mk of this.marks) {
      const tr = an.tracks[mk.index];
      if (!mk.valid) {
        // fouled attempt: a red cross where it came down, no ray, no distance
        const m = mat(FOUL, 0.95);
        for (const a of [Math.PI / 4, -Math.PI / 4]) {
          const c = new Mesh(bar, m);
          c.position.set(mk.pos.x, mk.pos.y, LIFT);
          c.rotation.z = a;
          this.crosses.push(c);
          this.group.add(c);
        }
        continue;
      }
      const color = mk.best ? GOLD : mk.color;
      const rm = mat(color, 0.95);
      const r = new Mesh(ring, rm);
      r.position.set(mk.pos.x, mk.pos.y, LIFT);
      this.rings.push(r);
      this.group.add(r);
      const from = tr.rootAt(tr.takeoffT ?? tr.releaseT ?? tr.T0, new Vector3());
      const dx = mk.pos.x - from.x;
      const dy = mk.pos.y - from.y;
      const len = Math.hypot(dx, dy);
      if (len >= 0.3) {
        const ray = new Mesh(bar, mat(color, 0.5));
        ray.position.set((mk.pos.x + from.x) / 2, (mk.pos.y + from.y) / 2, LIFT * 0.6);
        ray.rotation.z = Math.atan2(dy, dx);
        this.rays.push({ mesh: ray, len });
        this.group.add(ray);
      }
      this.addDistanceGraphic(mk, color, mat);
    }
    this.scaleTo(10);
  }

  /** Distance arc across the sector (throws) or a line across the pit (long jump). */
  private addDistanceGraphic(mk: MarkInfo, color: string, mat: (c: string, o: number) => MeshBasicNodeMaterial): void {
    const tr = this.an.tracks[mk.index];
    const ph = tr.physics;
    const M = tr.laneMatrix;
    const v = mk.value;
    if (v === undefined) return;
    const half = num(ph.sector_half_angle_deg);
    if (this.an.kind === 'throw' && half !== undefined) {
      const R = num(ph.throwing_arc_radius);
      const foul = num(ph.foul_line_x) ?? 0;
      const center = R !== undefined ? new Vector3(foul - R, 0, 0) : new Vector3(0, 0, 0);
      const radius = R !== undefined ? R + v : (num(ph.circle_radius) ?? 0) + v;
      if (radius < 0.5) return;
      const ha = (half * Math.PI) / 180;
      const w = Math.max(0.05, radius * 0.006);
      const g = new RingGeometry(radius - w, radius + w, 64, 1, -ha, 2 * ha);
      this.geoms.push(g);
      const arc = new Mesh(g, mat(color, 0.7));
      center.applyMatrix4(M);
      arc.position.set(center.x, center.y, LIFT * 0.8);
      // lane heading: the recording's +x axis in the world
      const ax = new Vector3(1, 0, 0).transformDirection(M);
      arc.rotation.z = Math.atan2(ax.y, ax.x);
      this.arcs.push({ mesh: arc, r: radius });
      this.group.add(arc);
      return;
    }
    const pit = Array.isArray(ph.pit) ? (ph.pit as number[]) : null;
    if (this.an.kind === 'hjump' && pit && pit.length >= 4) {
      const x0 = num(ph.takeoff_line_x) ?? 0;
      const a = new Vector3(x0 + v, pit[2], 0).applyMatrix4(M);
      const b = new Vector3(x0 + v, pit[3], 0).applyMatrix4(M);
      const line = new Mesh(this.geoms[1], mat(color, 0.8));
      line.position.set((a.x + b.x) / 2, (a.y + b.y) / 2, LIFT * 0.8);
      line.rotation.z = Math.atan2(b.y - a.y, b.x - a.x);
      this.lines.push({ mesh: line, len: a.distanceTo(b) });
      this.group.add(line);
    }
  }

  get count(): number {
    return this.rings.length + this.crosses.length / 2;
  }

  attach(scene: Scene | null | undefined, tagParent?: HTMLElement | null): void {
    if (scene && this.group.parent !== scene) scene.add(this.group);
    if (!this.sceneLabels && tagParent && typeof document !== 'undefined' && typeof document.createElement === 'function' && !this.tagLayer) {
      const layer = document.createElement('div');
      layer.className = 'oly-mark-tags';
      Object.assign(layer.style, { position: 'absolute', inset: '0', pointerEvents: 'none', overflow: 'hidden', zIndex: '1', display: 'none' });
      for (const mk of this.marks) {
        const t = document.createElement('div');
        t.className = 'oly-mark-tag';
        Object.assign(t.style, {
          position: 'absolute',
          left: '0',
          top: '0',
          display: 'flex',
          alignItems: 'stretch',
          whiteSpace: 'nowrap',
          font: '600 15px/1 var(--ob-display, "Barlow Condensed"), "Oswald", "Arial Narrow", system-ui, sans-serif',
          letterSpacing: '0.04em',
          textTransform: 'uppercase',
          color: '#fff',
          background: 'rgba(10, 13, 20, 0.82)',
          boxShadow: '0 3px 14px rgba(0,0,0,0.45)',
          borderRadius: '2px',
          overflow: 'hidden',
          willChange: 'transform',
        });
        const swatch = document.createElement('span');
        Object.assign(swatch.style, { width: '5px', background: mk.valid ? (mk.best ? GOLD : mk.color) : FOUL });
        const head = document.createElement('b');
        head.textContent = mk.headline;
        Object.assign(head.style, {
          padding: '6px 8px 5px 8px',
          fontWeight: '800',
          fontSize: '17px',
          color: mk.valid ? (mk.best ? '#16120a' : '#fff') : '#fff',
          background: mk.valid ? (mk.best ? GOLD : 'transparent') : FOUL,
        });
        const name = document.createElement('span');
        name.textContent = mk.name;
        Object.assign(name.style, { padding: '7px 10px 5px 6px', opacity: '0.92' });
        if (mk.full) t.append(swatch, head, name);
        else t.append(swatch, head);
        layer.append(t);
        this.tags.push(t);
      }
      tagParent.append(layer);
      this.tagLayer = layer;
    }
  }

  /**
   * Shows or hides the board. `camera` sizes the ground graphics (rings ~2.4% of the frame) and
   * places the screen tags; `width/height` are the canvas size in CSS pixels.
   */
  update(visible: boolean, camera: Camera | number, width = 0, height = 0, blockers: readonly ScreenRect[] = [], tags = true): void {
    const has = this.marks.length > 0;
    this.group.visible = visible && has && this.an.kind !== 'vjump';
    const cam = typeof camera === 'number' ? null : camera;
    if (this.group.visible) this.scaleTo(cam ? this.frameHeightAt(cam) : (camera as number));
    const showTags = tags && visible && has && !!cam && width > 0 && !!this.tagLayer;
    if (this.tagLayer && showTags !== this.shown) this.tagLayer.style.display = showTags ? 'block' : 'none';
    this.shown = showTags;
    if (showTags) this.placeTags(cam!, width, height, blockers);
  }

  /** World height of the frame at the board's centre for a perspective camera. */
  private frameHeightAt(cam: Camera): number {
    const pc = cam as Camera & { fov?: number };
    const c = this.v.set(0, 0, 0);
    for (const m of this.marks) c.add(m.pos);
    c.divideScalar(Math.max(1, this.marks.length));
    const d = c.distanceTo(cam.position);
    const fov = pc.fov ?? 40;
    return 2 * d * Math.tan((fov * Math.PI) / 360);
  }

  private placeTags(cam: Camera, w: number, h: number, blockers: readonly ScreenRect[]): void {
    cam.updateMatrixWorld();
    const boxes: { i: number; x: number; y: number; w: number; h: number }[] = [];
    this.marks.forEach((mk, i) => {
      const p = this.v.copy(mk.pos);
      p.z += this.an.kind === 'vjump' ? 0.28 : 0.05;
      p.project(cam);
      const tag = this.tags[i];
      if (p.z > 1 || Math.abs(p.x) > 1.2 || Math.abs(p.y) > 1.2) {
        tag.style.visibility = 'hidden';
        return;
      }
      tag.style.visibility = 'visible';
      const tw = tag.offsetWidth || 150;
      const th = tag.offsetHeight || 28;
      const sx = ((p.x + 1) / 2) * w;
      const sy = ((1 - p.y) / 2) * h;
      boxes.push({ i, x: sx - tw / 2, y: sy - th - 18, w: tw, h: th });
    });
    // nudge overlapping tags upward, nearest-to-camera (lowest on screen) first
    boxes.sort((a, b) => b.y - a.y);
    for (let k = 0; k < boxes.length; k++) {
      for (let guard = 0; guard < 12; guard++) {
        const b = boxes[k];
        const hit = boxes.slice(0, k).find((o) => b.x < o.x + o.w + 6 && o.x < b.x + b.w + 6 && b.y < o.y + o.h + 4 && o.y < b.y + b.h + 4);
        if (!hit) break;
        b.y = hit.y - b.h - 6;
      }
    }
    // clear of the broadcast graphics (bugs, standings, lower third, results board): a tag
    // that lands on one slides sideways, else drops below its mark; hidden when nothing fits
    const placed: ScreenRect[] = [];
    const hit = (r: ScreenRect) =>
      blockers.some((o) => r.x0 < o.x1 + 6 && o.x0 < r.x1 + 6 && r.y0 < o.y1 + 4 && o.y0 < r.y1 + 4) ||
      placed.some((o) => r.x0 < o.x1 + 4 && o.x0 < r.x1 + 4 && r.y0 < o.y1 + 3 && o.y0 < r.y1 + 3);
    for (const b of boxes) {
      const at = (x: number, y: number): ScreenRect => {
        const cx = Math.min(Math.max(8, x), w - b.w - 8);
        const cy = Math.min(Math.max(8, y), h - b.h - 8);
        return { x0: cx, y0: cy, x1: cx + b.w, y1: cy + b.h };
      };
      const below = b.y + b.h + 36;
      const tries = [at(b.x, b.y), at(b.x, below)];
      for (const dx of [0.6, -0.6, 1.2, -1.2]) tries.push(at(b.x + dx * b.w, b.y), at(b.x + dx * b.w, below));
      const r = tries.find((t) => !hit(t));
      const tag = this.tags[b.i];
      if (!r) {
        tag.style.visibility = 'hidden';
        continue;
      }
      placed.push(r);
      tag.style.transform = `translate(${r.x0.toFixed(1)}px, ${r.y0.toFixed(1)}px)`;
    }
  }

  private scaleTo(frameH: number): void {
    const r = Math.max(0.3, 0.024 * frameH);
    for (const ring of this.rings) ring.scale.set(r, r, 1);
    const cl = Math.max(0.5, 0.05 * frameH);
    const cw = Math.max(0.08, 0.007 * frameH);
    for (const c of this.crosses) c.scale.set(cl, cw, 0.01);
    const w = Math.max(0.05, 0.004 * frameH);
    for (const { mesh, len } of this.rays) mesh.scale.set(len, w, 0.01);
    for (const { mesh, len } of this.lines) mesh.scale.set(len, w * 1.6, 0.01);
  }

  dispose(): void {
    this.group.removeFromParent();
    this.geoms.forEach((g) => g.dispose());
    this.mats.forEach((m) => m.dispose());
    this.tagLayer?.remove();
    this.tagLayer = null;
    this.tags = [];
  }
}
