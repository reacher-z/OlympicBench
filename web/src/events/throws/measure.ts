// Measurement graphics that appear when an implement lands, in the entrant's team colour:
// a glowing line across the sector at the measured distance (an arc around the circle
// centre for circle events, a straight line x = d for the javelin, matching how the
// physics measures), a dashed tape from the rim / foul line to the mark, a marker peg with
// a flag, and a floating broadcast label with the value from the header (never recomputed).
// Invalid attempts get a red FOUL label with the reason; when the mark lies inside the
// cage (or there is no mark at all) the label stands just in front of the circle.
// Labels are sized in screen pixels, drawn over the scene, and decluttered by the scene.
import {
  Color,
  ConeGeometry,
  CylinderGeometry,
  Group,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  type PerspectiveCamera,
  PlaneGeometry,
  type UniformNode,
  Vector3,
} from 'three/webgpu';
import type { Flight } from './flight';
import { STRIP_GAP, laneArc, lineHalfWidth } from './flight';
import { glowMaterial } from './materials';
import { LabelDom, type LabelLayer } from './labels';
import { RibbonBuilder } from './ribbon';

const FOUL_RED = '#ff4b3e';
/** label width / height (full label and lane chip) */
export const LABEL_ASPECT = 3.3;
export const CHIP_ASPECT = 2.3;
/** chip height relative to the full label */
export const CHIP_SCALE = 0.56;

/** Broadcast wording for the benchmark's foul codes. */
const FOUL_TEXT: Record<string, string> = {
  CIRCLE_FALL_FOUL: 'LEFT CIRCLE',
  SECTOR_FOUL: 'OUT OF SECTOR',
  NO_RELEASE: 'NO THROW',
};

export function foulText(code: string | null): string {
  if (!code) return '';
  return FOUL_TEXT[code] ?? code.replace(/_FOUL$/, '').replace(/_/g, ' ').toUpperCase();
}

export interface MeasureInput {
  flight: Flight;
  laneY: number;
  /** strip half width (Infinity for a single lane) */
  halfW: number;
  color: string;
  name: string;
  lane: number;
  /** circle radius, or null for the javelin (distance = x) */
  circleR: number | null;
  /** cage post radius (0 = no cage): foul marks inside it move the label out front */
  cageR: number;
  sectorHalf: number;
  labelHeight: number;
  /** replay time the graphic appears (landing, or the foul call when nothing landed) */
  showAt: number;
  /** DOM layer the floating label joins */
  layer?: LabelLayer | null;
}

/** Screen rectangle of a label in CSS pixels (y down), used by the scene's declutter pass. */
export interface LabelRect {
  measure: Measure;
  x: number;
  y: number;
  w: number;
  h: number;
  priority: number;
  /** compact chip (a lane not featured): dropped rather than stacked when it collides */
  compact: boolean;
}

const _p = new Vector3();
const _a = new Vector3();

export class Measure {
  readonly group = new Group();
  private readonly glow: MeshBasicNodeMaterial;
  private readonly tapeMat: MeshBasicNodeMaterial;
  private readonly ringMat: MeshBasicNodeMaterial;
  private rippleMat: MeshBasicNodeMaterial | null = null;
  private ripple: Mesh | null = null;
  /** DOM label (null without a document, e.g. in tests) */
  private readonly dom: LabelDom | null = null;
  private readonly flag: Group | null = null;
  /** the judge's red flag (fouls) */
  private judge: Group | null = null;
  /** foot of the label stem (landing mark, or in front of the circle) */
  readonly anchor = new Vector3();
  /** label bottom-centre before decluttering */
  private readonly base = new Vector3();
  /** this frame's label box (CSS px, canvas space) before decluttering, and the peg top */
  private readonly box = { x: 0, y: 0, w: 0, h: 0, px: 0, py: 0, peg: false, opacity: 0 };
  /** canvas origin in the label layer (CSS px) */
  private ox = 0;
  private oy = 0;
  readonly foul: boolean;
  /** the label stands away from the mark (foul inside the cage, or no mark) */
  readonly moved: boolean;
  visible = false;
  /** ground graphics (measurement line, tape, ring): the director draws its own while comparing */
  private readonly graphics: Mesh[] = [];
  /** the distance arc / line and the tape (dropped where they would cross a featured sector) */
  private readonly arcs: Mesh[] = [];
  /** world xy points along the distance arc and the tape (crossing tests) */
  readonly samples: [number, number][] = [];
  /** the distance arc and tape are drawn (false while they would cross the featured sector) */
  private arcOn = true;
  /** strength of the distance arc and tape (1 = featured lane, lower for the others) */
  private emphasis = 1;

  constructor(private readonly m: MeasureInput) {
    const L = m.flight.landing;
    const lp = L?.pos ?? null;
    this.foul = !m.flight.valid;
    const color = this.foul ? FOUL_RED : m.color;
    this.group.name = 'throws:measure';
    this.glow = glowMaterial(color, 3.6);
    this.tapeMat = glowMaterial('#ffffff', 1.0);
    this.ringMat = glowMaterial(color, 4.5);
    const oy = m.laneY;
    const z = 0.006;
    if (lp && !this.foul) {
      const line = new RibbonBuilder();
      if (m.circleR !== null) {
        const r = Math.hypot(lp[0], lp[1]);
        const a = Math.atan2(lp[1], lp[0]);
        // across the lane's own strip, and through the mark itself (a flight that drifted
        // toward a neighbour is still measured on its own arc, on that side only)
        const [lo, hi] = laneArc(r, m.sectorHalf, m.halfW, a);
        line.arc(0, oy, r, lo, hi, 0.07, [1, 1, 1, 1], z);
        for (let k = 0; k <= 16; k++) {
          const u = lo + ((hi - lo) * k) / 16;
          this.samples.push([r * Math.cos(u), oy + r * Math.sin(u)]);
        }
        const rim = m.circleR;
        const tape = new RibbonBuilder().dashed(
          [rim * Math.cos(a), oy + rim * Math.sin(a)],
          [lp[0], lp[1] + oy],
          0.16,
          0.08,
          0.022,
          [1, 1, 1, 0.9],
          z,
        );
        this.group.add(this.arcMesh(tape, this.tapeMat));
        for (let k = 0; k <= 8; k++) this.samples.push([(rim + ((r - rim) * k) / 8) * Math.cos(a), oy + (rim + ((r - rim) * k) / 8) * Math.sin(a)]);
      } else {
        const hw = lineHalfWidth(lp[0], m.sectorHalf, Number.isFinite(m.halfW) ? Math.max(0.05, m.halfW - STRIP_GAP) : m.halfW);
        const y0 = Math.min(-hw, lp[1] - 0.25);
        const y1 = Math.max(hw, lp[1] + 0.25);
        line.segment([lp[0], oy + y0], [lp[0], oy + y1], 0.07, [1, 1, 1, 1], z);
        const tape = new RibbonBuilder().dashed([0, lp[1] + oy], [lp[0], lp[1] + oy], 0.16, 0.08, 0.022, [1, 1, 1, 0.9], z);
        this.group.add(this.arcMesh(tape, this.tapeMat));
        for (let k = 0; k <= 8; k++) {
          this.samples.push([lp[0], oy + y0 + ((y1 - y0) * k) / 8]);
          this.samples.push([(lp[0] * k) / 8, oy + lp[1]]);
        }
      }
      this.group.add(this.arcMesh(line, this.glow));
    }
    if (lp) {
      // marker ring and peg with a small flag
      const ring = this.mesh(new RibbonBuilder().arc(lp[0], lp[1] + oy, 0.2, 0, Math.PI * 2, 0.045, [1, 1, 1, 1], z + 0.0005), this.ringMat);
      this.group.add(ring);
      // impact ripple: a unit ring scaled out from the mark over the first second
      this.rippleMat = glowMaterial(color, 5.5);
      this.ripple = new Mesh(new RibbonBuilder().arc(0, 0, 1, 0, Math.PI * 2, 0.05, [1, 1, 1, 1], 0).build(), this.rippleMat);
      this.ripple.position.set(lp[0], lp[1] + oy, z + 0.001);
      this.ripple.renderOrder = 4;
      this.graphics.push(this.ripple);
      this.group.add(this.ripple);
      this.flag = new Group();
      const pegMat = new MeshStandardNodeMaterial({ color: new Color('#f4f4f0'), roughness: 0.35, metalness: 0.2 });
      const peg = new Mesh(new CylinderGeometry(0.006, 0.004, 0.32, 8).rotateX(Math.PI / 2), pegMat);
      peg.position.z = 0.16;
      peg.castShadow = true;
      const flagMat = new MeshStandardNodeMaterial({ color: new Color(color), roughness: 0.6, side: 2, emissive: new Color(color), emissiveIntensity: 0.6 });
      const cloth = new Mesh(new ConeGeometry(0.045, 0.12, 3, 1, true).rotateZ(-Math.PI / 2).scale(1, 0.15, 1), flagMat);
      cloth.position.set(0.06, 0, 0.29);
      cloth.castShadow = true;
      this.flag.add(peg, cloth);
      this.flag.position.set(lp[0], lp[1] + oy, 0);
      this.flag.rotation.z = m.flight.heading;
      this.group.add(this.flag);
    }
    // where the label stands: at the mark, or in front of the circle when the mark is
    // inside the cage / missing (the cage net would cut through it)
    const front = (m.circleR ?? 0) + 3;
    const inCage = lp !== null && m.cageR > 0 && Math.hypot(lp[0], lp[1]) < m.cageR + 0.4;
    this.moved = this.foul && (lp === null || inCage);
    if (this.moved || !lp) this.anchor.set(m.circleR === null ? 3 : front, oy, 0);
    else this.anchor.set(lp[0], lp[1] + oy, 0);
    if (this.foul) this.foulMarks(lp, oy, z);
    if (typeof document !== 'undefined') {
      const value = this.foul ? 'FOUL' : (L?.label ?? `${(L?.value ?? 0).toFixed(2)} m`);
      this.dom = new LabelDom({
        name: m.name,
        lane: m.lane,
        color: m.color,
        value,
        foul: this.foul,
        sub: this.foul ? foulText(m.flight.foul) : '',
        rank: null,
      });
      m.layer?.add(this.dom);
    }
    this.group.visible = false;
  }

  /**
   * The judge's call, readable from the overviews: a red flag raised beside the throwing area
   * (or at an out-of-sector mark, with a red cross over the mark), and the circle rim glowing
   * red when the thrower left or fell in the circle.
   */
  private foulMarks(lp: readonly number[] | null, oy: number, z: number): void {
    const m = this.m;
    const outside = lp !== null && !this.moved;
    if (outside) {
      const c = 0.32;
      const cross = new RibbonBuilder()
        .segment([lp[0] - c, lp[1] + oy - c], [lp[0] + c, lp[1] + oy + c], 0.06, [1, 1, 1, 1], z + 0.0008)
        .segment([lp[0] - c, lp[1] + oy + c], [lp[0] + c, lp[1] + oy - c], 0.06, [1, 1, 1, 1], z + 0.0008);
      this.group.add(this.mesh(cross, this.glow));
    } else if (m.circleR !== null) {
      const rim = new RibbonBuilder().arc(0, oy, m.circleR + 0.07, 0, Math.PI * 2, 0.06, [1, 1, 1, 1], 0.016);
      this.group.add(this.mesh(rim, this.glow));
    }
    // judge flag: white pole, red cloth, held up beside the area on the main-stand side
    const judge = new Group();
    const pole = new Mesh(
      new CylinderGeometry(0.011, 0.011, 1.05, 8).rotateX(Math.PI / 2),
      new MeshStandardNodeMaterial({ color: new Color('#eeeeea'), roughness: 0.35, metalness: 0.3 }),
    );
    pole.position.z = 0.9;
    pole.castShadow = true;
    const cloth = new Mesh(
      new PlaneGeometry(0.4, 0.28).rotateX(Math.PI / 2),
      new MeshStandardNodeMaterial({ color: new Color(FOUL_RED), roughness: 0.7, side: 2, emissive: new Color(FOUL_RED), emissiveIntensity: 0.9 }),
    );
    cloth.position.set(0.21, 0, 1.27);
    cloth.castShadow = true;
    judge.add(pole, cloth);
    if (outside) judge.position.set(lp[0] - 0.55, lp[1] + oy - 0.55, 0);
    else if (m.circleR !== null) judge.position.set(m.circleR + 1.1, oy - m.circleR - 0.9, 0);
    else judge.position.set(1.6, oy - 1.6, 0);
    judge.rotation.z = -0.5;
    this.judge = judge;
    this.group.add(judge);
  }

  /** replay time the graphic appears */
  get showAt(): number {
    return this.m.showAt;
  }

  private mesh(b: RibbonBuilder, mat: MeshBasicNodeMaterial): Mesh {
    const mesh = new Mesh(b.build(), mat);
    mesh.renderOrder = 4;
    this.graphics.push(mesh);
    return mesh;
  }

  private arcMesh(b: RibbonBuilder, mat: MeshBasicNodeMaterial): Mesh {
    const mesh = this.mesh(b, mat);
    this.arcs.push(mesh);
    return mesh;
  }

  /**
   * Lane emphasis for this frame: `on` draws the distance arc and tape (off where they would
   * cross the featured lane's painted sector), `k` scales them (1 featured, less for others).
   */
  setArc(on: boolean, k: number): void {
    this.arcOn = on;
    // a foul's red cross / rim is the call itself: always full strength
    this.emphasis = this.foul ? 1 : k;
  }

  /**
   * tau = time since the graphic's trigger (s); rank among landed valid marks, or null.
   * Sizes the label to `labelPx` screen pixels and returns its screen rectangle (CSS px)
   * for decluttering, or null when hidden / behind the camera.
   */
  update(tau: number, rank: number | null, cam: PerspectiveCamera, viewW: number, viewH: number, labelPx: number, compare = false, compact = false): LabelRect | null {
    const on = tau >= 0.1;
    this.group.visible = on;
    this.visible = on;
    if (!on) {
      this.hide();
      return null;
    }
    for (const g of this.graphics) g.visible = !compare;
    if (!this.arcOn) for (const g of this.arcs) g.visible = false;
    if (compare) {
      this.hide();
      return null;
    }
    const k = Math.min(1, (tau - 0.1) / 0.35);
    const ease = k * k * (3 - 2 * k);
    (this.glow.userData.level as UniformNode<'float', number>).value = ease * this.emphasis;
    (this.tapeMat.userData.level as UniformNode<'float', number>).value = ease * this.emphasis;
    (this.ringMat.userData.level as UniformNode<'float', number>).value = 0.55 + 0.45 * Math.sin(tau * 5) * Math.exp(-tau * 0.6) + 0.35 * ease;
    if (this.ripple && this.rippleMat) {
      const u = Math.max(0, tau - 0.1);
      const r = 0.2 + 1.1 * (1 - Math.exp(-3.2 * u));
      this.ripple.scale.set(r, r, 1);
      const a = Math.exp(-4.2 * u);
      (this.rippleMat.userData.level as UniformNode<'float', number>).value = a;
      this.ripple.visible = !compare && a > 0.04;
    }
    this.flag?.scale.setScalar(Math.max(0.01, ease));
    if (this.judge) {
      // raised: swings up from the ground over the first half second
      const k2 = Math.min(1, Math.max(0, (tau - 0.1) / 0.5));
      this.judge.scale.set(1, 1, Math.max(0.01, k2 * k2 * (3 - 2 * k2)));
    }
    if (!this.dom) return null;
    const aspect = compact ? CHIP_ASPECT : LABEL_ASPECT;
    if (compact) labelPx *= CHIP_SCALE;
    this.dom.set(compact, rank, labelPx);
    // label base: a fixed height above the anchor, settling in as it appears
    this.base.copy(this.anchor);
    this.base.z += this.m.labelHeight + (1 - ease) * 0.15;
    _p.copy(this.base).project(cam);
    if (_p.z > 1 || _p.z < -1) {
      this.hide();
      return null;
    }
    const x = (_p.x * 0.5 + 0.5) * viewW;
    const y = (0.5 - _p.y * 0.5) * viewH;
    const w = labelPx * aspect;
    // title-safe: a label whose foot is off the frame is dropped (the declutter pass slides
    // the rest clear of the frame edges and the broadcast panels)
    if (y < viewH * 0.08 || y > viewH * 0.95 || x < 0 || x > viewW) {
      this.hide();
      return null;
    }
    // the peg top the leader line runs down to
    _a.copy(this.anchor);
    _a.z += 0.32;
    _a.project(cam);
    const b = this.box;
    b.x = x - w / 2;
    b.y = y - labelPx;
    b.w = w;
    b.h = labelPx;
    b.peg = !this.moved && _a.z < 1 && _a.z > -1;
    b.px = (_a.x * 0.5 + 0.5) * viewW;
    b.py = (0.5 - _a.y * 0.5) * viewH;
    // the board wipes on in 0.16 s, ahead of the ground graphics settling
    const kr = Math.min(1, Math.max(0, (tau - 0.1) / 0.16));
    b.opacity = kr * kr * (3 - 2 * kr);
    const priority = (compact ? 200 : 0) + (this.foul ? 100 + this.m.lane : rank !== null ? rank : 50 + this.m.lane);
    return { measure: this, x: b.x, y: b.y, w, h: labelPx, priority, compact };
  }

  /** Canvas origin inside the label layer (CSS px), from the scene's layer sync. */
  setOrigin(ox: number, oy: number): void {
    this.ox = ox;
    this.oy = oy;
  }

  /** Hides the floating label and its stem for this frame (the ground graphics stay). */
  hide(): void {
    this.dom?.show(false);
  }

  /** Shifts the label `dxPx` right and `dyPx` up on screen and fits the leader line. */
  place(dxPx: number, dyPx: number): void {
    const d = this.dom;
    if (!d) return;
    const b = this.box;
    const x = b.x + dxPx + this.ox;
    const y = b.y - dyPx + this.oy;
    d.place(x, y, b.w, b.opacity);
    if (b.peg) d.placeStem(x + b.w / 2, y + b.h, b.px + this.ox, b.py + this.oy, b.opacity);
    else d.showStem(false);
  }

  dispose(): void {
    this.group.traverse((o) => {
      const mesh = o as Mesh;
      mesh.geometry?.dispose();
      if (mesh.isMesh && mesh.material !== this.glow && mesh.material !== this.tapeMat && mesh.material !== this.ringMat && mesh.material !== this.rippleMat) {
        (mesh.material as { dispose(): void }).dispose();
      }
    });
    this.glow.dispose();
    this.tapeMat.dispose();
    this.ringMat.dispose();
    this.rippleMat?.dispose();
    this.dom?.dispose();
    this.group.removeFromParent();
  }
}

/** Screen rectangle (CSS px, y down) labels keep clear of: broadcast panels, bugs. */
export interface Zone {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/**
 * Declutter: labels are placed best first (the featured label, then chips by rank). Each is
 * slid inside the frame margins and out of the `zones` (broadcast panels), then pushed up past
 * labels already placed. A featured label may stack; a chip that still collides after one push
 * (or would sit in a zone) is dropped (`hide`), so labels never pile up into the sky.
 */
export function declutter(rects: LabelRect[], viewW: number, viewH: number, zones: Zone[] = [], gap = 8, margin = 24): Map<Measure, { dx: number; dy: number; hide?: boolean }> {
  const order = rects.slice().sort((a, b) => a.priority - b.priority);
  const placed: { x: number; y: number; w: number; h: number }[] = [];
  const out = new Map<Measure, { dx: number; dy: number; hide?: boolean }>();
  const hits = (x: number, y: number, w: number, h: number, b: { x: number; y: number; w: number; h: number }) =>
    x < b.x + b.w + gap && x + w + gap > b.x && y < b.y + b.h + gap && y + h + gap > b.y;
  const inZone = (x: number, y: number, w: number, h: number) => zones.find((z) => x < z.x1 && x + w > z.x0 && y < z.y1 && y + h > z.y0);
  for (const r of order) {
    let dx = 0;
    if (r.x < margin) dx = margin - r.x;
    else if (r.x + r.w > viewW - margin) dx = viewW - margin - (r.x + r.w);
    let x = r.x + dx;
    // out of a broadcast panel: slide sideways toward the nearer free side
    const z = inZone(x, r.y, r.w, r.h);
    if (z) {
      if (r.compact) {
        out.set(r.measure, { dx: 0, dy: 0, hide: true });
        continue;
      }
      const left = z.x0 - gap - (x + r.w);
      const right = z.x1 + gap - x;
      const ddx = Math.abs(left) <= Math.abs(right) && z.x0 - r.w - gap >= margin ? left : right;
      if (x + ddx >= margin && x + ddx + r.w <= viewW - margin) {
        dx += ddx;
        x += ddx;
      }
    }
    let dy = 0;
    let drop = false;
    for (let iter = 0; iter < 16; iter++) {
      const y = r.y - dy;
      const hit = placed.find((p) => hits(x, y, r.w, r.h, p));
      if (!hit) break;
      if (r.compact && iter >= 1) {
        drop = true;
        break;
      }
      dy += y + r.h + gap - hit.y;
    }
    const y = r.y - dy;
    if (drop || (r.compact && (y < viewH * 0.1 || inZone(x, y, r.w, r.h)))) {
      out.set(r.measure, { dx: 0, dy: 0, hide: true });
      continue;
    }
    placed.push({ x, y, w: r.w, h: r.h });
    out.set(r.measure, { dx, dy });
  }
  return out;
}
