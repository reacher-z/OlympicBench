// Field-of-play for the throwing events, read from the replay header's static_geoms and
// physics block (exact positions), then re-skinned: grass with mowing stripes, synthetic
// runway / aprons, concrete circles with steel rims, painted sector lines and 1 m distance
// arcs, safety cages with rope nets, the shot-put toe board.
import {
  BufferGeometry,
  CanvasTexture,
  CircleGeometry,
  Color,
  DoubleSide,
  ExtrudeGeometry,
  Shape,
  CylinderGeometry,
  Float32BufferAttribute,
  Group,
  LatheGeometry,
  type Material,
  Mesh,
  type MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  RingGeometry,
  SRGBColorSpace,
  TubeGeometry,
  CatmullRomCurve3,
  Vector2,
  Vector3,
} from 'three/webgpu';
import type { Node } from 'three/webgpu';
import { float, texture, uv, vec3 } from 'three/tsl';
import type { OlyrGeom, OlyrHeader } from '../../core/types';
import { type P2, type RGBA, RibbonBuilder, uvFromXY } from './ribbon';
import { clipToStrip, lineHalfWidth } from './flight';
import {
  concreteMaterial,
  contactShadowMaterial,
  galvanised,
  grassMaterial,
  netMaterial,
  sightBlock,
  powderCoat,
  syntheticMaterial,
  whitePaintedSteel,
} from './materials';

// ---------------------------------------------------------------------------
// Header parsing

export interface BoxLine {
  a: P2;
  b: P2;
  width: number;
}

export interface Post {
  x: number;
  y: number;
  r: number;
  h: number;
  angle: number;
  extra: boolean;
}

export interface FieldSpec {
  floor: OlyrGeom | null;
  sectorHalf: number;
  sectorLines: BoxLine[];
  /** radius (circles) or x (javelin) where the sector starts, and the drawn length */
  sectorStart: number;
  sectorEnd: number;
  circleR: number | null;
  rim: [number, number] | null;
  extLines: OlyrGeom[];
  posts: Post[];
  rails: OlyrGeom[];
  stopboard: OlyrGeom | null;
  runway: { x0: number; x1: number; halfW: number } | null;
  runwayLines: BoxLine[];
  arc: { cx: number; r: number; halfY: number; width: number } | null;
  foulExt: OlyrGeom[];
  /** visible statics no builder recognised (drawn with the generic factory) */
  unknown: OlyrGeom[];
}

function quatRot(q: readonly number[], v: [number, number, number]): [number, number, number] {
  const [w, x, y, z] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}

/** A thin box geom as a centre line: long axis endpoints and width. */
export function boxLine(g: OlyrGeom): BoxLine {
  const long = g.size[0] >= g.size[1] ? 0 : 1;
  const axis: [number, number, number] = long === 0 ? [1, 0, 0] : [0, 1, 0];
  const d = quatRot(g.quat, axis);
  const L = g.size[long];
  return {
    a: [g.pos[0] - d[0] * L, g.pos[1] - d[1] * L],
    b: [g.pos[0] + d[0] * L, g.pos[1] + d[1] * L],
    width: 2 * g.size[1 - long],
  };
}

export function parseField(header: OlyrHeader): FieldSpec {
  const phys = header.physics as Record<string, unknown>;
  const num = (k: string) => (typeof phys[k] === 'number' ? (phys[k] as number) : null);
  const spec: FieldSpec = {
    floor: null,
    sectorHalf: ((num('sector_half_angle_deg') ?? 17.46) * Math.PI) / 180,
    sectorLines: [],
    sectorStart: 0,
    sectorEnd: 20,
    circleR: num('circle_radius'),
    rim: null,
    extLines: [],
    posts: [],
    rails: [],
    stopboard: null,
    runway: null,
    runwayLines: [],
    arc: null,
    foulExt: [],
    unknown: [],
  };
  const rimBoxes: OlyrGeom[] = [];
  const arcBoxes: OlyrGeom[] = [];
  for (const g of header.static_geoms) {
    const n = g.name ?? '';
    if (n === 'stadium_floor' || (g.type === 'plane' && !spec.floor)) spec.floor = g;
    else if (n.startsWith('sector_line')) spec.sectorLines.push(boxLine(g));
    else if (n === 'throwing_circle') spec.circleR ??= g.size[0];
    else if (n === 'throwing_circle_rim') spec.rim = [spec.circleR ?? g.size[0] - 0.03, g.size[0]];
    else if (n.startsWith('circle_rim_')) rimBoxes.push(g);
    else if (n.startsWith('circle_ext')) spec.extLines.push(g);
    else if (n.startsWith('cage_pillar') || n.startsWith('cage_post')) {
      const angle = Math.atan2(g.pos[1], g.pos[0]);
      spec.posts.push({ x: g.pos[0], y: g.pos[1], r: g.size[0], h: 2 * g.size[1], angle, extra: false });
    } else if (n.startsWith('cage_rail')) spec.rails.push(g);
    else if (n.startsWith('cage_net')) continue; // re-made as rope nets between posts
    else if (n.startsWith('dist_mark')) continue; // re-made as true distance arcs
    else if (n === 'stopboard') spec.stopboard = g;
    else if (n === 'javelin_runway') spec.runway = { x0: g.pos[0] - g.size[0], x1: g.pos[0] + g.size[0], halfW: g.size[1] };
    else if (n.startsWith('runway_line')) spec.runwayLines.push(boxLine(g));
    else if (n.startsWith('throwing_arc')) arcBoxes.push(g);
    else if (n.startsWith('foul_ext')) spec.foulExt.push(g);
    else if ((g.group ?? 0) < 3 && (g.rgba?.[3] ?? 1) > 0.001) spec.unknown.push(g);
  }
  if (rimBoxes.length && spec.circleR) {
    const half = rimBoxes[0].size[0];
    spec.rim = [spec.circleR - half, spec.circleR + half];
  }
  if (arcBoxes.length) {
    const R = num('throwing_arc_radius') ?? 8;
    const foul = num('foul_line_x') ?? 0;
    const ys = arcBoxes.map((g) => g.pos[1]);
    const halfY = Math.max(...ys.map(Math.abs)) + Math.max(...arcBoxes.map((g) => g.size[0]));
    spec.arc = { cx: foul - R, r: R, halfY, width: 2 * arcBoxes[0].size[1] };
  }
  if (spec.sectorLines.length) {
    const l = spec.sectorLines[0];
    const ra = Math.hypot(l.a[0], l.a[1]);
    const rb = Math.hypot(l.b[0], l.b[1]);
    spec.sectorStart = Math.min(ra, rb);
    spec.sectorEnd = Math.max(ra, rb);
  }
  if (spec.runway) spec.sectorStart = 0;
  spec.posts.sort((a, b) => a.angle - b.angle);
  return spec;
}

// ---------------------------------------------------------------------------
// Shared materials (one set per scene)

/** Cage ropes open up on the sight line with the posts and net (see `sight`). */
function seeThrough(m: MeshStandardNodeMaterial): MeshStandardNodeMaterial {
  m.alphaHash = true;
  m.opacityNode = float(1).sub(sightBlock().mul(0.9));
  return m;
}

export class FieldMaterials {
  readonly grass: MeshStandardNodeMaterial;
  readonly synthetic: MeshPhysicalNodeMaterial;
  readonly concrete = new Map<number, MeshPhysicalNodeMaterial>();
  readonly net = netMaterial();
  /** dark powder-coated steel: rails, post feet */
  readonly steel = powderCoat('#2a3038', 0.36);
  /** galvanised steel: rims, fittings */
  readonly post = galvanised();
  /** galvanised cage posts (open up on the camera's sight line to the athlete) */
  readonly cagePost = galvanised(true);
  readonly whiteSteel = whitePaintedSteel();
  readonly rope = seeThrough(new MeshStandardNodeMaterial({ color: new Color('#1d2126'), roughness: 0.6 }));
  readonly board = new MeshStandardNodeMaterial({ color: new Color('#f1f0ea'), roughness: 0.5 });
  readonly boardScuff = new MeshStandardNodeMaterial({ color: new Color('#a9a59b'), roughness: 0.78, side: DoubleSide });
  readonly contact = contactShadowMaterial();
  private all: Material[] = [];

  constructor(stripe: number, apron: string) {
    this.grass = grassMaterial({ stripe });
    this.synthetic = syntheticMaterial(apron);
    this.all.push(this.grass, this.synthetic, this.net, this.steel, this.post, this.cagePost, this.whiteSteel, this.rope, this.board, this.boardScuff, this.contact);
  }

  concreteFor(r: number): MeshPhysicalNodeMaterial {
    let m = this.concrete.get(r);
    if (!m) {
      m = concreteMaterial(r);
      this.concrete.set(r, m);
      this.all.push(m);
    }
    return m;
  }

  dispose(): void {
    for (const m of this.all) m.dispose();
    this.all = [];
    this.concrete.clear();
  }
}

// ---------------------------------------------------------------------------
// Builders

const PAINT_RGB: [number, number, number] = [0.95, 0.95, 0.93];
const PAINT: RGBA = [...PAINT_RGB, 1];
const PAINT_SOFT: RGBA = [0.95, 0.95, 0.93, 0.4];
const PAINT_MAJOR: RGBA = [0.97, 0.97, 0.95, 0.85];
const PAINT_TEN: RGBA = [0.98, 0.86, 0.3, 0.9];

function shadowed<T extends Mesh>(m: T, cast = true): T {
  m.castShadow = cast;
  m.receiveShadow = true;
  return m;
}

/** Grass ground replacing the header floor plane (fallback when no venue infield is present). */
export function buildGround(spec: FieldSpec, mats: FieldMaterials, minHalf: [number, number]): Mesh {
  const s = spec.floor?.size ?? [60, 60];
  const hx = Math.max(s[0] > 0 ? s[0] : 120, minHalf[0]);
  const hy = Math.max(s[1] > 0 ? s[1] : 120, minHalf[1]);
  const p = spec.floor?.pos ?? [0, 0, 0];
  const geo = uvFromXY(new PlaneGeometry(2 * hx, 2 * hy, 1, 1), p[0], p[1]);
  const m = shadowed(new Mesh(geo, mats.grass), false);
  m.position.set(p[0], p[1], p[2]);
  m.name = 'throws:grass';
  m.userData.isGround = true;
  // tagged like a header floor plane: a venue that brings its own infield hides it
  m.userData.geom = { type: 'plane' };
  return m;
}

/**
 * The always-on start of each lane's sector: both sector lines from the rim (or the
 * javelin arc) for `len` metres, fading out, and never past the point where they meet the
 * neighbouring lane's lines. Keeps a row of parallel throwing areas from turning into a
 * web of crossing lines; the featured lane gets its full sector (paintFullSector).
 */
export function paintStubs(paint: RibbonBuilder, spec: FieldSpec, oy: number, halfW: number, isRunway: boolean, len = 6): void {
  const z = 0.0045;
  const R = spec.circleR ?? 0;
  const r0 = isRunway ? 0 : (spec.rim?.[1] ?? R) + 0.01;
  for (const l of spec.sectorLines) {
    const a = startOutside(l.a, l.b, r0);
    const clipped = clipToStrip(a, l.b, halfW);
    if (!clipped) continue;
    const [p, q] = clipped;
    const L = Math.hypot(q[0] - p[0], q[1] - p[1]);
    const n = Math.min(len, L);
    if (n <= 0.05) continue;
    const ux = (q[0] - p[0]) / L;
    const uy = (q[1] - p[1]) / L;
    const at = (k: number): P2 => [p[0] + ux * n * k, p[1] + uy * n * k + oy];
    paint.polyline([at(0), at(0.45), at(0.75), at(1)], l.width, [[...PAINT_RGB, 0.95], [...PAINT_RGB, 0.8], [...PAINT_RGB, 0.42], [...PAINT_RGB, 0]], z);
  }
}

/**
 * One lane's full sector: both lines out to `reach` (m past the rim / foul line) and the
 * distance markings across the whole sector (1 m minor, 5 m major, 10 m tinted), with
 * numerals. Arcs around the circle centre for circle events, straight lines x = d for the
 * javelin, matching how the physics measures. Not clipped to the lane strip: it is drawn
 * for the featured lane only.
 */
export function paintFullSector(
  paint: RibbonBuilder,
  spec: FieldSpec,
  oy: number,
  isRunway: boolean,
  reach: number,
  numerals: NumeralSink | null,
  band: [number, number] = [-Infinity, Infinity],
): void {
  // everything stays inside the world-y band of the field of play (the venue infield)
  const bc = Number.isFinite(band[0]) ? (band[0] + band[1]) / 2 - oy : 0;
  const bh = Number.isFinite(band[0]) ? (band[1] - band[0]) / 2 : Infinity;
  const clipY = (a: P2, b: P2): [P2, P2] | null => {
    const c = clipToStrip([a[0], a[1] - bc], [b[0], b[1] - bc], bh);
    return c ? [[c[0][0], c[0][1] + bc], [c[1][0], c[1][1] + bc]] : null;
  };
  const z = 0.0046;
  const R = spec.circleR ?? 0;
  const half = spec.sectorHalf;
  const r0 = isRunway ? 0 : (spec.rim?.[1] ?? R) + 0.01;
  for (const l of spec.sectorLines) {
    const tr = trimSectorLine(startOutside(l.a, l.b, r0), l.b, isRunway ? reach : R + reach, isRunway);
    const t = tr ? clipY(tr[0], tr[1]) : null;
    if (!t) continue;
    paint.kind = 0;
    paint.segment([t[0][0], t[0][1] + oy], [t[1][0], t[1][1] + oy], l.width, PAINT, z);
  }
  const maxD = Math.floor(reach + 1e-6);
  for (let d = 1; d <= maxD; d++) {
    const major = d % 5 === 0;
    const rgba = d % 10 === 0 ? PAINT_TEN : major ? PAINT_MAJOR : PAINT_SOFT;
    const w = major ? 0.05 : 0.024;
    paint.kind = major ? 0 : 1;
    if (isRunway) {
      const hw = lineHalfWidth(d, half, Infinity);
      const y0 = Math.max(-hw, bc - bh);
      const y1 = Math.min(hw, bc + bh);
      if (y1 <= y0) continue;
      paint.segment([d, oy + y0], [d, oy + y1], w, rgba, z);
      if (major) {
        if (y0 === -hw) numerals?.add(String(d), d - 0.1, oy + y0 + 0.5, 0.5, true);
        if (y1 === hw) numerals?.add(String(d), d - 0.1, oy + y1 - 0.5, 0.5, true);
      }
    } else {
      const r = R + d;
      const lo = Math.max(-half, Math.asin(Math.max(-1, Math.min(1, (bc - bh) / r))));
      const hi = Math.min(half, Math.asin(Math.max(-1, Math.min(1, (bc + bh) / r))));
      if (hi <= lo) continue;
      paint.arc(0, oy, r, lo, hi, w, rgba, z);
      if (major) {
        for (const [s, edge] of [[-1, lo], [1, hi]] as const) {
          if (Math.abs(Math.abs(edge) - half) > 1e-6) continue;
          const a = s * (half - Math.min(0.5, 0.55 / r));
          numerals?.add(String(d), r * Math.cos(a) - 0.14, oy + r * Math.sin(a), 0.55, true);
        }
      }
    }
  }
  paint.kind = 0;
}

/**
 * Shortens a sector line a->b (a nearer the origin) so it ends at `limit`: x = limit for
 * the javelin, radius = limit for the circles. Null when nothing is left.
 */
export function trimSectorLine(a: P2, b: P2, limit: number, byX: boolean): [P2, P2] | null {
  const f = (p: P2) => (byX ? p[0] : Math.hypot(p[0], p[1]));
  if (f(a) >= limit) return null;
  if (f(b) <= limit) return [a, b];
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 40; i++) {
    const m = (lo + hi) / 2;
    if (f([a[0] + (b[0] - a[0]) * m, a[1] + (b[1] - a[1]) * m]) > limit) hi = m;
    else lo = m;
  }
  return [a, [a[0] + (b[0] - a[0]) * lo, a[1] + (b[1] - a[1]) * lo]];
}

/** Painted reach (m past the rim / foul line) for a field whose longest recorded mark is `longest`. */
export function paintedReach(longest: number, fullReach: number): number {
  const want = Math.ceil((Math.max(0, longest) * 1.15 + 4) / 5) * 5;
  return Math.min(fullReach, Math.max(10, want));
}

/** Moves a (the end nearer the circle centre) out to radius r0 along a->b. */
export function startOutside(a: P2, b: P2, r0: number): P2 {
  if (r0 <= 0 || Math.hypot(a[0], a[1]) >= r0) return a;
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  // solve |a + t d| = r0 for the larger root
  const A = dx * dx + dy * dy;
  const B = 2 * (a[0] * dx + a[1] * dy);
  const C = a[0] * a[0] + a[1] * a[1] - r0 * r0;
  const t = (-B + Math.sqrt(Math.max(0, B * B - 4 * A * C))) / (2 * A);
  return [a[0] + dx * t, a[1] + dy * t];
}

/** Painted distance numerals: one merged mesh using a digit atlas. */
export class NumeralSink {
  private pos: number[] = [];
  private uv: number[] = [];
  private idx: number[] = [];
  private static atlas: CanvasTexture | null = null;

  static texture(): CanvasTexture {
    if (NumeralSink.atlas) return NumeralSink.atlas;
    const c = document.createElement('canvas');
    c.width = 640;
    c.height = 96;
    const g = c.getContext('2d', { willReadFrequently: true })!;
    g.clearRect(0, 0, c.width, c.height);
    g.fillStyle = '#ffffff';
    g.font = '800 84px "Inter", "Helvetica Neue", Arial, sans-serif';
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    for (let i = 0; i < 10; i++) g.fillText(String(i), i * 64 + 32, 50);
    const t = new CanvasTexture(c);
    t.colorSpace = SRGBColorSpace;
    t.anisotropy = 8;
    NumeralSink.atlas = t;
    return t;
  }

  /** Adds `text` with its left edge at x, baseline centre at y, glyph height h (reads from -y). */
  /** Digits of height h with the left edge at x, or the right edge at x when `alignRight`. */
  add(text: string, x: number, y: number, h: number, alignRight = false): void {
    const w = h * (64 / 96) * 0.82;
    const total = w * (1 + 0.92 * (text.length - 1));
    let cx = alignRight ? x - total : x;
    for (const ch of text) {
      const d = ch.charCodeAt(0) - 48;
      if (d < 0 || d > 9) continue;
      const base = this.pos.length / 3;
      const u0 = (d * 64) / 640;
      const u1 = ((d + 1) * 64) / 640;
      this.pos.push(cx, y - h / 2, 0.005, cx + w, y - h / 2, 0.005, cx + w, y + h / 2, 0.005, cx, y + h / 2, 0.005);
      this.uv.push(u0, 0, u1, 0, u1, 1, u0, 1);
      this.idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
      cx += w * 0.92;
    }
  }

  /** One mesh for all numerals; `level` (0..1) fades the whole set (per-lane emphasis). */
  build(level: Node<'float'> | null = null): Mesh | null {
    if (!this.idx.length) return null;
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute(this.pos, 3));
    g.setAttribute('uv', new Float32BufferAttribute(this.uv, 2));
    g.setAttribute('normal', new Float32BufferAttribute(new Array((this.pos.length / 3) * 3).fill(0).map((_, i) => (i % 3 === 2 ? 1 : 0)), 3));
    g.setIndex(this.idx);
    const m = new MeshStandardNodeMaterial({ transparent: true, depthWrite: false, roughness: 0.7 });
    const glyph = texture(NumeralSink.texture(), uv());
    m.colorNode = vec3(0.6, 0.6, 0.58);
    m.opacityNode = level ? glyph.a.mul(0.85).mul(level) : glyph.a.mul(0.85);
    m.polygonOffset = true;
    m.polygonOffsetFactor = -2;
    m.polygonOffsetUnits = -2;
    const mesh = new Mesh(g, m);
    mesh.receiveShadow = true;
    mesh.name = 'throws:numerals';
    mesh.userData.ownMaterial = true;
    return mesh;
  }
}

/** Javelin runway: synthetic surface, side lines, the curved throwing arc, foul-line ticks. */
export function buildRunway(spec: FieldSpec, mats: FieldMaterials, paint: RibbonBuilder, oy: number): Group {
  const g = new Group();
  g.name = 'throws:runway';
  if (spec.runway) {
    const { x0, x1, halfW } = spec.runway;
    // extend the surface a little behind the header box so the run-up does not start at an edge
    const back = 2.5;
    const geo = uvFromXY(new PlaneGeometry(x1 - x0 + back, 2 * halfW + 0.12, 1, 1), (x0 + x1 - back) / 2, 0);
    const m = shadowed(new Mesh(geo, mats.synthetic), false);
    m.position.set((x0 + x1 - back) / 2, 0, 0.0035);
    g.add(m);
  }
  for (const l of spec.runwayLines) paint.segment([l.a[0] - 2.5, l.a[1] + oy], [l.b[0], l.b[1] + oy], l.width, PAINT, 0.0045);
  if (spec.arc) {
    const { cx, r, halfY, width } = spec.arc;
    const a = Math.asin(Math.min(1, halfY / r));
    paint.arc(cx, oy, r, -a, a, width, PAINT, 0.006);
  }
  for (const f of spec.foulExt) {
    const l = boxLine(f);
    paint.segment([l.a[0], l.a[1] + oy], [l.b[0], l.b[1] + oy], l.width, PAINT, 0.0045);
  }
  return g;
}

/** Throwing circle: bevelled apron slab, concrete, raised white steel rim, extension lines, toe board. */
export function buildCircle(spec: FieldSpec, mats: FieldMaterials, paint: RibbonBuilder, oy: number, apronR: number): Group {
  const g = new Group();
  g.name = 'throws:circle';
  const R = spec.circleR ?? 1;
  // apron slab: a ring from under the rim to the bevel (top at 3.5 mm), so it never shares
  // depth with the concrete inside the rim; the bevelled edge runs down below the turf
  const apron = shadowed(new Mesh(uvFromXY(new RingGeometry(R - 0.004, apronR, 128, 2)), mats.synthetic), false);
  apron.position.z = 0.0035;
  g.add(apron);
  const bevel = shadowed(
    new Mesh(
      uvFromXY(
        new LatheGeometry(
          [new Vector2(apronR + 0.035, -0.014), new Vector2(apronR + 0.012, -0.002), new Vector2(apronR, 0.0035)],
          160,
        ).rotateX(Math.PI / 2),
      ),
      mats.synthetic,
    ),
    false,
  );
  g.add(bevel);
  // soft contact shadow where the slab edge meets the turf
  const shadowRing = new Mesh(new RingGeometry(apronR + 0.02, apronR + 0.32, 128, 1), mats.contact);
  const ringUv = shadowRing.geometry.getAttribute('uv');
  const ringPos = shadowRing.geometry.getAttribute('position');
  for (let i = 0; i < ringUv.count; i++) {
    const rr = Math.hypot(ringPos.getX(i), ringPos.getY(i));
    ringUv.setXY(i, 0, (rr - apronR - 0.02) / 0.3);
  }
  shadowRing.position.z = 0.0006;
  shadowRing.renderOrder = 1;
  g.add(shadowRing);
  const pad = shadowed(new Mesh(uvFromXY(new CircleGeometry(R, 128)), mats.concreteFor(R)), false);
  pad.position.z = 0.004;
  g.add(pad);
  // steel band rim: galvanised faces (the inner one stands ~1 cm proud of the concrete, as
  // a real circle's slab sits below the rim) under a white-painted top
  const [ri, ro] = spec.rim ?? [R, R + 0.02];
  const e = Math.min(0.003, (ro - ri) * 0.2);
  const inner = new LatheGeometry([new Vector2(ri - 0.001, 0.0035), new Vector2(ri, 0.0036), new Vector2(ri, 0.0128), new Vector2(ri + e, 0.014)], 192).rotateX(Math.PI / 2);
  const outer = new LatheGeometry([new Vector2(ro - e, 0.014), new Vector2(ro, 0.0128), new Vector2(ro + 0.004, 0.0035)], 192).rotateX(Math.PI / 2);
  g.add(shadowed(new Mesh(inner, mats.post), false), shadowed(new Mesh(outer, mats.post), false));
  const top = new RingGeometry(ri + e, ro - e, 192, 1);
  top.translate(0, 0, 0.014);
  const rimTop = shadowed(new Mesh(top, mats.whiteSteel), false);
  rimTop.name = 'throws:rim';
  g.add(rimTop);
  for (const ext of spec.extLines) {
    const l = boxLine(ext);
    paint.segment([l.a[0], l.a[1] + oy], [l.b[0], l.b[1] + oy], l.width, PAINT, 0.0045);
  }
  if (spec.stopboard) g.add(buildToeBoard(spec.stopboard, R, mats));
  return g;
}

/**
 * Shot-put stop board as the rules shape it: an arc on the circle's inner edge (inner
 * radius R, the header's width and length), white top with rounded edges, and a scuffed
 * inner face where the athlete's foot strikes it.
 */
export function buildToeBoard(geom: OlyrGeom, R: number, mats: FieldMaterials): Group {
  const g = new Group();
  g.name = 'throws:toe-board';
  const [hx, hy, hz] = geom.size;
  const cy = geom.pos[1];
  const r0 = Math.max(R, geom.pos[0] - hx);
  const r1 = r0 + 2 * hx;
  const half = hy / Math.max(r0, 0.1);
  const c = Math.atan2(cy, r0 + hx);
  const shape = new Shape();
  const segs = 48;
  for (let i = 0; i <= segs; i++) {
    const a = c - half + (2 * half * i) / segs;
    const x = r1 * Math.cos(a);
    const y = r1 * Math.sin(a);
    if (i === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  }
  for (let i = segs; i >= 0; i--) {
    const a = c - half + (2 * half * i) / segs;
    shape.lineTo(r0 * Math.cos(a), r0 * Math.sin(a));
  }
  const bevel = Math.min(0.008, hx * 0.25);
  const geo = new ExtrudeGeometry(shape, { depth: 2 * hz - 2 * bevel, bevelEnabled: true, bevelThickness: bevel, bevelSize: bevel, bevelSegments: 3, curveSegments: 1 });
  geo.translate(0, 0, bevel);
  const board = shadowed(new Mesh(geo, mats.board));
  g.add(board);
  // scuffed inner face (a slightly darker band where spikes strike)
  const pos: number[] = [];
  const idx: number[] = [];
  const rr = r0 - 0.0012;
  for (let i = 0; i <= segs; i++) {
    const a = c - half * 0.92 + (1.84 * half * i) / segs;
    pos.push(rr * Math.cos(a), rr * Math.sin(a), 0.012, rr * Math.cos(a), rr * Math.sin(a), 2 * hz * 0.82);
    if (i > 0) {
      const k = (i - 1) * 2;
      idx.push(k, k + 2, k + 1, k + 1, k + 2, k + 3);
    }
  }
  const sg = new BufferGeometry();
  sg.setAttribute('position', new Float32BufferAttribute(pos, 3));
  sg.setIndex(idx);
  sg.computeVertexNormals();
  const scuff = new Mesh(sg, mats.boardScuff);
  scuff.receiveShadow = true;
  g.add(scuff);
  return g;
}

export interface CagePanel {
  a: Post;
  b: Post;
}

/** Posts of the cage (header posts plus decorative extras) sorted by angle. */
export function cagePosts(spec: FieldSpec, extraAngles: number[], height: number): Post[] {
  const posts = spec.posts.slice();
  if (!posts.length) return posts;
  const r = posts.reduce((m, p) => m + Math.hypot(p.x, p.y), 0) / posts.length;
  const rad = posts[0].r;
  const h = posts[0].h || height;
  for (const deg of extraAngles) {
    const a = (deg * Math.PI) / 180;
    posts.push({ x: r * Math.cos(a), y: r * Math.sin(a), r: rad, h, angle: Math.atan2(Math.sin(a), Math.cos(a)), extra: true });
  }
  posts.sort((p, q) => ((p.angle + 2 * Math.PI) % (2 * Math.PI)) - ((q.angle + 2 * Math.PI) % (2 * Math.PI)));
  return posts;
}

/** Consecutive post pairs around the back of the cage; the widest gap (the mouth) is left open. */
export function cagePanels(posts: Post[]): CagePanel[] {
  if (posts.length < 2) return [];
  const panels: CagePanel[] = [];
  let widest = -1;
  let widestGap = -1;
  for (let i = 0; i < posts.length; i++) {
    const a = posts[i];
    const b = posts[(i + 1) % posts.length];
    let gap = b.angle - a.angle;
    while (gap <= 0) gap += 2 * Math.PI;
    if (gap > widestGap) {
      widestGap = gap;
      widest = i;
    }
  }
  for (let i = 0; i < posts.length; i++) {
    if (i === widest) continue;
    panels.push({ a: posts[i], b: posts[(i + 1) % posts.length] });
  }
  return panels;
}

/** A rope-net panel between two posts: slight outward billow, sagging top rope, skirt on the ground. */
export function netPanelGeometry(p: CagePanel, top: number): BufferGeometry {
  const segU = 18;
  const segV = 14;
  const ax = p.a.x;
  const ay = p.a.y;
  const bx = p.b.x;
  const by = p.b.y;
  const len = Math.hypot(bx - ax, by - ay);
  const mx = (ax + bx) / 2;
  const my = (ay + by) / 2;
  const ml = Math.hypot(mx, my) || 1;
  const ox = mx / ml; // outward normal (away from the circle centre)
  const oy = my / ml;
  const pos: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];
  for (let j = 0; j <= segV; j++) {
    const v = j / segV;
    for (let i = 0; i <= segU; i++) {
      const u = i / segU;
      const s = Math.sin(Math.PI * u);
      const zTop = top - 0.07 - 0.07 * s;
      let z = 0.0 + v * zTop;
      let out = 0.045 * s * Math.sin(Math.PI * Math.min(1, v * 1.15)) + 0.012;
      // weighted skirt: the bottom 12 cm of netting lies outward on the ground
      if (v < 0.06) {
        out += (0.06 - v) * 2.4 * (0.6 + 0.4 * s);
        z = Math.max(0.004, z * 0.4);
      }
      const x = ax + (bx - ax) * u + ox * out;
      const y = ay + (by - ay) * u + oy * out;
      pos.push(x, y, z);
      uv.push(u * len, z);
    }
  }
  for (let j = 0; j < segV; j++) {
    for (let i = 0; i < segU; i++) {
      const a = j * (segU + 1) + i;
      const b = a + segU + 1;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** Cage posts, top ropes/rails and nets for one lane; `open` panels are skipped. */
export function buildCage(posts: Post[], panels: CagePanel[], open: Set<number>, mats: FieldMaterials, top: number): Group {
  const g = new Group();
  g.name = 'throws:cage';
  for (const p of posts) {
    const h = p.h || top;
    const tube = shadowed(new Mesh(new CylinderGeometry(p.r, p.r * 1.06, h, 16).rotateX(Math.PI / 2), mats.cagePost));
    tube.position.set(p.x, p.y, h / 2);
    g.add(tube);
    const foot = shadowed(new Mesh(new CylinderGeometry(p.r * 2.6, p.r * 2.8, 0.03, 16).rotateX(Math.PI / 2), mats.steel));
    foot.position.set(p.x, p.y, 0.015);
    g.add(foot);
    const cap = shadowed(new Mesh(new CylinderGeometry(p.r * 1.25, p.r * 1.25, 0.04, 16).rotateX(Math.PI / 2), mats.cagePost));
    cap.position.set(p.x, p.y, h + 0.02);
    g.add(cap);
  }
  panels.forEach((p, i) => {
    if (open.has(i)) return;
    const net = new Mesh(netPanelGeometry(p, top), mats.net);
    net.name = `throws:net:${i}`;
    net.castShadow = false;
    net.receiveShadow = false;
    g.add(net);
    // tensioned border ropes: sagging top rope and the two side lashings
    const top0 = new Vector3(p.a.x, p.a.y, top - 0.05);
    const top1 = new Vector3(p.b.x, p.b.y, top - 0.05);
    const mid = top0.clone().lerp(top1, 0.5);
    const out = new Vector3(mid.x, mid.y, 0).normalize().multiplyScalar(0.012);
    mid.add(out).setZ(top - 0.15);
    const curve = new CatmullRomCurve3([top0, top0.clone().lerp(mid, 0.5).setZ(top - 0.115), mid, top1.clone().lerp(mid, 0.5).setZ(top - 0.115), top1]);
    const rope = shadowed(new Mesh(new TubeGeometry(curve, 24, 0.0065, 6, false), mats.rope));
    g.add(rope);
    for (const post of [p.a, p.b]) {
      const lash = new Mesh(new CylinderGeometry(0.004, 0.004, top - 0.1, 5).rotateX(Math.PI / 2), mats.rope);
      const dir = new Vector3(p.b.x - p.a.x, p.b.y - p.a.y, 0).normalize().multiplyScalar(post === p.a ? post.r + 0.006 : -(post.r + 0.006));
      lash.position.set(post.x + dir.x, post.y + dir.y, (top - 0.1) / 2 + 0.02);
      g.add(lash);
    }
  });
  return g;
}

/** Header cage rails (discus) as round steel tubes; rails over open panels are dropped. */
export function buildRails(rails: OlyrGeom[], openMids: P2[], mats: FieldMaterials): Group {
  const g = new Group();
  for (const r of rails) {
    const l = boxLine(r);
    const mx = (l.a[0] + l.b[0]) / 2;
    const my = (l.a[1] + l.b[1]) / 2;
    if (openMids.some((m) => Math.hypot(m[0] - mx, m[1] - my) < 0.2)) continue;
    const len = Math.hypot(l.b[0] - l.a[0], l.b[1] - l.a[1]);
    const tube = shadowed(new Mesh(new CylinderGeometry(0.018, 0.018, len, 10), mats.steel));
    tube.position.set(mx, my, r.pos[2]);
    tube.rotation.z = Math.atan2(l.b[1] - l.a[1], l.b[0] - l.a[0]) - Math.PI / 2;
    g.add(tube);
  }
  return g;
}
