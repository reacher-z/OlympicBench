// Aquatics hall around the pool for a night final, built when no stage-level aquatics
// shell exists: dark raked stands with the robot crowd and their phone lights, LED ribbon
// boards on the stand fronts and fascias, end walls dressed with acoustic panelling, lit
// edge strips and a video wall, a dark roof, the broadcast light rig over the pool (light
// banks, downlights, haze, dust) and the deck dressing (officials, TV cameras, rail cam).
import {
  BoxGeometry,
  type BufferGeometry,
  CanvasTexture,
  Color,
  Group,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  RepeatWrapping,
  SRGBColorSpace,
  Vector3,
} from 'three/webgpu';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import {
  abs,
  float,
  fract,
  fwidth,
  max,
  mix,
  positionWorld,
  smoothstep,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
} from 'three/tsl';
import type { QualityTier } from '../../core/types';
import type { Entrant } from '../../entrants/entrant';
import { rng } from '../../water';
import { type Crowd, type CrowdSeat, buildCrowd } from './crowd';
import { type DeckDressing, buildDeck } from './deck';
import type { PoolLayout } from './layout';
import { type LightRig, buildLightRig } from './lights';

export interface VenueBounds {
  x0: number;
  x1: number;
  /** half width of the deck (stands start beyond it) */
  deckY: number;
  ceilingZ: number;
  /** height of the light-rig trusses */
  rigZ: number;
  /** x of the transverse trusses */
  trussX: number[];
  /** stand rows: first row height above the deck, depth and rise per row */
  rows: number;
  rowDepth: number;
  rise: number;
  standBase: number;
}

export function venueBounds(L: PoolLayout): VenueBounds {
  const x0 = L.startX - 4.4;
  const x1 = L.endX + 4.2;
  const span = L.endX - L.startX;
  return {
    x0,
    x1,
    deckY: L.halfWidth + 5.0,
    ceilingZ: L.deckZ + 13.0,
    rigZ: L.deckZ + 10.2,
    trussX: [0.17, 0.39, 0.61, 0.83].map((f) => L.startX + f * span),
    rows: 14,
    rowDepth: 0.9,
    rise: 0.5,
    standBase: L.deckZ + 1.3,
  };
}

function canvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] | null {
  if (typeof document === 'undefined') return null;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const g = c.getContext('2d', { willReadFrequently: true });
  return g ? [c, g] : null;
}

const FONT = '"Helvetica Neue", "Segoe UI", Arial, sans-serif';

export function ribbonTexture(): CanvasTexture | null {
  const cg = canvas(2048, 128);
  if (!cg) return null;
  const [c, g] = cg;
  const grad = g.createLinearGradient(0, 0, c.width, 0);
  grad.addColorStop(0, '#03102a');
  grad.addColorStop(0.5, '#08265a');
  grad.addColorStop(1, '#03102a');
  g.fillStyle = grad;
  g.fillRect(0, 0, c.width, c.height);
  const words = ['OLYMPICBENCH', '25M FREESTYLE', 'FINAL', 'HUMANOID AQUATICS'];
  g.font = `800 72px ${FONT}`;
  g.textBaseline = 'middle';
  // whole words only, spread evenly, so the repeating ribbon never shows a cut word
  const gap = 90;
  const widths: number[] = [];
  let total = 0;
  for (let i = 0; ; i++) {
    const w = g.measureText(words[i % words.length]).width + gap;
    if (total + w > c.width) break;
    widths.push(w);
    total += w;
  }
  const pad = (c.width - total) / Math.max(1, widths.length);
  let x = 20;
  widths.forEach((w, i) => {
    const word = words[i % words.length];
    g.fillStyle = i % 2 ? '#7fe3ff' : '#ffffff';
    g.fillText(word, x, 68);
    const dot = x + w - gap / 2 + pad / 2;
    g.fillStyle = '#ffcc33';
    g.beginPath();
    g.arc(dot, 64, 9, 0, Math.PI * 2);
    g.fill();
    x += w + pad;
  });
  const t = new CanvasTexture(c);
  t.colorSpace = SRGBColorSpace;
  t.wrapS = RepeatWrapping;
  t.anisotropy = 8;
  return t;
}

export function boardTexture(entrants: Entrant[], laneOf: (i: number) => number): CanvasTexture | null {
  const cg = canvas(2048, 1024);
  if (!cg) return null;
  const [c, g] = cg;
  g.fillStyle = '#020713';
  g.fillRect(0, 0, c.width, c.height);
  const grad = g.createLinearGradient(0, 0, 0, 220);
  grad.addColorStop(0, '#0c3d8a');
  grad.addColorStop(1, '#071b40');
  g.fillStyle = grad;
  g.fillRect(0, 0, c.width, 210);
  g.fillStyle = '#ffffff';
  g.font = `800 112px ${FONT}`;
  g.textBaseline = 'middle';
  g.fillText('25M FREESTYLE', 70, 108);
  g.fillStyle = '#ffcc33';
  g.font = `700 84px ${FONT}`;
  g.textAlign = 'right';
  g.fillText('FINAL', c.width - 70, 108);
  g.textAlign = 'left';
  const rows = entrants.map((e, i) => ({ lane: laneOf(i), name: e.info.displayName, color: e.info.team.primary }));
  rows.sort((a, b) => a.lane - b.lane);
  const rowH = Math.min(96, 760 / Math.max(1, rows.length));
  rows.forEach((r, k) => {
    const y = 250 + k * rowH + rowH / 2;
    g.fillStyle = k % 2 ? '#081226' : '#0a1830';
    g.fillRect(40, y - rowH / 2 + 4, c.width - 80, rowH - 8);
    g.fillStyle = '#7fe3ff';
    g.font = `800 ${Math.round(rowH * 0.62)}px ${FONT}`;
    g.fillText(String(r.lane), 80, y + 2);
    g.fillStyle = r.color || '#ffffff';
    g.fillRect(190, y - rowH * 0.3, 14, rowH * 0.6);
    g.fillStyle = '#ffffff';
    g.font = `700 ${Math.round(rowH * 0.55)}px ${FONT}`;
    g.fillText(r.name.toUpperCase(), 240, y + 2);
  });
  const t = new CanvasTexture(c);
  t.colorSpace = SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

/** A piece of end-wall dressing: which end (-1 start, +1 finish) and what it is. */
export interface EndPiece {
  obj: Mesh;
  side: -1 | 1;
  kind: 'wall' | 'ribbon' | 'video';
}

export interface Venue {
  group: Group;
  /** end-wall dressing */
  ends: EndPiece[];
  time: ReturnType<typeof uniform>;
  rig: LightRig;
  crowd: Crowd;
  deck: DeckDressing;
  dispose(): void;
}

/** Seat positions on both side stands (yaw faces the pool). */
export function standSeats(V: VenueBounds, occupancy: number, seed: number): CrowdSeat[] {
  const R = rng(seed, 17);
  const seats: CrowdSeat[] = [];
  const pitch = 0.56;
  for (const side of [1, -1]) {
    for (let r = 0; r < V.rows; r++) {
      const y = side * (V.deckY + 0.3 + r * V.rowDepth + V.rowDepth * 0.55);
      const z = V.standBase + r * V.rise;
      for (let x = V.x0 + 0.6; x < V.x1 - 0.5; x += pitch) {
        // aisles every 7 m
        if (fract7(x - V.x0) < 1.0) continue;
        if (R() < occupancy) seats.push({ pos: new Vector3(x + (R() - 0.5) * 0.1, y, z), yaw: side > 0 ? -Math.PI / 2 : Math.PI / 2 });
      }
    }
  }
  return seats;
}

function fract7(v: number): number {
  return ((v % 7) + 7) % 7;
}

export function buildVenue(L: PoolLayout, entrants: Entrant[], laneOf: (i: number) => number, tier: QualityTier): Venue {
  const group = new Group();
  group.name = 'swim:venue';
  const time = uniform(0);
  const V = venueBounds(L);
  const disposables: { dispose(): void }[] = [];
  const keep = <T extends { dispose(): void }>(x: T) => (disposables.push(x), x);
  const D = L.deckZ;
  const len = V.x1 - V.x0;
  const cx = (V.x0 + V.x1) / 2;
  const standDepth = V.rows * V.rowDepth;
  const hallY = V.deckY + 0.3 + standDepth + 0.6;
  const standTop = V.standBase + (V.rows - 1) * V.rise;

  // ---- stands: risers with blue seat rows, aisles, a back wall -----------------------------
  const standMat = keep(new MeshStandardNodeMaterial({ roughness: 0.75, metalness: 0.05 }));
  standMat.name = 'swim:stands';
  {
    const seat = fract(positionWorld.x.mul(1 / 0.56));
    const seatMask = smoothstep(0.12, 0.2, seat).mul(smoothstep(0.88, 0.8, seat));
    const aisle = smoothstep(0.0, 0.05, fract(positionWorld.x.sub(V.x0).div(7))).mul(smoothstep(1.0 / 7, 0.9 / 7, fract(positionWorld.x.sub(V.x0).div(7))));
    const seatCol = mix(vec3(0.05, 0.055, 0.065), vec3(0.03, 0.1, 0.32), seatMask);
    standMat.colorNode = mix(seatCol, vec3(0.08, 0.085, 0.09), aisle);
  }
  const standGeos: BufferGeometry[] = [];
  for (const side of [1, -1]) {
    for (let r = 0; r < V.rows; r++) {
      const y = side * (V.deckY + 0.3 + r * V.rowDepth + V.rowDepth / 2);
      const top = V.standBase + r * V.rise;
      standGeos.push(new BoxGeometry(len, V.rowDepth, top - D + 0.3).translate(cx, y, (top + D - 0.3) / 2));
    }
    // back wall up to the roof
    standGeos.push(new BoxGeometry(len, 0.6, V.ceilingZ - D).translate(cx, side * (hallY + 0.3), (V.ceilingZ + D) / 2));
  }
  const stands = new Mesh(keep(mergeGeometries(standGeos)), standMat);
  standGeos.forEach((g) => g.dispose());
  stands.name = 'swim:stands';
  stands.receiveShadow = true;
  group.add(stands);

  // stand-front barrier (dark glass panel) carrying the LED ribbon
  const barrierMat = keep(new MeshStandardNodeMaterial({ color: new Color(0.02, 0.025, 0.035), roughness: 0.15, metalness: 0.4 }));
  const barrierGeo = keep(
    mergeGeometries([1, -1].map((side) => new BoxGeometry(len, 0.2, V.standBase - D + 0.45).translate(cx, side * (V.deckY + 0.1), (D + V.standBase + 0.45) / 2))),
  );
  group.add(new Mesh(barrierGeo, barrierMat));

  // ---- end walls: acoustic panels with lit edge strips ---------------------------------------
  const wallMat = keep(new MeshStandardNodeMaterial({ roughness: 0.85, metalness: 0.0 }));
  wallMat.name = 'swim:end-walls';
  {
    const wp = positionWorld;
    // vertical slats (8 per metre) on 2.4 x 1.2 m panels
    const slat = smoothstep(0.0, 0.2, fract(wp.y.mul(8))).mul(smoothstep(1.0, 0.75, fract(wp.y.mul(8))));
    const py = fract(wp.y.div(2.4));
    const pz = fract(wp.z.sub(D).div(1.2));
    const w = max(fwidth(wp.y).add(fwidth(wp.z)), 0.002).mul(1.5);
    const seam = max(smoothstep(w.mul(1.0 / 2.4).mul(2), float(0), abs(py.sub(0.5)).sub(0.5).abs()), smoothstep(w.mul(1.0 / 1.2).mul(2), float(0), abs(pz.sub(0.5)).sub(0.5).abs()));
    const base = mix(vec3(0.016, 0.017, 0.022), vec3(0.028, 0.03, 0.038), slat);
    wallMat.colorNode = mix(base, vec3(0.006), seam);
    // emissive strips: horizontal at two heights, faint verticals every 9.6 m between them
    const lineW = max(fwidth(wp.z), 0.003);
    const hz = (h: number) => smoothstep(lineW.mul(1.5).add(0.012), float(0.012), abs(wp.z.sub(D + h)));
    const vy = smoothstep(max(fwidth(wp.y), 0.003).mul(1.5).add(0.012), float(0.012), abs(fract(wp.y.div(9.6).add(0.5)).sub(0.5).mul(9.6)));
    const above = smoothstep(D + 2.9, D + 3.0, wp.z).mul(smoothstep(D + 10.7, D + 10.6, wp.z));
    const strips = max(max(hz(3.0), hz(10.6)), vy.mul(above).mul(0.25));
    // warm uplighters on the 3 m strip every 4.8 m: soft scallops that widen and fade upwards,
    // brushed by the slats
    const hUp = max(wp.z.sub(D + 3.0), float(0));
    const bay = abs(fract(wp.y.div(4.8)).sub(0.5)).mul(4.8);
    const spread = hUp.mul(0.32).add(0.18);
    const scallop = smoothstep(spread, spread.mul(0.15), bay)
      .mul(smoothstep(D + 2.95, D + 3.15, wp.z))
      .mul(float(1).div(hUp.mul(0.55).add(1).mul(hUp.mul(0.55).add(1))))
      .mul(slat.mul(0.35).add(0.65));
    wallMat.emissiveNode = vec3(0.15, 0.55, 1.6).mul(strips).mul(2.2).add(vec3(1.0, 0.72, 0.42).mul(scallop).mul(0.55));
  }
  const wallGeo = keep(new BoxGeometry(0.4, 2 * hallY + 0.6, V.ceilingZ - D + 0.4));
  // end-wall dressing (panels, ribbons, video walls) can move onto a larger hall's end walls
  const ends: EndPiece[] = [];
  for (const [x, side] of [
    [V.x0 - 0.2, -1],
    [V.x1 + 0.2, 1],
  ] as const) {
    const w = new Mesh(wallGeo, wallMat);
    w.position.set(x, 0, (V.ceilingZ + D) / 2);
    w.receiveShadow = true;
    w.name = 'swim:end-wall';
    ends.push({ obj: w, side, kind: 'wall' });
    group.add(w);
  }

  // ---- roof ----------------------------------------------------------------------------------
  const roofMat = keep(new MeshStandardNodeMaterial({ roughness: 0.9 }));
  {
    const wp = positionWorld;
    const bay = smoothstep(0.0, 0.04, fract(wp.x.div(3.0))).mul(smoothstep(1.0, 0.96, fract(wp.x.div(3.0))));
    roofMat.colorNode = mix(vec3(0.004, 0.005, 0.008), vec3(0.012, 0.014, 0.02), bay);
  }
  const roof = new Mesh(keep(new PlaneGeometry(len + 2, 2 * hallY + 2)), roofMat);
  roof.rotation.x = Math.PI;
  roof.position.set(cx, 0, V.ceilingZ);
  group.add(roof);

  // ---- LED ribbons: stand fronts, upper fascias, end walls ------------------------------------
  const ribbon = ribbonTexture();
  if (ribbon) {
    keep(ribbon);
    const mk = (scale: number, speed: number, gain: number) => {
      const mat = keep(new MeshBasicNodeMaterial());
      mat.name = 'swim:ribbon';
      const u = uv();
      mat.colorNode = texture(ribbon, vec2(u.x.mul(scale).add(time.mul(speed)), u.y)).rgb.mul(gain);
      return mat;
    };
    const front = mk(len / 16, 0.05, 2.4);
    const fascia = mk(len / 10, -0.03, 1.6);
    const geoF = keep(new PlaneGeometry(len, 0.55));
    const geoU = keep(new PlaneGeometry(len, 0.8));
    for (const side of [1, -1]) {
      const b = new Mesh(geoF, front);
      b.rotation.set(Math.PI / 2, side > 0 ? Math.PI : 0, 0);
      b.position.set(cx, side * (V.deckY - 0.005), D + 0.82);
      const u = new Mesh(geoU, fascia);
      u.rotation.set(Math.PI / 2, side > 0 ? Math.PI : 0, 0);
      u.position.set(cx, side * (hallY - 0.02), standTop + 2.4);
      group.add(b, u);
    }
    const endMat = mk((2 * V.deckY) / 16, 0.04, 2.0);
    const geoE = keep(new PlaneGeometry(2 * V.deckY, 0.5));
    for (const [x, rot] of [
      [V.x1, -Math.PI / 2],
      [V.x0, Math.PI / 2],
    ] as const) {
      const e = new Mesh(geoE, endMat);
      e.rotation.set(Math.PI / 2, rot, 0);
      e.position.set(x + (rot < 0 ? -0.01 : 0.01), 0, D + 1.2);
      e.name = 'swim:end-ribbon';
      ends.push({ obj: e, side: rot < 0 ? 1 : -1, kind: 'ribbon' });
      group.add(e);
    }
  }

  // ---- video walls at both ends ----------------------------------------------------------------
  const board = boardTexture(entrants, laneOf);
  if (board) {
    keep(board);
    const mat = keep(new MeshBasicNodeMaterial());
    mat.name = 'swim:video-wall';
    const px = uv().mul(vec2(320, 144));
    const grid = smoothstep(0.0, 0.25, fract(px.x)).mul(smoothstep(0.0, 0.25, fract(px.y))).mul(0.3).add(0.7);
    mat.colorNode = texture(board).rgb.mul(2.2).mul(grid);
    const geo = keep(new PlaneGeometry(13.5, 6.1));
    const frameMat = keep(new MeshStandardNodeMaterial({ color: new Color(0.02, 0.022, 0.03), roughness: 0.35, metalness: 0.7 }));
    const frameGeo = keep(new BoxGeometry(0.3, 14.1, 6.7));
    for (const [x, rot] of [
      [V.x1, -Math.PI / 2],
      [V.x0, Math.PI / 2],
    ] as const) {
      const w = new Mesh(geo, mat);
      w.rotation.set(Math.PI / 2, rot, 0);
      w.position.set(x + (rot < 0 ? -0.17 : 0.17), 0, D + 6.4);
      w.name = 'swim:video-wall';
      const f = new Mesh(frameGeo, frameMat);
      f.position.set(x + (rot < 0 ? -0.0 : 0.0), 0, D + 6.4);
      const side = rot < 0 ? 1 : -1;
      ends.push({ obj: w, side, kind: 'video' }, { obj: f, side, kind: 'video' });
      group.add(f, w);
    }
  }

  // ---- crowd, rig, deck ------------------------------------------------------------------------
  const palette = [...new Set(entrants.map((e) => e.info.team.primary))].map((c) => new Color(c));
  palette.push(new Color('#1f8fc8'), new Color('#e8eaee'), new Color('#1f3f9c'));
  const seats = standSeats(V, tier === 'low' ? 0.45 : 0.86, 42 + entrants.length);
  const crowd = buildCrowd(seats, tier, palette);
  group.add(crowd.group);
  const rig = buildLightRig(L, V, tier);
  group.add(rig.group);
  const deck = buildDeck(L, V, tier, { ribbon, board });
  group.add(deck.group);

  return {
    group,
    ends,
    time,
    rig,
    crowd,
    deck,
    dispose() {
      disposables.forEach((d) => d.dispose());
      crowd.dispose();
      rig.dispose();
      deck.dispose();
      group.removeFromParent();
    },
  };
}
