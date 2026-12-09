// Canvas-generated textures for the velodrome: LED ad boards, ring board, gantry checkers,
// distance boards and the live start clock. Generated at runtime (no downloads).
import { CanvasTexture, ClampToEdgeWrapping, RepeatWrapping, SRGBColorSpace } from 'three/webgpu';

const FONT = '"Inter", "Helvetica Neue", "Arial Narrow", Arial, sans-serif';

function canvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('cycling: 2d canvas unavailable');
  return [c, ctx];
}

function tex(c: HTMLCanvasElement, repeat = false): CanvasTexture {
  const t = new CanvasTexture(c);
  t.colorSpace = SRGBColorSpace;
  t.anisotropy = 8;
  t.wrapS = repeat ? RepeatWrapping : ClampToEdgeWrapping;
  t.wrapT = ClampToEdgeWrapping;
  return t;
}

export interface BoardSegment {
  text: string;
  bg: string;
  fg: string;
  accent?: string;
}

export const AD_SEGMENTS: BoardSegment[] = [
  { text: 'OLYMPICBENCH', bg: '#0b1426', fg: '#ffffff', accent: '#f2c230' },
  { text: 'TRACK CYCLING', bg: '#f2c230', fg: '#0b1426' },
  { text: '60 m TIME TRIAL', bg: '#101a30', fg: '#e8eef8', accent: '#3f9bd6' },
  { text: 'UNITREE G1 · MUJOCO', bg: '#0d0f14', fg: '#9fb3cc' },
  { text: 'OLYMPICBENCH', bg: '#c8202f', fg: '#ffffff' },
  { text: 'NIGHT FINAL', bg: '#0b1426', fg: '#f2c230' },
];

/** Horizontal LED board strip: segments laid out left to right, repeats along s. */
export function adBoardTexture(segments = AD_SEGMENTS, segW = 1024, h = 128): CanvasTexture {
  const [c, ctx] = canvas(segW * segments.length, h);
  segments.forEach((seg, i) => {
    const x0 = i * segW;
    ctx.fillStyle = seg.bg;
    ctx.fillRect(x0, 0, segW, h);
    if (seg.accent) {
      ctx.fillStyle = seg.accent;
      ctx.fillRect(x0, 0, segW * 0.035, h);
      ctx.fillRect(x0 + segW * 0.965, 0, segW * 0.035, h);
    }
    ctx.fillStyle = seg.fg;
    ctx.font = `900 ${Math.round(h * 0.56)}px ${FONT}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(seg.text, x0 + segW / 2, h * 0.53, segW * 0.86);
  });
  // LED pixel grid
  ctx.fillStyle = 'rgba(0,0,0,0.22)';
  for (let y = 0; y < h; y += 4) ctx.fillRect(0, y, c.width, 1);
  for (let x = 0; x < c.width; x += 4) ctx.fillRect(x, 0, 1, h);
  return tex(c, true);
}

/** Tall ring board between tiers: thin bright stripes and the event name. */
export function ringBoardTexture(): CanvasTexture {
  const w = 4096;
  const h = 128;
  const [c, ctx] = canvas(w, h);
  const g = ctx.createLinearGradient(0, 0, w, 0);
  g.addColorStop(0, '#0a1a3a');
  g.addColorStop(0.5, '#0d2c63');
  g.addColorStop(1, '#0a1a3a');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = '#f2c230';
  ctx.fillRect(0, 0, w, 6);
  ctx.fillRect(0, h - 6, w, 6);
  ctx.font = `800 ${Math.round(h * 0.5)}px ${FONT}`;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#e9f0ff';
  const items = ['OLYMPICBENCH', 'TRACK CYCLING · 60 m', 'NIGHT FINAL', 'OLYMPICBENCH', 'VELODROME'];
  items.forEach((t, i) => {
    ctx.textAlign = 'center';
    ctx.fillText(t, (w / items.length) * (i + 0.5), h * 0.54);
  });
  return tex(c, true);
}

/** Black/white checker band for the finish gantry (n blocks along u). */
export function checkerTexture(n: number): CanvasTexture {
  const [c, ctx] = canvas(Math.max(64, n * 32), 64);
  const bw = c.width / n;
  for (let i = 0; i < n; i++) {
    ctx.fillStyle = i % 2 === 0 ? '#141418' : '#f5f5f5';
    ctx.fillRect(i * bw, 0, bw, 64);
  }
  const t = tex(c, false);
  return t;
}

/** Distance board (e.g. "10 m") for posts on the barrier and the infield. */
export function distanceTexture(label: string, bg = '#f2c230', fg = '#0b1426'): CanvasTexture {
  const [c, ctx] = canvas(256, 128);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, 256, 128);
  ctx.fillStyle = fg;
  ctx.font = `900 84px ${FONT}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, 128, 70, 236);
  return tex(c);
}

/** Lane number decals painted behind the start line. */
export function laneNumberTexture(n: number): CanvasTexture {
  const [c, ctx] = canvas(256, 256);
  ctx.clearRect(0, 0, 256, 256);
  ctx.fillStyle = '#ffffff';
  ctx.font = `900 220px ${FONT}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(String(n), 128, 140);
  return tex(c);
}

/** Live start clock face: countdown digits and five lights. */
export class ClockFace {
  readonly texture: CanvasTexture;
  private readonly ctx: CanvasRenderingContext2D;
  private last = '';

  constructor() {
    const [c, ctx] = canvas(256, 256);
    this.ctx = ctx;
    this.texture = tex(c);
    this.draw(-5);
  }

  /** T = broadcast time (0 = start signal) */
  draw(T: number): void {
    // same predicate as the gate lamps: held on red through the signal instant, GO once T > 0
    const go = T > 0;
    const lit = go ? 0 : Math.max(1, Math.min(5, Math.ceil(-T)));
    const label = !go ? String(lit) : T < 1.2 ? 'GO' : T.toFixed(T < 10 ? 2 : 1);
    const key = `${label}|${lit}`;
    if (key === this.last) return;
    this.last = key;
    const ctx = this.ctx;
    ctx.fillStyle = '#05070b';
    ctx.fillRect(0, 0, 256, 256);
    ctx.strokeStyle = '#1d2633';
    ctx.lineWidth = 6;
    ctx.strokeRect(6, 6, 244, 244);
    // five lamps along the top: red while counting down, green on GO
    for (let i = 0; i < 5; i++) {
      const on = go ? T < 1.2 : i >= 5 - lit;
      ctx.fillStyle = on ? (go ? '#29ff6a' : '#ff2a2a') : '#24161a';
      ctx.beginPath();
      ctx.arc(40 + i * 44, 44, 16, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = go && T < 1.2 ? '#29ff6a' : '#ffd23a';
    ctx.font = `900 ${label.length > 3 ? 84 : 132}px ${FONT}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, 128, 160, 236);
    this.texture.needsUpdate = true;
  }

  dispose(): void {
    this.texture.dispose();
  }
}

/** Infield floor graphic: event wordmark and a centre circle (white on transparent). */
export function infieldGraphicTexture(): CanvasTexture {
  const [c, g] = canvas(2048, 640);
  g.clearRect(0, 0, c.width, c.height);
  g.strokeStyle = 'rgba(255,255,255,0.9)';
  g.lineWidth = 10;
  g.beginPath();
  g.arc(1024, 320, 250, 0, Math.PI * 2);
  g.stroke();
  g.fillStyle = 'rgba(255,255,255,0.95)';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.font = `800 150px ${FONT}`;
  g.fillText('OLYMPICBENCH', 1024, 250);
  g.font = `600 70px ${FONT}`;
  g.fillText('TRACK CYCLING  ·  60 m TIME TRIAL', 1024, 420);
  return tex(c);
}

/** Team pen backboard: team name in white on the team colour, a darker base band. */
export function teamBoardTexture(name: string, primary: string): CanvasTexture {
  const [c, g] = canvas(1024, 160);
  g.fillStyle = primary;
  g.fillRect(0, 0, 1024, 160);
  const grad = g.createLinearGradient(0, 0, 0, 160);
  grad.addColorStop(0, 'rgba(255,255,255,0.18)');
  grad.addColorStop(0.5, 'rgba(0,0,0,0)');
  grad.addColorStop(1, 'rgba(0,0,0,0.45)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 1024, 160);
  g.fillStyle = 'rgba(6,8,12,0.85)';
  g.fillRect(0, 128, 1024, 32);
  g.fillStyle = '#ffffff';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.font = `900 76px ${FONT}`;
  g.fillText(name.toUpperCase(), 512, 66, 960);
  g.font = `700 20px ${FONT}`;
  g.fillStyle = 'rgba(255,255,255,0.7)';
  g.fillText('TEAM AREA  ·  OLYMPICBENCH  ·  TRACK CYCLING', 512, 145, 980);
  return tex(c);
}

/**
 * Backlit sponsor panel on the finish gantry (repeats along the beam): FINISH and the event
 * wordmark between yellow rules on deep navy.
 */
export function gantryPanelTexture(): CanvasTexture {
  const [c, g] = canvas(2048, 128);
  const grad = g.createLinearGradient(0, 0, 0, 128);
  grad.addColorStop(0, '#0d1a36');
  grad.addColorStop(1, '#060c1c');
  g.fillStyle = grad;
  g.fillRect(0, 0, 2048, 128);
  g.fillStyle = '#f2c230';
  g.fillRect(0, 6, 2048, 5);
  g.fillRect(0, 117, 2048, 5);
  g.textBaseline = 'middle';
  g.textAlign = 'center';
  const items: [string, string][] = [
    ['FINISH', '#ffffff'],
    ['OLYMPICBENCH', '#f2c230'],
    ['FINISH', '#ffffff'],
    ['TRACK CYCLING', '#9ec9ff'],
  ];
  const w = 2048 / items.length;
  items.forEach(([t, col], i) => {
    g.font = `900 ${t.length > 8 ? 58 : 70}px ${FONT}`;
    g.fillStyle = col;
    g.fillText(t, w * (i + 0.5), 66, w - 60);
    // separators: a small checker flag between items
    const x0 = w * (i + 1) - 18;
    for (let k = 0; k < 6; k++) {
      g.fillStyle = (k + Math.floor(k / 3)) % 2 ? '#e8e8e8' : '#111317';
      g.fillRect(x0 + (k % 3) * 12, 46 + Math.floor(k / 3) * 18, 12, 18);
    }
  });
  return tex(c, true);
}

/** Amber LED timing display on the finish gantry: the race clock, frozen on the first finish. */
export class TimingDisplay {
  readonly texture: CanvasTexture;
  private readonly ctx: CanvasRenderingContext2D;
  private last = '';

  constructor() {
    const [c, ctx] = canvas(512, 64);
    this.ctx = ctx;
    this.texture = tex(c);
    this.draw(-1, null);
  }

  /** T = broadcast time; first = time of the first finish (the clock stops there) */
  draw(T: number, first: number | null): void {
    const stopped = first !== null && T >= first;
    const t = Math.max(0, stopped ? (first as number) : T);
    const label = T <= 0 ? '0.000' : t.toFixed(3);
    const key = `${label}|${stopped}`;
    if (key === this.last) return;
    this.last = key;
    const g = this.ctx;
    g.fillStyle = '#020305';
    g.fillRect(0, 0, 512, 64);
    // LED dot lattice behind the digits
    g.fillStyle = '#0d0a06';
    for (let y = 4; y < 64; y += 6) for (let x = 4; x < 512; x += 6) g.fillRect(x, y, 3, 3);
    g.font = `800 50px "JetBrains Mono", "DejaVu Sans Mono", "Menlo", monospace`;
    g.textBaseline = 'middle';
    g.textAlign = 'right';
    g.fillStyle = stopped ? '#ffd23a' : '#ff9a1f';
    g.fillText(label, 404, 35);
    g.textAlign = 'left';
    g.font = `800 26px ${FONT}`;
    g.fillStyle = stopped ? '#ffd23a' : '#a86512';
    g.fillText(stopped ? 'FINAL' : 'TIME', 420, 35);
    g.fillStyle = '#ff9a1f';
    g.fillRect(14, 22, 20, 20);
    this.texture.needsUpdate = true;
  }

  dispose(): void {
    this.texture.dispose();
  }
}
