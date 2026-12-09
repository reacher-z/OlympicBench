// Canvas-drawn LED content for the triathlon course: perimeter board ribbons (event wordmark
// and the agents on the start list, no third-party brand marks), arch fascias, live timing
// clocks and lane plates. Generated at runtime: no downloads.
import { CanvasTexture, ClampToEdgeWrapping, NearestFilter, RepeatWrapping, SRGBColorSpace } from 'three/webgpu';

const FONT = `'Barlow Condensed', 'Roboto Condensed', 'Arial Narrow', 'Liberation Sans Narrow', 'DejaVu Sans Condensed', sans-serif`;

/**
 * Largest canvas edge the course draws. WebGPU guarantees maxTextureDimension2D >= 8192 and
 * WebGL2 often less; every course texture stays at or under 4096 whatever the line-up size.
 */
export const MAX_CANVAS = 4096;
/** Perimeter board panel size (px) and the board height (m) the panels are drawn for. */
export const PANEL_W = 768;
export const PANEL_H = 112;

function canvas(w: number, h: number): [HTMLCanvasElement | OffscreenCanvas, CanvasRenderingContext2D] {
  if (w > MAX_CANVAS || h > MAX_CANVAS) throw new Error(`tri: canvas ${w}x${h} exceeds ${MAX_CANVAS}`);
  const c: HTMLCanvasElement | OffscreenCanvas =
    typeof document !== 'undefined' ? Object.assign(document.createElement('canvas'), { width: w, height: h }) : new OffscreenCanvas(w, h);
  return [c, c.getContext('2d', { willReadFrequently: true }) as CanvasRenderingContext2D];
}

function tex(c: HTMLCanvasElement | OffscreenCanvas, repeat = false): CanvasTexture {
  const t = new CanvasTexture(c as HTMLCanvasElement);
  t.colorSpace = SRGBColorSpace;
  t.wrapS = repeat ? RepeatWrapping : ClampToEdgeWrapping;
  t.wrapT = ClampToEdgeWrapping;
  t.anisotropy = 8;
  t.needsUpdate = true;
  return t;
}

export interface BoardPanel {
  text: string;
  sub?: string;
  bg: string;
  fg: string;
  accent?: string;
}

/**
 * Splits a board's panels into ribbons of at most `maxW` px, as evenly as possible (each
 * ribbon is one texture on its own run of boards).
 */
export function ribbonChunks<T>(panels: readonly T[], panelW = PANEL_W, maxW = MAX_CANVAS): T[][] {
  if (!panels.length) return [];
  const per = Math.max(1, Math.floor(maxW / panelW));
  const n = Math.ceil(panels.length / per);
  const size = Math.ceil(panels.length / n);
  const out: T[][] = [];
  for (let i = 0; i < panels.length; i += size) out.push(panels.slice(i, i + size));
  return out;
}

/** Perimeter LED ribbon: panels of the event wordmark and the start list (at most MAX_CANVAS wide). */
export function boardRibbon(panels: BoardPanel[], panelW = PANEL_W, h = PANEL_H): CanvasTexture {
  const [c, ctx] = canvas(panelW * panels.length, h);
  panels.forEach((p, i) => {
    const x = i * panelW;
    const g = ctx.createLinearGradient(x, 0, x, h);
    g.addColorStop(0, p.bg);
    g.addColorStop(1, shade(p.bg, -0.25));
    ctx.fillStyle = g;
    ctx.fillRect(x, 0, panelW, h);
    if (p.accent) {
      ctx.fillStyle = p.accent;
      ctx.fillRect(x, h - 10, panelW, 10);
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x + h * 0.7, 0);
      ctx.lineTo(x + h * 0.35, h - 10);
      ctx.lineTo(x, h - 10);
      ctx.closePath();
      ctx.fill();
    }
    ctx.fillStyle = p.fg;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const cx = x + panelW / 2 + (p.accent ? h * 0.18 : 0);
    if (p.sub) {
      ctx.font = `800 ${Math.round(h * 0.5)}px ${FONT}`;
      ctx.fillText(p.text, cx, h * 0.4, panelW * 0.82);
      ctx.globalAlpha = 0.8;
      ctx.font = `600 ${Math.round(h * 0.2)}px ${FONT}`;
      ctx.fillText(p.sub, cx, h * 0.8, panelW * 0.8);
      ctx.globalAlpha = 1;
    } else {
      ctx.font = `800 ${Math.round(h * 0.6)}px ${FONT}`;
      ctx.fillText(p.text, cx, h * 0.54, panelW * 0.84);
    }
    ctx.fillStyle = 'rgba(0,0,0,0.45)';
    ctx.fillRect(x + panelW - 4, 0, 4, h);
  });
  return tex(c, true);
}

function shade(hex: string, k: number): string {
  const n = parseInt(hex.replace('#', ''), 16);
  const f = (v: number) => Math.max(0, Math.min(255, Math.round(v * (1 + k))));
  const r = f((n >> 16) & 255);
  const g = f((n >> 8) & 255);
  const b = f(n & 255);
  return `rgb(${r},${g},${b})`;
}

/** Board panels for a start list: event wordmarks interleaved with each agent's name in its colours. */
export function startListPanels(agents: { name: string; primary: string; secondary: string }[]): BoardPanel[] {
  const fixed: BoardPanel[] = [
    { text: 'OLYMPICBENCH', sub: 'TRIATHLON  ·  NIGHT FINAL', bg: '#0a1636', fg: '#ffffff', accent: '#ffc233' },
    { text: 'SWIM · BIKE · RUN', bg: '#0b0f18', fg: '#3fe0ff' },
    { text: 'NIGHT FINAL', bg: '#c8102e', fg: '#ffffff' },
    { text: 'REPLAYED LIVE', sub: 'PHYSICS AT 500 HZ', bg: '#f2f3f6', fg: '#0a1636', accent: '#2a7fff' },
  ];
  const out: BoardPanel[] = [];
  const n = Math.max(fixed.length, agents.length);
  for (let i = 0; i < n; i++) {
    out.push(fixed[i % fixed.length]);
    const a = agents[i % Math.max(1, agents.length)];
    if (a) out.push({ text: a.name.toUpperCase(), sub: 'OLYMPICBENCH  ·  TRIATHLON', bg: darken(a.primary), fg: '#ffffff', accent: a.secondary });
  }
  return out;
}

function darken(hex: string): string {
  return shade(hex.startsWith('#') ? hex : '#203050', -0.35);
}

/** Arch fascia: big label + small line, with chevrons, on a dark LED field. */
export function fasciaTexture(label: string, line: string, color: string, w = 2048, h = 256): CanvasTexture {
  const [c, ctx] = canvas(w, h);
  ctx.fillStyle = '#05070c';
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, w, 14);
  ctx.fillRect(0, h - 14, w, 14);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = `800 ${Math.round(h * 0.52)}px ${FONT}`;
  ctx.fillStyle = '#ffffff';
  ctx.fillText(label, w / 2, h * 0.44, w * 0.6);
  ctx.font = `600 ${Math.round(h * 0.17)}px ${FONT}`;
  ctx.fillStyle = color;
  ctx.fillText(line, w / 2, h * 0.82, w * 0.8);
  // chevrons on both ends
  ctx.fillStyle = color;
  for (let k = 0; k < 4; k++) {
    for (const side of [0, 1]) {
      const x0 = side ? w - 120 - k * 70 : 60 + k * 70;
      ctx.globalAlpha = 0.35 + 0.18 * k;
      ctx.beginPath();
      ctx.moveTo(x0, h * 0.25);
      ctx.lineTo(x0 + 34, h * 0.5);
      ctx.lineTo(x0, h * 0.75);
      ctx.lineTo(x0 + 18, h * 0.75);
      ctx.lineTo(x0 + 52, h * 0.5);
      ctx.lineTo(x0 + 18, h * 0.25);
      ctx.closePath();
      ctx.fill();
    }
  }
  ctx.globalAlpha = 1;
  return tex(c);
}

/** Fascia side band: accent edges and a run of chevrons, tiled along the beam (aspect 4:1). */
export function chevronTile(color: string, w = 256, h = 64): CanvasTexture {
  const [c, ctx] = canvas(w, h);
  ctx.fillStyle = '#05070c';
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, w, Math.round(h * 0.055));
  ctx.fillRect(0, h - Math.round(h * 0.055), w, Math.round(h * 0.055));
  for (let k = 0; k < 4; k++) {
    const x0 = 18 + k * 60;
    ctx.globalAlpha = 0.18 + 0.1 * k;
    ctx.beginPath();
    ctx.moveTo(x0, h * 0.3);
    ctx.lineTo(x0 + 16, h * 0.5);
    ctx.lineTo(x0, h * 0.7);
    ctx.lineTo(x0 + 9, h * 0.7);
    ctx.lineTo(x0 + 25, h * 0.5);
    ctx.lineTo(x0 + 9, h * 0.3);
    ctx.closePath();
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  return tex(c, true);
}

/** Live timing clock: race time in big seven-segment style digits, redrawn every 0.1 s. */
export class LedClock {
  readonly texture: CanvasTexture;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly w: number;
  private readonly h: number;
  private last = '';

  constructor(
    private readonly label: string,
    private readonly color = '#ffcf3a',
    w = 1024,
    h = 256,
  ) {
    const [c, ctx] = canvas(w, h);
    this.ctx = ctx;
    this.w = w;
    this.h = h;
    this.texture = tex(c);
    this.draw(0);
  }

  static format(T: number): string {
    const t = Math.max(0, T);
    const m = Math.floor(t / 60);
    const s = t - m * 60;
    return `${m}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
  }

  draw(T: number): void {
    const s = LedClock.format(T);
    if (s === this.last) return;
    this.last = s;
    const { ctx, w, h } = this;
    ctx.fillStyle = '#030406';
    ctx.fillRect(0, 0, w, h);
    // dot matrix backdrop
    ctx.fillStyle = '#0c0f15';
    for (let y = 6; y < h; y += 12) for (let x = 6; x < w; x += 12) ctx.fillRect(x, y, 6, 6);
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.font = `700 ${Math.round(h * 0.26)}px ${FONT}`;
    ctx.fillStyle = '#ffffff';
    ctx.fillText(this.label, 34, h * 0.5, w * 0.3);
    ctx.textAlign = 'right';
    ctx.font = `700 ${Math.round(h * 0.78)}px 'DejaVu Sans Mono', 'Liberation Mono', monospace`;
    ctx.fillStyle = this.color;
    ctx.shadowColor = this.color;
    ctx.shadowBlur = 18;
    ctx.fillText(s, w - 34, h * 0.54);
    ctx.shadowBlur = 0;
    this.texture.needsUpdate = true;
  }
}

/** Lane number painted on tiles: navy numeral over the agent's colour bar, transparent ground. */
export function lanePlate(n: number, color: string, w = 256, h = 256): CanvasTexture {
  const [c, ctx] = canvas(w, h);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = color;
  ctx.fillRect(w * 0.18, h * 0.8, w * 0.64, h * 0.08);
  ctx.fillStyle = '#0a1636';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = `800 ${Math.round(h * 0.66)}px ${FONT}`;
  ctx.fillText(String(n), w / 2, h * 0.44);
  return tex(c);
}

/**
 * Black/white checker tile (finish gantry): two columns by `rows`, repeated along the beam by
 * the material (uv.x scaled by columns / 2), so its size never depends on the line-up.
 */
export function checkerTexture(rows = 3): CanvasTexture {
  const s = 32;
  const cols = 2;
  const [c, ctx] = canvas(cols * s, rows * s);
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      ctx.fillStyle = (x + y) % 2 ? '#f2f2f0' : '#0b0b0d';
      ctx.fillRect(x * s, y * s, s, s);
    }
  }
  const t = tex(c, true);
  t.magFilter = NearestFilter;
  return t;
}

/**
 * Stand-front LED strip: colour bands and a slogan repeated a whole number of times, so the
 * texture tiles without a seam (aspect = width / height of the drawn canvas).
 */
export function fasciaStrip(colors: string[], text: string, h = 64): { texture: CanvasTexture; aspect: number } {
  const [probe, pctx] = canvas(16, 16);
  void probe;
  pctx.font = `700 ${Math.round(h * 0.5)}px ${FONT}`;
  const unit = Math.max(64, Math.ceil(pctx.measureText(text).width || 400));
  const k = Math.max(1, Math.floor(MAX_CANVAS / unit));
  const w = unit * k;
  const [c, ctx] = canvas(w, h);
  ctx.fillStyle = '#05070c';
  ctx.fillRect(0, 0, w, h);
  for (let i = 0; i < k; i++) {
    const g = ctx.createLinearGradient(i * unit, 0, (i + 1) * unit, 0);
    colors.forEach((col, j) => g.addColorStop(j / Math.max(1, colors.length - 1), col));
    ctx.fillStyle = g;
    ctx.globalAlpha = 0.85;
    ctx.fillRect(i * unit, h * 0.06, unit, h * 0.1);
    ctx.fillRect(i * unit, h * 0.84, unit, h * 0.1);
  }
  ctx.globalAlpha = 1;
  ctx.font = `700 ${Math.round(h * 0.5)}px ${FONT}`;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#e8ecf4';
  for (let i = 0; i < k; i++) ctx.fillText(text, i * unit, h * 0.52);
  return { texture: tex(c, true), aspect: w / h };
}

/** Finish tape print: white ribbon with red edges and the event wordmark (tiles along the tape). */
export function tapeTexture(w = 512, h = 32): CanvasTexture {
  const [c, ctx] = canvas(w, h);
  ctx.fillStyle = '#f4f4f2';
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = '#d4142a';
  ctx.fillRect(0, 0, w, 4);
  ctx.fillRect(0, h - 4, w, 4);
  ctx.font = `800 ${Math.round(h * 0.62)}px ${FONT}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#0a1636';
  ctx.fillText('OLYMPICBENCH  ·  FINISH', w / 2, h * 0.54, w * 0.9);
  return tex(c, true);
}

/** Neon shop sign: one word on a dark box with a coloured outline. */
export function signTexture(word: string, color: string, w = 1024, h = 224): CanvasTexture {
  const [c, ctx] = canvas(w, h);
  ctx.fillStyle = '#06070a';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = color;
  ctx.lineWidth = 8;
  ctx.strokeRect(10, 10, w - 20, h - 20);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = `800 ${Math.round(h * 0.56)}px ${FONT}`;
  ctx.shadowColor = color;
  ctx.shadowBlur = 16;
  ctx.fillStyle = color;
  ctx.fillText(word, w / 2, h * 0.54, w * 0.86);
  ctx.shadowBlur = 0;
  return tex(c);
}
