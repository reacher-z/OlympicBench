// Canvas-drawn textures for venue graphics: LED ad ribbons, the giant video scoreboard,
// hanging banners and lit window grids. Generated at runtime (no downloads, no brand marks).
import { CanvasTexture, ClampToEdgeWrapping, RepeatWrapping, SRGBColorSpace } from 'three/webgpu';

const FONT = `'Barlow Condensed', 'Roboto Condensed', 'Arial Narrow', 'Liberation Sans Narrow', 'DejaVu Sans Condensed', sans-serif`;

function canvas(w: number, h: number): [HTMLCanvasElement | OffscreenCanvas, CanvasRenderingContext2D] {
  const c: HTMLCanvasElement | OffscreenCanvas =
    typeof document !== 'undefined' ? Object.assign(document.createElement('canvas'), { width: w, height: h }) : new OffscreenCanvas(w, h);
  const ctx = c.getContext('2d', { willReadFrequently: true }) as CanvasRenderingContext2D;
  return [c, ctx];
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

export interface AdPanel {
  text: string;
  bg: string;
  fg: string;
  accent?: string;
}

export const DEFAULT_ADS: AdPanel[] = [
  { text: 'OLYMPICBENCH', bg: '#0b1530', fg: '#ffffff', accent: '#ffcc33' },
  { text: 'NIGHT FINAL', bg: '#d9122b', fg: '#ffffff' },
  { text: 'ROBOT ATHLETICS', bg: '#10192e', fg: '#eef2f8', accent: '#2a7fff' },
  { text: '43-DOF HUMANOIDS', bg: '#0a0d14', fg: '#38e1ff' },
  { text: 'PHYSICS AT 500 HZ', bg: '#1d3fd6', fg: '#ffffff' },
  { text: 'REPLAYED LIVE', bg: '#ffcc33', fg: '#101010' },
  { text: 'EVERY FRAME RECORDED', bg: '#0b1530', fg: '#ffffff', accent: '#e0457b' },
  { text: 'FAIR PLAY', bg: '#11a35a', fg: '#ffffff' },
];

/** A long ribbon of ad panels (repeat horizontally on the board). */
export function adRibbonTexture(panels: AdPanel[] = DEFAULT_ADS, panelW = 640, h = 96): CanvasTexture {
  const [c, ctx] = canvas(panelW * panels.length, h);
  panels.forEach((p, i) => {
    const x = i * panelW;
    ctx.fillStyle = p.bg;
    ctx.fillRect(x, 0, panelW, h);
    if (p.accent) {
      ctx.fillStyle = p.accent;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x + h * 0.9, 0);
      ctx.lineTo(x + h * 0.45, h);
      ctx.lineTo(x, h);
      ctx.closePath();
      ctx.fill();
    }
    ctx.fillStyle = p.fg;
    ctx.font = `800 ${Math.round(h * 0.58)}px ${FONT}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(p.text, x + panelW / 2 + (p.accent ? h * 0.25 : 0), h * 0.54, panelW * 0.86);
    ctx.fillStyle = 'rgba(0,0,0,0.35)';
    ctx.fillRect(x + panelW - 3, 0, 3, h);
  });
  return tex(c, true);
}

/** Fascia ribbon board: thin animated colour bands + slogan. */
export function ribbonTexture(colors: string[], text = 'OLYMPICBENCH  ·  NIGHT FINAL  ·  ', w = 4096, h = 64): CanvasTexture {
  const [c, ctx] = canvas(w, h);
  const g = ctx.createLinearGradient(0, 0, w, 0);
  colors.forEach((col, i) => g.addColorStop(i / Math.max(1, colors.length - 1), col));
  ctx.fillStyle = '#05070c';
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = g;
  ctx.globalAlpha = 0.9;
  ctx.fillRect(0, h * 0.08, w, h * 0.12);
  ctx.fillRect(0, h * 0.8, w, h * 0.12);
  ctx.globalAlpha = 1;
  ctx.font = `700 ${Math.round(h * 0.5)}px ${FONT}`;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#ffffff';
  const unit = ctx.measureText(text).width || 400;
  for (let x = 0; x < w; x += unit) ctx.fillText(text, x, h * 0.52);
  return tex(c, true);
}

export interface BoardLine {
  lane: number;
  name: string;
  color: string;
  value?: string;
}

export interface ScoreboardInfo {
  title: string;
  subtitle: string;
  lines: BoardLine[];
  clock?: string;
}

/** Giant video board: event header, lane list with team colours, clock. Redrawable. */
export class Scoreboard {
  readonly texture: CanvasTexture;
  private readonly ctx: CanvasRenderingContext2D;
  private last = '';

  constructor(
    readonly w = 1536,
    readonly h = 640,
  ) {
    const [c, ctx] = canvas(w, h);
    this.ctx = ctx;
    this.texture = tex(c);
  }

  draw(info: ScoreboardInfo): void {
    const key = JSON.stringify(info);
    if (key === this.last) return;
    this.last = key;
    const { ctx, w, h } = this;
    const bg = ctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, '#0d1a3a');
    bg.addColorStop(1, '#050913');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);
    // header band
    const hb = h * 0.2;
    const hg = ctx.createLinearGradient(0, 0, w, 0);
    hg.addColorStop(0, '#ffcc33');
    hg.addColorStop(0.5, '#ff8a2a');
    hg.addColorStop(1, '#e0457b');
    ctx.fillStyle = hg;
    ctx.fillRect(0, 0, w, hb);
    ctx.fillStyle = '#0a0f1e';
    ctx.font = `800 ${Math.round(hb * 0.62)}px ${FONT}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText(info.title.toUpperCase(), w * 0.03, hb * 0.54, w * 0.62);
    ctx.textAlign = 'right';
    ctx.font = `700 ${Math.round(hb * 0.42)}px ${FONT}`;
    ctx.fillText(info.subtitle.toUpperCase(), w * 0.97, hb * 0.54, w * 0.32);
    // rows
    const rows = Math.max(4, info.lines.length);
    const top = hb + h * 0.04;
    const rh = (h * 0.74) / rows;
    info.lines.forEach((l, i) => {
      const y = top + i * rh;
      ctx.fillStyle = i % 2 ? 'rgba(255,255,255,0.04)' : 'rgba(255,255,255,0.08)';
      ctx.fillRect(w * 0.03, y + rh * 0.08, w * 0.94, rh * 0.84);
      ctx.fillStyle = l.color;
      ctx.fillRect(w * 0.03, y + rh * 0.08, w * 0.012, rh * 0.84);
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'left';
      ctx.font = `800 ${Math.round(rh * 0.56)}px ${FONT}`;
      ctx.fillText(String(l.lane), w * 0.06, y + rh * 0.52);
      ctx.font = `700 ${Math.round(rh * 0.52)}px ${FONT}`;
      ctx.fillText(l.name.toUpperCase(), w * 0.12, y + rh * 0.52, w * 0.6);
      if (l.value) {
        ctx.textAlign = 'right';
        ctx.fillStyle = '#ffcc33';
        ctx.fillText(l.value, w * 0.95, y + rh * 0.52);
      }
    });
    if (info.clock) {
      ctx.textAlign = 'right';
      ctx.fillStyle = '#ffffff';
      ctx.font = `800 ${Math.round(h * 0.1)}px ${FONT}`;
      ctx.fillText(info.clock, w * 0.97, h * 0.93);
    }
    ctx.textAlign = 'left';
    ctx.fillStyle = 'rgba(255,255,255,0.55)';
    ctx.font = `600 ${Math.round(h * 0.045)}px ${FONT}`;
    ctx.fillText('OLYMPICBENCH  ·  BROADCAST REPLAY', w * 0.03, h * 0.94);
    this.texture.needsUpdate = true;
  }

  dispose(): void {
    this.texture.dispose();
  }
}

/** Vertical hanging banner. */
export function bannerTexture(bg: string, fg: string, text: string, w = 256, h = 1024): CanvasTexture {
  const [c, ctx] = canvas(w, h);
  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, bg);
  g.addColorStop(1, shade(bg, -0.35));
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = fg;
  ctx.globalAlpha = 0.9;
  ctx.fillRect(0, h * 0.06, w, h * 0.012);
  ctx.fillRect(0, h * 0.93, w, h * 0.012);
  ctx.globalAlpha = 1;
  ctx.save();
  ctx.translate(w / 2, h / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.font = `800 ${Math.round(w * 0.42)}px ${FONT}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 0, 0, h * 0.8);
  ctx.restore();
  return tex(c);
}

/** Lit window grid for distant buildings / hall glazing (emissive map). */
export function windowGridTexture(cols = 16, rows = 32, litFraction = 0.45, seed = 3): CanvasTexture {
  const w = cols * 8;
  const h = rows * 8;
  const [c, ctx] = canvas(w, h);
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, w, h);
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      if (rnd() > litFraction) continue;
      const warm = rnd();
      ctx.fillStyle = warm < 0.6 ? `rgb(255,${190 + Math.floor(rnd() * 50)},${120 + Math.floor(rnd() * 60)})` : `rgb(${170 + Math.floor(rnd() * 60)},${200 + Math.floor(rnd() * 40)},255)`;
      ctx.globalAlpha = 0.35 + rnd() * 0.65;
      ctx.fillRect(x * 8 + 1, y * 8 + 2, 6, 5);
    }
  }
  ctx.globalAlpha = 1;
  const t = tex(c, true);
  t.wrapT = RepeatWrapping;
  return t;
}

function shade(hex: string, k: number): string {
  const n = parseInt(hex.replace('#', ''), 16);
  const f = (v: number) => Math.max(0, Math.min(255, Math.round(v * (1 + k))));
  const r = f((n >> 16) & 255);
  const g = f((n >> 8) & 255);
  const b = f(n & 255);
  return `rgb(${r},${g},${b})`;
}
