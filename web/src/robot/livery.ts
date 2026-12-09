// Livery artwork: one canvas atlas shared by every robot material. Cells 0..7 hold the race
// bibs (team band + provider mark + model short name + bib number), cells 8..15 the visor
// prints (provider mark + model name). Each robot mesh picks its cell through per-object
// userData (see materials.ts), so all entrants share one set of materials.
// Liveries on preview data (livery=demo) carry the preview mark in the artwork itself: a red
// PREVIEW footer and a diagonal PREVIEW band across the bib number, DEMO on the hip number, so
// no screenshot or clip of a demo livery can pass as a model's own run.
import { CanvasTexture, Color, LinearMipmapLinearFilter, LinearFilter, SRGBColorSpace } from 'three/webgpu';
import { FONT_STACK, FONT_STACK_WIDE, drawBadge, fitText } from '../teams/logos';
import type { TeamLivery } from '../teams/registry';

export const ATLAS_COLS = 4;
export const ATLAS_ROWS = 4;
export const SLOTS = 8;
/** bib print size on the robot (m): width x height */
export const BIB_W = 0.148;
export const BIB_H = 0.118;
/** forehead print size on the robot (m): fits the flat of the helmet's forehead slope */
export const VISOR_W = 0.048;
export const VISOR_H = 0.017;
/** hip number sticker on the outer thigh (m); drawn in the lower part of the visor cell */
export const HIP_W = 0.064;
export const HIP_H = 0.04;
/** vertical offset of the hip sticker inside its cell (fraction of the cell height) */
export const HIP_V0 = 0.36;

export interface LiveryEntry {
  team: TeamLivery;
  bib: number;
}

type Ctx = CanvasRenderingContext2D;

function roundRect(ctx: Ctx, x: number, y: number, w: number, h: number, r: number): void {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function lum(hex: string): number {
  const c = new Color(hex);
  return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
}

/** Bib artwork in a w x h box (origin top-left). */
export function drawBib(ctx: Ctx, w: number, h: number, e: LiveryEntry): void {
  const { team } = e;
  ctx.save();
  // paper / tyvek base with a faint vertical gradient
  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, '#fbfbf8');
  g.addColorStop(1, '#ecece6');
  ctx.fillStyle = g;
  roundRect(ctx, 0, 0, w, h, w * 0.035);
  ctx.fill();
  ctx.clip();

  // team band inside a paper margin, so the bib edge stays crisp on a same-colour shell
  // (light-panel teams print their dark brand colour so the band reads on the bib)
  const band = h * 0.27;
  const mg = w * 0.022;
  const light = lum(team.panel) > 0.6;
  const bg = ctx.createLinearGradient(0, 0, w, 0);
  bg.addColorStop(0, light ? team.primary : team.panel);
  bg.addColorStop(1, light ? team.primary : team.panel2);
  ctx.fillStyle = bg;
  roundRect(ctx, mg, mg, w - mg * 2, band - mg, w * 0.018);
  ctx.fill();
  // model accent pinstripe under the band
  ctx.fillStyle = team.accent;
  ctx.fillRect(mg, band + h * 0.008, w - mg * 2, h * 0.02);

  // provider mark (left) + model short name (right) in the band
  const ink = light ? team.panel : team.ink;
  const markH = (band - mg) * 0.62;
  // the mark alone when the model name already spells the brand (GEMINI 4 NEON)
  const iconOnly = team.shortName.toUpperCase().startsWith(team.wordmark.toUpperCase()) || team.provider === 'baseline';
  const markW = drawBadge(ctx, team.provider, 0, -1e4, markH, markH * 2.8, ink, { iconOnly });
  drawBadge(ctx, team.provider, w * 0.06 + markW / 2, (band + mg) * 0.5, markH, markH * 2.8, ink, { iconOnly });
  ctx.fillStyle = ink;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  const nameMax = w * 0.88 - markW - w * 0.07;
  const fs = fitText(ctx, team.shortName, nameMax, band * 0.48, 800, FONT_STACK);
  ctx.font = `800 ${fs}px ${FONT_STACK}`;
  ctx.fillText(team.shortName, w * 0.94, (band + mg) * 0.53);

  // bib number
  const numTop = band + h * 0.04;
  const numH = h - numTop - h * 0.1;
  const num = String(e.bib);
  ctx.fillStyle = '#121418';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  const nfs = fitText(ctx, num, w * 0.78, numH * 1.18, 900, FONT_STACK);
  ctx.font = `900 ${nfs}px ${FONT_STACK}`;
  const m = ctx.measureText(num);
  const asc = m.actualBoundingBoxAscent || nfs * 0.72;
  ctx.fillText(num, w * 0.5, numTop + (numH + asc) * 0.5);

  if (team.preview) {
    // brand livery on preview data (livery=demo) is stamped across the number as well
    if (isDemo(team)) drawPreviewBand(ctx, w, numTop, numH);
    // footer: preview mark in place of the series line
    ctx.fillStyle = PREVIEW_RED;
    ctx.font = `900 ${h * 0.068}px ${FONT_STACK_WIDE}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('PREVIEW DATA', w * 0.5, h * 0.935);
  } else {
    // footer: event series line
    ctx.fillStyle = '#5b616b';
    ctx.font = `700 ${h * 0.055}px ${FONT_STACK_WIDE}`;
    ctx.textBaseline = 'middle';
    ctx.fillText('OLYMPICBENCH', w * 0.5, h * 0.935);
  }

  // safety pins at the corners
  for (const [px, py] of [
    [0.06, 0.37],
    [0.94, 0.37],
    [0.06, 0.92],
    [0.94, 0.92],
  ]) {
    const x = px * w;
    const y = py * h;
    const r = w * 0.016;
    const pg = ctx.createRadialGradient(x - r * 0.3, y - r * 0.3, r * 0.1, x, y, r);
    pg.addColorStop(0, '#ffffff');
    pg.addColorStop(0.5, '#b9bec6');
    pg.addColorStop(1, '#5d636c');
    ctx.fillStyle = pg;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

const PREVIEW_RED = '#e0262b';

/** A brand livery worn by preview data (look-dev `livery=demo`). */
export function isDemo(team: TeamLivery): boolean {
  return team.preview && team.provider !== 'baseline';
}

/** Diagonal semi-opaque PREVIEW band stamped across the bib number. */
function drawPreviewBand(ctx: Ctx, w: number, top: number, height: number): void {
  ctx.save();
  ctx.translate(w * 0.5, top + height * 0.5);
  ctx.rotate(-0.24);
  const bh = height * 0.34;
  ctx.globalAlpha = 0.86;
  ctx.fillStyle = PREVIEW_RED;
  ctx.fillRect(-w * 0.75, -bh / 2, w * 1.5, bh);
  ctx.globalAlpha = 1;
  ctx.fillStyle = '#ffffff';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const fs = fitText(ctx, 'PREVIEW', w * 0.8, bh * 0.82, 900, FONT_STACK_WIDE);
  ctx.font = `900 ${fs}px ${FONT_STACK_WIDE}`;
  ctx.fillText('PREVIEW', 0, bh * 0.04);
  ctx.restore();
}

/** Visor print: alpha = printed area (provider mark), rgb = print colour. */
export function drawVisor(ctx: Ctx, w: number, h: number, e: LiveryEntry): void {
  const { team } = e;
  ctx.save();
  ctx.clearRect(0, 0, w, h);
  // light prints read best on the dark helmet; light-panel teams print in their panel colour
  const ink = lum(team.panel) > 0.35 ? team.panel : '#f4f6fa';
  drawBadge(ctx, team.provider, w * 0.5, h * 0.5, h * 0.86, w * 0.96, ink);
  ctx.restore();
}

/** Hip number sticker (sprinters wear them on the side of the shorts). */
export function drawHipNumber(ctx: Ctx, w: number, h: number, e: LiveryEntry): void {
  ctx.save();
  ctx.fillStyle = '#f7f7f3';
  roundRect(ctx, 0, 0, w, h, h * 0.12);
  ctx.fill();
  ctx.clip();
  ctx.fillStyle = isDemo(e.team) ? PREVIEW_RED : lum(e.team.panel) > 0.6 ? e.team.primary : e.team.panel;
  ctx.fillRect(0, 0, w, h * 0.13);
  ctx.fillStyle = '#121418';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  const num = String(e.bib);
  if (isDemo(e.team)) {
    // DEMO strip under the number
    const fs = fitText(ctx, num, w * 0.6, h * 0.62, 900, FONT_STACK);
    ctx.font = `900 ${fs}px ${FONT_STACK}`;
    const asc = ctx.measureText(num).actualBoundingBoxAscent || fs * 0.72;
    ctx.fillText(num, w * 0.5, h * 0.13 + (h * 0.6 + asc) * 0.5);
    ctx.fillStyle = PREVIEW_RED;
    ctx.fillRect(0, h * 0.76, w, h * 0.24);
    ctx.fillStyle = '#ffffff';
    ctx.textBaseline = 'middle';
    const ds = fitText(ctx, 'DEMO', w * 0.7, h * 0.2, 900, FONT_STACK_WIDE);
    ctx.font = `900 ${ds}px ${FONT_STACK_WIDE}`;
    ctx.fillText('DEMO', w * 0.5, h * 0.885);
  } else {
    const fs = fitText(ctx, num, w * 0.8, h * 1.0, 900, FONT_STACK);
    ctx.font = `900 ${fs}px ${FONT_STACK}`;
    const asc = ctx.measureText(num).actualBoundingBoxAscent || fs * 0.72;
    ctx.fillText(num, w * 0.5, h * 0.13 + (h * 0.87 + asc) * 0.5);
  }
  ctx.restore();
}

/** The shared livery atlas texture (one per app). */
export class LiveryAtlas {
  readonly canvas: HTMLCanvasElement;
  readonly texture: CanvasTexture;
  readonly cell: number;
  private readonly keys: string[] = new Array(SLOTS).fill('');

  constructor(cell = 512) {
    this.cell = cell;
    this.canvas = document.createElement('canvas');
    this.canvas.width = cell * ATLAS_COLS;
    this.canvas.height = cell * ATLAS_ROWS;
    this.texture = new CanvasTexture(this.canvas);
    this.texture.colorSpace = SRGBColorSpace;
    this.texture.flipY = false;
    this.texture.generateMipmaps = true;
    this.texture.minFilter = LinearMipmapLinearFilter;
    this.texture.magFilter = LinearFilter;
    this.texture.anisotropy = 8;
  }

  /** Draws (or keeps) the bib + visor art of `slot`. */
  set(slot: number, e: LiveryEntry): void {
    const key = `${e.team.modelId}|${e.team.provider}|${e.bib}|${e.team.logo ?? ''}|${e.team.preview ? 'P' : ''}`;
    if (this.keys[slot] === key) return;
    this.keys[slot] = key;
    const ctx = this.canvas.getContext('2d', { willReadFrequently: true })!;
    const c = this.cell;
    // bib cell
    const bx = (slot % ATLAS_COLS) * c;
    const by = Math.floor(slot / ATLAS_COLS) * c;
    ctx.save();
    ctx.translate(bx, by);
    ctx.clearRect(0, 0, c, c);
    drawBib(ctx, c, c * (BIB_H / BIB_W), e);
    ctx.restore();
    // visor cell
    const vslot = slot + SLOTS;
    const vx = (vslot % ATLAS_COLS) * c;
    const vy = Math.floor(vslot / ATLAS_COLS) * c;
    ctx.save();
    ctx.translate(vx, vy);
    ctx.clearRect(0, 0, c, c);
    drawVisor(ctx, c, c * (VISOR_H / VISOR_W), e);
    ctx.translate(0, c * HIP_V0);
    drawHipNumber(ctx, c, c * (HIP_H / HIP_W), e);
    ctx.restore();
    this.texture.needsUpdate = true;
  }

  dispose(): void {
    this.texture.dispose();
  }
}
