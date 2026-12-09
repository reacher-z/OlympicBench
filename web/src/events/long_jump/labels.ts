// Canvas-drawn textures for in-venue text: distance numbers, virtual-graphic labels,
// mark-flag cloth, standard measuring tapes, landing-mat print.
import { CanvasTexture, LinearMipmapLinearFilter, SRGBColorSpace } from 'three/webgpu';

export const FONT_STACK = "'Barlow Condensed','Oswald','Roboto Condensed','Arial Narrow','Liberation Sans Narrow','DejaVu Sans Condensed','Helvetica Neue',Arial,sans-serif";

export function font(px: number, weight = 700, italic = false): string {
  return `${italic ? 'italic ' : ''}${weight} ${Math.round(px)}px ${FONT_STACK}`;
}

export function canvasTexture(w: number, h: number, draw: (ctx: CanvasRenderingContext2D, w: number, h: number) => void): CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('2d canvas unavailable');
  draw(ctx, w, h);
  const tex = new CanvasTexture(canvas);
  tex.colorSpace = SRGBColorSpace;
  tex.anisotropy = 8;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  return tex;
}

/** Fits text to a max width by shrinking the font. */
export function fitText(ctx: CanvasRenderingContext2D, text: string, maxW: number, px: number, weight = 700): number {
  let size = px;
  ctx.font = font(size, weight);
  while (size > 8 && ctx.measureText(text).width > maxW) {
    size -= 2;
    ctx.font = font(size, weight);
  }
  return size;
}

/** White-on-transparent glyphs for a projected virtual graphic (alpha = coverage), `pad` px from the left. */
export function graphicLabel(lines: { text: string; size: number; weight?: number }[], w = 512, h = 160, pad = 8): CanvasTexture {
  return canvasTexture(w, h, (ctx) => {
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#ffffff';
    ctx.textBaseline = 'alphabetic';
    let y = 0;
    const total = lines.reduce((s, l) => s + l.size, 0) + (lines.length - 1) * 6;
    y = (h - total) / 2;
    for (const l of lines) {
      y += l.size;
      fitText(ctx, l.text, w - pad - 8, l.size, l.weight ?? 800);
      ctx.fillText(l.text, pad, y - l.size * 0.12);
      y += 6;
    }
  });
}

/** Parses '#rrggbb' to a CSS rgba string with alpha. */
export function rgba(hex: string, a: number): string {
  const n = parseInt(hex.replace('#', ''), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

/** Relative luminance of a '#rrggbb' color (0..1), for picking readable text colors. */
export function luminance(hex: string): number {
  const n = parseInt(hex.replace('#', ''), 16);
  const c = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}

/** Loads a team logo (SVG markup, data URL or URL) into an image, or null. */
export function loadLogo(logo: string | null): Promise<HTMLImageElement | null> {
  if (!logo) return Promise.resolve(null);
  const src = logo.trim().startsWith('<svg') ? `data:image/svg+xml;charset=utf-8,${encodeURIComponent(logo)}` : logo;
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

/** Measuring scale for a standard: white tape, cm ticks, numbers every 10 cm (0 at the bottom). */
export function scaleTexture(heightM: number, owned: { dispose(): void }[]): CanvasTexture {
  const perM = 1024;
  const tex = canvasTexture(64, Math.round(perM * heightM), (ctx, w, h) => {
    ctx.fillStyle = '#f1f1ee';
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = '#121418';
    for (let cm = 0; cm <= Math.floor(heightM * 100); cm++) {
      const y = h - (cm / 100) * perM;
      const len = cm % 10 === 0 ? w * 0.55 : cm % 5 === 0 ? w * 0.38 : w * 0.22;
      ctx.fillRect(0, y - 1, len, 2);
      if (cm % 10 === 0 && cm > 0) {
        ctx.save();
        ctx.translate(w * 0.78, y - 4);
        ctx.rotate(-Math.PI / 2);
        ctx.font = font(30, 800);
        ctx.fillText(String(cm), 0, 0);
        ctx.restore();
      }
    }
  });
  owned.push(tex);
  return tex;
}

