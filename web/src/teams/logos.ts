// Provider marks for liveries and the overlay. Defaults: the simple-icons Gemini mark (CC0,
// pinned in package.json) for Google; OpenAI uses a typographic wordmark badge. An SVG
// dropped at web/public/logos/<provider>.svg replaces the default (detected at build time,
// so no 404 probes at runtime).
import geminiSvg from 'simple-icons/icons/googlegemini.svg?raw';
import { PROVIDERS, PROVIDER_IDS, type ProviderId, setProviderLogoUrl } from './registry';

/** simple-icons slug -> raw SVG (24x24 viewBox, one path). */
export const SIMPLE_ICONS: Record<string, string> = {
  googlegemini: geminiSvg,
};

/** Condensed sans stack for bibs and badges (system fonts; no font files shipped). */
export const FONT_STACK = '"Helvetica Neue", "Arial Narrow", "Liberation Sans Narrow", "Nimbus Sans Narrow", Arial, "Liberation Sans", sans-serif';
export const FONT_STACK_WIDE = '"Helvetica Neue", Arial, "Liberation Sans", "Nimbus Sans", "DejaVu Sans", sans-serif';

/** Path data of a single-path simple-icons SVG. */
export function iconPath(svg: string): string | null {
  const m = /<path[^>]*\sd="([^"]+)"/.exec(svg);
  return m ? m[1] : null;
}

/** Logo overrides: web/public/logos/<provider>.svg, raw text keyed by provider. */
function readOverrides(): Partial<Record<ProviderId, string>> {
  const out: Partial<Record<ProviderId, string>> = {};
  let files: Record<string, string> = {};
  try {
    files = import.meta.glob<string>('../../public/logos/*.svg', { query: '?raw', import: 'default', eager: true });
  } catch {
    files = {};
  }
  for (const [path, text] of Object.entries(files)) {
    const name = path.split('/').pop()!.replace(/\.svg$/i, '') as ProviderId;
    if ((PROVIDER_IDS as readonly string[]).includes(name) && typeof text === 'string' && text.includes('<svg')) out[name] = text;
  }
  return out;
}

export const LOGO_OVERRIDES = readOverrides();

/** Neutral mark for baseline / reference entrants (a target: ring + dot), evenodd. */
export const BASELINE_GLYPH =
  '<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path fill-rule="evenodd" d="M12 1.5a10.5 10.5 0 1 0 0 21a10.5 10.5 0 1 0 0-21zm0 3a7.5 7.5 0 1 1 0 15a7.5 7.5 0 1 1 0-15zm0 4a3.5 3.5 0 1 0 0 7a3.5 3.5 0 1 0 0-7z"/></svg>';

/** The mark a provider shows next to / instead of its wordmark (simple-icons or own glyph). */
export function providerIcon(provider: ProviderId): string | null {
  if (provider === 'baseline') return BASELINE_GLYPH;
  const slug = PROVIDERS[provider].logo;
  return slug ? (SIMPLE_ICONS[slug] ?? null) : null;
}

/** How a provider's badge is drawn: an icon, a wordmark, or both. */
export function badgeKind(provider: ProviderId): 'override' | 'icon' | 'wordmark' | 'icon+wordmark' {
  if (LOGO_OVERRIDES[provider]) return 'override';
  if (provider === 'openai') return 'wordmark';
  return 'icon';
}

function svgEscape(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/** <img>-ready SVG of the provider mark in one colour (overlay use). */
export function logoSvg(provider: ProviderId, color = '#ffffff'): string {
  const override = LOGO_OVERRIDES[provider];
  if (override) return override;
  const kind = badgeKind(provider);
  const icon = providerIcon(provider);
  const d = icon ? iconPath(icon) : null;
  const word = svgEscape(PROVIDERS[provider].wordmark);
  if (kind === 'icon' && d) {
    const rule = provider === 'baseline' ? ' fill-rule="evenodd"' : '';
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="${color}"${rule} d="${d}"/></svg>`;
  }
  const font = `font-family:${FONT_STACK_WIDE.replace(/"/g, "'")};font-weight:700`;
  if (kind === 'icon+wordmark' && d) {
    const w = 30 + word.length * 13;
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} 24"><path fill="${color}" d="${d}"/>` +
      `<text x="30" y="19" style="${font};font-size:20px" fill="${color}">${word}</text></svg>`;
  }
  const w = 8 + word.length * 13;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} 24">` +
    `<text x="${w / 2}" y="19" text-anchor="middle" style="${font};font-size:20px;letter-spacing:-0.5px" fill="${color}">${word}</text></svg>`;
}

export function svgDataUrl(svg: string): string {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

/** Decoded override images (drawn into livery canvases). */
const overrideImages = new Map<ProviderId, HTMLImageElement>();

let logosReady: Promise<void> | null = null;

/**
 * Publishes logo URLs into the team registry (TeamStyle.logo) and decodes any override SVGs
 * for canvas drawing. Safe to call repeatedly; resolves even if a decode fails.
 */
export function loadLogos(): Promise<void> {
  if (logosReady) return logosReady;
  for (const p of PROVIDER_IDS) setProviderLogoUrl(p, svgDataUrl(logoSvg(p)));
  if (typeof Image === 'undefined') return (logosReady = Promise.resolve());
  const jobs = (Object.entries(LOGO_OVERRIDES) as [ProviderId, string][]).map(async ([p, svg]) => {
    const img = new Image();
    img.src = svgDataUrl(svg);
    try {
      await img.decode();
      overrideImages.set(p, img);
    } catch (err) {
      console.warn(`[teams] logos/${p}.svg could not be decoded; using the default mark`, err);
    }
  });
  logosReady = Promise.all(jobs).then(() => undefined);
  return logosReady;
}

type Ctx2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

function drawIcon(ctx: Ctx2D, d: string, cx: number, cy: number, size: number, color: string, rule: CanvasFillRule = 'nonzero'): void {
  ctx.save();
  ctx.translate(cx - size / 2, cy - size / 2);
  ctx.scale(size / 24, size / 24);
  ctx.fillStyle = color;
  ctx.fill(new Path2D(d), rule);
  ctx.restore();
}

/** Fits `text` into maxWidth by shrinking the font; returns the font size used. */
export function fitText(ctx: Ctx2D, text: string, maxWidth: number, size: number, weight = 800, stack = FONT_STACK): number {
  let s = size;
  for (let i = 0; i < 24; i++) {
    ctx.font = `${weight} ${s}px ${stack}`;
    if (ctx.measureText(text).width <= maxWidth) break;
    s *= 0.92;
  }
  return s;
}

/**
 * Draws the provider badge centred at (cx, cy) inside a box of height `h` and max width
 * `maxW`, in `color`. Returns the drawn width.
 */
export function drawBadge(
  ctx: Ctx2D,
  provider: ProviderId,
  cx: number,
  cy: number,
  h: number,
  maxW: number,
  color: string,
  opts: { iconOnly?: boolean } = {},
): number {
  const img = overrideImages.get(provider);
  if (img) {
    const ar = (img.naturalWidth || 1) / (img.naturalHeight || 1);
    const w = Math.min(maxW, h * ar);
    const hh = w / ar;
    ctx.drawImage(img, cx - w / 2, cy - hh / 2, w, hh);
    return w;
  }
  let kind = badgeKind(provider);
  const icon = providerIcon(provider);
  const d = icon ? iconPath(icon) : null;
  const word = PROVIDERS[provider].wordmark;
  if (opts.iconOnly && d) kind = 'icon';
  const rule: CanvasFillRule = provider === 'baseline' ? 'evenodd' : 'nonzero';
  ctx.save();
  ctx.textBaseline = 'middle';
  ctx.fillStyle = color;
  let width: number;
  if (kind === 'icon' && d) {
    drawIcon(ctx, d, cx, cy, h, color, rule);
    width = h;
  } else if (kind === 'icon+wordmark' && d) {
    const fs = fitText(ctx, word, maxW - h * 1.15, h * 0.95, 700, FONT_STACK_WIDE);
    const tw = ctx.measureText(word).width;
    width = h * 1.15 + tw;
    const x0 = cx - width / 2;
    drawIcon(ctx, d, x0 + h * 0.5, cy, h, color);
    ctx.font = `700 ${fs}px ${FONT_STACK_WIDE}`;
    ctx.textAlign = 'left';
    ctx.fillText(word, x0 + h * 1.15, cy + fs * 0.04);
  } else {
    const fs = fitText(ctx, word, maxW, h * 0.98, 700, FONT_STACK_WIDE);
    ctx.font = `700 ${fs}px ${FONT_STACK_WIDE}`;
    ctx.textAlign = 'center';
    width = ctx.measureText(word).width;
    ctx.fillText(word, cx, cy + fs * 0.04);
  }
  ctx.restore();
  return width;
}
