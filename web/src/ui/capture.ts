// Screenshot and "Record clip": the WebGPU/WebGL canvas composited with the broadcast
// graphics (rasterised from the live DOM through an SVG foreignObject, fonts embedded),
// plus the audio mix, recorded with MediaRecorder for up to 20 s and downloaded.
import type { Stage } from '../stage/renderer';
import { tapAudio } from './audio';

/** Runs callbacks synchronously right after every stage render (canvas still readable). */
export class FrameTap {
  private readonly cbs = new Set<() => void>();

  constructor(stage: Stage) {
    const marked = stage as Stage & { __obTap?: FrameTap };
    if (marked.__obTap) return marked.__obTap;
    marked.__obTap = this;
    const render = stage.render;
    stage.render = () => {
      render.call(stage);
      for (const cb of [...this.cbs]) {
        try {
          cb();
        } catch (err) {
          console.error('[capture] frame callback failed', err);
        }
      }
    };
  }

  add(cb: () => void): () => void {
    this.cbs.add(cb);
    return () => this.cbs.delete(cb);
  }

  /** Resolves inside the next post-render callback with `fn`'s result. */
  next<T>(fn: () => T): Promise<T> {
    return new Promise((resolve, reject) => {
      const off = this.add(() => {
        off();
        try {
          resolve(fn());
        } catch (err) {
          reject(err);
        }
      });
    });
  }
}

const FREEZE = '.ob-gfx, .ob-gfx * { transition: none !important; animation: none !important; } .ob-gfx { position: absolute !important; inset: 0 !important; }';
const LIVE_PROPS = ['opacity', 'transform', 'translate', 'clip-path', 'visibility', 'max-width', 'padding-left', 'padding-right', 'filter'];

let fontCssPromise: Promise<string> | null = null;

function toBase64(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

/** Web fonts (latin subsets) inlined as data: URLs so the SVG image can use them. */
function fontCss(): Promise<string> {
  fontCssPromise ??= (async () => {
    const link = document.querySelector<HTMLLinkElement>('link[rel="stylesheet"][href*="fonts.googleapis.com"]');
    if (!link) return '';
    try {
      const css = await (await fetch(link.href)).text();
      const blocks = css.match(/@font-face\s*{[^}]*}/g) ?? [];
      const latin = blocks.filter((b) => !/unicode-range/.test(b) || /U\+0000-00FF/i.test(b));
      const out = await Promise.all(
        latin.map(async (b) => {
          const m = b.match(/url\(([^)]+)\)/);
          if (!m) return '';
          const url = m[1].replace(/['"]/g, '');
          const data = toBase64(await (await fetch(url)).arrayBuffer());
          return b.replace(m[0], `url(data:font/woff2;base64,${data})`);
        }),
      );
      return out.join('\n');
    } catch (err) {
      console.warn('[capture] fonts not embedded', err);
      return '';
    }
  })();
  return fontCssPromise;
}

function pageCss(): string {
  const parts: string[] = [];
  for (const sheet of Array.from(document.styleSheets)) {
    let rules: CSSRuleList;
    try {
      rules = sheet.cssRules;
    } catch {
      continue;
    }
    for (const r of Array.from(rules)) parts.push(r.cssText);
  }
  return parts.join('\n');
}

/** Rasterises the broadcast graphics layer at its current animation state. */
export async function snapshotOverlay(root: HTMLElement | null, scale = 1): Promise<HTMLImageElement | null> {
  if (!root || root.classList.contains('ob-gfx--hidden')) return null;
  const w = root.clientWidth;
  const hgt = root.clientHeight;
  if (!w || !hgt) return null;
  const clone = root.cloneNode(true) as HTMLElement;
  const src = [root, ...Array.from(root.querySelectorAll<HTMLElement>('*'))];
  const dst = [clone, ...Array.from(clone.querySelectorAll<HTMLElement>('*'))];
  for (let i = 0; i < src.length && i < dst.length; i++) {
    const cs = getComputedStyle(src[i]);
    if (cs.display === 'none') continue;
    const st = (dst[i] as HTMLElement | SVGElement).style;
    if (!st) continue;
    for (const p of LIVE_PROPS) st.setProperty(p, cs.getPropertyValue(p));
  }
  clone.style.setProperty('--ob-dock', '0px');
  const html = new XMLSerializer().serializeToString(clone);
  const css = `${await fontCss()}\n${pageCss()}\n${FREEZE}`.replace(/<\/style/gi, '<\\/style');
  const W = Math.round(w * scale);
  const H = Math.round(hgt * scale);
  const svgText =
    `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${w} ${hgt}">` +
    `<foreignObject x="0" y="0" width="${w}" height="${hgt}">` +
    `<div xmlns="http://www.w3.org/1999/xhtml" style="position:relative;width:${w}px;height:${hgt}px;overflow:hidden">` +
    `<style>${css.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</style>${html}</div></foreignObject></svg>`;
  const img = new Image();
  img.decoding = 'sync';
  img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svgText)}`;
  try {
    await img.decode();
  } catch {
    return null;
  }
  return img;
}

function download(blob: Blob, name: string): void {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

function stamp(): string {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

export interface CaptureContext {
  stage: Stage;
  tap: FrameTap;
  overlay(): HTMLElement | null;
  eventId(): string;
}

/** Composites the next rendered frame with the graphics and returns a canvas. */
async function composite(ctx: CaptureContext, maxWidth = Infinity): Promise<HTMLCanvasElement> {
  const src = ctx.stage.canvas;
  const k = Math.min(1, maxWidth / src.width);
  const out = document.createElement('canvas');
  out.width = Math.round(src.width * k);
  out.height = Math.round(src.height * k);
  const dpr = out.width / Math.max(1, ctx.stage.container.clientWidth);
  const gfx = await snapshotOverlay(ctx.overlay(), dpr);
  const g = out.getContext('2d')!;
  await ctx.tap.next(() => g.drawImage(src, 0, 0, out.width, out.height));
  if (gfx) {
    try {
      g.drawImage(gfx, 0, 0, out.width, out.height);
    } catch (err) {
      console.warn('[capture] graphics layer skipped', err);
    }
  }
  return out;
}

export async function screenshot(ctx: CaptureContext): Promise<void> {
  const canvas = await composite(ctx);
  const blob = await new Promise<Blob | null>((r) => canvas.toBlob(r, 'image/png'));
  if (!blob) throw new Error('the browser could not encode the frame');
  download(blob, `olympicbench-${ctx.eventId()}-${stamp()}.png`);
}

// H.264 MP4 first (plays everywhere, incl. QuickTime and social uploads), then WebM.
const VIDEO_PREFS = ['mp4;codecs=avc1.640028', 'mp4;codecs=avc1.4D0028', 'mp4;codecs=avc1.42E01F', 'webm;codecs=vp9', 'webm;codecs=vp8'];
const AUDIO_FOR: Record<string, string[]> = { mp4: ['mp4a.40.2', 'opus'], webm: ['opus'] };

/** Best supported recording type; '' lets the browser pick, null means no MediaRecorder. */
export function recordingMime(withAudio = false): string | null {
  if (typeof MediaRecorder === 'undefined') return null;
  for (const v of VIDEO_PREFS) {
    const container = v.slice(0, v.indexOf(';'));
    const options = withAudio ? AUDIO_FOR[container].map((a) => `video/${v},${a}`) : [`video/${v}`];
    const hit = options.find((m) => MediaRecorder.isTypeSupported(m));
    if (hit) return hit;
  }
  return ['video/mp4', 'video/webm'].find((m) => MediaRecorder.isTypeSupported(m)) ?? '';
}

export class ClipRecorder {
  readonly maxSeconds = 20;
  active = false;
  startedAt = 0;
  onChange: (() => void) | null = null;
  private recorder: MediaRecorder | null = null;
  private cleanup: (() => void)[] = [];
  private timer = 0;

  constructor(private readonly ctx: CaptureContext) {}

  get elapsed(): number {
    return this.active ? (performance.now() - this.startedAt) / 1000 : 0;
  }

  get supported(): boolean {
    return recordingMime() !== null && typeof HTMLCanvasElement.prototype.captureStream === 'function';
  }

  async start(): Promise<void> {
    if (this.active) return;
    if (recordingMime() === null) throw new Error('this browser cannot record video (no MediaRecorder)');
    const src = this.ctx.stage.canvas;
    const k = Math.min(1, 1920 / src.width);
    const out = document.createElement('canvas');
    out.width = Math.round(src.width * k) & ~1;
    out.height = Math.round(src.height * k) & ~1;
    const g = out.getContext('2d')!;
    const dpr = out.width / Math.max(1, this.ctx.stage.container.clientWidth);
    let gfx: HTMLImageElement | null = null;
    let live = true;
    // keep the graphics layer fresh while recording (rasterised off the frame loop)
    const refresh = async () => {
      while (live) {
        const img = await snapshotOverlay(this.ctx.overlay(), dpr).catch(() => null);
        gfx = img;
        await new Promise((r) => setTimeout(r, 40));
      }
    };
    void refresh();
    this.cleanup.push(() => (live = false));
    this.cleanup.push(
      this.ctx.tap.add(() => {
        g.drawImage(src, 0, 0, out.width, out.height);
        if (gfx) g.drawImage(gfx, 0, 0, out.width, out.height);
      }),
    );
    const stream = out.captureStream(30);
    const audio = tapAudio();
    this.cleanup.push(() => audio.release());
    for (const t of audio.tracks) stream.addTrack(t);
    const mime = recordingMime(audio.tracks.length > 0);
    const rec = new MediaRecorder(stream, { ...(mime ? { mimeType: mime } : {}), videoBitsPerSecond: 12_000_000 });
    const chunks: Blob[] = [];
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = () => {
      const type = rec.mimeType || mime || 'video/webm';
      const ext = type.includes('mp4') ? 'mp4' : 'webm';
      if (chunks.length) download(new Blob(chunks, { type }), `olympicbench-${this.ctx.eventId()}-${stamp()}.${ext}`);
      stream.getTracks().forEach((t) => t.stop());
    };
    rec.start(500);
    this.recorder = rec;
    this.active = true;
    this.startedAt = performance.now();
    this.timer = window.setTimeout(() => this.stop(), this.maxSeconds * 1000);
    this.onChange?.();
  }

  stop(): void {
    if (!this.active) return;
    this.active = false;
    clearTimeout(this.timer);
    try {
      this.recorder?.stop();
    } catch {
      /* already stopped */
    }
    this.recorder = null;
    this.cleanup.forEach((f) => f());
    this.cleanup = [];
    this.onChange?.();
  }
}
