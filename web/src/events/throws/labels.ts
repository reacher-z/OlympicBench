// DOM mark labels for the throws. The broadcast graphics layer composites them over the frame
// (and into the in-app screenshot and clip), so they are crisp and opaque: no depth of field,
// bloom, grade or LED ads show through. The scene projects each label's anchor and places
// the elements; positions are CSS px relative to the canvas.
import './labels.css';

export interface LabelContent {
  name: string;
  lane: number;
  color: string;
  /** '20.00 m' or 'FOUL' */
  value: string;
  foul: boolean;
  /** foul reason ('OUT OF SECTOR'), or '' */
  sub: string;
  /** medal rank among landed marks (1-3 shown), or null */
  rank: number | null;
}

function el(tag: string, cls: string, text?: string): HTMLElement {
  const n = document.createElement(tag);
  n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

/** One label (full or chip) and its leader line. */
export class LabelDom {
  readonly el: HTMLDivElement;
  readonly stem: HTMLDivElement;
  private readonly lane: HTMLElement;
  private readonly chipLane: HTMLElement;
  private readonly name: HTMLElement;
  private readonly val: HTMLElement;
  private readonly sub: HTMLElement;
  private readonly rankEl: HTMLElement;
  private key = '';
  private on = false;
  private stemOn = false;
  private h = 0;
  private clip = '';

  constructor(private readonly c: LabelContent) {
    this.el = el('div', 'thr-lab') as HTMLDivElement;
    this.stem = el('div', 'thr-stem') as HTMLDivElement;
    this.lane = el('span', 'thr-lab-lane', String(c.lane));
    this.chipLane = el('span', 'thr-lab-chiplane', String(c.lane));
    this.name = el('span', 'thr-lab-name', c.name);
    this.val = el('span', 'thr-lab-val');
    this.sub = el('span', 'thr-lab-sub');
    this.rankEl = el('span', 'thr-lab-rank');
    const head = el('div', 'thr-lab-head');
    head.append(this.lane, this.name);
    const body = el('div', 'thr-lab-body');
    body.append(this.chipLane, this.val, this.sub, this.rankEl);
    this.el.append(head, body);
    this.el.style.setProperty('--team', c.color);
    this.el.classList.toggle('thr-lab--foul', c.foul);
    const m = /^(-?[\d.]+)\s*(\S*)$/.exec(c.value);
    if (m) {
      this.val.textContent = m[1];
      if (m[2]) this.val.append(el('small', '', m[2]));
    } else this.val.textContent = c.value;
    this.sub.textContent = c.sub;
  }

  /** Content for this frame: chip or full label, and the rank badge. */
  set(compact: boolean, rank: number | null, h: number): void {
    const r = this.c.foul ? null : rank;
    const key = `${compact ? 1 : 0}|${r ?? ''}`;
    if (key !== this.key) {
      this.key = key;
      this.el.classList.toggle('thr-lab--chip', compact);
      this.rankEl.textContent = r !== null && r <= 3 ? String(r) : '';
      this.rankEl.dataset.rank = r !== null ? String(r) : '';
    }
    if (Math.abs(h - this.h) > 0.25) {
      this.h = h;
      this.el.style.setProperty('--h', `${h.toFixed(1)}px`);
    }
  }

  /**
   * Label box (CSS px in the layer) and reveal (0-1): the board is opaque from the first
   * frames and wipes open left to right, the way a broadcast graphic comes on.
   */
  place(x: number, y: number, w: number, reveal: number): void {
    const r = Math.min(1, Math.max(0, reveal));
    this.el.style.width = `${w.toFixed(1)}px`;
    this.el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
    this.el.style.opacity = Math.min(1, r * 5).toFixed(3);
    const clip = r >= 0.999 ? '' : `inset(0 ${((1 - r) * 100).toFixed(1)}% 0 0)`;
    if (clip !== this.clip) {
      this.clip = clip;
      this.el.style.clipPath = clip;
    }
    this.show(true);
  }

  /** Leader line from (x0, y0) (label foot) to (x1, y1) (the peg top). */
  placeStem(x0: number, y0: number, x1: number, y1: number, opacity: number): void {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const len = Math.hypot(dx, dy);
    if (len < 2) {
      this.showStem(false);
      return;
    }
    const ang = Math.atan2(-dx, dy);
    this.stem.style.height = `${len.toFixed(1)}px`;
    this.stem.style.transform = `translate(${x0.toFixed(1)}px, ${y0.toFixed(1)}px) rotate(${ang.toFixed(4)}rad)`;
    this.stem.style.opacity = (0.85 * opacity).toFixed(3);
    this.showStem(true);
  }

  show(on: boolean): void {
    if (on === this.on) return;
    this.on = on;
    this.el.classList.toggle('thr-on', on);
    if (!on) this.showStem(false);
  }

  showStem(on: boolean): void {
    if (on === this.stemOn) return;
    this.stemOn = on;
    this.stem.classList.toggle('thr-on', on);
  }

  dispose(): void {
    this.el.remove();
    this.stem.remove();
  }
}

/**
 * The layer the labels live in: the first child of the broadcast graphics root (so every
 * broadcast panel draws above it, and the clean feed hides it with the rest of the graphics),
 * else the canvas container.
 */
export class LabelLayer {
  readonly root: HTMLDivElement | null;
  /** canvas origin in the layer (CSS px) */
  ox = 0;
  oy = 0;
  /** broadcast phase ('pre' | 'live' | 'results'), '' without a broadcast layer */
  phase = '';

  constructor() {
    this.root = typeof document === 'undefined' ? null : (el('div', 'thr-layer') as HTMLDivElement);
  }

  /** Re-attaches when the broadcast root changes and refreshes the canvas offset. */
  sync(canvas: HTMLElement): void {
    const root = this.root;
    if (!root) return;
    const gfx = document.querySelector<HTMLElement>('.ob-gfx');
    const parent = gfx ?? canvas.parentElement;
    if (parent && root.parentElement !== parent) parent.prepend(root);
    this.phase = gfx?.dataset.phase ?? '';
    const a = canvas.getBoundingClientRect();
    const b = (parent ?? canvas).getBoundingClientRect();
    this.ox = a.left - b.left;
    this.oy = a.top - b.top;
  }

  add(l: LabelDom): void {
    this.root?.append(l.stem, l.el);
  }

  dispose(): void {
    this.root?.remove();
  }
}
