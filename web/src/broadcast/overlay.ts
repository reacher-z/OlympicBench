// The broadcast graphics package: builds every graphic for the entrants on stage and drives
// them from broadcast time T each frame (title card → start list → live clock / tracker /
// lower thirds / record line → results board + photo finish). HTML/CSS over the canvas.
import './styles.css';
import type { PerspectiveCamera, Scene } from 'three/webgpu';
import type { IndexEntry } from '../core/types';
import { letterboxed } from '../director/cinema';
import type { Entrant } from '../entrants/entrant';
import { ChannelBug, EventBug, type LiveFrame } from './clock';
import { type BroadcastData, TIMING, buildData } from './data';
import { h } from './dom';
import type { Gfx, Rect } from './gfx';
import { LowerThird } from './lowerthird';
import { raceStandings } from './model';
import { NameTags } from './nametags';
import { RecordLine } from './recordline';
import { PhotoFinish, ResultsBoard } from './results-board';
import { ScreenProjector } from './screen';
import { StartList, TitleCard } from './titlecard';
import { MarkBoard, Tracker } from './tracker';

export interface OverlayFrameInput {
  speed: number;
  playing: boolean;
  camera: PerspectiveCamera | null;
  /** the director has a slow-motion replay on air */
  replay?: boolean;
  /** entrant that replay is about (-1 when unknown) */
  replaySubject?: number;
  /** the director has its labelled mark comparison on air */
  marks?: boolean;
  /** entrant the picture is about (-1: the field) */
  subject?: number;
  /** call-out the live edit has on air (see GfxFrame.callout) */
  callout?: { T: number; index: number } | null;
}

export class BroadcastOverlay {
  readonly root: HTMLDivElement;
  data: BroadcastData | null = null;
  private gfx: Gfx[] = [];
  private replayWindow: { from: number; to: number } | null = null;
  private lastT = Number.NaN;
  private side: HTMLElement | null = null;
  /** graphics whose screen rect in-scene labels keep clear of (while on air) */
  private blockers: HTMLElement[] = [];
  private size: { w: number; h: number; reserve: number; rects: Rect[] } | null = null;
  private layout = 0;
  private readonly projector = new ScreenProjector();
  private readonly obstacles: Rect[] = [];
  private phase = '';
  private l3: LowerThird | null = null;
  private board: ResultsBoard | null = null;
  /** the results board's screen rect once it has landed (re-measured per layout) */
  private boardRect: Rect | null = null;
  private boardLayout = -1;
  private boardOnAt = 0;
  /** athlete of the director's latest shot that named one */
  private subject: number | null = null;

  constructor(parent: HTMLElement) {
    this.root = h('div', 'ob-gfx');
    this.root.setAttribute('aria-hidden', 'true');
    parent.prepend(this.root);
    // measure on resize only, so the per-frame update never forces a layout
    const invalidate = () => (this.size = null);
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(invalidate).observe(this.root);
    // webfonts land after the first frames: re-measure text-fitted graphics when they do
    void document.fonts?.ready.then(invalidate);
    document.fonts?.addEventListener?.('loadingdone', invalidate);
  }

  private measure(): { w: number; h: number; reserve: number; rects: Rect[] } {
    if (this.size) return this.size;
    const w = this.root.clientWidth || window.innerWidth;
    const h = this.root.clientHeight || window.innerHeight;
    const left = this.side?.offsetLeft ?? 0;
    const reserve = this.side && left > w / 2 ? w - left + 12 : 0;
    const base = this.root.getBoundingClientRect();
    const rects = this.blockers.map((el) => {
      const r = el.getBoundingClientRect();
      return { x0: r.left - base.left, y0: r.top - base.top, x1: r.right - base.left, y1: r.bottom - base.top };
    });
    this.size = { w, h, reserve, rects };
    this.layout++;
    return this.size;
  }

  setHidden(hidden: boolean): void {
    this.root.classList.toggle('ob-gfx--hidden', hidden);
  }

  setScene(eventId: string, entrants: Entrant[], index: readonly IndexEntry[], scene: Scene | null = null): void {
    this.clear();
    if (!entrants.length) return;
    const d = buildData(eventId, entrants, index);
    this.data = d;
    this.root.dataset.event = eventId;
    this.root.dataset.discipline = d.discipline;
    this.root.style.setProperty('--n', String(entrants.length));
    this.root.classList.toggle('ob-gfx--dense', entrants.length > 6);
    const live: Gfx[] = d.discipline === 'race' ? [new Tracker(d)] : [new MarkBoard(d)];
    this.side = d.discipline === 'race' ? null : (live[0].el as HTMLElement);
    const bug = new EventBug(d);
    const chan = new ChannelBug(d);
    const pf = new PhotoFinish(d);
    this.root.classList.toggle('ob-gfx--pf', pf.active);
    this.blockers = [bug.el, chan.el, live[0].el as HTMLElement];
    this.size = null;
    const l3 = new LowerThird(d);
    this.l3 = l3;
    const board = new ResultsBoard(d);
    this.board = board;
    this.boardRect = null;
    this.gfx = [
      // tags first: they publish their rects as obstacles for the record label
      new NameTags(d),
      new RecordLine(d, scene),
      new TitleCard(d),
      new StartList(d),
      bug,
      chan,
      ...live,
      l3,
      board,
      pf,
    ];
    for (const g of this.gfx) this.root.append(g.el);
  }

  clear(): void {
    for (const g of this.gfx) {
      g.dispose?.();
      g.el.remove();
    }
    this.gfx = [];
    this.blockers = [];
    this.l3 = null;
    this.board = null;
    this.boardRect = null;
    this.data = null;
    this.phase = '';
    this.replayWindow = null;
    this.lastT = Number.NaN;
  }

  /** The director cut to a shot about entrant `i` (undefined: a shot about no one). */
  onShot(i: number | undefined): void {
    if (typeof i === 'number') this.subject = i;
  }

  /** A director replay sequence is about to play broadcast [from, to]. */
  onReplay(from: number, to: number): void {
    this.replayWindow = { from, to };
  }

  update(T: number, input: OverlayFrameInput): void {
    const d = this.data;
    if (!d) return;
    const { w, h: hgt, reserve, rects } = this.measure();
    const rw = this.replayWindow;
    if (rw && (T > rw.to + 0.05 || T < rw.from - 0.25)) this.replayWindow = null;
    const replay = input.replay ?? !!this.replayWindow;
    if (replay !== this.root.classList.contains('ob-gfx--replay')) this.root.classList.toggle('ob-gfx--replay', replay);
    this.lastT = T;
    // pre (title + start list) / live / results: lets CSS hand the screen to one board at a time
    const phase = T < TIMING.lineupOut ? 'pre' : T >= d.resultsT ? 'results' : 'live';
    if (phase !== this.phase) {
      this.phase = phase;
      this.root.dataset.phase = phase;
    }
    this.obstacles.length = 0;
    this.blockers.forEach((el, i) => {
      if (el.classList.contains('ob-on')) this.obstacles.push(rects[i]);
    });
    if (this.l3) this.l3.subject = this.subject;
    if (this.l3?.box) this.obstacles.push(this.l3.box);
    // replays: the letterbox bars (2.39:1) hold the top and bottom of the frame
    if (replay && letterboxed(w / Math.max(1, hgt))) {
      const bar = Math.max(0, (hgt - w / 2.39) / 2);
      if (bar > 1) this.obstacles.push({ x0: 0, y0: 0, x1: w, y1: bar }, { x0: 0, y0: hgt - bar, x1: w, y1: hgt });
    }
    // the control dock while it is up (labels never sit under the scrubber)
    const dock = typeof document !== 'undefined' ? parseFloat(document.documentElement.style.getPropertyValue('--ob-dock')) || 0 : 0;
    if (dock > 0) this.obstacles.push({ x0: 0, y0: hgt - dock - 8, x1: w, y1: hgt });
    const f: LiveFrame = {
      T,
      speed: input.speed,
      playing: input.playing,
      replay,
      replaySubject: replay ? (input.replaySubject ?? -1) : -1,
      marks: !!input.marks,
      subject: input.subject ?? -1,
      callout: input.callout,
      dock,
      camera: input.camera,
      width: w,
      height: hgt,
      reserveRight: reserve,
      reserveBottom: dock,
      layout: this.layout,
      screens: this.projector.project(d.entrants, input.camera, w, hgt),
      obstacles: this.obstacles,
      standings: d.discipline === 'race' ? raceStandings(d.entrants.map((e) => e.replay), d.facts, T) : null,
    };
    for (const g of this.gfx) g.update(f);
    // the results board's rect, measured once its entrance has played (in-scene mark tags
    // avoid it); the entrance is a CSS transition, so this waits on the wall clock
    const now = typeof performance !== 'undefined' ? performance.now() : 0;
    if (phase !== 'results') {
      this.boardOnAt = 0;
      this.boardLayout = -1;
    } else if (!this.boardOnAt) this.boardOnAt = now;
    if (phase === 'results' && this.board && now - this.boardOnAt > 900 && this.boardLayout !== this.layout) {
      const r = this.board.el.getBoundingClientRect();
      const base = this.root.getBoundingClientRect();
      this.boardRect = r.width > 0 ? { x0: r.left - base.left, y0: r.top - base.top, x1: r.right - base.left, y1: r.bottom - base.top } : null;
      this.boardLayout = this.layout;
    }
  }

  /**
   * Screen rects held by the graphics on air this frame (bugs, standings, lower third, name
   * tags, the dock, replay bars, the results board): labels drawn by others keep clear of them.
   */
  screenBlockers(): readonly Rect[] {
    const out: Rect[] = this.obstacles.slice();
    if (this.phase === 'results' && this.boardRect) out.push(this.boardRect);
    return out;
  }

  /** Broadcast T of the last update (NaN before the first). */
  get T(): number {
    return this.lastT;
  }
}
