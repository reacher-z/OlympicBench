// AR name tags: lane, provider mark and model name standing above each robot's head, so a
// wide shot says which robot is which model. On air for the line-up and the start, for a
// moment after each finish or fall (with the place and time, or the red status), for
// field events through each attempt until its mark is in, and always for the robot the
// camera is on. Tags stack upward when they
// would overlap, nearest robot first, each on a thin stem down to its robot.
import { type BroadcastData, TIMING } from './data';
import { h, setStyle, setText, toggle } from './dom';
import { type Gfx, type GfxFrame, type Rect, markFor, overlaps, show } from './gfx';
import { formatTime, formatValue, ordinal } from './model';

/** Broadcast windows (s): start tags until just after the gun; result tags for this long. */
export const TAGS = { startUntil: 1.2, hold: 2.5 };

interface Tag {
  el: HTMLDivElement;
  stem: HTMLDivElement;
  lane: HTMLSpanElement;
  val: HTMLSpanElement;
  /** full tag size, and the width of the lane-only chip it falls back to in a crowd */
  w: number;
  h: number;
  cw: number;
  key: string;
  rect: Rect;
  hasValue: boolean;
}

/** A full tag that would have to climb more than this many tag heights becomes a lane chip. */
const MAX_CLIMB = 2.2;

export type TagValue = { text: string; tone: 'gold' | 'red' | 'plain' } | null;

/** Whether entrant i's tag is on air at T, and what it reads. */
export function tagState(d: BroadcastData, i: number, T: number): { on: boolean; value: TagValue } {
  if (T < TIMING.lineupOut || T >= d.resultsT) return { on: false, value: null };
  const f = d.facts[i];
  if (d.discipline === 'race') {
    if (f.finishT !== null && f.valid && T >= f.finishT) {
      const place = d.finishers.indexOf(f) + 1;
      const on = T < f.finishT + TAGS.hold;
      return { on, value: { text: `${ordinal(place)}  ${formatTime(f.finishValue ?? 0)}`, tone: place === 1 ? 'gold' : 'plain' } };
    }
    if (!f.valid && f.foulT !== null && T >= f.foulT) {
      return { on: T < f.foulT + TAGS.hold, value: { text: f.status ?? 'DNF', tone: 'red' } };
    }
    return { on: T <= TAGS.startUntil, value: null };
  }
  if (T < f.revealT) return { on: true, value: null };
  const on = T < f.revealT + TAGS.hold;
  if (f.valid && f.value !== null) {
    const v = formatValue(f.value, d.unit);
    return { on, value: { text: `${v.num} ${v.unit}`, tone: 'plain' } };
  }
  return { on, value: { text: f.status ?? 'FOUL', tone: 'red' } };
}

/** Field events: from this many tags on screen, the tags thin out to the leaders. */
const CROWD = 5;

/**
 * The live tags that carry the full name and mark. On a field event with a crowd of tags (an
 * overview of every lane), only the three best marks in so far and the robot on camera keep
 * theirs; the other lanes show their lane chip. Races and small groups keep every full tag.
 */
export function fullTags(d: BroadcastData, live: readonly number[], T: number, hero: number): Set<number> {
  if (d.discipline === 'race' || live.length < CROWD) return new Set(live);
  const marked = live.filter((i) => {
    const f = d.facts[i];
    return T >= f.revealT && f.valid && f.value !== null;
  });
  const dir = d.higherIsBetter ? -1 : 1;
  marked.sort((a, b) => dir * ((d.facts[a].value ?? 0) - (d.facts[b].value ?? 0)));
  const full = new Set(marked.slice(0, 3));
  if (live.includes(hero)) full.add(hero);
  return full;
}

/**
 * Puts a w x h chip centred under a robot's screen box (its feet), inside the frame and above
 * `floor`. Returns false when there is no room below the robot.
 */
export function placeBelow(r: Rect, box: Rect, w: number, hgt: number, gap: number, W: number, floor: number): boolean {
  const cx = (box.x0 + box.x1) / 2;
  r.x0 = Math.min(Math.max(cx - w / 2, 8), W - 8 - w);
  r.x1 = r.x0 + w;
  r.y0 = box.y1 + gap;
  r.y1 = r.y0 + hgt;
  return r.y1 <= floor;
}

export class NameTags implements Gfx {
  readonly el: HTMLDivElement;
  private readonly tags: Tag[];
  private readonly order: number[] = [];

  constructor(private readonly d: BroadcastData) {
    this.el = h('div', 'ob-ar-layer ob-on');
    this.tags = d.people.map((p) => {
      const val = h('span', 'ob-ar-val');
      const lane = h('span', 'ob-ar-lane', String(p.lane));
      const el = h('div', 'ob-ar', lane, markFor(p, 'ob-mark--ar'), h('span', 'ob-ar-name', p.name, p.twin && h('small', 'ob-seed', `S${p.seed}`)), val);
      el.style.setProperty('--team', p.team.primary);
      const stem = h('div', 'ob-ar-stem');
      stem.style.setProperty('--team', p.team.primary);
      this.el.append(stem, el);
      return { el, stem, lane, val, w: 0, h: 0, cw: 0, key: '', rect: { x0: 0, y0: 0, x1: 0, y1: 0 }, hasValue: false };
    });
  }

  update(f: GfxFrame): void {
    const W = f.width;
    const H = f.height;
    const u = Math.max(0.5, Math.min(W / 1920, H / 1080));
    const gap = 6 * u;
    const stemMin = 16 * u;
    const blockers = f.obstacles.slice();
    this.order.length = 0;
    for (let i = 0; i < this.tags.length; i++) {
      const t = this.tags[i];
      const st = tagState(this.d, i, f.T);
      const s = f.screens[i];
      const anchor = s?.tag;
      // the director's mark tags already name everyone during the comparison; a replay
      // about one entrant tags only that entrant
      const others = f.replay && f.replaySubject >= 0 && i !== f.replaySubject;
      // the robot the camera is on always carries its name
      const hero = (f.subject ?? -1) === i && f.T >= TIMING.lineupOut && f.T < this.d.resultsT;
      const live = (st.on || hero) && !f.marks && !others && !!s && s.visible && !!anchor && anchor.x > -40 && anchor.x < W + 40 && anchor.y > 0 && anchor.y < H;
      const text = st.value?.text ?? '';
      setText(t.val, text);
      t.hasValue = !!st.value;
      toggle(t.el, 'ob-ar--val', !!st.value);
      toggle(t.el, 'ob-ar--gold', st.value?.tone === 'gold');
      toggle(t.el, 'ob-ar--red', st.value?.tone === 'red');
      if (!live) {
        show(t.el, false);
        show(t.stem, false);
        continue;
      }
      const key = `${f.layout}|${text}`;
      if (t.key !== key || !t.w) {
        const compact = t.el.classList.contains('ob-ar--compact');
        if (compact) t.el.classList.remove('ob-ar--compact');
        t.w = t.el.offsetWidth;
        t.h = t.el.offsetHeight;
        t.cw = t.lane.offsetWidth;
        if (compact) t.el.classList.add('ob-ar--compact');
        t.key = t.w ? key : '';
      }
      this.order.push(i);
    }
    // a fresh result first, then the nearest robot; others climb above the tags they would cover
    this.order.sort((a, b) => Number(this.tags[b].hasValue) - Number(this.tags[a].hasValue) || f.screens[a].depth - f.screens[b].depth);
    const placed: Rect[] = [];
    const place = (t: Tag, a: { x: number; y: number }, w: number): number => {
      const r = t.rect;
      r.x0 = Math.min(Math.max(a.x - w / 2, 8), W - 8 - w);
      r.x1 = r.x0 + w;
      r.y1 = a.y - stemMin;
      r.y0 = r.y1 - t.h;
      for (let guard = 0; guard <= placed.length; guard++) {
        const hit = placed.find((p) => overlaps(r, p, gap * 0.5));
        if (!hit) break;
        r.y1 = hit.y0 - gap;
        r.y0 = r.y1 - t.h;
      }
      return a.y - stemMin - r.y1;
    };
    const blocked = (r: Rect) => r.y0 < 4 || blockers.some((b) => overlaps(r, b, 4));
    const full = fullTags(this.d, this.order, f.T, f.subject ?? -1);
    for (const i of this.order) {
      const t = this.tags[i];
      const a = f.screens[i].tag!;
      // full tag where it fits and the lane leads (see fullTags); a lane chip in a crowd or
      // beside a board; nothing under a board
      const compact = !full.has(i) || place(t, a, t.w) > MAX_CLIMB * t.h || blocked(t.rect);
      let below = false;
      if (compact) {
        place(t, a, t.cw);
        if (blocked(t.rect)) {
          // under a board above the head: the lane chip stands below the robot's feet instead
          below = placeBelow(t.rect, f.screens[i].box, t.cw, t.h, gap, W, H - Math.max(f.dock, f.reserveBottom ?? 0) - 4);
          if (!below || blocked(t.rect) || placed.some((p) => overlaps(t.rect, p, gap * 0.5))) {
            show(t.el, false);
            show(t.stem, false);
            continue;
          }
        }
      }
      toggle(t.el, 'ob-ar--compact', compact);
      const r = t.rect;
      placed.push({ ...r });
      // later graphics (the record label) keep clear of the tags
      f.obstacles.push(below ? { x0: r.x0, y0: r.y0, x1: r.x1, y1: r.y1 } : { x0: r.x0, y0: r.y0, x1: r.x1, y1: a.y });
      setStyle(t.el, 'transform', `translate(${r.x0.toFixed(1)}px, ${r.y0.toFixed(1)}px)`);
      if (!below) {
        const sx = Math.min(Math.max(a.x, r.x0 + 3), r.x1 - 3);
        setStyle(t.stem, 'transform', `translate(${sx.toFixed(1)}px, ${r.y1.toFixed(1)}px) scaleY(${Math.max(1, a.y - r.y1).toFixed(1)})`);
      }
      show(t.el, true);
      show(t.stem, !below);
    }
  }
}
