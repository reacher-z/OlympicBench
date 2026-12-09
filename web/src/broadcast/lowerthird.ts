// Lower thirds: finish ("WINNER 12.50"), measured mark ("LEADER 2.00 m") and red
// FOUL / DNF / DQ call-outs, each on air for a few seconds of broadcast time.
import type { BroadcastData } from './data';
import { h } from './dom';
import { type Gfx, type GfxFrame, type Rect, laneBox, markFor, show, subline } from './gfx';
import { type Callout, type Discipline, type Status, activeCallout, foulText, formatTime, formatValue, ordinal } from './model';

/**
 * The call-out on air this frame. Replays re-run earlier broadcast time (their call-outs are
 * already told) and the results board takes over at `resultsT`. Under the director's live
 * edit the call-out is the one it scheduled; otherwise the latest call-out whose window
 * contains T (in field events whose attempts fly at once, the latest one about `focus`, the
 * athlete the camera last cut to), and only while the picture is on its entrant or on the whole
 * field: a lower third never names a robot other than the one the camera is on.
 */
export function calloutOnAir(
  list: readonly Callout[],
  f: Pick<GfxFrame, 'T' | 'replay' | 'subject' | 'callout'>,
  resultsT: number,
  focus: number | null = null,
): Callout | null {
  if (f.replay || f.T >= resultsT) return null;
  if (f.callout !== undefined) {
    const k = f.callout;
    return k ? (list.find((c) => c.index === k.index && Math.abs(c.T - k.T) < 1e-6) ?? null) : null;
  }
  const c = activeCallout(list, f.T, focus);
  const subject = f.subject ?? -1;
  return c && (subject < 0 || subject === c.index) ? c : null;
}

/** The red tag beside a status value: what the status means on air. */
export function statusTag(status: Status | null, disc: Discipline): string {
  if (status === 'DQ') return 'Disqualified';
  if (status === 'NM') return 'No height';
  if (status === 'FOUL') return disc === 'race' ? 'No time' : 'No mark';
  return 'Did not finish';
}

/** Field events whose attempts all fly at once: the lower third follows the camera's athlete. */
const FOLLOW_SUBJECT = new Set(['shot_put', 'discus_throw', 'hammer_throw', 'javelin_throw']);

export class LowerThird implements Gfx {
  readonly el: HTMLDivElement;
  /** entrant the live shot is about (from the director), or null */
  subject: number | null = null;
  private current: Callout | null = null;
  /** screen rect of the call-out on air (measured once per call-out / layout), else null */
  box: Rect | null = null;
  private boxKey = '';
  private readonly body = h('div', 'ob-l3-body');

  constructor(private readonly d: BroadcastData) {
    this.el = h('div', 'ob-l3', this.body);
  }

  private fill(c: Callout): void {
    const d = this.d;
    const p = d.people[c.index];
    const f = d.facts[c.index];
    let value: HTMLElement;
    let tag: HTMLElement;
    let sub = subline(p);
    if (c.kind === 'out') {
      value = h('span', 'ob-l3-val ob-l3-val--status', f.status ?? 'DNF');
      tag = h('span', 'ob-l3-tag ob-l3-tag--red', statusTag(f.status, d.discipline));
      sub = `${foulText(f.foulCode ?? undefined)}${f.foulT !== null ? ` · ${formatTime(Math.max(0, f.foulT))} s` : ''}`;
    } else if (c.kind === 'finish') {
      value = h('span', 'ob-l3-val', formatTime(f.finishValue ?? 0), h('small', null, 's'));
      tag = h('span', `ob-l3-tag${c.place === 1 ? ' ob-l3-tag--gold' : ''}`, c.place === 1 ? 'Winner' : ordinal(c.place ?? 0));
    } else {
      const v = formatValue(f.value, d.unit);
      value = h('span', 'ob-l3-val', v.num, h('small', null, v.unit));
      tag = h('span', `ob-l3-tag${c.leads ? ' ob-l3-tag--gold' : ''}`, c.leads ? 'Leader' : `${ordinal(c.place ?? 0)} place`);
    }
    this.el.dataset.kind = c.kind;
    this.el.classList.toggle('ob-l3--red', c.kind === 'out');
    this.el.classList.toggle('ob-l3--gold', (c.kind !== 'out' && c.leads) || c.place === 1);
    this.el.style.setProperty('--team', p.team.primary);
    this.body.replaceChildren(
      laneBox(p.lane, 'ob-l3-lane'),
      markFor(p, 'ob-mark--l3'),
      h('div', 'ob-l3-name', h('b', null, p.name), h('small', null, sub)),
      value,
      tag,
    );
  }

  update(f: GfxFrame): void {
    const focus = this.subject !== null && FOLLOW_SUBJECT.has(this.d.eventId) && this.subject < this.d.people.length ? this.subject : null;
    const c = calloutOnAir(this.d.callouts, f, this.d.resultsT, focus);
    if (c && c !== this.current) {
      // restart the wipe when one call-out replaces another
      if (this.current) {
        this.el.classList.remove('ob-on');
        void (this.el as HTMLElement).offsetWidth;
      }
      this.fill(c);
    }
    this.current = c;
    show(this.el, !!c);
    if (!c) {
      this.box = null;
      return;
    }
    const key = `${f.layout}|${c.T}|${c.index}`;
    if (key !== this.boxKey) {
      this.boxKey = key;
      const r = this.el.getBoundingClientRect();
      // the call-out rides up with the dock: hold a margin above it
      this.box = { x0: r.left, y0: r.top - 0.08 * f.height, x1: r.right, y1: r.bottom };
    }
  }
}
