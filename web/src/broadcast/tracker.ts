// Live standings: the race position tracker (rows re-order as robots overtake, fall or
// finish) and the field-event mark board (marks best-first, fouls in red, latest flashes).
import { type BroadcastData, TIMING } from './data';
import { h, setStyle, setText, toggle } from './dom';
import { type Gfx, markFor, show } from './gfx';
import type { LiveFrame } from './clock';
import { fieldStandings, formatTime, formatValue } from './model';
import { pictogram } from './pictograms';

interface Row {
  el: HTMLLIElement;
  pos: HTMLSpanElement;
  value: HTMLSpanElement;
}

function makeRows(d: BroadcastData, list: HTMLOListElement): Row[] {
  return d.people.map((p) => {
    const pos = h('span', 'ob-trk-pos', '');
    const value = h('span', 'ob-trk-val', '');
    // the lane chip carries the number painted on the robot, in its team colour
    const el = h('li', 'ob-trk-row', pos, h('span', 'ob-trk-lane', String(p.lane)), markFor(p, 'ob-mark--sm'), h('span', 'ob-trk-name', p.name, p.twin && h('small', 'ob-seed', `S${p.seed}`)), value);
    el.style.setProperty('--team', p.team.primary);
    list.append(el);
    return { el, pos, value };
  });
}

/** Gaps settle this long after the gun before the tracker shows them (s). */
export const GAP_FROM = 1.5;

/**
 * What a running row reads: nothing just after the gun; then the front runner's distance and
 * everyone else's gap to it (one decimal); once a robot is home, the distance still to go.
 */
export function runningValue(dist: number, gap: number | null, T: number, course: number | null): string {
  if (T < GAP_FROM) return '';
  if (course !== null) return `${Math.max(0, course - dist).toFixed(1)} m to go`;
  if (gap === null || gap < 0.05) return `${dist.toFixed(1)} m`;
  return `−${gap.toFixed(1)} m`;
}

/** Rows from this rank on are the tail a phone screen leaves off the standings. */
export const TAIL_FROM = 5;

export class Tracker implements Gfx {
  readonly el: HTMLDivElement;
  private readonly rows: Row[];

  constructor(private readonly d: BroadcastData) {
    const list = h('ol', 'ob-trk-list');
    this.rows = makeRows(d, list);
    this.el = h('div', 'ob-trk', list);
    this.el.style.setProperty('--n', String(d.people.length));
  }

  update(f: LiveFrame): void {
    const d = this.d;
    const on = !!f.standings && f.T >= TIMING.lineupOut + 0.25 && f.T < d.resultsT;
    show(this.el, on);
    if (!on || !f.standings) return;
    const course = d.course ? d.course.finish - d.course.start : null;
    const someoneHome = f.standings.some((s) => s.state === 'finished');
    f.standings.forEach((s, k) => {
      const r = this.rows[s.index];
      setStyle(r.el, '--k', String(k));
      toggle(r.el, 'ob-trk-row--tail', k >= TAIL_FROM);
      setText(r.pos, s.rank !== null ? String(s.rank) : '');
      toggle(r.el, 'ob-trk-row--out', s.state === 'out');
      toggle(r.el, 'ob-trk-row--fin', s.state === 'finished');
      toggle(r.el, 'ob-trk-row--lead', s.rank === 1 && s.state !== 'waiting');
      let v = '';
      if (s.state === 'out') v = d.facts[s.index].status ?? 'DNF';
      else if (s.state === 'finished' && s.time !== null) v = formatTime(s.time);
      else if (s.state === 'running') v = runningValue(s.dist, s.gap, f.T, someoneHome ? course : null);
      else v = '';
      setText(r.value, v);
    });
  }
}

export class MarkBoard implements Gfx {
  readonly el: HTMLDivElement;
  private readonly rows: Row[];
  private readonly count = h('span', 'ob-marks-sub');

  constructor(private readonly d: BroadcastData) {
    const list = h('ol', 'ob-trk-list');
    this.rows = makeRows(d, list);
    this.el = h(
      'div',
      'ob-trk ob-marks',
      h('header', 'ob-marks-head', h('span', 'ob-marks-picto', pictogram(d.eventId)), h('span', 'ob-marks-title', 'Standings'), this.count),
      list,
    );
    this.el.style.setProperty('--n', String(d.people.length));
  }

  update(f: LiveFrame): void {
    const d = this.d;
    const on = f.T >= TIMING.lineupOut + 0.25 && f.T < d.resultsT;
    show(this.el, on);
    if (!on) return;
    const rows = fieldStandings(d.facts, d.higherIsBetter, f.T);
    const done = rows.filter((r) => r.state !== 'waiting').length;
    setText(this.count, `${d.eventName} · ${done} of ${rows.length} attempts`);
    rows.forEach((s, k) => {
      const r = this.rows[s.index];
      setStyle(r.el, '--k', String(k));
      toggle(r.el, 'ob-trk-row--tail', k >= TAIL_FROM);
      setText(r.pos, s.rank !== null ? String(s.rank) : '');
      toggle(r.el, 'ob-trk-row--out', s.state === 'foul');
      toggle(r.el, 'ob-trk-row--wait', s.state === 'waiting');
      toggle(r.el, 'ob-trk-row--lead', s.rank === 1);
      toggle(r.el, 'ob-trk-row--latest', s.at !== null && f.T - s.at < 2.4);
      let v = '';
      if (s.state === 'mark') {
        const fv = formatValue(s.value, d.unit);
        v = `${fv.num} ${fv.unit}`;
      } else if (s.state === 'foul') v = d.facts[s.index].status ?? 'FOUL';
      else v = '—';
      setText(r.value, v);
    });
  }
}
