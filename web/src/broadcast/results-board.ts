// Post-race graphics: the results board (medal placings among on-screen entrants, score,
// benchmark tier badge, FOUL / DNF / DQ red rows ranked last) and the photo-finish strip.
import type { BroadcastData } from './data';
import { h } from './dom';
import { type Gfx, type GfxFrame, ROUND, laneBox, markFor, medalEl, show, subline, tierEl } from './gfx';
import { formatTime, photoFinishPlan } from './model';
import { pictogram } from './pictograms';

export class ResultsBoard implements Gfx {
  readonly el: HTMLDivElement;

  constructor(private readonly d: BroadcastData) {
    const rows = h('ol', 'ob-board-rows');
    d.results.forEach((r, i) => {
      const p = d.people[r.index];
      const score = r.valid
        ? h('span', 'ob-score', h('b', null, r.scoreNum), h('small', null, r.unit))
        : h('span', 'ob-score ob-score--status', h('b', null, r.scoreNum));
      const li = h(
        'li',
        `ob-row ob-res-row${r.valid ? '' : ' ob-row--out'}${r.medal ? ` ob-row--${r.medal}` : ''}`,
        medalEl(r.medal, r.place),
        laneBox(p.lane, 'ob-lane ob-lane--sm'),
        markFor(p),
        h('div', 'ob-name', h('b', null, p.name), h('small', null, r.reason ?? subline(p))),
        score,
        h('div', 'ob-row-tier', r.valid ? tierEl(r.tier) : h('span', 'ob-tier ob-tier--none', h('span', 'ob-tier-name', 'No score'))),
      );
      if (r.preview) li.querySelector('.ob-name small')?.append(h('span', 'ob-chip ob-chip--preview ob-chip--inline', 'Preview'));
      li.style.setProperty('--i', String(i));
      li.style.setProperty('--team', p.team.primary);
      rows.append(li);
    });
    const unit = d.unit === 's' ? 'Time' : d.discipline === 'height' ? 'Height' : 'Distance';
    this.el = h(
      'div',
      'ob-board ob-results',
      h(
        'header',
        'ob-board-head',
        h('span', 'ob-board-picto', pictogram(d.eventId)),
        h('div', 'ob-board-titles', h('span', 'ob-board-kicker', 'Official results'), h('span', 'ob-board-title', d.eventName)),
        h('span', 'ob-board-round', ROUND),
      ),
      h('div', 'ob-board-cols ob-res-cols', h('span', null, 'Place'), h('span', null, 'Lane'), h('span', null, ''), h('span', null, 'Athlete'), h('span', null, unit), h('span', null, 'Benchmark')),
      rows,
      h('footer', 'ob-board-foot', h('span', null, d.discipline === 'race' ? 'Medals rank the robots in this race' : 'Medals rank the robots in this final'), h('span', null, 'Benchmark tier and points from OlympicBench scoring')),
    );
  }

  update(f: GfxFrame): void {
    show(this.el, f.T >= this.d.resultsT);
  }
}

/**
 * Photo-finish strip: the close finishers on a time axis around the line, to the thousandth,
 * the way a slit camera reads the finish. Only on air when 1st and 2nd are separated by
 * less than the event's threshold; the axis covers the winner plus the pack within 0.3 s,
 * and anyone slower is counted in a "+N more" chip. Labels stack so they never overlap.
 */
export class PhotoFinish implements Gfx {
  readonly el: HTMLDivElement;
  /** the strip goes on air for this race */
  readonly active: boolean;
  /** 1st-to-2nd margin (s), or null with fewer than two finishers */
  readonly margin: number | null;
  private readonly strip = h('div', 'ob-pf-strip');
  private readonly marks: { line: HTMLDivElement; label: HTMLSpanElement }[] = [];
  private laidOut = 0;

  constructor(private readonly d: BroadcastData) {
    const fin = d.finishers.filter((f) => f.finishValue !== null);
    const plan = photoFinishPlan(
      fin.map((f) => f.finishValue!),
      d.eventId,
    );
    this.margin = plan.margin;
    this.active = d.discipline === 'race' && plan.active;
    const a = plan.from;
    const b = plan.to;
    const ticks = h('div', 'ob-pf-ticks');
    const step = niceStep((b - a) / 8);
    for (let t = Math.ceil(a / step) * step; t <= b + 1e-9; t += step) {
      const tick = h('span', 'ob-pf-tick', formatTime(t, step < 0.01 ? 3 : 2));
      tick.style.left = `${((t - a) / (b - a)) * 100}%`;
      ticks.append(tick);
    }
    const shown = fin.slice(0, plan.shown);
    shown.forEach((f, i) => {
      const p = d.people[f.index];
      const label = h(
        'span',
        'ob-pf-label',
        h('b', null, `${i + 1}`),
        markFor(p, 'ob-mark--xs'),
        h('span', null, p.name, p.twin && h('small', 'ob-seed', `S${p.seed}`)),
        h('em', null, formatTime(f.finishValue!, 3)),
      );
      const line = h('div', `ob-pf-line${i === 0 ? ' ob-pf-line--first' : ''}`, label);
      line.style.left = `${((f.finishValue! - a) / (b - a)) * 100}%`;
      line.style.setProperty('--team', p.team.primary);
      this.strip.append(line);
      this.marks.push({ line, label });
    });
    const more = plan.more;
    this.el = h(
      'div',
      'ob-pf',
      h(
        'div',
        'ob-pf-head',
        h('span', 'ob-pf-title', 'Photo finish'),
        h('span', 'ob-pf-sub', this.margin !== null ? `1st to 2nd · ${formatTime(this.margin, 3)} s` : ''),
        more > 0 && h('span', 'ob-pf-more', `+${more} more`),
      ),
      this.strip,
      ticks,
    );
    this.el.hidden = !this.active;
    void document.fonts?.ready.then(() => (this.laidOut = 0));
  }

  /** Places each label right of its line (left when it would overflow), first free row. */
  private layout(): void {
    const width = this.strip.clientWidth;
    if (!width || width === this.laidOut) return;
    this.laidOut = width;
    const gap = Math.max(4, width * 0.006);
    const rows: [number, number][][] = [];
    for (const { line, label } of this.marks) {
      const x = line.offsetLeft;
      const w = label.offsetWidth;
      const right = x + gap + w <= width - 2;
      const l = right ? x + gap : x - gap - w;
      let row = rows.findIndex((r) => r.every(([s, e]) => l + w + gap < s || l > e + gap));
      if (row < 0) row = rows.push([]) - 1;
      rows[row].push([l, l + w]);
      label.classList.toggle('ob-pf-label--left', !right);
      label.style.setProperty('--row', String(row));
    }
    this.strip.style.setProperty('--rows', String(Math.max(2, rows.length)));
  }

  update(f: GfxFrame): void {
    const on = this.active && f.T >= this.d.resultsT + 0.5;
    if (on) this.layout();
    show(this.el, on);
  }
}

function niceStep(raw: number): number {
  const p = 10 ** Math.floor(Math.log10(raw));
  const m = raw / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}
