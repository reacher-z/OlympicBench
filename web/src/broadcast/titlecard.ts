// Pre-race graphics: the animated event title card and the lane line-up (start list).
import { type BroadcastData, TIMING } from './data';
import { h } from './dom';
import { type Gfx, type GfxFrame, ROUND, courseLabel, laneBox, markFor, show, subline, tierEl } from './gfx';
import { brandMark } from './marks';
import { tierBadge } from './model';
import { pictogram } from './pictograms';

export class TitleCard implements Gfx {
  readonly el: HTMLDivElement;
  private readonly name: HTMLDivElement;
  private readonly nameText: HTMLSpanElement;
  private fitAt = -1;

  constructor(d: BroadcastData) {
    this.nameText = h('span', null, d.eventName);
    this.name = h('div', 'ob-title-name', h('span', 'ob-mask', this.nameText));
    const n = d.people.length;
    const meta = [
      `${n} humanoid robot${n === 1 ? '' : 's'}`,
      'Unitree G1',
      courseLabel(d),
      'MuJoCo physics replay',
    ].filter(Boolean) as string[];
    const faces = h('div', 'ob-title-faces');
    d.people.forEach((p, i) => {
      const m = markFor(p, 'ob-mark--title');
      m.style.setProperty('--i', String(i));
      faces.append(m);
    });
    this.el = h(
      'div',
      'ob-title',
      h('div', 'ob-title-scrim'),
      h('div', 'ob-title-bars'),
      h('div', 'ob-title-sweep'),
      h(
        'div',
        'ob-title-block',
        h('div', 'ob-title-picto', pictogram(d.eventId)),
        h(
          'div',
          'ob-title-text',
          h('div', 'ob-title-kicker', h('span', 'ob-mask', brandMark('ob-title-brand'), h('span', null, 'OlympicBench')), h('span', 'ob-mask ob-title-session', 'Night session')),
          this.name,
          h('div', 'ob-title-round', h('span', 'ob-mask', h('span', null, ROUND))),
          h('div', 'ob-title-rule'),
          h('div', 'ob-title-meta', ...meta.map((m) => h('span', null, m))),
          faces,
        ),
      ),
    );
  }

  /** Scales the event name down until it fits inside title-safe (long names, phones). */
  private fit(f: GfxFrame): void {
    this.el.style.setProperty('--fit', '1');
    const textW = this.nameText.offsetWidth;
    if (!textW) return;
    const base = this.el.getBoundingClientRect().left;
    const left = this.name.getBoundingClientRect().left - base;
    const avail = f.width - left - Math.max(f.width * 0.05, 16);
    this.el.style.setProperty('--fit', Math.min(1, avail / textW).toFixed(3));
    this.fitAt = f.layout;
  }

  update(f: GfxFrame): void {
    const on = f.T >= TIMING.titleIn && f.T < TIMING.titleOut;
    if (on && this.fitAt !== f.layout) this.fit(f);
    show(this.el, on);
  }
}

export class StartList implements Gfx {
  readonly el: HTMLDivElement;

  constructor(d: BroadcastData) {
    const rows = h('ol', 'ob-board-rows');
    const byLane = [...d.people].sort((a, b) => a.lane - b.lane);
    byLane.forEach((p, i) => {
      const r = d.entrants[p.index].replay.header.result;
      const li = h(
        'li',
        'ob-row',
        laneBox(p.lane),
        markFor(p),
        h('div', 'ob-name', h('b', null, p.name), h('small', null, subline(p, false))),
        h('div', 'ob-row-tier', tierEl(tierBadge(r))),
        p.preview ? h('span', 'ob-chip ob-chip--preview', 'Preview') : h('span', 'ob-chip', `Trial seed ${p.seed}`),
      );
      li.style.setProperty('--i', String(i));
      li.style.setProperty('--team', p.team.primary);
      rows.append(li);
    });
    const foot = [courseLabel(d), 'Unitree G1', 'Recorded MuJoCo physics', 'Tier = benchmark tier of this attempt'].filter(Boolean) as string[];
    this.el = h(
      'div',
      'ob-board ob-lineup',
      h(
        'header',
        'ob-board-head',
        h('span', 'ob-board-picto', pictogram(d.eventId)),
        h('div', 'ob-board-titles', h('span', 'ob-board-kicker', 'Start list'), h('span', 'ob-board-title', d.eventName)),
        h('span', 'ob-board-round', ROUND),
      ),
      h('div', 'ob-board-cols', h('span', null, 'Lane'), h('span', null, ''), h('span', null, 'Athlete'), h('span', null, 'Benchmark'), h('span', null, 'Attempt')),
      rows,
      h('footer', 'ob-board-foot', ...foot.map((t) => h('span', null, t))),
    );
    this.el.style.setProperty('--rows', String(byLane.length));
  }

  update(f: GfxFrame): void {
    show(this.el, f.T >= TIMING.lineupIn && f.T < TIMING.lineupOut);
  }
}
