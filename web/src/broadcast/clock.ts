// Live graphics: the event bug with running race clock + distance readout (top left) and
// the channel bug with PREVIEW DATA / slow-motion / replay tags (top right).
import { type BroadcastData, TIMING } from './data';
import { h, setStyle, setText, toggle } from './dom';
import { type Gfx, type GfxFrame, ROUND, markFor, show, trimNum } from './gfx';
import { brandMark } from './marks';
import { type StandingRow, formatTime } from './model';
import { pictogram } from './pictograms';

export interface LiveFrame extends GfxFrame {
  standings: StandingRow[] | null;
}

export class EventBug implements Gfx {
  readonly el: HTMLDivElement;
  private readonly time = h('span', 'ob-clock-time', '0.00');
  private readonly dist = h('span', 'ob-clock-dist');
  private readonly clock: HTMLDivElement;
  private readonly bar = h('div', 'ob-bug-bar', h('span', 'ob-bug-bar-fill'));
  private readonly race: boolean;

  constructor(private readonly d: BroadcastData) {
    this.race = d.discipline === 'race';
    this.clock = h('div', 'ob-bug-clock', this.time, this.dist);
    this.el = h(
      'div',
      `ob-bug${this.race ? ' ob-bug--race' : ''}`,
      h('div', 'ob-bug-picto', pictogram(d.eventId)),
      h('div', 'ob-bug-main', h('span', 'ob-bug-event', d.eventName), h('span', 'ob-bug-round', `${ROUND} · OlympicBench`)),
      this.clock,
      this.bar,
    );
  }

  update(f: LiveFrame): void {
    const d = this.d;
    show(this.el, f.T >= TIMING.titleOut - 0.1);
    const live = this.race && f.T >= TIMING.lineupOut;
    toggle(this.el, 'ob-bug--clock', live);
    if (!live) return;
    const winner = d.finishers[0];
    const stopped = winner?.finishT != null && f.T >= winner.finishT;
    // nobody left racing and nobody finished: the clock halts on the last fall
    const halted = !winner && !!f.standings?.length && f.T >= 0 && f.standings.every((r) => r.state === 'out');
    const T = Math.min(Math.max(0, f.T), d.motionEnd);
    const haltT = halted ? Math.max(0, ...d.facts.map((x) => Math.min(x.foulT ?? x.end, x.end))) : T;
    setText(this.time, stopped ? formatTime(winner.finishValue ?? winner.finishT ?? T) : formatTime(Math.min(T, haltT)));
    toggle(this.clock, 'ob-clock--stopped', stopped);
    toggle(this.clock, 'ob-clock--halted', halted);
    if (halted) {
      setText(this.dist, 'No finishers');
      setStyle(this.bar, '--p', '0');
      return;
    }
    const lead = f.standings?.find((r) => r.state !== 'out');
    const len = d.course ? d.course.finish - d.course.start : 0;
    if (len > 0 && lead && f.T >= 0) {
      // the leader's root trails the touch / line by a few cm: a finished race reads the full course
      const shown = lead.state === 'finished' ? d.course!.length : (lead.dist / len) * d.course!.length;
      setText(this.dist, `${shown.toFixed(1)} / ${trimNum(d.course!.length)} m`);
      setStyle(this.bar, '--p', String(Math.min(1, shown / d.course!.length)));
    } else {
      setText(this.dist, d.course ? `${trimNum(d.course.length)} m` : '');
      setStyle(this.bar, '--p', '0');
    }
  }
}

export class ChannelBug implements Gfx {
  readonly el: HTMLDivElement;
  private readonly slow = h('span', 'ob-tag ob-tag--slow');
  private readonly replay = h('span', 'ob-tag ob-tag--replay', 'Replay');
  /** who the replay is about: lane, mark, name */
  private readonly who = h('span', 'ob-tag ob-tag--who');
  private whoIndex = -2;

  constructor(private readonly d: BroadcastData) {
    const tags = h('div', 'ob-chan-tags');
    if (d.preview) tags.append(h('span', 'ob-tag ob-tag--preview', 'Preview data'));
    tags.append(this.replay, this.who, this.slow);
    this.el = h(
      'div',
      'ob-chan ob-on',
      h('div', 'ob-chan-brand', brandMark(), h('span', 'ob-chan-name', h('b', null, 'Olympic'), 'Bench'), h('span', 'ob-chan-sub', 'MuJoCo')),
      tags,
    );
  }

  update(f: GfxFrame): void {
    const slow = f.speed < 0.999;
    toggle(this.slow, 'ob-on', slow);
    if (slow) setText(this.slow, `Slow motion ${f.speed}×`);
    toggle(this.replay, 'ob-on', f.replay);
    const i = f.replay ? f.replaySubject : -1;
    if (i !== this.whoIndex) {
      this.whoIndex = i;
      const p = this.d.people[i];
      if (p) {
        this.who.style.setProperty('--team', p.team.primary);
        this.who.replaceChildren(h('b', null, String(p.lane)), markFor(p, 'ob-mark--xs'), h('span', null, p.name));
      }
      toggle(this.who, 'ob-on', !!p);
    }
  }
}
