// Front page: shown over the live sprint final when the URL carries no view state. It is a
// page of olympicbench.com (site header, type, ring colours, light and dark theme): what the
// replays are, a Watch button and a card per event (thumbnail, category, bench record). The
// broadcast's own cards fill the in-replay event picker (eventCard, used by panels.ts).
import './landing.css';
import { h } from '../broadcast/dom';
import { benchRecord, formatValue } from '../broadcast/model';
import { pictogram } from '../broadcast/pictograms';
import { EVENTS } from '../core/events';
import type { IndexEntry } from '../core/types';
import { icon } from './icons';
import { siteHeader, syncThemeControls } from './sitechrome';

export interface EventCardInfo {
  id: string;
  name: string;
  models: number;
  available: boolean;
  /** "10.02 s" */
  best: string | null;
  /** display name of the bench record holder */
  holder: string | null;
}

/** Card data for every event, from the replay index. */
export function eventCards(entries: readonly IndexEntry[]): EventCardInfo[] {
  return EVENTS.map((e) => {
    const list = entries.filter((x) => x.event === e.id);
    const unit = list[0]?.unit ?? 'm';
    const rec = benchRecord(list, e.id, unit !== 's');
    const v = rec ? formatValue(rec.value, unit) : null;
    // agent models, as counted on the front page (the reference baseline races too)
    const models = new Set(list.filter((x) => !x.preview && x.source !== 'baseline').map((x) => x.agent_id)).size;
    return { id: e.id, name: e.name, models, available: list.length > 0, best: v ? `${v.num} ${v.unit}` : null, holder: rec?.holder ?? null };
  });
}

/** Line under an event card's name: who has replays for it. */
function cardSub(ev: EventCardInfo): string {
  if (!ev.available) return 'No replays yet';
  return ev.models ? `${ev.models} agent model${ev.models === 1 ? '' : 's'} + reference` : 'Reference';
}

/** Thumbnail of an event, rendered from this app (public/thumbs/<id>.jpg). */
export function thumbUrl(id: string): string {
  return `thumbs/${id}.jpg`;
}

/**
 * Event card. `defer`: the thumbnail URL waits in data-src until the caller's
 * IntersectionObserver scrolls the card near the viewport (see Landing).
 */
export function eventCard(ev: EventCardInfo, opts: { current?: boolean; defer?: boolean; onPick: (id: string) => void }): HTMLButtonElement {
  const img = h('img', 'ev-card-img');
  img.alt = '';
  img.decoding = 'async';
  if (opts.defer) img.dataset.src = thumbUrl(ev.id);
  else img.src = thumbUrl(ev.id);
  img.addEventListener('error', () => img.remove(), { once: true });
  const media = h('span', 'ev-card-media', img, h('span', 'ev-card-picto', pictogram(ev.id)));
  const best = ev.best
    ? h('span', 'ev-card-best', h('small', null, 'Bench record'), h('b', null, ev.best), h('span', null, ev.holder ?? ''))
    : h('span', 'ev-card-best ev-card-best--none', h('small', null, 'Bench record'), h('b', null, 'No mark yet'));
  const card = h(
    'button',
    `ev-card${opts.current ? ' is-current' : ''}${ev.available ? '' : ' is-empty'}`,
    media,
    h('span', 'ev-card-body', h('span', 'ev-card-name', ev.name), best, h('span', 'ev-card-sub', cardSub(ev))),
  );
  card.type = 'button';
  card.disabled = !ev.available;
  card.dataset.event = ev.id;
  card.setAttribute('aria-label', `${ev.name}${ev.best ? `, bench record ${ev.best} by ${ev.holder}` : ''}`);
  card.addEventListener('click', () => opts.onPick(ev.id));
  return card;
}

/** Event families, as the site's /events/ page groups them; the mark takes the ring colour. */
const GROUPS: Record<string, { label: string; mark: string }> = {
  track: { label: 'Track', mark: 'track' },
  jumps: { label: 'Jumps', mark: 'jumps' },
  throws: { label: 'Throws', mark: 'throws' },
  aquatics: { label: 'Aquatics', mark: 'swim' },
  cycling: { label: 'Cycling', mark: 'swim' },
  multisport: { label: 'Multisport', mark: 'swim' },
  winter: { label: 'Winter', mark: 'winter' },
  precision: { label: 'Precision', mark: 'precision' },
};
const EVENT_GROUP: Record<string, string> = {
  sprint_100m: 'track', hurdles_110m: 'track', race_walk: 'track',
  long_jump: 'jumps', high_jump: 'jumps', pole_vault: 'jumps',
  javelin_throw: 'throws', discus_throw: 'throws', hammer_throw: 'throws', shot_put: 'throws',
  swimming: 'aquatics', cycling: 'cycling', triathlon: 'multisport',
  alpine_skiing: 'winter', ski_jumping: 'winter', freestyle_skiing: 'winter', curling: 'winter',
  golf_drive: 'precision', shooting_pistol: 'precision',
};

export function eventGroup(id: string): { label: string; mark: string } {
  return GROUPS[EVENT_GROUP[id] ?? 'track'];
}

/** Front-page card in the site's event-card style; `defer` as in eventCard. */
function siteCard(ev: EventCardInfo, opts: { defer: boolean; onPick: (id: string) => void }): HTMLButtonElement {
  const img = h('img', 'ld-card__img');
  img.alt = '';
  img.decoding = 'async';
  if (opts.defer) img.dataset.src = thumbUrl(ev.id);
  else img.src = thumbUrl(ev.id);
  img.addEventListener('error', () => img.remove(), { once: true });
  const g = eventGroup(ev.id);
  const rec = ev.best
    ? h('span', 'ld-card__rec', h('small', null, 'Bench record'), h('b', null, ev.best), h('span', null, ev.holder ?? ''))
    : h('span', 'ld-card__rec ld-card__rec--none', h('small', null, 'Bench record'), h('b', null, 'No mark yet'));
  const card = h(
    'button',
    `ld-card${ev.available ? '' : ' is-empty'}`,
    h('span', 'ld-card__media', img, h('span', 'ld-card__play', icon('play', 'ld-card__play-ico'))),
    h(
      'span',
      'ld-card__body',
      h('span', 'ld-card__meta', h('i', `ld-cat ld-cat--${g.mark}`), g.label),
      h('span', 'ld-card__name', ev.name),
      rec,
      h('span', 'ld-card__sub', cardSub(ev)),
    ),
  );
  card.type = 'button';
  card.disabled = !ev.available;
  card.dataset.event = ev.id;
  card.setAttribute('aria-label', `${ev.name}${ev.best ? `, bench record ${ev.best} by ${ev.holder}` : ''}`);
  card.addEventListener('click', () => opts.onPick(ev.id));
  return card;
}

export interface LandingActions {
  /** close the page and watch the event already on stage from the top */
  watch(): void;
  /** close the page and load this event */
  pick(id: string): void;
}

export class Landing {
  readonly el: HTMLDivElement;
  private readonly status = h('span', 'ld-live', h('i', 'ld-live__dot'), 'Loading the stadium');
  private readonly watchBtn: HTMLButtonElement;
  private thumbs: IntersectionObserver | null = null;
  private readonly onScheme = () => syncThemeControls(false);
  private readonly scheme = matchMedia('(prefers-color-scheme: dark)');

  constructor(
    parent: HTMLElement,
    entries: readonly IndexEntry[],
    actions: LandingActions,
  ) {
    const cards = eventCards(entries);
    const agents = new Set(entries.filter((e) => !e.preview && e.source !== 'baseline').map((e) => e.agent_id)).size;
    const runs = entries.filter((e) => !e.preview).length;
    const lead = cards.find((c) => c.id === 'sprint_100m');

    this.watchBtn = h('button', 'ld-btn ld-btn--primary', icon('play', 'ld-ico'), h('span', null, `Watch the ${lead?.name ?? '100m Sprint'} final`));
    this.watchBtn.type = 'button';
    this.watchBtn.addEventListener('click', () => actions.watch());
    const all = h('button', 'ld-btn', icon('grid', 'ld-ico'), h('span', null, `All ${EVENTS.length} events`));
    all.type = 'button';

    const grid = h('div', 'ld-grid');
    for (const c of cards) grid.append(siteCard(c, { defer: true, onPick: (id) => actions.pick(id) }));
    const events = h(
      'section',
      'ld-events',
      h('div', 'ld-events__head', h('h2', null, 'Events'), h('span', null, 'Pick a final')),
      grid,
    );
    events.setAttribute('aria-label', 'Events');
    all.addEventListener('click', () => {
      events.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
      grid.querySelector<HTMLElement>('.ld-card:not(:disabled)')?.focus({ preventScroll: true });
    });

    const stat = (n: number, label: string) => h('div', 'ld-stat', h('b', null, String(n)), h('span', null, label));
    this.el = h(
      'div',
      'ld',
      h('div', 'ld-scrim'),
      document.querySelector('#app > .st-head') ? null : siteHeader('/watch/'),
      h(
        'div',
        'ld-inner',
        h(
          'section',
          'ld-hero',
          h('p', 'ld-eyebrow', this.status, h('span', null, 'Replays'), h('span', null, 'Unitree G1'), h('span', null, 'MuJoCo physics')),
          h('h1', 'ld-title', 'The robot Olympics, ', h('em', null, 'replayed')),
          h(
            'p',
            'ld-lede',
            `Coding agents write a controller for the same Unitree G1 humanoid in every event. Every attempt runs in MuJoCo, and every frame here is that recorded physics, called like a night final.`,
          ),
          h('div', 'ld-cta', this.watchBtn, all),
          h(
            'div',
            'ld-stats',
            agents ? stat(agents, agents === 1 ? 'agent model' : 'agent models') : null,
            stat(runs, 'recorded attempts'),
            stat(EVENTS.length, 'events'),
          ),
        ),
        events,
      ),
    );
    this.el.setAttribute('role', 'dialog');
    this.el.setAttribute('aria-label', 'OlympicBench replays');
    this.el.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        actions.watch();
      }
    });
    parent.append(this.el);
    syncThemeControls(false);
    this.scheme.addEventListener('change', this.onScheme);
    // thumbnails load as their cards come within 160 px of the viewport: a phone fetches the
    // few cards it shows, not all nineteen, while the robot and replays download
    const thumbs = [...grid.querySelectorAll<HTMLImageElement>('img[data-src]')];
    const load = (img: HTMLImageElement) => {
      if (img.dataset.src) img.src = img.dataset.src;
      delete img.dataset.src;
    };
    if (typeof IntersectionObserver === 'function') {
      const io = (this.thumbs = new IntersectionObserver(
        (list) => {
          for (const en of list) {
            if (!en.isIntersecting) continue;
            load(en.target as HTMLImageElement);
            io.unobserve(en.target);
          }
        },
        { root: this.el, rootMargin: '0px 0px 160px 0px' },
      ));
      thumbs.forEach((img) => io.observe(img));
    } else thumbs.forEach(load);
    requestAnimationFrame(() => {
      this.el.classList.add('is-in');
    });
  }

  /** The broadcast behind the page is up and running. */
  ready(): void {
    this.status.replaceChildren(h('i', 'ld-live__dot ld-live__dot--on'), 'Live replay');
    this.el.classList.add('is-ready');
  }

  close(): void {
    this.thumbs?.disconnect();
    this.scheme.removeEventListener('change', this.onScheme);
    this.el.classList.remove('is-in');
    this.el.classList.add('is-out');
    syncThemeControls();
    setTimeout(() => this.el.remove(), 520);
  }
}
