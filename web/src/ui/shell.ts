// Page shell: the control dock over the broadcast (play/pause, scrubber with key-moment
// ticks, 1×/0.5×/0.25×/0.1×, event picker, line-up picker, camera menu, share link,
// screenshot, Record clip, sound, quality tier, fullscreen), toasts, drag-and-drop hint
// and the empty state. app.ts drives the callbacks in ShellActions; ui/plugin.ts attaches
// a ShellController for everything that needs the replay library.
import './shell.css';
import { h } from '../broadcast/dom';
import { formatTime } from '../broadcast/model';
import { pictogram } from '../broadcast/pictograms';
import type { BroadcastClock } from '../core/clock';
import { EVENTS, eventName } from '../core/events';
import type { QualityTier } from '../core/types';
import { IMPLEMENTED_RIGS } from '../director/director';
import type { Entrant } from '../entrants/entrant';
import type { ShellController } from './controller';
import { type IconName, icon } from './icons';
import { eventCards } from './landing';
import { Modal, eventPicker, rosterPanel, shortcutsPanel } from './panels';
import { mountSiteHeader, syncThemeControls } from './sitechrome';

export interface ShellActions {
  togglePlay(): void;
  seek(T: number): void;
  setSpeed(speed: number): void;
  setRig(rig: string): void;
  selectEvent(id: string): void;
}

/** Optional services wired by ui/plugin.ts once the app is running. */
export interface ShellServices {
  controller: ShellController;
  screenshot(): Promise<void>;
  record: { start(): Promise<void>; stop(): void; readonly active: boolean; readonly elapsed: number; readonly maxSeconds: number; readonly supported: boolean; onChange: (() => void) | null };
  sound: { silent(): boolean; setMuted(m: boolean): Promise<void>; onChange(fn: () => void): void };
}

export const SPEEDS = [1, 0.5, 0.25, 0.1] as const;

const RIG_LABELS: Record<string, string> = {
  auto: 'Auto director',
  wide: 'Wide',
  rail: 'Rail cam',
  low_start: 'Low start',
  overhead: 'Overhead',
  follow: 'Follow',
  orbit: 'Orbit',
  underwater: 'Underwater',
  photo_finish: 'Photo finish',
  implement: 'Implement',
  free: 'Free camera',
};

export function rigLabel(rig: string): string {
  return RIG_LABELS[rig] ?? rig.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

const TIER_OPTIONS: { id: QualityTier | 'auto'; label: string; sub: string }[] = [
  { id: 'auto', label: 'Auto', sub: 'Matched to this GPU' },
  { id: 'ultra', label: 'Ultra', sub: 'Discrete GPUs, every effect' },
  { id: 'high', label: 'High', sub: 'Integrated GPUs' },
  { id: 'medium', label: 'Medium', sub: 'WebGL2 and older GPUs' },
  { id: 'low', label: 'Low', sub: 'Phones and software rendering' },
];

const TICK_KINDS: Record<string, string> = {
  gun: 'start',
  finish: 'finish',
  foul: 'foul',
  landing_mark: 'mark',
  clearance: 'mark',
  release: 'event',
  takeoff: 'event',
  plant: 'event',
  split: 'event',
  bar_knock: 'foul',
};

interface Tick {
  T: number;
  kind: string;
  label: string;
}

function btn(cls: string, title: string, ...children: (Node | string)[]): HTMLButtonElement {
  const b = h('button', `sh-btn ${cls}`, ...children);
  b.type = 'button';
  b.title = title;
  b.setAttribute('aria-label', title.replace(/\s*\(.*\)$/, ''));
  return b;
}

function iconBtn(name: IconName, title: string, cls = ''): HTMLButtonElement {
  return btn(`sh-btn--icon ${cls}`, title, icon(name));
}

/** Scrub bar with pre-roll zone, start marker and key-moment ticks. */
class Scrubber {
  readonly el: HTMLDivElement;
  private readonly fill = h('div', 'sh-scrub-fill');
  private readonly pre = h('div', 'sh-scrub-pre');
  private readonly thumb = h('div', 'sh-scrub-thumb');
  private readonly ticks = h('div', 'sh-scrub-ticks');
  private readonly tip = h('div', 'sh-scrub-tip');
  private start = 0;
  private end = 1;
  dragging = false;

  constructor(private readonly seek: (T: number) => void) {
    const track = h('div', 'sh-scrub-track', this.pre, this.fill, this.ticks, this.thumb);
    this.el = h('div', 'sh-scrub', track, this.tip);
    this.el.tabIndex = 0;
    this.el.setAttribute('role', 'slider');
    this.el.setAttribute('aria-label', 'Broadcast time');
    const at = (e: PointerEvent) => {
      const r = track.getBoundingClientRect();
      const u = Math.min(1, Math.max(0, (e.clientX - r.left) / Math.max(1, r.width)));
      return this.start + u * (this.end - this.start);
    };
    this.el.addEventListener('pointerdown', (e) => {
      this.dragging = true;
      this.el.setPointerCapture(e.pointerId);
      this.seek(at(e));
    });
    this.el.addEventListener('pointermove', (e) => {
      const T = at(e);
      const r = track.getBoundingClientRect();
      this.tip.textContent = T < 0 ? `−${formatTime(-T)}` : formatTime(T);
      this.tip.style.left = `${Math.min(r.width, Math.max(0, e.clientX - r.left))}px`;
      if (this.dragging) this.seek(T);
    });
    const up = () => (this.dragging = false);
    this.el.addEventListener('pointerup', up);
    this.el.addEventListener('pointercancel', up);
    this.el.addEventListener('keydown', (e) => {
      const step = e.shiftKey ? 0.1 : 1;
      const cur = Number(this.el.getAttribute('aria-valuenow') ?? 0);
      if (e.key === 'ArrowRight') this.seek(cur + step);
      else if (e.key === 'ArrowLeft') this.seek(cur - step);
      else if (e.key === 'Home') this.seek(this.start);
      else if (e.key === 'End') this.seek(this.end);
      else return;
      e.preventDefault();
      e.stopPropagation();
    });
  }

  private pct(T: number): number {
    return ((T - this.start) / Math.max(1e-6, this.end - this.start)) * 100;
  }

  setRange(start: number, end: number): void {
    if (start === this.start && end === this.end) return;
    this.start = start;
    this.end = Math.max(start + 0.01, end);
    this.pre.style.width = `${Math.max(0, this.pct(0))}%`;
    this.el.setAttribute('aria-valuemin', String(start));
    this.el.setAttribute('aria-valuemax', String(end));
    this.layoutTicks();
  }

  private list: Tick[] = [];

  setTicks(list: Tick[]): void {
    this.list = list;
    this.layoutTicks();
  }

  private layoutTicks(): void {
    this.ticks.replaceChildren(
      ...this.list
        .filter((t) => t.T >= this.start && t.T <= this.end)
        .map((t) => {
          const el = h('span', `sh-tick sh-tick--${t.kind}`);
          el.style.left = `${this.pct(t.T)}%`;
          el.title = t.label;
          return el;
        }),
    );
  }

  setValue(T: number): void {
    const p = `${Math.min(100, Math.max(0, this.pct(T)))}%`;
    this.fill.style.width = p;
    this.thumb.style.left = p;
    this.el.setAttribute('aria-valuenow', T.toFixed(2));
  }
}

class Popover {
  readonly el: HTMLDivElement;
  readonly menu = h('div', 'sh-pop');
  constructor(
    readonly button: HTMLButtonElement,
    private readonly fill: (menu: HTMLDivElement, close: () => void) => void,
  ) {
    this.el = h('div', 'sh-popwrap', button, this.menu);
    button.setAttribute('aria-haspopup', 'menu');
    button.setAttribute('aria-expanded', 'false');
    button.addEventListener('click', (e) => {
      e.stopPropagation();
      this.toggle();
    });
    // arrow keys move between the items of the open menu
    this.menu.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
      const items = [...this.menu.querySelectorAll<HTMLElement>('button:not(:disabled)')];
      const i = items.indexOf(document.activeElement as HTMLElement);
      const next = items[(i + (e.key === 'ArrowDown' ? 1 : items.length - 1)) % items.length];
      next?.focus();
      e.preventDefault();
      e.stopPropagation();
    });
    document.addEventListener('pointerdown', (e) => {
      if (this.isOpen && !this.el.contains(e.target as Node)) this.close();
    });
  }
  get isOpen(): boolean {
    return this.el.classList.contains('is-open');
  }
  toggle(): void {
    if (this.isOpen) this.close();
    else {
      const keyboard = this.button.matches(':focus-visible');
      this.menu.replaceChildren();
      this.fill(this.menu, () => this.close());
      this.el.classList.add('is-open');
      this.button.setAttribute('aria-expanded', 'true');
      if (keyboard) (this.menu.querySelector<HTMLElement>('.is-on') ?? this.menu.querySelector<HTMLElement>('button'))?.focus();
    }
  }
  close(): void {
    if (!this.isOpen) return;
    this.el.classList.remove('is-open');
    this.button.setAttribute('aria-expanded', 'false');
    if (this.menu.contains(document.activeElement)) this.button.focus();
  }
}

export class Shell {
  readonly root: HTMLDivElement;
  private services: ShellServices | null = null;
  private readonly dock = h('div', 'sh-dock');
  private readonly scrub: Scrubber;
  private readonly playBtn: HTMLButtonElement;
  private readonly timeEl = h('span', 'sh-time');
  private readonly speedBtns: HTMLButtonElement[] = [];
  /** single speed button for the compact (landscape phone) dock: cycles 1× → 0.1× */
  private readonly speedCycle: HTMLButtonElement;
  private readonly eventBtn: HTMLButtonElement;
  private readonly eventPicto = h('span', 'sh-chip-picto');
  private readonly eventLabel = h('span', 'sh-chip-label');
  private readonly lineupBtn: HTMLButtonElement;
  private readonly lineupCount = h('span', 'sh-chip-count');
  private readonly camPop: Popover;
  private readonly camLabel = h('span', 'sh-btn-label');
  private readonly tierPop: Popover;
  private readonly tierLabel = h('span', 'sh-btn-label', 'Auto');
  private readonly recBtn: HTMLButtonElement;
  private readonly recLabel = h('span', 'sh-btn-label', 'Clip');
  private readonly soundBtn: HTMLButtonElement;
  private readonly toasts = h('div', 'sh-toasts');
  private readonly recTime = h('span', 'sh-rec-time', '0.0 s');
  private readonly recPill = h('button', 'sh-rec', h('span', 'sh-rec-dot'), h('b', null, 'Rec'), this.recTime);
  private readonly drop = h('div', 'sh-drop', h('div', 'sh-drop-card', icon('upload'), h('b', null, 'Drop .olyr replays'), h('span', null, 'They join the race in the next free lanes')));
  private readonly empty = h('div', 'sh-empty');
  private readonly modal = new Modal('sh-modal--main');
  private readonly actions: ShellActions;
  private eventId = '';
  private rig = 'orbit';
  private lastActivity = performance.now();
  private dockMode: 'auto' | 'show' | 'hide' = 'auto';
  private dockHover = false;
  private lastDockPx = -1;
  private lastDockH = -1;
  /** dock height from a ResizeObserver, so the per-frame update never forces a layout */
  private dockBox = -1;
  /** landscape phones: one-row dock that hides 2 s after the last touch, even while paused */
  private readonly compact = typeof matchMedia === 'function' ? matchMedia('(orientation: landscape) and (max-height: 500px)') : null;
  private playing = false;

  constructor(parent: HTMLElement, actions: ShellActions) {
    this.actions = actions;
    this.root = h('div', 'sh');
    const dockParam = new URLSearchParams(location.hash.replace(/^#/, '')).get('dock');
    if (dockParam === '0') this.dockMode = 'hide';
    else if (dockParam === '1') this.dockMode = 'show';

    this.scrub = new Scrubber((T) => actions.seek(T));
    this.playBtn = iconBtn('play', 'Play / pause (Space)', 'sh-play');
    this.playBtn.addEventListener('click', () => actions.togglePlay());
    const speeds = h('div', 'sh-seg', ...SPEEDS.map((s) => {
      const b = btn('sh-seg-btn', `Playback ${s}× (${SPEEDS.indexOf(s) + 1})`, `${s}×`);
      b.dataset.speed = String(s);
      b.addEventListener('click', () => actions.setSpeed(s));
      this.speedBtns.push(b);
      return b;
    }));

    this.speedCycle = btn('sh-speed-cycle', 'Playback speed (1–4)', '1×');
    this.speedCycle.addEventListener('click', () => {
      const cur = SPEEDS.findIndex((s) => String(s) === this.speedCycle.dataset.speed);
      actions.setSpeed(SPEEDS[(Math.max(0, cur) + 1) % SPEEDS.length]);
    });

    this.eventBtn = btn('sh-chip sh-chip--event', 'Choose event (E)', this.eventPicto, this.eventLabel, icon('chevron', 'sh-ico sh-ico--sm'));
    this.eventBtn.addEventListener('click', () => this.openEvents());
    this.lineupBtn = btn('sh-chip', 'Line-up (L)', icon('users'), h('span', 'sh-chip-label', 'Line-up'), this.lineupCount);
    this.lineupBtn.addEventListener('click', () => void this.openRoster());

    this.camPop = new Popover(btn('sh-btn--menu', 'Camera (C)', icon('video'), this.camLabel, icon('chevron', 'sh-ico sh-ico--sm')), (menu, close) => {
      menu.append(h('div', 'sh-pop-title', 'Camera'));
      for (const r of IMPLEMENTED_RIGS) {
        const item = btn(`sh-pop-item${r === this.rig ? ' is-on' : ''}`, rigLabel(r), h('span', null, rigLabel(r)));
        item.addEventListener('click', () => {
          actions.setRig(r);
          close();
        });
        menu.append(item);
      }
    });
    this.tierPop = new Popover(btn('sh-btn--menu', 'Picture quality', icon('gauge'), this.tierLabel, icon('chevron', 'sh-ico sh-ico--sm')), (menu, close) => {
      menu.append(h('div', 'sh-pop-title', 'Quality'));
      const cur = this.services?.controller.app.state.tier ?? 'auto';
      for (const t of TIER_OPTIONS) {
        const item = btn(`sh-pop-item${t.id === cur ? ' is-on' : ''}`, t.label, h('span', null, t.label), h('small', null, t.sub));
        item.addEventListener('click', () => {
          close();
          this.services?.controller.setTier(t.id);
        });
        menu.append(item);
      }
    });

    const share = iconBtn('link', 'Copy share link');
    share.addEventListener('click', () => void this.services?.controller.copyShareLink());
    const shot = iconBtn('shot', 'Screenshot with graphics (S)');
    shot.addEventListener('click', () => void this.doScreenshot());
    this.recBtn = btn('sh-btn--rec', 'Record a clip, up to 20 s (R)', icon('rec', 'sh-ico sh-ico--rec'), this.recLabel);
    this.recBtn.addEventListener('click', () => void this.toggleRecord());
    this.soundBtn = iconBtn('mute', 'Sound (M)');
    this.soundBtn.addEventListener('click', () => void this.toggleSound());
    const keys = iconBtn('keys', 'Keyboard shortcuts (?)', 'sh-keys-btn');
    keys.addEventListener('click', () => shortcutsPanel(this.modal));
    const full = iconBtn('expand', 'Fullscreen (F)');
    full.addEventListener('click', () => this.toggleFullscreen());

    const left = h('div', 'sh-group sh-group--left', this.playBtn, this.timeEl, speeds, this.speedCycle);
    const mid = h('div', 'sh-group sh-group--mid', this.eventBtn, this.lineupBtn);
    const right = h('div', 'sh-group sh-group--right', this.camPop.el, share, shot, this.recBtn, this.soundBtn, this.tierPop.el, keys, full);
    this.dock.append(this.scrub.el, h('div', 'sh-bar', left, mid, right));
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(() => (this.dockBox = this.dock.offsetHeight)).observe(this.dock);
    this.dock.addEventListener('pointerenter', () => (this.dockHover = true));
    this.dock.addEventListener('pointerleave', () => (this.dockHover = false));

    const file = h('input');
    file.type = 'file';
    file.accept = '.olyr';
    file.multiple = true;
    file.hidden = true;
    file.addEventListener('change', () => {
      if (file.files?.length) void this.services?.controller.importFiles(Array.from(file.files));
      file.value = '';
    });
    const importBtn = btn('sh-btn--primary', 'Import .olyr replays', icon('upload'), h('span', null, 'Import .olyr'));
    importBtn.addEventListener('click', () => file.click());
    this.empty.append(h('b', null, 'No replays on stage'), h('span', null, 'Pick an event, or drop .olyr files anywhere on the page.'), importBtn, file);
    this.empty.hidden = true;

    this.recPill.type = 'button';
    this.recPill.title = 'Stop recording (R)';
    this.recPill.hidden = true;
    this.recPill.addEventListener('click', () => void this.toggleRecord());
    this.root.append(this.dock, this.empty, this.modal.el, this.drop, this.toasts, this.recPill);
    parent.append(this.root);
    mountSiteHeader(parent.parentElement);
    this.setEvent('generic', 'OlympicBench');

    const wake = () => {
      this.lastActivity = performance.now();
    };
    window.addEventListener('pointermove', wake, { passive: true });
    window.addEventListener('pointerdown', wake, { passive: true });
    window.addEventListener('keydown', (e) => this.onKey(e));
    document.addEventListener('fullscreenchange', () => {
      const fs = !!document.fullscreenElement;
      this.root.classList.toggle('is-fullscreen', fs);
      const appEl = this.root.parentElement?.parentElement;
      if (appEl) {
        appEl.classList.toggle('is-fullscreen', fs);
        syncThemeControls(fs || this.root.classList.contains('sh--hidden'));
        window.dispatchEvent(new Event('resize'));
      }
    });
  }

  /** Wires library-backed features (line-up, share, capture, sound, tier). */
  attach(services: ShellServices): void {
    this.services = services;
    this.root.classList.add('is-attached');
    services.record.onChange = () => this.renderRecord();
    services.sound.onChange(() => this.renderSound());
    this.tierLabel.textContent = (services.controller.app.state.tier ?? services.controller.tier).toUpperCase();
    this.recBtn.disabled = !services.record.supported;
    this.renderSound();
  }

  private onKey(e: KeyboardEvent): void {
    this.lastActivity = performance.now();
    const t = e.target as HTMLElement | null;
    if (t?.closest('input, select, textarea, [contenteditable]')) return;
    if (e.key === 'Escape') {
      this.modal.close();
      this.camPop.close();
      this.tierPop.close();
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (this.modal.open) return;
    // Space presses a button reached with the keyboard; after a mouse click it stays play/pause
    if (e.code === 'Space' && t?.closest('button, a[href], [role="button"], [role="switch"], [role="menuitem"]') && t.matches(':focus-visible')) return;
    const k = e.key.toLowerCase();
    if (e.code === 'Space') this.actions.togglePlay();
    else if (k === 'arrowright' || k === 'arrowleft') {
      const cur = Number(this.scrub.el.getAttribute('aria-valuenow') ?? 0);
      this.actions.seek(cur + (k === 'arrowright' ? 1 : -1) * (e.shiftKey ? 0.1 : 1));
    } else if (k >= '1' && k <= '4') this.actions.setSpeed(SPEEDS[Number(k) - 1]);
    else if (k === 'e') this.openEvents();
    else if (k === 'l') void this.openRoster();
    else if (k === 'c') this.cycleRig();
    else if (k === 'h') this.dockMode = this.dockMode === 'hide' ? 'auto' : 'hide';
    else if (k === 'f') this.toggleFullscreen();
    else if (k === 'm') void this.toggleSound();
    else if (k === 's') void this.doScreenshot();
    else if (k === 'r') void this.toggleRecord();
    else if (e.key === '?') shortcutsPanel(this.modal);
    else return;
    e.preventDefault();
  }

  private cycleRig(): void {
    const list = IMPLEMENTED_RIGS as readonly string[];
    const i = list.indexOf(this.rig);
    this.actions.setRig(list[(i + 1) % list.length]);
  }

  openEvents(): void {
    const c = this.services?.controller;
    const events = c ? eventCards(c.lib.entries) : EVENTS.map((e) => ({ id: e.id, name: e.name, models: 0, available: true, best: null, holder: null }));
    eventPicker(this.modal, events, this.eventId, (id) => {
      if (c) void c.selectEvent(id);
      else this.actions.selectEvent(id);
    });
  }

  private async openRoster(): Promise<void> {
    const c = this.services?.controller;
    if (!c) return;
    const state = await c.rosterState();
    rosterPanel(this.modal, state, {
      apply: (entries) => void c.applyLineup(state.event, entries),
      importFiles: (files) => void c.importFiles(files),
      notify: (m, k) => this.toast(m, k),
    });
  }

  private async doScreenshot(): Promise<void> {
    if (!this.services) return;
    try {
      await this.services.screenshot();
      this.toast('Screenshot saved');
    } catch (err) {
      this.toast(`Screenshot failed: ${(err as Error).message}`, 'error');
    }
  }

  private async toggleRecord(): Promise<void> {
    const rec = this.services?.record;
    if (!rec) return;
    if (rec.active) {
      rec.stop();
      this.toast('Clip saved');
      return;
    }
    try {
      if (!this.playing) this.actions.togglePlay();
      await rec.start();
      this.toast(`Recording — up to ${rec.maxSeconds} s`);
    } catch (err) {
      this.toast(`Recording failed: ${(err as Error).message}`, 'error');
    }
  }

  private renderRecord(): void {
    const rec = this.services?.record;
    this.recBtn.classList.toggle('is-live', !!rec?.active);
    this.recPill.hidden = !rec?.active;
    if (!rec?.active) this.recLabel.textContent = 'Clip';
  }

  private async toggleSound(): Promise<void> {
    const s = this.services?.sound;
    if (!s) return;
    await s.setMuted(!s.silent());
    this.renderSound();
  }

  private renderSound(): void {
    const silent = this.services?.sound.silent() ?? true;
    this.soundBtn.replaceChildren(icon(silent ? 'mute' : 'sound'));
    this.soundBtn.classList.toggle('is-off', silent);
    this.soundBtn.title = silent ? 'Sound off — turn on (M)' : 'Sound on — mute (M)';
  }

  private toggleFullscreen(): void {
    const el = document.documentElement;
    if (document.fullscreenElement) void document.exitFullscreen();
    else void el.requestFullscreen?.().catch(() => this.toast('Fullscreen is not available here', 'error'));
  }

  setHidden(hidden: boolean): void {
    this.root.classList.toggle('sh--hidden', hidden);
    const appEl = this.root.parentElement?.parentElement;
    if (appEl) {
      appEl.classList.toggle('is-chrome-hidden', hidden);
      syncThemeControls(hidden || !!document.fullscreenElement);
      window.dispatchEvent(new Event('resize'));
    }
  }

  setEvent(id: string, name: string): void {
    this.eventId = id;
    if (typeof document !== 'undefined') document.title = id === 'generic' ? 'Watch · OlympicBench' : `${eventName(id)} replay · OlympicBench`;
    this.eventLabel.textContent = id === 'generic' ? name : eventName(id);
    this.eventPicto.replaceChildren(pictogram(id));
  }

  setRig(rig: string): void {
    this.rig = rig;
    this.camLabel.textContent = rigLabel(rig);
  }

  setEntrants(entrants: Entrant[]): void {
    this.empty.hidden = entrants.length > 0;
    const max = this.services?.controller.app.scene?.maxLanes;
    this.lineupCount.textContent = max ? `${entrants.length}/${max}` : String(entrants.length);
    const ticks: Tick[] = [];
    if (entrants.length) ticks.push({ T: 0, kind: 'start', label: entrants.some((e) => e.replay.header.sync.t_gun !== undefined) ? 'Gun' : 'Start' });
    entrants.forEach((e) => {
      for (const m of e.replay.header.marks) {
        if (m.kind === 'gun') continue;
        const kind = TICK_KINDS[m.kind] ?? 'event';
        const what = m.kind === 'foul' ? (m.label ?? 'foul').replace(/_/g, ' ').toLowerCase() : (m.label ?? m.kind.replace(/_/g, ' '));
        ticks.push({ T: m.t - e.anchor, kind, label: `${e.info.displayName} · ${what} · ${formatTime(m.t - e.anchor)} s` });
      }
    });
    this.scrub.setTicks(ticks);
  }

  update(clock: BroadcastClock): void {
    if (this.playing !== clock.playing || !this.playBtn.firstChild) {
      this.playBtn.replaceChildren(icon(clock.playing ? 'pause' : 'play'));
      this.root.classList.toggle('is-playing', clock.playing);
    }
    this.playing = clock.playing;
    this.scrub.setRange(clock.start, clock.duration);
    if (!this.scrub.dragging) this.scrub.setValue(clock.T);
    const cur = clock.T < 0 ? `−${formatTime(-clock.T)}` : formatTime(clock.T);
    const txt = `${cur} / ${formatTime(Math.max(0, clock.duration))}`;
    if (this.timeEl.textContent !== txt) this.timeEl.textContent = txt;
    for (const b of this.speedBtns) b.classList.toggle('is-on', Number(b.dataset.speed) === clock.speed);
    if (this.speedCycle.dataset.speed !== String(clock.speed)) {
      this.speedCycle.dataset.speed = String(clock.speed);
      this.speedCycle.textContent = `${clock.speed}×`;
    }
    const rec = this.services?.record;
    if (rec?.active) {
      const t = Math.min(rec.maxSeconds, rec.elapsed);
      this.recLabel.textContent = `${t.toFixed(0)} / ${rec.maxSeconds} s`;
      this.recTime.textContent = `${t.toFixed(1)} / ${rec.maxSeconds} s`;
    }
    this.updateDock();
  }

  private updateDock(): void {
    const compact = !!this.compact?.matches;
    const quiet = performance.now() - this.lastActivity > (compact ? 2000 : 2600);
    const idle =
      this.dockMode === 'hide' ||
      (this.dockMode === 'auto' &&
        (this.playing || compact) &&
        !this.dockHover &&
        !this.modal.open &&
        !this.camPop.isOpen &&
        !this.tierPop.isOpen &&
        !this.scrub.dragging &&
        // keyboard focus in the dock keeps it on screen
        !this.dock.querySelector(':focus-visible') &&
        quiet);
    this.root.classList.toggle('is-idle', idle);
    this.root.classList.toggle('is-compact', compact);
    const hidden = this.root.classList.contains('sh--hidden');
    // --ob-dock: the dock's live height (0 while it is hidden), for graphics that slide with it.
    // --ob-dock-h: its height whenever it can appear, so boards never sit under it.
    if (this.dockBox < 0) this.dockBox = this.dock.offsetHeight;
    const full = hidden || this.dockMode === 'hide' ? 0 : this.dockBox;
    const px = idle ? 0 : full;
    if (px !== this.lastDockPx) {
      this.lastDockPx = px;
      document.documentElement.style.setProperty('--ob-dock', `${px}px`);
    }
    if (full !== this.lastDockH) {
      this.lastDockH = full;
      document.documentElement.style.setProperty('--ob-dock-h', `${full}px`);
    }
  }

  toast(message: string, kind: 'info' | 'error' = 'info', ms = 5200): void {
    const t = h('div', `sh-toast sh-toast--${kind}`, h('span', 'sh-toast-dot'), h('span', null, readable(message)));
    this.toasts.append(t);
    while (this.toasts.children.length > 4) this.toasts.firstElementChild?.remove();
    setTimeout(() => {
      t.classList.add('is-out');
      setTimeout(() => t.remove(), 400);
    }, ms);
  }

  setDropActive(on: boolean): void {
    this.drop.classList.toggle('is-on', on);
  }
}

/** Plain wording for decoder errors that quote raw bytes ("bad magic \"\u0000…\"…"). */
function readable(message: string): string {
  return message
    .replace(/: bad magic .*expected "OLYR"$/, ': not an OlympicBench replay (.olyr)')
    .replace(/\b(\d+) (replay|lane)\(s\)/g, (_, n: string, w: string) => `${n} ${w}${n === '1' ? '' : 's'}`);
}
