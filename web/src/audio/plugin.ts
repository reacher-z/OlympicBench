// Broadcast sound (AppPlugin): synthesized WebAudio driven by bus events. The context is
// created on the first user gesture; the shell's sound button and `m` mute it (remembered
// per browser; a page without the shell gets its own speaker button). The engine is exposed
// as `window.__olyAudio` and via getAudio().
import { Vector3 } from 'three/webgpu';
import type { App } from '../app';
import type { AppPlugin } from '../core/plugins';
import type { EventScene } from '../core/types';
import type { Entrant } from '../entrants/entrant';
import '../starter/events';
import { getStarter } from '../starter/plugin';
import { MUTE_EVENT, notifyAudioChange, setSilentProbe } from '../ui/audio';
import { AudioEngine } from './engine';
import {
  type Reaction,
  baselineExcitement,
  excitementAt,
  findLanding,
  finishReaction,
  gunReaction,
  landingReaction,
  landingSound,
  markReaction,
  resultsReaction,
  startReaction,
  starterReaction,
} from './triggers';

const engine = new AudioEngine();

export function getAudio(): AudioEngine {
  return engine;
}

declare global {
  interface Window {
    __olyAudio?: AudioEngine;
  }
}

let app: App | null = null;
let eventId = '';
let finishedCount = 0;
let landings: number[] = [];
let prevT = Number.NaN;
let excite = { T0: -1e9, level: 0.3, hold: 0 };
let lastSent = -1;
let button: HTMLButtonElement | null = null;

function react(r: Reaction, T: number): void {
  for (const c of r.cues) engine.play(c.sound, c.delay ?? 0, { gain: c.gain, pan: c.pan });
  if (r.excitement !== undefined) excite = { T0: T, level: r.excitement, hold: r.hold ?? 0 };
}

function computeLandings(entrants: Entrant[]): number[] {
  if (!landingSound(eventId)) return [];
  const out: number[] = [];
  const v = new Vector3();
  for (const e of entrants) {
    for (const m of e.replay.header.marks) {
      if (m.kind !== 'takeoff') continue;
      const T0 = m.t - e.anchor;
      const L = findLanding((T) => e.rootPosAt(T, v).z, T0);
      if (L !== null) out.push(L);
    }
  }
  return out.sort((a, b) => a - b);
}

const SPEAKER = '<path d="M4 9v6h4l5 4V5L8 9H4z" fill="currentColor"/>';
const WAVES = '<path d="M16 8.5a5 5 0 0 1 0 7M18.5 6a8.5 8.5 0 0 1 0 12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>';
const CROSS = '<path d="M16 9.5l5 5m0-5l-5 5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>';

function paintButton(): void {
  if (!button) return;
  const off = engine.muted || !engine.unlocked;
  button.innerHTML = `<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">${SPEAKER}${off ? CROSS : WAVES}</svg>`;
  button.setAttribute('aria-pressed', String(engine.muted));
  button.title = engine.muted ? 'Sound off (M)' : engine.unlocked ? 'Sound on (M)' : 'Click to enable sound (M)';
}

function syncButtonVisibility(): void {
  if (!button) return;
  const ui = new URLSearchParams(location.hash.slice(1)).get('ui');
  button.style.display = ui === '0' ? 'none' : '';
}

function mountButton(): void {
  const overlay = document.getElementById('overlay');
  if (!overlay || button) return;
  button = document.createElement('button');
  button.type = 'button';
  button.className = 'oly-sound';
  button.setAttribute('aria-label', 'Sound');
  Object.assign(button.style, {
    position: 'absolute',
    top: '72px',
    right: '16px',
    width: '36px',
    height: '36px',
    display: 'grid',
    placeItems: 'center',
    padding: '0',
    border: '0',
    color: '#e8edf7',
    background: 'rgba(8, 12, 22, 0.72)',
    cursor: 'pointer',
    pointerEvents: 'auto',
  } satisfies Partial<CSSStyleDeclaration>);
  button.addEventListener('click', (ev) => {
    ev.stopPropagation();
    if (!engine.unlocked) {
      if (engine.muted) engine.setMuted(false);
      void engine.unlock().then(paintButton);
    } else engine.toggleMute();
    paintButton();
  });
  overlay.appendChild(button);
  syncButtonVisibility();
  paintButton();
}

function onGesture(): void {
  void engine.unlock().then(() => {
    paintButton();
    notifyAudioChange();
  });
}

function onKey(ev: KeyboardEvent): void {
  const tag = (ev.target as HTMLElement | null)?.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || ev.metaKey || ev.ctrlKey || ev.altKey) return;
  if (ev.key === 'm' || ev.key === 'M') {
    engine.toggleMute();
    paintButton();
  }
}

const plugin: AppPlugin = {
  name: 'audio',
  order: 70,

  setup(a) {
    app = a;
    window.__olyAudio = engine;
    for (const type of ['pointerdown', 'keydown', 'touchend'] as const) window.addEventListener(type, onGesture, { capture: true, passive: true });
    engine.onMute(() => {
      paintButton();
      notifyAudioChange();
    });
    if (document.querySelector('.sh')) {
      // the page shell owns the control: its sound button and `m` arrive as MUTE_EVENT
      setSilentProbe(() => engine.muted || !engine.unlocked);
      window.addEventListener(MUTE_EVENT, (e) => {
        const muted = !!(e as CustomEvent<{ muted: boolean }>).detail?.muted;
        engine.setMuted(muted);
        if (!muted) void engine.unlock().then(notifyAudioChange);
      });
    } else {
      window.addEventListener('keydown', onKey);
      window.addEventListener('hashchange', syncButtonVisibility);
      mountButton();
    }
    const bus = a.bus;
    bus.on('starter', (e) => react(starterReaction(e.cue, e.signal), e.T));
    bus.on('gun', (e) => react(gunReaction(getStarter() !== null), e.T));
    bus.on('start', (e) => react(startReaction(eventId), e.T));
    bus.on('mark', (e) => {
      if (e.mark.kind === 'finish') return;
      react(markReaction(eventId, e.mark.kind), app?.clock.T ?? 0);
    });
    bus.on('finish', (e) => {
      react(finishReaction(eventId, finishedCount), e.T);
      finishedCount++;
    });
    bus.on('results', () => react(resultsReaction(), app?.clock.T ?? 0));
  },

  onScene(_a, scene: EventScene, entrants: Entrant[]) {
    eventId = scene.id;
    finishedCount = 0;
    prevT = Number.NaN;
    excite = { T0: -1e9, level: 0.3, hold: 0 };
    try {
      landings = computeLandings(entrants);
    } catch (err) {
      console.warn('[audio] landing detection failed', err);
      landings = [];
    }
  },

  teardownScene() {
    landings = [];
    eventId = '';
  },

  update(T) {
    const playing = app?.clock.playing ?? false;
    const forward = !Number.isNaN(prevT) && T > prevT && T - prevT <= 0.5;
    if (!forward && !(T === prevT)) {
      // seek or rewind: forget finishes past the new time, reset the crowd
      if (Number.isNaN(prevT) || T < prevT) finishedCount = 0;
      excite = { T0: -1e9, level: baselineExcitement(eventId, T, finishedCount > 0), hold: 0 };
    }
    if (forward) for (const L of landings) if (prevT < L && L <= T) react(landingReaction(eventId), L);
    prevT = T;
    const base = baselineExcitement(eventId, T, finishedCount > 0);
    let x = excitementAt(T, excite.T0, excite.level, excite.hold, base);
    if (!playing) x *= 0.6;
    if (Math.abs(x - lastSent) > 0.01) {
      engine.setExcitement(x, x > lastSent ? 0.35 : 1.2);
      lastSent = x;
    }
  },
};

export default plugin;
