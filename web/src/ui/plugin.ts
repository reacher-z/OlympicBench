// Attaches the page shell services to the app (see core/plugins.ts): the replay library,
// the landing line-up (the sprint final autoplays behind the front page), share/screenshot/
// clip and sound.
import type { AppPlugin } from '../core/plugins';
import { installAudioTracking, isSilent, onAudioChange, setMuted } from './audio';
import { type CaptureContext, ClipRecorder, FrameTap, screenshot } from './capture';
import { ShellController, toSitePath } from './controller';
import { Landing } from './landing';
import { getLibrary } from './library';

/** The event the landing page opens on when the URL names none. */
export const LANDING_EVENT = 'sprint_100m';

/** Broadcast span the front page loops behind its text: the leader at full speed on the rail. */
const LOOP: [number, number] = [3.2, 9.6];

let landing: Landing | null = null;
let loopEnd = LOOP[1];

const plugin: AppPlugin = {
  name: 'ui',
  order: 5,
  async setup(app) {
    installAudioTracking();
    if (typeof ResizeObserver !== 'undefined') {
      let lastW = app.stage.container.clientWidth;
      let lastH = app.stage.container.clientHeight;
      new ResizeObserver(() => {
        const w = app.stage.container.clientWidth;
        const h = app.stage.container.clientHeight;
        if (w > 0 && h > 0 && (w !== lastW || h !== lastH)) {
          lastW = w;
          lastH = h;
          app.stage.resize();
        }
      }).observe(app.stage.container);
    }
    const lib = await getLibrary();
    const controller = new ShellController(app, lib, (m, k) => app.shell.toast(m, k));
    const s = app.state;
    if (!s.r.length) {
      const has = (id: string) => lib.entries.some((e) => e.event === id);
      const event = s.e && has(s.e) ? s.e : has(LANDING_EVENT) ? LANDING_EVENT : lib.entries[0]?.event;
      if (event) {
        s.e = event;
        s.r = (await controller.defaultLineup(event)).map((e) => toSitePath(e.url));
      }
    }
    // a bare URL opens on the front page, the sprint final running behind it
    const bare = !location.hash || location.hash === '#';
    if (bare && s.ui) {
      const root = document.getElementById('app');
      const parent = document.getElementById('overlay') ?? document.body;
      // the tab reads as the site while the front page is up, as the event once it closes
      let eventTitle = '';
      const close = () => {
        landing?.close();
        landing = null;
        root?.classList.remove('is-landing');
        if (eventTitle) document.title = eventTitle;
      };
      root?.classList.add('is-landing');
      landing = new Landing(parent, lib.entries, {
        watch: () => {
          close();
          app.setRig(s.cam ?? 'auto', false);
          app.clock.seek(app.clock.start);
          app.clock.playing = app.entrants.length > 0;
          controller.writeHash();
        },
        pick: (id) => {
          close();
          app.setRig(s.cam ?? 'auto', false);
          void controller.selectEvent(id);
        },
      });
      const boot = document.getElementById('boot');
      boot?.classList.add('is-done');
      setTimeout(() => boot?.remove(), 600);
      void window.__olyReady?.then(() => {
        if (!landing) return;
        eventTitle = document.title;
        document.title = 'Watch · OlympicBench';
        loopEnd = Math.min(LOOP[1], app.clock.start + app.clock.duration - 0.5);
        // behind the page: the rail camera running with the leader
        app.setRig('rail', false);
        app.clock.seek(LOOP[0]);
        app.clock.playing = app.entrants.length > 0;
        landing.ready();
      });
    }
    const tap = new FrameTap(app.stage);
    const ctx: CaptureContext = {
      stage: app.stage,
      tap,
      overlay: () => document.querySelector<HTMLElement>('.ob-gfx'),
      eventId: () => app.eventId,
    };
    app.shell.attach({
      controller,
      screenshot: () => screenshot(ctx),
      record: new ClipRecorder(ctx),
      sound: { silent: isSilent, setMuted, onChange: (fn) => void onAudioChange(fn) },
    });
  },
  update(T) {
    if (!landing) return;
    const clock = window.__oly?.clock;
    if (clock?.playing && T > loopEnd) clock.seek(LOOP[0]);
  },
};

export default plugin;
