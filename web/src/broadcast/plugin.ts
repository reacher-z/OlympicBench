// Registers the broadcast graphics package with the app (see core/plugins.ts). Adds a
// pre-roll (title card + start list before the start signal) and a post-roll (results
// board) to the broadcast clock span.
import type { App } from '../app';
import type { BroadcastClock } from '../core/clock';
import type { AppPlugin } from '../core/plugins';
import { getLibrary } from '../ui/library';
import { TIMING } from './data';
import { BroadcastOverlay } from './overlay';

let app: App | null = null;
let overlay: BroadcastOverlay | null = null;

/** Every span the app sets gets at least `pre` s before T = 0 and `post` s after the last motion. */
export function installBroadcastSpan(clock: BroadcastClock, pre = TIMING.preroll, post = TIMING.postroll): void {
  const marked = clock as BroadcastClock & { __obSpan?: boolean };
  if (marked.__obSpan) return;
  marked.__obSpan = true;
  const setSpan = clock.setSpan.bind(clock);
  clock.setSpan = (start: number, duration: number) => {
    if (duration > 0) setSpan(Math.min(start, -pre), duration + post);
    else setSpan(start, duration);
  };
}

const plugin: AppPlugin = {
  name: 'broadcast',
  order: 60,
  setup(a) {
    app = a;
    const parent = document.getElementById('overlay') ?? document.body;
    overlay = new BroadcastOverlay(parent);
    overlay.setHidden(!a.state.ui);
    // low / medium tiers (and WebGL2) skip the per-frame compositor work of glass blur
    overlay.root.classList.toggle('ob-gfx--lite', a.stage.tier === 'low' || a.stage.tier === 'medium');
    installBroadcastSpan(a.clock);
    a.bus.on('replay', ({ from, to }) => overlay?.onReplay(from, to));
    a.bus.on('shot', ({ entrant }) => overlay?.onShot(entrant));
    (a as App & { broadcast?: BroadcastOverlay }).broadcast = overlay;
    // the director's in-scene mark tags keep clear of the graphics on air
    a.director.blockers = () => overlay?.screenBlockers() ?? [];
  },
  async onScene(a, _scene, entrants) {
    const lib = await getLibrary();
    overlay?.setScene(a.eventId, entrants, lib.entries, a.stage.scene);
  },
  teardownScene() {
    overlay?.clear();
  },
  update(T) {
    if (!app || !overlay) return;
    // the director holds the board while a field event's mark comparison plays
    const d = overlay.data;
    const held = d ? app.director.resultsTFor(d.entrants) : Infinity;
    if (d && Number.isFinite(held) && held > d.resultsT) d.resultsT = held;
    overlay.update(T, { speed: app.clock.speed, playing: app.clock.playing, camera: app.stage.camera, replay: app.director.inReplay, replaySubject: app.director.replaySubject, marks: app.director.comparing, subject: app.director.subject, callout: app.director.callout });
  },
};

export default plugin;
