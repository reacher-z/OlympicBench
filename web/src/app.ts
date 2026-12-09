// Application orchestration: hash state -> stage -> replays -> event scene + entrants ->
// director/timeline/shell, driven by one animation loop. window.__oly exposes controls
// for automated screenshots; window.__olyReady resolves after the first frames at the state.
import { Bus } from './core/bus';
import { BroadcastClock } from './core/clock';
import { eventName } from './core/events';
import { GeomFactory } from './core/geoms';
import { type HashState, formatHashState, parseHashState } from './core/hashstate';
import { type AppPlugin, discoverPlugins } from './core/plugins';
import { Timeline } from './core/timeline';
import type { EventScene, IndexEntry, QualityTier, Replay } from './core/types';
import { Director } from './director/director';
import { dressEntrant } from './entrants/dress';
import { Entrant } from './entrants/entrant';
import { rankByResult } from './entrants/rank';
import { freshFrame, gpuIdle, prewarmScene, singlePassAdditive } from './stage/prewarm';
import { getEventScene } from './events/registry';
import { installDragDrop } from './replay/dragdrop';
import { loadIndex, loadReplays, pickEntries, resolveReplayUrl } from './replay/index';
import { type RobotAssets, loadRobotAssets } from './robot/rig';
import { type Stage, createStage } from './stage/renderer';
import { tierFromURL } from './stage/tier';
import { teamForReplay } from './teams/registry';
import { Shell } from './ui/shell';

export interface ReadyInfo {
  backend: Stage['backend'];
  tier: QualityTier;
  gpu: Stage['gpu'];
  event: string;
  entrants: number;
  T: number;
  robotMeshes: number;
}

export interface ReadyControl {
  resolve(info: ReadyInfo): void;
  reject(err: unknown): void;
}

export interface OlyHandle {
  app: App;
  stage: Stage;
  clock: BroadcastClock;
  bus: Bus;
  readonly entrants: Entrant[];
  seek(T: number): void;
  play(): void;
  pause(): void;
  setRig(rig: string): void;
  /** pauses, seeks and resolves once that frame has been presented */
  renderAt(T: number): Promise<void>;
  info(): ReadyInfo;
}

declare global {
  interface Window {
    __olyReady: Promise<ReadyInfo>;
    __oly?: OlyHandle;
  }
}

const DEFAULT_LINEUP = 6;

/** Shortens same-site replay URLs to paths relative to the app directory for the hash. */
function toSitePath(url: string): string {
  const base = new URL('.', document.baseURI).href;
  return url.startsWith(base) ? url.slice(base.length) : url;
}

export class App {
  readonly factory = new GeomFactory();
  readonly plugins: AppPlugin[] = discoverPlugins();
  readonly director: Director;
  readonly shell: Shell;
  assets: RobotAssets | null = null;
  index: IndexEntry[] = [];
  scene: EventScene | null = null;
  entrants: Entrant[] = [];
  timeline: Timeline | null = null;
  eventId = 'generic';
  /** URLs of the replays on stage when they came from the network (shareable) */
  replayUrls: string[] = [];
  private frames = 0;
  private waiters: { frame: number; resolve: () => void }[] = [];
  private lastTime = Number.NaN;
  private hashTimer = 0;

  constructor(
    readonly stage: Stage,
    overlay: HTMLElement,
    readonly state: HashState,
  ) {
    this.director = new Director(stage, stage.bus);
    this.shell = new Shell(overlay, {
      togglePlay: () => this.togglePlay(),
      seek: (T) => {
        this.clock.playing = false;
        this.clock.seek(T);
        this.syncHash();
      },
      setSpeed: (s) => {
        this.clock.speed = s;
        this.syncHash();
      },
      setRig: (r) => this.setRig(r),
      selectEvent: (id) => void this.selectEvent(id),
    });
    this.shell.setHidden(!state.ui);
    installDragDrop(document.body, {
      onReplays: (rs) => void this.addDropped(rs),
      onError: (m) => this.shell.toast(m, 'error'),
      onHover: (on) => this.shell.setDropActive(on),
    });
    window.addEventListener('resize', () => stage.resize());
  }

  get clock(): BroadcastClock {
    return this.stage.clock;
  }

  get bus(): Bus {
    return this.stage.bus;
  }

  async start(): Promise<void> {
    // the robot mesh is the largest download: it loads while the plugins resolve the line-up,
    // and the line-up's replays load alongside it (loadRobotAssets never rejects)
    const assetsReady = loadRobotAssets(this.stage);
    for (const p of this.plugins) await p.setup?.(this);
    const s = this.state;
    const index = await loadIndex();
    this.index = index;
    let urls = s.r;
    let eventId = s.e;
    if (!urls.length) {
      eventId ??= index.find((e) => e.featured)?.event ?? index[0]?.event;
      if (eventId) urls = pickEntries(index, eventId, DEFAULT_LINEUP).map((e) => resolveReplayUrl(e.path));
    }
    const [assets, { replays, errors }] = await Promise.all([assetsReady, loadReplays(urls)]);
    this.assets = assets;
    errors.forEach((m) => this.shell.toast(m, 'error'));
    this.replayUrls = urls;
    await this.setReplays(replays, eventId);
    this.setRig(s.cam ?? 'orbit', false);
    this.clock.speed = s.speed ?? 1;
    this.clock.seek(s.t ?? this.clock.start);
    this.clock.playing = !s.paused && this.entrants.length > 0;
    this.stage.resize();
    this.updateAll(this.clock.T, 0);
    this.stage.renderer.setAnimationLoop((t) => this.frame(t));
  }

  /** Replaces everything on stage with these replays (one event; capped at its lane count). */
  async setReplays(replays: Replay[], eventId?: string): Promise<void> {
    this.teardown();
    const id = eventId ?? replays[0]?.header.event.id ?? 'generic';
    const same = replays.filter((r) => r.header.event.id === id);
    if (same.length < replays.length) {
      this.shell.toast(`Skipped ${replays.length - same.length} replay(s) from other events`, 'error');
    }
    const scene = await getEventScene(id);
    if (same.length > scene.maxLanes) {
      this.shell.toast(`${eventName(id)} has ${scene.maxLanes} lanes; showing the first ${scene.maxLanes}`, 'error');
    }
    const chosen = same.slice(0, scene.maxLanes);
    const n = chosen.length;
    this.scene = scene;
    this.eventId = id;
    this.entrants = chosen.map(
      (replay, lane) =>
        new Entrant({ replay, team: teamForReplay(replay), displayName: replay.header.agent.display_name, lane, bib: lane + 1 }),
    );
    this.entrants.forEach((e, i) => {
      e.setLaneTransform(scene.laneTransform(i, n));
      dressEntrant(e, { scene, assets: this.assets, factory: this.factory });
      this.stage.scene.add(e.root);
    });
    await scene.build(this.stage, this.entrants);
    for (const p of this.plugins) await p.onScene?.(this, scene, this.entrants);
    if (n) {
      const start = Math.min(...this.entrants.map((e) => e.span.start));
      const end = Math.max(...this.entrants.map((e) => e.span.end));
      this.clock.setSpan(Math.min(0, start), end);
    } else {
      this.clock.setSpan(0, 0);
    }
    this.timeline = new Timeline(this.bus, this.entrants);
    this.director.setEntrants(this.entrants, scene);
    this.shell.setEvent(id, chosen[0]?.header.event.name ?? (id === 'generic' ? 'OlympicBench' : eventName(id)));
    this.shell.setEntrants(rankByResult(this.entrants)); // results order, not lane order
    this.bus.emit('entrants', { list: this.entrants });
    this.updateAll(this.clock.T, 0);
    // compile every pipeline of the new scene now, not on the director's first cut to it;
    // the last render in the same task replaces the warm-up image before it is presented.
    // Each render gets its own node frame, or the scene pass only draws in the first one.
    try {
      const render = () => {
        freshFrame(this.stage.renderer);
        this.stage.render();
      };
      singlePassAdditive(this.stage.scene);
      const warm = () => prewarmScene(this.stage.scene, render);
      warm();
      // faded props and replay ghosts are material swaps: compile them with the scene too
      this.director.prewarmSwaps(warm);
      render();
    } catch (err) {
      console.warn('[oly] pipeline prewarm failed; compiling on first use', err);
    }
    // the GPU process now compiles every pipeline the prewarm handed it and presents nothing
    // until it is done; callers start the clock after this, so the race is not run off screen
    const t0 = performance.now();
    const note = setTimeout(() => this.shell.toast('Preparing the venue'), 1500);
    const idle = await gpuIdle(this.stage.renderer);
    clearTimeout(note);
    console.info(`[oly] GPU ready ${Math.round(performance.now() - t0)} ms after the prewarm${idle ? '' : ' (not confirmed)'}`);
  }

  private teardown(): void {
    for (const p of this.plugins) p.teardownScene?.(this);
    for (const e of this.entrants) e.dispose();
    this.entrants = [];
    this.scene?.dispose();
    this.scene = null;
    this.timeline = null;
  }

  async selectEvent(id: string): Promise<void> {
    const entries = pickEntries(this.index, id, DEFAULT_LINEUP);
    if (!entries.length) {
      this.shell.toast(`No replays recorded for ${eventName(id)} yet`, 'error');
      this.shell.setEvent(this.eventId, eventName(this.eventId));
      return;
    }
    const urls = entries.map((e) => resolveReplayUrl(e.path));
    const { replays, errors } = await loadReplays(urls);
    errors.forEach((m) => this.shell.toast(m, 'error'));
    this.replayUrls = urls;
    await this.setReplays(replays, id);
    this.clock.seek(this.clock.start);
    this.clock.playing = true;
    this.syncHash();
  }

  private async addDropped(replays: Replay[]): Promise<void> {
    const id = replays[0].header.event.id;
    const keep = id === this.eventId ? this.entrants.map((e) => e.replay) : [];
    if (!keep.length) this.replayUrls = [];
    await this.setReplays([...keep, ...replays], id);
    this.clock.seek(this.clock.start);
    this.clock.playing = true;
    this.shell.toast(`Loaded ${replays.length} replay(s)`);
    this.syncHash();
  }

  setRig(rig: string, sync = true): void {
    this.director.setRig(rig);
    this.shell.setRig(this.director.rig);
    if (sync) this.syncHash();
  }

  togglePlay(): void {
    if (!this.clock.playing && this.clock.T >= this.clock.duration) this.clock.seek(this.clock.start);
    this.clock.playing = !this.clock.playing && this.entrants.length > 0;
    this.syncHash();
  }

  private syncHash(): void {
    clearTimeout(this.hashTimer);
    this.hashTimer = window.setTimeout(() => {
      const hash = formatHashState({
        e: this.eventId,
        r: this.replayUrls.map(toSitePath),
        t: this.clock.playing ? undefined : this.clock.T,
        cam: this.director.requested,
        tier: this.state.tier,
        paused: !this.clock.playing,
        speed: this.clock.speed,
        webgl: this.state.webgl,
        ui: this.state.ui,
      });
      history.replaceState(null, '', hash);
    }, 150);
  }

  updateAll(T: number, dt: number): void {
    for (const e of this.entrants) e.update(T);
    this.scene?.update(T, dt);
    this.timeline?.update(T);
    this.director.update(T, dt);
    for (const p of this.plugins) p.update?.(T, dt);
    this.shell.update(this.clock);
  }

  private frame(time: number): void {
    const dt = Number.isNaN(this.lastTime) ? 0 : Math.min(0.1, Math.max(0, (time - this.lastTime) / 1000));
    this.lastTime = time;
    const T = this.clock.tick(dt);
    this.updateAll(T, dt * this.clock.speed);
    this.stage.render();
    this.frames++;
    if (this.waiters.length) {
      const due = this.waiters.filter((w) => w.frame <= this.frames);
      this.waiters = this.waiters.filter((w) => w.frame > this.frames);
      due.forEach((w) => w.resolve());
    }
  }

  /** Resolves after `n` more frames have been rendered. */
  nextFrames(n = 2): Promise<void> {
    return new Promise((resolve) => this.waiters.push({ frame: this.frames + n, resolve }));
  }

  info(): ReadyInfo {
    return {
      backend: this.stage.backend,
      tier: this.stage.tier,
      gpu: this.stage.gpu,
      event: this.eventId,
      entrants: this.entrants.length,
      T: this.clock.T,
      robotMeshes: this.assets?.meshes.size ?? 0,
    };
  }

  handle(): OlyHandle {
    // eslint-disable-next-line @typescript-eslint/no-this-alias
    const app = this;
    return {
      app,
      stage: this.stage,
      clock: this.clock,
      bus: this.bus,
      get entrants() {
        return app.entrants;
      },
      seek: (T) => this.clock.seek(T),
      play: () => {
        this.clock.playing = this.entrants.length > 0;
      },
      pause: () => {
        this.clock.playing = false;
      },
      setRig: (r) => this.setRig(r),
      renderAt: async (T) => {
        this.clock.playing = false;
        this.clock.seek(T);
        await this.nextFrames(2);
      },
      info: () => this.info(),
    };
  }
}

export async function boot(ready: ReadyControl): Promise<void> {
  const state = parseHashState(location.hash);
  const container = document.getElementById('stage');
  const overlay = document.getElementById('overlay');
  if (!container || !overlay) throw new Error('index.html is missing #stage or #overlay');
  const clock = new BroadcastClock();
  const bus = new Bus();
  const stage = await createStage({ container, clock, bus, forceWebGL: state.webgl, tier: state.tier ?? tierFromURL() });
  bus.emit('tier', { tier: stage.tier });
  console.info(`[oly] backend=${stage.backend} tier=${stage.tier} gpu=${JSON.stringify(stage.gpu)}`);
  const app = new App(stage, overlay, state);
  window.__oly = app.handle();
  await app.start();
  await app.nextFrames(2);
  ready.resolve(app.info());
}
