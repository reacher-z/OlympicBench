// Connects the page shell to the running app: event switching and line-ups from the replay
// library, .olyr import, share links (hash state), tier and sound. Attached by ui/plugin.ts.
import type { App } from '../app';
import { EVENTS, eventName } from '../core/events';
import { formatHashState } from '../core/hashstate';
import type { QualityTier, Replay } from '../core/types';
import { getEventScene } from '../events/registry';
import { decodeFiles } from '../replay/dragdrop';
import { loadReplays } from '../replay/index';
import type { LibEntry, Library } from './library';
import { type AgentGroup, Roster, agentsForEvent, defaultRoster } from './roster';

export interface EventSummary {
  id: string;
  name: string;
  /** models with at least one replay */
  models: number;
  available: boolean;
}

export interface RosterState {
  event: string;
  eventName: string;
  maxLanes: number;
  groups: AgentGroup<LibEntry>[];
  /** current line-up entries known to the library */
  current: LibEntry[];
  /** entrants on stage that came from dropped files */
  imported: number;
  reference: LibEntry | null;
}

/** Shortens same-site URLs to paths relative to the app directory (as app.ts does). */
export function toSitePath(url: string): string {
  const base = new URL('.', document.baseURI).href;
  return url.startsWith(base) ? url.slice(base.length) : url;
}

export class ShellController {
  private readonly laneCache = new Map<string, number>();

  constructor(
    readonly app: App,
    readonly lib: Library,
    private readonly notify: (msg: string, kind?: 'info' | 'error') => void,
  ) {}

  get eventId(): string {
    return this.app.eventId;
  }

  events(): EventSummary[] {
    return EVENTS.map((e) => {
      const models = new Set(this.lib.entries.filter((x) => x.event === e.id).map((x) => x.agent_id)).size;
      return { id: e.id, name: e.name, models, available: models > 0 };
    });
  }

  async maxLanes(event: string): Promise<number> {
    if (this.app.scene && this.app.eventId === event) return this.app.scene.maxLanes;
    let n = this.laneCache.get(event);
    if (n === undefined) {
      try {
        const scene = await getEventScene(event);
        n = scene.maxLanes;
        scene.dispose();
      } catch {
        n = 8;
      }
      this.laneCache.set(event, n);
    }
    return n;
  }

  /** Default line-up for an event (featured seed per model, capped at the lane count). */
  async defaultLineup(event: string): Promise<LibEntry[]> {
    const roster = defaultRoster(this.lib.entries, event, await this.maxLanes(event));
    return roster.lanes() as LibEntry[];
  }

  async selectEvent(id: string): Promise<void> {
    const lineup = await this.defaultLineup(id);
    if (!lineup.length) {
      this.notify(`No replays recorded for ${eventName(id)} yet`, 'error');
      return;
    }
    await this.load(lineup.map((e) => e.url), id);
  }

  async rosterState(event = this.eventId): Promise<RosterState> {
    const maxLanes = await this.maxLanes(event);
    const groups = agentsForEvent(this.lib.entries, event);
    const current: LibEntry[] = [];
    let imported = 0;
    if (event === this.eventId) {
      const urls = new Set(this.app.replayUrls.map((u) => new URL(u, document.baseURI).href));
      for (const u of urls) {
        const e = this.lib.byUrl.get(u);
        if (e) current.push(e);
      }
      imported = Math.max(0, this.app.entrants.length - this.app.replayUrls.length);
    }
    return { event, eventName: eventName(event), maxLanes, groups, current, imported, reference: this.lib.references.get(event) ?? null };
  }

  /** Puts these library entries on stage (strongest in the centre lanes) and restarts. */
  async applyLineup(event: string, entries: LibEntry[]): Promise<void> {
    const roster = new Roster(event, await this.maxLanes(event));
    const refused = entries.filter((e) => !roster.add(e).ok).length;
    if (refused) this.notify(`${eventName(event)} has ${roster.maxLanes} lanes; ${refused} entrant(s) left out`, 'error');
    if (!roster.size) {
      this.notify('Pick at least one entrant', 'error');
      return;
    }
    await this.load((roster.lanes() as LibEntry[]).map((e) => e.url), event);
  }

  private async load(urls: string[], event: string): Promise<void> {
    const { replays, errors } = await loadReplays(urls);
    errors.forEach((m) => this.notify(m, 'error'));
    if (!replays.length) return;
    this.app.replayUrls = replays.map((r) => r.source);
    await this.app.setReplays(replays, event);
    this.restart();
  }

  async importFiles(files: File[]): Promise<void> {
    const { replays, errors } = await decodeFiles(files);
    errors.forEach((m) => this.notify(m, 'error'));
    if (!replays.length) return;
    const id = replays[0].header.event.id;
    const keep: Replay[] = id === this.eventId ? this.app.entrants.map((e) => e.replay) : [];
    if (!keep.length) this.app.replayUrls = [];
    await this.app.setReplays([...keep, ...replays], id);
    this.restart();
    this.notify(`Loaded ${replays.length} replay${replays.length === 1 ? '' : 's'}`);
  }

  private restart(): void {
    const clock = this.app.clock;
    clock.seek(clock.start);
    clock.playing = this.app.entrants.length > 0;
    this.writeHash();
  }

  /** The current view as a hash (always carries the moment T). */
  hash(withTime = false): string {
    const a = this.app;
    return formatHashState({
      e: a.eventId,
      r: a.replayUrls.map(toSitePath),
      t: withTime || !a.clock.playing ? a.clock.T : undefined,
      cam: a.director.requested,
      tier: a.state.tier,
      paused: !a.clock.playing,
      speed: a.clock.speed,
      webgl: a.state.webgl,
      ui: a.state.ui,
    });
  }

  writeHash(): void {
    history.replaceState(null, '', `${location.pathname}${location.search}${this.hash()}`);
  }

  shareUrl(): string {
    return `${location.origin}${location.pathname}${location.search}${this.hash(true)}`;
  }

  async copyShareLink(): Promise<void> {
    const url = this.shareUrl();
    history.replaceState(null, '', `${location.pathname}${location.search}${this.hash(true)}`);
    try {
      await navigator.clipboard.writeText(url);
      this.notify('Link copied — it opens this race at this moment');
    } catch {
      window.prompt('Copy this link', url);
    }
  }

  get tier(): QualityTier {
    return this.app.stage.tier;
  }

  /** Tier changes rebuild the renderer, so the page reloads at the same moment. */
  setTier(tier: QualityTier | 'auto'): void {
    const a = this.app;
    a.state.tier = tier === 'auto' ? undefined : tier;
    history.replaceState(null, '', `${location.pathname}${location.search}${this.hash(true)}`);
    location.reload();
  }
}
