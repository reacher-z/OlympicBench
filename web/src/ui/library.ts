// Replay library for the pickers: the primary index (replays/index.json, or ?index=<url>
// for a local roster) plus the public index for the neutral Reference lane. Every entry
// carries its resolved URL. Loaded once and shared by the shell and the graphics.
import type { IndexEntry } from '../core/types';
import { DEFAULT_INDEX_URL, loadIndex, resolveReplayUrl } from '../replay/index';

export type LibEntry = IndexEntry & { url: string };

export interface Library {
  primaryUrl: string;
  /** entries of the primary index */
  entries: LibEntry[];
  /** neutral reference baselines (agent_id "reference"), one per event */
  references: Map<string, LibEntry>;
  /** every entry known (primary + public), keyed by URL */
  byUrl: Map<string, LibEntry>;
}

function withUrl(list: IndexEntry[], indexUrl: string): LibEntry[] {
  return list.map((e) => ({ ...e, url: resolveReplayUrl(e.path, indexUrl) }));
}

/** ?index=<url> (query string) selects another index, e.g. an optional local index the developer adds. */
export function primaryIndexUrl(search: string = typeof location !== 'undefined' ? location.search : ''): string {
  const q = new URLSearchParams(search).get('index');
  return q && /^[\w./-]+\.json$/.test(q) && !q.includes('..') ? q : DEFAULT_INDEX_URL;
}

let pending: Promise<Library> | null = null;

export function getLibrary(): Promise<Library> {
  pending ??= (async () => {
    const primaryUrl = primaryIndexUrl();
    const [primary, pub] = await Promise.all([
      loadIndex(primaryUrl),
      primaryUrl === DEFAULT_INDEX_URL ? Promise.resolve(null) : loadIndex(DEFAULT_INDEX_URL),
    ]);
    const entries = withUrl(primary, primaryUrl);
    const publicEntries = pub ? withUrl(pub, DEFAULT_INDEX_URL) : entries;
    const references = new Map<string, LibEntry>();
    for (const e of [...entries, ...publicEntries]) {
      if (e.agent_id !== 'reference') continue;
      const cur = references.get(e.event);
      if (!cur || (e.featured && !cur.featured)) references.set(e.event, e);
    }
    const byUrl = new Map<string, LibEntry>();
    for (const e of [...publicEntries, ...entries]) byUrl.set(e.url, e);
    return { primaryUrl, entries, references, byUrl };
  })();
  return pending;
}
