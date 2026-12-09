// replays/index.json (written by scripts/record_replays.py) and replay URL resolution.
import type { IndexEntry, Replay } from '../core/types';
import { loadReplay } from './decode';

export const DEFAULT_INDEX_URL = 'replays/index.json';

/** The app directory URL (document URL without file name, query or hash). */
function baseHref(): string {
  return typeof document !== 'undefined' ? new URL('.', document.baseURI).href : 'http://localhost/';
}

const indexCache = new Map<string, Promise<IndexEntry[]>>();

/** Entries of a replay index; each URL is fetched once per page (the app and the library share it). */
export function loadIndex(url = DEFAULT_INDEX_URL): Promise<IndexEntry[]> {
  const href = new URL(url, baseHref()).href;
  let pending = indexCache.get(href);
  if (!pending) {
    pending = fetchIndex(href);
    indexCache.set(href, pending);
  }
  return pending.then((list) => list.slice());
}

async function fetchIndex(href: string): Promise<IndexEntry[]> {
  let res: Response;
  try {
    res = await fetch(href);
  } catch {
    return [];
  }
  if (!res.ok) return [];
  try {
    const data = (await res.json()) as { entries?: IndexEntry[] } | IndexEntry[];
    const entries = Array.isArray(data) ? data : (data.entries ?? []);
    return entries.filter((e) => e && typeof e.path === 'string' && typeof e.event === 'string');
  } catch {
    return [];
  }
}

/**
 * Resolves an index entry path: absolute URLs and site-rooted paths stay as they are,
 * "replays/..." is relative to the site base, anything else is relative to index.json.
 */
export function resolveReplayUrl(path: string, indexUrl = DEFAULT_INDEX_URL, base = baseHref()): string {
  if (/^[a-z]+:\/\//i.test(path) || path.startsWith('/')) return new URL(path, base).href;
  if (path.startsWith('replays/')) return new URL(path, base).href;
  return new URL(path, new URL(indexUrl, base)).href;
}

/** Default line-up for an event: featured entries first, one per agent, up to `max`. */
export function pickEntries(entries: IndexEntry[], event: string, max: number): IndexEntry[] {
  const forEvent = entries.filter((e) => e.event === event);
  // Real recordings replace preview stand-ins entirely, so a default line-up never mixes them.
  const real = forEvent.filter((e) => !e.preview);
  const pool = (real.length ? real : forEvent).sort(
    (a, b) => Number(!!b.featured) - Number(!!a.featured) || Number(b.valid) - Number(a.valid),
  );
  const seen = new Set<string>();
  const out: IndexEntry[] = [];
  for (const e of pool) {
    if (seen.has(e.agent_id)) continue;
    seen.add(e.agent_id);
    out.push(e);
    if (out.length >= max) break;
  }
  return out;
}

export async function loadReplays(urls: string[]): Promise<{ replays: Replay[]; errors: string[] }> {
  const results = await Promise.allSettled(urls.map((u) => loadReplay(new URL(u, baseHref()).href)));
  const replays: Replay[] = [];
  const errors: string[] = [];
  results.forEach((r, i) => {
    if (r.status === 'fulfilled') replays.push(r.value);
    else errors.push(`${urls[i]}: ${(r.reason as Error).message}`);
  });
  return { replays, errors };
}
