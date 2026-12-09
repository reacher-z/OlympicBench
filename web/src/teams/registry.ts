// Team registry: provider liveries and model id -> (display name, provider, accent).
// Mirrors src/olympics/replay/teams.py (ids, display names, primary/secondary/accent
// colours); adds the 3D livery colours the robot wears. Brand liveries apply only to
// replays recorded from that model's own submission (agent.source == "agent_submission");
// everything else wears the neutral silver/white baseline livery. The look-dev flag
// `livery=demo` (URL hash) maps baseline entrants onto brand liveries per lane, always
// flagged `preview` so the overlay keeps its PREVIEW DATA tag.
import type { Replay, TeamStyle } from '../core/types';

export type ProviderId = 'openai' | 'google' | 'baseline';

export const PROVIDER_IDS: readonly ProviderId[] = ['openai', 'google', 'baseline'];

export interface ProviderInfo {
  id: ProviderId;
  /** teams.py Provider.name */
  name: string;
  /** teams.py brand colours */
  primary: string;
  secondary: string;
  /** simple-icons slug of the mark (null: typographic wordmark badge only) */
  logo: string | null;
  /** typographic badge text */
  wordmark: string;
  /** painted shoulder/thigh panels and bib band on the robot */
  panel: string;
  /** second panel colour (two-tone gradient), defaults to `panel` */
  panel2: string;
  /** text / logo colour drawn on `panel` */
  ink: string;
  /** emissive accent strip and LEDs */
  glow: string;
}

export interface ModelInfo {
  id: string;
  /** teams.py ModelTeam.display_name */
  displayName: string;
  /** bib / visor caption */
  shortName: string;
  provider: ProviderId;
  /** teams.py ModelTeam.accent (per-model pinstripe) */
  accent: string;
}

/**
 * The TeamStyle carried by EntrantInfo.team. `id`/`name`/`primary`/`secondary` follow the
 * provider (teams.py); `logo` is an <img>-ready URL of the provider mark (filled in by
 * teams/logos.ts once logos resolve; null until then).
 */
export interface TeamLivery extends TeamStyle {
  provider: ProviderId;
  modelId: string;
  displayName: string;
  shortName: string;
  accent: string;
  panel: string;
  panel2: string;
  ink: string;
  glow: string;
  wordmark: string;
  /** look-dev livery on preview data (livery=demo): the overlay must keep PREVIEW DATA */
  preview: boolean;
}

export const PROVIDERS: Record<ProviderId, ProviderInfo> = {
  openai: {
    id: 'openai', name: 'OpenAI', primary: '#0d0d0d', secondary: '#ffffff', logo: null, wordmark: 'OpenAI',
    panel: '#eef0f2', panel2: '#d9dde2', ink: '#0d0d0d', glow: '#dfe9ff',
  },
  google: {
    id: 'google', name: 'Google Gemini', primary: '#8e75b2', secondary: '#4285f4', logo: 'googlegemini', wordmark: 'Gemini',
    panel: '#4285f4', panel2: '#9b72cb', ink: '#ffffff', glow: '#5b8cff',
  },
  baseline: {
    id: 'baseline', name: 'Baseline', primary: '#9ca3af', secondary: '#374151', logo: null, wordmark: 'REF',
    panel: '#d4d8de', panel2: '#aeb4bd', ink: '#1f2630', glow: '#e8f1ff',
  },
};

const M = (id: string, displayName: string, shortName: string, provider: ProviderId, accent: string): ModelInfo => ({
  id, displayName, shortName, provider, accent,
});

/** Display name, short name, provider and accent for each model id (teams.py MODEL_TEAMS). */
export const MODELS: Record<string, ModelInfo> = Object.fromEntries(
  [
    M('gpt-6.1-sol_reasoning_high', 'GPT 6.1 Sol', 'GPT-6.1 SOL', 'openai', '#2563eb'),
    M('gpt-6-astra_reasoning_high', 'GPT 6 Astra', 'GPT-6 ASTRA', 'openai', '#7c3aed'),
    M('gemini-4-neon_reasoning_high', 'Gemini 4 Neon', 'GEMINI 4 NEON', 'google', '#059669'),
    M('gemini-4-carbon_reasoning_high', 'Gemini 4 Carbon', 'GEMINI 4 CARBON', 'google', '#db2777'),
  ].map((m) => [m.id, m]),
);

export const BASELINES: Record<string, ModelInfo> = {
  null: M('null', 'Null', 'NULL', 'baseline', '#6b7280'),
  naive: M('naive', 'Naive', 'NAIVE', 'baseline', '#9ca3af'),
  reference: M('reference', 'Reference', 'REFERENCE', 'baseline', '#e5e7eb'),
};

const PREFIX_PROVIDERS: readonly [string, ProviderId][] = [
  ['gpt', 'openai'],
  ['gemini', 'google'],
];

function isProvider(p: string): p is ProviderId {
  return (PROVIDER_IDS as readonly string[]).includes(p);
}

/** Model (or baseline) info for an agent id; unknown ids keep their name and a guessed provider. */
export function modelInfo(agentId: string, fallback?: { displayName?: string; provider?: string }): ModelInfo {
  const known = MODELS[agentId] ?? BASELINES[agentId];
  if (known) return known;
  const guessed = PREFIX_PROVIDERS.find(([prefix]) => agentId.toLowerCase().startsWith(prefix))?.[1];
  const provider: ProviderId = fallback?.provider && isProvider(fallback.provider) ? fallback.provider : (guessed ?? 'baseline');
  const displayName = fallback?.displayName || agentId;
  return M(agentId, displayName, displayName.toUpperCase(), provider, PROVIDERS[provider].primary);
}

/** Resolved logo URLs per provider (teams/logos.ts fills these in). */
const logoUrls = new Map<ProviderId, string>();

export function setProviderLogoUrl(provider: ProviderId, url: string): void {
  logoUrls.set(provider, url);
}

export function liveryFor(model: ModelInfo, opts: { preview?: boolean } = {}): TeamLivery {
  const p = PROVIDERS[model.provider];
  return {
    id: p.id,
    name: p.name,
    primary: p.primary,
    secondary: p.secondary,
    logo: logoUrls.get(p.id) ?? null,
    provider: p.id,
    modelId: model.id,
    displayName: model.displayName,
    shortName: model.shortName,
    accent: model.accent,
    panel: p.panel,
    panel2: p.panel2,
    ink: p.ink,
    glow: p.glow,
    wordmark: p.wordmark,
    preview: opts.preview ?? false,
  };
}

export const BASELINE_TEAM: TeamLivery = liveryFor(BASELINES.reference);

export function teamForProvider(provider: string): TeamLivery {
  const id: ProviderId = isProvider(provider) ? provider : 'baseline';
  const first = Object.values(MODELS).find((m) => m.provider === id) ?? BASELINES.reference;
  return liveryFor(id === 'baseline' ? BASELINES.reference : first);
}

/** True when a replay may wear its model's brand livery. */
export function isBrandedReplay(replay: Replay): boolean {
  return replay.header.agent.source === 'agent_submission';
}

/** Livery for a replay: brand only for the model's own submission, else neutral baseline. */
export function teamForReplay(replay: Replay): TeamLivery {
  const a = replay.header.agent;
  if (isBrandedReplay(replay)) {
    return liveryFor(modelInfo(a.id, { displayName: a.display_name, provider: a.provider }));
  }
  const base = BASELINES[a.id] ?? M(a.id, a.display_name || a.id, (a.display_name || a.id).toUpperCase(), 'baseline', '#9ca3af');
  return liveryFor({ ...base, provider: 'baseline' }, { preview: a.preview === true });
}

// ---------------------------------------------------------------------------
// livery=demo (look-dev only)

/** Default demo cycle: one model per brand, then the second model of each. */
export const DEMO_ROSTER: readonly string[] = [
  'gpt-6.1-sol_reasoning_high',
  'gemini-4-neon_reasoning_high',
  'gpt-6-astra_reasoning_high',
  'gemini-4-carbon_reasoning_high',
];

export interface LiveryMode {
  demo: boolean;
  /** demo roster (model ids or provider ids), cycled over lanes */
  roster: readonly string[];
}

/**
 * Parses the `livery` hash key: `livery=demo` or `livery=demo:<id>,<id>,...` where each id is
 * a model id, a provider id (its first model) or `baseline`.
 */
export function parseLiveryMode(hash: string): LiveryMode {
  const raw = hash.replace(/^#/, '').split('&').find((p) => p === 'livery' || p.startsWith('livery='));
  if (!raw) return { demo: false, roster: DEMO_ROSTER };
  let v = raw.slice('livery='.length);
  try {
    v = decodeURIComponent(v);
  } catch {
    /* keep raw */
  }
  if (!v.startsWith('demo')) return { demo: false, roster: DEMO_ROSTER };
  const list = v.slice('demo'.length).replace(/^:/, '').split(/[,+]/).map((s) => s.trim()).filter(Boolean);
  return { demo: true, roster: list.length ? list : DEMO_ROSTER };
}

let modeCache: LiveryMode | null = null;

/** The livery mode of this page (read once from location.hash). */
export function liveryMode(): LiveryMode {
  if (!modeCache) modeCache = parseLiveryMode(typeof location !== 'undefined' ? location.hash : '');
  return modeCache;
}

/** Overrides the page livery mode (tests, UI toggles). */
export function setLiveryMode(mode: LiveryMode | null): void {
  modeCache = mode;
}

function rosterModel(id: string): ModelInfo {
  if (MODELS[id]) return MODELS[id];
  if (BASELINES[id]) return BASELINES[id];
  if (id === 'baseline') return BASELINES.reference;
  if (isProvider(id)) return Object.values(MODELS).find((m) => m.provider === id) ?? BASELINES.reference;
  return modelInfo(id);
}

/**
 * Demo livery for lane `lane` (look-dev): only replays that are not a model's own submission
 * are re-skinned; the result is always flagged preview so PREVIEW DATA stays on screen.
 */
export function demoTeamFor(replay: Replay, lane: number, mode: LiveryMode = liveryMode()): TeamLivery {
  if (!mode.demo || isBrandedReplay(replay)) return teamForReplay(replay);
  const roster = mode.roster.length ? mode.roster : DEMO_ROSTER;
  return liveryFor(rosterModel(roster[lane % roster.length]), { preview: true });
}

/** Reads the extended livery from any TeamStyle (plain TeamStyles map by provider id). */
export function asLivery(team: TeamStyle): TeamLivery {
  const t = team as Partial<TeamLivery>;
  if (t.panel && t.glow && t.provider) return team as TeamLivery;
  const base = teamForProvider(team.id);
  return { ...base, ...team, provider: base.provider };
}
