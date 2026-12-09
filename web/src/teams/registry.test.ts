import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { Replay } from '../core/types';
import {
  BASELINES,
  DEMO_ROSTER,
  MODELS,
  PROVIDERS,
  demoTeamFor,
  modelInfo,
  parseLiveryMode,
  teamForReplay,
} from './registry';
import { LOGO_OVERRIDES, SIMPLE_ICONS, badgeKind, iconPath, logoSvg } from './logos';

/** Model ids with published results. */
const RESULT_MODELS = [
  'gpt-6.1-sol_reasoning_high',
  'gpt-6-astra_reasoning_high',
  'gemini-4-neon_reasoning_high',
  'gemini-4-carbon_reasoning_high',
];

function replay(agent: Partial<Replay['header']['agent']>): Replay {
  return {
    header: {
      agent: { id: 'reference', display_name: 'Reference', provider: 'baseline', policy_name: 'x', source: 'baseline', preview: true, ...agent },
    },
  } as unknown as Replay;
}

describe('teams registry', () => {
  it('covers every model with published results', () => {
    for (const id of RESULT_MODELS) {
      expect(MODELS[id], id).toBeDefined();
      expect(PROVIDERS[MODELS[id].provider], id).toBeDefined();
    }
    expect(Object.keys(MODELS).sort()).toEqual([...RESULT_MODELS].sort());
    expect(MODELS['gpt-6-astra_reasoning_high'].provider).toBe('openai');
    expect(MODELS['gemini-4-carbon_reasoning_high'].displayName).toBe('Gemini 4 Carbon');
  });

  it('matches src/olympics/replay/teams.py names and colours', () => {
    const py = readFileSync(resolve(import.meta.dirname, '../../../src/olympics/replay/teams.py'), 'utf8');
    const models = [...py.matchAll(/"([^"]+)": ModelTeam\("([^"]+)", "([a-z]+)", "(#[0-9a-f]{6})"\)/g)];
    expect(models.length).toBe(Object.keys(MODELS).length + Object.keys(BASELINES).length);
    for (const [, id, name, provider, accent] of models) {
      const m = MODELS[id] ?? BASELINES[id];
      expect(m, id).toBeDefined();
      expect(m.displayName).toBe(name);
      expect(m.provider).toBe(provider);
      expect(m.accent).toBe(accent);
    }
    const providers = [...py.matchAll(/"([a-z]+)": Provider\("[a-z]+", "([^"]+)", "(#[0-9a-f]{6})", "(#[0-9a-f]{6})", ("[a-z]+"|None), "([^"]+)"\)/g)];
    expect(providers.length).toBe(Object.keys(PROVIDERS).length);
    for (const [, id, name, primary, secondary, logo, wordmark] of providers) {
      const p = PROVIDERS[id as keyof typeof PROVIDERS];
      expect(p, id).toBeDefined();
      expect([p.name, p.primary, p.secondary, p.wordmark]).toEqual([name, primary, secondary, wordmark]);
      expect(p.logo).toBe(logo === 'None' ? null : logo.replace(/"/g, ''));
    }
  });

  it('brands only agent submissions; baselines wear the neutral livery', () => {
    const sub = teamForReplay(replay({ id: 'gemini-4-neon_reasoning_high', display_name: 'Gemini 4 Neon', provider: 'google', source: 'agent_submission', preview: false }));
    expect(sub.provider).toBe('google');
    expect(sub.shortName).toBe('GEMINI 4 NEON');
    expect(sub.preview).toBe(false);
    const harbor = teamForReplay(replay({ id: 'gpt-6.1-sol_reasoning_high', provider: 'openai', source: 'harbor_solution', preview: false }));
    expect(harbor.provider).toBe('baseline');
    const base = teamForReplay(replay({ id: 'naive', display_name: 'Naive' }));
    expect(base.provider).toBe('baseline');
    expect(base.shortName).toBe('NAIVE');
    expect(base.preview).toBe(true);
  });

  it('guesses providers for unknown model ids like teams.py', () => {
    expect(modelInfo('gemini-9-pro').provider).toBe('google');
    expect(modelInfo('gpt-9').provider).toBe('openai');
    expect(modelInfo('mystery-model').provider).toBe('baseline');
    expect(modelInfo('x', { provider: 'google', displayName: 'X1' })).toMatchObject({ displayName: 'X1', provider: 'google' });
    expect(modelInfo('x', { provider: 'unknown-lab' }).provider).toBe('baseline');
  });

  it('livery=demo maps baseline lanes onto brands and keeps the preview flag', () => {
    expect(parseLiveryMode('#e=sprint_100m').demo).toBe(false);
    const demo = parseLiveryMode('#e=sprint_100m&livery=demo&t=1');
    expect(demo.demo).toBe(true);
    expect(demo.roster).toEqual(DEMO_ROSTER);
    const base = replay({});
    const providers = DEMO_ROSTER.map((_, lane) => demoTeamFor(base, lane, demo).provider);
    expect(new Set(providers)).toEqual(new Set(['openai', 'google']));
    expect(new Set(DEMO_ROSTER.map((_, lane) => demoTeamFor(base, lane, demo).modelId)).size).toBe(DEMO_ROSTER.length);
    for (let lane = 0; lane < 8; lane++) expect(demoTeamFor(base, lane, demo).preview).toBe(true);
    const custom = parseLiveryMode('#livery=demo:google,gpt-6-astra_reasoning_high,baseline');
    expect(demoTeamFor(base, 0, custom).provider).toBe('google');
    expect(demoTeamFor(base, 1, custom).modelId).toBe('gpt-6-astra_reasoning_high');
    expect(demoTeamFor(base, 2, custom).provider).toBe('baseline');
    // a real submission keeps its own livery even in demo mode
    const sub = replay({ id: 'gemini-4-carbon_reasoning_high', provider: 'google', source: 'agent_submission', preview: false });
    expect(demoTeamFor(sub, 0, demo).modelId).toBe('gemini-4-carbon_reasoning_high');
    expect(demoTeamFor(sub, 0, demo).preview).toBe(false);
  });
});

describe('logos', () => {
  it('ships the simple-icons Gemini mark and a wordmark for OpenAI', () => {
    expect(Object.keys(SIMPLE_ICONS)).toEqual(['googlegemini']);
    expect(iconPath(SIMPLE_ICONS.googlegemini)).toMatch(/^[Mm]/);
    for (const p of Object.values(PROVIDERS)) if (p.logo) expect(SIMPLE_ICONS[p.logo], p.id).toBeDefined();
    if (!LOGO_OVERRIDES.openai) expect(badgeKind('openai')).toBe('wordmark');
    if (!LOGO_OVERRIDES.google) expect(logoSvg('google', '#fff')).toContain('<path fill="#fff"');
    if (!LOGO_OVERRIDES.baseline) expect(logoSvg('baseline', '#fff')).toContain('fill-rule="evenodd"');
    expect(logoSvg('openai')).toContain('OpenAI');
  });
});
