import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { MODELS, BASELINES, liveryFor } from '../teams/registry';
import { type LiveryEntry, drawBib, drawHipNumber, isDemo } from './livery';

/** Minimal 2D context that records the text it is asked to draw. */
function recorder(): { ctx: CanvasRenderingContext2D; texts: string[] } {
  const texts: string[] = [];
  let font = '10px sans-serif';
  const grad = { addColorStop() {} };
  const target: Record<string, unknown> = {
    fillText: (t: string) => texts.push(t),
    measureText: (t: string) => {
      const px = Number(/(\d+(?:\.\d+)?)px/.exec(font)?.[1] ?? 10);
      return { width: t.length * px * 0.55, actualBoundingBoxAscent: px * 0.72 };
    },
    createLinearGradient: () => grad,
    createRadialGradient: () => grad,
  };
  const ctx = new Proxy(target, {
    get: (t, k: string) => (k in t ? t[k] : k === 'font' ? font : () => undefined),
    set: (t, k: string, v) => {
      if (k === 'font') font = v;
      else t[k] = v;
      return true;
    },
  }) as unknown as CanvasRenderingContext2D;
  return { ctx, texts };
}

const g = globalThis as Record<string, unknown>;
let hadPath2D = false;
beforeAll(() => {
  hadPath2D = 'Path2D' in g;
  if (!hadPath2D) g.Path2D = class {};
});
afterAll(() => {
  if (!hadPath2D) delete g.Path2D;
});

const entry = (team: LiveryEntry['team']): LiveryEntry => ({ team, bib: 4 });

describe('livery artwork', () => {
  it('stamps brand liveries on preview data with PREVIEW on the bib and DEMO on the hip number', () => {
    const demo = liveryFor(MODELS['gpt-6.1-sol_reasoning_high'], { preview: true });
    expect(isDemo(demo)).toBe(true);
    const bib = recorder();
    drawBib(bib.ctx, 512, 408, entry(demo));
    expect(bib.texts).toContain('PREVIEW');
    expect(bib.texts).toContain('PREVIEW DATA');
    expect(bib.texts).not.toContain('OLYMPICBENCH');
    const hip = recorder();
    drawHipNumber(hip.ctx, 512, 320, entry(demo));
    expect(hip.texts).toContain('DEMO');
  });

  it('keeps a real submission bib clean and marks neutral preview baselines in the footer only', () => {
    const real = liveryFor(MODELS['gemini-4-carbon_reasoning_high']);
    expect(isDemo(real)).toBe(false);
    const a = recorder();
    drawBib(a.ctx, 512, 408, entry(real));
    expect(a.texts).toContain('OLYMPICBENCH');
    expect(a.texts).not.toContain('PREVIEW');

    const base = liveryFor(BASELINES.reference, { preview: true });
    expect(isDemo(base)).toBe(false);
    const b = recorder();
    drawBib(b.ctx, 512, 408, entry(base));
    expect(b.texts).toContain('PREVIEW DATA');
    expect(b.texts).not.toContain('PREVIEW');
  });
});
