import { describe, expect, it, vi } from 'vitest';
import { canRender, eventFromHash } from './fallback';

const glWith = (lose = vi.fn()) =>
  ({ getExtension: (name: string) => (name === 'WEBGL_lose_context' ? { loseContext: lose } : null) }) as unknown as WebGL2RenderingContext;

describe('canRender', () => {
  it('accepts WebGL 2 without asking for a WebGPU adapter, and releases the probe context', async () => {
    const lose = vi.fn();
    const requestAdapter = vi.fn(async () => ({}));
    expect(await canRender({ webgl2: () => glWith(lose), gpu: { requestAdapter } })).toBe(true);
    expect(lose).toHaveBeenCalledOnce();
    expect(requestAdapter).not.toHaveBeenCalled();
  });

  it('accepts a WebGPU adapter when WebGL 2 is missing', async () => {
    expect(await canRender({ webgl2: () => null, gpu: { requestAdapter: async () => ({}) } })).toBe(true);
  });

  it('rejects a browser with neither', async () => {
    expect(await canRender({ webgl2: () => null, gpu: undefined })).toBe(false);
    expect(await canRender({ webgl2: () => null, gpu: { requestAdapter: async () => null } })).toBe(false);
  });

  it('treats throwing probes as unavailable', async () => {
    const boom = () => {
      throw new Error('blocked');
    };
    expect(await canRender({ webgl2: boom, gpu: { requestAdapter: async () => boom() } })).toBe(false);
  });
});

describe('eventFromHash', () => {
  it('reads the event id from the hash state', () => {
    expect(eventFromHash('#e=long_jump&r=replays/long_jump/x.olyr')).toBe('long_jump');
    expect(eventFromHash('e=sprint_100m')).toBe('sprint_100m');
  });

  it('ignores missing or unsafe ids', () => {
    expect(eventFromHash('')).toBeNull();
    expect(eventFromHash('#r=a.olyr')).toBeNull();
    expect(eventFromHash('#e=../../etc')).toBeNull();
    expect(eventFromHash('#e=%3Cimg%3E')).toBeNull();
  });
});
