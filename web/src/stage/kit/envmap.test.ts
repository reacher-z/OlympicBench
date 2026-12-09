import { describe, expect, it } from 'vitest';
import { reflector } from 'three/tsl';
import { areReflectorsPaused, pauseReflectors } from './envmap';

describe('pauseReflectors', () => {
  it('makes every planar reflector skip its render until resumed', () => {
    const above = reflector({ resolutionScale: 0.5, bounces: false });
    const below = reflector({ resolutionScale: 0.4, bounces: true });
    expect(areReflectorsPaused()).toBe(false);
    const resume = pauseReflectors();
    expect(areReflectorsPaused()).toBe(true);
    // a paused reflector returns before it touches the frame (an empty frame would throw)
    expect(above.reflector.updateBefore({} as never)).toBe(false);
    expect(below.reflector.updateBefore({} as never)).toBe(false);
    // reflectors created while paused are paused too
    expect(reflector().reflector.updateBefore({} as never)).toBe(false);
    resume();
    expect(areReflectorsPaused()).toBe(false);
  });

  it('nests: an inner resume keeps an outer pause', () => {
    const outer = pauseReflectors();
    const inner = pauseReflectors();
    inner();
    expect(areReflectorsPaused()).toBe(true);
    outer();
    expect(areReflectorsPaused()).toBe(false);
  });
});
