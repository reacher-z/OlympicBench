import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three/webgpu';
import { parseLookdev, resolveCamera } from './lookdev';

describe('look-dev hash keys', () => {
  it('parses camera, venue, letterbox, dof, exposure and debug toggles', () => {
    const s = parseLookdev('#e=sprint_100m&ld=establish&env=outdoor&lb=1&dof=12&exp=0.8&hide=beams,glow');
    expect(s.cam).toBe('establish');
    expect(s.env).toBe('outdoor');
    expect(s.letterbox).toBe(true);
    expect(s.dof).toBe(12);
    expect(s.exposure).toBe(0.8);
    expect([...s.hide]).toEqual(['beams', 'glow']);
  });

  it('defaults to nothing', () => {
    const s = parseLookdev('#e=sprint_100m');
    expect(s.cam).toBeNull();
    expect(s.letterbox).toBe(false);
    expect(s.dof).toBeNull();
    expect(s.hide.size).toBe(0);
  });

  it('resolves presets and raw camera lists', () => {
    const presets = { a: { pos: new Vector3(1, 2, 3), target: new Vector3(), fov: 40 } };
    expect(resolveCamera('a', presets)).toBe(presets.a);
    const raw = resolveCamera('1,2,3,4,5,6,30', presets)!;
    expect(raw.pos.toArray()).toEqual([1, 2, 3]);
    expect(raw.target.toArray()).toEqual([4, 5, 6]);
    expect(raw.fov).toBe(30);
    expect(resolveCamera('nope', presets)).toBeNull();
    expect(resolveCamera(null, presets)).toBeNull();
  });
});
