import { describe, expect, it } from 'vitest';
import { GRADES, createGradeLut, gradeColor } from './lut';
import { applyFxOverrides, postSettingsFor } from './tiers';
import { postState, setDof, setExposureBias, setFocus, setLetterbox } from './index';

describe('grading LUTs', () => {
  it('keeps every grade monotonic in luma and inside [0, 1]', () => {
    for (const p of Object.values(GRADES)) {
      let prev = -1;
      for (let i = 0; i <= 64; i++) {
        const v = i / 64;
        const [r, g, b] = gradeColor(p, v, v, v);
        for (const c of [r, g, b]) expect(c).toBeGreaterThanOrEqual(0);
        for (const c of [r, g, b]) expect(c).toBeLessThanOrEqual(1);
        const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        expect(y).toBeGreaterThanOrEqual(prev - 1e-6);
        prev = y;
      }
    }
  });

  it('builds a 32³ RGBA8 table', () => {
    const t = createGradeLut('night', 32);
    expect(t.image.width).toBe(32);
    expect((t.image.data as Uint8Array).length).toBe(32 * 32 * 32 * 4);
  });
});

describe('tier settings', () => {
  it('scales the stack down with the tier', () => {
    const u = postSettingsFor('ultra');
    const l = postSettingsFor('low');
    expect(u.mrt && u.traa && u.ssr > 0 && u.ao > 0).toBe(true);
    expect(l.mrt || l.traa || l.ssr > 0 || l.ao > 0 || l.motionBlur > 0).toBe(false);
    expect(postSettingsFor('medium').mrt).toBe(false);
  });

  it('applies #fx overrides', () => {
    const s = applyFxOverrides(postSettingsFor('high'), '#fx=ssr:0,traa:0,motionBlur:4,bogus:1');
    expect(s.ssr).toBe(0);
    expect(s.traa).toBe(false);
    expect(s.motionBlur).toBe(4);
    expect('bogus' in s).toBe(false);
  });
});

describe('director-facing post API', () => {
  it('records letterbox, focus, dof and exposure requests', () => {
    const v0 = postState.version;
    setLetterbox(true);
    expect(postState.letterbox).toBe(1);
    setFocus(12);
    expect(postState.focusDistance).toBe(12);
    setDof(true, { aperture: 2, range: 3 });
    expect(postState.dof).toBe(true);
    setExposureBias(1.5);
    expect(postState.exposureBias).toBe(1.5);
    expect(postState.version).toBeGreaterThan(v0);
    setLetterbox(false);
    setDof(false);
    setExposureBias(1);
  });
});
