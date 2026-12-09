import { type BufferAttribute, Vector3 } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import { loadReplay } from '../../../test/helpers/replays';
import { THROWS } from './config';
import { analyzeFlight } from './flight';
import { Trail } from './trail';

async function discusFlight() {
  return analyzeFlight(await loadReplay('discus_throw/reference_oracle__s101.olyr'), THROWS.discus_throw.implement);
}

/** Largest vertex alpha of the drawn ribbon. */
function peakAlpha(t: Trail): number {
  const col = t.mesh.geometry.getAttribute('color') as BufferAttribute;
  const n = t.mesh.geometry.drawRange.count;
  if (!t.mesh.visible || n <= 0) return 0;
  let m = 0;
  for (let i = 0; i < col.count; i++) m = Math.max(m, col.getW(i));
  return m;
}

describe('Trail cool-down after first contact', () => {
  it('runs at full strength in flight and cools faster on the close rigs', async () => {
    const f = await discusFlight();
    const style = { color: '#44cc88', width: 0.06, tau: 0.4, persist: 0.2, preTail: 0 };
    const cam = new Vector3(-6, -4, 1.5);
    const wide = new Trail(f, style, 0);
    const close = new Trail(f, style, 0);
    close.persistK = 0.3;
    close.coolTau = 0.2;
    const mid = (f.release!.t + f.trailEnd) / 2;
    wide.update(mid, cam);
    close.update(mid, cam);
    expect(peakAlpha(wide)).toBeGreaterThan(0.9);
    expect(peakAlpha(close)).toBeGreaterThan(0.9);
    const after = f.trailEnd + 0.5;
    wide.update(after, cam);
    close.update(after, cam);
    const a = peakAlpha(wide);
    const b = peakAlpha(close);
    expect(b).toBeLessThan(a * 0.5);
    // the faint comparison line stays on the overviews
    expect(a).toBeGreaterThan(0.2);
  });
});
