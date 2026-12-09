import { describe, expect, it } from 'vitest';
import { type Callout, activeCallout } from '../../broadcast/model';

const c = (index: number, T: number): Callout => ({ T, dur: 3.2, kind: 'mark', index, place: 1, leads: true });

describe('throws lower third follows the camera athlete', () => {
  const list = [c(0, 1.2), c(4, 2.9), c(1, 3.1)];
  it('shows the latest callout without a subject', () => {
    expect(activeCallout(list, 3.2)?.index).toBe(1);
  });
  it('holds the subject callout while others land', () => {
    expect(activeCallout(list, 3.2, 4)?.index).toBe(4);
    expect(activeCallout(list, 2.0, 4)).toBeNull();
  });
});
