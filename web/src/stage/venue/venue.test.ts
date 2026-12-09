import { describe, expect, it } from 'vitest';
import type { EventScene } from '../../core/types';
import { Oval } from '../kit/oval';
import { venueKindFor } from './index';
import { bankAngle } from './velodrome';

const scene = (id: string, environment: EventScene['environment']) => ({ id, environment }) as unknown as EventScene;

describe('venue selection', () => {
  it('uses the scene environment', () => {
    expect(venueKindFor(scene('high_jump', 'stadium'))).toBe('stadium');
    expect(venueKindFor(scene('swimming', 'aquatics'))).toBe('aquatics');
    expect(venueKindFor(scene('anything', 'velodrome'))).toBe('velodrome');
  });

  it('maps the generic fallback by event id', () => {
    expect(venueKindFor(scene('swimming', 'stadium'))).toBe('aquatics');
    expect(venueKindFor(scene('cycling', 'stadium'))).toBe('velodrome');
    expect(venueKindFor(scene('triathlon', 'stadium'))).toBe('outdoor');
  });

  it('honours a look-dev override and ignores unknown ones', () => {
    expect(venueKindFor(scene('sprint_100m', 'stadium'), 'outdoor')).toBe('outdoor');
    expect(venueKindFor(scene('sprint_100m', 'stadium'), 'moon')).toBe('stadium');
  });
});

describe('velodrome banking', () => {
  const o = new Oval(0, 0, 40, 24);
  const deg = (s: number) => (bankAngle(o, s) * 180) / Math.PI;

  it('is 13° mid-straight and 42° at the bend apex', () => {
    expect(deg(40)).toBeCloseTo(13, 3);
    expect(deg(80 + Math.PI * 24 * 0.5)).toBeCloseTo(42, 3);
    expect(deg(160 + Math.PI * 24 * 1.5)).toBeCloseTo(42, 3);
  });

  it('changes smoothly around the lap', () => {
    const P = o.perimeter(0);
    let prev = deg(0);
    for (let i = 1; i <= 1000; i++) {
      const d = deg((P * i) / 1000);
      expect(Math.abs(d - prev)).toBeLessThan(1.5);
      prev = d;
    }
  });
});
