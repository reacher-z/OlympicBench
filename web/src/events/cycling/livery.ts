// Bike liveries for a line-up: teams whose colours collide in a wide shot get told apart.
import { Color, SRGBColorSpace } from 'three/webgpu';
import type { TeamStyle } from '../../core/types';

/** CIE76 colour difference between two sRGB hex colours. */
export function deltaE(a: string, b: string): number {
  const lab = (hex: string) => {
    const c = new Color().setStyle(hex, SRGBColorSpace); // linear rgb
    const x = (0.4124 * c.r + 0.3576 * c.g + 0.1805 * c.b) / 0.95047;
    const y = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
    const z = (0.0193 * c.r + 0.1192 * c.g + 0.9505 * c.b) / 1.08883;
    const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    return [116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))];
  };
  const p = lab(a);
  const q = lab(b);
  return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
}

/**
 * Bike liveries that stay apart in a wide shot: a team whose primary sits within dE 15 of an
 * earlier team's primary rides its secondary; a secondary that collides falls back to a dark
 * shade of the team's own primary.
 */
export function distinctLiveries(teams: TeamStyle[]): TeamStyle[] {
  const out: TeamStyle[] = [];
  const seen = new Map<string, TeamStyle>();
  for (const t of teams) {
    const prior = seen.get(t.id);
    if (prior) {
      out.push(prior);
      continue;
    }
    let style = t;
    const taken = [...seen.values()].map((s) => s.primary);
    const near = (c: string) => taken.some((p) => deltaE(c, p) < 15);
    if (near(style.primary) && !near(style.secondary)) style = { ...style, id: `${t.id}:alt`, primary: t.secondary, secondary: t.primary };
    if (near(style.secondary)) {
      const dark = '#' + new Color().setStyle(style.primary, SRGBColorSpace).multiplyScalar(0.25).getHexString(SRGBColorSpace);
      style = { ...style, id: `${style.id}:dk`, secondary: dark };
    }
    seen.set(t.id, style);
    out.push(style);
  }
  return out;
}
