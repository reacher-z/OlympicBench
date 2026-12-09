// Hall haze for the natatorium: exponential height fog (Z-up) integrated analytically along
// the view ray, denser near the deck and thinning toward the roof, so the stands recede
// into a cool haze instead of reading as a black void.
import type { Node } from 'three/webgpu';
import { Fn, abs, cameraPosition, exp, float, length, mix, output, positionWorld, select, uniform, vec3, vec4 } from 'three/tsl';

export interface HallFogOptions {
  /** extinction at the reference height (1/m) */
  density: number;
  /** reference height (world z) */
  baseZ: number;
  /** e-folding height (m) */
  falloff: number;
  color: [number, number, number];
}

export function hallFogNode(opts: HallFogOptions): { node: Node<'vec4'>; color: ReturnType<typeof uniform>; density: ReturnType<typeof uniform> } {
  const color = uniform(vec3(...opts.color));
  const density = uniform(opts.density);
  const b = 1 / opts.falloff;
  const node = Fn(() => {
    const d = length(positionWorld.sub(cameraPosition));
    const f = positionWorld.z.sub(cameraPosition.z).mul(b);
    // (1 - e^-f) / f, with its limit 1 - f/2 near f = 0
    const term = select(abs(f).lessThan(1e-3), float(1).sub(f.mul(0.5)), float(1).sub(exp(f.negate())).div(f));
    const amount = density.mul(exp(cameraPosition.z.sub(opts.baseZ).mul(-b))).mul(d).mul(term);
    const k = float(1).sub(exp(amount.negate())).clamp(0, 1);
    return vec4(mix(output.rgb, color, k), output.a);
  })() as unknown as Node<'vec4'>;
  return { node, color, density };
}
