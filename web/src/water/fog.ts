// Scene fog that switches to water fog while the camera is under the surface. It wraps the
// scene's existing fog (a stage fogNode, or a classic Fog/FogExp2) instead of replacing it,
// and switches with a uniform, so going under never recompiles a shader. The water fog
// has a constant cast right at the lens plus exponential extinction with distance.
import { FogExp2, type Node, type Scene } from 'three/webgpu';
import {
  Fn,
  densityFogFactor,
  exp,
  float,
  fog,
  length,
  mix,
  output,
  positionView,
  rangeFogFactor,
  reference,
  select,
  uniform,
  vec3,
  vec4,
} from 'three/tsl';
import type { WaterLook } from './types';

type UniformFloat = Node<'float'>;

function nodeFromSceneFog(scene: Scene): Node<'vec4'> | null {
  const f = scene.fog;
  if (!f) return null;
  if (f instanceof FogExp2) return fog(reference('color', 'color', f), densityFogFactor(reference('density', 'float', f))) as unknown as Node<'vec4'>;
  const lin = f as unknown as { near: number; far: number };
  return fog(reference('color', 'color', f), rangeFogFactor(reference('near', 'float', lin), reference('far', 'float', lin))) as unknown as Node<'vec4'>;
}

export class WaterFog {
  readonly color;
  /** extinction (1/m) */
  readonly density;
  /** optical depth right at the lens */
  readonly cast = uniform(0.26);
  private saved: { node: Scene['fogNode']; fog: Scene['fog'] } | null = null;
  private scene: Scene | null = null;

  constructor(
    look: WaterLook,
    private readonly under: UniformFloat,
  ) {
    this.color = uniform(vec3(...look.fog));
    this.density = uniform(look.fogDensity * 1.1);
  }

  /** Wraps the scene's current fog. Call after the stage/scene fog is set up. */
  attach(scene: Scene): void {
    this.detach();
    this.scene = scene;
    this.saved = { node: scene.fogNode, fog: scene.fog };
    const above = scene.fogNode ?? nodeFromSceneFog(scene);
    const color = this.color;
    const density = this.density;
    const cast = this.cast;
    const under = this.under;
    scene.fogNode = Fn(() => {
      const d = length(positionView);
      const k = float(1).sub(exp(cast.add(d.mul(density)).negate()));
      const water = vec4(mix(output.rgb, color, k), output.a);
      const air = above ?? vec4(output);
      return select(under.greaterThan(0.5), water, air);
    })() as unknown as Scene['fogNode'];
  }

  detach(): void {
    if (this.scene && this.saved) {
      this.scene.fogNode = this.saved.node;
      this.scene.fog = this.saved.fog;
    }
    this.saved = null;
    this.scene = null;
  }
}
