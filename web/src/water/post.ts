// Minimal post chain for water scenes when the app has no stage post pipeline (no `stage`
// plugin): scene pass -> clamped bloom -> ACES tone map -> soft vignette. With the stage
// plugin present its own pipeline renders instead and this is never installed.
import { RenderPipeline, type WebGPURenderer, type Camera, type Scene } from 'three/webgpu';
import { Fn, float, length, mix, pass, renderOutput, smoothstep, uv, vec3, vec4 } from 'three/tsl';
import { bloom } from 'three/examples/jsm/tsl/display/BloomNode.js';
import type { QualityTier } from '../core/types';

export interface FallbackPost {
  render(): void;
  dispose(): void;
}

export function createFallbackPost(renderer: WebGPURenderer, scene: Scene, camera: Camera, tier: QualityTier): FallbackPost {
  const pipeline = new RenderPipeline(renderer);
  pipeline.outputColorTransform = false;
  const scenePass = pass(scene, camera);
  const hdr = scenePass.getTextureNode('output');
  let lit = hdr as unknown as ReturnType<typeof vec4>;
  if (tier !== 'low') {
    // firefly clamp so a bank of lamps facing the lens blooms instead of whiting out the frame
    const bloomIn = vec4(hdr.rgb.min(vec3(6)), 1);
    const b = bloom(bloomIn, tier === 'medium' ? 0.32 : 0.42, 0.45, 1.05);
    lit = vec4(hdr.rgb.add((b as unknown as ReturnType<typeof vec4>).rgb), 1);
  }
  const ldr = renderOutput(lit);
  pipeline.outputNode = Fn(() => {
    const p = uv();
    const d = length(p.sub(0.5).mul(vec3(1.25, 1, 0).xy));
    const vig = mix(float(1), smoothstep(0.95, 0.3, d), 0.38);
    return vec4(ldr.rgb.mul(vig), 1);
  })();
  return {
    render() {
      pipeline.render();
    },
    dispose() {
      pipeline.dispose();
    },
  };
}
