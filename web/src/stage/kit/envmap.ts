// Environment / IBL generated from the venue itself: a PMREM cube captured at the field so
// metal robots and wet surfaces reflect the actual floodlights, stands and screens.
import { reflector } from 'three/tsl';
import { singlePassAdditive } from '../prewarm';
import { type Object3D, PMREMGenerator, type RenderTarget, type Scene, type Vector3, type WebGPURenderer } from 'three/webgpu';

export class SceneEnvironment {
  private pmrem: PMREMGenerator;
  private target: RenderTarget | null = null;

  constructor(renderer: WebGPURenderer) {
    this.pmrem = new PMREMGenerator(renderer);
  }

  /** Captures `scene` from `probe` with `hide` objects hidden; installs it as scene.environment. */
  capture(scene: Scene, probe: Vector3, hide: Object3D[], size = 256): void {
    const vis = hide.map((o) => o.visible);
    hide.forEach((o) => (o.visible = false));
    const prevEnv = scene.environment;
    scene.environment = null;
    singlePassAdditive(scene);
    const resumeReflectors = pauseReflectors();
    try {
      const rt = this.pmrem.fromScene(scene, 0.015, 0.3, 2400, { size, position: probe });
      this.target?.dispose();
      this.target = rt;
      scene.environment = rt.texture;
    } catch (err) {
      console.warn('[stage] environment capture failed', err);
      scene.environment = prevEnv;
    } finally {
      resumeReflectors();
      hide.forEach((o, i) => (o.visible = vis[i]));
    }
  }

  dispose(): void {
    this.target?.dispose();
    this.target = null;
    this.pmrem.dispose();
  }
}

let reflectorsPaused = false;
let reflectorPatched = false;

/** Whether planar reflectors are paused (see pauseReflectors). */
export function areReflectorsPaused(): boolean {
  return reflectorsPaused;
}

/**
 * Pauses every planar reflector (three's ReflectorNode) until the returned function is
 * called. During the environment capture a reflective floor or water surface would otherwise
 * render the whole scene once more from its mirrored camera, compiling every material again
 * for the reflection target under the capture's render state (a hundred-odd pipelines in the
 * pool hall) for a mirror image that a 256 px blurred environment cannot resolve. The capture
 * sees each reflector's current texture. Materials reach their reflectors inside Fn closures,
 * so the pause hooks the reflector class rather than walking material graphs.
 */
export function pauseReflectors(): () => void {
  if (!reflectorPatched) {
    reflectorPatched = true;
    const proto = Object.getPrototypeOf(reflector().reflector) as { updateBefore: (frame: unknown) => unknown };
    const original = proto.updateBefore;
    proto.updateBefore = function (this: unknown, frame: unknown) {
      return reflectorsPaused ? false : original.call(this, frame);
    };
  }
  const was = reflectorsPaused;
  reflectorsPaused = true;
  return () => {
    reflectorsPaused = was;
  };
}
