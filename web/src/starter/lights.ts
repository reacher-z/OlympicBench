// Broadcast lighting on the start official: a warm key from in front (where the close-up
// cameras sit) with a tight shadow map for the cloth's own contact shadows, and a cool rim
// from behind and above that separates the blazer and cap from the dark stands. Parented to
// the starter group (local x = the way he faces, y = his left), so they travel with him.
import { Group, Object3D, SpotLight } from 'three/webgpu';
import type { QualityTier } from '../core/types';

export interface LightRigOptions {
  tier: QualityTier;
  /** height of the stand's deck (m) */
  deck: number;
  /** scale on both lights (dimmer for a horn/flag official on a low deck at a pool) */
  gain?: number;
}

/** Chest height above the deck (m) the rig aims at. */
const CHEST = 1.02;

export class StarterLights {
  readonly group = new Group();
  readonly key: SpotLight;
  readonly rim: SpotLight;
  private readonly target = new Object3D();
  readonly baseKey: number;
  readonly baseRim: number;

  constructor(o: LightRigOptions) {
    this.group.name = 'starter:lights';
    const gain = o.gain ?? 1;
    const aim = o.deck + CHEST;
    this.target.position.set(0, 0, aim);
    this.group.add(this.target);
    // key: front right, ~3 m out, ~30 deg above the eye line of the close-up
    this.baseKey = 22 * gain;
    this.key = new SpotLight('#ffe2b8', this.baseKey, 9, 0.42, 0.8, 2);
    this.key.position.set(2.5, -1.5, aim + 1.75);
    this.key.target = this.target;
    const shadows = o.tier === 'ultra' || o.tier === 'high';
    this.key.castShadow = shadows;
    if (shadows) {
      const ms = o.tier === 'ultra' ? 2048 : 1024;
      this.key.shadow.mapSize.set(ms, ms);
      this.key.shadow.bias = -0.0004;
      this.key.shadow.normalBias = 0.015;
      this.key.shadow.camera.near = 1.2;
      this.key.shadow.camera.far = 7;
    }
    // rim: behind, high, on his left; cool like the far floodlight banks
    this.baseRim = 46 * gain;
    this.rim = new SpotLight('#9fb8ff', this.baseRim, 10, 0.45, 0.7, 2);
    this.rim.position.set(-2.4, 1.3, aim + 2.1);
    this.rim.target = this.target;
    this.rim.castShadow = false;
    this.group.add(this.key, this.rim);
  }

  dispose(): void {
    this.key.shadow.map?.dispose();
    this.key.dispose();
    this.rim.dispose();
    this.group.removeFromParent();
  }
}
