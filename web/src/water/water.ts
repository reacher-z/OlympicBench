// Water facade: one body of water (pool or open water) with its surface, GPU ripples,
// caustics light, splash/bubble particles, body interaction and underwater look.
//
//   const water = new Water(ctx, { level: 1.4, rect, tier: ctx.tier });
//   water.bind(entrants);          // bodies that disturb the surface
//   water.update(T, dt);           // per frame (deterministic in broadcast time T)
//   water.updateView(camera);      // after the camera is placed (underwater switch)
//
// Everything is added under `water.group` (plus the caustics light and reflector target).
import { type Color, Group, type PerspectiveCamera, type Scene, Vector3, type WebGPURenderer } from 'three/webgpu';
import { vec2 } from 'three/tsl';
import type { StageContext } from '../core/types';
import type { Entrant } from '../entrants/entrant';
import { CausticsMap, createCausticsLight } from './caustics';
import { WaterInteractor } from './interact';
import { MAX_SPRAY_HEIGHT, type ParticleBounds, SplashParticles } from './particles';
import { RippleSim } from './ripples';
import { WaterSurface } from './surface';
import { POOL_LOOK, type WaterLook, type WaterOptions, type WaterRect, waterTier } from './types';
import { UnderwaterFX } from './underwater';
import { WaterFog } from './fog';

/** Seconds of motion re-simulated after a seek so ripples and spray are already there. */
export const PREROLL_S = 1.6;

export class Water {
  readonly group = new Group();
  readonly level: number;
  readonly floorZ: number;
  readonly rect: WaterRect;
  readonly look: WaterLook;
  readonly sim: RippleSim;
  readonly surface: WaterSurface;
  readonly caustics: CausticsMap;
  readonly causticsLight;
  readonly particles: SplashParticles;
  readonly interactor: WaterInteractor;
  readonly underwater: UnderwaterFX;
  readonly fog: WaterFog;
  readonly rate: number;
  private readonly renderer: WebGPURenderer;
  private readonly scene: Scene;
  private stepIndex: number | null = null;
  private readonly sunDir = new Vector3();
  /** spray stays over the water (plus a splash margin onto the gutters) and below a ceiling */
  readonly sprayBounds: ParticleBounds;

  constructor(ctx: StageContext, opts: WaterOptions) {
    const tier = waterTier(opts.tier);
    this.level = opts.level;
    this.floorZ = opts.floorZ ?? opts.level - 2;
    this.rect = opts.rect;
    this.look = { ...POOL_LOOK, ...opts.look };
    this.renderer = ctx.renderer;
    this.scene = ctx.scene;
    this.rate = tier.simRate;
    this.group.name = 'water';
    const r = opts.rect;
    this.sprayBounds = { minX: r.minX - 0.25, minY: r.minY - 0.25, maxX: r.maxX + 0.25, maxY: r.maxY + 0.25, maxZ: opts.level + MAX_SPRAY_HEIGHT };

    this.sim = new RippleSim({ rect: opts.rect, cell: opts.cell ?? tier.cell, dampLinesY: opts.dampLinesY });
    this.caustics = new CausticsMap(tier.caustics);
    const cl = createCausticsLight(this.caustics, this.sim, { level: this.level, floorZ: this.floorZ });
    this.causticsLight = cl;
    this.group.add(cl.light, cl.light.target);

    this.surface = new WaterSurface({
      level: this.level,
      rect: opts.rect,
      look: this.look,
      sim: this.sim,
      reflection: tier.reflection,
      segmentsPerMetre: tier.segmentsPerMetre,
      windowEnv: opts.windowEnv,
    });
    this.group.add(this.surface.mesh);
    if (this.surface.reflectorNode) this.group.add(this.surface.reflectorNode.target);
    if (this.surface.reflectorBelow) this.group.add(this.surface.reflectorBelow.target);

    const k = tier.particles;
    this.particles = new SplashParticles({
      droplets: Math.round(3200 * k),
      mist: Math.round(260 * k),
      bubbles: Math.round(2200 * k),
    });
    this.group.add(this.particles.group);
    this.interactor = new WaterInteractor({ level: this.level, budget: k });

    this.underwater = new UnderwaterFX({
      level: this.level,
      floorZ: this.floorZ,
      rect: opts.rect,
      look: this.look,
      shafts: opts.tier === 'low' ? 0 : opts.tier === 'medium' ? 40 : 90,
      motes: opts.tier === 'low' ? 0 : 500,
    });
    this.group.add(this.underwater.group);
    this.fog = new WaterFog(this.look, this.surface.under);
  }

  /**
   * Wraps the scene's fog so it turns into water fog while the camera is under the surface.
   * Call once the scene's own fog (stage fog node or Fog) is in place.
   */
  attachFog(): void {
    this.fog.attach(this.scene);
  }

  /** Bodies whose probes disturb the water. */
  bind(entrants: readonly Entrant[]): void {
    this.interactor.bind(entrants);
    this.stepIndex = null;
  }

  /** Ripple-field height (m) at a world xy node, for things floating on the water. */
  heightNode(xy: ReturnType<typeof vec2>) {
    const r = this.rect;
    return this.sim.stateNode.sample(vec2(xy.x.sub(r.minX).div(r.maxX - r.minX), xy.y.sub(r.minY).div(r.maxY - r.minY))).x;
  }

  /** Advances the simulation to broadcast time T in fixed steps (seeks re-simulate). */
  update(T: number, _dt: number): void {
    const rate = this.rate;
    const target = Math.floor(T * rate + 1e-6);
    const preroll = Math.round(PREROLL_S * rate);
    if (this.stepIndex === null || target < this.stepIndex || target - this.stepIndex > preroll) {
      this.sim.reset();
      this.particles.clear();
      this.interactor.resetHistory();
      this.stepIndex = target - preroll;
      // seed the probe history at the first pre-roll step
      this.interactor.step(this.stepIndex / rate, 1 / rate, this.stepIndex, this.sim, null);
    }
    const h = 1 / rate;
    const onImpact = (x: number, y: number, size: number) =>
      this.sim.addDrop({ x, y, radius: 0.04 + size * 1.5, strength: -0.0015 - size * 0.05, foam: 0.05 });
    while (this.stepIndex < target) {
      this.stepIndex++;
      this.interactor.step(this.stepIndex / rate, h, this.stepIndex, this.sim, this.particles);
      this.particles.step(h, this.level, onImpact, this.sprayBounds);
      this.sim.step(this.renderer);
    }
    this.particles.sync();
    this.surface.time.value = T;
    this.underwater.time.value = T;
    this.caustics.update(this.renderer, T);
  }

  /** Call once the camera is placed for the frame. */
  updateView(
    camera: PerspectiveCamera,
    keyLight?: { position: Vector3; target?: { position: Vector3 } },
    tintLights: { color: Color }[] = [],
  ): void {
    camera.updateMatrixWorld();
    const under = camera.position.z < this.level - 0.005;
    this.surface.under.value = under ? 1 : 0;
    // glitter facets stretch along the view's ground direction (forward, or screen-up when
    // the camera looks straight down); refraction converts metres to screen units
    const m = camera.matrixWorld.elements;
    const ax = -m[8] + m[4];
    const ay = -m[9] + m[5];
    const al = Math.hypot(ax, ay);
    if (al > 1e-4) this.surface.viewAxis.value.set(ax / al, ay / al);
    this.surface.projScale.value = camera.projectionMatrix.elements[5];
    this.underwater.setUnder(this.scene, under, tintLights);
    if (keyLight) {
      this.sunDir.copy(keyLight.position);
      if (keyLight.target) this.sunDir.sub(keyLight.target.position);
      if (this.sunDir.lengthSq() > 0) this.surface.sunDir.value.copy(this.sunDir.normalize());
    }
  }

  dispose(): void {
    this.fog.detach();
    this.underwater.dispose(this.scene);
    this.surface.dispose();
    this.particles.dispose();
    this.sim.dispose();
    this.caustics.dispose();
    this.causticsLight.light.removeFromParent();
    this.causticsLight.light.target.removeFromParent();
    this.group.removeFromParent();
  }
}
