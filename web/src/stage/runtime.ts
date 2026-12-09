// Stage runtime: owns the atmosphere (scene fog node), the post pipeline, the venue for the
// current scene, its lights and environment map. Driven by the stage AppPlugin.
import type { Object3D } from 'three/webgpu';
import type { EventScene } from '../core/types';
import type { Entrant } from '../entrants/entrant';
import { postState, setDof, setExposureBias, setFocus, setLetterbox } from '../postfx';
import { PostPipeline } from '../postfx/pipeline';
import { fieldBoundsFor } from './bounds';
import { ResolutionGovernor, governorEnabled } from './governor';
import { Atmosphere } from './kit/atmosphere';
import { SceneEnvironment } from './kit/envmap';
import { kitFlags } from './kit/materials';
import { applyNearFade } from './kit/nearfade';
import { type LookdevState, parseLookdev, resolveCamera } from './lookdev';
import type { Stage } from './renderer';
import { teamPalette } from './venue/common';
import { buildVenue, venueKindFor } from './venue/index';
import { ACTOR_SHADOW_LAYER, type Venue } from './venue/types';

export class StageRuntime {
  readonly atmosphere = new Atmosphere();
  readonly post: PostPipeline;
  readonly env: SceneEnvironment;
  venue: Venue | null = null;
  private readonly lookdev: LookdevState;
  private lastReal = performance.now();
  private readonly governor: ResolutionGovernor | null;

  constructor(readonly stage: Stage) {
    this.lookdev = parseLookdev();
    this.post = new PostPipeline(stage.renderer, stage.scene, stage.camera, stage.tier, stage.backend);
    kitFlags.mrt = this.post.settings.mrt;
    this.env = new SceneEnvironment(stage.renderer);
    stage.scene.fogNode = this.atmosphere.fogNode;
    stage.scene.fog = null;
    stage.setRenderFn(() => this.post.render());
    const maxRatio = Math.min(globalThis.devicePixelRatio || 1, this.post.settings.maxPixelRatio);
    this.governor = governorEnabled() ? new ResolutionGovernor({ max: maxRatio, min: Math.min(maxRatio, 0.65) }) : null;
    globalThis.addEventListener?.('resize', () => this.governor?.reset());
    if (this.lookdev.letterbox) setLetterbox(true);
    if (this.lookdev.exposure !== null) setExposureBias(this.lookdev.exposure);
  }

  async buildVenue(scene: EventScene, entrants: Entrant[]): Promise<void> {
    this.disposeVenue();
    this.governor?.reset();
    const stage = this.stage;
    const bounds = fieldBoundsFor(scene, entrants);
    const kind = venueKindFor(scene, this.lookdev.env);
    const physics = (entrants[0]?.replay.header.physics ?? {}) as Record<string, unknown>;
    // header floor planes are replaced by the venue's own ground
    this.hideHeaderPlanes();
    for (const e of entrants) {
      e.root.traverse((o) => {
        if (o.castShadow) o.layers.enable(ACTOR_SHADOW_LAYER);
      });
    }
    const venue = buildVenue(kind, {
      stage,
      tier: stage.tier,
      eventId: scene.id,
      bounds,
      entrants,
      physics,
      palette: teamPalette(entrants),
      atmosphere: this.atmosphere,
    });
    this.venue = venue;
    stage.scene.add(venue.group);
    // lights
    const L = venue.lights;
    stage.keyDir.copy(L.keyDir).normalize();
    stage.sun.color.copy(L.keyColor);
    stage.sun.intensity = L.keyIntensity;
    stage.hemi.color.copy(L.hemiSky);
    stage.hemi.groundColor.copy(L.hemiGround);
    stage.hemi.intensity = L.hemiIntensity;
    stage.scene.background = L.background.clone();
    stage.scene.environmentIntensity = L.envIntensity;
    // atmosphere + post look
    this.atmosphere.set(venue.haze);
    this.atmosphere.setGlowSources(venue.glow);
    const hide = this.lookdev.hide;
    if (hide.has('glow')) this.atmosphere.set({ glow: 0 });
    if (hide.has('haze')) this.atmosphere.set({ density: 0 });
    venue.group.traverse((o) => {
      if (hide.has('beams') && o.name === 'beams') o.visible = false;
      if (hide.has('motes') && o.name === 'motes') o.visible = false;
      if (hide.has('crowd') && o.name === 'crowd') o.visible = false;
    });
    this.post.setLook(venue.look);
    this.post.sunDir = venue.sunDir ?? null;
    if (hide.has('bloom')) this.post.setLook({ bloomStrength: 0, flare: 0, streaks: 0, godrays: 0 });
    // structure dissolves in front of the lens instead of filling the frame
    applyNearFade(venue.group);
    // environment map captured from the venue (robots hidden)
    const hidden: Object3D[] = entrants.map((e) => e.root);
    const size = stage.tier === 'ultra' ? 512 : 256;
    this.env.capture(stage.scene, venue.envProbe, hidden, size);
    console.info(`[stage] venue=${kind} crowd=${venue.crowdCount} bounds=${JSON.stringify(bounds)}`);
  }

  private hideHeaderPlanes(): void {
    this.stage.scene.traverse((o) => {
      const g = o.userData?.geom as { type?: string } | undefined;
      if (g?.type === 'plane' && !o.userData.stageHidden) {
        o.visible = false;
        o.userData.stageHidden = true;
      }
    });
  }

  disposeVenue(): void {
    if (!this.venue) return;
    this.venue.dispose();
    this.venue = null;
  }

  /** after the director: venue animation, look-dev camera override, post state */
  update(T: number, _dt: number): void {
    const now = performance.now();
    const frameMs = now - this.lastReal;
    const realDt = Math.min(0.1, Math.max(0, frameMs / 1000));
    this.lastReal = now;
    const ratio = this.governor?.sample(frameMs, now) ?? null;
    if (ratio !== null) {
      this.stage.renderer.setPixelRatio(ratio);
      console.info(`[oly] pixel ratio ${ratio}`);
    }
    const cam = this.stage.camera;
    const preset = this.venue ? resolveCamera(this.lookdev.cam, this.venue.cameras) : null;
    if (preset) {
      cam.position.copy(preset.pos);
      cam.up.set(0, 0, 1);
      cam.lookAt(preset.target);
      if (Math.abs(cam.fov - preset.fov) > 1e-3) {
        cam.fov = preset.fov;
        cam.updateProjectionMatrix();
      }
      if (this.lookdev.dof !== null && !postState.dof) {
        const dist = this.lookdev.dof > 1 ? this.lookdev.dof : (preset.focus ?? preset.pos.distanceTo(preset.target));
        setFocus(dist);
        setDof(true, { aperture: 1.2, range: Math.max(1, dist * 0.25) });
      }
    } else if (this.lookdev.dof !== null && !postState.dof) {
      setFocus(this.lookdev.dof > 1 ? this.lookdev.dof : 10);
      setDof(true);
    }
    cam.updateMatrixWorld();
    this.venue?.update(T, realDt, cam);
    this.post.update(realDt);
  }

  render(): void {
    this.post.render();
  }

  dispose(): void {
    this.disposeVenue();
    this.env.dispose();
    this.post.dispose();
    this.stage.setRenderFn(null);
  }
}

