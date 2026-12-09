// Broadcast post chain of the preview venue: bloom, screen-space lens flares from the
// floodlight banks (anamorphic streak, halo and ghosts, occlusion-tested against the depth
// buffer), a teal-shadow / warm-highlight grade, vignette and fine film grain. Tone mapping
// is AgX (set on the renderer while the venue is up).
import { type PerspectiveCamera, RenderPipeline, type Scene, Vector3, Vector4, type WebGPURenderer } from 'three/webgpu';
import {
  Fn,
  abs,
  exp,
  float,
  hash,
  length,
  luminance,
  mix,
  pass,
  perspectiveDepthToViewZ,
  screenCoordinate,
  screenSize,
  screenUV,
  smoothstep,
  uniform,
  uniformArray,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { bloom } from 'three/examples/jsm/tsl/display/BloomNode.js';
import type { Node } from 'three/webgpu';
import type { QualityTier } from '../../../../core/types';
import type { VenueUniforms } from './common';

export const MAX_FLARES = 4;
type V4 = Node<'vec4'>;

export class BroadcastPost {
  readonly pipeline: RenderPipeline;
  private readonly flareData = uniformArray(Array.from({ length: MAX_FLARES }, () => new Vector4(0, 0, 0, 0)), 'vec4');
  private readonly flarePos: Vector3[] = [];
  private readonly tmp = new Vector3();
  private readonly camRef: PerspectiveCamera;

  constructor(renderer: WebGPURenderer, scene: Scene, camera: PerspectiveCamera, tier: QualityTier, u: VenueUniforms) {
    this.camRef = camera;
    const pipeline = new RenderPipeline(renderer);
    const scenePass = pass(scene, camera);
    const color = scenePass.getTextureNode('output');
    const depthTex = scenePass.getTextureNode('depth');
    const near = uniform(camera.near);
    const far = uniform(camera.far);
    const aspect = screenSize.x.div(screenSize.y);
    const flares = this.flareData;

    const out = Fn(() => {
      let c = color.rgb as Node<'vec3'>;
      // bloom from a clamped copy: a sub-pixel glint (a floodlight mirrored in a puddle) blooms
      // like any bright lamp instead of flooding a quarter of the frame
      const bloomIn = vec4(color.rgb.min(vec3(4.0, 4.0, 4.0)), 1.0);
      if (tier !== 'low') c = c.add(bloom(bloomIn, tier === 'medium' ? 0.26 : 0.3, 0.38, 0.92).rgb);
      // lens flares (each entry: screen uv, view distance, intensity)
      const fl = vec3(0).toVar();
      for (let i = 0; i < MAX_FLARES; i++) {
        const f = flares.element(i) as unknown as V4;
        const lp = f.xy;
        // occlusion: 5 depth taps round the lamp; visible where the scene is not nearer
        let vis = float(0) as Node<'float'>;
        const px = vec2(3, 3).div(screenSize);
        for (const o of [
          [0, 0],
          [1, 0],
          [-1, 0],
          [0, 1],
          [0, -1],
        ]) {
          const z = perspectiveDepthToViewZ(depthTex.sample(lp.add(px.mul(vec2(o[0], o[1])))).r, near, far).negate();
          vis = vis.add(z.greaterThan(f.z.sub(3.0)).select(float(0.2), float(0)));
        }
        const k = f.w.mul(vis);
        const d = screenUV.sub(lp).mul(vec2(aspect, 1));
        const streak = exp(abs(d.y).mul(-260)).mul(exp(abs(d.x).mul(-2.6)));
        const halo = exp(length(d).mul(-14));
        let ghosts = float(0) as Node<'float'>;
        const axis = vec2(0.5, 0.5).sub(lp);
        for (const [g, r, a] of [
          [0.55, 0.022, 0.5],
          [1.25, 0.05, 0.22],
          [1.7, 0.03, 0.35],
          [2.3, 0.08, 0.12],
        ]) {
          const gp = lp.add(axis.mul(g));
          const gd = length(screenUV.sub(gp).mul(vec2(aspect, 1)));
          ghosts = ghosts.add(smoothstep(r, r * 0.55, gd).mul(a));
        }
        fl.addAssign(vec3(0.55, 0.72, 1.0).mul(streak.mul(0.55)).add(vec3(1.0, 0.9, 0.75).mul(halo.mul(0.35))).add(vec3(0.5, 0.8, 0.65).mul(ghosts.mul(0.035))).mul(k));
      }
      c = c.add(fl);
      // grade: teal shadows, warm highlights, a touch of saturation
      const lum = luminance(c);
      const tint = mix(vec3(0.9, 1.0, 1.1), vec3(1.07, 1.0, 0.9), smoothstep(0.02, 0.55, lum));
      c = mix(vec3(lum), c, 1.08).mul(tint);
      // vignette
      const r = length(screenUV.sub(0.5).mul(vec2(1.0, 0.8))).mul(1.6);
      c = c.mul(mix(float(1.0), float(0.62), smoothstep(0.45, 1.15, r)));
      // film grain (stable per broadcast frame)
      const n = hash(screenCoordinate.x.add(screenCoordinate.y.mul(1931.0)).add(u.T.mul(60).floor().mul(7919.0))).sub(0.5);
      c = c.add(c.mul(n.mul(0.05))).max(0);
      return vec4(c, 1);
    })();
    pipeline.outputNode = out;
    this.pipeline = pipeline;
  }

  /** World positions that cast flares (floodlight banks), with their strength. */
  setFlareSources(list: { pos: Vector3; intensity: number }[]): void {
    this.flarePos.length = 0;
    list.slice(0, MAX_FLARES).forEach((s) => this.flarePos.push(s.pos.clone()));
    this.flareStrength = list.slice(0, MAX_FLARES).map((s) => s.intensity);
  }

  private flareStrength: number[] = [];

  update(): void {
    const cam = this.camRef;
    cam.updateMatrixWorld();
    const data = this.flareData.array as Vector4[];
    const fwd = new Vector3(0, 0, -1).applyQuaternion(cam.quaternion);
    for (let i = 0; i < MAX_FLARES; i++) {
      const p = this.flarePos[i];
      if (!p) {
        data[i].set(0, 0, 0, 0);
        continue;
      }
      const to = this.tmp.copy(p).sub(cam.position);
      const dist = to.length();
      const along = to.dot(fwd);
      if (along <= 0) {
        data[i].set(0, 0, 0, 0);
        continue;
      }
      const ndc = this.tmp.copy(p).project(cam);
      const sx = ndc.x * 0.5 + 0.5;
      const sy = 0.5 - ndc.y * 0.5;
      // fade as the lamp leaves the frame
      const edge = Math.max(0, 1 - Math.max(Math.abs(ndc.x), Math.abs(ndc.y)) ** 6);
      data[i].set(sx, sy, along, (this.flareStrength[i] ?? 1) * edge * Math.min(1, dist / 30));
    }
  }

  render(): void {
    this.update();
    this.pipeline.render();
  }

  dispose(): void {
    this.pipeline.dispose();
  }
}
