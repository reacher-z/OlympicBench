// Node post-processing pipeline per quality tier (three r187 RenderPipeline + TSL nodes).
//
//   scene pass (MRT: colour, view normal, metal/rough, velocity)
//     -> GTAO (multiply) -> SSR (add) -> TRAA            [ultra/high]
//     -> depth of field -> motion blur                   [ultra/high, director-driven]
//     -> + bloom + lens-flare ghosts + anamorphic streaks
//     -> ACES tone map + exposure -> 3D LUT grade
//     -> FXAA (when no TRAA) -> chromatic aberration, vignette, grain, letterbox
//
// Everything runs in TSL so the WebGL2 backend gets the same graph minus the MRT effects.
import {
  BlendMode,
  type Camera,
  type Data3DTexture,
  MaterialBlending,
  RTTNode,
  RenderPipeline,
  type Scene,
  Vector2,
  Vector3,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Fn,
  clearcoat,
  clearcoatRoughness,
  max,
  unpackRGBToNormal,
  convertToTexture,
  packNormalToRGB,
  dot,
  float,
  fract,
  int,
  length,
  metalness,
  mix,
  mrt,
  normalView,
  output,
  pass,
  renderOutput,
  roughness,
  sample,
  screenCoordinate,
  sin,
  smoothstep,
  step,
  texture3D,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  velocity,
} from 'three/tsl';
import BloomNode, { bloom } from 'three/examples/jsm/tsl/display/BloomNode.js';
import LensflareNode, { lensflare } from 'three/examples/jsm/tsl/display/LensflareNode.js';
import GaussianBlurNode, { gaussianBlur } from 'three/examples/jsm/tsl/display/GaussianBlurNode.js';
import { radialBlur } from 'three/examples/jsm/tsl/display/radialBlur.js';
import TRAANode, { traa } from 'three/examples/jsm/tsl/display/TRAANode.js';
import GTAONode, { ao } from 'three/examples/jsm/tsl/display/GTAONode.js';
import SSRNode, { ssr } from 'three/examples/jsm/tsl/display/SSRNode.js';
import DepthOfFieldNode, { dof } from 'three/examples/jsm/tsl/display/DepthOfFieldNode.js';
import { motionBlur } from 'three/examples/jsm/tsl/display/MotionBlur.js';
import { fxaa } from 'three/examples/jsm/tsl/display/FXAANode.js';
import { lut3D } from 'three/examples/jsm/tsl/display/Lut3DNode.js';
import type { QualityTier } from '../core/types';
import { postState } from './index';
import { type GradeName, createGradeLut } from './lut';
import { type PostSettings, applyFxOverrides, postSettingsFor } from './tiers';
import { keepFirstSetup } from './stableSetup';

// each effect compiles its internal passes once, not once per downstream material (stableSetup.ts)
for (const effect of [GTAONode, SSRNode, TRAANode, DepthOfFieldNode, BloomNode, LensflareNode, GaussianBlurNode, RTTNode]) keepFirstSetup(effect);

/** Venue-level look (environment builders set this). */
export interface PostLook {
  exposure: number;
  bloomStrength: number;
  bloomRadius: number;
  bloomThreshold: number;
  flare: number;
  streaks: number;
  vignette: number;
  grain: number;
  chromatic: number;
  aoStrength: number;
  ssrIntensity: number;
  grade: GradeName;
  lutIntensity: number;
  /** sun shafts strength (needs `sunDir`; 0 = off) */
  godrays: number;
}

/** HDR ceiling for the bloom/flare input */
const BLOOM_CLAMP = 5;

export const DEFAULT_LOOK: PostLook = {
  exposure: 1.0,
  bloomStrength: 0.55,
  bloomRadius: 0.55,
  bloomThreshold: 1.1,
  flare: 0.35,
  streaks: 0.35,
  vignette: 0.5,
  grain: 0.03,
  chromatic: 0.6,
  aoStrength: 0.75,
  ssrIntensity: 1.0,
  grade: 'night',
  lutIntensity: 1,
  godrays: 0,
};

type AnyNode = ReturnType<typeof vec4>;

const LETTERBOX_ASPECT = 2.39;

export class PostPipeline {
  readonly settings: PostSettings;
  readonly look: PostLook = { ...DEFAULT_LOOK };
  private readonly pipeline: RenderPipeline;
  private readonly luts = new Map<GradeName, Data3DTexture>();
  private readonly lutNode: ReturnType<typeof texture3D> | null = null;
  private readonly tmp = new Vector3();
  private readonly camDir = new Vector3();
  private readonly size = new Vector2();
  private readonly u = {
    bloomStrength: uniform(DEFAULT_LOOK.bloomStrength),
    bloomRadius: uniform(DEFAULT_LOOK.bloomRadius),
    bloomThreshold: uniform(DEFAULT_LOOK.bloomThreshold),
    flare: uniform(DEFAULT_LOOK.flare),
    streaks: uniform(DEFAULT_LOOK.streaks),
    vignette: uniform(DEFAULT_LOOK.vignette),
    grain: uniform(DEFAULT_LOOK.grain),
    chromatic: uniform(DEFAULT_LOOK.chromatic),
    aoStrength: uniform(DEFAULT_LOOK.aoStrength),
    ssrIntensity: uniform(DEFAULT_LOOK.ssrIntensity),
    lutIntensity: uniform(1),
    letterbox: uniform(0),
    aspect: uniform(16 / 9),
    focusDistance: uniform(10),
    focalLength: uniform(2.5),
    bokeh: uniform(0),
    motionScale: uniform(0),
    frame: uniform(0),
    godrays: uniform(0),
    sunUV: uniform(new Vector2(0.5, 0.5)),
    sunVis: uniform(0),
  };
  /** world direction toward the sun (venue-provided); drives the screen-space sun shafts */
  sunDir: Vector3 | null = null;
  private dofActive = 0;
  private lastTime = 0;

  constructor(
    private readonly renderer: WebGPURenderer,
    private readonly scene: Scene,
    private readonly camera: Camera,
    readonly tier: QualityTier,
    readonly backend: 'webgpu' | 'webgl2',
  ) {
    const s = applyFxOverrides(postSettingsFor(tier));
    if (backend !== 'webgpu') {
      // WebGL2 backend: no MRT-driven effects
      s.mrt = false;
      s.traa = false;
      s.ao = 0;
      s.ssr = 0;
      s.motionBlur = 0;
      s.fxaa = true;
    }
    this.settings = s;
    renderer.setPixelRatio(Math.min(globalThis.devicePixelRatio || 1, s.maxPixelRatio));
    this.pipeline = new RenderPipeline(renderer);
    this.pipeline.outputColorTransform = false;
    for (const g of ['night', 'indoor', 'dusk'] as GradeName[]) this.luts.set(g, createGradeLut(g));
    this.lutNode = texture3D(this.luts.get('night')!);
    this.pipeline.outputNode = this.build();
  }

  private build(): AnyNode {
    const s = this.settings;
    const { u, camera, scene } = this;
    const scenePass = pass(scene, camera);
    if (s.mrt) {
      // G-buffer outputs are scaled by the fragment alpha and blended like the material, so
      // additive FX (alpha 0, One/One blending) never disturb normals/material/velocity.
      // SSR reflectivity = max(metalness, clear coat) so wet dielectrics reflect too.
      const a = output.a;
      const cc = clearcoat.clamp(0, 1);
      const scenMRT = mrt({
        output,
        normal: vec4(packNormalToRGB(normalView), 1).mul(a),
        metalrough: vec4(max(metalness, cc.mul(0.75)), mix(roughness, clearcoatRoughness, cc), 0, 1).mul(a),
        velocity: vec4(velocity as unknown as ReturnType<typeof vec2>, 0, 1).mul(a),
      });
      const mb = new BlendMode(MaterialBlending);
      scenMRT.setBlendMode('normal', mb);
      scenMRT.setBlendMode('metalrough', mb);
      scenMRT.setBlendMode('velocity', mb);
      scenePass.setMRT(scenMRT);
    }
    const sceneColor = scenePass.getTextureNode('output');
    let hdr: AnyNode = sceneColor as unknown as AnyNode;

    if (s.mrt) {
      const depth = scenePass.getTextureNode('depth');
      const normalTex = scenePass.getTextureNode('normal');
      const metalRough = scenePass.getTextureNode('metalrough');
      const vel = scenePass.getTextureNode('velocity');
      const sceneNormal = sample((p) => unpackRGBToNormal(normalTex.sample(p)));
      if (s.ao > 0) {
        const aoNode = ao(depth, sceneNormal, camera);
        aoNode.resolutionScale = s.ao;
        aoNode.radius.value = 0.9;
        aoNode.distanceFallOff.value = 0.8;
        aoNode.thickness.value = 1.2;
        const aoTex = aoNode.getTextureNode();
        hdr = vec4(hdr.rgb.mul(mix(float(1), aoTex.r, u.aoStrength)), 1) as AnyNode;
      }
      if (s.ssr > 0) {
        const ssrNode = ssr(sceneColor, depth, sceneNormal, {
          metalnessNode: metalRough.r,
          roughnessNode: metalRough.g,
          camera,
        });
        ssrNode.resolutionScale = s.ssr;
        ssrNode.quality.value = s.ssrQuality;
        ssrNode.maxDistance.value = 18;
        ssrNode.thickness.value = 0.08;
        ssrNode.maxLuminance.value = 24;
        const ssrTex = ssrNode.getTextureNode();
        hdr = vec4(hdr.rgb.add(ssrTex.rgb.mul(u.ssrIntensity)), 1) as AnyNode;
      }
      if (s.traa) {
        hdr = traa(hdr, depth, vel, camera) as unknown as AnyNode;
      }
      if (s.dof) {
        const viewZ = scenePass.getViewZNode();
        hdr = dof(hdr, viewZ, u.focusDistance, u.focalLength, u.bokeh) as unknown as AnyNode;
      }
      if (s.motionBlur > 0) {
        const tex = convertToTexture(hdr);
        hdr = motionBlur(tex, vel.mul(u.motionScale), int(s.motionBlur)) as unknown as AnyNode;
      }
    } else if (s.dof) {
      const viewZ = scenePass.getViewZNode();
      hdr = dof(hdr, viewZ, u.focusDistance, u.focalLength, u.bokeh) as unknown as AnyNode;
    }

    let lit: AnyNode = hdr;
    if (s.bloom) {
      // firefly clamp: a bank of floodlights facing the lens must bloom, not white out the frame
      const bloomIn = vec4(hdr.rgb.min(vec3(BLOOM_CLAMP)), 1);
      const bloomPass = bloom(bloomIn, u.bloomStrength, u.bloomRadius, u.bloomThreshold);
      const bloomTex = (bloomPass as unknown as { getTextureNode(): ReturnType<typeof bloomPass.getTexture> }).getTextureNode();
      lit = vec4(lit.rgb.add(bloomTex.rgb), 1) as AnyNode;
      if (s.flare) {
        const flareNode = lensflare(bloomTex, {
          ghostTint: vec3(1.0, 0.86, 0.7),
          threshold: float(0.55),
          ghostSamples: float(5),
          ghostSpacing: float(0.24),
          ghostAttenuationFactor: float(18),
          downSampleRatio: 4,
        });
        // soften the ghosts (they are sampled from a 1/4-res buffer and read blocky otherwise)
        const soft = gaussianBlur(flareNode, float(1), 6, { resolutionScale: 0.5 });
        lit = vec4(lit.rgb.add((soft as unknown as AnyNode).rgb.mul(u.flare)), 1) as AnyNode;
      }
      if (s.streaks) {
        // anamorphic streak: wide horizontal taps of the (already blurred) bloom texture
        const streak = Fn(() => {
          const p = uv();
          const acc = vec3(0).toVar();
          const taps = 12;
          for (let i = 1; i <= taps; i++) {
            const o = (i / taps) * 0.32;
            const w = Math.exp(-3.2 * (i / taps));
            const a = bloomTex.sample(p.add(vec2(o, 0))).rgb;
            const b = bloomTex.sample(p.sub(vec2(o, 0))).rgb;
            acc.addAssign(a.add(b).mul(w));
          }
          // bias toward cool blue like a broadcast lens
          return acc.mul(vec3(0.55, 0.75, 1.15)).mul(0.11);
        })();
        lit = vec4(lit.rgb.add(streak.mul(u.streaks)), 1) as AnyNode;
      }
    }

    if (s.godrays) {
      // crepuscular rays: radial blur of the bright, unoccluded sky toward the sun's screen
      // position; geometry in front of the sun (trees, skyline, stands) cuts the shafts
      const depthTex = scenePass.getTextureNode('depth');
      const sky = step(0.99999, depthTex.r);
      const hot = sceneColor.rgb.min(vec3(6)).mul(sky).mul(smoothstep(1.6, 5.0, dot(sceneColor.rgb, vec3(0.2126, 0.7152, 0.0722))));
      const rays = radialBlur(vec4(hot, 1), { center: u.sunUV, weight: float(0.85), decay: float(0.968), count: int(40), exposure: float(1.2) });
      lit = vec4(lit.rgb.add((rays as unknown as AnyNode).rgb.mul(u.godrays).mul(u.sunVis)), 1) as AnyNode;
    }

    // tone map (ACES + renderer exposure) and output colour space
    let ldr: AnyNode = renderOutput(lit) as unknown as AnyNode;
    if (s.lut && this.lutNode) {
      ldr = lut3D(ldr, this.lutNode, 32, u.lutIntensity) as unknown as AnyNode;
    }
    if (s.fxaa) ldr = fxaa(ldr) as unknown as AnyNode;
    const ldrTex = convertToTexture(ldr);

    const finish = Fn(() => {
      const p = uv();
      const off = p.sub(0.5);
      const col = vec3(0).toVar();
      if (s.lensFx) {
        // lateral colour only toward the corners (none inside the central ~60%), <= ~1 px
        const r2 = dot(off, off);
        const ca = u.chromatic.mul(smoothstep(0.09, 0.5, r2)).mul(0.0016);
        col.assign(
          vec3(ldrTex.sample(p.sub(off.mul(ca))).r, ldrTex.sample(p).g, ldrTex.sample(p.add(off.mul(ca))).b),
        );
        // vignette (aspect-correct, soft)
        const vd = length(off.mul(vec2(u.aspect.mul(0.75), 1)));
        const vig = smoothstep(0.95, 0.25, vd);
        col.mulAssign(mix(float(1), vig, u.vignette));
        // film grain, stronger in mids, animated per frame
        const sc = screenCoordinate.xy.add(vec2(u.frame.mul(17.13), u.frame.mul(31.7)));
        const n1 = fract(sin(dot(sc, vec2(12.9898, 78.233))).mul(43758.5453));
        const n2 = fract(sin(dot(sc, vec2(39.3468, 11.135))).mul(24634.6345));
        const grain = n1.add(n2).sub(1);
        // grain lives in the mids: half strength in the shadows, fading out in highlights
        const luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
        const gMask = smoothstep(0.0, 0.25, luma).mul(0.5).add(0.5).mul(float(1).sub(luma.mul(0.7)));
        col.addAssign(grain.mul(u.grain).mul(gMask));
      } else {
        col.assign(ldrTex.sample(p).rgb);
      }
      // letterbox to 2.39:1
      const bar = float(1).sub(u.aspect.div(LETTERBOX_ASPECT)).max(0).mul(0.5).mul(u.letterbox);
      const inBar = step(p.y, bar).add(step(float(1).sub(bar), p.y)).min(1);
      col.mulAssign(float(1).sub(inBar));
      return vec4(col, 1);
    });
    return finish() as AnyNode;
  }

  setLook(look: Partial<PostLook>): void {
    Object.assign(this.look, look);
    const { u } = this;
    const L = this.look;
    u.bloomStrength.value = L.bloomStrength;
    u.bloomRadius.value = L.bloomRadius;
    u.bloomThreshold.value = L.bloomThreshold;
    u.flare.value = L.flare;
    u.streaks.value = L.streaks;
    u.vignette.value = L.vignette;
    u.grain.value = L.grain;
    u.chromatic.value = L.chromatic;
    u.aoStrength.value = L.aoStrength;
    u.ssrIntensity.value = L.ssrIntensity;
    u.lutIntensity.value = L.lutIntensity;
    u.godrays.value = L.godrays;
    const lut = this.luts.get(L.grade);
    if (lut && this.lutNode) this.lutNode.value = lut;
  }

  /** Per-frame: animates letterbox, resolves DOF focus, exposure. */
  update(realDt: number): void {
    const { u } = this;
    const st = postState;
    const k = 1 - Math.exp(-realDt * 7);
    st.letterboxNow += (st.letterbox - st.letterboxNow) * (realDt > 0 ? k : 1);
    if (Math.abs(st.letterboxNow - st.letterbox) < 1e-3) st.letterboxNow = st.letterbox;
    u.letterbox.value = st.letterboxNow;
    const size = this.renderer.getDrawingBufferSize(this.size);
    u.aspect.value = size.x / Math.max(1, size.y);
    // DOF (focus is resolved again at render time, after every plugin has had its say)
    const want = st.dof && this.settings.dof ? 1 : 0;
    this.dofActive += (want - this.dofActive) * (realDt > 0 ? 1 - Math.exp(-realDt * 5) : 1);
    this.resolveFocus();
    u.motionScale.value = st.motionBlur * 0.5;
    this.renderer.toneMappingExposure = this.look.exposure * st.exposureBias;
    // sun position on screen for the shafts (fades out as the sun leaves the frame)
    if (this.sunDir && this.look.godrays > 0) {
      this.tmp.copy(this.camera.position).addScaledVector(this.sunDir, 1000).project(this.camera);
      this.camera.getWorldDirection(this.camDir);
      const ahead = this.camDir.dot(this.sunDir);
      u.sunUV.value.set(this.tmp.x * 0.5 + 0.5, 0.5 - this.tmp.y * 0.5);
      const edge = Math.max(Math.abs(this.tmp.x), Math.abs(this.tmp.y));
      u.sunVis.value = ahead > 0 ? Math.max(0, Math.min(1, (1.6 - edge) / 0.6)) : 0;
    } else {
      u.sunVis.value = 0;
    }
    u.frame.value = (u.frame.value + 1) % 4096;
    this.lastTime += realDt;
  }

  private resolveFocus(): void {
    const { u } = this;
    const st = postState;
    if (st.focusPoint) {
      this.camera.getWorldDirection(this.camDir);
      this.tmp.copy(st.focusPoint).sub(this.camera.position);
      u.focusDistance.value = Math.max(0.1, this.tmp.dot(this.camDir));
    } else {
      u.focusDistance.value = st.focusDistance;
    }
    u.focalLength.value = st.range;
    u.bokeh.value = this.dofActive * st.aperture * 1.4;
  }

  render(): void {
    this.resolveFocus();
    this.pipeline.render();
  }

  dispose(): void {
    this.pipeline.dispose();
    for (const l of this.luts.values()) l.dispose();
  }
}
