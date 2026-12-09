// Water surface: a displaced plane whose material composes, per fragment,
//   - normals from analytic wind waves + the GPU ripple field (wakes, splashes),
//   - planar reflection (ReflectorNode, distorted by the normal; sky fallback when off),
//   - screen-space refraction of what is under the surface (viewportSharedTexture) with
//     Beer-Lambert absorption by the water thickness read from the depth buffer,
//   - Schlick Fresnel, a key-light glint, foam from the ripple field,
//   - and from below: Snell's window, with total internal reflection outside ~48.6 deg
//     taken from a second, downward-facing planar reflector (walls, lane-rope undersides
//     and swimmers mirror on the underside of the surface).
// The material is unlit (MeshBasicNodeMaterial) and outputs alpha 1; it is flagged
// transparent so it draws after the opaque pass it refracts.
import { Color, DataTexture, DoubleSide, Mesh, MeshBasicNodeMaterial, PlaneGeometry, type Texture, Vector2, Vector3 } from 'three/webgpu';
import type { Node } from 'three/webgpu';
import {
  Fn,
  If,
  abs,
  cameraFar,
  cameraNear,
  cameraPosition,
  clamp,
  cos,
  dFdx,
  dFdy,
  dot,
  exp,
  float,
  floor,
  fract,
  length,
  max,
  min,
  mix,
  mx_noise_float,
  normalize,
  perspectiveDepthToViewZ,
  pmremTexture,
  positionGeometry,
  positionLocal,
  positionView,
  positionWorld,
  pow,
  reflect,
  reflector,
  refract,
  screenUV,
  select,
  sin,
  smoothstep,
  step,
  uniform,
  vec2,
  vec3,
  vec4,
  viewportDepthTexture,
  viewportSharedTexture,
} from 'three/tsl';
import type { RippleSim } from './ripples';
import type { WaterLook, WaterRect } from './types';

type N = Node<'float'>;
type V2 = Node<'vec2'>;

/** [direction (rad), wavelength (m), amplitude (m)] of the procedural wind/chop waves. */
const WAVES: [number, number, number][] = [
  [0.3, 2.1, 0.0035],
  [1.9, 1.35, 0.0028],
  [-0.8, 0.82, 0.0022],
  [2.7, 0.53, 0.0014],
  [0.95, 0.31, 0.0009],
  [-2.2, 0.21, 0.0006],
  [1.4, 0.13, 0.00035],
];
const G = 9.81;

function hash2(p: V2): N {
  return fract(sin(dot(p, vec2(127.1, 311.7))).mul(43758.5453));
}

/** Worley F2 - F1 (0 on the rims between cells) over p in cell units. */
function worleyRim(p: V2): N {
  const cell = floor(p);
  const f = fract(p);
  const f1 = float(8).toVar();
  const f2 = float(8).toVar();
  for (let oy = -1; oy <= 1; oy++) {
    for (let ox = -1; ox <= 1; ox++) {
      const o = vec2(ox, oy);
      const c = cell.add(o);
      const pt = o.add(vec2(hash2(c), hash2(c.add(17.3))).mul(0.8).add(0.1));
      const d = length(pt.sub(f));
      f2.assign(select(d.lessThan(f1), f1, min(f2, d)));
      f1.assign(min(f1, d));
    }
  }
  return f2.sub(f1);
}

/** Sum of the wind waves: height and gradient at world xy. */
function waveField(p: V2, t: N, chop: N): { h: N; grad: V2 } {
  let h: N = float(0);
  let grad: V2 = vec2(0, 0);
  for (const [dir, lambda, amp] of WAVES) {
    const k = (2 * Math.PI) / lambda;
    const w = Math.sqrt(G * k) * 0.55;
    const d = vec2(Math.cos(dir), Math.sin(dir));
    const phase = dot(p, d).mul(k).sub(t.mul(w));
    h = h.add(sin(phase).mul(amp)) as N;
    grad = grad.add(d.mul(cos(phase).mul(amp * k))) as V2;
  }
  return { h: h.mul(chop) as N, grad: grad.mul(chop) as V2 };
}

/** Reflector parameters; `defaultTexture` is supported by three r187 but missing from its types. */
function reflectorParams(resolutionScale: number, defaultTexture: Texture) {
  const p = { resolutionScale, bounces: false, defaultTexture };
  return p as Omit<typeof p, 'defaultTexture'>;
}

export interface WaterSurfaceOptions {
  level: number;
  rect: WaterRect;
  look: WaterLook;
  sim: RippleSim | null;
  /** reflector render scale; 0 disables the planar reflection */
  reflection: number;
  segmentsPerMetre: number;
  /** PMREM of the world above, for Snell's window (else the screen behind the surface) */
  windowEnv?: Texture | null;
}

export class WaterSurface {
  readonly mesh: Mesh;
  readonly material: MeshBasicNodeMaterial;
  readonly time = uniform(0);
  /** 1 while the camera is below the surface */
  readonly under = uniform(0);
  /** direction toward the key light (world) */
  readonly sunDir = uniform(new Vector3(0.3, 0.4, 0.86).normalize());
  readonly sunColor = uniform(new Color(1, 0.97, 0.9));
  /** colour of the hall/sky used where no planar reflection is available */
  readonly skyColor = uniform(new Color(0.03, 0.045, 0.07));
  /** brightness of the light scattered by the water body */
  readonly scatterGain = uniform(1);
  readonly chop = uniform(1);
  /** brightness of the environment seen through Snell's window */
  readonly windowGain = uniform(1);
  /** brightness of foam (scale with the light falling on the water) */
  readonly foamGain = uniform(1);
  /** brightness of the planar reflection */
  readonly reflectionGain = uniform(1);
  /** strength of the key-light glint (0 when the reflected lamps carry the highlights) */
  readonly glintGain = uniform(1);
  /** strength of the fine capillary ripples (0 = glassy) */
  readonly detail = uniform(1);
  /** brightness of the lamp sparkles in the reflection (glitter path) */
  readonly glitterGain = uniform(1.4);
  /** horizontal unit direction the camera looks along (glitter facets stretch along it) */
  readonly viewAxis = uniform(new Vector2(1, 0));
  /** camera projection scale (projectionMatrix[1][1]): converts metres at a depth to screen */
  readonly projScale = uniform(2.4);
  readonly reflectorNode;
  /** downward-facing reflector for the underside (total internal reflection) */
  readonly reflectorBelow;
  private readonly placeholders: DataTexture[] = [];

  constructor(opts: WaterSurfaceOptions) {
    const { level, rect, look, sim } = opts;
    const w = rect.maxX - rect.minX;
    const hgt = rect.maxY - rect.minY;
    const sx = Math.max(1, Math.round(w * opts.segmentsPerMetre));
    const sy = Math.max(1, Math.round(hgt * opts.segmentsPerMetre));
    const geo = new PlaneGeometry(w, hgt, sx, sy);
    const cx = (rect.minX + rect.maxX) / 2;
    const cy = (rect.minY + rect.maxY) / 2;

    const t = this.time;
    const chop = this.chop.mul(look.chop);
    const simUV = (p: V2) => vec2(p.x.sub(rect.minX).div(w), p.y.sub(rect.minY).div(hgt));
    const simSample = (p: V2) => (sim ? sim.stateNode.sample(simUV(p)) : vec4(0));

    const mat = new MeshBasicNodeMaterial({ transparent: true, side: DoubleSide, depthWrite: true });
    mat.name = 'water:surface';
    // vertex: wind waves + ripple height
    mat.positionNode = Fn(() => {
      const p = positionGeometry.xy.add(vec2(cx, cy));
      const wave = waveField(p, t, chop);
      const rip = simSample(p).x;
      return positionLocal.add(vec3(0, 0, wave.h.add(rip)));
    })();

    // Each reflector starts on its own 1x1 placeholder. Without one, both sample three's
    // shared default render target, which every reflector's setup() resizes to its own
    // scale: the underside reflector (idle until the camera dives) would keep a binding to
    // a texture that a later setup destroyed ("Destroyed texture used in a submit").
    const blank = () => {
      const t = new DataTexture(new Uint8Array([3, 8, 14, 255]), 1, 1);
      t.needsUpdate = true;
      this.placeholders.push(t);
      return t;
    };
    this.reflectorNode = opts.reflection > 0 ? reflector(reflectorParams(opts.reflection, blank())) : null;
    if (this.reflectorNode) this.reflectorNode.target.position.set(0, 0, level);
    // renders only while the camera is below the surface (a reflector skips when facing away)
    this.reflectorBelow = opts.reflection > 0 ? reflector(reflectorParams(opts.reflection * 0.8, blank())) : null;
    if (this.reflectorBelow) {
      this.reflectorBelow.target.position.set(0, 0, level);
      this.reflectorBelow.target.rotation.x = Math.PI;
    }
    // Both reflectors start on three's shared default texture, and texture uniforms merge by
    // texture uuid, so without this the underside would sample the upward reflector.
    if (this.reflectorNode) this.reflectorNode.mergeable = false;
    if (this.reflectorBelow) this.reflectorBelow.mergeable = false;
    const reflBelow = this.reflectorBelow;
    const windowEnv = opts.windowEnv ?? null;
    const windowGain = this.windowGain;

    const absorption = vec3(...look.absorption);
    const scatter = vec3(...look.scatter);
    const reflNode = this.reflectorNode;
    const under = this.under;
    const sunDir = this.sunDir;
    const sunColor = this.sunColor;
    const skyColor = this.skyColor;
    const scatterGain = this.scatterGain;

    const foamGain = this.foamGain;
    const reflectionGain = this.reflectionGain;
    const glintGain = this.glintGain;
    const detail = this.detail;
    const glitterGain = this.glitterGain;

    mat.colorNode = Fn(() => {
      const p = positionWorld.xy;
      const wave = waveField(p, t, chop);
      // ripple-field slope by central differences
      const grad = wave.grad.toVar();
      const foamRaw = float(0).toVar();
      if (sim) {
        const tx = sim.cell;
        const s = simSample(p);
        const hx = simSample(p.add(vec2(tx, 0))).x.sub(simSample(p.sub(vec2(tx, 0))).x);
        const hy = simSample(p.add(vec2(0, tx))).x.sub(simSample(p.sub(vec2(0, tx))).x);
        grad.addAssign(vec2(hx, hy).div(2 * tx));
        foamRaw.assign(s.z);
      }
      const toCam = cameraPosition.sub(positionWorld);
      const dist = length(toCam);
      const V = toCam.div(dist).toVar();
      // screen footprint of one pixel on the water (metres), along and across the view. Taken
      // here, in uniform control flow, before any branch (derivatives need it).
      const ax = this.viewAxis;
      const cx = vec2(ax.y.negate(), ax.x);
      const dpx = dFdx(p);
      const dpy = dFdy(p);
      const footA = abs(dot(dpx, ax)).add(abs(dot(dpy, ax))).toVar();
      const footC = abs(dot(dpx, cx)).add(abs(dot(dpy, cx))).toVar();

      // ---------- foam coverage (computed first: churned water is rough and matte) ----------
      // Aerated water is a cloud of bubbles: a fresh entry is a dense white churn, and as it
      // decays it tears into patches and lace. Coverage `cover` comes from the ripple sim;
      // two noise octaves (domain-warped, drifting) decide where the foam survives at a
      // given coverage, and a bubble-cell texture gives the surviving foam its grain.
      const cover = clamp(foamRaw, 0, 1.6);
      const foam = float(0).toVar();
      const foamBump = vec2(0, 0).toVar();
      If(cover.greaterThan(0.01), () => {
        const tw = vec3(p.mul(1.7), t.mul(0.21));
        const warp = vec2(mx_noise_float(tw), mx_noise_float(tw.add(vec3(5.2, 1.3, 0)))).mul(0.09);
        const pw = p.add(warp);
        const n1 = mx_noise_float(vec3(pw.mul(5.5), t.mul(0.55))).mul(0.5).add(0.5);
        const n2 = mx_noise_float(vec3(pw.mul(17.0), t.mul(1.1).add(3.7))).mul(0.5).add(0.5);
        const field = n1.mul(0.65).add(n2.mul(0.35));
        const n3 = mx_noise_float(vec3(pw.mul(41.0), t.mul(1.7).add(9.1))).mul(0.5).add(0.5);
        // more coverage lowers the threshold: sparse flecks -> torn patches -> dense churn
        // capped below the noise maximum so even the densest churn keeps dark holes
        const density = cover.mul(0.9).min(0.62);
        const ragged = field.mul(0.8).add(n3.mul(0.2));
        const patches = smoothstep(0.0, 0.16, density.sub(ragged.mul(0.85)).add(0.02));
        // bubble cells: bright rims around darker, see-through cell centres
        // bubble cells at two sizes: clusters (~8 cm) made of fine bubbles (~2.5 cm)
        const rim = worleyRim(pw.mul(38).add(vec2(t.mul(0.09), t.mul(-0.06))));
        const rimBig = worleyRim(pw.mul(12).add(vec2(t.mul(-0.05), t.mul(0.04))));
        const fine = float(1).sub(smoothstep(0.0, 0.18, rim));
        const big = float(1).sub(smoothstep(0.0, 0.3, rimBig));
        const cells = mix(float(0.18), float(1), fine.mul(0.6).add(big.mul(0.4)));
        // thin foam is translucent; only the densest churn turns opaque white
        const opacity = mix(float(0.4), float(0.88), smoothstep(0.4, 1.2, cover));
        const grain = mix(float(0.7), float(1.0), n3);
        foam.assign(clamp(patches.mul(cells).mul(grain).mul(opacity).mul(smoothstep(0.01, 0.15, cover)), 0, 1));
        // bubbly relief: the churn catches light from many angles
        foamBump.assign(vec2(n2.sub(0.5), n1.sub(0.5)).mul(foam).mul(0.35).add(vec2(n3.sub(0.5), big.sub(0.5)).mul(foam).mul(0.5)));
      });
      // capillary ripples: fine animated slope noise that breaks each reflected lamp into a
      // cluster of glints; faded with distance, where it would only shimmer
      const detailAmp = float(1).sub(smoothstep(6.0, 30.0, dist)).mul(detail);
      const detailSlope = vec2(0, 0).toVar();
      If(detailAmp.greaterThan(0.001), () => {
        const e = 0.11;
        const q1 = vec3(p.mul(7.0).add(vec2(t.mul(0.35), t.mul(-0.22))), t.mul(0.8));
        const h1 = mx_noise_float(q1);
        const s1 = vec2(mx_noise_float(q1.add(vec3(e, 0, 0))).sub(h1), mx_noise_float(q1.add(vec3(0, e, 0))).sub(h1));
        const q2 = vec3(p.mul(19.0).add(vec2(t.mul(-0.5), t.mul(0.41))), t.mul(1.3).add(4.0));
        const h2 = mx_noise_float(q2);
        const s2 = vec2(mx_noise_float(q2.add(vec3(e, 0, 0))).sub(h2), mx_noise_float(q2.add(vec3(0, e, 0))).sub(h2));
        detailSlope.assign(s1.mul(0.045).add(s2.mul(0.022)).div(e).mul(detailAmp));
      });
      const n = normalize(
        vec3(grad.x.negate().add(foamBump.x).add(detailSlope.x), grad.y.negate().add(foamBump.y).add(detailSlope.y), 1),
      ).toVar();

      // ---------- seen from above ----------
      const cosT = clamp(dot(n, V), 0, 1);
      const fresnel = float(0.02).add(float(0.98).mul(pow(float(1).sub(cosT), 5))).toVar();
      const R = reflect(V.negate(), n);
      const sky = mix(skyColor.mul(0.6), skyColor.mul(1.6), clamp(R.z, 0, 1));
      let reflCol = sky;
      if (reflNode) {
        // rippled mirror: the distortion is strongest close up and calms with distance.
        // Waves stretch a reflected lamp toward the viewer (the "glitter path"), so the
        // reflection is smeared along screen-vertical: lamps become shimmering streaks.
        const k = clamp(float(5).div(dist.add(2.5)), 0.3, 1.2);
        const d = n.xy.mul(k.mul(0.17));
        const base = screenUV.flipX().add(d);
        const sv = float(0.0065).mul(k);
        const sh = float(0.0016).mul(k);
        const taps = reflNode.sample(base).rgb.mul(0.24)
          .add(reflNode.sample(base.add(vec2(sh, sv))).rgb.mul(0.17))
          .add(reflNode.sample(base.add(vec2(sh.negate(), sv.negate()))).rgb.mul(0.17))
          .add(reflNode.sample(base.add(vec2(sh.negate(), sv.mul(2.3)))).rgb.mul(0.14))
          .add(reflNode.sample(base.add(vec2(sh, sv.mul(-2.3)))).rgb.mul(0.14))
          .add(reflNode.sample(base.add(vec2(sh.mul(3.0), sv.mul(0.5)))).rgb.mul(0.07))
          .add(reflNode.sample(base.add(vec2(sh.mul(-3.0), sv.mul(-0.5)))).rgb.mul(0.07));
        // A lamp mirrored in rippled water is not one soft shape but a path of glints: every
        // capillary facet that happens to tilt toward the lamp flashes at the lamp's full
        // brightness, the rest of the path stays dark. The smooth mirror keeps everything up
        // to a soft cap (no lamp survives as a filled disc); the light above the cap is
        // carried only by sparse facets. Facets live on a world-anchored grid whose cells are
        // a fixed number of pixels wide (from the pixel footprint), so a glint stays a
        // resolvable point at every distance instead of averaging into a milky sheet.
        const lumW = vec3(0.3, 0.55, 0.15);
        const capL = float(0.35);
        const lum = dot(taps, lumW);
        const knee = capL.mul(lum).div(lum.add(capL));
        const mirror = taps.mul(min(float(1), knee.mul(1.6).min(capL).div(max(lum, 0.0001))));
        const q = p.sub(cameraPosition.xy);
        // ~9 px per facet cell along the view, ~7 px across, never finer than the capillaries
        const cellA = max(footA.mul(9.0), 0.012);
        const cellC = max(footC.mul(7.0), 0.008);
        const g = vec2(dot(q, ax).div(cellA), dot(q, cx).div(cellC));
        const id = floor(g);
        const f = fract(g);
        const h1 = hash2(id);
        const h2 = hash2(id.add(vec2(17.3, 5.1)));
        const h3 = hash2(id.add(vec2(3.7, 29.9)));
        // each facet rocks with the water: its tilt drifts smoothly through the glitter path
        const ph = t.mul(h1.mul(1.4).add(1.1)).add(h2.mul(6.283));
        const tilt = vec2(sin(ph.mul(1.37).add(h3.mul(6.283))), cos(ph));
        // the glitter path: a facet can reflect a lamp from within the slope spread; seen at
        // a grazing angle that spread is a narrow column toward the viewer
        const spreadV = k.mul(0.03).add(0.034).mul(detail.mul(0.6).add(0.4));
        const spreadH = spreadV.mul(clamp(V.z, 0.12, 1).mul(0.55));
        const gUV = base.add(tilt.mul(vec2(spreadH, spreadV)));
        const gs = reflNode.sample(gUV).rgb;
        const glum = dot(gs, lumW);
        const c = vec2(h3, h1).mul(0.5).add(0.25);
        const rr = length(f.sub(c).mul(vec2(1.0, 1.25)));
        const facet = float(1).sub(smoothstep(0.1, 0.24, rr)).mul(step(0.35, h2));
        // the far water's mirror flattens to the hall's average beyond ~15 m: no bright sheet
        const farCap = mix(float(6), float(1.4), smoothstep(12.0, 26.0, dist));
        const sparks = gs.mul(max(glum.sub(capL), 0).div(max(glum, 0.0001))).mul(facet).mul(3.0).min(vec3(farCap.mul(6)));
        reflCol = mix(sky, mirror.min(vec3(farCap)).add(sparks.mul(glitterGain)).mul(reflectionGain), 0.94);
      }
      // refraction: what lies under the surface is displaced by the low-passed wave slope in
      // proportion to the water it is seen through (thin water barely bends), converted from
      // metres to screen units at the surface's depth and capped at a few pixels
      const surfZ = positionView.z;
      const sceneZ0 = perspectiveDepthToViewZ(viewportDepthTexture(screenUV).x, cameraNear, cameraFar);
      const thick0 = clamp(surfZ.sub(sceneZ0), 0, 1.2);
      const uvPerM = this.projScale.mul(0.5).div(max(surfZ.negate(), 0.3));
      const slopeLP = vec2(grad.x, grad.y).negate().mul(0.5).add(detailSlope.mul(0.08));
      const offR = slopeLP.mul(thick0).mul(0.45).mul(uvPerM);
      const offLen = length(offR);
      const uvR = screenUV.add(offR.mul(min(float(1), float(0.0065).div(max(offLen, 1e-5))))).toVar();
      const sceneZr = perspectiveDepthToViewZ(viewportDepthTexture(uvR).x, cameraNear, cameraFar);
      // reject samples of things in front of the surface
      const uvF = select(sceneZr.lessThan(surfZ.sub(0.005)), uvR, screenUV);
      const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture(uvF).x, cameraNear, cameraFar);
      const thick = max(surfZ.sub(sceneZ), 0).mul(1.15).add(0.05);
      const refr = viewportSharedTexture(uvF).rgb;
      const trans = exp(absorption.mul(thick).negate());
      const body = refr.mul(trans).add(scatter.mul(scatterGain).mul(float(1).sub(trans)));
      const glint = pow(max(dot(R, sunDir), 0), 900).mul(9).add(pow(max(dot(R, sunDir), 0), 80).mul(0.12)).mul(glintGain);
      const above = mix(body, reflCol, fresnel).add(sunColor.mul(glint)).toVar();

      // ---------- seen from below ----------
      const nd = n.negate();
      const I = V.negate(); // camera -> surface, pointing up
      const tr = refract(I, nd, 1.333);
      const tir = dot(tr, tr).lessThan(1e-4);
      const cosI = clamp(dot(I.negate(), nd), 0, 1);
      // Fresnel rises toward the critical angle (cos ~0.66)
      const edge = smoothstep(0.66, 0.8, cosI);
      const uvW = screenUV.add(n.xy.mul(0.09));
      const direct = viewportSharedTexture(uvW).rgb;
      // the refracted ray sees the whole hemisphere above, compressed into the window
      const windowCol = (windowEnv ? pmremTexture(windowEnv, normalize(tr), float(0.04)).rgb.mul(windowGain).add(direct.mul(0.55)) : direct.mul(1.35)).add(
        sunColor.mul(pow(max(dot(tr, sunDir), 0), 40).mul(1.5)),
      );
      // total internal reflection: the underside mirrors the pool (walls, rope undersides,
      // swimmers), rippled by the surface slope; without a reflector, a lit-water tint
      const slope = length(n.xy);
      const fallback = scatter.mul(scatterGain).mul(2.2).add(vec3(0.05, 0.16, 0.2).mul(scatterGain).mul(slope.mul(3.5).add(0.45)));
      const mirror = reflBelow
        ? reflBelow.sample(screenUV.flipX().add(n.xy.mul(0.1))).rgb.mul(0.9).add(scatter.mul(scatterGain).mul(0.6))
        : fallback;
      const below = select(tir, mirror, mix(mirror, windowCol, edge)).toVar();

      // foam is lit by the hall: diffuse white with a cool cast, brighter where it faces the
      // key light; from below it is a dim grey veil
      const lit = clamp(dot(n, sunDir), 0, 1).mul(0.35).add(0.65);
      const foamCol = vec3(0.8, 0.85, 0.88).mul(foamGain).mul(lit);
      const col = mix(above, below, under).toVar();
      col.assign(mix(col, mix(foamCol, foamCol.mul(0.45), under), clamp(foam.mul(mix(float(1), float(0.35), under)), 0, 1)));
      return vec4(col, 1);
    })();

    this.material = mat;
    this.mesh = new Mesh(geo, mat);
    this.mesh.name = 'water:surface';
    this.mesh.position.set(cx, cy, level);
    this.mesh.renderOrder = 10;
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = false;
    this.mesh.receiveShadow = false;
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    this.material.dispose();
    this.reflectorNode?.dispose();
    this.reflectorNode?.target.removeFromParent();
    this.reflectorBelow?.dispose();
    this.reflectorBelow?.target.removeFromParent();
    for (const t of this.placeholders) t.dispose();
  }
}
