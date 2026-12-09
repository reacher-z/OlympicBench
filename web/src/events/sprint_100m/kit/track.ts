// The home straight (or, with the preview venue, the whole 400 m oval around it): poured
// rubber lanes (procedural TSL material with granule grain, low-frequency mottling and
// puddled wet patches with a planar reflection on high/ultra), analytic anti-aliased paint
// (lane lines, start/finish lines, header marks, painted lane numbers), blue aprons, the
// infield kerb and mown grass.
import {
  BoxGeometry,
  type BufferGeometry,
  Color,
  Group,
  Mesh,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  type Node,
  PlaneGeometry,
} from 'three/webgpu';
import {
  abs,
  cameraPosition,
  clamp,
  float,
  floor,
  fract,
  fwidth,
  length,
  max,
  mix,
  mx_noise_float,
  normalize,
  positionWorld,
  pow,
  reflector,
  screenUV,
  smoothstep,
  step,
  texture,
  transformNormalToView,
  uniform,
  vec2,
  vec3,
} from 'three/tsl';
import type { QualityTier } from '../../../core/types';
import { tierAtLeast } from '../../../stage/tier';
import { type PaintRect, RECORDED_LANE, TRACK_LANES, trackEdges } from './layout';
import { type OvalSpec, ovalDisk, ovalDistanceNode, ovalRing, sweepOval } from './oval';
import { GRAIN_TILE, LANE_ATLAS_CELLS, grainTextures, laneNumberAtlas, wetTexture } from './textures';
import { venueKnob } from './venue/common';

/** sRGB hex -> linear vec3 node */
export type V3 = Node<'vec3'>;
export type F1 = Node<'float'>;

export function lin(hex: string | number): V3 {
  const c = new Color(hex);
  return vec3(c.r, c.g, c.b);
}
const linRgb = (rgb: [number, number, number]): V3 => {
  const c = new Color().setRGB(rgb[0], rgb[1], rgb[2], 'srgb');
  return vec3(c.r, c.g, c.b);
};

export const TRACK_COLORS = {
  lane: '#8c3a2e', // Mondo terracotta, deepened for the floodlights
  apron: '#1c3f78', // deep blue aprons
  paint: '#f2f2ee',
  grassA: '#1a3b15',
  grassB: '#244d1d',
};

export interface LaneNumberRow {
  /** x of the glyph centre */
  x: number;
  /** half extent along x (glyph height) and along y (glyph width) */
  hx: number;
  hy: number;
  /** +1: glyph top toward +x (read from behind the start), -1: toward -x (read from beyond the finish) */
  up: 1 | -1;
}

export interface TrackSurfaceSpec {
  laneWidth: number;
  lanes?: number;
  /** x range of the straight */
  x0: number;
  x1: number;
  /** apron widths beyond the infield (lane 1) and outer (lane 8) edges */
  innerApron: number;
  outerApron: number;
  lineHalf: number;
  rects: PaintRect[];
  numbers: LaneNumberRow[];
  /** 0..1 global wetness (sheen) */
  wetness: number;
  /** lay the lanes round a full oval (preview venue) instead of a straight strip */
  oval?: OvalSpec;
  /** planar-reflection strength (0 = none; physical tiers only) */
  reflections?: number;
  /** kerb width (m) on the straight (default 0.05) */
  kerbWidth?: number;
  /** albedo gain for the rubber and the grass (darker surfaces under pooled floodlight) */
  albedoGain?: { track: number; grass: number };
  /** specular level of the infield grass (default 1) */
  grassSpecular?: number;
  /** finish line x: the water film lies thicker and glossier round it (reflections of the finishers) */
  finishX?: number;
}

export interface TrackSurface {
  group: Group;
  /** world y of the lane-1 infield edge / lane-8 outer edge */
  inner: number;
  outer: number;
  wetness: { value: number };
  dispose(): void;
}

/** Builds the straight (lanes + aprons), kerb and infield grass. */
export function buildTrackSurface(spec: TrackSurfaceSpec, tier: QualityTier): TrackSurface {
  const lanes = spec.lanes ?? TRACK_LANES;
  const W = spec.laneWidth;
  const { inner, outer } = trackEdges(W, lanes);
  const group = new Group();
  group.name = 'track:straight';
  const grain = grainTextures();
  const wetTex = wetTexture();
  const atlas = laneNumberAtlas();
  const wetness = uniform(spec.wetness);

  // ---- surface (lanes + aprons) -------------------------------------------------------
  const y0 = outer - spec.outerApron;
  const y1 = inner + spec.innerApron;
  const oval = spec.oval;
  let geo: BufferGeometry;
  if (oval) {
    geo = ovalRing(oval, -spec.innerApron, inner - y0, 0, { straightSteps: 1, arcSteps: 96 });
  } else {
    geo = new PlaneGeometry(spec.x1 - spec.x0, y1 - y0, 1, 1);
    geo.translate((spec.x0 + spec.x1) / 2, (y0 + y1) / 2, 0);
  }

  // every tier shades the rubber and the lawn with the physical model and low specular levels
  // (the standard model's fixed F0 of 0.04 greys both out under grazing floodlights); the wet
  // coat runs from medium up, planar reflections on the high tiers
  const physical = tierAtLeast(tier, 'high');
  const coated = tierAtLeast(tier, 'medium');
  const mat = new MeshPhysicalNodeMaterial();
  mat.name = 'track:rubber';

  const p = positionWorld.xy;
  const x = p.x;
  // lane coordinate: world y on the straight; round the oval, the home-straight y at the
  // same distance from the kerb (so lane lines follow the bends)
  const y: F1 = oval ? float(inner).sub(ovalDistanceNode(oval, p)) : p.y;
  // painted header marks and lane numbers belong to the home straight only
  const home: F1 = oval ? step(p.y, oval.cy) : float(1);
  const fw = max(fwidth(vec2(x, y)), vec2(1e-4, 1e-4));
  const lanesZ = step(outer, y).mul(step(y, inner));

  // rubber granules, mottling and the wet film
  const det = texture(grain.detail, p.div(GRAIN_TILE));
  const mott = texture(grain.detail, p.div(3.7).add(vec2(0.31, 0.77))).r;
  const mott2 = texture(wetTex, p.div(2.3).add(vec2(0.62, 0.18))).b;
  const broad = texture(wetTex, p.div(29.0).add(vec2(0.13, 0.57))).g;
  // a thin, even film of water over the whole surface (no puddles): its thickness and
  // smoothness drift slowly along the lanes, so floodlights smear into long soft streaks
  // and the robots mirror faintly, without any visible patch shapes
  const filmA = texture(wetTex, p.mul(vec2(1 / 37.0, 1 / 11.0)).add(vec2(0.41, 0.07))).r;
  const filmB = texture(wetTex, p.mul(vec2(1 / 13.0, 1 / 2.9)).add(vec2(0.77, 0.36))).g;
  const film = smoothstep(0.25, 0.75, filmA.mul(0.6).add(filmB.mul(0.4)));
  // fine drying streaks along the lanes break lamp glints into short streaks
  const streaks = smoothstep(0.3, 0.7, texture(wetTex, p.mul(vec2(1 / 2.7, 1 / 0.16)).add(vec2(0.19, 0.83))).r);
  const wet = clamp(wetness.mul(1.4), 0, 1);

  // gutter strip on the outer apron
  const gutterY = outer - spec.outerApron + 0.9;
  const gutter = step(gutterY - 0.11, y).mul(step(y, gutterY + 0.11));
  const gutterSlots = step(0.5, fract(x.div(0.045)));

  let albedo: V3 = mix(lin(TRACK_COLORS.apron), lin(TRACK_COLORS.lane), lanesZ);
  albedo = albedo.mul(mix(float(0.82), float(1.08), det.r)).mul(mix(float(0.95), float(1.05), mott)).mul(mix(float(0.95), float(1.05), mott2));
  albedo = albedo.mul(mix(float(0.84), float(1.0), det.b)).mul(mix(float(0.95), float(1.05), broad));
  albedo = mix(albedo, mix(lin('#2b2e33'), lin('#7d8289'), gutterSlots), gutter);

  // paint: 8-lane line pattern, then header marks, then painted lane numbers (in order)
  const paintShade = mix(float(0.86), float(1.0), det.b);
  const white = lin(TRACK_COLORS.paint).mul(paintShade);
  const lh = spec.lineHalf;
  const d = abs(fract(y.div(W).add(0.5)).sub(0.5)).mul(W);
  const laneLines = clamp(float(lh).sub(d).div(fw.y).add(0.5), 0, 1)
    .mul(step(outer - lh - 0.02, y))
    .mul(step(y, inner + lh + 0.02));
  albedo = mix(albedo, white, laneLines);
  let paint: F1 = laneLines;

  // lane-local y and lane index for per-lane marks
  const kf = clamp(floor(float(RECORDED_LANE + 0.5).sub(y.div(W))), 1, lanes);
  const yl = y.sub(float(RECORDED_LANE).sub(kf).mul(W));

  for (const r of spec.rects) {
    const py = r.perLane ? yl : y;
    const dx = float(r.hx).sub(abs(x.sub(r.cx)));
    const dy = float(r.hy).sub(abs(py.sub(r.cy)));
    let cov: F1 = clamp(dx.div(fw.x).add(0.5), 0, 1).mul(clamp(dy.div(fw.y).add(0.5), 0, 1)).mul(r.alpha).mul(home);
    if (r.perLane) cov = cov.mul(lanesZ);
    albedo = mix(albedo, linRgb(r.rgb).mul(paintShade), cov);
    paint = max(paint, cov);
  }
  for (const row of spec.numbers) {
    const u = row.up > 0 ? yl.negate().div(2 * row.hy).add(0.5) : yl.div(2 * row.hy).add(0.5);
    const v = x.sub(row.x).mul(row.up).div(2 * row.hx).add(0.5);
    const inside = step(0, u).mul(step(u, 1)).mul(step(0, v)).mul(step(v, 1)).mul(lanesZ).mul(home);
    const auv = vec2(kf.sub(1).add(clamp(u, 0.002, 0.998)).div(LANE_ATLAS_CELLS), clamp(v, 0.002, 0.998));
    const glyph = texture(atlas, auv).r.mul(inside);
    albedo = mix(albedo, white, glyph);
    paint = max(paint, glyph);
  }

  // soaked rubber is a touch darker and deeper; paint barely changes
  albedo = albedo.mul(mix(float(1), mix(float(0.8), float(0.95), paint), wet));

  const dryRough = mix(float(0.78).add(det.g.sub(0.5).mul(0.14)), float(0.5), paint);
  mat.colorNode = albedo.mul(spec.albedoGain?.track ?? 1);
  mat.roughnessNode = mix(dryRough, dryRough.mul(0.92), wet);
  mat.metalnessNode = float(0);
  const nTex = texture(grain.normal, p.div(GRAIN_TILE)).xyz.mul(2).sub(1);
  // the film half-fills the granule texture: rubber relief stays visible under the sheen
  const nStrength = mix(float(0.55), float(0.25), paint).mul(mix(float(1), float(0.7), wet.mul(film))).mul(gutter.oneMinus());
  mat.normalNode = transformNormalToView(vec3(nTex.x.mul(nStrength), nTex.y.mul(nStrength), nTex.z).normalize());
  // view-dependent water reflectance (Schlick, exaggerated F0 for the broadcast look): the
  // film mirrors at grazing angles and lets the rubber show through when seen from above.
  // Clear coat also feeds the post pipeline's SSR weight, so this keeps SSR physical too.
  const Vw = normalize(positionWorld.sub(cameraPosition));
  const cosV = clamp(Vw.z.negate(), 0, 1);
  // Schlick with water's F0 = 0.02
  const fresnelW = float(0.02).add(pow(float(1).sub(cosV), 5).mul(0.98));
  let reflectionTarget: import('three/webgpu').Object3D | null = null;
  // rubber scatters most of its specular; paint keeps a lacquer response
  mat.specularIntensityNode = mix(float(0.18), float(0.7), paint);
  // round the finish line the film lies thicker (the finishers, the clock and the boards
  // mirror in it); elsewhere a thin floor keeps a faint reflection at steep angles too
  const fz: F1 = spec.finishX === undefined ? float(0) : smoothstep(7.0, 2.0, abs(x.sub(spec.finishX))).mul(lanesZ);
  const coatFloor = mix(float(0.06), float(0.3), fz).mul(mix(float(0.6), float(1), film));
  if (coated) {
    const coat = wet.mul(mix(float(0.3), float(0.75), film)).mul(mix(float(0.55), float(1), streaks)).mul(max(fresnelW, coatFloor)).mul(gutter.oneMinus()).mul(mix(float(0.35), float(1), lanesZ));
    mat.clearcoatNode = coat;
    // a thin water film: rough enough that floodlight glints spread into soft streaks, not pin-point blooms
    mat.clearcoatRoughnessNode = mix(mix(float(0.2), float(0.12), film), float(0.2), fz).add(det.g.sub(0.5).mul(0.03));
    if (physical && spec.reflections) {
      // planar reflection of the venue (robots, boards, lamps) in the puddles, blurred on
      // the damp rubber around them, rippled by the granules
      const refl = reflector({ resolutionScale: tier === 'ultra' ? 0.5 : 0.25, generateMipmaps: true, bounces: false });
      refl.target.position.set(oval ? oval.cx : (spec.x0 + spec.x1) / 2, inner, 0);
      reflectionTarget = refl.target;
      const V = normalize(positionWorld.sub(cameraPosition));
      const cosT = clamp(V.z.negate(), 0, 1);
      const fres = float(0.02).add(pow(float(1).sub(cosT), 5).mul(0.98));
      const ripple = vec2(nTex.x, nTex.y).mul(0.004).add(vec2(det.g.sub(0.5).mul(0.003), 0));
      // three taps stretched along screen y: lamps smear into vertical streaks like on a wet road
      const ruv = screenUV.flipX().add(ripple.mul(mix(float(1), float(0.4), film)));
      const lod = mix(float(3.0), float(1.2), film);
      const tap = (dy: number) => refl.sample(ruv.add(vec2(0, dy))).level(lod).rgb;
      const sharp = tap(0).mul(0.4).add(tap(0.012).mul(0.3)).add(tap(-0.012).mul(0.3)).min(vec3(2.0, 2.0, 2.0));
      const k = wet.mul(mix(float(0.25), float(0.7), film)).mul(fres).mul(gutter.oneMinus()).mul(spec.reflections);
      mat.emissiveNode = sharp.mul(k);
    }
  }
  const surface = new Mesh(geo, mat);
  surface.name = 'track:surface';
  surface.receiveShadow = true;
  group.add(surface);
  if (reflectionTarget) group.add(reflectionTarget);

  // ---- infield kerb (raised, white) --------------------------------------------------
  // satin powder-coated aluminium: bright, but no mirror glare under the floodlights
  const kerbMat = new MeshStandardNodeMaterial({ color: 0xd4d8de, roughness: 0.72, metalness: 0.0 });
  kerbMat.name = 'track:kerb';
  let kerbGeo: BufferGeometry;
  if (oval) {
    const k0 = -spec.lineHalf - 0.003;
    kerbGeo = sweepOval(oval, [
      [k0 - 0.05, 0],
      [k0 - 0.05, 0.045],
      [k0 - 0.045, 0.05],
      [k0 - 0.005, 0.05],
      [k0, 0.045],
      [k0, 0],
    ], { straightSteps: 1, arcSteps: 96 });
  } else {
    // a broad raised kerb (within the 50-250 mm rule): with the look-dev stadium it also
    // sleeves the venue's own kerb strip, which lies just inside lane 1 (fieldBounds)
    const kw = spec.kerbWidth ?? 0.05;
    const kh = spec.kerbWidth ? 0.064 : 0.05;
    kerbGeo = new BoxGeometry(spec.x1 - spec.x0, kw, kh);
    kerbGeo.translate((spec.x0 + spec.x1) / 2, inner + spec.lineHalf + 0.001 + kw / 2, kh / 2);
  }
  const kerb = new Mesh(kerbGeo, kerbMat);
  kerb.name = 'track:kerb';
  kerb.castShadow = true;
  kerb.receiveShadow = true;
  group.add(kerb);

  // ---- infield grass with mowing stripes ---------------------------------------------
  let grassGeo: BufferGeometry;
  if (oval) {
    grassGeo = ovalDisk(oval, -spec.innerApron, -0.002, 96);
  } else {
    const gy0 = y1;
    const gy1 = y1 + 70;
    grassGeo = new PlaneGeometry(spec.x1 - spec.x0, gy1 - gy0, 1, 1);
    grassGeo.translate((spec.x0 + spec.x1) / 2, (gy0 + gy1) / 2, 0);
  }
  // a low specular level, so the cool back-rim grazing the infield does not turn the lawn into
  // a milky sheet (only the dewy stripes keep a faint glint)
  const grassMat = new MeshPhysicalNodeMaterial();
  grassMat.name = 'track:grass';
  // mowing stripes: the blades lie one way per stripe, so a stripe reads light when the
  // camera looks along its lay and dark when it looks against it (the flip follows the view)
  const stripeIdx = floor(x.div(4.0));
  const stripe = fract(stripeIdx.mul(0.5)).mul(2);
  const lay = stripe.mul(2).sub(1);
  const Vg = normalize(positionWorld.sub(cameraPosition));
  const flip = lay.mul(clamp(Vg.x.mul(2.2), -1, 1));
  const blade = texture(grain.detail, p.div(0.23)).r;
  const blade2 = texture(grain.detail, p.div(0.071).add(vec2(0.37, 0.11))).g;
  const patch = texture(wetTex, p.div(9.0)).g;
  const broadG = texture(wetTex, p.div(31.0).add(vec2(0.21, 0.63))).r;
  const dew = texture(wetTex, p.div(21.0).add(vec2(0.7, 0.1))).r;
  let gcol: V3 = mix(lin(TRACK_COLORS.grassA), lin(TRACK_COLORS.grassB), stripe.mul(0.35).add(0.325));
  gcol = gcol.mul(float(1).add(flip.mul(0.16)));
  gcol = gcol.mul(mix(float(0.7), float(1.12), blade)).mul(mix(float(0.86), float(1.06), blade2)).mul(mix(float(0.86), float(1.08), patch));
  // two octaves of value noise: +-8% luminance, a few degrees of hue (yellower thin turf,
  // bluer lush turf), so the lawn never reads as a flat gradient under depth of field
  const gn1 = mx_noise_float(vec3(p.mul(0.33), 1.7));
  const gn2 = mx_noise_float(vec3(p.mul(1.45), 4.2));
  const gv = gn1.mul(0.65).add(gn2.mul(0.35));
  gcol = gcol.mul(float(1).add(gv.mul(0.09)));
  gcol = mix(gcol, gcol.mul(vec3(1.1, 1.0, 0.8)), clamp(mx_noise_float(vec3(p.mul(0.12), 7.3)).mul(0.6).add(0.2), 0, 0.6));
  // slight hue drift: yellower worn patches, bluer lush ones
  gcol = mix(gcol, gcol.mul(vec3(1.12, 1.0, 0.7)), smoothstep(0.55, 0.85, broadG).mul(0.5));
  grassMat.colorNode = gcol.mul((spec.albedoGain?.grass ?? 1) * venueKnob('ga', 1));
  // dewy blades catch the floodlights along the stripes laid toward the camera
  grassMat.roughnessNode = mix(float(1.0), float(0.82), dew.mul(flip.mul(0.5).add(0.5)));
  grassMat.specularIntensityNode = float(spec.grassSpecular ?? 1);
  // floodlit blades: a soft forward sheen that follows the lay of each stripe
  const sheenC = new Color('#9fd06a');
  grassMat.sheenNode = vec3(sheenC.r, sheenC.g, sheenC.b).mul(mix(float(0.18), float(0.36), flip.mul(0.5).add(0.5))).mul(venueKnob('gs', 1));
  grassMat.sheenRoughnessNode = float(0.5);
  // blade relief: fine streaks along the lay (~50 cycles/m), fading out by 40 m so the far
  // lawn never shimmers; a coarser clump normal stays at every distance
  const gdist = length(positionWorld.sub(cameraPosition));
  const near = smoothstep(40.0, 10.0, gdist);
  const gn = texture(grain.normal, p.div(0.19)).xyz.mul(2).sub(1);
  const gb = texture(grain.normal, p.mul(vec2(1 / 1.3, 1 / 3.4)).add(stripe.mul(0.37))).xyz.mul(2).sub(1);
  const gc = texture(grain.normal, p.div(4.1).add(vec2(0.53, 0.21))).xyz.mul(2).sub(1);
  const nx = gn.x.mul(0.6).add(gb.x.mul(near).mul(0.9)).add(gc.x.mul(0.35)).add(lay.mul(0.08));
  const ny = gn.y.mul(0.6).add(gb.y.mul(near).mul(0.5)).add(gc.y.mul(0.35));
  grassMat.normalNode = transformNormalToView(vec3(nx, ny, gn.z).normalize());
  const grass = new Mesh(grassGeo, grassMat);
  grass.name = 'track:grass';
  grass.receiveShadow = true;
  group.add(grass);

  return {
    group,
    inner,
    outer,
    wetness,
    dispose() {
      geo.dispose();
      mat.dispose();
      kerbGeo.dispose();
      kerbMat.dispose();
      grassGeo.dispose();
      grassMat.dispose();
    },
  };
}
