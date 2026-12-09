// Procedural TSL materials for the throwing venues. Geometry built by the kit carries
// uv = local xy in metres (ground, circles, aprons), so every pattern below is in metres
// and the shared noise texture supplies mipmapped detail. All nodes used here exist on
// both the WebGPU and the WebGL2 backends; the soft-particle depth fade is WebGPU only.
import {
  AddEquation,
  Color,
  CustomBlending,
  DoubleSide,
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  type Node,
  OneFactor,
  type SpriteNodeMaterial,
  Vector3,
} from 'three/webgpu';
import {
  Discard,
  Fn,
  If,
  abs,
  atan,
  attribute,
  cross,
  modelWorldMatrix,
  positionLocal,
  varying,
  bumpMap,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  dot,
  exp,
  float,
  fract,
  fwidth,
  length,
  max,
  min,
  mix,
  normalize,
  positionWorld,
  pow,
  sign,
  smoothstep,
  sqrt,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  vertexColor,
} from 'three/tsl';
import { softParticles } from 'three/examples/jsm/tsl/utils/SoftParticles.js';
import { noiseTexture } from './noise';

/** sRGB hex -> linear working-space vec3 constant */
function rgb(hex: string): Node<'vec3'> {
  const c = new Color(hex);
  return vec3(c.r, c.g, c.b);
}

function noise(scale: number) {
  return texture(noiseTexture(), uv().mul(1 / scale));
}

/**
 * Additive FX blending that leaves the post pipeline's G-buffers alone: colour is added
 * One/One while the output alpha (opacity) is 0, so MRT normal/material/velocity outputs
 * blended by alpha receive nothing. Fog is off: an additive glow must not add haze colour.
 */
export function fxAdditive<T extends MeshBasicNodeMaterial | SpriteNodeMaterial>(m: T): T {
  m.transparent = true;
  m.blending = CustomBlending;
  m.blendSrc = OneFactor;
  m.blendDst = OneFactor;
  m.blendEquation = AddEquation;
  m.opacity = 0;
  m.depthWrite = false;
  m.fog = false;
  return m;
}

// ---------------------------------------------------------------------------
// Grass (fallback ground when no venue infield is present): soft mown stripes whose
// light/dark sense flips with the view direction (blades lean along the mowing
// direction), desaturated night turf, dew sheen, detail that settles to its mean at
// distance so the far field does not mottle.

export interface GrassOptions {
  /** stripe width (m) */
  stripe?: number;
  /** stripe offset along y (m), so stripes line up with the lanes */
  offset?: number;
}

export function grassMaterial(opts: GrassOptions = {}): MeshStandardNodeMaterial {
  const w = opts.stripe ?? 5.5;
  const off = opts.offset ?? 0;
  const p = uv();
  const phase = fract(p.y.sub(off).div(w * 2));
  const tri = abs(phase.sub(0.5)).mul(2); // 1 at one stripe's centre, 0 at the other's
  const stripe = smoothstep(0.35, 0.65, tri);
  // blades lean along +x on one stripe, -x on the next: seen from +x the first is dark
  const view = normalize(cameraPosition.xy.sub(positionWorld.xy).add(vec2(1e-4, 0)));
  const lean = stripe.mul(2).sub(1);
  const s = sign(lean).mul(abs(lean).pow(0.6)).mul(dot(view, vec2(1, 0)));
  const sheen = mix(float(0.84), float(1.16), s.mul(0.5).add(0.5));
  // footprint in metres per pixel: fade fine detail to its mean past ~25 m
  const fp = length(fwidth(p));
  const far = smoothstep(0.012, 0.06, fp);
  const big = noise(55).r;
  const mid = noise(9).a;
  const clump = mix(noise(2.3).a, float(0.5), far);
  const fine = mix(noise(0.22).g, float(0.5), far);
  const blades = mix(noise(0.07).g, float(0.5), far);
  const dark = rgb('#22401e');
  const light = rgb('#2b4e25');
  const dry = rgb('#5d6436');
  let col: Node<'vec3'> = mix(dark, light, stripe.mul(0.5).add(0.25));
  col = col.mul(big.mul(0.22).add(0.89)).mul(mid.mul(0.14).add(0.93));
  col = mix(col, dry, smoothstep(0.45, 0.2, clump).mul(0.12));
  col = col.mul(fine.mul(0.24).add(0.88)).mul(blades.mul(0.16).add(0.92)).mul(sheen);
  const dew = smoothstep(0.42, 0.7, noise(14).r);
  const m = new MeshStandardNodeMaterial();
  m.colorNode = col;
  m.roughnessNode = mix(float(0.8), float(0.6), stripe).sub(dew.mul(0.15)).sub(fine.mul(0.05));
  m.metalnessNode = float(0);
  m.normalNode = bumpMap(fine.mul(0.6).add(blades.mul(0.5)).add(clump.mul(0.2)), float(0.6).mul(float(1).sub(far)));
  m.name = 'throws-grass';
  return m;
}

/** A floodlight pool on the turf: centre (world xy, m), radius sigma (m) and strength. */
export interface TurfPool {
  x: number;
  y: number;
  sigma: number;
  amp: number;
}

/**
 * Pool that follows the featured throwing area (the director's subject): world xy in x/y and
 * strength in z (0 = off). Written by the scene every frame.
 */
export const featuredPool = uniform(new Vector3(0, 0, 0));

/**
 * Night turf over a venue's whole infield (opaque; drawn on the venue's own infield geometry,
 * which it replaces in the throws). Floodlit, desaturated mown grass:
 *  - albedo ~#1c3a1a..#24461f with metre-scale wear under 5% and no blotches past ~8 m;
 *  - mowing stripes along x in world space (5.5 m, the venue's period and phase) shown only as
 *    a view-dependent sheen (blades lean one way on a stripe, the other way on the next);
 *  - floodlight pools: soft gaussian pools (fixed `pools` plus one on the featured throwing
 *    area) between darker gaps, ~2x luminance between a pool centre and a gap;
 *  - up close, blade grain and 5-10 cm clumps in the albedo and the normal, faded out with the
 *    pixel footprint so the far field neither shimmers nor mottles;
 *  - a dew sheen (lower roughness in broad patches) that picks up the backlight.
 */
export function nightTurfMaterial(pools: TurfPool[], stripe = 5.5, holes: TurfHoles | null = null): MeshPhysicalNodeMaterial {
  const p = positionWorld.xy;
  const fp = length(fwidth(p));
  const near = float(1).sub(smoothstep(0.004, 0.022, fp));
  const mid = float(1).sub(smoothstep(0.02, 0.09, fp));
  const t = (sx: number, sy = sx) => texture(noiseTexture(), p.mul(vec2(1 / sx, 1 / sy)));
  // blade grain: streaks ~4 cm long along the mowing direction (x), ~1 cm across
  const blade = t(2.4, 0.6).g.mul(0.6).add(t(1.7, 0.45).g.mul(0.4));
  const clump = t(1.6).b; // cellular, ~10 cm
  const tuft = t(0.9).a; // ~6 cm
  const wear = t(7).a; // ~45 cm, kept faint
  const big = t(120).r; // ~30 m patches
  const dewN = t(40).r;
  // mown stripes along x (bands alternate in y), the venue's period and phase
  const tri = abs(fract(p.y.div(stripe * 2)).sub(0.5)).mul(2);
  const lean = smoothstep(0.3, 0.7, tri).mul(2).sub(1);
  const view = normalize(cameraPosition.xy.sub(p).add(vec2(1e-4, 0)));
  const sheen = lean.mul(dot(view, vec2(1, 0))).mul(0.12).add(1);
  // floodlight pools
  let pool: Node<'float'> = float(0);
  for (const q of pools) {
    const d = p.sub(vec2(q.x, q.y));
    pool = pool.add(float(q.amp).mul(exp(dot(d, d).mul(-1 / (q.sigma * q.sigma)))));
  }
  const fd = p.sub(featuredPool.xy);
  pool = pool.add(featuredPool.z.mul(exp(dot(fd, fd).mul(-1 / (11 * 11)))));
  const light = float(0.34).add(min(pool, float(1.15)).mul(0.66));
  let col: Node<'vec3'> = mix(rgb('#17301a'), rgb('#1f3f1c'), smoothstep(0.25, 0.75, big));
  col = col.mul(wear.sub(0.5).mul(mix(float(0.06), float(0.03), float(1).sub(mid))).add(1));
  // near: grain and clumps (a dry tip here and there), gone by ~8 m
  const grain = blade.mul(0.26).add(0.87).mul(clump.mul(0.14).add(0.93)).mul(tuft.mul(0.1).add(0.95));
  col = col.mul(mix(float(1), grain, near));
  col = mix(col, rgb('#3d4a24'), smoothstep(0.78, 0.95, blade).mul(near).mul(0.25));
  const m = new MeshPhysicalNodeMaterial();
  m.colorNode = col.mul(sheen).mul(light);
  // turf reflects little: half the default dielectric specular, so the far field keeps its
  // colour at grazing angles instead of mirroring the lit stands as grey
  m.specularIntensityNode = float(0.55);
  const dew = smoothstep(0.35, 0.75, dewN);
  m.roughnessNode = float(0.82).sub(dew.mul(0.2)).sub(lean.mul(0.03)).add(blade.sub(0.5).mul(0.1).mul(near));
  m.metalnessNode = float(0);
  m.normalNode = bumpMap(blade.mul(0.6).add(clump.mul(0.25)).add(tuft.mul(0.15)), near.mul(0.45));
  // the turf never pulls itself forward: the throwing areas sit 1-2 cm above it, and inside
  // them the turf is cut away so no depth precision at any distance can show grass there
  m.polygonOffset = true;
  m.polygonOffsetFactor = 1;
  m.polygonOffsetUnits = 1;
  if (holes) {
    const pitch = holes.n > 1 && Math.abs(holes.pitch) > 1e-6 ? holes.pitch : 1;
    const k = clamp(p.y.sub(holes.y0).div(pitch).round(), 0, Math.max(0, holes.n - 1));
    const q = vec2(p.x, p.y.sub(k.mul(pitch).add(holes.y0)));
    const inside =
      holes.kind === 'circle'
        ? length(q).lessThan(holes.r)
        : q.x.greaterThan(holes.x0).and(q.x.lessThan(holes.x1)).and(abs(q.y).lessThan(holes.r));
    m.colorNode = Fn(() => {
      If(inside, () => {
        Discard();
      });
      return col.mul(sheen).mul(light);
    })();
  }
  m.name = 'throws-night-turf';
  return m;
}

/**
 * Throwing areas cut out of the night turf: lane origins at y0 + k * pitch (k < n); a circle
 * of radius r around each (the apron), or the runway rectangle x0..x1, |y| < r.
 */
export interface TurfHoles {
  kind: 'circle' | 'runway';
  y0: number;
  pitch: number;
  n: number;
  r: number;
  x0: number;
  x1: number;
}

// ---------------------------------------------------------------------------
// Polyurethane / EPDM surface for the javelin runway and circle aprons: rubber granules
// with a fine bump, a faint lighter wear lane where athletes run (uv.x along the runway),
// and an even, soft clear-coat sheen (a thin dew film) so the floodlights lay broad
// highlights instead of hot spots or blotches.

export function syntheticMaterial(hex = '#8c3424'): MeshPhysicalNodeMaterial {
  const grain = noise(0.05).g; // ~1 mm granules
  const grain2 = noise(0.18).g; // ~3 mm clusters
  const big = noise(24).r;
  const base = rgb(hex);
  const speck = smoothstep(0.7, 0.86, grain);
  let col: Node<'vec3'> = base.mul(grain.mul(0.16).add(0.91)).mul(grain2.mul(0.1).add(0.95)).mul(big.mul(0.06).add(0.97));
  // EPDM flecks: a few lighter and a few black granules
  col = mix(col, rgb('#c98a72'), speck.mul(0.14));
  col = mix(col, rgb('#2a1714'), smoothstep(0.24, 0.12, grain).mul(0.25));
  const m = new MeshPhysicalNodeMaterial({ metalness: 0 });
  m.colorNode = col;
  m.roughnessNode = float(0.64).add(grain.mul(0.12)).sub(big.mul(0.05));
  m.clearcoatNode = float(0.12);
  m.clearcoatRoughnessNode = float(0.46).add(big.mul(0.08));
  m.normalNode = bumpMap(grain.mul(0.65).add(grain2.mul(0.35)), float(0.4));
  m.name = 'throws-synthetic';
  return m;
}

// ---------------------------------------------------------------------------
// Trowelled concrete throwing surface (circle-local uv): fine broom grain, sparse aggregate,
// a darker polished pivot ring of shoe rubber with tangential spin marks, chalk toward the
// front, and a dark joint where the slab meets the raised rim. Matte: the pivot ring is the
// only part that catches a soft sheen.

export function concreteMaterial(radius: number): MeshPhysicalNodeMaterial {
  const p = uv();
  const r = length(p).div(radius);
  const broom = texture(noiseTexture(), p.mul(vec2(0.18, 1.8))).g; // ~1 cm streaks along x
  const agg = noise(0.3).b; // cellular, ~2 cm stones
  const pores = noise(0.035).g;
  const mid = noise(0.9).a;
  const big = noise(6).r;
  const stones = smoothstep(0.22, 0.08, agg);
  const base = rgb('#6a6964');
  let col: Node<'vec3'> = base.mul(big.mul(0.1).add(0.95)).mul(broom.mul(0.12).add(0.94)).mul(mid.mul(0.08).add(0.96));
  col = mix(col, rgb('#8d8a82'), stones.mul(0.22));
  col = mix(col, rgb('#4b4a47'), smoothstep(0.62, 0.86, pores).mul(0.35));
  // pivot ring: shoe rubber darkens and polishes the middle radius
  const scuff = smoothstep(0.12, 0.42, r).mul(smoothstep(0.96, 0.62, r)).mul(mid.mul(0.5).add(0.5));
  col = mix(col, rgb('#3a3936'), scuff.mul(0.42));
  // spin marks: thin tangential rubber streaks left by the turns (polar, seamless in angle)
  const theta = atan(p.y, p.x).div(Math.PI * 2).add(0.5);
  const polar = vec2(theta.mul(3), r.mul(radius).mul(2.4));
  const streak = texture(noiseTexture(), polar).a;
  const streak2 = texture(noiseTexture(), polar.mul(vec2(2, 2.6)).add(0.37)).a;
  const spin = smoothstep(0.58, 0.8, streak.mul(0.6).add(streak2.mul(0.4))).mul(smoothstep(0.12, 0.35, r)).mul(smoothstep(0.98, 0.7, r));
  col = mix(col, rgb('#2c2b29'), spin.mul(0.5));
  const chalk = smoothstep(0.4, 0.95, p.x.div(radius)).mul(smoothstep(0.45, 0.75, noise(3).r)).mul(0.16);
  col = mix(col, rgb('#d8d5cc'), chalk);
  // contact shadow and joint where the slab meets the raised rim (the slab sits ~1 cm low)
  const joint = smoothstep(0.9, 0.997, r);
  col = col.mul(mix(float(1), float(0.42), joint.mul(joint)));
  const m = new MeshPhysicalNodeMaterial({ metalness: 0 });
  m.colorNode = col;
  m.roughnessNode = float(0.82).sub(scuff.mul(0.26)).add(stones.mul(0.05)).add(broom.mul(0.05)).sub(chalk.mul(0.0));
  m.clearcoatNode = scuff.mul(0.18);
  m.clearcoatRoughnessNode = float(0.42);
  m.normalNode = bumpMap(broom.mul(0.55).add(agg.oneMinus().mul(0.3)).add(pores.mul(0.4)), float(0.35));
  m.name = 'throws-concrete';
  return m;
}

/** Soft contact shadow ring on the ground around an apron edge (uv.y = 0 inner, 1 outer). */
export function contactShadowMaterial(strength = 0.42): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
  m.colorNode = vec3(0, 0, 0);
  m.opacityNode = pow(float(1).sub(uv().y), float(2.2)).mul(strength);
  m.polygonOffset = true;
  m.polygonOffsetFactor = -1;
  m.polygonOffsetUnits = -1;
  m.name = 'throws-contact';
  return m;
}

// ---------------------------------------------------------------------------
// Line paint: vertex rgba (alpha encodes line strength), worn by noise. Albedo stays
// below pure white so floodlit lines read as paint on turf, not as emissive strips.

/**
 * World size of one screen pixel at unit view distance (2 tan(fov/2) / viewport height in
 * device pixels). The scene writes it every frame; line shaders use it to keep strips at a
 * minimum on-screen width.
 */
export const pixelScale = uniform(0.0012);

/**
 * Widens a ribbon (attribute `line`, see RibbonBuilder) in the vertex stage so it is never
 * thinner than `minPx` screen pixels, accounting for foreshortening of ground lines seen at
 * a grazing angle. Returns the coverage kept (true width / drawn width, 0..1) and the view
 * distance, both as varyings, so the fragment stage can fade a widened line instead of
 * letting it break up into dotted fragments.
 */
export function widenLine(m: { positionNode: Node | null }, minPx: number): { coverage: Node<'float'>; dist: Node<'float'>; kind: Node<'float'> } {
  const L = attribute<'vec4'>('line', 'vec4');
  const halfW = max(L.z, float(1e-5));
  const offset = vec3(L.x, L.y, 0).mul(halfW);
  const centre = positionLocal.sub(offset);
  // world-space centre and half-width vector (any mesh transform)
  const centreW = modelWorldMatrix.mul(vec4(centre, 1)).xyz;
  const offW = modelWorldMatrix.mul(vec4(offset, 0)).xyz;
  const halfWW = max(length(offW), float(1e-6));
  const toCam = cameraPosition.sub(centreW);
  const dist = max(length(toCam), float(0.05));
  const fore = clamp(length(cross(offW.div(halfWW), toCam.div(dist))), 0.06, 1);
  const want = pixelScale.mul(dist).mul(minPx * 0.5).div(fore);
  const k = clamp(want.div(halfWW), 1, 24);
  m.positionNode = centre.add(offset.mul(k));
  return { coverage: varying(float(1).div(k)), dist: varying(dist), kind: varying(L.w) };
}

/**
 * Line paint: vertex rgba (alpha encodes line strength), worn by noise, widened to at least
 * ~1.4 px with its alpha scaled by the coverage it lost and an analytic 1 px edge, so far
 * arcs fade evenly instead of aliasing. Minor (1 m) lines fade out past ~18-30 m from the
 * lens. `level` (0..1) scales the whole layer (per-lane emphasis). Albedo stays below pure
 * white so floodlit lines read as paint on turf, not as emissive strips.
 */
export function paintMaterial(level: Node<'float'> | null = null): MeshStandardNodeMaterial {
  const wear = noise(0.4).a;
  const grain = noise(0.06).g;
  const vc = vertexColor();
  const m = new MeshStandardNodeMaterial({ transparent: true, depthWrite: false });
  m.vertexColors = true;
  const w = widenLine(m, 1.4);
  const v = uv().y;
  const edge = clamp(min(v, float(1).sub(v)).div(max(fwidth(v), 1e-4)).mul(1.1), 0, 1);
  const minorFade = mix(float(1), float(1).sub(smoothstep(16, 30, w.dist)).mul(smoothstep(0.25, 0.6, w.coverage)), w.kind);
  m.colorNode = vc.rgb.mul(grain.mul(0.14).add(0.6));
  let a: Node<'float'> = vc.a.mul(smoothstep(0.08, 0.4, wear).mul(0.3).add(0.7)).mul(w.coverage.pow(0.85)).mul(edge).mul(minorFade);
  if (level) a = a.mul(level);
  m.opacityNode = clamp(a, 0, 1);
  m.roughnessNode = float(0.72);
  m.polygonOffset = true;
  m.polygonOffsetFactor = -2;
  m.polygonOffsetUnits = -2;
  m.name = 'throws-paint';
  return m;
}

// ---------------------------------------------------------------------------
// Rope netting: diamond mesh with anti-aliased rope coverage that resolves to an even
// translucent veil at distance (no moire), slightly lit rope colour.

export function netMaterial(cell = 0.045, rope = 0.0042): MeshStandardNodeMaterial {
  const p = uv(); // u along the panel, v up (metres)
  const a = p.x.add(p.y).div(cell);
  const b = p.x.sub(p.y).div(cell);
  const lineCov = (q: Node<'float'>) => {
    const d = abs(fract(q.add(0.5)).sub(0.5)); // 0 on a rope
    const fw = max(fwidth(q), float(1e-4));
    const half = float(rope / cell / 2);
    const aa = float(1).sub(smoothstep(half.sub(fw), half.add(fw), d));
    // when a cell shrinks below ~2 px the coverage converges to rope/cell
    const avg = half.mul(2).mul(1.3);
    return mix(aa, avg, smoothstep(0.25, 0.6, fw));
  };
  const ca = lineCov(a);
  const cb = lineCov(b);
  const cov = float(1).sub(float(1).sub(ca).mul(float(1).sub(cb)));
  const m = new MeshStandardNodeMaterial({ transparent: true, side: DoubleSide, depthWrite: false });
  m.colorNode = rgb('#3a4047').mul(noise(0.5).a.mul(0.3).add(0.85));
  m.opacityNode = clamp(cov.mul(0.95), 0, 1).mul(float(1).sub(sightBlock().mul(0.85)));
  m.roughnessNode = float(0.55);
  m.alphaTest = 0.02;
  m.name = 'throws-net';
  return m;
}

// ---------------------------------------------------------------------------
// Metals and coatings for cages, equipment details.

export function powderCoat(hex = '#1e2329', roughness = 0.42): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial();
  const grain = texture(noiseTexture(), uv().mul(vec2(3, 40))).g;
  m.colorNode = rgb(hex).mul(grain.mul(0.1).add(0.95));
  m.roughnessNode = float(roughness).add(grain.mul(0.08));
  m.metalnessNode = float(0.55);
  m.name = 'throws-powdercoat';
  return m;
}

/** Hot-dip galvanised steel for cage posts: spangled grey that catches the floodlights. */
/**
 * Sight line through the cage. Broadcast rigs sit outside the cage, so a post or a net panel
 * can stand between the lens and the athlete. Cage fragments that project, from the camera,
 * into a box around the subject (at the subject's depth, and only in front of it) open up:
 * posts are alpha-hashed, the net thins out. The scene writes `target` (subject pelvis),
 * `half` (box half-width) and `on` each frame.
 */
export const sight = { target: uniform(new Vector3(0, 0, -50)), half: uniform(0.75), on: uniform(0) };

/** 1 where a cage fragment covers the subject (see `sight`), else 0. */
export function sightBlock(): Node<'float'> {
  const c = cameraPosition;
  const s = sight.target;
  const hv = s.xy.sub(c.xy);
  const ds = length(hv);
  const f = hv.div(max(ds, float(1e-3)));
  const rel = positionWorld.sub(c);
  const dp = max(dot(rel.xy, f), float(0.02));
  const proj = c.add(rel.mul(ds.div(dp)));
  const lat = abs(dot(proj.xy.sub(s.xy), vec2(f.y.negate(), f.x)));
  const box = float(1)
    .sub(smoothstep(sight.half, sight.half.add(0.35), lat))
    .mul(smoothstep(-0.6, -0.25, proj.z))
    .mul(float(1).sub(smoothstep(2.1, 2.6, proj.z)));
  const front = float(1).sub(smoothstep(ds.sub(1.0), ds.sub(0.45), dp));
  return box.mul(front).mul(sight.on).mul(smoothstep(1.5, 3, ds));
}

export function galvanised(see = false): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial();
  const span = texture(noiseTexture(), uv().mul(vec2(2.2, 7))).b;
  const streak = texture(noiseTexture(), uv().mul(vec2(0.4, 22))).g;
  m.colorNode = rgb('#a7adb3').mul(span.mul(0.16).add(0.86)).mul(streak.mul(0.1).add(0.95));
  m.roughnessNode = float(0.3).add(span.mul(0.16)).add(streak.mul(0.06));
  m.metalnessNode = float(0.85);
  if (see) {
    m.alphaHash = true;
    m.opacityNode = float(1).sub(sightBlock().mul(0.9));
  }
  m.name = 'throws-galvanised';
  return m;
}

export function whitePaintedSteel(): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ color: new Color('#e9e9e4'), roughness: 0.34, metalness: 0.05 });
  m.clearcoat = 0.4;
  m.clearcoatRoughness = 0.15;
  m.name = 'throws-white-steel';
  return m;
}

// ---------------------------------------------------------------------------
// Landing divot: torn turf and wet soil, elongated along the flight (uv in [-1, 1]).

export function divotMaterial(): MeshStandardNodeMaterial {
  const p = uv().mul(2).sub(1);
  const n1 = texture(noiseTexture(), uv().mul(1.7)).a;
  const n2 = texture(noiseTexture(), uv().mul(5.3)).g;
  const r = length(p).add(n1.sub(0.5).mul(0.45)).add(n2.sub(0.5).mul(0.12));
  const hole = smoothstep(0.62, 0.36, r);
  const lip = smoothstep(0.95, 0.62, r).sub(hole);
  const soil = rgb('#2a1d13').mul(n2.mul(0.4).add(0.6));
  const turf = rgb('#3e4a22').mul(n1.mul(0.4).add(0.8));
  const m = new MeshStandardNodeMaterial({ transparent: true, depthWrite: false });
  m.colorNode = mix(turf, soil, clamp(hole.add(lip.mul(0.45)), 0, 1));
  m.opacityNode = clamp(hole.add(lip.mul(0.9)), 0, 1);
  m.roughnessNode = mix(float(0.92), float(0.48), hole);
  m.normalNode = bumpMap(lip.mul(0.8).sub(hole.mul(0.6)).add(n2.mul(0.3)), float(2.0));
  m.polygonOffset = true;
  m.polygonOffsetFactor = -4;
  m.polygonOffsetUnits = -4;
  m.name = 'throws-divot';
  return m;
}

// ---------------------------------------------------------------------------
// Emissive FX. Colours are HDR (levels of 4-6 on the hot parts) so the venue bloom
// catches them; everything here blends additively and stays out of the G-buffers.

/** Flight trail ribbon: vertex rgba (a = heat), uv.y across, hot core. */
export function trailMaterial(emphasis: Node<'float'> | null = null): MeshBasicNodeMaterial {
  const vc = vertexColor();
  const across = abs(uv().y.mul(2).sub(1));
  const profile = pow(float(1).sub(across), float(1.3));
  const core = smoothstep(0.55, 0.0, across);
  // heat = vertex alpha: the head (~1) runs at HDR ~6 so the bloom catches it; the persistent
  // comparison line (~0.4) stays a clear, unbloomed team-colour stroke
  const heat = vc.a;
  let level: Node<'float'> = heat.mul(heat).mul(4.4).add(heat.mul(0.7));
  if (emphasis) level = level.mul(emphasis);
  const m = fxAdditive(new MeshBasicNodeMaterial({ side: DoubleSide }));
  m.vertexColors = true;
  m.colorNode = mix(vc.rgb, vec3(1.0, 0.97, 0.92), core.mul(heat).mul(0.55)).mul(profile).mul(level);
  m.name = 'throws-trail';
  return m;
}

/**
 * Glowing ground graphic (measurement line, marker ring): uniform colour, vertex alpha,
 * additive, HDR `intensity`. `userData.level` is a uniform (0..1) used to fade it in.
 */
export function glowMaterial(hex: string, intensity = 4.5): MeshBasicNodeMaterial {
  const c = uniform(new Color(hex));
  const level = uniform(1);
  const k = uniform(intensity);
  const vc = vertexColor();
  const across = abs(uv().y.mul(2).sub(1));
  const profile = smoothstep(1.0, 0.25, across);
  const m = fxAdditive(new MeshBasicNodeMaterial({ side: DoubleSide }));
  m.vertexColors = true;
  // at least ~2.5 px wide on screen, dimmed by the coverage the widening added
  const w = widenLine(m, 2.5);
  m.colorNode = mix(c, vec3(1, 1, 1), smoothstep(0.2, 0.0, across).mul(0.12)).mul(profile).mul(vc.a).mul(level).mul(k).mul(w.coverage.pow(0.6));
  m.polygonOffset = true;
  m.polygonOffsetFactor = -6;
  m.polygonOffsetUnits = -6;
  m.userData.level = level;
  m.userData.intensity = k;
  m.userData.color = c;
  m.name = 'throws-glow';
  return m;
}

/**
 * Lit dust puff for instanced camera-facing billboards. The quad carries a spherical
 * normal so the floodlights shade it like a soft volume; two noise lobes drift over the
 * puff's life (`age` 0..1); `fade` is the per-instance opacity. With `soft` (WebGPU) the
 * puff fades where it meets the ground instead of cutting a hard line.
 */
export function dustMaterial(fade: Node<'float'>, age: Node<'float'>, soft: boolean, hex = '#b3a185'): MeshStandardNodeMaterial {
  const q = uv().mul(2).sub(1);
  const drift = vec2(age.mul(0.35), age.mul(-0.22));
  const n = texture(noiseTexture(), uv().mul(0.9).add(drift)).a;
  const n2 = texture(noiseTexture(), uv().mul(2.1).sub(drift.mul(1.7)).add(age.mul(0.13))).r;
  const r = length(q).add(n.sub(0.5).mul(0.55)).add(n2.sub(0.5).mul(0.25));
  // the noise lobes never reach the quad border: a radial window keeps the billboard edge invisible
  const body = smoothstep(1.0, 0.15, r).mul(smoothstep(0.98, 0.55, length(q)));
  const rr = min(dot(q, q), float(0.96));
  const m = new MeshStandardNodeMaterial({ transparent: true, depthWrite: false });
  m.colorNode = rgb(hex).mul(n.mul(0.3).add(0.8));
  // light scattered inside the dust: a dim self-lit term so the shadowed side is not black
  m.emissiveNode = rgb(hex).mul(0.3);
  m.roughnessNode = float(1);
  m.metalnessNode = float(0);
  // view-space normal of a sphere seen through the billboard (normals are softened so the
  // puff wraps light rather than shading like a hard ball)
  // lean the normals toward world up: the floodlights are high, so the dust is lit on top
  const upView = cameraViewMatrix.mul(vec4(0, 0, 1, 0)).xyz;
  m.normalNode = normalize(vec3(q.x.mul(0.6), q.y.mul(0.6), sqrt(float(1).sub(rr))).add(upView.mul(0.9)));
  let alpha: Node<'float'> = clamp(body.mul(fade).mul(min(n.mul(1.5).add(n2.mul(0.3)), float(1))), 0, 1);
  if (soft) alpha = softParticles({ opacity: alpha, distance: 0.25, contrast: 1.6 });
  m.opacityNode = alpha;
  m.name = 'throws-dust';
  return m;
}
