// Procedural TSL materials shared by the venue kits (and importable by event scenes):
// concrete, painted steel, wet polyurethane track, mowed grass, LED/emissive panels,
// additive FX. No texture downloads: every pattern is computed in the shader.
import {
  AddEquation,
  Color,
  CustomBlending,
  DoubleSide,
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  OneFactor,
  type SpriteNodeMaterial,
  type Texture,
  Vector3,
} from 'three/webgpu';
import {
  abs,
  atan,
  dot,
  exp,
  float,
  max,
  normalWorld,
  normalize,
  sin,
  fract,
  fwidth,
  mix,
  mx_noise_float,
  positionWorld,
  smoothstep,
  step,
  texture,
  time,
  uniform,
  uv,
  vec2,
  vec3,
} from 'three/tsl';

type ColorLike = Color | string | number;
const col = (c: ColorLike) => (c instanceof Color ? c.clone() : new Color(c));

/** Whether the active post pipeline renders an MRT (FX materials then leave G-buffers alone). */
export const kitFlags = { mrt: false };

/**
 * Additive glow blending that leaves the post G-buffers alone: colour is added One/One,
 * while alpha (opacity) is 0, and the pipeline's MRT scales normal/material/velocity
 * outputs by alpha with material blending, so FX add nothing to those attachments.
 * Works identically without MRT, in env-map captures and in reflection passes.
 */
export function makeAdditive<T extends MeshBasicNodeMaterial | SpriteNodeMaterial>(m: T): T {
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

type AnyNode = ReturnType<typeof vec3>;

/**
 * Floodlight spill on the stands: the banks across the bowl (roof ring, balcony gantries)
 * light every seat row from the field side and above. A cheap analytic irradiance term,
 * added as emission (albedo x spill) by the stand surfaces and the crowd impostors, so the
 * far stand reads as a lit mosaic instead of a black wall with sparkles.
 */
export interface SpillOptions {
  /** the point the stands face (field centre, z = 0) */
  center: Vector3;
  color?: ColorLike;
  /** emission scale on albedo at the front rows (~0.35-0.6 of the field key's diffuse) */
  intensity: number;
  /** height (m) of the top rows: the spill drops ~40 % toward them (further from the banks) */
  zTop?: number;
  /** elevation (0..1) of the incoming light (sin of the angle above the horizon) */
  elevation?: number;
}

/** Irradiance (rgb) a stand surface at P with world normal N receives from the far banks. */
export function standSpill(o: SpillOptions, P: AnyNode = positionWorld as unknown as AnyNode, N: AnyNode = normalWorld as unknown as AnyNode): AnyNode {
  const c = uniform(o.center.clone());
  const k = uniform(o.intensity);
  const tint = uniform(col(o.color ?? '#ffe9d2'));
  const el = o.elevation ?? 0.55;
  const toC = vec2(c.x.sub(P.x), c.y.sub(P.y)).add(vec2(1e-3, 0));
  const hd = normalize(toC);
  const L = normalize(vec3(hd.x.mul(Math.sqrt(1 - el * el)), hd.y.mul(Math.sqrt(1 - el * el)), el));
  const ndl = max(dot(N, L), 0).mul(0.72).add(0.28);
  const fall = float(1).sub(smoothstep(0, o.zTop ?? 40, P.z).mul(0.4));
  // banks are discrete: sections facing a bank are brighter than those between banks
  const ang = atan(toC.y, toC.x);
  const sections = sin(ang.mul(9).add(0.7)).mul(0.1).add(sin(ang.mul(23).add(2.1)).mul(0.05)).add(1);
  return tint.mul(k).mul(ndl).mul(fall).mul(sections) as AnyNode;
}

/** A soft pool of floodlight on the ground: centre, radii (m) and peak (0..1). */
export interface LightPool {
  x: number;
  y: number;
  rx: number;
  ry: number;
  peak?: number;
}

/**
 * Floodlight pools projected on the ground: 1 inside the pools the banks converge on, falling
 * to `floor` in the gaps between them (and toward the far corners). Multiplies albedo.
 */
export function poolMask(pools: LightPool[], floor: number, P: AnyNode = positionWorld as unknown as AnyNode): AnyNode {
  let sum: AnyNode = float(0) as unknown as AnyNode;
  for (const pl of pools) {
    const q = vec2(P.x.sub(pl.x).div(pl.rx), P.y.sub(pl.y).div(pl.ry));
    sum = sum.add(exp(dot(q, q).mul(-1.6)).mul(pl.peak ?? 1)) as AnyNode;
  }
  return float(floor).add(sum.clamp(0, 1).mul(1 - floor)) as unknown as AnyNode;
}

export interface ConcreteOptions {
  color?: ColorLike;
  roughness?: number;
  /** noise frequency (1/m) */
  scale?: number;
  /** 0..1 strength of large-scale staining */
  stain?: number;
  /** floodlight spill from across the bowl (stand surfaces) */
  spill?: SpillOptions;
}

export function concreteMaterial(o: ConcreteOptions = {}): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ roughness: o.roughness ?? 0.86, metalness: 0 });
  const c = uniform(col(o.color ?? '#7d8088'));
  const sc = o.scale ?? 0.35;
  const p = positionWorld;
  const big = mx_noise_float(p.mul(sc * 0.15)).mul(0.5).add(0.5);
  const fine = mx_noise_float(p.mul(sc * 6)).mul(0.5).add(0.5);
  const stain = float(o.stain ?? 0.35);
  const albedo = c.mul(mix(float(1), big.mul(0.55).add(0.6), stain)).mul(fine.mul(0.16).add(0.92));
  m.colorNode = albedo;
  m.roughnessNode = float(o.roughness ?? 0.86).sub(fine.mul(0.08));
  if (o.spill) m.emissiveNode = albedo.mul(standSpill(o.spill));
  return m;
}

export interface SteelOptions {
  color?: ColorLike;
  roughness?: number;
  metalness?: number;
}

export function steelMaterial(o: SteelOptions = {}): MeshStandardNodeMaterial {
  return new MeshStandardNodeMaterial({
    color: col(o.color ?? '#d9dde3'),
    roughness: o.roughness ?? 0.38,
    metalness: o.metalness ?? 0.65,
  });
}

export interface TrackOptions {
  color?: ColorLike;
  lineColor?: ColorLike;
  laneWidth?: number;
  lanes?: number;
  /** 0..1: how much of the surface carries a wet sheen */
  wet?: number;
  /** floodlight pools (albedo falls to `poolFloor` between them) */
  pools?: LightPool[];
  poolFloor?: number;
}

/**
 * Polyurethane track with lane lines (uv.y = metres from the inner edge, uv.x = metres
 * along) and a wet sheen: puddle mask drives low roughness, a clear coat and SSR.
 */
export function trackMaterial(o: TrackOptions = {}): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0, roughness: 0.6 });
  const base = uniform(col(o.color ?? '#a8432c'));
  const line = uniform(col(o.lineColor ?? '#f4f1ea'));
  const lw = o.laneWidth ?? 1.22;
  const lanes = o.lanes ?? 8;
  const d = uv().y;
  const k = d.div(lw).round().clamp(0, lanes);
  const dist = abs(d.sub(k.mul(lw)));
  const lineMask = float(1).sub(smoothstep(0.022, 0.034, dist));
  const p = positionWorld;
  const grainN = mx_noise_float(p.mul(38)).mul(0.5).add(0.5);
  const blotch = mx_noise_float(p.mul(0.35)).mul(0.5).add(0.5);
  // standing water: a few thin streaks along the lanes (6-8 % of the surface), more of them
  // near the inside kerb; the rest of the track a damp satin sheen
  const along = uv().x;
  const sn = mx_noise_float(vec3(along.mul(0.11), d.mul(0.85), float(3.7))).mul(0.5).add(0.5);
  const sn2 = mx_noise_float(vec3(along.mul(0.43), d.mul(2.6), float(9.1))).mul(0.5).add(0.5);
  const kerbBias = smoothstep(3.0, 0.0, d).mul(0.06);
  const puddle = smoothstep(0.76, 0.86, sn.mul(0.8).add(sn2.mul(0.2)).add(kerbBias)).mul(float(1).sub(lineMask.mul(0.6)));
  const wetK = float(o.wet ?? 0.75);
  const wet = puddle.mul(wetK).clamp(0, 1);
  const surf = base.mul(grainN.mul(0.22).add(0.86)).mul(blotch.mul(0.12).add(0.94)).mul(float(1).sub(wet.mul(0.1)));
  let c = mix(surf, line, lineMask);
  if (o.pools?.length) c = c.mul(poolMask(o.pools, o.poolFloor ?? 0.6));
  m.colorNode = c;
  m.roughnessNode = mix(mix(float(0.62), float(0.5), wetK).add(grainN.mul(0.1)), float(0.14), wet);
  m.clearcoatNode = wet.mul(0.45).add(wetK.mul(0.08));
  m.clearcoatRoughnessNode = mix(float(0.35), float(0.06), wet);
  return m;
}

export interface GrassOptions {
  /** mowing stripe width (m) */
  stripe?: number;
  /** stripes run along x (true) or y */
  alongX?: boolean;
  colorA?: ColorLike;
  colorB?: ColorLike;
  /** dew sheen 0..1 */
  dew?: number;
  /** floodlight pools on the turf (albedo falls to `poolFloor` between them) */
  pools?: LightPool[];
  poolFloor?: number;
}

export function grassMaterial(o: GrassOptions = {}): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0 });
  const a = uniform(col(o.colorA ?? '#2f6b2a'));
  const b = uniform(col(o.colorB ?? '#46893a'));
  const w = o.stripe ?? 5;
  const p = positionWorld;
  const coord = o.alongX === false ? p.x : p.y;
  const cross = o.alongX === false ? p.y : p.x;
  const s = step(0.5, fract(coord.div(w)));
  const s2 = step(0.5, fract(cross.div(w * 2.4))).mul(0.25);
  const n1 = mx_noise_float(p.mul(0.25)).mul(0.5).add(0.5);
  const n2 = mx_noise_float(p.mul(5.5)).mul(0.5).add(0.5);
  const n3 = mx_noise_float(p.mul(42)).mul(0.5).add(0.5);
  const base = mix(a, b, s.mul(0.55).add(s2.mul(0.5)).clamp(0, 1));
  // two octaves of hue/value variation (worn, drier and lusher patches)
  const hueN = mx_noise_float(p.mul(0.09).add(vec3(3.1, 7.7, 0))).mul(0.5).add(0.5);
  const tint = mix(vec3(1.06, 0.98, 0.84), vec3(0.92, 1.03, 1.02), hueN);
  let albedo = base.mul(tint).mul(n1.mul(0.25).add(0.82)).mul(n2.mul(0.18).add(0.9)).mul(n3.mul(0.2).add(0.88));
  if (o.pools?.length) {
    // overlapping banks leave a soft patchwork of brighter and dimmer turf (10-30 m blotches)
    const patch = smoothstep(0.2, 0.8, mx_noise_float(p.mul(0.035).add(vec3(11.3, 2.9, 0))).mul(0.5).add(0.5));
    albedo = albedo.mul(poolMask(o.pools, o.poolFloor ?? 0.6)).mul(mix(float(0.8), float(1.05), patch));
  }
  m.colorNode = albedo;
  m.roughnessNode = mix(float(0.78), float(0.6), s).sub(n3.mul(0.06));
  m.sheenNode = vec3(0.12, 0.2, 0.1).mul(float(o.dew ?? 0.6));
  m.sheenRoughnessNode = float(0.45);
  return m;
}

/** Self-lit panel showing a canvas/data texture (LED boards, video screens). */
export function screenMaterial(
  map: Texture,
  opts: { intensity?: number; scrollSpeed?: number; repeatX?: number; scanlines?: boolean } = {},
): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial();
  const k = uniform(opts.intensity ?? 3);
  const speed = opts.scrollSpeed ?? 0;
  const rep = opts.repeatX ?? 1;
  const st = uv().mul(vec2(rep, 1)).add(vec2(time.mul(speed), 0));
  const c = texture(map, st).rgb;
  // LED pixel grid: subtle dark lattice so the panels read as screens up close
  // (faded out once a pixel spans more than ~a third of a line, so far boards do not moire)
  const lineV = uv().y.mul(220);
  const lineFade = smoothstep(0.35, 0.12, fwidth(lineV));
  const grid = opts.scanlines === false ? float(1) : mix(float(1), float(0.82).add(abs(fract(lineV).sub(0.5)).mul(0.36)), lineFade);
  m.colorNode = c.mul(k).mul(grid);
  m.fog = true;
  m.toneMapped = true;
  return m;
}

/** Plain emissive surface (lamp lenses, light strips). */
export function emissiveMaterial(color: ColorLike, intensity: number): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial();
  m.colorNode = uniform(col(color)).mul(intensity);
  return m;
}

/** Base for additive glow FX (beams): double-sided, no depth write, no fog, G-buffer safe. */
export function additiveMaterial(): MeshBasicNodeMaterial {
  const m = makeAdditive(new MeshBasicNodeMaterial());
  m.side = DoubleSide;
  return m;
}
