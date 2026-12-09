// Surfaces for the indoor and outdoor venue kits: wet pool-deck tiles, glazing, velodrome
// boards (Siberian-pine planks with the côte d'azur, measurement, sprinter and stayer lines),
// sport floor, open water and tree foliage. All procedural TSL.
import { Color, DoubleSide, MeshPhysicalNodeMaterial, MeshStandardNodeMaterial } from 'three/webgpu';
import {
  abs,
  dot,
  float,
  fract,
  max,
  mix,
  mx_noise_float,
  mx_noise_vec3,
  normalView,
  normalize,
  positionView,
  positionWorld,
  sin,
  smoothstep,
  step,
  time,
  transformNormalToView,
  uniform,
  uv,
  vec2,
  vec3,
} from 'three/tsl';

type ColorLike = Color | string | number;
const col = (c: ColorLike) => (c instanceof Color ? c.clone() : new Color(c));

export interface TileOptions {
  color?: ColorLike;
  grout?: ColorLike;
  /** tile edge (m) */
  size?: number;
  /** 0..1 standing-water sheen */
  wet?: number;
}

/** Ceramic floor tiles in world XY with grout lines and a wet clear coat (pool decks). */
export function tileMaterial(o: TileOptions = {}): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0, roughness: 0.35 });
  const c = uniform(col(o.color ?? '#d9dde0'));
  const g = uniform(col(o.grout ?? '#8d949a'));
  const s = o.size ?? 0.3;
  const p = positionWorld;
  const f = fract(vec2(p.x, p.y).div(s));
  const edge = max(abs(f.x.sub(0.5)), abs(f.y.sub(0.5)));
  const grout = smoothstep(0.455, 0.475, edge);
  const tileId = vec2(p.x, p.y).div(s).floor();
  const tint = mx_noise_float(vec3(tileId.x, tileId.y, 0.5).mul(0.73)).mul(0.06);
  const puddle = smoothstep(0.35, 0.7, mx_noise_float(p.mul(0.22)).mul(0.5).add(0.5));
  const wet = puddle.mul(o.wet ?? 0.6).add(float(o.wet ?? 0.6).mul(0.3)).clamp(0, 1);
  m.colorNode = mix(c.mul(tint.add(0.97)), g, grout);
  m.roughnessNode = mix(float(0.32), float(0.05), wet).add(grout.mul(0.4));
  m.clearcoatNode = wet.mul(0.9).mul(float(1).sub(grout.mul(0.6)));
  m.clearcoatRoughnessNode = float(0.04);
  return m;
}

export interface GlassOptions {
  tint?: ColorLike;
  frame?: ColorLike;
  /** mullion spacing along uv.x / uv.y (m) */
  paneW?: number;
  paneH?: number;
  /** night sky/city glow seen through the glass */
  glow?: ColorLike;
  glowIntensity?: number;
}

/** Curtain-wall glazing: reflective panes, dark mullions, a faint outside glow. uv in metres. */
export function glassMaterial(o: GlassOptions = {}): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0.0, roughness: 0.04, side: DoubleSide });
  const tint = uniform(col(o.tint ?? '#0b1626'));
  const frame = uniform(col(o.frame ?? '#1b1f25'));
  const glow = uniform(col(o.glow ?? '#1d3150'));
  const pw = o.paneW ?? 2.4;
  const ph = o.paneH ?? 1.6;
  const f = fract(uv().div(vec2(pw, ph)));
  const e = max(abs(f.x.sub(0.5)).mul(pw), abs(f.y.sub(0.5)).mul(ph));
  const mull = step(float(Math.min(pw, ph) / 2 - 0.07), e);
  const isMull = mull.max(step(float(pw / 2 - 0.07), abs(f.x.sub(0.5)).mul(pw)));
  const vertical = uv().y.div(12).clamp(0, 1);
  m.colorNode = mix(tint, frame, isMull);
  m.metalnessNode = mix(float(0.85), float(0.4), isMull);
  m.roughnessNode = mix(float(0.03), float(0.5), isMull);
  m.emissiveNode = glow.mul(float(o.glowIntensity ?? 0.25)).mul(float(1).sub(isMull)).mul(mix(float(1), float(0.45), vertical));
  return m;
}

export interface BoardsOptions {
  /** banked width (m); uv.y = metres up the banking from the inner edge */
  width: number;
}

/**
 * Velodrome boards: uv.x = metres along, uv.y = metres up from the inner edge. Pine planks
 * with varnish, the blue côte d'azur band, black measurement line, red sprinter's line and
 * blue stayers' line at their real offsets.
 */
export function boardsMaterial(o: BoardsOptions): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0, roughness: 0.38 });
  const u = uv().x;
  const v = uv().y;
  const plank = v.div(0.05).floor();
  const pn = mx_noise_float(vec3(plank.mul(1.7), u.mul(0.08), 0.3)).mul(0.5).add(0.5);
  const grain = mx_noise_float(vec3(u.mul(3.0), v.mul(80.0), 1.1)).mul(0.5).add(0.5);
  const seam = smoothstep(0.46, 0.5, abs(fract(v.div(0.05)).sub(0.5)));
  const butt = smoothstep(0.495, 0.5, abs(fract(u.div(4.0).add(plank.mul(0.37))).sub(0.5)));
  const wood = mix(vec3(0.62, 0.42, 0.24), vec3(0.78, 0.56, 0.33), pn).mul(grain.mul(0.18).add(0.88)).mul(float(1).sub(seam.mul(0.25)).sub(butt.mul(0.3)));
  const band = (a: number, b: number) => step(float(a), v).mul(step(v, float(b)));
  const cote = band(-1, 0.0);
  const azur = vec3(0.08, 0.27, 0.62);
  const black = band(0.2, 0.25);
  const red = band(0.85, 0.9);
  const blue = band(Math.min(o.width - 1.2, 2.5), Math.min(o.width - 1.2, 2.5) + 0.05);
  let c = mix(wood, azur, cote);
  c = mix(c, vec3(0.02, 0.02, 0.02), black);
  c = mix(c, vec3(0.75, 0.06, 0.05), red);
  c = mix(c, vec3(0.1, 0.25, 0.7), blue);
  m.colorNode = c;
  m.roughnessNode = float(0.34).add(grain.mul(0.1));
  m.clearcoatNode = float(0.7);
  m.clearcoatRoughnessNode = float(0.12);
  return m;
}

/** Indoor sport floor (infields, warm-up zones): satin polyurethane, court lines in world XY. */
export function sportFloorMaterial(color: ColorLike = '#24324a', line: ColorLike = '#e9edf2', lineEvery = 6): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0, roughness: 0.3 });
  const c = uniform(col(color));
  const l = uniform(col(line));
  const p = positionWorld;
  const gx = abs(fract(p.x.div(lineEvery)).sub(0.5));
  const gy = abs(fract(p.y.div(lineEvery * 1.6)).sub(0.5));
  const lines = smoothstep(0.494, 0.497, max(gx, gy)).mul(0.6);
  const n = mx_noise_float(p.mul(0.4)).mul(0.5).add(0.5);
  m.colorNode = mix(c.mul(n.mul(0.12).add(0.94)), l, lines);
  m.clearcoatNode = float(0.6);
  m.clearcoatRoughnessNode = float(0.1);
  return m;
}

export interface WaterOptions {
  deep?: ColorLike;
  shallow?: ColorLike;
  /** wave height factor (0 = mirror) */
  chop?: number;
  /** wave scale (1/m) */
  scale?: number;
}

/**
 * Open / pool water: dark transmissive-looking body, near-mirror surface with animated
 * normal perturbation (two noise octaves drifting in different directions). SSR and the
 * captured environment supply the reflections.
 */
export function waterMaterial(o: WaterOptions = {}): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0, roughness: 0.02 });
  const deep = uniform(col(o.deep ?? '#03141c'));
  const shallow = uniform(col(o.shallow ?? '#0d4a5a'));
  const k = o.scale ?? 0.6;
  const p = positionWorld;
  const t = time;
  const n1 = mx_noise_vec3(vec3(p.x.mul(k).add(t.mul(0.12)), p.y.mul(k * 1.3).sub(t.mul(0.08)), t.mul(0.05)));
  const n2 = mx_noise_vec3(vec3(p.x.mul(k * 3.1).sub(t.mul(0.2)), p.y.mul(k * 2.7).add(t.mul(0.17)), t.mul(0.11).add(3)));
  const chop = float(o.chop ?? 0.18);
  const slope = n1.xy.mul(0.7).add(n2.xy.mul(0.3)).mul(chop);
  const nW = normalize(vec3(slope.x.negate(), slope.y.negate(), 1));
  m.normalNode = transformNormalToView(nW);
  const fres = sin(p.x.mul(0.05)).mul(0.5).add(0.5);
  m.colorNode = mix(deep, shallow, fres.mul(0.3));
  m.roughnessNode = float(0.015);
  m.clearcoatNode = float(1);
  m.clearcoatRoughnessNode = float(0.01);
  return m;
}

/** Foliage for instanced trees: dark leaf clumps with noise variation; uses instance colour. */
export function foliageMaterial(base: ColorLike = '#203a1c', o: { rim?: ColorLike } = {}): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ roughness: 0.85, metalness: 0 });
  const c = uniform(col(base));
  const p = positionWorld;
  const n = mx_noise_float(p.mul(1.7)).mul(0.5).add(0.5);
  const n2 = mx_noise_float(p.mul(0.13)).mul(0.5).add(0.5);
  // leaf clumps: a 0.4 m cellular-ish pattern that darkens the gaps between clumps and
  // tears the crown's outline (fragments seen edge-on survive only inside a clump)
  const clump = mx_noise_float(p.mul(2.4)).mul(0.5).add(0.5).mul(0.7).add(mx_noise_float(p.mul(6.1)).mul(0.5).add(0.5).mul(0.3));
  const facing = abs(dot(normalView, normalize(positionView).negate()));
  m.maskNode = clump.add(facing.mul(0.85)).greaterThan(0.58);
  m.colorNode = c.mul(n.mul(0.5).add(0.6)).mul(n2.mul(0.4).add(0.8)).mul(smoothstep(0.25, 0.7, clump).mul(0.6).add(0.4));
  if (o.rim) {
    // thin leaves at the silhouette glow with the low sun behind them
    m.emissiveNode = uniform(col(o.rim)).mul(float(1).sub(facing).pow(3)).mul(smoothstep(0.45, 0.8, clump));
  }
  return m;
}
