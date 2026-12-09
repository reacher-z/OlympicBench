// TSL materials shared by the jumps venues (long jump, high jump, pole vault): polyurethane
// runway with a dew sheen, worn line paint, plasticine, painted board, brushed anodised
// aluminium, galvanised steel, rubber, cast iron, coated landing-mat vinyl. Ground surfaces
// are horizontal and axis aligned, so their detail normals are composed directly in world
// space; other surfaces use a box-projected (triplanar, whiteout-blended) detail normal in
// object space. `recessDepth` lets surfaces sunk below the venue turf (sand craters, the
// planting box) win the depth test against it.
import { Color, MeshPhysicalNodeMaterial, MeshStandardNodeMaterial, type Texture } from 'three/webgpu';
import {
  abs,
  cameraFar,
  cameraNear,
  cameraPosition,
  cameraViewMatrix,
  float,
  fract,
  max,
  min,
  mix,
  mx_fractal_noise_float,
  normalLocal,
  normalize,
  positionLocal,
  positionView,
  positionWorld,
  pow,
  select,
  sin,
  smoothstep,
  texture,
  transformNormalToView,
  vec2,
  vec3,
  vec4,
  viewZToPerspectiveDepth,
} from 'three/tsl';
import { type DetailKind, detailTexture } from './textures';

// TSL node typing is loose by design here: nodes are composed generically.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type N = any;

export function linear(hex: string | number): Color {
  return new Color(hex);
}

/** World-space normal -> view space (valid for any model transform). */
export function worldToViewNormal(n: N): N {
  return cameraViewMatrix.mul(vec4(n, 0)).xyz.normalize();
}

/** Detail sample for a horizontal surface, tiled in world meters. */
export function groundDetail(kind: DetailKind, tile: number): N {
  return texture(detailTexture(kind), positionWorld.xy.div(tile));
}

/** World normal of a horizontal surface perturbed by a packed detail normal. */
export function groundNormal(detail: N, strength: N, extraXY: N = null): N {
  const t = detail.xyz.mul(2).sub(1);
  let xy = t.xy.mul(strength);
  if (extraXY) xy = xy.add(extraXY);
  return normalize(vec3(xy, t.z));
}

/** Low-frequency world noise in roughly [-1, 1] for large-scale tone variation. */
export function broadNoise(scale: number, seed = 0): N {
  return mx_fractal_noise_float(vec3(positionWorld.xy.mul(scale), float(seed)), 3, 2, 0.5);
}

export interface TrackOptions {
  tile?: number;
  strength?: number;
  roughness?: number;
  /** lane-local x range with spike scuffing (take-off zone) */
  scuff?: [number, number];
  /** clear-coat weight of the dew film */
  dew?: number;
  /** clear-coat roughness of the dew film (lower = sharper floodlight streaks) */
  wetRough?: number;
}

/**
 * Polyurethane runway under a night final's dew: EPDM granules, broad tonal patches, spike
 * scuffs in the take-off zone, and soft damp patches (about a third of the surface).
 * Inside a patch the granules darken and a near-mirror clear coat carries small, sharp,
 * stretched floodlight highlights; between patches the surface stays matte.
 * The environment's share of the reflection is turned down by the scene (`userData.wetEnv`)
 * so the patches never turn into milky sky reflections.
 */
export function trackMaterial(color: string | Color, opts: TrackOptions = {}): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial();
  const base = new Color(color);
  const d = groundDetail('track', opts.tile ?? 0.26);
  const big = broadNoise(0.3, 3);
  const mid = broadNoise(1.4, 4);
  const fine = broadNoise(6.0, 5);
  let col: N = vec3(base.r, base.g, base.b).mul(d.a.mul(1.5)).mul(big.mul(0.09).add(1)).mul(mid.mul(0.05).add(1));
  let rough: N = float(opts.roughness ?? 0.66).sub(d.a.sub(0.5).mul(0.2)).add(big.mul(0.07)).add(mid.mul(0.05));
  if (opts.scuff) {
    const [a, b] = opts.scuff;
    const lx = positionLocal.x;
    const zone = smoothstep(a, a + 0.6, lx).mul(float(1).sub(smoothstep(b - 0.1, b + 0.05, lx)));
    const spikes = smoothstep(0.42, 0.7, mx_fractal_noise_float(vec3(positionWorld.xy.mul(vec2(26, 60)), 11), 2, 2, 0.5));
    const k = zone.mul(spikes).mul(0.45);
    col = col.mul(float(1).sub(k));
    rough = rough.sub(zone.mul(0.08));
  }
  // wet patches: sharp-edged puddles of dew in the low spots (about a third of the surface),
  // a ragged edge from the fine noise, granule tops breaking through near the edges
  const dew = opts.dew ?? 0.15;
  const field: N = big.mul(0.9).add(mid.mul(0.3)).add(fine.mul(0.03));
  const wet: N = smoothstep(0.02, 0.3, field).mul(dew > 0 ? 1 : 0);
  const darker = mix(float(1), float(0.86), wet);
  m.colorNode = col.mul(darker);
  m.roughnessNode = mix(rough, float(0.4), wet);
  m.metalnessNode = float(0);
  m.normalNode = worldToViewNormal(groundNormal(d, mix(float(opts.strength ?? 1.0), float(0.5), wet)));
  m.clearcoatNode = wet.mul(wet).mul(Math.min(1, dew * 0.8));
  m.clearcoatRoughnessNode = float(opts.wetRough ?? 0.08);
  // matte polyurethane granules: half the plain dielectric sheen, no milky veil at grazing
  m.specularIntensityNode = float(0.5);
  m.userData.wetEnv = 0.2;
  m.name = 'jumps:track';
  return m;
}

export function paintMaterial(color: string | Color, under: string | Color, opts: { wear?: number; tile?: number } = {}): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial();
  const c = new Color(color);
  const u = new Color(under);
  const d = groundDetail('track', opts.tile ?? 0.28);
  const wearN = mx_fractal_noise_float(vec3(positionWorld.xy.mul(9), 7), 3, 2, 0.5);
  const wear = opts.wear ?? 0.06;
  const cover = smoothstep(-0.62 + wear, -0.4 + wear, wearN.add(d.a.sub(0.5).mul(0.5)));
  const paint = vec3(c.r, c.g, c.b).mul(d.a.mul(0.18).add(0.86));
  const bare = vec3(u.r, u.g, u.b).mul(d.a.mul(1.55));
  m.colorNode = mix(bare, paint, cover);
  m.roughnessNode = mix(float(0.75), float(0.5), cover);
  m.normalNode = worldToViewNormal(groundNormal(d, mix(float(1.0), float(0.45), cover)));
  m.polygonOffset = true;
  m.polygonOffsetFactor = -2;
  m.polygonOffsetUnits = -2;
  m.name = 'jumps:paint';
  return m;
}

/** Box-projected detail normal (object space, whiteout blend) -> view space. */
export function triplanarNormal(tex: Texture, tile: number, strength: number, sharp = 4): N {
  const p = positionLocal.div(tile);
  const n = normalLocal;
  const w0 = pow(abs(n), vec3(sharp));
  const w = w0.div(w0.x.add(w0.y).add(w0.z));
  const tx = texture(tex, p.zy).xyz.mul(2).sub(1);
  const ty = texture(tex, p.xz).xyz.mul(2).sub(1);
  const tz = texture(tex, p.xy).xyz.mul(2).sub(1);
  const nx = vec3(tx.xy.mul(strength).add(n.zy), abs(tx.z).mul(n.x));
  const ny = vec3(ty.xy.mul(strength).add(n.xz), abs(ty.z).mul(n.y));
  const nz = vec3(tz.xy.mul(strength).add(n.xy), abs(tz.z).mul(n.z));
  const blended = normalize(nx.zyx.mul(w.x).add(ny.xzy.mul(w.y)).add(nz.xyz.mul(w.z)));
  return transformNormalToView(blended);
}

/** Box-projected albedo variation (detail A channel). */
export function triplanarAlbedo(tex: Texture, tile: number, sharp = 4): N {
  const p = positionLocal.div(tile);
  const n = normalLocal;
  const w0 = pow(abs(n), vec3(sharp));
  const w = w0.div(w0.x.add(w0.y).add(w0.z));
  return texture(tex, p.zy).a.mul(w.x).add(texture(tex, p.xz).a.mul(w.y)).add(texture(tex, p.xy).a.mul(w.z));
}

export function clayMaterial(color: string | Color): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial();
  const c = new Color(color);
  const tex = detailTexture('clay');
  m.colorNode = vec3(c.r, c.g, c.b).mul(triplanarAlbedo(tex, 0.06).mul(1.2));
  m.roughnessNode = float(0.5);
  m.normalNode = triplanarNormal(tex, 0.06, 0.8);
  m.name = 'jumps:clay';
  return m;
}

/** Painted timber / composite board (satin white). */
export function boardMaterial(color: string | Color): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial();
  const c = new Color(color);
  const tex = detailTexture('clay');
  const grain = mx_fractal_noise_float(vec3(positionLocal.x.mul(3), positionLocal.y.mul(60), 1), 2, 2, 0.5);
  m.colorNode = vec3(c.r, c.g, c.b).mul(grain.mul(0.03).add(0.97));
  m.roughnessNode = float(0.42);
  m.clearcoat = 0.3;
  m.clearcoatRoughness = 0.35;
  m.normalNode = triplanarNormal(tex, 0.2, 0.25);
  m.name = 'jumps:board';
  return m;
}

/**
 * Anodised aluminium. Metalness stays partial so the posts read correctly both with and
 * without a scene environment map (a pure metal is black without one).
 */
export function aluminiumMaterial(color: string | Color = '#d9dde2', roughness = 0.3): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial();
  const c = new Color(color);
  const brushed = mx_fractal_noise_float(vec3(positionLocal.x.mul(400), positionLocal.y.mul(400), positionLocal.z.mul(3)), 2, 2, 0.5);
  m.colorNode = vec3(c.r, c.g, c.b).mul(brushed.mul(0.04).add(1));
  m.metalnessNode = float(0.55);
  m.clearcoat = 0.4;
  m.clearcoatRoughness = 0.2;
  m.roughnessNode = float(roughness).add(brushed.mul(0.06));
  m.name = 'jumps:aluminium';
  return m;
}

export function powderCoatMaterial(color: string | Color, roughness = 0.55): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial();
  const c = new Color(color);
  const tex = detailTexture('clay');
  m.colorNode = vec3(c.r, c.g, c.b).mul(triplanarAlbedo(tex, 0.05).mul(0.15).add(0.88));
  m.roughnessNode = float(roughness);
  m.metalnessNode = float(0.15);
  m.clearcoat = 0.25;
  m.clearcoatRoughness = 0.4;
  m.normalNode = triplanarNormal(tex, 0.05, 0.25);
  m.name = 'jumps:powdercoat';
  return m;
}

/** Coated polyester landing-mat cover over foam: weave normal, soft sheen. */
export function fabricMaterial(color: string | Color, opts: { tile?: number; seams?: N } = {}): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial();
  const c = new Color(color);
  const tex = detailTexture('fabric');
  const tile = opts.tile ?? 0.05;
  const alb = triplanarAlbedo(tex, tile);
  const big = mx_fractal_noise_float(vec3(positionLocal.xy.mul(0.9), positionLocal.z.mul(0.9)), 3, 2, 0.5);
  let col = vec3(c.r, c.g, c.b).mul(alb.mul(0.35).add(0.75)).mul(big.mul(0.06).add(1));
  if (opts.seams) col = col.mul(float(1).sub(opts.seams.mul(0.45)));
  m.colorNode = col;
  m.roughnessNode = float(0.62).add(alb.mul(0.12));
  m.sheen = 0.3;
  m.sheenRoughness = 0.45;
  m.sheenColor = new Color(c).lerp(new Color('#ffffff'), 0.18);
  m.normalNode = triplanarNormal(tex, tile, 0.9);
  m.name = 'jumps:fabric';
  return m;
}

/** Self-lit broadcast graphic (virtual lines, labels): unlit color * intensity. */
export function glowColor(hex: string | Color, intensity: number): N {
  const c = new Color(hex);
  return vec3(c.r, c.g, c.b).mul(intensity);
}

/**
 * Fragment depth for a surface sunk below the ground plane `planeZ` (world z), so it wins
 * the depth test against the venue ground lying a few mm lower (`underZ`) wherever it
 * shows: along each view ray, every point below the plane is written at a depth between
 * the ray's crossings of the plane and of the ground, increasing monotonically with how
 * deep the point is, so sunk surfaces still sort correctly among themselves (sand crater,
 * planting-box ramp, walls and stop board). Anything above the plane depth-tests normally.
 */
export function recessDepth(planeZ = 0, underZ = -0.008): N {
  const cz: N = cameraPosition.z;
  const pz: N = positionWorld.z;
  const below = pz.lessThan(planeZ).and(cz.greaterThan(planeZ));
  const span: N = max(cz.sub(pz), 1e-5);
  const sQ = cz.sub(planeZ).div(span).clamp(0, 1);
  const sG = cz.sub(underZ).div(span).clamp(0, 1);
  const f = float(1).sub(float(planeZ).sub(pz).max(0).div(-0.05).exp()).mul(0.85);
  const s = mix(sQ, min(sG, float(1)), f);
  const viewZ = positionView.z.mul(select(below, s, float(1)));
  return viewZToPerspectiveDepth(viewZ, cameraNear, cameraFar);
}

/** Fades a procedural micro-pattern out before it aliases (pattern frequency per pixel). */
export function microFade(coord: N, freq: number): N {
  return float(1).sub(smoothstep(0.25, 0.7, coord.mul(freq).fwidth()));
}

export interface AnodisedOptions {
  roughness?: number;
  /** brushing axis in object space */
  axis?: 'x' | 'y' | 'z';
  anisotropy?: number;
  /**
   * Direction of the stretched highlight relative to the uv tangent: 'along' rotates it a
   * quarter turn so on a cylinder (u runs around) the highlight is a long thin streak down
   * the post instead of a lobe wrapping the whole circumference.
   */
  stretch?: 'along' | 'around';
}

/**
 * Brushed anodised aluminium: metal 0.9 (the venue environment map supplies the
 * reflections), fine brushing streaks along the axis, anisotropic highlight, faint
 * handling smudges.
 */
export function anodisedMaterial(color: string | Color = '#cfd5dc', o: AnodisedOptions = {}): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial();
  const c = new Color(color);
  const p: N = positionLocal;
  const axis = o.axis ?? 'z';
  const along: N = axis === 'x' ? p.x : axis === 'y' ? p.y : p.z;
  const a2: N = axis === 'x' ? p.y : p.x;
  const a3: N = axis === 'z' ? p.y : p.z;
  const streak = mx_fractal_noise_float(vec3(along.mul(6), a2.mul(900), a3.mul(900)), 2, 2, 0.5);
  const smudge = mx_fractal_noise_float(vec3(along.mul(4), a2.mul(14), a3.mul(14)), 3, 2, 0.5);
  m.colorNode = vec3(c.r, c.g, c.b).mul(streak.mul(0.05).add(1)).mul(smudge.mul(0.04).add(0.98));
  m.metalnessNode = float(0.9);
  m.roughnessNode = float(o.roughness ?? 0.28).add(streak.mul(0.05)).add(smudge.mul(0.06));
  m.anisotropy = o.anisotropy ?? 0.6;
  m.anisotropyRotation = (o.stretch ?? 'along') === 'along' ? Math.PI / 2 : 0;
  m.name = 'jumps:anodised';
  return m;
}

/** Hot-dip galvanised steel: zinc spangle, scuffs and dull grey patina. */
export function galvanisedMaterial(color: string | Color = '#a9afb5'): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial();
  const c = new Color(color);
  const p: N = positionLocal;
  const spangle = mx_fractal_noise_float(p.mul(38), 2, 2, 0.5);
  const cell = fract(spangle.mul(3.1)).sub(0.5).abs();
  const scuff = smoothstep(0.35, 0.75, mx_fractal_noise_float(vec3(p.x.mul(5), p.y.mul(60), p.z.mul(5)), 3, 2, 0.5));
  m.colorNode = vec3(c.r, c.g, c.b).mul(cell.mul(0.16).add(0.9)).mul(scuff.mul(0.18).add(1));
  m.metalnessNode = float(0.8);
  m.roughnessNode = float(0.52).add(cell.mul(0.12)).sub(scuff.mul(0.12));
  m.name = 'jumps:galvanised';
  return m;
}

/** Black rubber / EPDM (feet, pads, plugs). */
export function rubberMaterial(color: string | Color = '#16181b', roughness = 0.86): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial();
  const c = new Color(color);
  const n = mx_fractal_noise_float(positionLocal.mul(180), 2, 2, 0.5);
  m.colorNode = vec3(c.r, c.g, c.b).mul(n.mul(0.08).add(1));
  m.roughnessNode = float(roughness).add(n.mul(0.05));
  m.metalnessNode = float(0);
  m.name = 'jumps:rubber';
  return m;
}

/**
 * Cast-iron base plate: sand-cast pitting, a machined bright ring around the boss and a
 * raised diamond tread on the top face.
 */
export function castIronMaterial(color: string | Color = '#2b2e33'): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial();
  const c = new Color(color);
  const p: N = positionLocal;
  const pit = mx_fractal_noise_float(p.mul(160), 3, 2, 0.5);
  // diamond tread (top face): two crossing ridge families at 45 degrees, 25 mm pitch
  const u = p.x.add(p.y).mul(40);
  const v = p.x.sub(p.y).mul(40);
  const ridge = smoothstep(0.32, 0.12, abs(fract(u).sub(0.5))).mul(smoothstep(0.4, 0.15, abs(fract(v.mul(0.33)).sub(0.5))));
  const top = smoothstep(0.6, 0.9, normalLocal.z);
  const worn = ridge.mul(top).mul(microFade(u, 1));
  m.colorNode = vec3(c.r, c.g, c.b).mul(pit.mul(0.18).add(1)).add(vec3(0.09, 0.09, 0.1).mul(worn));
  m.metalnessNode = mix(float(0.45), float(0.85), worn);
  m.roughnessNode = mix(float(0.62).add(pit.mul(0.12)), float(0.32), worn);
  m.clearcoat = 0.1;
  m.clearcoatRoughness = 0.5;
  m.name = 'jumps:cast-iron';
  return m;
}

export interface VinylOptions {
  /** top-panel seams (0..1 mask) */
  seams?: N;
  /** white piping mask (0..1) */
  piping?: N;
  /** ambient darkening (0 = none .. 1 = black) */
  occlusion?: N;
  /** macro surface normal in object space (default: the geometry normal) */
  baseNormal?: N;
}

/**
 * Coated polyester landing-mat cover: woven canvas normal (two crossed thread families at
 * ~700 threads/m, faded out before they alias), vinyl sheen, darker stitched seams and
 * glossier white piping.
 */
export function vinylMaterial(color: string | Color, o: VinylOptions = {}): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial();
  const c = new Color(color);
  const p: N = positionLocal;
  const f = 700 * Math.PI * 2;
  const nz: N = o.baseNormal ?? normalLocal;
  // planar coordinates on the dominant face
  const onTop = smoothstep(0.5, 0.8, abs(nz.z));
  const su: N = mix(abs(nz.x).greaterThan(abs(nz.y)).select(p.y, p.x), p.x, onTop);
  const sv: N = mix(p.z, p.y, onTop);
  const jitter = mx_fractal_noise_float(p.mul(90), 2, 2, 0.5).mul(0.35);
  const fade = microFade(su, 700).mul(microFade(sv, 700));
  const wu = sin(su.mul(f).add(jitter)).mul(fade);
  const wv = sin(sv.mul(f).add(jitter)).mul(fade);
  const tone = mx_fractal_noise_float(p.mul(1.1), 3, 2, 0.5);
  const grime = smoothstep(0.2, 0.8, mx_fractal_noise_float(p.mul(3.5), 3, 2, 0.5));
  let col: N = vec3(c.r, c.g, c.b).mul(tone.mul(0.07).add(1)).mul(wu.mul(wv).mul(0.04).add(1)).mul(float(1).sub(grime.mul(0.08)));
  if (o.seams) col = col.mul(float(1).sub(o.seams.mul(0.5)));
  let rough: N = float(0.62).add(wu.mul(wv).mul(0.05)).add(grime.mul(0.06));
  if (o.piping) {
    col = mix(col, vec3(0.82, 0.83, 0.85).mul(tone.mul(0.04).add(1)), o.piping);
    rough = mix(rough, float(0.35), o.piping);
  }
  if (o.occlusion) col = col.mul(float(1).sub(o.occlusion));
  m.colorNode = col;
  m.roughnessNode = rough;
  m.sheen = 0.3;
  m.sheenRoughness = 0.5;
  m.sheenColor = new Color(c).lerp(new Color('#ffffff'), 0.25);
  // thread relief as a bump on the face normal (object space -> view)
  const bu: N = wu.mul(0.12);
  const bv: N = wv.mul(0.12);
  const t1: N = mix(abs(nz.x).greaterThan(abs(nz.y)).select(vec3(0, 1, 0), vec3(1, 0, 0)), vec3(1, 0, 0), onTop);
  const t2: N = mix(vec3(0, 0, 1), vec3(0, 1, 0), onTop);
  m.normalNode = transformNormalToView(normalize(nz.add(t1.mul(bu)).add(t2.mul(bv))));
  m.name = 'jumps:vinyl';
  return m;
}

/** min/max helpers re-exported for scene code that composes masks. */
export const tslMin = min;
export const tslMax = max;
