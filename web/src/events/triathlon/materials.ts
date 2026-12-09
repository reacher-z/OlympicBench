// Procedural TSL materials of the triathlon night course: rain-wet city asphalt with
// standing water (clear coat, so SSR mirrors the floodlights and LED boards), the fresh race
// road, the terracotta run track, transition carpets, pool tiles, tank glass, and the water
// volume that makes the above-ground tanks read as full of water from the side.
import {
  BackSide,
  Color,
  DoubleSide,
  FrontSide,
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  NormalBlending,
  Vector3,
} from 'three/webgpu';
import {
  Fn,
  abs,
  bumpMap,
  cameraFar,
  cameraNear,
  cameraPosition,
  clamp,
  exp,
  float,
  floor,
  fract,
  hash,
  length,
  max,
  min,
  mix,
  mx_noise_float,
  mx_worley_noise_float,
  normalWorld,
  normalize,
  perspectiveDepthToViewZ,
  positionView,
  positionWorld,
  pow,
  screenUV,
  sin,
  smoothstep,
  step,
  time,
  uniform,
  vec2,
  vec3,
  vec4,
  viewportDepthTexture,
} from 'three/tsl';

type ColorLike = Color | string | number;
const col = (c: ColorLike) => (c instanceof Color ? c.clone() : new Color(c));
type N = ReturnType<typeof float>;

export interface AsphaltOptions {
  color?: ColorLike;
  /** 0..1 overall dampness: darker, a faint sheen everywhere */
  wet?: number;
  /** aggregate grain frequency (1/m) */
  grain?: number;
  /** 0..1 wet patches (3-6 m blobs, glossy but never a mirror); 0 leaves an even damp sheen */
  puddles?: number;
}

/** Bump strength fades out with distance (no shimmer far away). */
function nearFade(far = 26, near = 5): N {
  return smoothstep(float(far), float(near), length(positionWorld.sub(cameraPosition))) as unknown as N;
}

/**
 * Wet asphalt: dark aggregate (stone tops in the bump and the albedo), tar seams, damp sheen,
 * and wet patches as a roughness mask (0.12 wet / 0.55 dry). The wet patches carry a clear
 * coat with enough roughness that SSR and the env map blur them: lights streak, nothing mirrors.
 */
export function asphaltMaterial(o: AsphaltOptions = {}): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0, roughness: 0.55 });
  const base = uniform(col(o.color ?? '#2a2c31'));
  const wetK = o.wet ?? 0.6;
  const p = positionWorld;
  const g = o.grain ?? 46;
  const grain = mx_noise_float(vec3(p.x.mul(g), p.y.mul(g), 1.3)).mul(0.5).add(0.5);
  const cells = mx_worley_noise_float(vec2(p.x, p.y).mul(g * 1.6));
  const stone = smoothstep(0.62, 0.22, cells);
  const tint = hash(floor(vec2(p.x, p.y).mul(g * 1.6)).dot(vec2(1, 157)));
  const patch = mx_noise_float(vec3(p.x.mul(0.05), p.y.mul(0.05), 4.0)).mul(0.5).add(0.5);
  const seam = smoothstep(0.012, 0.0, abs(mx_noise_float(vec3(p.x.mul(0.21), p.y.mul(0.21), 9.0)))).mul(0.35);
  const blob = mx_noise_float(vec3(p.x.mul(0.2), p.y.mul(0.2), 4.7)).mul(0.5).add(0.5).add(mx_noise_float(vec3(p.x.mul(0.9), p.y.mul(0.9), 1.9)).mul(0.08));
  const wet = smoothstep(0.56, 0.66, blob).mul(o.puddles ?? 1);
  const damp = float(wetK);
  const stoneCol = stone.mul(tint.mul(0.035).add(0.008));
  const surf = base.mul(grain.mul(0.26).add(0.84)).mul(patch.mul(0.2).add(0.9)).add(stoneCol).mul(float(1).sub(seam));
  m.colorNode = surf.mul(mix(float(1).sub(damp.mul(0.18)), float(0.62), wet));
  m.roughnessNode = mix(float(0.58).sub(grain.mul(0.1)).sub(damp.mul(0.12)), float(0.15), wet);
  m.clearcoatNode = max(wet.mul(0.55), damp.mul(0.12));
  m.clearcoatRoughnessNode = mix(float(0.4), float(0.33), wet);
  const fade = nearFade();
  m.normalNode = bumpMap(stone.mul(0.0022).add(grain.mul(0.0006)).mul(fade).mul(float(1).sub(wet.mul(0.75))));
  return m;
}

/**
 * Plaza paving: large-format granite slabs (1.2 x 0.6 m, half-bond) with dark sunken joints,
 * a tonal shift per slab, fine speckle, and damp slabs as a roughness mask under a light coat.
 */
export function paverMaterial(color: ColorLike = '#2b2d31'): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0, roughness: 0.6 });
  const base = uniform(col(color));
  const p = positionWorld;
  const row = floor(p.y.div(0.6));
  const u = p.x.div(1.2).add(row.mul(0.5));
  const cell = vec2(floor(u), row);
  const r = hash(cell.dot(vec2(1, 157)));
  const r2 = hash(cell.dot(vec2(57, 11)).add(3.1));
  const fu = fract(u).mul(1.2);
  const fv = fract(p.y.div(0.6)).mul(0.6);
  const edge = min(min(fu, float(1.2).sub(fu)), min(fv, float(0.6).sub(fv)));
  const joint = smoothstep(0.0, 0.008, edge);
  const speck = mx_noise_float(vec3(p.x.mul(90), p.y.mul(90), 2.2)).mul(0.5).add(0.5);
  const cloud = mx_noise_float(vec3(p.x.mul(0.15), p.y.mul(0.15), 6.1)).mul(0.5).add(0.5);
  const damp = smoothstep(0.55, 0.75, cloud.mul(0.6).add(r2.mul(0.4)));
  const tone = r.mul(0.3).add(0.82).mul(speck.mul(0.18).add(0.91)).mul(cloud.mul(0.16).add(0.92));
  m.colorNode = base.mul(tone).mul(mix(float(0.35), float(1), joint)).mul(mix(float(1), float(0.7), damp));
  m.roughnessNode = mix(float(0.62).sub(speck.mul(0.08)), float(0.2), damp).add(float(1).sub(joint).mul(0.25)).min(0.95);
  m.clearcoatNode = damp.mul(0.5);
  m.clearcoatRoughnessNode = float(0.3);
  m.normalNode = bumpMap(joint.mul(0.003).add(speck.mul(0.0004)).mul(nearFade(30, 6)));
  return m;
}

export interface TrackSurfaceOptions {
  /** world y of the lane centres (scuffs where the athletes run) */
  laneYs?: number[];
  /** 0..1 damp patches */
  wet?: number;
}

/**
 * Polyurethane run track, oxblood: EPDM rubber granules (2-3 mm cells in the bump and as
 * speckle), albedo noise at 20 cm and 2 m, roughness 0.7 +- 0.1, darker polished tyre and
 * spike scuffs along each lane's running line, a few damp patches.
 */
export function trackMaterial(color: ColorLike = '#9a2f1f', o: TrackSurfaceOptions = {}): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0, roughness: 0.7 });
  const base = uniform(col(color));
  const p = positionWorld;
  const xy = vec2(p.x, p.y);
  const cells = mx_worley_noise_float(xy.mul(380));
  const granule = smoothstep(0.7, 0.15, cells);
  const speck = hash(floor(xy.mul(380)).dot(vec2(1, 157)));
  const n20 = mx_noise_float(vec3(xy.mul(5), 1.7)).mul(0.5).add(0.5);
  const n2 = mx_noise_float(vec3(xy.mul(0.5), 3.1)).mul(0.5).add(0.5);
  // distance to the nearest lane's running line
  const ys = o.laneYs?.length ? o.laneYs : [0];
  let dl: N = abs(p.y.sub(ys[0])) as unknown as N;
  for (const y of ys.slice(1)) dl = min(dl, abs(p.y.sub(y))) as unknown as N;
  const streak = mx_noise_float(vec3(p.x.mul(0.7), dl.mul(14), 5.3)).mul(0.5).add(0.5);
  const scuff = exp(dl.div(0.42).pow(2).negate()).mul(streak.mul(0.6).add(0.4));
  const wet = smoothstep(0.6, 0.7, mx_noise_float(vec3(xy.mul(0.22), 8.2)).mul(0.5).add(0.5)).mul(o.wet ?? 0.4);
  const surf = base
    .mul(n20.mul(0.16).add(0.88))
    .mul(n2.mul(0.12).add(0.94))
    .mul(speck.mul(0.22).add(0.86))
    .mul(granule.mul(0.1).add(0.93));
  m.colorNode = surf.mul(float(1).sub(scuff.mul(0.3))).mul(mix(float(1), float(0.72), wet));
  m.roughnessNode = float(0.7).add(n20.sub(0.5).mul(0.2)).sub(scuff.mul(0.12)).sub(wet.mul(0.4));
  m.clearcoatNode = wet.mul(0.5);
  m.clearcoatRoughnessNode = float(0.22);
  m.normalNode = bumpMap(granule.mul(0.0011).mul(nearFade(14, 3)).mul(float(1).sub(wet.mul(0.6))));
  return m;
}

/** Glazed wall tiles (start walls): world-aligned on every face, grout lines, slight bevel. */
export function wallTileMaterial(color: ColorLike = '#e9edf1', grout: ColorLike = '#9aa3ad', size = 0.15): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({ metalness: 0, roughness: 0.18, clearcoat: 0.5, clearcoatRoughness: 0.08 });
  const c = uniform(col(color));
  const gr = uniform(col(grout));
  const n = abs(normalWorld);
  const p = positionWorld;
  // pick the face plane from the normal
  const uvX = mix(mix(vec2(p.x, p.y), vec2(p.x, p.z), step(0.5, n.y)), vec2(p.y, p.z), step(0.5, n.x));
  const f = fract(uvX.div(size));
  const e = max(abs(f.x.sub(0.5)), abs(f.y.sub(0.5)));
  const g = smoothstep(0.455, 0.475, e);
  const id = floor(uvX.div(size));
  const tint = hash(id.dot(vec2(1, 157))).mul(0.06);
  m.colorNode = mix(c.mul(tint.add(0.95)), gr, g);
  m.roughnessNode = mix(float(0.14), float(0.7), g);
  m.normalNode = bumpMap(smoothstep(0.5, 0.4, e).mul(0.0012).mul(nearFade(12, 3)));
  return m;
}

/** Transition carpet: tufted fabric with a woven tint. */
export function carpetMaterial(color: ColorLike): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ metalness: 0, roughness: 0.95 });
  const c = uniform(col(color));
  const p = positionWorld;
  const tuft = mx_noise_float(p.mul(140)).mul(0.5).add(0.5);
  const weave = sin(p.x.mul(260)).mul(sin(p.y.mul(260))).mul(0.5).add(0.5);
  const wear = mx_noise_float(p.mul(1.2)).mul(0.5).add(0.5);
  m.colorNode = c.mul(tuft.mul(0.28).add(0.78)).mul(weave.mul(0.08).add(0.94)).mul(wear.mul(0.16).add(0.9));
  return m;
}

/** Pool floor tiles (small mosaic, light blue) with grout. */
export function poolTileMaterial(color: ColorLike = '#7fc4e6', grout: ColorLike = '#4f8fb0', size = 0.125): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ metalness: 0, roughness: 0.25 });
  const c = uniform(col(color));
  const gr = uniform(col(grout));
  const p = positionWorld;
  const f = fract(vec2(p.x, p.y).div(size));
  const e = max(abs(f.x.sub(0.5)), abs(f.y.sub(0.5)));
  const g = smoothstep(0.44, 0.47, e);
  const id = floor(vec2(p.x, p.y).div(size));
  const tint = hash(id.dot(vec2(1, 157))).mul(0.08);
  m.colorNode = mix(c.mul(tint.add(0.95)), gr, g);
  m.roughnessNode = mix(float(0.16), float(0.6), g);
  return m;
}

/** Thick tank glass: mostly reflection, a faint green-blue body tint. */
export function tankGlassMaterial(): MeshPhysicalNodeMaterial {
  const m = new MeshPhysicalNodeMaterial({
    color: new Color('#bfe9f2'),
    metalness: 0,
    roughness: 0.04,
    transparent: true,
    opacity: 0.16,
    side: DoubleSide,
    depthWrite: false,
    clearcoat: 1,
    clearcoatRoughness: 0.02,
    envMapIntensity: 1.4,
  });
  m.name = 'tri:glass';
  return m;
}

/** Green glass edge (the visible thickness of a laminated pane). */
export function glassEdgeMaterial(): MeshPhysicalNodeMaterial {
  return new MeshPhysicalNodeMaterial({ color: new Color('#5fb7a6'), metalness: 0, roughness: 0.1, transparent: true, opacity: 0.55, depthWrite: false });
}

export interface WaterVolumeOptions {
  /** world box of the water body */
  min: Vector3;
  max: Vector3;
  /** per-metre extinction (r, g, b) */
  absorption?: [number, number, number];
  color?: ColorLike;
}

/**
 * The water body of one tank seen from outside (front faces of its box): the light path
 * through the water is the ray from the entry face to the nearer of the box's far face and
 * the opaque scene behind (depth buffer), so swimmers deeper in the tank and the far glass
 * fade into blue-green, as in a real aquarium. The underside of the surface glints where the
 * ray leaves through the top (total internal reflection seen through the glass).
 */
export function waterVolumeMaterial(o: WaterVolumeOptions): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: FrontSide, blending: NormalBlending });
  m.name = 'tri:water-volume';
  const bmin = uniform(o.min.clone());
  const bmax = uniform(o.max.clone());
  const ab = o.absorption ?? [0.55, 0.16, 0.12];
  const tint = uniform(new Vector3().setFromColor(col(o.color ?? '#0f6f86')));
  m.colorNode = Fn(() => {
    const P = positionWorld;
    const toP = P.sub(cameraPosition);
    const dEntry = length(toP);
    const dir = toP.div(dEntry);
    // slab exit distance from P along dir
    const inv = vec3(1).div(dir.add(vec3(1e-6)));
    const t1 = bmin.sub(P).mul(inv);
    const t2 = bmax.sub(P).mul(inv);
    const tfar = max(t1, t2);
    const exitD = min(min(tfar.x, tfar.y), tfar.z).max(0);
    // opaque scene behind
    const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture(screenUV).x, cameraNear, cameraFar);
    const sceneD = dEntry.mul(sceneZ.div(positionView.z.min(-1e-4)));
    const thick = clamp(min(exitD, sceneD.sub(dEntry)), 0, 40);
    const T = exp(vec3(ab[0], ab[1], ab[2]).mul(thick).negate());
    const opacity = float(1).sub(T.x.add(T.y).add(T.z).div(3));
    // exit through the top: silvery underside of the surface
    const exitP = P.add(dir.mul(exitD));
    const topExit = smoothstep(0.02, 0.0, abs(exitP.z.sub(bmax.z))).mul(step(exitD, sceneD.sub(dEntry)));
    const ripple = mx_noise_float(vec3(exitP.x.mul(3.0), exitP.y.mul(3.0), time.mul(0.6))).mul(0.5).add(0.5);
    const glint = topExit.mul(pow(ripple, 3.0)).mul(0.5);
    const c = T.oneMinus().mul(0.9).add(0.12).mul(tint).add(vec3(0.55, 0.85, 0.95).mul(glint));
    return vec4(c, clamp(opacity.mul(0.92).add(glint.mul(0.3)), 0, 0.96));
  })();
  m.fog = true;
  return m;
}

/** Back-face sky dome: blue-hour gradient, light-polluted horizon, lit cloud bands, stars and a moon. */
export function nightSkyMaterial(moonDir: Vector3): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial({ side: BackSide, depthWrite: false });
  // the haze (and its airlight around the lamps) lies over the sky as over the skyline
  m.fog = true;
  const md = uniform(moonDir.clone().normalize());
  m.colorNode = Fn(() => {
    const d = normalize(positionWorld.sub(cameraPosition));
    const h = d.z.max(-0.1);
    const zen = vec3(0.003, 0.007, 0.022);
    const mid = vec3(0.011, 0.026, 0.068);
    const hor = vec3(0.04, 0.062, 0.12);
    const t = smoothstep(-0.02, 0.5, h);
    const base = mix(mix(hor, mid, smoothstep(0.0, 0.16, h)), zen, pow(t, float(0.8)));
    // city glow on the horizon (sodium + LED)
    const glow = vec3(0.12, 0.07, 0.06).mul(exp(h.max(0).mul(-18))).mul(0.7);
    // clouds lit from below
    const pr = d.xy.div(h.add(0.12));
    const c1 = mx_noise_float(vec3(pr.mul(0.9), float(2.3))).mul(0.5).add(0.5);
    const c2 = mx_noise_float(vec3(pr.mul(3.1), float(7.1))).mul(0.5).add(0.5);
    const cloud = smoothstep(0.5, 0.82, c1.mul(0.72).add(c2.mul(0.28))).mul(smoothstep(0.02, 0.2, h)).mul(smoothstep(0.85, 0.35, h));
    const cloudCol = mix(vec3(0.07, 0.065, 0.085), vec3(0.03, 0.04, 0.07), smoothstep(0.05, 0.5, h));
    // stars
    const g = d.mul(620);
    const cell = floor(g);
    const rnd = hash(cell.dot(vec3(1, 157, 113)));
    const starOn = step(0.9985, rnd).mul(smoothstep(0.15, 0.5, h)).mul(cloud.oneMinus()).mul(smoothstep(0.38, 0.0, length(fract(g).sub(0.5))));
    // moon with a soft halo
    const cm = d.dot(md);
    const disc = smoothstep(0.99975, 0.99985, cm);
    const halo = pow(cm.max(0), 900).mul(0.35).add(pow(cm.max(0), 60).mul(0.05));
    const moonCol = vec3(1.0, 0.96, 0.88);
    const sky = mix(base.add(glow), cloudCol.add(glow.mul(0.6)), cloud.mul(0.85));
    return sky.add(vec3(0.7, 0.78, 1.0).mul(starOn).mul(1.6)).add(moonCol.mul(disc.mul(6).add(halo)));
  })();
  return m;
}

/**
 * Self-lit facades: storey slabs, piers between bays, double-pane windows with mullions; each
 * window lit or dark (about a third dark, in clusters), in one of four interior tints (warm
 * 2700 K, neutral, cool office, TV blue), brighter toward the ceiling, some with blinds.
 */
export function cityMaterial(): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ roughness: 0.7, metalness: 0.2 });
  const p = positionWorld;
  const u = p.x.add(p.y).div(1.7);
  const v = p.z.div(3.3);
  const bld = hash(floor(p.x.div(9)).add(floor(p.y.div(9)).mul(57)));
  const cell = vec3(floor(u), floor(v), bld.mul(97));
  const r1 = hash(cell.x.mul(12.9898).add(cell.y.mul(78.233)).add(cell.z));
  const r2 = hash(cell.x.mul(4.1).add(cell.y.mul(19.7)).add(cell.z.mul(1.3)));
  const cluster = smoothstep(0.35, 0.6, mx_noise_float(vec3(floor(u).mul(0.23), floor(v).mul(0.37), bld.mul(13))).mul(0.5).add(0.5));
  const lit = step(0.4, r1.mul(0.55).add(cluster.mul(0.45)));
  const fu = fract(u);
  const fv = fract(v);
  const glass = smoothstep(0.41, 0.37, abs(fu.sub(0.5))).mul(smoothstep(0.33, 0.29, abs(fv.sub(0.52))));
  const mullion = smoothstep(0.01, 0.025, abs(fu.sub(0.5)));
  const slab = smoothstep(0.12, 0.09, fv).add(smoothstep(0.97, 1.0, fv)).min(1);
  // interior: tint by room, a lamp hotspot, furniture against the sill, a drawn curtain
  const t = hash(cell.y.mul(3.1).add(cell.x.mul(0.7)).add(bld.mul(17)));
  const r3 = hash(cell.x.mul(7.3).add(cell.y.mul(2.9)).add(cell.z.mul(0.37)));
  const warm = vec3(1.0, 0.6, 0.3);
  const neutral = vec3(1.0, 0.78, 0.55);
  const office = vec3(0.74, 0.86, 1.0);
  const tv = vec3(0.35, 0.5, 1.0);
  const tint = mix(mix(warm, neutral, step(0.5, t)), mix(office, tv, step(0.94, t)), step(0.8, t));
  const lampU = r3.mul(0.6).add(0.2);
  const hot = smoothstep(0.55, 0.0, length(vec2(fu.sub(lampU).mul(1.3), fv.sub(0.72)))).mul(0.9).add(0.3);
  const furniture = mix(float(0.25), float(1), smoothstep(0.36, 0.42, fv).max(step(0.35, abs(fu.sub(r2)))));
  const cover = r2.mul(0.7);
  const curtainX = mix(fu, float(1).sub(fu), step(0.5, r3)).sub(0.09);
  const curtain = mix(float(1), float(0.28), step(curtainX, cover).mul(step(0.45, r3.add(r2).mul(0.5))));
  const blinds = mix(float(1), sin(fv.mul(140)).mul(0.25).add(0.55), step(0.85, r2));
  const dim = r2.mul(r2).mul(0.75).add(0.25);
  const facade = vec3(0.022, 0.025, 0.032).mul(bld.mul(0.7).add(0.6));
  m.colorNode = mix(mix(facade, vec3(0.07, 0.072, 0.078), slab), vec3(0.01, 0.012, 0.016), glass);
  m.roughnessNode = mix(float(0.85), float(0.12), glass);
  m.metalnessNode = mix(float(0.05), float(0.6), glass);
  m.emissiveNode = tint
    .mul(glass.mul(mullion).mul(lit))
    .mul(dim)
    .mul(hot)
    .mul(furniture)
    .mul(curtain)
    .mul(blinds)
    .mul(0.62);
  return m;
}
