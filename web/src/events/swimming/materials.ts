// Procedural TSL materials for the aquatics venue: glazed pool tiles with FINA lane
// lines, T-bars and wall targets; wet non-slip deck tiles; anodised and plastic trims.
import { Color, MeshPhysicalNodeMaterial, MeshStandardNodeMaterial } from 'three/webgpu';
import type { Node } from 'three/webgpu';
import {
  Fn,
  abs,
  bumpMap,
  clamp,
  dot,
  float,
  floor,
  fract,
  fwidth,
  max,
  min,
  mix,
  mod,
  mx_noise_float,
  normalGeometry,
  positionWorld,
  select,
  sin,
  smoothstep,
  vec2,
  vec3,
} from 'three/tsl';
import type { PoolLayout } from './layout';
import { POOL_LANES } from './layout';

type N = Node<'float'>;
type V2 = Node<'vec2'>;

function hash2(p: V2): N {
  return fract(sin(dot(p, vec2(127.1, 311.7))).mul(43758.5453));
}

/** Anti-aliased step: 1 where x < edge (in units with screen-space width w). */
function aaBelow(x: N, edge: number, w: N): N {
  return float(1).sub(smoothstep(float(edge).sub(w), float(edge).add(w), x));
}

/** Anti-aliased step: 1 where x > edge. */
function aaAbove(x: N, edge: number, w: N): N {
  return smoothstep(float(edge).sub(w), float(edge).add(w), x);
}

/** Tile pattern over 2-D coordinates: grout mask (1 in grout), per-tile random, bevel. */
function tiles(p: V2, size: number, grout: number) {
  const q = p.div(size);
  const cell = floor(q);
  const f = fract(q);
  const e = min(min(f.x, float(1).sub(f.x)), min(f.y, float(1).sub(f.y)));
  const w = max(fwidth(q.x).add(fwidth(q.y)).mul(0.7), 0.0005);
  const g = float(grout / size);
  const groutMask = float(1).sub(smoothstep(g.sub(w), g.add(w), e));
  const bevel = smoothstep(g, g.add(0.05), e);
  // fade the pattern where it would alias into moire
  const far = smoothstep(0.18, 0.45, w);
  return { groutMask: groutMask.mul(float(1).sub(far)).add(far.mul(0.18)), rnd: hash2(cell), bevel, far };
}

/** Pool basin: floor and walls (triplanar by geometry normal). */
export function poolTileMaterial(L: PoolLayout): MeshPhysicalNodeMaterial {
  const mat = new MeshPhysicalNodeMaterial({ roughness: 0.18, metalness: 0 });
  mat.name = 'swim:pool-tiles';
  const halfLanes = (POOL_LANES * L.laneWidth) / 2;
  const lineStart = 1.8;
  const lineEnd = L.length - 1.8;
  const n = normalGeometry;
  const onFloor = abs(n.z).greaterThan(0.5);
  const onEnd = abs(n.x).greaterThan(0.5);
  const wp = positionWorld;
  const coord = select(onFloor, wp.xy, select(onEnd, wp.yz, wp.xz));
  const t = tiles(coord, 0.125, 0.006);
  const lineInk = vec3(0.012, 0.03, 0.09);

  const pattern = Fn(() => {
    // lane-local y (lane centres at +-1.25, +-3.75 ...)
    const yl = mod(wp.y.sub(L.laneWidth / 2), L.laneWidth).sub(L.laneWidth / 2);
    const ay = abs(yl);
    const wy = max(fwidth(wp.y), 0.002);
    const wx = max(fwidth(wp.x), 0.002);
    const wz = max(fwidth(wp.z), 0.002);
    const inside = aaBelow(abs(wp.y), halfLanes, wy);
    const along = aaAbove(wp.x, lineStart - 0.11, wx).mul(aaBelow(wp.x, lineEnd + 0.11, wx));
    const line = aaBelow(ay, 0.11, wy).mul(along);
    const tbarA = aaBelow(abs(wp.x.sub(lineStart)), 0.11, wx).mul(aaBelow(ay, 0.48, wy));
    const tbarB = aaBelow(abs(wp.x.sub(lineEnd)), 0.11, wx).mul(aaBelow(ay, 0.48, wy));
    const floorInk = max(line, max(tbarA, tbarB)).mul(inside);
    // end-wall targets: vertical stripe to 0.3 m below the water, 0.5 m crossbar
    const crossZ = L.waterZ - 0.3;
    const stripe = aaBelow(ay, 0.11, wy).mul(aaBelow(wp.z, crossZ, wz));
    const cross = aaBelow(abs(wp.z.sub(crossZ)), 0.11, wz).mul(aaBelow(ay, 0.25, wy));
    const wallInk = max(stripe, cross).mul(inside);
    return select(onFloor, floorInk, select(onEnd, wallInk, float(0)));
  })();

  // glazed white-aqua tiles; a dark navy band at the waterline on the walls
  const base = vec3(0.2, 0.32, 0.44).mul(t.rnd.mul(0.1).add(0.95));
  const groutCol = vec3(0.15, 0.21, 0.26);
  const band = select(onFloor, float(0), smoothstep(L.waterZ - 0.2, L.waterZ - 0.17, wp.z));
  let col = mix(base, groutCol, t.groutMask);
  col = mix(col, vec3(0.03, 0.12, 0.25), band.mul(0.85));
  mat.colorNode = mix(col, lineInk, pattern);
  // under water a glaze barely reflects (glaze and water have close indices): no clear coat,
  // a weak, broad specular, so the bank spots do not mirror as discs on the floor
  mat.roughnessNode = mix(float(0.38), float(0.7), t.groutMask).add(pattern.mul(0.05));
  mat.specularIntensityNode = float(0.18);
  mat.normalNode = bumpMap(t.bevel.mul(0.0015).sub(t.groutMask.mul(0.0012)));
  return mat;
}

/**
 * Deck: dark non-slip porcelain tiles, wet. Splashed water pools in puddles (mirror-smooth,
 * a clear-coat film so the post SSR picks them up) and soaks the band along the pool edge;
 * between puddles the tiles keep a satin sheen with an anti-slip micro texture and dark grout.
 * Shading is in world space, so the same material can dress any deck mesh in the hall.
 */
export function deckMaterial(L: PoolLayout): MeshPhysicalNodeMaterial {
  const mat = new MeshPhysicalNodeMaterial({ roughness: 0.45, metalness: 0 });
  mat.name = 'swim:deck';
  const wp = positionWorld;
  const t = tiles(wp.xy, 0.3, 0.004);
  const dx = max(max(float(L.startX).sub(wp.x), wp.x.sub(L.endX)), float(0));
  const dy = max(abs(wp.y).sub(L.halfWidth), float(0));
  const edgeDist = max(dx, dy);
  // the soaked band along the pool edge, then puddles that thin out across the deck
  const wet = float(1).sub(smoothstep(0.3, 3.2, edgeDist));
  const pn = mx_noise_float(vec3(wp.xy.mul(0.38), 1.3)).mul(0.6).add(mx_noise_float(vec3(wp.xy.mul(1.3), 4.7)).mul(0.4));
  const puddleLevel = mix(float(0.42), float(0.05), wet);
  const puddle = smoothstep(puddleLevel, puddleLevel.add(0.12), pn.mul(0.5).add(0.5)).toVar();
  // the whole deck carries a thin wet film; the pool edge and the puddles are soaked
  const film = max(max(puddle, wet.mul(0.55)), 0.32);
  const grain = mx_noise_float(vec3(wp.xy.mul(22), 2.1));
  const tone = t.rnd.mul(0.16).add(0.92);
  const base = vec3(0.062, 0.068, 0.078).mul(tone).add(grain.mul(0.005));
  // water darkens what it soaks
  const soaked = base.mul(mix(float(1), float(0.62), film));
  mat.colorNode = mix(soaked, vec3(0.03, 0.035, 0.04), t.groutMask);
  mat.roughnessNode = clamp(mix(float(0.48), float(0.14), wet.mul(0.6)).add(grain.mul(0.05)).add(t.groutMask.mul(0.25)), 0.05, 1);
  mat.clearcoatNode = clamp(film.mul(1.1), 0, 1).mul(float(1).sub(t.groutMask.mul(0.6)));
  mat.clearcoatRoughnessNode = mix(float(0.16), float(0.03), puddle);
  // anti-slip micro relief and tile bevels; puddles flatten it
  const micro = mx_noise_float(vec3(wp.xy.mul(160), 0.7));
  mat.normalNode = bumpMap(t.bevel.mul(0.0015).add(micro.mul(0.00008).mul(float(1).sub(puddle))));
  return mat;
}

/** Blue glazed coping tiles along the pool edge. */
export function copingMaterial(): MeshPhysicalNodeMaterial {
  const mat = new MeshPhysicalNodeMaterial({ color: new Color(0.05, 0.2, 0.48), roughness: 0.2, clearcoat: 0.6, clearcoatRoughness: 0.1 });
  mat.name = 'swim:coping';
  const t = tiles(positionWorld.xy.add(positionWorld.z), 0.25, 0.006);
  mat.colorNode = mix(vec3(0.03, 0.17, 0.45).mul(t.rnd.mul(0.12).add(0.94)), vec3(0.2, 0.26, 0.32), t.groutMask);
  return mat;
}

/** Overflow gutter grating (dark slots between bright bars). */
export function gratingMaterial(): MeshStandardNodeMaterial {
  const mat = new MeshStandardNodeMaterial({ roughness: 0.35, metalness: 0.1 });
  mat.name = 'swim:grating';
  const wp = positionWorld;
  const bars = fract(wp.x.mul(1 / 0.05));
  const w = max(fwidth(wp.x).mul(20), 0.01);
  const slot = aaAbove(bars, 0.55, w).mul(aaBelow(bars, 0.95, w));
  mat.colorNode = mix(vec3(0.78, 0.82, 0.84), vec3(0.01, 0.03, 0.04), slot);
  mat.roughnessNode = mix(float(0.3), float(0.9), slot);
  return mat;
}
