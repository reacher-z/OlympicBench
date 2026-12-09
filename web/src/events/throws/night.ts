// Night-final dressing for the throwing field under the stadium floodlights:
//  - low floodlit haze veils hanging over the throwing area and the landing field, soft-faded
//    against the ground on WebGPU (kept clear of it on WebGL2), drifting as a pure function of
//    the broadcast time so paused frames and scrubbing are stable;
//  - per-lane field hardware for the featured sector: LED distance boards just outside both
//    sector lines (emissive digits the bloom catches) and orange sector-end flags.
import {
  BoxGeometry,
  BufferGeometry,
  Color,
  ConeGeometry,
  CylinderGeometry,
  DoubleSide,
  Float32BufferAttribute,
  Group,
  InstancedBufferAttribute,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  type Node,
  Quaternion,
  Sprite,
  SpriteNodeMaterial,
  Vector3,
} from 'three/webgpu';
import {
  cameraFar,
  cameraNear,
  clamp,
  float,
  instancedBufferAttribute,
  length,
  mix,
  perspectiveDepthToViewZ,
  positionView,
  smoothstep,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  viewportDepthTexture,
} from 'three/tsl';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { FieldBounds, QualityTier } from '../../core/types';
import { type FieldSpec, NumeralSink, startOutside, trimSectorLine } from './field';
import { fxAdditive } from './materials';
import { noiseTexture } from './noise';

type V4 = Node<'vec4'>;

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface HazeRig {
  sprite: Sprite;
  update(T: number): void;
  dispose(): void;
}

/**
 * Low floodlit haze: big soft camera-facing veils over the field of play, densest near the
 * ground, warm low down and cooler where they thin out. `soft` fades each veil against the
 * scene depth (WebGPU); without it the veils float higher so they never cut the turf.
 */
export function buildHaze(b: FieldBounds, tier: QualityTier, soft: boolean): HazeRig {
  const rnd = rng(0x7a11ed);
  const x0 = b.min[0] - 10;
  const x1 = b.max[0] + 12;
  const y0 = b.min[1] - 6;
  const y1 = b.max[1] + 8;
  const count = tier === 'ultra' ? 56 : tier === 'high' ? 42 : 24;
  const lift = soft ? 0 : 1.2;
  const pts: number[] = [];
  for (let i = 0; i < count; i++) {
    // more veils over the landing field than behind the circles
    const u = Math.pow(rnd(), 0.8);
    const x = x0 + u * (x1 - x0);
    const y = y0 + rnd() * (y1 - y0);
    const size = 7 + rnd() * 10 + u * 6;
    pts.push(x, y, 0.8 + lift + rnd() * 2.4 + size * 0.08, size, rnd(), 0.6 + rnd() * 0.6, 0, 0);
  }
  const data = new Float32Array(pts);
  const a = new InstancedBufferAttribute(data.filter((_, i) => i % 8 < 4), 4);
  const q = new InstancedBufferAttribute(data.filter((_, i) => i % 8 >= 4), 4);
  const P = instancedBufferAttribute(a) as unknown as V4;
  const Q = instancedBufferAttribute(q) as unknown as V4;
  const seed = Q.x;
  const gain = Q.y;
  const T = uniform(0);
  const mat = fxAdditive(new SpriteNodeMaterial());
  // a slow breeze down the field, with a little bob
  const drift = vec3(T.mul(0.11).add(seed.mul(5)).sin().mul(0.7).add(T.mul(0.06)), T.mul(0.07).add(seed.mul(9)).sin().mul(0.5), 0);
  mat.positionNode = P.xyz.add(drift);
  mat.scaleNode = vec2(P.w.mul(1.7), P.w);
  const c = uv().sub(0.5).mul(2);
  const r2 = c.dot(c);
  const body = clamp(float(1).sub(r2), 0, 1).pow(1.6);
  // wisps from the mipmapped noise tile, scrolled by T
  const n1 = texture(noiseTexture(), uv().mul(vec2(0.55, 0.35)).add(vec2(seed.mul(3.1).add(T.mul(0.006)), seed.mul(7.7)))).r;
  const n2 = texture(noiseTexture(), uv().mul(vec2(1.3, 0.9)).add(vec2(T.mul(-0.01), seed.mul(5.3)))).a;
  const wisp = smoothstep(0.3, 0.85, n1.mul(0.65).add(n2.mul(0.35)));
  const low = smoothstep(1.0, -0.7, c.y);
  let dens: Node<'float'> = body.mul(wisp).mul(low).mul(gain);
  // never over the lens: veils within a few metres of the camera fade out
  dens = dens.mul(smoothstep(3.5, 11, length(positionView)));
  if (soft) {
    const sceneZ = perspectiveDepthToViewZ(viewportDepthTexture().x, cameraNear, cameraFar);
    dens = dens.mul(smoothstep(0.0, 2.2, positionView.z.sub(sceneZ)));
  }
  const tint = mix(vec3(0.6, 0.67, 0.84), vec3(0.95, 0.86, 0.72), low);
  mat.colorNode = vec4(tint.mul(dens).mul(0.03), 1);
  const sprite = new Sprite(mat);
  sprite.count = count;
  sprite.frustumCulled = false;
  sprite.renderOrder = 9;
  sprite.castShadow = false;
  sprite.receiveShadow = false;
  sprite.name = 'throws:haze';
  // hidden until the first update: keeps the venue's environment capture free of it
  sprite.visible = false;
  return {
    sprite,
    update(t: number) {
      T.value = t;
      sprite.visible = true;
    },
    dispose() {
      sprite.geometry.dispose();
      mat.dispose();
      sprite.removeFromParent();
    },
  };
}

// ---------------------------------------------------------------------------
// Field hardware (per lane, shown with the featured sector)

export interface HardwareMaterials {
  body: MeshStandardNodeMaterial;
  face: MeshBasicNodeMaterial;
  pole: MeshStandardNodeMaterial;
  flag: MeshStandardNodeMaterial;
  all: { dispose(): void }[];
}

export function hardwareMaterials(): HardwareMaterials {
  const body = new MeshStandardNodeMaterial({ color: new Color('#16191f'), roughness: 0.38, metalness: 0.5 });
  body.name = 'throws-board-body';
  // LED digits: warm white at HDR ~3 so the venue bloom haloes them; dim cells between
  const face = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: DoubleSide });
  const glyph = texture(NumeralSink.texture(), uv());
  const cells = smoothstep(0.35, 0.5, texture(noiseTexture(), uv().mul(vec2(6, 1.2))).g).mul(0.15).add(0.85);
  face.colorNode = vec3(1.75, 1.52, 1.12).mul(cells);
  face.opacityNode = glyph.a;
  face.toneMapped = true;
  face.name = 'throws-board-face';
  const pole = new MeshStandardNodeMaterial({ color: new Color('#e9e9e4'), roughness: 0.35, metalness: 0.3 });
  pole.name = 'throws-flag-pole';
  const flag = new MeshStandardNodeMaterial({ color: new Color('#ff6a1a'), roughness: 0.55, side: DoubleSide });
  flag.emissiveNode = vec3(0.35, 0.09, 0.01);
  flag.name = 'throws-flag';
  return { body, face, pole, flag, all: [body, face, pole, flag] };
}

const _m = new Matrix4();
const _q = new Quaternion();
const _p = new Vector3();
const _s = new Vector3(1, 1, 1);
const Z = new Vector3(0, 0, 1);

/** Digit quads for `text` on a vertical face: centre c, facing f (unit, horizontal), glyph height h. */
function faceDigits(text: string, c: Vector3, f: Vector3, h: number, pos: number[], uvs: number[], idx: number[]): void {
  const right = new Vector3().crossVectors(f.clone().negate(), Z).normalize();
  const w = h * (64 / 96) * 0.82;
  const total = w * (1 + 0.92 * (text.length - 1));
  let x = -total / 2;
  for (const ch of text) {
    const d = ch.charCodeAt(0) - 48;
    if (d < 0 || d > 9) continue;
    const u0 = (d * 64) / 640;
    const u1 = ((d + 1) * 64) / 640;
    const base = pos.length / 3;
    const corner = (dx: number, dz: number) => {
      const p = c.clone().addScaledVector(right, x + dx).addScaledVector(Z, dz);
      pos.push(p.x, p.y, p.z);
    };
    corner(0, -h / 2);
    corner(w, -h / 2);
    corner(w, h / 2);
    corner(0, h / 2);
    uvs.push(u0, 0, u1, 0, u1, 1, u0, 1);
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    x += w * 0.92;
  }
}

/**
 * Distance boards and sector-end flags for one lane's full sector. Boards stand ~0.9 m
 * outside both sector lines every `step` metres (circle events: on the arc r = R + d; the
 * javelin: at x = d), turned to face the throwing area; flags mark where the painted lines
 * end. Everything outside the world-y `band` is left out.
 */
export function buildHardware(
  spec: FieldSpec,
  oy: number,
  isRunway: boolean,
  reach: number,
  step: number,
  band: [number, number],
  mats: HardwareMaterials,
): Group {
  const g = new Group();
  g.name = 'throws:hardware';
  const R = isRunway ? 0 : (spec.circleR ?? 0);
  const half = spec.sectorHalf;
  const bodies: BufferGeometry[] = [];
  const poles: BufferGeometry[] = [];
  const cloths: BufferGeometry[] = [];
  const pos: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];
  const W = 0.62;
  const H = 0.34;
  const D = 0.07;
  const legH = 0.12;
  const inBand = (y: number) => y >= band[0] + 0.3 && y <= band[1] - 0.3;
  for (let d = step; d <= reach + 1e-6; d += step) {
    for (const s of [-1, 1]) {
      let px: number;
      let py: number;
      let f: Vector3;
      if (isRunway) {
        // line x = d spans |y| <= d tan(half) about the runway axis... boards outside it
        const hw = d * Math.tan(half);
        px = d;
        py = s * (hw + 0.9);
        f = new Vector3(-1, -s * 0.35, 0).normalize();
      } else {
        const r = R + d;
        const a = s * (half + 0.9 / r);
        px = r * Math.cos(a);
        py = r * Math.sin(a);
        f = new Vector3(-Math.cos(a), -Math.sin(a), 0);
      }
      if (!inBand(py + oy)) continue;
      const yaw = Math.atan2(f.y, f.x);
      _q.setFromAxisAngle(Z, yaw);
      // body: a slab on two short legs, its face normal along f
      const box = new BoxGeometry(D, W, H);
      _p.set(px, py + oy, legH + H / 2);
      box.applyMatrix4(_m.compose(_p, _q, _s));
      bodies.push(box);
      for (const k of [-1, 1]) {
        const leg = new BoxGeometry(0.03, 0.03, legH + 0.02);
        const off = new Vector3(0, k * W * 0.36, 0).applyQuaternion(_q);
        _p.set(px + off.x, py + oy + off.y, (legH + 0.02) / 2);
        leg.applyMatrix4(_m.compose(_p, new Quaternion(), _s));
        bodies.push(leg);
      }
      const c = new Vector3(px, py + oy, legH + H / 2).addScaledVector(f, D / 2 + 0.003);
      faceDigits(String(d), c, f, H * 0.72, pos, uvs, idx);
    }
  }
  // sector-end flags
  const lineEnds: [number, number][] = [];
  for (const l of spec.sectorLines) {
    const t = trimSectorLine(startOutside(l.a, l.b, isRunway ? 0 : R), l.b, isRunway ? reach : R + reach, isRunway);
    if (t) lineEnds.push(t[1]);
  }
  for (const [x, y] of lineEnds) {
    if (!inBand(y + oy)) continue;
    const pole = new CylinderGeometry(0.008, 0.01, 0.95, 8).rotateX(Math.PI / 2);
    pole.translate(x, y + oy, 0.475);
    poles.push(pole);
    const cloth = new ConeGeometry(0.11, 0.3, 3, 1, true).rotateZ(-Math.PI / 2).scale(1, 0.12, 1);
    cloth.translate(x + 0.16, y + oy, 0.84);
    cloths.push(cloth);
  }
  const add = (geos: BufferGeometry[], mat: MeshStandardNodeMaterial | MeshBasicNodeMaterial, shadow: boolean) => {
    if (!geos.length) return;
    const merged = mergeGeometries(geos.map((x) => (x.index ? x.toNonIndexed() : x)), false);
    for (const x of geos) x.dispose();
    if (!merged) return;
    const m = new Mesh(merged, mat);
    m.castShadow = shadow;
    m.receiveShadow = true;
    g.add(m);
  };
  add(bodies, mats.body, true);
  add(poles, mats.pole, true);
  add(cloths, mats.flag, true);
  if (idx.length) {
    const fg = new BufferGeometry();
    fg.setAttribute('position', new Float32BufferAttribute(pos, 3));
    fg.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
    fg.setIndex(idx);
    const face = new Mesh(fg, mats.face);
    face.renderOrder = 3;
    g.add(face);
  }
  return g;
}
