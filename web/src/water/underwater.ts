// Underwater look, active while the camera is below the surface: water-coloured background,
// tinted key lights, slanted light shafts hanging from the surface and suspended motes that
// wrap around the camera. The blue water fog is part of the scene fog node (fog.ts).
import {
  AddEquation,
  BufferAttribute,
  BufferGeometry,
  Color,
  CustomBlending,
  DoubleSide,
  Group,
  InstancedBufferAttribute,
  Mesh,
  MeshBasicNodeMaterial,
  OneFactor,
  type Scene,
  Sprite,
  SpriteNodeMaterial,
  Vector3,
} from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  cross,
  dot,
  exp,
  float,
  fract,
  instancedBufferAttribute,
  length,
  mx_noise_float,
  normalize,
  positionWorld,
  smoothstep,
  uniform,
  uv,
  vec3,
  vec4,
} from 'three/tsl';
import { rng } from './interact';
import type { WaterLook, WaterRect } from './types';

const UNDER_TINT = new Color(0.42, 0.78, 0.92);

/** One/One colour with alpha 0: light-like FX that leave the post G-buffers untouched. */
function additive(m: MeshBasicNodeMaterial | SpriteNodeMaterial): void {
  m.transparent = true;
  m.blending = CustomBlending;
  m.blendSrc = OneFactor;
  m.blendDst = OneFactor;
  m.blendEquation = AddEquation;
  m.opacity = 0;
  m.depthWrite = false;
  m.fog = false;
}

interface SavedLook {
  background: Scene['background'];
  envIntensity?: number;
}

export interface UnderwaterOptions {
  level: number;
  floorZ: number;
  rect: WaterRect;
  look: WaterLook;
  shafts: number;
  motes: number;
}

export class UnderwaterFX {
  readonly group = new Group();
  readonly time = uniform(0);
  /** brightness of the shafts (scaled with the hall lighting) */
  readonly shaftGain = uniform(1);
  /** share of the scene's environment light kept under water */
  envScale = 0.35;
  private saved: SavedLook | null = null;
  private readonly fogColor: Color;
  private readonly shafts: Mesh | null;
  private readonly motes: Sprite | null;
  isUnder = false;
  private tinted: { light: { color: Color }; color: Color }[] = [];

  constructor(opts: UnderwaterOptions) {
    this.group.name = 'water:underwater';
    this.group.visible = false;
    this.fogColor = new Color(...opts.look.fog);
    const depth = opts.level - opts.floorZ;
    const t = this.time;

    // light shafts: one camera-facing ribbon per shaft, hanging from just above the surface
    // (the surface itself hides the part in the air, so a shaft starts exactly at the
    // rippled underside, never with a cap) down to the floor, where it fades out softly
    if (opts.shafts > 0) {
      const n = opts.shafts;
      const R = rng(7, n);
      const anchor = new Float32Array(n * 4 * 4);
      const axis = new Float32Array(n * 4 * 4);
      const uvs = new Float32Array(n * 4 * 2);
      const index: number[] = [];
      const seeds: number[] = [];
      const top = opts.level + 0.25;
      for (let i = 0; i < n; i++) {
        const x = opts.rect.minX + R() * (opts.rect.maxX - opts.rect.minX);
        const y = opts.rect.minY + R() * (opts.rect.maxY - opts.rect.minY);
        const width = 0.12 + R() * 0.38;
        // refracted key light: steep, leaning a little toward +x/-y, with some spread
        const dir = new Vector3(0.16 + (R() - 0.5) * 0.12, -0.1 + (R() - 0.5) * 0.12, -1).normalize();
        const len = (top - opts.floorZ + 0.2) / -dir.z;
        const seed = R() * 97;
        for (let c = 0; c < 4; c++) {
          const k = i * 4 + c;
          anchor.set([x, y, top, width], k * 4);
          axis.set([dir.x, dir.y, dir.z, len], k * 4);
          uvs.set([c & 1 ? 1 : -1, c < 2 ? 0 : 1], k * 2);
        }
        const b = i * 4;
        index.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
        seeds.push(seed);
      }
      const seedAttr = new Float32Array(n * 4);
      for (let i = 0; i < n; i++) seedAttr.fill(seeds[i], i * 4, i * 4 + 4);
      const geo = new BufferGeometry();
      geo.setAttribute('position', new BufferAttribute(new Float32Array(n * 4 * 3), 3));
      geo.setAttribute('anchor', new BufferAttribute(anchor, 4));
      geo.setAttribute('axis', new BufferAttribute(axis, 4));
      geo.setAttribute('shaftSeed', new BufferAttribute(seedAttr, 1));
      geo.setAttribute('uv', new BufferAttribute(uvs, 2));
      geo.setIndex(index);
      const mat = new MeshBasicNodeMaterial({ side: DoubleSide });
      additive(mat);
      mat.name = 'water:shafts';
      const A = attribute<'vec4'>('anchor', 'vec4');
      const X = attribute<'vec4'>('axis', 'vec4');
      const seed = attribute<'float'>('shaftSeed', 'float');
      const u = uv();
      const along = u.y; // 0 just above the surface, 1 at the floor
      const mid = A.xyz.add(X.xyz.mul(X.w.mul(along)));
      const side = normalize(cross(X.xyz, cameraPosition.sub(mid)));
      // a shaft widens a little with depth (the surface lens focuses then spreads it)
      const halfW = A.w.mul(along.mul(0.6).add(0.7));
      mat.positionNode = mid.add(side.mul(halfW).mul(u.x));
      const wp = positionWorld;
      const across = exp(u.x.mul(u.x).mul(-3.2));
      // brightest right under the surface, gone before the floor
      const z = wp.z;
      const under = smoothstep(opts.level + 0.01, opts.level - 0.1, z);
      const deep = smoothstep(opts.floorZ + 0.05, opts.floorZ + 0.25 + depth * 0.55, z);
      const streak = mx_noise_float(vec3(u.x.mul(1.8).add(seed), along.mul(2.2).sub(t.mul(0.18)), seed.mul(0.31))).mul(0.5).add(0.5);
      const flicker = mx_noise_float(vec3(seed, t.mul(0.6), 1.7)).mul(0.5).add(0.5);
      const V = normalize(cameraPosition.sub(wp));
      const endOn = float(1).sub(abs(dot(V, X.xyz))).pow(0.7);
      const dist = length(wp.sub(cameraPosition));
      const near = smoothstep(0.5, 1.8, dist);
      const far = float(1).sub(smoothstep(5.0, 14.0, dist));
      const k = across.mul(under).mul(deep).mul(exp(z.sub(opts.level).div(1.5))).mul(streak.mul(streak)).mul(flicker.mul(0.6).add(0.4)).mul(endOn).mul(near).mul(far).mul(this.shaftGain).mul(0.6);
      mat.colorNode = vec4(vec3(0.5, 0.82, 0.95).mul(k), 1);
      const mesh = new Mesh(geo, mat);
      mesh.frustumCulled = false;
      mesh.renderOrder = 14;
      mesh.name = 'water:shafts';
      this.shafts = mesh;
      this.group.add(mesh);
    } else this.shafts = null;

    // suspended motes wrapping around the camera in a 7 x 7 m column of water
    if (opts.motes > 0) {
      const R = rng(11, opts.motes);
      const base = new Float32Array(opts.motes * 3);
      for (let i = 0; i < base.length; i++) base[i] = R();
      const attr = new InstancedBufferAttribute(base, 3);
      const b = instancedBufferAttribute<'vec3'>(attr, 'vec3');
      const box = vec3(7, 7, depth);
      const camLocal = cameraPosition.div(box);
      const drift = vec3(t.mul(0.011), t.mul(-0.007), t.mul(0.004));
      const wrapped = fract(b.add(drift).sub(camLocal)).sub(0.5).mul(box);
      const pos = vec3(cameraPosition.x.add(wrapped.x), cameraPosition.y.add(wrapped.y), b.z.add(drift.z).fract().mul(depth).add(opts.floorZ));
      const mat = new SpriteNodeMaterial();
      additive(mat);
      mat.name = 'water:motes';
      mat.positionNode = pos;
      mat.scaleNode = float(0.012);
      const r = length(uv().sub(0.5)).mul(2);
      const d = length(pos.sub(cameraPosition));
      const fade = smoothstep(0.2, 0.6, d).mul(float(1).sub(smoothstep(2.0, 3.4, d)));
      mat.colorNode = vec4(vec3(0.6, 0.85, 0.9).mul(clamp(float(1).sub(r), 0, 1).mul(fade).mul(0.35)), 1);
      const sprite = new Sprite(mat);
      sprite.count = opts.motes;
      sprite.frustumCulled = false;
      sprite.renderOrder = 13;
      sprite.name = 'water:motes';
      this.motes = sprite;
      this.group.add(sprite);
    } else this.motes = null;
  }

  /**
   * Switches the background and the underwater meshes on or off (the water fog itself is
   * switched by the `under` uniform, see fog.ts). `lights` are tinted toward the water
   * colour while under (red is absorbed first).
   */
  setUnder(scene: Scene, under: boolean, lights: { color: Color }[] = []): void {
    if (under === this.isUnder) return;
    this.isUnder = under;
    this.group.visible = under;
    if (under) {
      this.tinted = lights.map((l) => ({ light: l, color: l.color.clone() }));
      for (const l of lights) l.color.multiply(UNDER_TINT);
      this.saved = { background: scene.background, envIntensity: scene.environmentIntensity };
      // the hall is not reflected under water; keep only an ambient share
      scene.environmentIntensity *= this.envScale;
      scene.background = this.fogColor.clone();
    } else {
      for (const t of this.tinted) t.light.color.copy(t.color);
      this.tinted = [];
      if (this.saved) {
        scene.background = this.saved.background;
        if (this.saved.envIntensity !== undefined) scene.environmentIntensity = this.saved.envIntensity;
      }
      this.saved = null;
    }
  }

  dispose(scene: Scene): void {
    this.setUnder(scene, false);
    if (this.shafts) {
      this.shafts.geometry.dispose();
      (this.shafts.material as MeshBasicNodeMaterial).dispose();
    }
    if (this.motes) (this.motes.material as SpriteNodeMaterial).dispose();
    this.group.removeFromParent();
  }
}
