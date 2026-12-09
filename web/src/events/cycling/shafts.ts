// Light shafts for the velodrome floods: additive open cones from each lamp to where its light
// lands. Unlike the stage kit's beams (bright at the lens, gone by mid-length), these keep their
// body down to the floor or the seats, so a level camera sees columns of light standing in front
// of the stands; they fade out over the last stretch before the surface they hit, never ending
// in a hard ellipse. A slow noise drifts through each one (haze moving in the light).
import { Color, CylinderGeometry, Group, Mesh, Sprite, SpriteNodeMaterial, InstancedBufferAttribute, type UniformNode, Vector3 } from 'three/webgpu';
import {
  abs,
  atan,
  cameraPosition,
  dot,
  float,
  fract,
  hash,
  instanceIndex,
  instancedBufferAttribute,
  length,
  mix,
  mx_noise_float,
  normalView,
  normalize,
  positionLocal,
  positionView,
  pow,
  sin,
  smoothstep,
  time,
  uniform,
  uv,
  vec3,
  vec4,
} from 'three/tsl';
import { glowMaterial } from './glow';

export interface ShaftSpec {
  /** cone apex (just below the lens) */
  apex: Vector3;
  /** direction of the light (any length) */
  dir: Vector3;
  length: number;
  /** half-angle (rad) and radius at the apex (m) */
  angle: number;
  radius: number;
  intensity: number;
  color: Color;
  /** fraction of the length where the fade toward the surface begins (default 0.72) */
  fade?: number;
}

/** One mesh per shaft (cones differ in length and angle); all share nothing but the shader. */
export function buildShafts(specs: ShaftSpec[]): Group {
  const g = new Group();
  g.name = 'beams';
  specs.forEach((b, i) => {
    const r1 = b.radius + Math.tan(b.angle) * b.length;
    const geo = new CylinderGeometry(b.radius, r1, b.length, 28, 1, true).translate(0, -b.length / 2, 0);
    const mat = glowMaterial(`velodrome:shaft${i}`, true);
    const k = uniform(b.intensity);
    const c = uniform(b.color);
    const t = positionLocal.y.negate().div(b.length).clamp(0, 1);
    const ang = atan(positionLocal.z, positionLocal.x);
    const V = normalize(positionView.negate());
    // the cone's thickness along the view ray: bright through its middle, soft at the edges
    const facing = pow(abs(dot(normalize(normalView), V)), float(1.4));
    const n1 = mx_noise_float(vec3(ang.mul(4.0), t.mul(1.8).sub(time.mul(0.05)), float(i * 3.7))).mul(0.5).add(0.5);
    const n2 = mx_noise_float(vec3(ang.mul(10.0), t.mul(3.4).add(time.mul(0.035)), float(i * 1.3 + 9))).mul(0.5).add(0.5);
    const body = mix(float(0.45), float(1.2), n1.mul(0.6).add(n2.mul(0.4)));
    const f0 = b.fade ?? 0.72;
    // hot near the lens, a steady body below it, out before the surface
    const along = smoothstep(0.0, 0.035, t)
      .mul(smoothstep(1.0, f0, t))
      .mul(float(0.55).add(float(0.45).div(t.mul(2.2).add(1))));
    mat.colorNode = c.mul(k).mul(facing).mul(along).mul(body);
    const mesh = new Mesh(geo, mat);
    mesh.position.copy(b.apex);
    mesh.quaternion.setFromUnitVectors(new Vector3(0, -1, 0), b.dir.clone().normalize());
    mesh.renderOrder = 10;
    mesh.name = `shaft:${i}`;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.raycast = () => {};
    g.add(mesh);
  });
  return g;
}

export interface AirDustOptions {
  count: number;
  /** side of the box (m) the specks wrap around the camera in */
  box: number;
  /** height band (world z) the specks live in */
  zMin: number;
  zMax: number;
  /** screen-size cap: metres per ~3 px at 1 m from the lens (updated per frame) */
  px: UniformNode<'float', number>;
}

/**
 * Dust in the floodlit air around the lens: specks wrap in a box that travels with the camera,
 * fade in from 5 m (never a disc on the lens) and out by ~12 m, capped at a few pixels.
 */
export function buildAirDust(o: AirDustOptions): Sprite {
  const n = Math.max(1, o.count);
  const data = new Float32Array(n * 4);
  let a = 77 >>> 0;
  const rnd = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = 0; i < n; i++) data.set([rnd(), rnd(), rnd(), rnd()], i * 4);
  const attr = new InstancedBufferAttribute(data, 4);
  const q = instancedBufferAttribute(attr) as unknown as ReturnType<typeof vec4>;
  const mat = new SpriteNodeMaterial();
  const gm = glowMaterial('velodrome:airdust');
  mat.transparent = true;
  mat.blending = gm.blending;
  mat.blendSrc = gm.blendSrc;
  mat.blendDst = gm.blendDst;
  mat.blendEquation = gm.blendEquation;
  mat.opacity = 0;
  mat.depthWrite = false;
  mat.fog = false;
  gm.dispose();
  const B = o.box;
  const seed = q.w;
  const tt = time.mul(0.05);
  // slow drift, then wrap into the box centred on the lens (x, y) and the height band (z)
  const drift = vec3(sin(tt.mul(1.3).add(seed.mul(40))).mul(0.6).add(tt.mul(0.3)), sin(tt.mul(0.9).add(seed.mul(17))).mul(0.6), tt.mul(0.12));
  const local = q.xyz.mul(vec3(B, B, 1)).add(drift.mul(vec3(1, 1, 1 / (o.zMax - o.zMin))));
  const wx = fract(local.x.sub(cameraPosition.x).div(B).add(0.5)).sub(0.5).mul(B).add(cameraPosition.x);
  const wy = fract(local.y.sub(cameraPosition.y).div(B).add(0.5)).sub(0.5).mul(B).add(cameraPosition.y);
  const wz = fract(local.z).mul(o.zMax - o.zMin).add(o.zMin);
  const pos = vec3(wx, wy, wz);
  mat.positionNode = pos;
  const dist = length(pos.sub(cameraPosition));
  // in from 5 m: nearer specks fall outside the rigs' focus and would bloom into bokeh discs
  const fade = smoothstep(5.0, 7.0, dist).mul(smoothstep(B * 0.5, B * 0.3, dist));
  const tw = sin(time.mul(hash(instanceIndex).mul(1.6).add(0.5)).add(seed.mul(60))).mul(0.5).add(0.5);
  const soft = smoothstep(0.5, 0.0, length(uv().sub(0.5)));
  mat.colorNode = vec4(vec3(1.0, 0.9, 0.76).mul(1.1).mul(tw.mul(tw).add(0.1)).mul(fade).mul(soft.mul(soft)), 1);
  const size = float(0.028).mul(mix(float(0.6), float(1.3), hash(instanceIndex.add(11))));
  mat.scaleNode = size.min(dist.mul(o.px));
  const sprite = new Sprite(mat);
  sprite.count = n;
  sprite.frustumCulled = false;
  sprite.name = 'motes';
  return sprite;
}
