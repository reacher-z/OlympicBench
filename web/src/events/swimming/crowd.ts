// Robot spectators: an instanced low-poly G1-like figure (domed head with a dark visor and
// LED eyes, shell torso, two arms, seated thighs; ~170 triangles) in team colours, with
// idle sway and arm-raising cheers driven by geometry-space vertex animation (never by the
// instance's world height), plus phone lights and camera flashes.
import {
  BoxGeometry,
  BufferAttribute,
  type BufferGeometry,
  Color,
  CylinderGeometry,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  MeshStandardNodeMaterial,
  Quaternion,
  SphereGeometry,
  Sprite,
  SpriteNodeMaterial,
  Vector3,
} from 'three/webgpu';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import {
  attribute,
  clamp,
  cos,
  float,
  fract,
  instanceIndex,
  instancedBufferAttribute,
  length,
  max,
  mix,
  positionGeometry,
  positionLocal,
  pow,
  select,
  sin,
  smoothstep,
  uniform,
  uv,
  vec3,
  vec4,
} from 'three/tsl';
import { makeAdditive } from '../../stage/kit/materials';
import { rng } from '../../water';

/** part ids stored in the `part` vertex attribute */
const SHELL = 0;
const VISOR = 1;
const ARM_L = 2;
const ARM_R = 3;
const LED = 4;
const DARK = 5;

function tag(g: BufferGeometry, part: number): BufferGeometry {
  const n = g.getAttribute('position').count;
  g.setAttribute('part', new BufferAttribute(new Float32Array(n).fill(part), 1));
  g.deleteAttribute('uv');
  return g;
}

/** Seated spectator facing +x, origin at the seat; z up. Shoulders at z 0.58. */
export function spectatorGeometry(): BufferGeometry {
  const parts = [
    tag(new SphereGeometry(0.115, 9, 6).scale(1.0, 1.05, 0.9).translate(0, 0, 0.82), SHELL),
    tag(new BoxGeometry(0.05, 0.17, 0.075).translate(0.095, 0, 0.82), VISOR),
    tag(new BoxGeometry(0.012, 0.035, 0.018).translate(0.122, 0.04, 0.83), LED),
    tag(new BoxGeometry(0.012, 0.035, 0.018).translate(0.122, -0.04, 0.83), LED),
    tag(new CylinderGeometry(0.045, 0.05, 0.07, 6).rotateX(Math.PI / 2).translate(0, 0, 0.7), DARK),
    tag(new CylinderGeometry(0.16, 0.13, 0.36, 7).rotateX(Math.PI / 2).scale(0.75, 1, 1).translate(0, 0, 0.48), SHELL),
    tag(new BoxGeometry(0.08, 0.075, 0.34).translate(0.02, 0.2, 0.43), ARM_L),
    tag(new BoxGeometry(0.08, 0.075, 0.34).translate(0.02, -0.2, 0.43), ARM_R),
    tag(new BoxGeometry(0.36, 0.28, 0.12).translate(0.14, 0, 0.26), DARK),
  ];
  const g = mergeGeometries(parts);
  parts.forEach((p) => p.dispose());
  return g;
}

export interface CrowdSeat {
  pos: Vector3;
  /** facing yaw (rad) */
  yaw: number;
}

export interface Crowd {
  group: Group;
  time: ReturnType<typeof uniform>;
  /** 0 calm .. 1 roaring (arms up, flashes) */
  excitement: ReturnType<typeof uniform>;
  count: number;
  dispose(): void;
}

export function buildCrowd(seats: CrowdSeat[], tier: string, palette: Color[], seed = 42): Crowd {
  const group = new Group();
  group.name = 'swim:crowd';
  const time = uniform(0);
  const excitement = uniform(0.2);
  const R = rng(seed, seats.length);
  const geo = spectatorGeometry();
  const n = seats.length;

  // per-instance: shell colour (rgb) + phase
  const inst = new Float32Array(n * 4);
  const team = palette.length ? palette : [new Color(0.8, 0.82, 0.86)];
  seats.forEach((_, i) => {
    // half the crowd in neutral G1 shells, half in team colours; albedo 0.2 .. 0.45
    const neutral = R() < 0.45;
    const c = neutral ? new Color(0.62, 0.64, 0.68) : team[Math.floor(R() * team.length)].clone();
    const lum = 0.2 + R() * 0.25;
    const l = Math.max(1e-3, 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b);
    c.multiplyScalar(Math.min(2.2, lum / l));
    inst.set([c.r, c.g, c.b, R()], i * 4);
  });
  const I = instancedBufferAttribute<'vec4'>(new InstancedBufferAttribute(inst, 4), 'vec4');
  // per-instance yaw and scale (filled with the matrices below)
  const yawScale = new Float32Array(n * 2);
  const Y = instancedBufferAttribute<'vec2'>(new InstancedBufferAttribute(yawScale, 2), 'vec2');
  const part = attribute<'float'>('part', 'float');

  const mat = new MeshStandardNodeMaterial({ roughness: 0.5, metalness: 0.15 });
  mat.name = 'swim:crowd';
  const ph = I.w.mul(6.2831);
  // cheering: arms go up in bursts, more often as excitement rises
  const wave = sin(time.mul(2.3).add(ph.mul(7.0))).mul(0.5).add(0.5);
  const burst = smoothstep(float(0.92).sub(excitement.mul(0.7)), float(1.0).sub(excitement.mul(0.45)), wave);
  const pump = sin(time.mul(9.0).add(ph.mul(3.0))).mul(0.25).add(0.75);
  const lift = burst.mul(pump).mul(2.6); // arm angle (rad)
  const pg = positionGeometry;
  const isArm = part.greaterThan(ARM_L - 0.5).and(part.lessThan(ARM_R + 0.5));
  // rotate arm vertices about the shoulder (y axis), raising them forward and up
  const pivZ = float(0.58);
  const dx = pg.x.sub(0.02);
  const dz = pg.z.sub(pivZ);
  const a = lift.negate();
  const ax = dx.mul(cos(a)).add(dz.mul(sin(a)));
  const az = dx.mul(sin(a).negate()).add(dz.mul(cos(a)));
  const armPos = vec3(ax.add(0.02), pg.y, az.add(pivZ));
  // small bounce of the upper body while cheering (geometry-space, a few cm)
  const bob = burst.mul(sin(time.mul(9.0).add(ph.mul(3.0))).abs()).mul(0.035).mul(smoothstep(0.3, 0.6, pg.z));
  const sway = sin(time.mul(0.8).add(ph.mul(11.0))).mul(0.012).mul(smoothstep(0.3, 0.9, pg.z));
  const local = select(isArm, armPos, pg).add(vec3(0, sway, bob));
  // three r187 applies the instance matrix before positionNode, so positionLocal is already
  // the seated world position: add the geometry-space delta rotated by the seat yaw.
  const delta = local.sub(pg).mul(Y.y);
  const cy = cos(Y.x);
  const sy = sin(Y.x);
  mat.positionNode = positionLocal.add(vec3(delta.x.mul(cy).sub(delta.y.mul(sy)), delta.x.mul(sy).add(delta.y.mul(cy)), delta.z));
  const shell = I.xyz;
  const isVisor = part.greaterThan(VISOR - 0.5).and(part.lessThan(VISOR + 0.5));
  const isLed = part.greaterThan(LED - 0.5).and(part.lessThan(LED + 0.5));
  const isDark = part.greaterThan(DARK - 0.5);
  const armCol = shell.mul(0.8);
  mat.colorNode = select(isVisor, vec3(0.012, 0.014, 0.02), select(isDark, vec3(0.03, 0.032, 0.04), select(isArm, armCol, select(isLed, vec3(0.02), shell))));
  mat.roughnessNode = select(isVisor, float(0.12), float(0.5));
  mat.emissiveNode = select(isLed, mix(vec3(0.2, 0.7, 1.0), shell.mul(2.2), fract(I.w.mul(7.3)).greaterThan(0.5).select(1, 0)).mul(1.4), vec3(0));

  const mesh = new InstancedMesh(geo, mat, n);
  mesh.name = 'swim:crowd';
  const m = new Matrix4();
  const q = new Quaternion();
  const s = new Vector3();
  const Z = new Vector3(0, 0, 1);
  seats.forEach((st, i) => {
    const yaw = st.yaw + (R() - 0.5) * 0.35;
    q.setFromAxisAngle(Z, yaw);
    const k = 0.94 + R() * 0.12;
    yawScale[i * 2] = yaw;
    yawScale[i * 2 + 1] = k;
    mesh.setMatrixAt(i, m.compose(st.pos, q, s.set(k, k, k)));
  });
  mesh.instanceMatrix.needsUpdate = true;
  mesh.receiveShadow = false;
  mesh.castShadow = false;
  group.add(mesh);

  // phone lights (steady) and camera flashes (brief, more with excitement)
  let flashes: Sprite | null = null;
  let fmat: SpriteNodeMaterial | null = null;
  if (tier !== 'low') {
    const nf = Math.min(n, 520);
    const pos = new Float32Array(nf * 3);
    const Rf = rng(seed + 1, nf);
    for (let i = 0; i < nf; i++) {
      const st = seats[Math.floor(Rf() * n)];
      const fx = Math.cos(st.yaw);
      const fy = Math.sin(st.yaw);
      pos.set([st.pos.x + fx * 0.25 + (Rf() - 0.5) * 0.1, st.pos.y + fy * 0.25, st.pos.z + 0.78 + Rf() * 0.2], i * 3);
    }
    fmat = makeAdditive(new SpriteNodeMaterial());
    fmat.name = 'swim:flashes';
    fmat.positionNode = instancedBufferAttribute<'vec3'>(new InstancedBufferAttribute(pos, 3), 'vec3');
    const sd = float(instanceIndex).mul(0.6180339);
    const rate = mix(float(0.12), float(0.45), excitement);
    const cyc = fract(time.mul(rate).add(fract(sd.mul(7.13))));
    const flash = pow(max(float(1).sub(cyc.mul(36)), 0), 2).mul(fract(sd.mul(3.7)).greaterThan(0.5).select(1, 0));
    const phone = fract(sd.mul(11.3)).lessThan(0.35).select(0.22, 0);
    const k = flash.mul(6).add(phone);
    fmat.scaleNode = float(0.07).add(flash.mul(0.45));
    const r = length(uv().sub(0.5)).mul(2);
    fmat.colorNode = vec4(vec3(0.92, 0.96, 1).mul(k).mul(pow(clamp(float(1).sub(r), 0, 1), 2)), 1);
    flashes = new Sprite(fmat);
    flashes.count = nf;
    flashes.frustumCulled = false;
    flashes.name = 'swim:flashes';
    group.add(flashes);
  }

  return {
    group,
    time,
    excitement,
    count: n,
    dispose() {
      geo.dispose();
      mat.dispose();
      fmat?.dispose();
      mesh.dispose();
      group.removeFromParent();
    },
  };
}
