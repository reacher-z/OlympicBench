// Broadcast light rig over the pool: two long truss rows of floodlight banks along the
// sides (aimed across the lanes), transverse trusses with high-bay downlights, the real
// SpotLights that light the water and the deck from those banks, soft halos on every
// emitter, soft light shafts down each beam and dust motes that only show inside them.
// The hall around it stays dark; the pool is the brightest lit plane.
import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  Color,
  CylinderGeometry,
  DoubleSide,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  Quaternion,
  SpotLight,
  Sprite,
  SpriteNodeMaterial,
  Vector3,
} from 'three/webgpu';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import {
  abs,
  attribute,
  cameraPosition,
  cross,
  exp,
  mx_noise_float,
  clamp,
  dot,
  float,
  fract,
  instanceIndex,
  instancedBufferAttribute,
  length,
  max,
  mix,
  normalize,
  positionWorld,
  pow,
  sin,
  smoothstep,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type { QualityTier } from '../../core/types';
import { makeAdditive } from '../../stage/kit/materials';
import { rng } from '../../water';
import type { PoolLayout } from './layout';
import type { VenueBounds } from './venue';

/** A light-emitting fixture: where it hangs and where it points. */
export interface Fixture {
  pos: Vector3;
  aim: Vector3;
  kind: 'bank' | 'down';
}

export interface LightRig {
  group: Group;
  fixtures: Fixture[];
  spots: SpotLight[];
  time: ReturnType<typeof uniform>;
  /** 0 above water, 1 under (halos and haze off) */
  under: ReturnType<typeof uniform>;
  dispose(): void;
}

const BANK_COLOR = new Color(1.0, 0.97, 0.92);
/** reach of the bank spots (m): past it their light has died out */
const SPOT_RANGE = 21;
const DOWN_COLOR = new Color(0.92, 0.96, 1.0);

/** Fixture layout for the pool (pure: tests and the environment map reuse it). */
export function rigFixtures(L: PoolLayout, V: VenueBounds): Fixture[] {
  const out: Fixture[] = [];
  const W = L.waterZ;
  const bankY = L.halfWidth + 1.7;
  for (const side of [-1, 1]) {
    for (let k = 0; k < 7; k++) {
      const x = L.startX + 1.0 + k * ((L.endX - L.startX - 2.0) / 6);
      const pos = new Vector3(x, side * bankY, V.rigZ - 0.55);
      // cross-light: each bank lights the far half of the pool
      const aim = new Vector3(x + (k - 3) * 0.35, -side * 3.2, W);
      out.push({ pos, aim, kind: 'bank' });
    }
  }
  for (const x of V.trussX) {
    for (const y of [-7.5, -2.5, 2.5, 7.5]) {
      out.push({ pos: new Vector3(x, y, V.rigZ - 0.62), aim: new Vector3(x, y, W), kind: 'down' });
    }
  }
  return out;
}

/** Box truss (four chords + zig-zag bracing) from a to b, 0.45 m square. */
function trussGeometry(a: Vector3, b: Vector3, size = 0.45): BufferGeometry {
  const dir = b.clone().sub(a);
  const len = dir.length();
  const parts: BufferGeometry[] = [];
  const h = size / 2;
  const chord = 0.045;
  for (const [y, z] of [
    [-h, -h],
    [h, -h],
    [-h, h],
    [h, h],
  ]) {
    parts.push(new BoxGeometry(len, chord, chord).translate(len / 2, y, z));
  }
  const n = Math.max(1, Math.round(len / size));
  const step = len / n;
  const brace = Math.hypot(step, size);
  const ang = Math.atan2(size, step);
  for (let i = 0; i < n; i++) {
    const x = i * step + step / 2;
    const s = i % 2 ? 1 : -1;
    // side faces (y = +-h): diagonals in xz
    for (const y of [-h, h]) {
      parts.push(new BoxGeometry(brace, 0.022, 0.022).rotateY(s * ang).translate(x, y, 0));
    }
    // top and bottom faces: diagonals in xy
    for (const z of [-h, h]) {
      parts.push(new BoxGeometry(brace, 0.022, 0.022).rotateZ(s * ang).translate(x, 0, z));
    }
  }
  const g = mergeGeometries(parts);
  parts.forEach((p) => p.dispose());
  const q = new Quaternion().setFromUnitVectors(new Vector3(1, 0, 0), dir.normalize());
  g.applyMatrix4(new Matrix4().compose(a, q, new Vector3(1, 1, 1)));
  return g;
}

export function buildLightRig(L: PoolLayout, V: VenueBounds, tier: QualityTier): LightRig {
  const group = new Group();
  group.name = 'swim:light-rig';
  const time = uniform(0);
  const under = uniform(0);
  const disposables: { dispose(): void }[] = [];
  const keep = <T extends { dispose(): void }>(x: T) => (disposables.push(x), x);
  const fixtures = rigFixtures(L, V);
  // halos, shafts and motes are lens/air effects of the real camera: the water's mirror
  // camera (below the surface) must not see them, or each lamp mirrors as a soft blob
  const lensFx = smoothstep(L.waterZ - 0.02, L.waterZ + 0.02, cameraPosition.z).mul(float(1).sub(under));
  const banks = fixtures.filter((f) => f.kind === 'bank');
  const downs = fixtures.filter((f) => f.kind === 'down');
  const m = new Matrix4();
  const q = new Quaternion();
  const one = new Vector3(1, 1, 1);
  const Z = new Vector3(0, 0, 1);

  // ---- trusses ---------------------------------------------------------------------
  const steel = keep(new MeshStandardNodeMaterial({ color: new Color(0.11, 0.115, 0.125), roughness: 0.42, metalness: 0.85 }));
  steel.name = 'swim:truss';
  const bankY = L.halfWidth + 1.7;
  const tg: BufferGeometry[] = [];
  for (const side of [-1, 1]) {
    tg.push(trussGeometry(new Vector3(V.x0 + 0.3, side * bankY, V.rigZ), new Vector3(V.x1 - 0.3, side * bankY, V.rigZ)));
  }
  for (const x of V.trussX) {
    tg.push(trussGeometry(new Vector3(x, -V.deckY - 3, V.rigZ + 0.5), new Vector3(x, V.deckY + 3, V.rigZ + 0.5), 0.6));
  }
  // hanging rods up to the roof
  for (const x of V.trussX) {
    // rods run on up through a low ceiling, so they also reach a higher hall roof
    const top = Math.max(V.ceilingZ, L.deckZ + 24);
    for (const y of [-V.deckY - 2, 0, V.deckY + 2]) tg.push(new CylinderGeometry(0.015, 0.015, top - V.rigZ, 5).rotateX(Math.PI / 2).translate(x, y, (top + V.rigZ) / 2));
  }
  const trussMesh = new Mesh(keep(mergeGeometries(tg)), steel);
  tg.forEach((g) => g.dispose());
  trussMesh.name = 'swim:trusses';
  group.add(trussMesh);

  // ---- floodlight banks: yoke + housing + 3x2 lens face ---------------------------------
  const housingGeo = keep(
    mergeGeometries([
      new BoxGeometry(0.62, 0.46, 0.3).translate(0, 0, -0.15), // body (front face at z = 0)
      new BoxGeometry(0.66, 0.5, 0.04).translate(0, 0, -0.02), // bezel
      new BoxGeometry(0.5, 0.36, 0.12).translate(0, 0, -0.36), // ballast box
      new BoxGeometry(0.04, 0.6, 0.04).translate(0.34, 0, -0.2), // yoke sides
      new BoxGeometry(0.04, 0.6, 0.04).translate(-0.34, 0, -0.2),
    ]),
  );
  const housingMat = keep(new MeshStandardNodeMaterial({ color: new Color(0.05, 0.052, 0.058), roughness: 0.35, metalness: 0.8 }));
  housingMat.name = 'swim:fixture-housing';
  const lensGeo = keep(new PlaneGeometry(0.58, 0.42).translate(0, 0, 0.003));
  const lensMat = keep(new MeshBasicNodeMaterial());
  lensMat.name = 'swim:fixture-lens';
  {
    // 3 x 2 round LED lenses with a hot core, dark between them
    const u = uv().mul(vec2(3, 2));
    const c = length(fract(u).sub(0.5)).mul(2);
    const lens = float(1).sub(smoothstep(0.72, 0.8, c));
    const core = float(1).sub(smoothstep(0.0, 0.6, c));
    const hdr = mix(float(4.0), float(22.0), core);
    lensMat.colorNode = mix(vec3(0.015, 0.016, 0.02), vec3(BANK_COLOR.r, BANK_COLOR.g, BANK_COLOR.b).mul(hdr), lens);
  }
  const housings = new InstancedMesh(housingGeo, housingMat, banks.length);
  const lenses = new InstancedMesh(lensGeo, lensMat, banks.length);
  banks.forEach((f, i) => {
    q.setFromUnitVectors(Z, f.aim.clone().sub(f.pos).normalize());
    m.compose(f.pos, q, one);
    housings.setMatrixAt(i, m);
    lenses.setMatrixAt(i, m);
  });
  housings.name = 'swim:fixture-housings';
  lenses.name = 'swim:fixture-lenses';
  housings.castShadow = false;
  group.add(housings, lenses);

  // ---- high-bay downlights under the transverse trusses ---------------------------------
  const canGeo = keep(new CylinderGeometry(0.26, 0.3, 0.32, 20, 1, true).rotateX(Math.PI / 2).translate(0, 0, 0.16));
  const canMat = keep(new MeshStandardNodeMaterial({ color: new Color(0.06, 0.062, 0.07), roughness: 0.3, metalness: 0.9, side: DoubleSide }));
  const discGeo = keep(new CylinderGeometry(0.24, 0.24, 0.01, 24).rotateX(Math.PI / 2));
  const discMat = keep(new MeshBasicNodeMaterial());
  discMat.name = 'swim:downlight';
  {
    const r = length(uv().sub(0.5)).mul(2);
    discMat.colorNode = vec3(DOWN_COLOR.r, DOWN_COLOR.g, DOWN_COLOR.b).mul(mix(float(16), float(6), smoothstep(0.2, 0.9, r)));
  }
  const cans = new InstancedMesh(canGeo, canMat, downs.length);
  const discs = new InstancedMesh(discGeo, discMat, downs.length);
  downs.forEach((f, i) => {
    cans.setMatrixAt(i, m.compose(f.pos, q.identity(), one));
    discs.setMatrixAt(i, m.compose(f.pos.clone().setZ(f.pos.z + 0.012), q.identity(), one));
  });
  cans.name = 'swim:downlight-cans';
  discs.name = 'swim:downlights';
  group.add(cans, discs);

  // ---- real lights: SpotLights from the banks ----------------------------------------
  // Each bank's light lands on the lanes of its own half and dies out within SPOT_RANGE, so
  // no cone grazes on to the far parapet and stands: the pool is the lit plane in a dark hall.
  const spots: SpotLight[] = [];
  const nSpots = tier === 'low' ? 2 : tier === 'medium' ? 4 : 8;
  const picks = pickSpread(banks, nSpots);
  const perSpot = 560 * Math.sqrt(8 / nSpots);
  for (const f of picks) {
    const s = new SpotLight(BANK_COLOR, perSpot, SPOT_RANGE, 0.44, 0.7, 2);
    s.position.copy(f.pos);
    s.target.position.set(f.aim.x, Math.sign(f.pos.y) * L.laneWidth * 1.3, L.waterZ);
    s.castShadow = false;
    s.name = 'swim:spot';
    group.add(s, s.target);
    spots.push(s);
  }

  // the touch: the finish wall is lit hard for the timing and photo-finish cameras, from the
  // last bank on each side
  if (tier !== 'low') {
    for (const side of [-1, 1]) {
      const f = banks.filter((b) => Math.sign(b.pos.y) === side).sort((a, b) => b.pos.x - a.pos.x)[0];
      if (!f) continue;
      const s = new SpotLight(BANK_COLOR, 320, SPOT_RANGE + 4, 0.3, 0.6, 2);
      s.position.copy(f.pos);
      s.target.position.set(L.padX - 1.4, -side * 1.5, L.waterZ);
      s.castShadow = false;
      s.name = 'swim:finish-spot';
      group.add(s, s.target);
      spots.push(s);
    }
  }

  // ---- halos: soft glow around every emitter, strongest looking into the beam -----------
  if (tier !== 'low') {
    const n = fixtures.length;
    const pos = new Float32Array(n * 3);
    const aim = new Float32Array(n * 4);
    fixtures.forEach((f, i) => {
      const d = f.aim.clone().sub(f.pos).normalize();
      const p = f.pos.clone().addScaledVector(d, 0.08);
      pos.set([p.x, p.y, p.z], i * 3);
      aim.set([d.x, d.y, d.z, f.kind === 'bank' ? 1 : 0.6], i * 4);
    });
    const P = instancedBufferAttribute<'vec3'>(new InstancedBufferAttribute(pos, 3), 'vec3');
    const A = instancedBufferAttribute<'vec4'>(new InstancedBufferAttribute(aim, 4), 'vec4');
    // G-buffer-safe additive light (alpha 0): blended sprite velocities and normals would
    // smear the frame under motion blur and TRAA
    const mat = keep(makeAdditive(new SpriteNodeMaterial()));
    mat.name = 'swim:halos';
    mat.positionNode = P;
    const toCam = normalize(cameraPosition.sub(P));
    const facing = clamp(dot(toCam, A.xyz), 0, 1);
    mat.scaleNode = A.w.mul(mix(float(0.9), float(2.6), pow(facing, 2.0)));
    const r = length(uv().sub(0.5)).mul(2);
    const glow = pow(clamp(float(1).sub(r), 0, 1), 3.0).mul(0.9).add(pow(clamp(float(1).sub(r), 0, 1), 12.0).mul(3.0));
    const k = mix(float(0.12), float(1.0), pow(facing, 1.5)).mul(lensFx);
    mat.colorNode = vec4(vec3(1.0, 0.96, 0.9).mul(glow).mul(k).mul(0.55), 1);
    const halos = new Sprite(mat);
    halos.count = n;
    halos.frustumCulled = false;
    halos.renderOrder = 40;
    halos.name = 'swim:halos';
    group.add(halos);
  }

  // ---- light shafts: camera-facing beam cards down each beam -----------------------------
  // Each beam is one quad whose long axis follows the beam and whose width (the cone radius
  // at that distance) always faces the camera, so the shaft has soft edges from any angle.
  if (tier !== 'low') {
    // shafts only from the floodlight banks: a few broad beams read as haze, thirty read as a concert
    const coneList = banks;
    const nb = coneList.length;
    const pos = new Float32Array(nb * 4 * 3);
    const uvs = new Float32Array(nb * 4 * 2);
    const apex = new Float32Array(nb * 4 * 4); // xyz + kind
    const axis = new Float32Array(nb * 4 * 4); // dir + length
    const idx: number[] = [];
    coneList.forEach((f, i) => {
      const d = f.aim.clone().sub(f.pos);
      const len = d.length();
      d.normalize();
      const kind = f.kind === 'bank' ? 1 : 0;
      for (let c = 0; c < 4; c++) {
        const k = i * 4 + c;
        uvs.set([c % 2 === 0 ? -1 : 1, c < 2 ? 0 : 1], k * 2);
        apex.set([f.pos.x, f.pos.y, f.pos.z, kind], k * 4);
        axis.set([d.x, d.y, d.z, len], k * 4);
        pos.set([f.pos.x, f.pos.y, f.pos.z], k * 3);
      }
      const b = i * 4;
      idx.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
    });
    const geo = keep(new BufferGeometry());
    geo.setAttribute('position', new BufferAttribute(pos, 3));
    geo.setAttribute('uv', new BufferAttribute(uvs, 2));
    geo.setAttribute('beamApex', new BufferAttribute(apex, 4));
    geo.setAttribute('beamAxis', new BufferAttribute(axis, 4));
    geo.setIndex(idx);
    const A = attribute<'vec4'>('beamApex', 'vec4');
    const X = attribute<'vec4'>('beamAxis', 'vec4');
    const mat = keep(makeAdditive(new MeshBasicNodeMaterial({ side: DoubleSide })));
    mat.name = 'swim:shafts';
    const u = uv();
    const along = u.y; // 0 at the lamp, 1 at the water
    const spread = mix(float(0.3), float(0.42), A.w);
    const rad = mix(float(0.3), X.w.mul(spread).mul(0.8), along);
    const mid = A.xyz.add(X.xyz.mul(X.w.mul(along)));
    const side = normalize(cross(X.xyz, cameraPosition.sub(mid)));
    mat.positionNode = mid.add(side.mul(rad).mul(u.x));
    // soft gaussian across the beam, bright near the lamp, fading out before the water
    const across = exp(u.x.mul(u.x).mul(-2.6));
    const head = smoothstep(0.0, 0.06, along);
    const tail = float(1).sub(smoothstep(0.35, 0.95, along));
    const wp = positionWorld;
    const streaks = mx_noise_float(vec3(u.x.mul(2.2).add(A.x.mul(1.7)), along.mul(1.6).sub(time.mul(0.05)), A.y.mul(0.37))).mul(0.35).add(0.75);
    const toCam = normalize(cameraPosition.sub(wp));
    const endOn = float(1).sub(pow(abs(dot(toCam, X.xyz)), 6.0));
    const camDist = length(cameraPosition.sub(wp));
    const near = smoothstep(1.0, 5.0, camDist);
    // narrow near the lamp means denser light per unit width
    const density = float(0.6).div(rad.add(0.6));
    const gain = mix(float(0.1), float(0.15), A.w);
    const k = across.mul(head).mul(tail).mul(streaks).mul(endOn).mul(near).mul(density).mul(gain).mul(lensFx);
    mat.colorNode = vec4(vec3(0.85, 0.9, 1.0).mul(k), 1);
    const shafts = new Mesh(geo, mat);
    shafts.name = 'swim:shafts';
    shafts.renderOrder = 30;
    shafts.frustumCulled = false;
    group.add(shafts);

    // dust motes, seeded only inside the beams
    const R = rng(91, coneList.length);
    const nDust = tier === 'ultra' ? 900 : 550;
    const base = new Float32Array(nDust * 4);
    const tmp = new Vector3();
    const ax = new Vector3();
    const u1 = new Vector3();
    const u2 = new Vector3();
    for (let i = 0; i < nDust; i++) {
      const f = coneList[Math.floor(R() * coneList.length)];
      ax.copy(f.aim).sub(f.pos);
      const len = ax.length();
      ax.normalize();
      u1.set(ax.z, 0, -ax.x);
      if (u1.lengthSq() < 1e-4) u1.set(1, 0, 0);
      u1.normalize();
      u2.crossVectors(ax, u1);
      const t = 0.12 + R() * 0.8;
      const cone = (f.kind === 'bank' ? 0.29 : 0.24) * len * t;
      const rad = cone * Math.sqrt(R()) * 0.8;
      const a = R() * Math.PI * 2;
      tmp.copy(f.pos).addScaledVector(ax, len * t).addScaledVector(u1, Math.cos(a) * rad).addScaledVector(u2, Math.sin(a) * rad);
      if (tmp.z < L.deckZ + 0.4) continue;
      // brightness: centre of the beam glows most
      base.set([tmp.x, tmp.y, tmp.z, 1 - (rad / (cone + 1e-3)) * 0.7], i * 4);
    }
    const B = instancedBufferAttribute<'vec4'>(new InstancedBufferAttribute(base, 4), 'vec4');
    const dmat = keep(makeAdditive(new SpriteNodeMaterial()));
    dmat.name = 'swim:dust';
    const seed = float(instanceIndex).mul(0.6180339);
    const wob = vec3(
      sin(time.mul(0.17).add(seed.mul(6.1))).mul(0.18),
      sin(time.mul(0.13).add(seed.mul(9.7))).mul(0.18),
      sin(time.mul(0.09).add(seed.mul(4.3))).mul(0.12),
    );
    const p = B.xyz.add(wob);
    dmat.positionNode = p;
    dmat.scaleNode = fract(seed.mul(13.7)).mul(0.035).add(0.012);
    const d = length(cameraPosition.sub(p));
    const fade = smoothstep(0.8, 2.5, d).mul(float(1).sub(smoothstep(9.0, 22.0, d)));
    const tw = sin(time.mul(1.3).add(seed.mul(17.0))).mul(0.35).add(0.65);
    const r = length(uv().sub(0.5)).mul(2);
    const soft = pow(clamp(float(1).sub(r), 0, 1), 1.5).mul(fade).mul(lensFx).mul(max(B.w, 0));
    dmat.colorNode = vec4(vec3(1.0, 0.96, 0.88).mul(B.w.mul(tw).mul(0.3)).mul(soft), 1);
    const dust = new Sprite(dmat);
    dust.count = nDust;
    dust.frustumCulled = false;
    dust.renderOrder = 31;
    dust.name = 'swim:dust';
    group.add(dust);
  }

  return {
    group,
    fixtures,
    spots,
    time,
    under,
    dispose() {
      disposables.forEach((x) => x.dispose());
      for (const s of spots) s.dispose();
      housings.dispose();
      lenses.dispose();
      cans.dispose();
      discs.dispose();
      group.removeFromParent();
    },
  };
}

/** n items spread evenly over each half of the list (both sides lit). */
function pickSpread<T>(list: T[], n: number): T[] {
  if (n >= list.length) return list.slice();
  const half = Math.floor(list.length / 2);
  const per = Math.max(1, Math.floor(n / 2));
  const out: T[] = [];
  for (const [a, len] of [
    [0, half],
    [half, list.length - half],
  ]) {
    for (let k = 0; k < per; k++) out.push(list[a + Math.min(len - 1, Math.round(((k + 0.5) * len) / per - 0.5))]);
  }
  return out;
}

