// Floodlight kit: hundreds of instanced lamp heads (dark housing + blazing lens), and soft
// volumetric beam cones whose streaks drift slowly through the haze.
import {
  type BufferGeometry,
  CircleGeometry,
  Color,
  CylinderGeometry,
  Float32BufferAttribute,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  Quaternion,
  Sprite,
  SpriteNodeMaterial,
  Vector3,
} from 'three/webgpu';
import {
  abs,
  atan,
  attribute,
  cameraPosition,
  dot,
  exp,
  float,
  instancedBufferAttribute,
  max,
  mix,
  mx_noise_float,
  normalView,
  normalize,
  positionLocal,
  positionView,
  positionWorld,
  pow,
  sin,
  smoothstep,
  time,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { additiveMaterial, makeAdditive } from './materials';

export interface LampSpec {
  pos: Vector3;
  /** unit aim direction */
  dir: Vector3;
}

const Z = new Vector3(0, 0, 1);

/** Grid of lamps on a head frame centred at `center`, facing `aim`. */
export function lampGrid(center: Vector3, aim: Vector3, rows: number, cols: number, spacing: number, spread = 0.12): LampSpec[] {
  const fwd = new Vector3().subVectors(aim, center).normalize();
  const right = new Vector3().crossVectors(fwd, Z).normalize();
  if (right.lengthSq() < 1e-6) right.set(1, 0, 0);
  const upv = new Vector3().crossVectors(right, fwd).normalize();
  const out: LampSpec[] = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const u = c - (cols - 1) / 2;
      const v = r - (rows - 1) / 2;
      const pos = center.clone().addScaledVector(right, u * spacing).addScaledVector(upv, v * spacing);
      // fan the aim a little across the field
      const dir = fwd
        .clone()
        .addScaledVector(right, (u / Math.max(1, cols)) * spread * 2)
        .addScaledVector(upv, (v / Math.max(1, rows)) * spread)
        .normalize();
      out.push({ pos, dir });
    }
  }
  return out;
}

export interface LampOptions {
  color?: Color;
  intensity?: number;
  /** lens radius (m) */
  radius?: number;
}

/** All lamp heads of a venue as two instanced meshes (housing, lens). */
export function buildLamps(lamps: LampSpec[], o: LampOptions = {}): Group {
  const g = new Group();
  g.name = 'lamps';
  if (!lamps.length) return g;
  const r = o.radius ?? 0.32;
  const housingGeo: BufferGeometry = mergeGeometries([
    new CylinderGeometry(r * 1.12, r * 0.9, r * 1.4, 14, 1, false).rotateX(Math.PI / 2).translate(0, 0, -r * 0.7).toNonIndexed(),
    new CylinderGeometry(r * 1.2, r * 1.2, r * 0.18, 14, 1, true).rotateX(Math.PI / 2).translate(0, 0, r * 0.05).toNonIndexed(),
  ])!;
  const lensGeo = new CircleGeometry(r * 1.02, 16).translate(0, 0, 0.012);
  const housingMat = new MeshStandardNodeMaterial({ color: new Color('#2a2d33'), roughness: 0.45, metalness: 0.7 });
  const lensMat = new MeshBasicNodeMaterial();
  const k = uniform(o.intensity ?? 90);
  const c = uniform(o.color ?? new Color('#fff4e0'));
  // hot centre, slightly cooler rim (reflector), so the lens reads as a lamp not a dot
  const rr = positionLocal.xy.length().div(r);
  lensMat.colorNode = c.mul(k).mul(mix(float(1.2), float(0.35), smoothstep(0.3, 1.0, rr)));
  const housing = new InstancedMesh(housingGeo, housingMat, lamps.length);
  const lens = new InstancedMesh(lensGeo, lensMat, lamps.length);
  const m = new Matrix4();
  const q = new Quaternion();
  const one = new Vector3(1, 1, 1);
  lamps.forEach((l, i) => {
    q.setFromUnitVectors(Z, l.dir);
    m.compose(l.pos, q, one);
    housing.setMatrixAt(i, m);
    lens.setMatrixAt(i, m);
  });
  for (const mesh of [housing, lens]) {
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
  }
  housing.castShadow = false;
  housing.name = 'lamps:housing';
  lens.name = 'lamps:lens';
  g.add(housing, lens);
  return g;
}

export interface BeamSpec {
  apex: Vector3;
  /** unit direction */
  dir: Vector3;
  length: number;
  /** half angle (rad) */
  angle: number;
  /** emitter radius at the apex (m) */
  radius?: number;
  intensity: number;
  color?: Color;
}

/** Soft volumetric light cones (additive). One mesh per beam; cheap and backend-agnostic. */
export function buildBeams(beams: BeamSpec[]): Group {
  const g = new Group();
  g.name = 'beams';
  beams.forEach((b, i) => {
    const r0 = b.radius ?? 1.2;
    const r1 = r0 + Math.tan(b.angle) * b.length;
    const geo = new CylinderGeometry(r0, r1, b.length, 32, 1, true).translate(0, -b.length / 2, 0);
    const mat = additiveMaterial();
    // per-beam values are uniforms, not constants: every beam compiles to the same program
    const k = uniform(b.intensity);
    const c = uniform(b.color ?? new Color('#fff1da'));
    const len = uniform(b.length);
    const seed = uniform(i);
    const t = positionLocal.y.negate().div(len).clamp(0, 1);
    const ang = atan(positionLocal.z, positionLocal.x);
    const viewDir = normalize(positionView.negate());
    const facing = abs(dot(normalize(normalView), viewDir));
    const streak = mx_noise_float(vec3(ang.mul(4.0), t.mul(1.6).sub(time.mul(0.04)), seed.mul(3.7))).mul(0.5).add(0.5);
    const streak2 = mx_noise_float(vec3(ang.mul(11.0), t.mul(3.0).add(time.mul(0.03)), seed.mul(1.3).add(9))).mul(0.5).add(0.5);
    const shafts = mix(float(0.35), float(1.25), streak.mul(0.65).add(streak2.mul(0.35)));
    const along = smoothstep(0.0, 0.06, t).mul(smoothstep(1.0, 0.45, t)).div(t.mul(3.5).add(1));
    mat.colorNode = c.mul(k).mul(pow(facing, float(1.6))).mul(along).mul(shafts).mul(1.5);
    const mesh = new Mesh(geo, mat);
    mesh.position.copy(b.apex);
    mesh.quaternion.setFromUnitVectors(new Vector3(0, -1, 0), b.dir);
    mesh.renderOrder = 10;
    mesh.name = `beam:${i}`;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    g.add(mesh);
  });
  return g;
}

export interface BeamFieldOptions {
  /** beams fade out over this height (m) above the ground instead of slicing into it */
  groundFade?: number;
  /** beams fade out within this distance (m) of the camera */
  nearFade?: number;
  /** overall intensity scale */
  intensity?: number;
}

/**
 * Many soft light cones in one draw. Each beam is an open cone drawn from both sides; every
 * fragment works out the analytic chord its view ray cuts through that cone, so a beam is
 * brightest where the lens looks through the most lit air: down its core seen side-on, and
 * far brighter seen along its axis toward the lamp (forward scattering), with soft edges
 * where the chord shrinks to nothing. Brightness falls off with distance from the lamp,
 * breaks into slow drifting shafts, and fades out before the ground and the lens, so no
 * hard intersection lines show. Additive, G-buffer safe, identical on WebGPU and WebGL2.
 */
export function buildBeamField(beams: BeamSpec[], o: BeamFieldOptions = {}): Mesh {
  const parts: BufferGeometry[] = [];
  const m4 = new Matrix4();
  const q = new Quaternion();
  const down = new Vector3(0, -1, 0);
  const one = new Vector3(1, 1, 1);
  beams.forEach((b, i) => {
    const r0 = b.radius ?? 1.2;
    const r1 = r0 + Math.tan(b.angle) * b.length;
    const geo = new CylinderGeometry(r0, r1, b.length, 28, 6, true).translate(0, -b.length / 2, 0).toNonIndexed();
    const pos = geo.getAttribute('position');
    const n = pos.count;
    const t = new Float32Array(n);
    const ang = new Float32Array(n);
    const meta = new Float32Array(n * 2);
    const shape = new Float32Array(n * 3);
    const apex = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);
    const dirs = new Float32Array(n * 3);
    const c = b.color ?? new Color('#fff1da');
    for (let k = 0; k < n; k++) {
      t[k] = Math.min(1, Math.max(0, -pos.getY(k) / b.length));
      ang[k] = Math.atan2(pos.getZ(k), pos.getX(k));
      meta[k * 2] = i * 7.31 + 0.7;
      meta[k * 2 + 1] = b.intensity;
      shape.set([r0, Math.tan(b.angle), b.length], k * 3);
      apex.set([b.apex.x, b.apex.y, b.apex.z], k * 3);
      colors.set([c.r, c.g, c.b], k * 3);
      dirs.set([b.dir.x, b.dir.y, b.dir.z], k * 3);
    }
    geo.setAttribute('beamT', new Float32BufferAttribute(t, 1));
    geo.setAttribute('beamA', new Float32BufferAttribute(ang, 1));
    geo.setAttribute('beamM', new Float32BufferAttribute(meta, 2));
    geo.setAttribute('beamS', new Float32BufferAttribute(shape, 3));
    geo.setAttribute('beamO', new Float32BufferAttribute(apex, 3));
    geo.setAttribute('beamC', new Float32BufferAttribute(colors, 3));
    geo.setAttribute('beamD', new Float32BufferAttribute(dirs, 3));
    geo.deleteAttribute('uv');
    geo.deleteAttribute('normal');
    q.setFromUnitVectors(down, b.dir);
    m4.compose(b.apex, q, one);
    geo.applyMatrix4(m4);
    parts.push(geo);
  });
  const geo = mergeGeometries(parts)!;
  parts.forEach((g) => g.dispose());
  const mat = additiveMaterial();
  const t = attribute('beamT', 'float');
  const ang = attribute('beamA', 'float');
  const meta = attribute('beamM', 'vec2');
  const shape = attribute('beamS', 'vec3');
  const apex = attribute('beamO', 'vec3');
  const col = attribute('beamC', 'vec3');
  const bdir = attribute('beamD', 'vec3');
  const k = uniform(o.intensity ?? 1);
  // closest approach of the view ray to the beam axis, then the chord through the cone's
  // local radius there (a cylinder of that radius, cut at the ray's angle to the axis)
  const ray = normalize(positionWorld.sub(cameraPosition));
  const w = cameraPosition.sub(apex);
  const b = dot(ray, bdir);
  const dRay = dot(ray, w);
  const eAx = dot(bdir, w);
  const denom = max(float(1).sub(b.mul(b)), 1e-4);
  const sRay = b.mul(eAx).sub(dRay).div(denom);
  const sAx = eAx.sub(b.mul(dRay)).div(denom).clamp(0, shape.z);
  const miss = w.add(ray.mul(sRay)).sub(bdir.mul(sAx)).length();
  const radius = shape.x.add(shape.y.mul(sAx));
  const across = miss.div(radius).clamp(0, 1);
  const chord = float(1).sub(across.mul(across)).sqrt().div(denom.sqrt()).min(shape.z.div(radius.mul(2)));
  // side-on core = 1; looking up the beam the lit path saturates softly instead of blowing out
  const depth = chord.div(chord.mul(0.38).add(1)).mul(smoothstep(1.0, 0.55, across));
  // forward scattering toward the lamp: a beam glows when the lens looks up it, and all but
  // vanishes seen from behind the lamp (the near-side banks never veil the frame)
  const scatter = pow(b.negate().mul(0.5).add(0.5), float(3.0)).mul(1.6).add(0.08);
  // slow shafts: a few sines round the cone drifting along it (cheap, no noise lookups)
  const ph = meta.x;
  const shaftsRaw = sin(ang.mul(5).add(ph).add(t.mul(2.2)).sub(time.mul(0.11)))
    .mul(0.55)
    .add(sin(ang.mul(13).sub(ph.mul(1.7)).add(time.mul(0.07))).mul(0.3))
    .mul(0.5)
    .add(0.5);
  const shafts = shaftsRaw.mul(0.9).add(0.45);
  const along = smoothstep(0.0, 0.04, t).mul(smoothstep(1.0, 0.45, t)).div(t.mul(2.5).add(1));
  const ground = smoothstep(0.0, o.groundFade ?? 5, positionWorld.z);
  // a beam the lens sits in or right beside fades out as a whole (a per-fragment fade would
  // punch a lens-shaped hole in its veil): the camera's clearance from this cone's surface
  const nf = o.nearFade ?? 6;
  const camAx = eAx.clamp(0, shape.z);
  const clearance = w.sub(bdir.mul(camAx)).length().sub(shape.x.add(shape.y.mul(camAx)));
  const near = smoothstep(nf * 0.25, nf * 1.25, clearance).mul(smoothstep(1.5, 4.0, positionWorld.sub(cameraPosition).length()));
  // both faces of the cone carry the same chord: each adds half
  mat.colorNode = col.mul(meta.y).mul(k).mul(depth).mul(along).mul(shafts).mul(scatter).mul(ground).mul(near).mul(1.1);
  const mesh = new Mesh(geo, mat);
  mesh.renderOrder = 10;
  mesh.name = 'beams:field';
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  mesh.frustumCulled = false;
  mesh.userData.intensity = k;
  return mesh;
}

export interface GlareSpec {
  pos: Vector3;
  /** unit aim direction of the lamp bank */
  dir: Vector3;
  /** halo size (m) */
  size: number;
  intensity: number;
}

/**
 * Lens glare of floodlight banks: one camera-facing sprite per bank with a hot core, a soft
 * halo and a short horizontal streak, as bright as the camera sits inside the bank's beam
 * (lamps seen from behind stay dark). Gives the lamps their blaze on every tier, including
 * WebGL2 where bloom is the only other glow.
 */
export function buildGlare(list: GlareSpec[], color = new Color('#fff2dc')): Sprite {
  const n = Math.max(1, list.length);
  const posA = new Float32Array(n * 4);
  const dirA = new Float32Array(n * 4);
  list.forEach((g, i) => {
    posA.set([g.pos.x, g.pos.y, g.pos.z, g.size], i * 4);
    dirA.set([g.dir.x, g.dir.y, g.dir.z, g.intensity], i * 4);
  });
  const P = instancedBufferAttribute(new InstancedBufferAttribute(posA, 4)) as unknown as ReturnType<typeof vec4>;
  const D = instancedBufferAttribute(new InstancedBufferAttribute(dirA, 4)) as unknown as ReturnType<typeof vec4>;
  const mat = new SpriteNodeMaterial();
  makeAdditive(mat);
  mat.depthTest = true;
  const toCam = normalize(cameraPosition.sub(P.xyz));
  const inBeam = pow(max(dot(toCam, D.xyz), 0), float(6));
  const c = uniform(color);
  // sprite is 4:1 wide: halo in aspect-corrected coordinates, streak along x
  const q = uv().sub(0.5).mul(vec2(4, 1));
  const r2 = dot(q, q);
  const core = exp(r2.mul(-90));
  const halo = exp(r2.mul(-7)).mul(0.25);
  const streak = exp(abs(q.y).mul(-40)).mul(exp(abs(q.x).mul(-1.6))).mul(0.35);
  mat.colorNode = vec4(c.mul(core.add(halo).add(streak)).mul(D.w).mul(inBeam), 1);
  mat.positionNode = P.xyz;
  mat.scaleNode = vec2(P.w.mul(4), P.w);
  const sprite = new Sprite(mat);
  sprite.count = list.length;
  sprite.frustumCulled = false;
  sprite.renderOrder = 11;
  sprite.name = 'beams:glare';
  return sprite;
}
