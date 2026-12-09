// Floodlighting: four roof-mounted floodlight banks (instanced lamp heads on steel frames),
// each a SpotLight aimed at its own part of the straight so the illuminance rolls by about
// +-30% along the lanes; the first home-straight bank casts shadows, and on ultra one far-roof
// bank as well. Each bank also throws a soft volumetric beam through the haze (additive cone,
// streaks drifting with broadcast time).
import {
  BoxGeometry,
  CircleGeometry,
  Color,
  CylinderGeometry,
  Group,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  MeshStandardNodeMaterial,
  Quaternion,
  SpotLight,
  Vector3,
} from 'three/webgpu';
import {
  abs,
  atan,
  dot,
  float,
  mix,
  normalView,
  normalize,
  positionLocal,
  positionView,
  positionWorld,
  pow,
  smoothstep,
  texture,
  uniform,
  vec2,
  vec3,
} from 'three/tsl';
import type { QualityTier } from '../../../../core/types';
import { wetTexture } from '../textures';
import { type VenueUniforms, makeAdditive } from './common';

export interface BankSpec {
  pos: Vector3;
  aim: Vector3;
  intensity: number;
  castShadow: boolean;
  /** beam brightness */
  beam: number;
}

export interface FloodBuild {
  group: Group;
  lights: SpotLight[];
  banks: BankSpec[];
  dispose(): void;
}

const Z = new Vector3(0, 0, 1);
const FLOOD = new Color('#fff3e2'); // ~5600 K through a warm lens

function bankBasis(b: BankSpec): Quaternion {
  // bank face normal points at the aim; lamps sit on the face plane
  const fwd = b.aim.clone().sub(b.pos).normalize();
  const right = new Vector3().crossVectors(Z, fwd).normalize();
  const up = new Vector3().crossVectors(fwd, right).normalize();
  return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(right, up, fwd));
}

export function buildFloodlights(banks: BankSpec[], u: VenueUniforms, tier: QualityTier): FloodBuild {
  const group = new Group();
  group.name = 'venue:floodlights';
  const disposables: { dispose(): void }[] = [];
  const keep = <T extends { dispose(): void }>(x: T): T => (disposables.push(x), x);
  const rows = 4;
  const cols = 10;
  const pitch = 0.82;
  const lensR = 0.3;

  // lamp heads: housing (dark metal), blazing lens
  const housingGeo = keep(new CylinderGeometry(lensR * 1.15, lensR * 0.95, 0.5, 14, 1, false).rotateX(Math.PI / 2).translate(0, 0, -0.24));
  const lensGeo = keep(new CircleGeometry(lensR, 18).translate(0, 0, 0.015));
  const housingMat = keep(new MeshStandardNodeMaterial({ color: 0x2a2d33, roughness: 0.45, metalness: 0.7 }));
  const lensMat = keep(new MeshBasicNodeMaterial());
  const rr = positionLocal.xy.length().div(lensR);
  lensMat.colorNode = vec3(FLOOD.r, FLOOD.g, FLOOD.b).mul(14).mul(mix(float(1.25), float(0.3), smoothstep(0.25, 1.0, rr)));
  lensMat.fog = false;
  const n = banks.length * rows * cols;
  const housing = new InstancedMesh(housingGeo, housingMat, n);
  const lens = new InstancedMesh(lensGeo, lensMat, n);
  const frameGeo = keep(new BoxGeometry(cols * pitch + 0.8, rows * pitch + 0.8, 0.35).translate(0, 0, -0.6));
  const frameMat = keep(new MeshStandardNodeMaterial({ color: 0x3a3e45, roughness: 0.55, metalness: 0.6 }));
  const legGeo = keep(new BoxGeometry(0.35, 0.35, 1));
  const m = new Matrix4();
  const one = new Vector3(1, 1, 1);
  let k = 0;
  const lights: SpotLight[] = [];
  banks.forEach((b, bi) => {
    const q = bankBasis(b);
    const right = new Vector3(1, 0, 0).applyQuaternion(q);
    const up = new Vector3(0, 1, 0).applyQuaternion(q);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const p = b.pos
          .clone()
          .addScaledVector(right, (c - (cols - 1) / 2) * pitch)
          .addScaledVector(up, (r - (rows - 1) / 2) * pitch);
        m.compose(p, q, one);
        housing.setMatrixAt(k, m);
        lens.setMatrixAt(k, m);
        k++;
      }
    }
    const frame = new Mesh(frameGeo, frameMat);
    frame.position.copy(b.pos);
    frame.quaternion.copy(q);
    group.add(frame);
    // two legs down to the roof
    for (const s of [-1, 1]) {
      const leg = new Mesh(legGeo, frameMat);
      const foot = b.pos.clone().addScaledVector(right, s * cols * pitch * 0.35);
      const h = 4.2;
      leg.position.set(foot.x, foot.y, foot.z - h / 2 - 0.6);
      leg.scale.set(1, 1, h);
      group.add(leg);
    }

    // shadow banks keep a tighter cone (shadow-map texels on the lanes); the others flood the
    // whole infield
    const light = new SpotLight(FLOOD, b.intensity, 0, b.castShadow ? 0.42 : 0.56, 0.7, 2);
    light.position.copy(b.pos);
    light.target.position.copy(b.aim);
    light.castShadow = b.castShadow;
    if (b.castShadow) {
      const size = tier === 'ultra' ? 4096 : 2048;
      light.shadow.mapSize.set(size, size);
      light.shadow.camera.near = 20;
      light.shadow.camera.far = 220;
      light.shadow.bias = -0.00015;
      light.shadow.normalBias = 0.03;
      light.shadow.radius = 2;
    }
    light.name = `flood:${bi}`;
    group.add(light, light.target);
    lights.push(light);
  });
  for (const mesh of [housing, lens]) {
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
    group.add(mesh);
  }
  lens.name = 'flood:lens';

  // volumetric beams
  const noise = wetTexture();
  banks.forEach((b, bi) => {
    if (b.beam <= 0) return;
    const len = b.pos.distanceTo(b.aim) * 0.97;
    const r0 = 3.2;
    const r1 = r0 + Math.tan(0.2) * len;
    const geo = keep(new CylinderGeometry(r0, r1, len, 40, 1, true).translate(0, -len / 2, 0));
    const mat = keep(makeAdditive(new MeshBasicNodeMaterial()));
    const t = positionLocal.y.negate().div(len).clamp(0, 1);
    const ang = atan(positionLocal.z, positionLocal.x);
    const facing = abs(dot(normalize(normalView), normalize(positionView.negate())));
    const drift = u.T.mul(0.05);
    // streaks from the tiling noise texture (whole tiles round the cone, so no seam)
    const s1 = texture(noise, vec2(ang.mul(3 / (2 * Math.PI)), t.mul(2.2).sub(drift).add(bi * 0.37))).r;
    const s2 = texture(noise, vec2(ang.mul(9 / (2 * Math.PI)), t.mul(5.0).add(drift.mul(0.7)).add(bi * 0.21))).g;
    const streaks = mix(float(0.2), float(1.4), smoothstep(0.3, 0.7, s1.mul(0.6).add(s2.mul(0.4))));
    const along = smoothstep(0.0, 0.08, t).mul(smoothstep(1.0, 0.55, t)).div(t.mul(2.5).add(1));
    // beams die out low over the field (the haze is lit, not the turf)
    const low = smoothstep(2.0, 9.0, positionWorld.z);
    const k = uniform(b.beam);
    mat.colorNode = vec3(FLOOD.r, FLOOD.g, FLOOD.b).mul(k).mul(pow(facing, float(1.4))).mul(along).mul(streaks).mul(low);
    const mesh = new Mesh(geo, mat);
    mesh.position.copy(b.pos);
    mesh.quaternion.setFromUnitVectors(new Vector3(0, -1, 0), b.aim.clone().sub(b.pos).normalize());
    mesh.renderOrder = 10;
    mesh.name = `flood:beam${bi}`;
    group.add(mesh);
  });

  return {
    group,
    lights,
    banks,
    dispose() {
      disposables.forEach((d) => d.dispose());
      lights.forEach((l) => l.dispose());
      group.removeFromParent();
    },
  };
}
