// Swim caps: each entrant wears a glossy silicone cap in its model's accent colour with a
// thin lit band around the brim. From the rail and overhead rigs the caps are what tells the
// lanes apart; under water (where the blue absorbs the paint on the robot) the lit band
// keeps the team colour readable. The cap rides on the head (torso_link body).
import { Color, Group, Mesh, MeshPhysicalNodeMaterial, SphereGeometry } from 'three/webgpu';
import { float, mix, positionGeometry, smoothstep, uniform } from 'three/tsl';
import type { Entrant } from '../../entrants/entrant';

/** Cap dome in the torso_link frame (m): centre and radii, from the head_link mesh bounds. */
export const CAP = { x: 0.006, z: 0.43, rx: 0.084, ry: 0.088, rz: 0.072 } as const;
/** polar extent of the dome (rad from the crown): a little past the equator over the ears */
const CAP_THETA = Math.PI * 0.56;

export interface Caps {
  group: Group;
  /** brightness of the lit brim band (raise under water) */
  glow: { value: number };
  /** re-reads each entrant's colour (liveries can change after the scene is built) */
  refresh(): void;
  dispose(): void;
}

/** Accent colour of an entrant's livery (per model), else its provider colour. */
export function capColor(e: Entrant): Color {
  const team = e.info.team as { accent?: string; primary: string };
  return new Color(team.accent ?? team.primary);
}

export function buildCaps(entrants: Entrant[]): Caps {
  const group = new Group();
  group.name = 'swim:caps';
  const glow = uniform(1);
  const geo = new SphereGeometry(1, 32, 14, 0, Math.PI * 2, 0, CAP_THETA);
  geo.rotateX(Math.PI / 2); // pole along +z
  const materials: MeshPhysicalNodeMaterial[] = [];
  const meshes: Mesh[] = [];
  const colors: { e: Entrant; u: { value: Color } }[] = [];
  entrants.forEach((e) => {
    const id = e.kin.bodyIndex('torso_link');
    if (id < 0) return;
    const c = uniform(capColor(e));
    colors.push({ e, u: c });
    const mat = new MeshPhysicalNodeMaterial({ roughness: 0.32, clearcoat: 0.7, clearcoatRoughness: 0.12, metalness: 0 });
    mat.name = `swim:cap:${e.info.lane}`;
    // unit-sphere geometry z: 1 at the crown, cos(CAP_THETA) at the brim
    const gz = positionGeometry.z;
    const brimZ = Math.cos(CAP_THETA);
    const band = smoothstep(brimZ + 0.02, brimZ + 0.07, gz).mul(smoothstep(brimZ + 0.2, brimZ + 0.13, gz));
    const col = c;
    mat.colorNode = mix(col, col.mul(0.35).add(0.6), band.mul(0.5));
    mat.emissiveNode = col.mul(band.mul(glow).mul(2.2).add(float(0.05)));
    materials.push(mat);
    const cap = new Mesh(geo, mat);
    cap.name = `swim:cap:${e.info.lane}`;
    cap.position.set(CAP.x, 0, CAP.z);
    cap.scale.set(CAP.rx, CAP.ry, CAP.rz);
    cap.castShadow = true;
    e.attach(id, cap);
    meshes.push(cap);
  });
  return {
    group,
    glow,
    refresh() {
      for (const { e, u } of colors) u.value.copy(capColor(e));
    },
    dispose() {
      for (const m of meshes) m.removeFromParent();
      geo.dispose();
      materials.forEach((m) => m.dispose());
    },
  };
}
