// G1 rig: meshes from g1.glb (one node per MuJoCo mesh, vertices in the compiled mesh
// frame) placed by the header geom pos/quat, wearing the shared PBR part materials
// (materials.ts) and the entrant's team livery (per-object uniforms + atlas cell);
// capsule placeholders when the asset or a mesh is missing.
import { type BufferGeometry, CapsuleGeometry, Color, Matrix4, Mesh, type Object3D, PropertyBinding } from 'three/webgpu';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { type GeomFactory, isVisibleGeom } from '../core/geoms';
import type { OlyrGeom, QualityTier, StageContext } from '../core/types';
import type { Entrant } from '../entrants/entrant';
import { applyMjPose } from '../kinematics/convert';
import { asLivery } from '../teams/registry';
import { LiveryAtlas, SLOTS } from './livery';
import { RobotMaterials } from './materials';
import { type ActuatorAxis, actuatorAxes, bakeRobotGeometry, faceplateGeometry, partForMesh, sideOfMesh } from './regions';

export const ROBOT_ASSET_URL = 'assets/g1.glb';

export interface RobotAssets {
  url: string;
  meshes: Map<string, BufferGeometry>;
}

export async function loadRobotAssets(
  ctx: Pick<StageContext, 'loadGLTF'>,
  url = ROBOT_ASSET_URL,
): Promise<RobotAssets | null> {
  let gltf;
  try {
    gltf = await ctx.loadGLTF(url);
  } catch (err) {
    console.info(`[robot] ${url} unavailable, using capsule placeholders (${(err as Error).message})`);
    return null;
  }
  gltf.scene.updateMatrixWorld(true);
  const parts = new Map<string, BufferGeometry[]>();
  gltf.scene.traverse((o) => {
    const mesh = o as Mesh;
    if (!mesh.isMesh) return;
    // multi-primitive meshes load as a Group of Meshes named after the node
    const named = mesh.name && !/_\d+$/.test(mesh.name) ? mesh : (mesh.parent as Object3D | null);
    const key = (named && named !== gltf.scene ? named.name : mesh.name) || mesh.name;
    const geo = mesh.geometry.clone();
    if (!mesh.matrixWorld.equals(IDENTITY)) geo.applyMatrix4(mesh.matrixWorld);
    if (!geo.getAttribute('normal')) geo.computeVertexNormals();
    const list = parts.get(key) ?? [];
    list.push(geo);
    parts.set(key, list);
  });
  const meshes = new Map<string, BufferGeometry>();
  for (const [key, list] of parts) {
    const geo = list.length === 1 ? list[0] : mergeGeometries(list, false) ?? list[0];
    meshes.set(key, geo);
  }
  console.info(`[robot] ${url}: ${meshes.size} meshes`);
  return { url, meshes };
}

const IDENTITY = new Matrix4();
/** meshes at most this big (bounding radius, m) receive shadows but do not cast them */
const SMALL_PART_RADIUS = 0.042;

function meshKey(name: string): string {
  return PropertyBinding.sanitizeNodeName(name);
}

const placeholderCache = new Map<string, BufferGeometry>();

/** Capsule along the longest axis of a mesh geom's size box. */
export function placeholderGeometry(g: OlyrGeom): BufferGeometry {
  const s = [g.size[0] || 0.03, g.size[1] || 0.03, g.size[2] || 0.03];
  const key = s.map((v) => v.toFixed(4)).join(',');
  let geo = placeholderCache.get(key);
  if (geo) return geo;
  const axis = s.indexOf(Math.max(...s));
  const others = s.filter((_, i) => i !== axis);
  const radius = Math.max(0.01, 0.5 * (others[0] + others[1]) * 0.9);
  const half = Math.max(0, s[axis] - radius);
  geo = new CapsuleGeometry(radius, 2 * half, 4, 12); // along +y
  if (axis === 0) geo.rotateZ(Math.PI / 2);
  else if (axis === 2) geo.rotateX(Math.PI / 2);
  placeholderCache.set(key, geo);
  return geo;
}

export interface RobotBuildResult {
  meshes: number;
  placeholders: number;
}

/** Livery uniforms of one entrant, shared by all of its robot meshes (read per object by materials.ts). */
export interface LiveryUniforms {
  oPanel: Color;
  oPanel2: Color;
  oInk: Color;
  oGlow: Color;
  oAccent: Color;
  oSlot: number;
  oSeed: number;
}

/** Shared robot materials + livery atlas (one per app; tier set by the robot plugin). */
export interface RobotKit {
  tier: QualityTier;
  atlas: LiveryAtlas;
  materials: RobotMaterials;
}

let kit: RobotKit | null = null;

/** The app-wide robot kit; created on first use (the plugin creates it with the stage tier). */
export function robotKit(tier: QualityTier = 'high'): RobotKit {
  if (!kit) {
    const atlas = new LiveryAtlas(tier === 'low' ? 256 : 512);
    kit = { tier, atlas, materials: new RobotMaterials({ tier, atlas: atlas.texture }) };
  }
  return kit;
}

export function disposeRobotKit(): void {
  kit?.materials.dispose();
  kit?.atlas.dispose();
  kit = null;
}

function srgb(hex: string, out = new Color()): Color {
  return out.set(hex);
}

/** Writes the entrant's team livery into its uniforms and its atlas slot (bib + visor art). */
export function applyLivery(entrant: Entrant, k: RobotKit = robotKit()): void {
  const team = asLivery(entrant.info.team);
  const slot = entrant.info.lane % SLOTS;
  let u = entrant.root.userData.livery as LiveryUniforms | undefined;
  if (!u) {
    u = { oPanel: new Color(), oPanel2: new Color(), oInk: new Color(), oGlow: new Color(), oAccent: new Color(), oSlot: 0, oSeed: 0 };
    entrant.root.userData.livery = u;
  }
  srgb(team.panel, u.oPanel);
  srgb(team.panel2, u.oPanel2);
  srgb(team.ink, u.oInk);
  srgb(team.glow, u.oGlow);
  srgb(team.accent, u.oAccent);
  u.oSlot = slot;
  u.oSeed = ((entrant.info.lane * 0.618034) % 1 + 1) % 1;
  k.atlas.set(slot, { team, bib: entrant.info.bib });
  entrant.root.traverse((o) => {
    if (!o.userData.robotPart) return;
    Object.assign(o.userData, u);
  });
}

/** Adds a visual for every robot geom of the entrant. */
export function buildRobot(entrant: Entrant, assets: RobotAssets | null, factory: GeomFactory): RobotBuildResult {
  const res: RobotBuildResult = { meshes: 0, placeholders: 0 };
  const k = robotKit();
  const bodies = entrant.modelBodies;
  for (const body of bodies) {
    if (body.role !== 'robot') continue;
    let axes: ActuatorAxis[] | null = null;
    for (const geom of body.geoms) {
      if (!isVisibleGeom(geom)) continue;
      let obj: Mesh | null;
      if (geom.type === 'mesh') {
        const meshName = geom.mesh ?? geom.name;
        const part = partForMesh(meshName);
        if (part === 'hidden') continue;
        const src = geom.mesh ? assets?.meshes.get(meshKey(geom.mesh)) : undefined;
        if (src) {
          axes ??= actuatorAxes(body, bodies.filter((b) => b.parent === body.id && b.role === 'robot'));
          obj = new Mesh(bakeRobotGeometry(src, meshName, geom, axes), k.materials.get(part));
          obj.userData.robotPart = part;
          obj.userData.oSide = sideOfMesh(meshName);
          res.meshes++;
        } else {
          obj = new Mesh(placeholderGeometry(geom), factory.material(geom.rgba, { roughness: 0.42, metalness: 0.35 }));
          res.placeholders++;
        }
        obj.name = meshName;
        applyMjPose(obj, geom.pos, geom.quat);
        // finger, wrist and ankle-pitch parts are a texel or two in any shadow map: they
        // receive but do not cast, which keeps the shadow passes ~40% lighter
        const g = (obj as Mesh).geometry;
        if (!g.boundingSphere) g.computeBoundingSphere();
        obj.userData.smallPart = (g.boundingSphere?.radius ?? 1) <= SMALL_PART_RADIUS;
        obj.castShadow = !obj.userData.smallPart;
        obj.receiveShadow = true;
        obj.userData.sharedGeometry = true;
        obj.userData.sharedMaterial = true;
        obj.userData.geom = geom;
      } else {
        obj = factory.mesh(geom, { roughness: 0.5, metalness: 0.2 });
      }
      if (obj) entrant.attach(body.id, obj);
      // the head mesh is a helmet over an open face ring: close it with a glass face plate
      if (obj && geom.type === 'mesh' && obj.userData.robotPart === 'head') {
        const face = new Mesh(faceplateGeometry(geom), k.materials.get('face'));
        face.name = 'head_faceplate';
        applyMjPose(face, geom.pos, geom.quat);
        // inside the helmet's own shadow
        face.castShadow = false;
        face.userData.smallPart = true;
        face.receiveShadow = true;
        face.userData.robotPart = 'face';
        face.userData.oSide = 0;
        face.userData.sharedGeometry = true;
        face.userData.sharedMaterial = true;
        entrant.attach(body.id, face);
        res.meshes++;
      }
    }
  }
  applyLivery(entrant, k);
  return res;
}
