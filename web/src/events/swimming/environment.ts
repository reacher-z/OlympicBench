// Procedural image-based light for the natatorium: a dark hall with the light rig's
// floodlight banks and downlights overhead, glowing video walls at the ends, LED ribbons
// along the stands and the teal bounce of the lit pool below. Rendered once into a PMREM and used as scene.environment
// (wet deck, metal blocks, robot shells and lane floats pick up its reflections) unless
// the stage already provides an environment.
import {
  BackSide,
  BoxGeometry,
  DoubleSide,
  type Material,
  Mesh,
  MeshBasicNodeMaterial,
  PlaneGeometry,
  PMREMGenerator,
  type RenderTarget,
  Scene,
  type Side,
  type Texture,
  Vector3,
  type WebGPURenderer,
} from 'three/webgpu';
import { vec3 } from 'three/tsl';
import type { PoolLayout } from './layout';
import { rigFixtures } from './lights';
import { venueBounds } from './venue';

export interface HallEnvironment {
  texture: Texture;
  dispose(): void;
}

function emissive(r: number, g: number, b: number, side: Side = BackSide): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial({ side, fog: false });
  m.colorNode = vec3(r, g, b);
  return m;
}

export function buildHallEnvironment(renderer: WebGPURenderer, L: PoolLayout): HallEnvironment {
  const V = venueBounds(L);
  const env = new Scene();
  const mats: Material[] = [];
  const geos: { dispose(): void }[] = [];
  const add = (geo: BoxGeometry | PlaneGeometry, mat: MeshBasicNodeMaterial, x: number, y: number, z: number) => {
    mats.push(mat);
    geos.push(geo);
    const mesh = new Mesh(geo, mat);
    mesh.position.set(x, y, z);
    env.add(mesh);
    return mesh;
  };
  const cx = (V.x0 + V.x1) / 2;
  const lenX = V.x1 - V.x0;
  const widY = 2 * (V.deckY + 14);
  const height = V.ceilingZ - L.floorZ + 2;

  // hall shell
  add(new BoxGeometry(lenX + 2, widY, height), emissive(0.006, 0.008, 0.014), cx, 0, L.floorZ - 1 + height / 2);
  // stands: dim mass of people either side
  for (const s of [1, -1]) {
    const stand = add(new PlaneGeometry(lenX, 14), emissive(0.018, 0.02, 0.028, DoubleSide), cx, s * (V.deckY + 6), L.deckZ + 5);
    stand.rotation.x = s * (Math.PI / 2 - 0.55);
    // LED ribbon boards at the front of each stand and on the upper fascia
    const ribbon = add(new PlaneGeometry(lenX, 0.6), emissive(0.35, 0.6, 1.6, DoubleSide), cx, s * (V.deckY - 0.2), L.deckZ + 0.85);
    ribbon.rotation.x = s * (Math.PI / 2);
    const fascia = add(new PlaneGeometry(lenX, 0.8), emissive(0.25, 0.4, 1.1, DoubleSide), cx, s * (V.deckY + 13), L.deckZ + 9.5);
    fascia.rotation.x = s * (Math.PI / 2);
  }
  // video walls at both ends
  for (const x of [V.x0 + 0.3, V.x1 - 0.3]) {
    const wall = add(new PlaneGeometry(13.5, 6.1), emissive(0.25, 0.45, 1.1, DoubleSide), x, 0, L.deckZ + 6.4);
    wall.rotation.set(Math.PI / 2, x < cx ? Math.PI / 2 : -Math.PI / 2, 0);
  }
  // light rig: floodlight banks and downlights (hot spots for crisp highlights)
  const bankGeo = new PlaneGeometry(0.62, 0.46);
  const bankMat = emissive(40, 38, 35, DoubleSide);
  const downGeo = new PlaneGeometry(0.5, 0.5);
  const downMat = emissive(24, 25, 27, DoubleSide);
  geos.push(bankGeo, downGeo);
  mats.push(bankMat, downMat);
  for (const f of rigFixtures(L, V)) {
    const p = new Mesh(f.kind === 'bank' ? bankGeo : downGeo, f.kind === 'bank' ? bankMat : downMat);
    p.position.copy(f.pos);
    p.lookAt(f.aim);
    env.add(p);
  }
  // the lit pool below: teal bounce
  add(new PlaneGeometry(L.padX - L.startX, 2 * L.halfWidth), emissive(0.02, 0.14, 0.2, DoubleSide), (L.startX + L.padX) / 2, 0, L.deckZ + 0.005);
  // deck around it
  add(new PlaneGeometry(lenX, 2 * V.deckY), emissive(0.03, 0.033, 0.04, DoubleSide), cx, 0, L.deckZ - 0.02);

  const pmrem = new PMREMGenerator(renderer);
  const target: RenderTarget = pmrem.fromScene(env, 0, 0.1, 200, { position: new Vector3((L.startX + L.padX) / 2, 0, L.deckZ + 2) });
  pmrem.dispose();
  for (const g of geos) g.dispose();
  for (const m of mats) m.dispose();
  return {
    texture: target.texture,
    dispose() {
      target.dispose();
    },
  };
}
