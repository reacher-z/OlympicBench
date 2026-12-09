// Fallback reflection environment for the official's own materials (gilt buttons, gun
// steel, aluminium stand, wool sheen) when the stage has no scene.environment yet: a small
// night-stadium probe (dark sky, ring of floodlight banks, lit stands, dark infield) baked
// once per renderer with PMREM. Entrant/robot materials are never touched.
import {
  BackSide,
  BoxGeometry,
  Color,
  Mesh,
  MeshBasicMaterial,
  type Object3D,
  PMREMGenerator,
  Scene,
  SphereGeometry,
  type Texture,
  type WebGPURenderer,
} from 'three/webgpu';

const cache = new WeakMap<WebGPURenderer, Texture>();

function probeScene(): Scene {
  const s = new Scene();
  // Z-up world: build the probe with +z up directly
  const sky = new Mesh(new SphereGeometry(50, 32, 16), new MeshBasicMaterial({ color: new Color('#070b16'), side: BackSide }));
  s.add(sky);
  const ground = new Mesh(new BoxGeometry(120, 120, 1), new MeshBasicMaterial({ color: new Color('#0d1410') }));
  ground.position.z = -6;
  s.add(ground);
  // lit stands: a warm band round the horizon
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    const band = new Mesh(new BoxGeometry(2, 18, 6), new MeshBasicMaterial({ color: new Color('#3a2c22') }));
    band.position.set(Math.cos(a) * 40, Math.sin(a) * 40, 2);
    band.rotation.z = a;
    s.add(band);
  }
  // floodlight banks high on the rim
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2 + 0.3;
    const lamp = new Mesh(new BoxGeometry(1, 7, 3), new MeshBasicMaterial({ color: new Color('#fff1dc').multiplyScalar(9) }));
    lamp.position.set(Math.cos(a) * 38, Math.sin(a) * 38, 24);
    lamp.rotation.z = a;
    s.add(lamp);
  }
  return s;
}

/** PMREM texture of the night probe (cached per renderer); null if it cannot be baked. */
export function nightProbe(renderer: WebGPURenderer): Texture | null {
  const hit = cache.get(renderer);
  if (hit) return hit;
  try {
    const gen = new PMREMGenerator(renderer);
    const scene = probeScene();
    const rt = gen.fromScene(scene, 0.04, 0.1, 200);
    scene.traverse((o) => {
      const m = o as Mesh;
      m.geometry?.dispose();
      (m.material as MeshBasicMaterial | undefined)?.dispose();
    });
    gen.dispose();
    cache.set(renderer, rt.texture);
    return rt.texture;
  } catch (err) {
    console.warn('[starter] could not bake the fallback environment', err);
    return null;
  }
}

/** Gives the official's own (non-shared) lit materials a reflection probe. */
export function applyProbe(root: Object3D, env: Texture, intensity = 0.9): void {
  root.traverse((o) => {
    const mesh = o as Mesh;
    if (!mesh.isMesh || o.userData.sharedMaterial === true) return;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const m of mats) {
      const std = m as unknown as { isMeshStandardMaterial?: boolean; envMap: Texture | null; envMapIntensity: number; needsUpdate: boolean };
      if (!std.isMeshStandardMaterial || std.envMap) continue;
      std.envMap = env;
      std.envMapIntensity = intensity;
      std.needsUpdate = true;
    }
  });
}
