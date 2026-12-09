// Fallback reflection environment for the robot's metals and clear coats: a procedural
// night-stadium light probe (dark sky, haze band, rows of floodlight panels, crowd glow,
// a terracotta track below) baked once through PMREM. Used only when the stage has not
// set scene.environment, so the look-dev stadium kit takes over when it provides one.
import {
  BackSide,
  BoxGeometry,
  Color,
  Mesh,
  MeshBasicNodeMaterial,
  PMREMGenerator,
  PlaneGeometry,
  Scene,
  SphereGeometry,
  type Texture,
  type WebGPURenderer,
} from 'three/webgpu';
import { color, mix, mx_noise_float, normalWorld, positionLocal, pow, smoothstep, vec3 } from 'three/tsl';

function skyMaterial(): MeshBasicNodeMaterial {
  const m = new MeshBasicNodeMaterial({ side: BackSide });
  const d = positionLocal.normalize();
  const z = d.z;
  const zenith = color(new Color('#04060c'));
  const haze = color(new Color('#2c3550'));
  const stands = color(new Color('#232838'));
  const track = color(new Color('#4a1d16'));
  // sky: haze glow over the bowl rim fading to a dark zenith
  const sky = mix(haze, zenith, smoothstep(0.3, 0.8, z));
  // stands: lit seating tiers with a sparkle of phone lights and camera flashes
  const sparkle = smoothstep(0.62, 0.9, mx_noise_float(d.mul(260))).mul(2.5);
  const tiers = mx_noise_float(vec3(d.x.mul(8), d.y.mul(8), z.mul(60))).mul(0.25).add(1);
  const standCol = stands.mul(tiers).add(vec3(1.0, 0.92, 0.8).mul(sparkle));
  const inStands = smoothstep(-0.12, -0.04, z).mul(smoothstep(0.36, 0.28, z));
  const ground = mix(stands.mul(0.5), track, smoothstep(-0.12, -0.5, z));
  const upper = mix(sky, standCol, inStands);
  m.colorNode = mix(ground, upper, smoothstep(-0.14, -0.1, z));
  void pow;
  void normalWorld;
  return m;
}

/** A scene that PMREM renders into the environment map. */
export function buildStadiumProbe(): Scene {
  const scene = new Scene();
  scene.add(new Mesh(new SphereGeometry(50, 48, 24), skyMaterial()));
  // floodlight banks: rows of hot panels on towers around the bowl (Z up)
  const panel = new PlaneGeometry(1, 1);
  const hot = new MeshBasicNodeMaterial({ color: new Color(1, 0.96, 0.9).multiplyScalar(12) });
  const warm = new MeshBasicNodeMaterial({ color: new Color(1, 0.82, 0.6).multiplyScalar(5) });
  const towers = 6;
  for (let t = 0; t < towers; t++) {
    const az = (t / towers) * Math.PI * 2 + 0.35;
    const r = 40;
    for (let row = 0; row < 3; row++) {
      for (let col = -2; col <= 2; col++) {
        const m = new Mesh(panel, row === 1 ? hot : t % 2 ? hot : warm);
        const a = az + col * 0.035;
        m.position.set(Math.cos(a) * r, Math.sin(a) * r, 16 + row * 1.6);
        m.scale.set(1.25, 1.1, 1);
        m.lookAt(0, 0, 2);
        scene.add(m);
      }
    }
  }
  // continuous roof-edge light strip and the crowd glow ring
  const strip = new MeshBasicNodeMaterial({ color: new Color(0.75, 0.82, 1).multiplyScalar(2.2) });
  const ring = 48;
  for (let i = 0; i < ring; i++) {
    const a = (i / ring) * Math.PI * 2;
    const m = new Mesh(new BoxGeometry(5.4, 0.25, 0.25), strip);
    m.position.set(Math.cos(a) * 38, Math.sin(a) * 38, 21);
    m.rotation.z = a + Math.PI / 2;
    scene.add(m);
  }
  const crowd = new MeshBasicNodeMaterial({ color: new Color(0.16, 0.13, 0.12) });
  for (let i = 0; i < ring; i++) {
    const a = (i / ring) * Math.PI * 2;
    const m = new Mesh(new BoxGeometry(5.2, 0.2, 7), crowd);
    m.position.set(Math.cos(a) * 34, Math.sin(a) * 34, 6.5);
    m.rotation.z = a + Math.PI / 2;
    scene.add(m);
  }
  return scene;
}

let cached: Texture | null = null;

/** Builds (once) the PMREM probe texture. */
export function stadiumProbe(renderer: WebGPURenderer): Texture {
  if (cached) return cached;
  const pmrem = new PMREMGenerator(renderer);
  const scene = buildStadiumProbe();
  const rt = pmrem.fromScene(scene, 0.02, 0.1, 200);
  pmrem.dispose();
  scene.traverse((o) => {
    const m = o as Mesh;
    if (m.isMesh) {
      m.geometry.dispose();
      (m.material as MeshBasicNodeMaterial).dispose();
    }
  });
  cached = rt.texture;
  return cached;
}
