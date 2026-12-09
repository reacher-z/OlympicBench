// Detailed shot on the header's `shot_ball` body: turned steel sphere with fine pitting,
// a worn satin patina that still mirrors the floodlights, chalk smudges from the
// athlete's hand, and a thin team-colour band. Radius comes from the body's sphere geom.
import {
  type BufferGeometry,
  Color,
  Group,
  type Material,
  Mesh,
  MeshStandardNodeMaterial,
  SphereGeometry,
  TorusGeometry,
} from 'three/webgpu';
import { abs, bumpMap, float, materialColor, mix, normalLocal, positionLocal, smoothstep, texture, vec3 } from 'three/tsl';
import type { OlyrBody } from '../core/types';
import { noiseTexture } from '../events/throws/noise';

interface Kit {
  iron: Material;
  band: Material;
}

let kit: Kit | null = null;

function materials(r: number): Kit {
  if (kit) return kit;
  const tex = noiseTexture();
  const p = positionLocal.mul(1 / r);
  const w = abs(normalLocal);
  const tri = (k: number, ch: 'r' | 'g' | 'b' | 'a') => {
    const a = texture(tex, p.yz.mul(k))[ch];
    const b = texture(tex, p.xz.mul(k))[ch];
    const c = texture(tex, p.xy.mul(k))[ch];
    return a.mul(w.x).add(b.mul(w.y)).add(c.mul(w.z));
  };
  const pits = tri(1.3, 'g');
  const patches = tri(0.35, 'a');
  // faint chalk where the hand holds it: broad, low-contrast smudges
  const chalk = smoothstep(0.62, 0.9, tri(0.3, 'r')).mul(0.12);
  const iron = new MeshStandardNodeMaterial({ color: new Color('#868a90'), metalness: 0.92, roughness: 0.3 });
  const base = materialColor.mul(patches.mul(0.3).add(0.78));
  iron.colorNode = mix(base, vec3(0.7, 0.69, 0.66), chalk);
  iron.metalnessNode = float(0.92).sub(chalk.mul(0.7));
  iron.roughnessNode = float(0.26).add(patches.mul(0.16)).add(chalk.mul(0.4));
  iron.normalNode = bumpMap(pits.mul(0.6).add(patches.mul(0.4)), float(0.35));
  iron.name = 'shot-iron';
  const band = new MeshStandardNodeMaterial({ color: new Color('#3a7bd5'), metalness: 0.2, roughness: 0.4 });
  band.name = 'shot-band';
  kit = { iron, band };
  return kit;
}

const geoCache = new Map<string, BufferGeometry>();

function cached(key: string, make: () => BufferGeometry): BufferGeometry {
  let g = geoCache.get(key);
  if (!g) {
    g = make();
    geoCache.set(key, g);
  }
  return g;
}

function shared(m: Mesh, accent = false): Mesh {
  m.castShadow = true;
  m.receiveShadow = true;
  m.userData.sharedGeometry = true;
  m.userData.sharedMaterial = true;
  if (accent) m.userData.teamAccent = true;
  return m;
}

export function buildShot(body: OlyrBody): Group {
  const sphere = body.geoms.find((g) => g.type === 'sphere');
  const r = sphere ? sphere.size[0] : 0.05;
  const m = materials(r);
  const g = new Group();
  g.name = 'shot';
  g.add(shared(new Mesh(cached(`ball:${r}`, () => new SphereGeometry(r, 48, 32)), m.iron)));
  const band = shared(new Mesh(cached(`band:${r}`, () => new TorusGeometry(r * 0.996, r * 0.035, 6, 64)), m.band), true);
  g.add(band);
  return g;
}
