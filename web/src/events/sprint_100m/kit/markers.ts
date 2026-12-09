// Distance markers beside the lanes: A-frame boards (sprint) or square pylons (race walk)
// at the header's marker x positions, both sides of the straight, labelled in metres.
import {
  BoxGeometry,
  type BufferGeometry,
  Group,
  type Material,
  Mesh,
  MeshStandardNodeMaterial,
  PlaneGeometry,
  type Texture,
} from 'three/webgpu';
import { texture, uv } from 'three/tsl';
import { GeoBatch } from './geo';
import { type KitMaterialId, kitMaterial } from './materials';
import { signTexture } from './textures';

export interface MarkerSpec {
  x: number;
  /** header marker height (m) and colour, decides board vs pylon */
  height: number;
  rgb: [number, number, number];
}

export interface MarkersBuild {
  group: Group;
  dispose(): void;
}

const hex = (rgb: [number, number, number]) =>
  '#' + rgb.map((v) => Math.round(Math.max(0, Math.min(1, v)) * 255).toString(16).padStart(2, '0')).join('');

export function buildMarkers(markers: MarkerSpec[], inner: number, outer: number, style: 'board' | 'pylon', skipX: number[] = []): MarkersBuild {
  const group = new Group();
  group.name = 'track:markers';
  const geos: BufferGeometry[] = [];
  const mats: Material[] = [];
  const texs: Texture[] = [];
  const label = (text: string, bg: string, fg: string) => {
    const t = signTexture(text, { w: 256, h: 192, bg, fg, sub: style === 'board' ? 'METRES' : undefined });
    texs.push(t);
    const m = new MeshStandardNodeMaterial({ map: t, roughness: 0.45 });
    m.emissiveNode = texture(t, uv()).rgb.mul(0.12);
    mats.push(m);
    return m;
  };
  for (const mk of markers) {
    if (skipX.some((x) => Math.abs(x - mk.x) < 1e-6)) continue;
    const text = `${Math.round(mk.x)}`;
    for (const side of [1, -1] as const) {
      const y = side > 0 ? inner + 0.6 : outer - (style === 'board' ? 1.3 : 0.5);
      const g = new Group();
      g.position.set(mk.x, y, 0);
      // face the lanes (toward -side y)
      g.rotation.z = side > 0 ? 0 : Math.PI;
      const b = new GeoBatch<KitMaterialId>();
      if (style === 'board') {
        // A-frame: two slanted panels, the front one printed
        const h = 0.34;
        const lean = 0.3;
        b.add('aluDark', new BoxGeometry(0.46, 0.012, h + 0.02), [0, 0.06, h / 2], [lean, 0, 0]);
        b.add('steel', new BoxGeometry(0.5, 0.2, 0.012), [0, 0, 0.006]);
        const face = new Mesh(new PlaneGeometry(0.42, h - 0.04), label(text, '#123a7a', '#ffffff'));
        face.geometry.rotateX(Math.PI / 2);
        face.geometry.rotateX(-lean);
        face.position.set(0, -0.068, h / 2);
        geos.push(face.geometry);
        g.add(face);
        b.add('aluDark', new BoxGeometry(0.46, 0.012, h + 0.02), [0, -0.06, h / 2], [-lean, 0, 0]);
        // the back panel is printed too (readable from the stands)
        const back = new Mesh(new PlaneGeometry(0.42, h - 0.04), face.material);
        back.geometry.rotateX(Math.PI / 2);
        back.geometry.rotateZ(Math.PI);
        back.geometry.rotateX(lean);
        back.position.set(0, 0.068, h / 2);
        geos.push(back.geometry);
        g.add(back);
      } else {
        const h = Math.max(0.5, mk.height);
        const color = hex(mk.rgb);
        const isRed = mk.rgb[0] > 0.8 && mk.rgb[1] < 0.4;
        b.add(isRed ? 'red' : 'yellow', new BoxGeometry(0.09, 0.09, h), [0, 0, h / 2]);
        b.add('plastic', new BoxGeometry(0.24, 0.24, 0.03), [0, 0, 0.015]);
        b.add(isRed ? 'red' : 'yellow', new BoxGeometry(0.06, 0.06, 0.04), [0, 0, h + 0.02]);
        const face = new Mesh(new PlaneGeometry(0.085, 0.085 * 0.75), label(text, color, '#101010'));
        face.geometry.rotateX(Math.PI / 2);
        face.position.set(0, -0.0455, h * 0.72);
        geos.push(face.geometry);
        g.add(face);
      }
      for (const [key, geo] of b.build()) {
        const mesh = new Mesh(geo, kitMaterial(key));
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        geos.push(geo);
        g.add(mesh);
      }
      group.add(g);
    }
  }
  return {
    group,
    dispose() {
      geos.forEach((g) => g.dispose());
      mats.forEach((m) => m.dispose());
      texs.forEach((t) => t.dispose());
      group.removeFromParent();
    },
  };
}
