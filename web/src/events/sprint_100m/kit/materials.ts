// Shared PBR materials for track furniture (blocks, hurdles, posts, clocks, signs).
// One instance per page; meshes using them are flagged shared so entrant/scene disposal
// leaves them alone.
import {
  Color,
  type Material,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
} from 'three/webgpu';
import { float, mix, positionLocal, texture, vec2 } from 'three/tsl';
import { grainTextures } from './textures';

export type KitMaterialId =
  | 'alu'
  | 'aluDark'
  | 'anodBlue'
  | 'rubber'
  | 'steel'
  | 'powder'
  | 'paintWhite'
  | 'paintBlack'
  | 'plastic'
  | 'glass'
  | 'ledRed'
  | 'ledGreen'
  | 'ledAmber'
  | 'yellow'
  | 'red';

let cache: Map<KitMaterialId, Material> | null = null;

function brushed(color: string, rough: number, metal: number): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ color: new Color(color), metalness: metal, roughness: rough });
  // fine directional brushing: grain stretched along local x
  const g = texture(grainTextures().detail, positionLocal.xy.mul(vec2(1.5, 40))).r;
  m.roughnessNode = float(rough).add(g.sub(0.5).mul(0.12));
  return m;
}

function led(color: string, intensity: number): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ color: 0x000000, roughness: 0.3, metalness: 0 });
  m.emissive = new Color(color).multiplyScalar(intensity);
  return m;
}

export function kitMaterial(id: KitMaterialId): Material {
  cache ??= new Map();
  let m = cache.get(id);
  if (m) return m;
  switch (id) {
    case 'alu':
      m = brushed('#c9cdd3', 0.3, 1);
      break;
    case 'aluDark':
      m = brushed('#7d838c', 0.36, 1);
      break;
    case 'anodBlue':
      m = brushed('#2a5cb4', 0.3, 0.85);
      break;
    case 'steel':
      m = brushed('#4b5058', 0.42, 0.9);
      break;
    case 'powder':
      m = new MeshStandardNodeMaterial({ color: new Color('#454a52'), roughness: 0.52, metalness: 0.15 });
      break;
    case 'rubber': {
      const r = new MeshStandardNodeMaterial({ color: new Color('#141516'), roughness: 0.86, metalness: 0 });
      const g = texture(grainTextures().detail, positionLocal.xy.mul(18)).r;
      r.colorNode = mix(new Color('#0d0e0f'), new Color('#232527'), g);
      m = r;
      break;
    }
    case 'paintWhite': {
      const p = new MeshPhysicalNodeMaterial({ color: new Color('#f3f3f0'), roughness: 0.3, metalness: 0, clearcoat: 0.6, clearcoatRoughness: 0.12 });
      m = p;
      break;
    }
    case 'paintBlack':
      m = new MeshPhysicalNodeMaterial({ color: new Color('#0c0d0f'), roughness: 0.32, metalness: 0, clearcoat: 0.5, clearcoatRoughness: 0.15 });
      break;
    case 'plastic':
      m = new MeshStandardNodeMaterial({ color: new Color('#1a1c20'), roughness: 0.5, metalness: 0 });
      break;
    case 'glass':
      m = new MeshPhysicalNodeMaterial({ color: new Color('#06080b'), roughness: 0.05, metalness: 0.1, clearcoat: 1, clearcoatRoughness: 0.03 });
      break;
    case 'ledRed':
      m = led('#ff2414', 9);
      break;
    case 'ledGreen':
      m = led('#26ff6a', 6);
      break;
    case 'ledAmber':
      m = led('#ffb020', 7);
      break;
    case 'yellow':
      m = new MeshPhysicalNodeMaterial({ color: new Color('#f2c418'), roughness: 0.35, metalness: 0, clearcoat: 0.4 });
      break;
    case 'red':
      m = new MeshPhysicalNodeMaterial({ color: new Color('#d0201b'), roughness: 0.35, metalness: 0, clearcoat: 0.4 });
      break;
  }
  m.name = `kit:${id}`;
  cache.set(id, m);
  return m;
}
