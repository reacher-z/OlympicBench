// Material swaps the director makes for a shot and undoes afterwards:
//  - props in front of the subject are dithered out (alpha hash), so a finish post or a
//    standard never covers the athlete; the camera stays where the shot wants it,
//  - during slow-motion replays the other entrants become translucent ghosts in their team
//    colour, so the replayed attempt reads on its own (each attempt was recorded alone).
// Originals are kept per mesh and restored exactly; the swap is a pure function of the set
// handed in each frame, so the picture at a given T does not depend on history.
import { Color, type Material, type Mesh, MeshPhysicalNodeMaterial, MeshStandardNodeMaterial, type Object3D } from 'three/webgpu';

// three r187: Material.clone() of a node material copies every setter-backed property,
// including MeshPhysicalMaterial's deprecated `iridescenceThicknessRange` accessor, which logs
// a deprecation warning. The physical node material gets a plain accessor over the two
// properties that replaced it, so cloning a prop's material copies them without the warning.
type Iridescent = { iridescenceThicknessMinimum: number; iridescenceThicknessMaximum: number };
Object.defineProperty(MeshPhysicalNodeMaterial.prototype, 'iridescenceThicknessRange', {
  configurable: true,
  get(this: Iridescent): [number, number] {
    return [this.iridescenceThicknessMinimum, this.iridescenceThicknessMaximum];
  },
  set(this: Iridescent, v: [number, number]) {
    this.iridescenceThicknessMinimum = v[0];
    this.iridescenceThicknessMaximum = v[1];
  },
});

/** Opacity of a faded prop. */
export const PROP_OPACITY = 0.14;
/** Opacity of a ghosted entrant during replays. */
export const GHOST_OPACITY = 0.2;

interface Saved {
  material: Material | Material[];
  castShadow: boolean;
}

function fadedClone(m: Material): Material {
  const c = m.clone();
  c.transparent = false;
  c.alphaHash = true;
  c.opacity = PROP_OPACITY;
  c.needsUpdate = true;
  return c;
}

/** Fades props in front of the subject (alpha-hashed clones of their own materials). */
export class PropFader {
  private readonly saved = new Map<Mesh, Saved>();
  private readonly clones = new Map<Material, Material>();

  /** Fades exactly the meshes in `meshes` (restoring every other mesh faded before). */
  set(meshes: readonly Mesh[]): void {
    for (const [mesh, s] of this.saved) {
      if (meshes.includes(mesh)) continue;
      mesh.material = s.material;
      mesh.castShadow = s.castShadow;
      this.saved.delete(mesh);
    }
    for (const mesh of meshes) {
      if (this.saved.has(mesh)) continue;
      const orig = mesh.material as Material | Material[];
      this.saved.set(mesh, { material: orig, castShadow: mesh.castShadow });
      const swap = (m: Material) => {
        let c = this.clones.get(m);
        if (!c) {
          c = fadedClone(m);
          this.clones.set(m, c);
        }
        return c;
      };
      mesh.material = Array.isArray(orig) ? orig.map(swap) : swap(orig);
    }
  }

  get count(): number {
    return this.saved.size;
  }

  dispose(): void {
    this.set([]);
    for (const c of this.clones.values()) c.dispose();
    this.clones.clear();
  }
}

/** Ghosts whole entrants (robot + equipment) in a translucent team-coloured material. */
export class Ghoster {
  private readonly saved = new Map<Mesh, Saved>();
  private readonly mats = new Map<string, MeshStandardNodeMaterial>();
  private active = new Set<number>();

  constructor(private readonly roots: () => { root: Object3D; color: string }[]) {}

  private materialFor(color: string): MeshStandardNodeMaterial {
    let m = this.mats.get(color);
    if (!m) {
      const c = new Color(color).lerp(new Color('#dfe6ee'), 0.45);
      m = new MeshStandardNodeMaterial({
        color: c,
        roughness: 0.35,
        metalness: 0.1,
        emissive: new Color(color).multiplyScalar(0.18),
        transparent: true,
        opacity: GHOST_OPACITY,
        depthWrite: false,
      });
      m.name = 'director-ghost';
      this.mats.set(color, m);
    }
    return m;
  }

  /** Ghosts exactly the entrants in `indexes`. */
  set(indexes: readonly number[]): void {
    const want = new Set(indexes);
    const same = want.size === this.active.size && [...want].every((i) => this.active.has(i));
    if (same) return;
    this.restore();
    const list = this.roots();
    for (const i of want) {
      const e = list[i];
      if (!e) continue;
      const mat = this.materialFor(e.color);
      e.root.traverse((o) => {
        const mesh = o as Mesh;
        if (!mesh.isMesh || this.saved.has(mesh)) return;
        this.saved.set(mesh, { material: mesh.material as Material | Material[], castShadow: mesh.castShadow });
        mesh.material = mat;
        mesh.castShadow = false;
      });
    }
    this.active = want;
  }

  private restore(): void {
    for (const [mesh, s] of this.saved) {
      mesh.material = s.material;
      mesh.castShadow = s.castShadow;
    }
    this.saved.clear();
    this.active = new Set();
  }

  dispose(): void {
    this.restore();
    for (const m of this.mats.values()) m.dispose();
    this.mats.clear();
  }
}
