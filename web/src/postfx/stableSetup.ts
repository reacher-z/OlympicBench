// three's post effect nodes (GTAONode, SSRNode, DepthOfFieldNode, BloomNode, RTTNode, ...) draw
// with internal materials whose graphs they assign in setup(). setup() runs once per node
// builder that reaches the effect, and every material downstream of an effect reaches it (its
// output texture is a dependency of theirs), so during the first frames each new downstream
// build hands the effect's materials a fresh graph and bumps their version: AO, SSR and their
// blurs compile four or five times, and the last graph wins whichever builder built it.
// keepFirstSetup lets setup() run as before (it still returns the per-builder output) but puts
// back the internal materials as the first setup of that instance left them.
import type { Material } from 'three/webgpu';

const SLOTS = ['fragmentNode', 'vertexNode', 'contextNode', 'outputNode', 'colorNode', 'positionNode', 'name'] as const;

type Snapshot = { version: number } & Partial<Record<(typeof SLOTS)[number], unknown>>;
type Setup = (this: object, ...args: unknown[]) => unknown;

const isMaterial = (v: unknown): v is Material => !!v && typeof v === 'object' && (v as { isMaterial?: boolean }).isMaterial === true;

/** The internal materials an effect node holds: own fields that are materials, arrays of materials, or meshes. */
function materialsOf(node: object): Material[] {
  const out: Material[] = [];
  for (const v of Object.values(node)) {
    if (isMaterial(v)) out.push(v);
    else if (Array.isArray(v)) for (const x of v) isMaterial(x) && out.push(x);
    else if (v && typeof v === 'object' && isMaterial((v as { material?: unknown }).material)) out.push((v as { material: Material }).material);
  }
  return out;
}

const snap = (m: Material): Snapshot => {
  const s: Snapshot = { version: m.version };
  const r = m as unknown as Record<string, unknown>;
  for (const k of SLOTS) s[k] = r[k];
  return s;
};

const firstSetup = new WeakMap<object, Map<Material, Snapshot>>();

/** Patches `cls.prototype.setup` (once per class) so internal materials keep their first graph. */
export function keepFirstSetup(cls: { prototype: object }): void {
  const proto = cls.prototype as { setup?: Setup; __keepFirstSetup?: boolean };
  if (proto.__keepFirstSetup || typeof proto.setup !== 'function') return;
  const original = proto.setup;
  proto.__keepFirstSetup = true;
  proto.setup = function (this: object, ...args: unknown[]) {
    const out = original.apply(this, args);
    const kept = firstSetup.get(this);
    if (!kept) {
      firstSetup.set(this, new Map(materialsOf(this).map((m) => [m, snap(m)])));
      return out;
    }
    for (const m of materialsOf(this)) {
      const s = kept.get(m);
      if (!s) {
        kept.set(m, snap(m));
        continue;
      }
      if (m.version === s.version) continue;
      const r = m as unknown as Record<string, unknown>;
      for (const k of SLOTS) r[k] = s[k];
      (m as { version: number }).version = s.version;
    }
    return out;
  };
}
