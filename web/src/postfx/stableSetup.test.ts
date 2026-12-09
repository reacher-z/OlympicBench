import { describe, expect, it } from 'vitest';
import { NodeMaterial, QuadMesh } from 'three/webgpu';
import { float } from 'three/tsl';
import { keepFirstSetup } from './stableSetup';

// Stand-in for three's post effect nodes (GTAONode, SSRNode, RTTNode...): setup() runs once per
// node builder that reaches the node, and each run gives the effect's internal materials a new
// graph and bumps their version, which recompiles their pipelines.
class FakeEffect {
  readonly _material = new NodeMaterial();
  readonly _blur = [new NodeMaterial(), new NodeMaterial()];
  readonly _quadMesh = new QuadMesh(new NodeMaterial());
  calls = 0;
  setup(builder: { id: number }) {
    this.calls++;
    for (const m of [this._material, ...this._blur, this._quadMesh.material as NodeMaterial]) {
      m.fragmentNode = float(builder.id);
      m.needsUpdate = true;
    }
    return `out:${builder.id}`;
  }
}

describe('keepFirstSetup', () => {
  it('keeps the internal materials of the first setup on later setups', () => {
    keepFirstSetup(FakeEffect);
    const e = new FakeEffect();
    expect(e.setup({ id: 1 })).toBe('out:1');
    const mats = [e._material, ...e._blur, e._quadMesh.material as NodeMaterial];
    const first = mats.map((m) => ({ frag: m.fragmentNode, version: m.version }));
    // a second and third builder reach the effect: setup still runs and returns its output
    expect(e.setup({ id: 2 })).toBe('out:2');
    expect(e.setup({ id: 3 })).toBe('out:3');
    expect(e.calls).toBe(3);
    mats.forEach((m, i) => {
      expect(m.fragmentNode).toBe(first[i].frag);
      expect(m.version).toBe(first[i].version);
    });
  });

  it('lets each instance set up once on its own, and patches a class only once', () => {
    keepFirstSetup(FakeEffect);
    const a = new FakeEffect();
    const b = new FakeEffect();
    a.setup({ id: 1 });
    b.setup({ id: 2 });
    expect(a.calls).toBe(1);
    expect(b.calls).toBe(1);
    expect(b._material.version).toBe(a._material.version);
    expect(b._material.fragmentNode).not.toBe(a._material.fragmentNode);
  });

  it('still lets a later setup change a material the effect swapped in itself', () => {
    keepFirstSetup(FakeEffect);
    const e = new FakeEffect();
    e.setup({ id: 1 });
    // the effect replaces its material outside setup (e.g. a resize or quality change)
    const fresh = new NodeMaterial();
    (e as unknown as { _material: NodeMaterial })._material = fresh;
    e.setup({ id: 2 });
    expect(fresh.version).toBeGreaterThan(0);
  });
});
