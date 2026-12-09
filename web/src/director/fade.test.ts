// Prop fades clone the prop's own material: physical materials clone without three's
// deprecation warning and keep their iridescence thickness.
import { BoxGeometry, Mesh, MeshPhysicalNodeMaterial } from 'three/webgpu';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { PROP_OPACITY, PropFader } from './fade';

afterEach(() => vi.restoreAllMocks());

describe('prop fader', () => {
  it('fades a physical prop with a silent clone that keeps its settings', () => {
    const warn = vi.spyOn(console, 'warn');
    const mat = new MeshPhysicalNodeMaterial({ color: 0x336699, clearcoat: 0.8 });
    mat.iridescenceThicknessMinimum = 120;
    mat.iridescenceThicknessMaximum = 380;
    const mesh = new Mesh(new BoxGeometry(), mat);
    const fader = new PropFader();
    fader.set([mesh]);
    const faded = mesh.material as MeshPhysicalNodeMaterial;
    expect(faded).not.toBe(mat);
    expect(faded.alphaHash).toBe(true);
    expect(faded.opacity).toBe(PROP_OPACITY);
    expect(faded.clearcoat).toBe(0.8);
    expect([faded.iridescenceThicknessMinimum, faded.iridescenceThicknessMaximum]).toEqual([120, 380]);
    expect(warn.mock.calls.flat().join(' ')).not.toMatch(/iridescence/);
    fader.set([]);
    expect(mesh.material).toBe(mat);
    fader.dispose();
  });
});
