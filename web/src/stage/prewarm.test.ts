import { BoxGeometry, DirectionalLight, Group, Mesh, MeshBasicMaterial, PointLight, SpotLight } from 'three/webgpu';
import { describe, expect, it, vi } from 'vitest';
import { freshFrame, gpuIdle, prewarmScene, singlePassAdditive } from './prewarm';

describe('prewarmScene', () => {
  it('renders once with every drawable visible and unculled, then restores both', () => {
    const root = new Group();
    const geo = new BoxGeometry();
    const mat = new MeshBasicMaterial();
    const shown = new Mesh(geo, mat);
    const hiddenMesh = new Mesh(geo, mat);
    hiddenMesh.visible = false;
    const hiddenGroup = new Group();
    hiddenGroup.visible = false;
    const inGroup = new Mesh(geo, mat);
    hiddenGroup.add(inGroup);
    const neverCulled = new Mesh(geo, mat);
    neverCulled.frustumCulled = false;
    const light = new PointLight();
    light.visible = false;
    root.add(shown, hiddenMesh, hiddenGroup, neverCulled, light);

    let calls = 0;
    prewarmScene(root, () => {
      calls++;
      for (const m of [shown, hiddenMesh, inGroup, neverCulled]) {
        expect(m.visible).toBe(true);
        expect(m.frustumCulled).toBe(false);
      }
      expect(hiddenGroup.visible).toBe(true);
      expect(light.visible).toBe(false);
    });

    expect(calls).toBe(1);
    expect([shown.visible, hiddenMesh.visible, hiddenGroup.visible, inGroup.visible]).toEqual([true, false, false, true]);
    expect([shown.frustumCulled, hiddenMesh.frustumCulled, inGroup.frustumCulled, neverCulled.frustumCulled]).toEqual([true, true, true, false]);
  });

  it('keeps lights inside hidden groups off while their meshes are shown', () => {
    // swimming's lane spots sit in a hidden rig: showing the rig must not add 8 lights to the
    // frame, or every pipeline compiles for a light set the replay never uses
    const root = new Group();
    const rig = new Group();
    rig.visible = false;
    const fixture = new Mesh(new BoxGeometry(), new MeshBasicMaterial());
    const spot = new SpotLight();
    rig.add(fixture, spot);
    const sun = new DirectionalLight();
    root.add(rig, sun);

    prewarmScene(root, () => {
      expect(rig.visible).toBe(true);
      expect(fixture.visible).toBe(true);
      expect(spot.visible).toBe(false);
      expect(sun.visible).toBe(true);
    });

    expect([rig.visible, fixture.visible, spot.visible, sun.visible]).toEqual([false, true, true, true]);
  });

  it('restores the scene when rendering throws', () => {
    const root = new Group();
    const m = new Mesh(new BoxGeometry(), new MeshBasicMaterial());
    m.visible = false;
    root.add(m);
    expect(() =>
      prewarmScene(root, () => {
        throw new Error('device lost');
      }),
    ).toThrow('device lost');
    expect(m.visible).toBe(false);
    expect(m.frustumCulled).toBe(true);
  });
});

describe('freshFrame', () => {
  it("advances the renderer's node frame so per-frame passes draw the scene again", () => {
    // three's scene pass (PassNode) renders once per node frame id, and only the animation
    // loop advances it: without this, the swap prewarm render reuses the first image
    const nodeFrame = { frameId: 7, update() { this.frameId++; } };
    const renderer = { _nodes: { nodeFrame } };
    freshFrame(renderer);
    freshFrame(renderer);
    expect(nodeFrame.frameId).toBe(9);
  });

  it('does nothing for a renderer without a node frame', () => {
    expect(() => freshFrame({})).not.toThrow();
    expect(() => freshFrame(null)).not.toThrow();
  });
});

describe('gpuIdle', () => {
  it('resolves true once the WebGPU queue has finished the submitted work', async () => {
    let done!: () => void;
    const queue = { onSubmittedWorkDone: () => new Promise<void>((ok) => (done = ok)) };
    const p = gpuIdle({ backend: { device: { queue } } }, 1000);
    let settled = false;
    void p.then(() => (settled = true));
    await Promise.resolve();
    expect(settled).toBe(false);
    done();
    expect(await p).toBe(true);
  });

  it('resolves false at the timeout when the queue never drains', async () => {
    vi.useFakeTimers();
    try {
      const queue = { onSubmittedWorkDone: () => new Promise<void>(() => undefined) };
      const p = gpuIdle({ backend: { device: { queue } } }, 500);
      await vi.advanceTimersByTimeAsync(500);
      expect(await p).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it('resolves false at once without a WebGPU device (WebGL backend)', async () => {
    expect(await gpuIdle({ backend: {} })).toBe(false);
    expect(await gpuIdle(null)).toBe(false);
  });
});

describe('singlePassAdditive', () => {
  const mesh = (m: import('three/webgpu').Material) => new Mesh(new BoxGeometry(), m);

  it('draws double-sided additive FX in one pass (order-independent, one pipeline per context)', async () => {
    const { AdditiveBlending, CustomBlending, DoubleSide, FrontSide, NormalBlending, OneFactor, SrcAlphaFactor, AddEquation, MeshBasicNodeMaterial } =
      await import('three/webgpu');
    const additive = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: DoubleSide, blending: AdditiveBlending });
    const custom = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: DoubleSide, blending: CustomBlending });
    custom.blendSrc = OneFactor;
    custom.blendDst = OneFactor;
    custom.blendEquation = AddEquation;
    const customAlpha = custom.clone();
    customAlpha.blendSrc = SrcAlphaFactor;
    // left alone: normal blending needs back-then-front order; single-sided; depth-writing
    const normal = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: DoubleSide, blending: NormalBlending });
    const front = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: FrontSide, blending: AdditiveBlending });
    const writes = new MeshBasicNodeMaterial({ transparent: true, depthWrite: true, side: DoubleSide, blending: AdditiveBlending });
    const root = new Group();
    const g = new Group();
    g.add(mesh(additive), mesh([custom, normal] as never));
    root.add(g, mesh(customAlpha), mesh(front), mesh(writes));
    expect(singlePassAdditive(root)).toBe(3);
    expect([additive, custom, customAlpha].map((m) => m.forceSinglePass)).toEqual([true, true, true]);
    expect([normal, front, writes].map((m) => m.forceSinglePass)).toEqual([false, false, false]);
    // idempotent
    expect(singlePassAdditive(root)).toBe(0);
  });
});
