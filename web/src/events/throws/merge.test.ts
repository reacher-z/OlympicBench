import { describe, expect, it } from 'vitest';
import { BoxGeometry, Group, Mesh, MeshStandardNodeMaterial, PlaneGeometry } from 'three/webgpu';
import { mergeStatic } from './merge';

describe('mergeStatic', () => {
  it('bakes meshes sharing a material into one mesh in root space', () => {
    const steel = new MeshStandardNodeMaterial();
    const net = new MeshStandardNodeMaterial();
    const root = new Group();
    for (let i = 0; i < 3; i++) {
      const lane = new Group();
      lane.position.set(0, i * 6, 0);
      const post = new Mesh(new BoxGeometry(0.1, 0.1, 2), steel);
      post.position.set(-1.5, 0.5, 1);
      post.castShadow = true;
      lane.add(post);
      const panel = new Mesh(new PlaneGeometry(1, 2), net);
      lane.add(panel);
      root.add(lane);
    }
    const out = mergeStatic(root, 'static');
    const meshes = out.children as Mesh[];
    expect(meshes).toHaveLength(2);
    const posts = meshes.find((m) => m.material === steel)!;
    expect(posts.castShadow).toBe(true);
    posts.geometry.computeBoundingBox();
    const bb = posts.geometry.boundingBox!;
    expect(bb.min.y).toBeCloseTo(0.45, 6);
    expect(bb.max.y).toBeCloseTo(12.55, 6);
    expect(bb.min.z).toBeCloseTo(0, 6);
    expect(bb.max.z).toBeCloseTo(2, 6);
    // three boxes of 24 vertices each
    expect(posts.geometry.attributes.position.count).toBe(72);
    // the source meshes were removed from their lanes
    let left = 0;
    root.traverse((o) => {
      if ((o as Mesh).isMesh) left++;
    });
    expect(left).toBe(0);
  });

  it('keeps meshes flagged keepSeparate as they are, at the same place', () => {
    const root = new Group();
    const lane = new Group();
    lane.position.set(2, 3, 0);
    const m = new Mesh(new BoxGeometry(1, 1, 1), new MeshStandardNodeMaterial());
    m.userData.keepSeparate = true;
    m.position.set(1, 0, 0);
    lane.add(m);
    root.add(lane);
    const out = mergeStatic(root, 'static');
    expect(out.children[0]).toBe(m);
    expect(m.position.x).toBeCloseTo(3, 9);
    expect(m.position.y).toBeCloseTo(3, 9);
  });
});
