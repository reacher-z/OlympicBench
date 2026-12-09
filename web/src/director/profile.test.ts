import {
  BackSide,
  BoxGeometry,
  BufferGeometry,
  CylinderGeometry,
  DoubleSide,
  Float32BufferAttribute,
  FrontSide,
  InstancedMesh,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  PlaneGeometry,
  Quaternion,
  Raycaster,
  Vector3,
} from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import { ProfileCaster } from './profile';

const X0 = -30;
const DX = 2.5;
const Y0 = -4;
const FAR = 160;
const Z = [0.15, 0.45, 0.8, 1.2, 1.7, 2.3, 3.0, 4.0, 5.2, 6.6, 8.2, 10, 12, 14.5];

/** A stand, a mirrored wall, a double-sided screen, a back-faced canopy, rotated posts. */
function structure(): Mesh[] {
  const meshes: Mesh[] = [];
  const stand = new Mesh(new BoxGeometry(60, 8, 6, 12, 2, 4), new MeshBasicMaterial({ side: FrontSide }));
  stand.position.set(0, -16, 3);
  stand.rotation.x = -0.35;
  meshes.push(stand);

  const wall = new Mesh(new BoxGeometry(18, 0.4, 3), new MeshBasicMaterial());
  wall.position.set(-12, -9.5, 1.5);
  wall.scale.set(-1, 1, 1); // mirrored: winding flips
  meshes.push(wall);

  const screen = new Mesh(new PlaneGeometry(10, 5), new MeshBasicMaterial({ side: DoubleSide }));
  screen.position.set(14, -11, 6);
  screen.rotation.set(Math.PI / 2 + 0.2, 0, 0.3);
  meshes.push(screen);

  const canopy = new Mesh(new PlaneGeometry(30, 6), new MeshBasicMaterial({ side: BackSide }));
  canopy.position.set(5, -13, 11);
  canopy.rotation.x = Math.PI / 2 - 0.25;
  meshes.push(canopy);

  const posts = new InstancedMesh(new CylinderGeometry(0.3, 0.3, 9, 10), new MeshBasicMaterial(), 5);
  const m = new Matrix4();
  for (let i = 0; i < 5; i++) {
    m.compose(new Vector3(-20 + i * 9.3, -8.2, 4.5), new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), Math.PI / 2 + i * 0.05), new Vector3(1, 1, 1));
    posts.setMatrixAt(i, m);
  }
  meshes.push(posts);

  // multi-material: front half FrontSide, back half DoubleSide; drawn only partly (drawRange)
  const g = new BoxGeometry(12, 3, 4, 3, 1, 2);
  g.clearGroups();
  const n = g.getIndex()!.count;
  g.addGroup(0, n / 2, 0);
  g.addGroup(n / 2, n / 2, 1);
  g.setDrawRange(0, n - 12);
  const multi = new Mesh(g, [new MeshBasicMaterial({ side: FrontSide }), new MeshBasicMaterial({ side: DoubleSide })]);
  multi.position.set(24, -10.5, 2);
  meshes.push(multi);

  // non-indexed soup
  const soup = new BufferGeometry();
  soup.setAttribute('position', new Float32BufferAttribute([-26, -7, 0, -22, -7, 0, -24, -9, 7, -26, -7.5, 7, -22, -7.5, 7, -24, -12, 0], 3));
  meshes.push(new Mesh(soup, new MeshBasicMaterial({ side: DoubleSide })));

  for (const mesh of meshes) mesh.updateMatrixWorld(true);
  return meshes;
}

function reference(meshes: Mesh[], x: number, z: number): number {
  const ray = new Raycaster(new Vector3(x, Y0, z), new Vector3(0, -1, 0), 0, FAR);
  const hits = ray.intersectObjects(meshes, false);
  return hits.length ? Math.min(...hits.map((h) => h.distance)) : FAR;
}

describe('ProfileCaster', () => {
  it('matches Raycaster on every column of a mixed venue', () => {
    const meshes = structure();
    const caster = new ProfileCaster(meshes, X0, DX);
    let hits = 0;
    for (let col = -4; col <= 30; col++) {
      for (const z of Z) {
        const want = reference(meshes, X0 + col * DX, z);
        const got = caster.cast(col, Y0, z, FAR);
        expect(got, `col ${col} z ${z}`).toBeCloseTo(want, 6);
        if (want < FAR) hits++;
      }
    }
    // the scene is actually exercised: most columns hit something
    expect(hits).toBeGreaterThan(150);
  });

  it('honours the far limit and misses empty columns', () => {
    const meshes = structure();
    const caster = new ProfileCaster(meshes, X0, DX);
    expect(caster.cast(200, Y0, 1, FAR)).toBe(FAR);
    const near = caster.cast(12, Y0, 1.2, FAR);
    expect(near).toBeLessThan(FAR);
    expect(caster.cast(12, Y0, 1.2, near - 0.01)).toBe(near - 0.01);
  });
});
