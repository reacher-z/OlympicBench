import { describe, expect, it } from 'vitest';
import { Matrix4, Quaternion, Vector3 } from 'three';
import { Texture } from 'three/webgpu';
import { shaderShape } from '../../stage/shaderShape';
import { PENNANT_LEN, laneDigitMaterial, pennantGeometry, pennantOffset } from './furniture';

describe('backstroke pennants', () => {
  const geo = pennantGeometry();
  const pos = geo.getAttribute('position');
  const verts = Array.from({ length: pos.count }, (_, i) => new Vector3().fromBufferAttribute(pos, i));
  // instance placement as in buildFurniture: on the wire at (fx, y, wireZ - 0.005)
  const wireX = 15;
  const wireZ = 3.2;
  const instances = [-4, -1.5, 0.3, 2.7].map((y) => new Matrix4().compose(new Vector3(wireX, y, wireZ - 0.005), new Quaternion(), new Vector3(1, 1, 1)));
  const swings = [-0.5, -0.28, -0.1, 0, 0.07, 0.22, 0.28, 0.5];

  it('hangs from the wire with its tip PENNANT_LEN below', () => {
    const tops = verts.filter((v) => v.z === 0);
    expect(tops).toHaveLength(2);
    expect(Math.min(...verts.map((v) => v.z))).toBeCloseTo(-PENNANT_LEN, 6);
  });

  it('keeps the top vertices on the wire for every swing angle', () => {
    for (const m of instances) {
      for (const a of swings) {
        for (const v of verts.filter((p) => p.z === 0)) {
          const w = v.clone().applyMatrix4(m).add(new Vector3(...pennantOffset(v.z, a)));
          expect(w.x).toBeCloseTo(wireX, 6);
          expect(w.z).toBeCloseTo(wireZ - 0.005, 6);
        }
      }
    }
  });

  it('swings rigidly about the wire axis', () => {
    const tip = verts.find((v) => v.z < 0)!;
    for (const m of instances) {
      const anchor = new Vector3(0, tip.y, 0).applyMatrix4(m);
      for (const a of swings) {
        const w = tip.clone().applyMatrix4(m).add(new Vector3(...pennantOffset(tip.z, a)));
        expect(w.distanceTo(anchor)).toBeCloseTo(PENNANT_LEN, 6);
        expect(w.y).toBeCloseTo(anchor.y, 6);
        expect(Math.atan2(w.x - anchor.x, anchor.z - w.z)).toBeCloseTo(-a, 6);
      }
    }
  });
});

describe('lane-number plates', () => {
  it('share one shader program across lanes and draw in a single pass', () => {
    const atlas = new Texture();
    const mats = [0, 1, 4, 7].map((label) => laneDigitMaterial(atlas, label));
    expect(new Set(mats.map((m) => shaderShape(m.colorNode))).size).toBe(1);
    expect(new Set(mats.map((m) => shaderShape(m.opacityNode))).size).toBe(1);
    for (const m of mats) expect(m.forceSinglePass).toBe(true);
  });
});
