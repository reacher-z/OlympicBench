import { BoxGeometry, Group, Mesh, MeshBasicNodeMaterial, Vector3 } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import type { Analysis } from './analysis';
import { compareMarks } from './markers';
import { Scenery, STRUCTURE_MARGIN } from './scenery';

function box(w: number, d: number, h: number, x: number, y: number, z: number): Mesh {
  const m = new Mesh(new BoxGeometry(w, d, h), new MeshBasicNodeMaterial());
  m.position.set(x, y, z);
  return m;
}

/** Field of play around y = 0; a 3 m wall along the main stand at y = -12; a photo tower. */
function venue() {
  const root = new Group();
  const wall = box(80, 0.4, 3, 0, -12.2, 1.5);
  const tower = new Group();
  tower.name = 'tower';
  const mast = box(0.12, 0.12, 3, 6, -6, 1.5);
  const head = box(0.2, 0.25, 0.2, 6, -6, 3.1);
  tower.add(mast, head);
  root.add(wall, tower);
  root.updateMatrixWorld(true);
  const scn = new Scenery(root, { exclude: [], x0: -40, x1: 40, y0: -4, field: { min: [-10, -4, 0], max: [10, 4, 2] } });
  return { scn, wall, mast, head };
}

describe('scenery probe', () => {
  it('sorts the venue into structure and props', () => {
    const { scn, wall, mast, head } = venue();
    expect(scn.structure).toContain(wall);
    expect(scn.props.map((p) => p.mesh)).toContain(mast);
    // too small to be a prop on its own
    expect(scn.props.map((p) => p.mesh)).not.toContain(head);
  });

  it('fades a whole assembly when any part of it is in the way', () => {
    const { scn, mast, head } = venue();
    const out: Mesh[] = [];
    scn.propsBetween(new Vector3(6, -10, 1.5), [new Vector3(6, 0, 1.5)], out);
    expect(out).toEqual(expect.arrayContaining([mast, head]));
    scn.propsBetween(new Vector3(0, -10, 1.5), [new Vector3(0, 0, 1.5)], out);
    expect(out).toEqual([]);
  });

  it('lists every fadeable mesh once, whole assemblies included', () => {
    const { scn, wall, mast, head } = venue();
    const all = scn.fadeable();
    expect(all).toEqual(expect.arrayContaining([mast, head]));
    expect(all).not.toContain(wall);
    expect(new Set(all).size).toBe(all.length);
  });

  it('pulls a camera in front of the wall with a clear sight line', () => {
    const { scn } = venue();
    const cam = new Vector3(0, -20, 1.5);
    const subject = new Vector3(0, 0, 0.6);
    const kept = scn.pullIn(cam, subject);
    expect(kept).toBeLessThan(1);
    expect(cam.y).toBeGreaterThanOrEqual(-12 + STRUCTURE_MARGIN - 0.2);
    expect(scn.segmentClear(cam, subject)).toBe(true);
    // a camera above the wall needs no move
    const high = new Vector3(0, -20, 12);
    expect(scn.pullIn(high, new Vector3(0, 0, 0.6))).toBe(1);
  });

  it('knows when the wall top cuts across the foot of the frame', () => {
    const { scn } = venue();
    const look = new Vector3(0, 0, 0.8);
    // behind the wall and only a little above it: the wall fills the bottom of the frame
    expect(scn.bottomClear(new Vector3(0, -16, 3.6), look, 30, 16 / 9)).toBe(false);
    // in front of it
    expect(scn.bottomClear(new Vector3(0, -10, 1.85), look, 30, 16 / 9)).toBe(true);
  });
});

describe('frame rays', () => {
  it('see past a kerb on the ground but not past a wall', () => {
    const root = new Group();
    const kerb = box(100, 0.3, 0.08, 0, 4.6, 0.04);
    const wall = box(40, 0.4, 3, 0, -6, 1.5);
    root.add(kerb, wall);
    root.updateMatrixWorld(true);
    const scn = new Scenery(root, { exclude: [], x0: -40, x1: 40, y0: -8, field: { min: [-10, -4, 0], max: [10, 4, 2] } });
    expect(scn.structure).toContain(kerb);
    // a jib on the infield 5 m up, looking down across the kerb toward the track
    const pos = new Vector3(0, 12, 5);
    const look = new Vector3(0, 0, 0.5);
    const hits = scn.frameHits(pos, look, 30, 16 / 9, 12, 0.1, true);
    expect(hits.every((h) => h === Infinity)).toBe(true);
    // the same jib with a wall between it and the field
    const blocked = scn.frameHits(new Vector3(0, -10, 2), new Vector3(0, 0, 0.5), 30, 16 / 9, 12, 0.1, true);
    expect(blocked[4]).toBeLessThan(5);
  });
});

describe('mark comparison', () => {
  function fakeAnalysis(rows: { valid: boolean; score: number | null; x: number }[], order: number[]): Analysis {
    const tracks = rows.map((r, i) => ({ index: i, valid: r.valid, score: r.score, marks: [], rootAt: (_t: number, o: Vector3) => o.set(0, -i, 0.8) }));
    return {
      kind: 'hjump',
      order,
      tracks,
      landingMarks: () => rows.map((r, i) => ({ index: i, pos: new Vector3(r.x, -i, 0), value: r.score ?? r.x, T: 1 })),
    } as unknown as Analysis;
  }

  it('crowns only a valid best mark and labels fouls', () => {
    // the longest jump was a foul: it never gets gold
    const an = fakeAnalysis(
      [
        { valid: false, score: null, x: 9 },
        { valid: true, score: 6.2, x: 6.2 },
        { valid: true, score: 5.1, x: 5.1 },
      ],
      [1, 2, 0],
    );
    const marks = compareMarks(an, ['A', 'B', 'C'], ['#111', '#222', '#333']);
    expect(marks.map((m) => m.best)).toEqual([false, true, false]);
    expect(marks[0]).toMatchObject({ valid: false, headline: 'FOUL', name: 'A' });
    expect(marks[1]).toMatchObject({ valid: true, headline: '6.20 m', name: 'B' });
  });

  it('keeps names on every tag in a small field', () => {
    const an = fakeAnalysis(
      [
        { valid: true, score: 5, x: 5 },
        { valid: true, score: 6, x: 6 },
        { valid: false, score: null, x: 7 },
      ],
      [1, 0, 2],
    );
    expect(compareMarks(an, [], []).every((m) => m.full)).toBe(true);
  });

  it('in a crowd of marks only the top three valid marks keep the name', () => {
    const scores = [3.5, 4.0, 4.8, 8.6, 12.3, 5.9, 4.2, 3.6];
    const rows: { valid: boolean; score: number | null; x: number }[] = scores.map((s) => ({ valid: true, score: s, x: s }));
    rows.push({ valid: false, score: null, x: 2 });
    const order = scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).map((p) => p[1]).concat([8]);
    const marks = compareMarks(fakeAnalysis(rows, order), [], []);
    expect(marks.filter((m) => m.full).map((m) => m.index).sort()).toEqual([3, 4, 5]);
    expect(marks.find((m) => m.index === 8)).toMatchObject({ headline: 'FOUL', full: false });
  });

  it('keeps the name on every crossbar tag of a vertical jump', () => {
    const tracks = Array.from({ length: 6 }, (_, i) => ({ index: i, valid: i > 0, score: i > 0 ? i / 4 : null, marks: [], T1: 1, rootAt: (_t: number, o: Vector3) => o.set(i, 0, 0) }));
    const an = { kind: 'vjump', order: [5, 4, 3, 2, 1, 0], tracks } as unknown as Analysis;
    expect(compareMarks(an, [], []).every((m) => m.full)).toBe(true);
  });

  it('has no gold when every attempt fouled', () => {
    const an = fakeAnalysis(
      [
        { valid: false, score: null, x: 3 },
        { valid: false, score: null, x: 4 },
      ],
      [0, 1],
    );
    expect(compareMarks(an, [], []).some((m) => m.best)).toBe(false);
  });
});
