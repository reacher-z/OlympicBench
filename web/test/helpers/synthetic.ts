// Tiny in-memory replays for unit tests.
import type { OlyrBody, OlyrHeader, Replay } from '../../src/core/types';

export function makeHeader(over: Partial<OlyrHeader> & { bodies?: OlyrBody[]; nq?: number } = {}): OlyrHeader {
  const bodies: OlyrBody[] = over.bodies ?? [
    {
      id: 1, name: 'root', parent: 0, pos: [0, 0, 0], quat: [1, 0, 0, 0], role: 'robot',
      joints: [{ type: 'free', qposadr: 0, axis: [0, 0, 1], pos: [0, 0, 0] }],
      geoms: [{ name: 'g', type: 'box', size: [0.1, 0.1, 0.1], pos: [0, 0, 0], quat: [1, 0, 0, 0], rgba: [1, 1, 1, 1] }],
    },
    {
      id: 2, name: 'arm', parent: 1, pos: [0.5, 0, 0], quat: [1, 0, 0, 0], role: 'robot',
      joints: [{ type: 'hinge', qposadr: 7, axis: [0, 0, 1], pos: [0, 0, 0] }],
      geoms: [],
    },
  ];
  const nq = over.nq ?? 8;
  const { bodies: _b, nq: _n, ...rest } = over;
  void _b; void _n;
  return {
    format: 'olyr', version: 1,
    event: { id: 'unit', name: 'Unit', category: 'track', unit: 's', higher_is_better: false },
    seed: 0,
    agent: { id: 'unit-agent', display_name: 'Unit Agent', provider: 'baseline', policy_name: 'p', source: 'baseline', preview: true },
    result: { valid: true, raw_score: 1.5, medal: 'NONE', normalized_score: null, fouls: [], metrics: {} },
    timing: { dt: 0.02, n_frames: 3, t0: 0 },
    sync: { t_start: 0 },
    marks: [],
    model: { nq, bodies },
    static_geoms: [],
    cameras: [],
    physics: {},
    ...rest,
  };
}

/** Builds a Replay from per-frame qpos rows. */
export function makeReplay(rows: number[][], over: Partial<OlyrHeader> & { bodies?: OlyrBody[] } = {}): Replay {
  const nq = rows[0].length;
  const dt = over.timing?.dt ?? 0.02;
  const header = makeHeader({ ...over, nq, timing: { dt, n_frames: rows.length, t0: over.timing?.t0 ?? 0 } });
  const frames = new Float32Array(rows.length * nq);
  rows.forEach((r, k) => frames.set(r, k * nq));
  return { header, frames, nq, nFrames: rows.length, dt, source: 'unit' };
}
