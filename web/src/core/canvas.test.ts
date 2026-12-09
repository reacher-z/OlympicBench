// Canvas textures must be CPU-backed: uploading a GPU-backed 2D canvas to a WebGPU texture
// (copyExternalImageToTexture) forces a GPU readback that blocks the main thread for tens of
// milliseconds per upload, which shows as periodic stutter whenever a scoreboard or clock redraws.
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { describe, expect, it } from 'vitest';

const SRC = join(import.meta.dirname, '..');
// canvases that are never uploaded as textures
const EXEMPT = new Set(['ui/capture.ts']);

function sources(dir: string): string[] {
  return readdirSync(dir).flatMap((n) => {
    const p = join(dir, n);
    if (statSync(p).isDirectory()) return sources(p);
    return p.endsWith('.ts') && !p.endsWith('.test.ts') ? [p] : [];
  });
}

describe('canvas textures', () => {
  it('create every 2D context with willReadFrequently', () => {
    const offenders: string[] = [];
    for (const file of sources(SRC)) {
      const rel = relative(SRC, file);
      if (EXEMPT.has(rel)) continue;
      readFileSync(file, 'utf8')
        .split('\n')
        .forEach((line, i) => {
          if (/getContext\(\s*['"]2d['"]/.test(line) && !/willReadFrequently/.test(line)) offenders.push(`${rel}:${i + 1}`);
        });
    }
    expect(offenders).toEqual([]);
  });
});
