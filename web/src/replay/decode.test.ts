import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { makeHeader } from '../../test/helpers/synthetic';
import { OlyrDecodeError, decodeOlyr } from './decode';
import { encodeOlyr } from './encode';

const FIXTURES = resolve(import.meta.dirname, '../../test/fixtures');

function toArrayBuffer(u8: Uint8Array): ArrayBuffer {
  return u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength) as ArrayBuffer;
}

function rawBlob(magic: string, version: number, headerJson: string, frames: Float32Array): ArrayBuffer {
  const hb = new TextEncoder().encode(headerJson);
  const padded = Math.ceil(hb.length / 4) * 4;
  const buf = new ArrayBuffer(12 + padded + frames.byteLength);
  const u8 = new Uint8Array(buf);
  u8.set(new TextEncoder().encode(magic).slice(0, 4), 0);
  const dv = new DataView(buf);
  dv.setUint32(4, version, true);
  dv.setUint32(8, padded, true);
  u8.set(hb, 12);
  u8.fill(0x20, 12 + hb.length, 12 + padded);
  new Uint8Array(buf, 12 + padded).set(new Uint8Array(frames.buffer, frames.byteOffset, frames.byteLength));
  return buf;
}

describe('decodeOlyr', () => {
  it('roundtrips synthetic', async () => {
    const nq = 8;
    const n = 5;
    const header = makeHeader({ nq, timing: { dt: 0.02, n_frames: n, t0: 0 } });
    const frames = new Float32Array(n * nq).map((_, i) => Math.sin(i) * 3.7);
    for (const gzip of [true, false]) {
      const bytes = await encodeOlyr(header, frames, { gzip });
      if (gzip) expect([bytes[0], bytes[1]]).toEqual([0x1f, 0x8b]);
      const rep = await decodeOlyr(toArrayBuffer(bytes), 'mem');
      expect(rep.nq).toBe(nq);
      expect(rep.nFrames).toBe(n);
      expect(rep.dt).toBe(0.02);
      expect(rep.source).toBe('mem');
      expect(rep.header).toEqual(header);
      expect(Array.from(rep.frames)).toEqual(Array.from(frames));
    }
  });

  it('decodes the python-written fixture', async () => {
    const buf = readFileSync(resolve(FIXTURES, 'synthetic_replay.olyr'));
    const rep = await decodeOlyr(toArrayBuffer(buf), 'synthetic_replay.olyr');
    expect(rep.header.format).toBe('olyr');
    expect(rep.header.event.id).toBe('synthetic');
    expect(rep.nq).toBe(rep.header.model.nq);
    expect(rep.frames.length).toBe(rep.nFrames * rep.nq);
    expect(rep.frames[2]).toBeGreaterThan(0.5); // pelvis z of frame 0
  });

  it('accepts header_len without padding', async () => {
    const header = makeHeader({ nq: 2, timing: { dt: 0.1, n_frames: 1, t0: 0 } });
    const json = JSON.stringify(header) + 'x'.repeat(0);
    const hb = new TextEncoder().encode(json);
    const padded = Math.ceil(hb.length / 4) * 4;
    const buf = new ArrayBuffer(12 + padded + 8);
    const u8 = new Uint8Array(buf);
    u8.set(new TextEncoder().encode('OLYR'), 0);
    new DataView(buf).setUint32(4, 1, true);
    new DataView(buf).setUint32(8, hb.length, true); // unpadded length
    u8.set(hb, 12);
    u8.fill(0x20, 12 + hb.length, 12 + padded);
    new Float32Array(buf, 12 + padded, 2).set([1.5, -2.5]);
    const rep = await decodeOlyr(buf, 'x');
    expect(Array.from(rep.frames)).toEqual([1.5, -2.5]);
  });

  it('rejects bad magic and version', async () => {
    const header = JSON.stringify(makeHeader({ nq: 1, timing: { dt: 0.02, n_frames: 1, t0: 0 } }));
    const frames = new Float32Array([1]);
    await expect(decodeOlyr(rawBlob('NOPE', 1, header, frames), 'a')).rejects.toThrow(/magic/i);
    await expect(decodeOlyr(rawBlob('OLYR', 2, header, frames), 'b')).rejects.toThrow(/version/i);
    await expect(decodeOlyr(rawBlob('OLYR', 2, header, frames), 'b')).rejects.toBeInstanceOf(OlyrDecodeError);
  });

  it('rejects non-gzip garbage, truncated gzip, and short frame data', async () => {
    await expect(decodeOlyr(new TextEncoder().encode('hello world, not a replay').buffer as ArrayBuffer, 'c')).rejects.toThrow(OlyrDecodeError);
    await expect(decodeOlyr(new Uint8Array([0x1f, 0x8b, 8, 0, 1, 2, 3]).buffer, 'd')).rejects.toThrow(/gzip/i);
    await expect(decodeOlyr(new ArrayBuffer(3), 'e')).rejects.toThrow(OlyrDecodeError);
    const header = JSON.stringify(makeHeader({ nq: 4, timing: { dt: 0.02, n_frames: 3, t0: 0 } }));
    await expect(decodeOlyr(rawBlob('OLYR', 1, header, new Float32Array(5)), 'f')).rejects.toThrow(/frame/i);
    await expect(decodeOlyr(rawBlob('OLYR', 1, '{"format":"olyr", broken', new Float32Array(0)), 'g')).rejects.toThrow(/header/i);
  });
});
