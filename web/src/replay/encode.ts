// .olyr v1 encoder (mirror of src/olympics/replay/format.py). Used by tests and tools.
import type { OlyrHeader } from '../core/types';
import { OLYR_MAGIC, OLYR_VERSION } from './decode';

export async function gzip(u8: Uint8Array): Promise<Uint8Array> {
  const stream = new Blob([u8 as Uint8Array<ArrayBuffer>]).stream().pipeThrough(new CompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export async function encodeOlyr(
  header: OlyrHeader,
  frames: Float32Array,
  opts: { gzip?: boolean } = {},
): Promise<Uint8Array> {
  const expected = header.timing.n_frames * header.model.nq;
  if (frames.length !== expected) {
    throw new Error(`frames has ${frames.length} floats, header says ${header.timing.n_frames} x ${header.model.nq}`);
  }
  const hb = new TextEncoder().encode(JSON.stringify(header));
  const padded = (hb.length + 3) & ~3;
  const out = new Uint8Array(12 + padded + frames.byteLength);
  out.set(new TextEncoder().encode(OLYR_MAGIC), 0);
  const dv = new DataView(out.buffer);
  dv.setUint32(4, OLYR_VERSION, true);
  dv.setUint32(8, padded, true);
  out.set(hb, 12);
  out.fill(0x20, 12 + hb.length, 12 + padded);
  out.set(new Uint8Array(frames.buffer, frames.byteOffset, frames.byteLength), 12 + padded);
  return opts.gzip === false ? out : gzip(out);
}
