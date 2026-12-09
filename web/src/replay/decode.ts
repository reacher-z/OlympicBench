// .olyr v1 decoder (gzip of a JSON header plus float32 qpos frames). gzip is detected by its
// magic bytes and inflated with DecompressionStream, so files work whether or not the server
// sent Content-Encoding.
import type { OlyrHeader, Replay } from '../core/types';

export const OLYR_MAGIC = 'OLYR';
export const OLYR_VERSION = 1;
const PREFIX_BYTES = 12;

export type OlyrDecodeErrorCode = 'too_short' | 'gzip' | 'magic' | 'version' | 'header' | 'frames';

export class OlyrDecodeError extends Error {
  readonly code: OlyrDecodeErrorCode;
  readonly source: string;
  constructor(code: OlyrDecodeErrorCode, source: string, message: string) {
    super(`${source}: ${message}`);
    this.name = 'OlyrDecodeError';
    this.code = code;
    this.source = source;
  }
}

export function isGzip(u8: Uint8Array): boolean {
  return u8.length >= 2 && u8[0] === 0x1f && u8[1] === 0x8b;
}

export async function gunzip(u8: Uint8Array): Promise<Uint8Array> {
  const stream = new Blob([u8 as Uint8Array<ArrayBuffer>]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

const align4 = (n: number) => (n + 3) & ~3;

export async function decodeOlyr(buf: ArrayBuffer, source: string): Promise<Replay> {
  let u8: Uint8Array = new Uint8Array(buf);
  if (isGzip(u8)) {
    try {
      u8 = await gunzip(u8);
    } catch {
      throw new OlyrDecodeError('gzip', source, 'corrupt or truncated gzip data');
    }
  }
  if (u8.byteLength < PREFIX_BYTES) {
    throw new OlyrDecodeError('too_short', source, `file is ${u8.byteLength} bytes, not an .olyr replay`);
  }
  const magic = String.fromCharCode(u8[0], u8[1], u8[2], u8[3]);
  if (magic !== OLYR_MAGIC) {
    throw new OlyrDecodeError('magic', source, `bad magic ${JSON.stringify(magic)}, expected "OLYR"`);
  }
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const version = dv.getUint32(4, true);
  if (version !== OLYR_VERSION) {
    throw new OlyrDecodeError('version', source, `unsupported format version ${version} (this viewer reads v${OLYR_VERSION})`);
  }
  const headerLen = dv.getUint32(8, true);
  if (PREFIX_BYTES + headerLen > u8.byteLength) {
    throw new OlyrDecodeError('header', source, `header length ${headerLen} exceeds file size`);
  }
  let header: OlyrHeader;
  try {
    header = JSON.parse(new TextDecoder().decode(u8.subarray(PREFIX_BYTES, PREFIX_BYTES + headerLen))) as OlyrHeader;
  } catch (err) {
    throw new OlyrDecodeError('header', source, `header JSON does not parse (${(err as Error).message})`);
  }
  validateHeader(header, source);

  const nq = header.model.nq;
  const nFrames = header.timing.n_frames;
  const frameStart = PREFIX_BYTES + align4(headerLen);
  const expected = nFrames * nq * 4;
  const available = u8.byteLength - frameStart;
  if (available < expected) {
    throw new OlyrDecodeError('frames', source, `frame data is ${available} bytes, expected ${nFrames} frames x ${nq} floats = ${expected}`);
  }
  // copy into a fresh, 4-byte aligned buffer so Float32Array never sees an odd offset
  const frames = new Float32Array(nFrames * nq);
  new Uint8Array(frames.buffer).set(u8.subarray(frameStart, frameStart + expected));
  return { header, frames, nq, nFrames, dt: header.timing.dt, source };
}

function validateHeader(h: OlyrHeader, source: string): void {
  const fail = (msg: string): never => {
    throw new OlyrDecodeError('header', source, msg);
  };
  if (!h || typeof h !== 'object') fail('header is not an object');
  if (h.format !== 'olyr') fail(`header.format is ${JSON.stringify(h.format)}, expected "olyr"`);
  if (h.version !== OLYR_VERSION) fail(`header.version ${h.version} does not match v${OLYR_VERSION}`);
  if (!h.model || !Number.isInteger(h.model.nq) || h.model.nq < 0) fail('header.model.nq missing');
  if (!Array.isArray(h.model.bodies)) fail('header.model.bodies missing');
  if (!h.timing || !Number.isInteger(h.timing.n_frames) || h.timing.n_frames < 1) fail('header.timing.n_frames missing');
  if (!(h.timing.dt > 0)) fail('header.timing.dt must be > 0');
  h.timing.t0 ??= 0;
  h.sync ??= { t_start: h.timing.t0 };
  h.marks ??= [];
  h.static_geoms ??= [];
  h.cameras ??= [];
  h.physics ??= {};
}

export async function loadReplay(url: string, init?: RequestInit): Promise<Replay> {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return decodeOlyr(await res.arrayBuffer(), url);
}
