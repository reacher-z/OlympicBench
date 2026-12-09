"""`.olyr` v1 replay container: gzip( magic | version | header_len | JSON header | float32 qpos ).

Uncompressed layout (little-endian)::

    bytes 0..3   magic b"OLYR"
    u32          format_version = 1
    u32          header_len  (bytes of UTF-8 JSON, padded with spaces to a multiple of 4)
    header JSON
    f32[n_frames * nq]   qpos frames, row-major (frame-major)

The frames start at byte ``12 + header_len``, a multiple of 4, so a browser can view them
as a ``Float32Array`` without copying. The file is gzip level 9 with ``mtime=0`` so the same
recording always produces identical bytes. It is served as ``application/octet-stream`` and
gunzipped client-side (``DecompressionStream('gzip')``), never via HTTP ``Content-Encoding``.

Header schema (kept identical to ``web/src/core/types.ts`` ``OlyrHeader``)::

    format: "olyr"; version: 1
    event:  {id, name, category, unit: "m"|"s", higher_is_better}
    seed:   int
    agent:  {id, display_name, provider, policy_name,
             source: "agent_submission"|"baseline"|"harbor_solution", preview: bool}
    result: {valid, raw_score: number|null (null = no finite mark, e.g. DNF in a timed event),
             medal: "NONE"|"PARTICIPANT"|"BRONZE"|"SILVER"|"GOLD"|"WORLD_RECORD",
             normalized_score: number (0..1200), fouls: [{t, code, message}], metrics: {...},
             duration_s, sim_steps, integrity_ok}
    timing: {dt, n_frames, t0, t_last}     frame k is at t0 + k*dt; the final frame is at
                                            t_last (<= t0 + (n_frames-1)*dt when the episode
                                            ends mid control step)
    sync:   {t_start, t_gun?}              t_gun only for events with a start gun
    marks:  [{t, kind, pos?: [x,y,z], value?, label?}]   sorted by t, world frame, sim time
    physics:{...}                          event scene facts (water_z, bar_height, wind, ...)
    model:  {nq, nbody, bodies: [{id, name, parent, pos, quat, joints, geoms, role}]}
    static_geoms: [geom + world pos/quat]
    cameras: [{name, mode, body, pos, quat, fovy, target?}]

Quaternions are MuJoCo ``[w, x, y, z]``. Non-finite numbers are written as JSON ``null``.
"""

from __future__ import annotations

import gzip
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"OLYR"
VERSION = 1
FORMAT_NAME = "olyr"
GZIP_LEVEL = 9
_PREFIX = struct.Struct("<4sII")


def sanitize_json(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays to Python and non-finite floats to ``None``."""
    if isinstance(value, dict):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return sanitize_json(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    return value


def _frames_nq(header: dict[str, Any]) -> int | None:
    model = header.get("model")
    if isinstance(model, dict) and "nq" in model:
        return int(model["nq"])
    return None


def encode_olyr(header: dict[str, Any], frames: np.ndarray) -> bytes:
    """Return the uncompressed `.olyr` byte string for ``header`` and ``frames``."""
    arr = np.ascontiguousarray(frames, dtype="<f4")
    if arr.ndim != 2:
        raise ValueError(f"frames must be 2-D (n_frames, nq), got shape {arr.shape}")
    nq = _frames_nq(header)
    if nq is not None and arr.shape[1] != nq:
        raise ValueError(f"frames have {arr.shape[1]} columns but header model.nq = {nq}")
    timing = header.get("timing")
    if (
        isinstance(timing, dict)
        and "n_frames" in timing
        and int(timing["n_frames"]) != arr.shape[0]
    ):
        raise ValueError(
            f"frames have {arr.shape[0]} rows but timing.n_frames = {timing['n_frames']}"
        )

    text = json.dumps(
        sanitize_json(header), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    text += b" " * (-len(text) % 4)
    return _PREFIX.pack(MAGIC, VERSION, len(text)) + text + arr.tobytes(order="C")


def decode_olyr(blob: bytes) -> tuple[dict[str, Any], np.ndarray]:
    """Parse a gzip-compressed or raw `.olyr` blob into ``(header, frames[n, nq] float32)``."""
    if blob[:2] == b"\x1f\x8b":
        blob = gzip.decompress(blob)
    if len(blob) < _PREFIX.size:
        raise ValueError("not an .olyr file: too short")
    magic, version, header_len = _PREFIX.unpack_from(blob, 0)
    if magic != MAGIC:
        raise ValueError(f"not an .olyr file: bad magic {magic!r}")
    if version != VERSION:
        raise ValueError(f"unsupported .olyr version {version} (expected {VERSION})")
    start = _PREFIX.size + header_len
    if header_len % 4 or start > len(blob):
        raise ValueError(f"corrupt .olyr header length {header_len}")
    header = json.loads(blob[_PREFIX.size : start].decode("utf-8"))
    flat = np.frombuffer(blob, dtype="<f4", offset=start).astype(np.float32)
    nq = _frames_nq(header)
    if nq is None or nq <= 0:
        raise ValueError(".olyr header lacks model.nq")
    if flat.size % nq:
        raise ValueError(f"frame payload of {flat.size} floats is not a multiple of nq={nq}")
    return header, flat.reshape(-1, nq)


def write_olyr(path: str | Path, header: dict[str, Any], frames: np.ndarray) -> int:
    """Write a gzip `.olyr` file; returns the number of bytes written."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = gzip.compress(encode_olyr(header, frames), compresslevel=GZIP_LEVEL, mtime=0)
    out.write_bytes(data)
    return len(data)


def read_olyr(path: str | Path) -> tuple[dict[str, Any], np.ndarray]:
    """Read a `.olyr` file written by :func:`write_olyr`."""
    return decode_olyr(Path(path).read_bytes())
