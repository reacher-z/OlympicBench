"""`.olyr` container: gzip + magic + version + padded JSON header + float32 frames."""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from olympics.replay.format import MAGIC, VERSION, read_olyr, write_olyr


def _header(n: int, nq: int) -> dict:
    return {
        "format": "olyr",
        "version": VERSION,
        "event": {"id": "unit", "name": "Unit Test"},
        "timing": {"dt": 0.02, "n_frames": n, "t0": 0.0},
        "model": {"nq": nq, "bodies": []},
        "label": "ünïcode ✓",
    }


def test_roundtrip_bytes_and_values(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    frames = rng.normal(size=(37, 50)).astype(np.float32)
    path = tmp_path / "x.olyr"
    n_written = write_olyr(path, _header(37, 50), frames)

    raw = path.read_bytes()
    assert n_written == len(raw)
    assert raw[:2] == b"\x1f\x8b"

    blob = gzip.decompress(raw)
    assert blob[:4] == MAGIC == b"OLYR"
    version, header_len = struct.unpack_from("<II", blob, 4)
    assert version == VERSION == 1
    assert header_len % 4 == 0
    header_json = blob[12 : 12 + header_len].decode("utf-8")
    assert json.loads(header_json)["label"] == "ünïcode ✓"
    assert len(blob) == 12 + header_len + 37 * 50 * 4

    header, back = read_olyr(path)
    assert header["label"] == "ünïcode ✓"
    assert back.dtype == np.float32
    assert back.shape == (37, 50)
    assert np.array_equal(back, frames)


def test_write_is_deterministic(tmp_path: Path) -> None:
    frames = np.arange(20, dtype=np.float32).reshape(4, 5)
    a = tmp_path / "a.olyr"
    b = tmp_path / "b.olyr"
    write_olyr(a, _header(4, 5), frames)
    write_olyr(b, _header(4, 5), frames)
    assert a.read_bytes() == b.read_bytes()


def test_non_finite_header_numbers_become_null(tmp_path: Path) -> None:
    header = _header(2, 3)
    header["result"] = {
        "raw_score": float("inf"),
        "metrics": {"x": float("nan"), "ok": [1.0, -float("inf")]},
    }
    path = tmp_path / "nf.olyr"
    write_olyr(path, header, np.zeros((2, 3), dtype=np.float32))
    back, _ = read_olyr(path)
    assert back["result"]["raw_score"] is None
    assert back["result"]["metrics"] == {"x": None, "ok": [1.0, None]}


def test_rejects_bad_magic(tmp_path: Path) -> None:
    path = tmp_path / "bad.olyr"
    path.write_bytes(gzip.compress(b"NOPE" + struct.pack("<II", 1, 4) + b"{}  "))
    with pytest.raises(ValueError, match="magic"):
        read_olyr(path)


def test_rejects_bad_version(tmp_path: Path) -> None:
    path = tmp_path / "v2.olyr"
    path.write_bytes(gzip.compress(MAGIC + struct.pack("<II", 2, 4) + b"{}  "))
    with pytest.raises(ValueError, match="version"):
        read_olyr(path)


def test_rejects_frame_shape_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_olyr(tmp_path / "m.olyr", _header(5, 50), np.zeros((4, 50), dtype=np.float32))
    with pytest.raises(ValueError):
        write_olyr(tmp_path / "m.olyr", _header(4, 50), np.zeros((4, 49), dtype=np.float32))
