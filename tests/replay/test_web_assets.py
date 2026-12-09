"""G1 web asset (`web/public/assets/g1.glb`) checks against the compiled MuJoCo meshes.

`scripts/build_web_assets.py` writes two GLBs:

- `web/public/assets/g1.glb` (shipped, committed): meshopt-compressed + KHR_mesh_quantization.
  Vertex data is compressed, so these tests read it at the JSON level only: node / mesh
  names, hierarchy, POSITION accessor min/max dequantized through the node transform,
  index counts, required extensions, byte size.
- `build/web_assets/g1.simplified.glb` (gitignored intermediate): the same simplified
  geometry before quantization + meshopt, float32 positions. When present, every vertex is
  checked, so the vertex-level bounds test runs on any machine that ran the build script.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import mujoco
import numpy as np
import pytest

from olympics.core.registry import make_event

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS = REPO_ROOT / "web" / "public" / "assets"
GLB = ASSETS / "g1.glb"
META = ASSETS / "g1.meta.json"
STANDPOSE = ASSETS / "g1.standpose.json"
INTERMEDIATE = REPO_ROOT / "build" / "web_assets" / "g1.simplified.glb"

BOUNDS_TOL_M = 0.002
MAX_TRIS = 400_000
MAX_BYTES = 4 * 1024 * 1024
N_MESHES = 49

_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_NORMALIZE_DIVISOR = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}
_TYPE_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _read_glb(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and version == 2 and length == len(raw)
    json_len, json_type = struct.unpack_from("<I4s", raw, 12)
    assert json_type == b"JSON"
    doc = json.loads(raw[20 : 20 + json_len])
    off = 20 + json_len
    binary = b""
    if off < len(raw):
        bin_len, bin_type = struct.unpack_from("<I4s", raw, off)
        assert bin_type == b"BIN\x00"
        binary = raw[off + 8 : off + 8 + bin_len]
    return doc, binary


def _accessor_array(doc: dict, binary: bytes, index: int) -> np.ndarray:
    """Decode an uncompressed accessor to a float64 (count, width) array."""
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    assert "extensions" not in view, "intermediate GLB must be uncompressed"
    dtype = np.dtype(_COMPONENT_DTYPE[acc["componentType"]])
    width = _TYPE_WIDTH[acc["type"]]
    stride = view.get("byteStride", dtype.itemsize * width)
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    rows = np.ndarray(
        shape=(count, width),
        dtype=dtype,
        buffer=binary,
        offset=start,
        strides=(stride, dtype.itemsize),
    )
    out = rows.astype(np.float64)
    if acc.get("normalized"):
        out = np.maximum(out / _NORMALIZE_DIVISOR[acc["componentType"]], -1.0)
    return out


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    m = np.eye(4)
    m[:3, :3] = rot * s[None, :]
    m[:3, 3] = t
    return m


def _mesh_nodes(doc: dict) -> dict[str, tuple[np.ndarray, dict]]:
    """Map each named root node to (mesh-frame matrix of its mesh, glTF mesh).

    Contract: every root node is named after a MuJoCo mesh and has an identity transform;
    the mesh hangs either on that node or on its single child (which then carries the
    KHR_mesh_quantization dequantization transform).
    """
    scene = doc["scenes"][doc.get("scene", 0)]
    out: dict[str, tuple[np.ndarray, dict]] = {}
    for idx in scene["nodes"]:
        node = doc["nodes"][idx]
        name = node["name"]
        root_m = _node_matrix(node)
        assert np.allclose(root_m, np.eye(4)), f"root node {name} must have identity transform"
        if "mesh" in node:
            holder, m = node, root_m
        else:
            children = node.get("children", [])
            assert len(children) == 1, f"node {name} must hold exactly one mesh child"
            holder = doc["nodes"][children[0]]
            m = root_m @ _node_matrix(holder)
        mesh = doc["meshes"][holder["mesh"]]
        assert mesh["name"] == name, f"mesh name {mesh['name']!r} != node name {name!r}"
        assert name not in out, f"duplicate node name {name}"
        out[name] = (m, mesh)
    return out


@pytest.fixture(scope="module")
def compiled_meshes() -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    event = make_event("long_jump")
    event.reset(seed=0)
    model = event.model
    meshes: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    for i in range(model.nmesh):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i)
        adr, num = int(model.mesh_vertadr[i]), int(model.mesh_vertnum[i])
        vert = np.asarray(model.mesh_vert[adr : adr + num], dtype=np.float64)
        meshes[name] = (vert.min(axis=0), vert.max(axis=0), int(model.mesh_facenum[i]))
    return meshes


def _require(path: Path) -> None:
    if not path.exists():
        pytest.fail(f"{path} missing: run `python scripts/build_web_assets.py`")


def test_glb_meshes_match_compiled_bounds(compiled_meshes) -> None:
    _require(GLB)
    assert GLB.stat().st_size <= MAX_BYTES
    doc, _ = _read_glb(GLB)
    required = set(doc.get("extensionsRequired", []))
    assert {"EXT_meshopt_compression", "KHR_mesh_quantization"} <= required

    nodes = _mesh_nodes(doc)
    assert len(compiled_meshes) == N_MESHES
    assert list(nodes) == list(compiled_meshes), "root node names/order must equal MuJoCo meshes"

    total_tris = 0
    for name, (matrix, mesh) in nodes.items():
        assert len(mesh["primitives"]) == 1
        prim = mesh["primitives"][0]
        assert prim.get("mode", 4) == 4
        assert {"POSITION", "NORMAL"} <= set(prim["attributes"])
        total_tris += doc["accessors"][prim["indices"]]["count"] // 3

        acc = doc["accessors"][prim["attributes"]["POSITION"]]
        lo = np.asarray(acc["min"], dtype=np.float64)
        hi = np.asarray(acc["max"], dtype=np.float64)
        if acc.get("normalized"):
            div = _NORMALIZE_DIVISOR[acc["componentType"]]
            lo, hi = np.maximum(lo / div, -1.0), np.maximum(hi / div, -1.0)
        corners = np.array(
            [[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        )
        frame = (matrix @ corners.T).T[:, :3]
        want_lo, want_hi, _ = compiled_meshes[name]
        err = max(
            np.abs(frame.min(axis=0) - want_lo).max(), np.abs(frame.max(axis=0) - want_hi).max()
        )
        assert err <= BOUNDS_TOL_M, f"{name}: AABB off by {err * 1000:.2f} mm"

    assert total_tris <= MAX_TRIS


def test_simplified_intermediate_vertex_bounds(compiled_meshes) -> None:
    if not INTERMEDIATE.exists():
        pytest.skip(f"{INTERMEDIATE} not built on this machine (gitignored build output)")
    doc, binary = _read_glb(INTERMEDIATE)
    assert not doc.get("extensionsUsed"), "intermediate must be plain glTF"
    nodes = _mesh_nodes(doc)
    assert list(nodes) == list(compiled_meshes)
    for name, (matrix, mesh) in nodes.items():
        assert np.allclose(matrix, np.eye(4)), f"{name}: intermediate mesh must be untransformed"
        prim = mesh["primitives"][0]
        pos = _accessor_array(doc, binary, prim["attributes"]["POSITION"])
        nrm = _accessor_array(doc, binary, prim["attributes"]["NORMAL"])
        idx = _accessor_array(doc, binary, prim["indices"]).astype(np.int64).ravel()
        assert idx.size % 3 == 0 and idx.min() >= 0 and idx.max() < len(pos)
        used = pos[np.unique(idx)]
        want_lo, want_hi, _ = compiled_meshes[name]
        err = max(
            np.abs(used.min(axis=0) - want_lo).max(), np.abs(used.max(axis=0) - want_hi).max()
        )
        assert err <= BOUNDS_TOL_M, f"{name}: vertex AABB off by {err * 1000:.2f} mm"
        assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-3), f"{name}: normals"


def test_meta_matches_glb(compiled_meshes) -> None:
    _require(META)
    meta = json.loads(META.read_text())
    assert list(meta) == list(compiled_meshes)
    doc, _ = _read_glb(GLB)
    nodes = _mesh_nodes(doc)
    for name, entry in meta.items():
        assert set(entry) >= {"tris_before", "tris_after", "bytes"}
        prim = nodes[name][1]["primitives"][0]
        assert entry["tris_after"] == doc["accessors"][prim["indices"]]["count"] // 3
        assert entry["tris_before"] == compiled_meshes[name][2]
        assert 0 < entry["tris_after"] <= entry["tris_before"]
        assert entry["bytes"] > 0
    assert sum(e["tris_after"] for e in meta.values()) <= MAX_TRIS


def test_standpose_places_every_visual_mesh(compiled_meshes) -> None:
    _require(STANDPOSE)
    pose = json.loads(STANDPOSE.read_text())
    geoms = pose["geoms"]
    assert sorted(g["mesh"] for g in geoms) == sorted(compiled_meshes)
    for g in geoms:
        assert len(g["pos"]) == 3 and len(g["quat"]) == 4 and len(g["rgba"]) == 4
        assert abs(np.linalg.norm(g["quat"]) - 1.0) < 1e-6
    feet_z = [g["pos"][2] for g in geoms if "ankle_roll" in g["mesh"]]
    head_z = [g["pos"][2] for g in geoms if g["mesh"] == "head_link"]
    assert min(feet_z) < 0.15 and head_z[0] > 1.0, "stand pose must be upright on z=0"
