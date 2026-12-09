"""Build the G1 robot web asset (`web/public/assets/g1.glb`) from the compiled MuJoCo model.

MuJoCo recenters mesh vertices at compile time, so the browser must use the compiled
`mesh_vert`/`mesh_face` (not the raw STL files) for `geom_pos`/`geom_quat` to place them.

Pipeline:
  1. Compile one event (default `long_jump`; every event shares the G1 meshes).
  2. Per MuJoCo mesh: vertices in the compiled mesh frame (Z-up, meters), crease-angle
     smooth normals (vertices split at hard edges), one raw GLB per mesh.
  3. `gltf-transform weld` + `simplify` per mesh, each with its own error budget: an
     absolute deviation in meters converted to the mesh-relative error meshopt expects.
     Hand meshes get a larger budget. Budgets scale up until the robot is <= 400k tris.
  4. Assemble `build/web_assets/g1.simplified.glb` (float32, uncompressed, gitignored).
  5. `gltf-transform meshopt` (KHR_mesh_quantization + EXT_meshopt_compression) ->
     `web/public/assets/g1.glb` (<= 4 MB), plus `g1.meta.json` and `g1.standpose.json`.

GLB layout (consumer contract):
  scene root nodes, in MuJoCo mesh-id order, each named exactly as the MuJoCo mesh and
  with an identity transform. Each root node has one unnamed child node holding the glTF
  mesh (the mesh is named as the MuJoCo mesh; three's GLTFLoader names that object
  `<name>_1`). The child carries the quantization transform (uniform scale + translation),
  so root-node space == MuJoCo compiled mesh frame. Place a mesh by cloning the root node
  and setting its position/quaternion to the geom pos/quat; never drop the child's
  transform (e.g. by reusing only `child.geometry`).

Run from the repo root:
  PYTHONPATH=src python scripts/build_web_assets.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from olympics.core.registry import make_event
from olympics.core.robot_loader import reset_g1_pose

REPO_ROOT = Path(__file__).resolve().parents[1]

GLTF_TRANSFORM = ["npx", "-y", "@gltf-transform/cli@4.5.1"]
MAX_TRIS = 400_000
MAX_BYTES = 4 * 1024 * 1024
CREASE_DEG = 40.0
# Absolute simplification error budgets (meters of surface deviation).
BODY_ERROR_M = 0.00008
HAND_ERROR_M = 0.00020
BUDGET_GROWTH = 1.25
MAX_BUDGET_ROUNDS = 12

_ARRAY_BUFFER = 34962
_ELEMENT_ARRAY_BUFFER = 34963
_FLOAT = 5126
_UINT16 = 5123
_UINT32 = 5125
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


@dataclass
class MeshGeometry:
    name: str
    positions: np.ndarray  # (n, 3) float32, MuJoCo compiled mesh frame
    normals: np.ndarray  # (n, 3) float32, unit
    indices: np.ndarray  # (m*3,) uint32

    @property
    def n_tris(self) -> int:
        return int(self.indices.size // 3)


# --------------------------------------------------------------------------- model


def compile_model(event_id: str) -> mujoco.MjModel:
    event = make_event(event_id)
    event.reset(seed=0)
    assert event.model is not None
    return event.model


def mesh_names(model: mujoco.MjModel) -> list[str]:
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i) for i in range(model.nmesh)]


def mesh_arrays(model: mujoco.MjModel, mesh_id: int) -> tuple[np.ndarray, np.ndarray]:
    vadr, vnum = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
    fadr, fnum = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
    verts = np.asarray(model.mesh_vert[vadr : vadr + vnum], dtype=np.float64)
    faces = np.asarray(model.mesh_face[fadr : fadr + fnum], dtype=np.int64)
    if faces.size and (faces.min() < 0 or faces.max() >= vnum):
        raise ValueError(f"mesh {mesh_id}: face indices out of range")
    return verts, faces


# --------------------------------------------------------------------------- normals


def _corner_angles(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        u, w = b - a, c - a
        nu, nw = np.linalg.norm(u, axis=1), np.linalg.norm(w, axis=1)
        denom = np.where(nu * nw > 0.0, nu * nw, 1.0)
        cos = np.clip(np.einsum("ij,ij->i", u, w) / denom, -1.0, 1.0)
        return np.where(nu * nw > 0.0, np.arccos(cos), 0.0)

    return np.stack([angle(p0, p1, p2), angle(p1, p2, p0), angle(p2, p0, p1)], axis=1)


def crease_normals(
    name: str, verts: np.ndarray, faces: np.ndarray, crease_deg: float = CREASE_DEG
) -> MeshGeometry:
    """Angle-weighted smooth normals, split at edges whose dihedral angle exceeds the crease.

    Each triangle corner starts in its own group. Corners at the same vertex are merged across
    every manifold edge whose two faces bend less than `crease_deg`; each resulting corner
    group around a vertex becomes one output vertex with its own normal.
    """
    nf = len(faces)
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn_len = np.linalg.norm(fn, axis=1)
    valid = fn_len > 1e-14
    fn_unit = np.zeros_like(fn)
    fn_unit[valid] = fn[valid] / fn_len[valid, None]
    weights = _corner_angles(p0, p1, p2)  # (nf, 3)

    # Directed edge k of face f runs from corner (f, k) to corner (f, k+1).
    corner_a = (np.arange(nf)[:, None] * 3 + np.array([0, 1, 2])[None, :]).ravel()
    corner_b = (np.arange(nf)[:, None] * 3 + np.array([1, 2, 0])[None, :]).ravel()
    va, vb = faces.ravel()[corner_a], faces.ravel()[corner_b]
    nv = len(verts)
    key = np.minimum(va, vb) * nv + np.maximum(va, vb)
    order = np.argsort(key, kind="stable")
    skey = key[order]
    starts = np.flatnonzero(np.r_[True, skey[1:] != skey[:-1]])
    counts = np.diff(np.r_[starts, len(skey)])
    pair = starts[counts == 2]
    e1, e2 = order[pair], order[pair + 1]
    f1, f2 = e1 // 3, e2 // 3
    smooth = valid[f1] & valid[f2]
    smooth &= np.einsum("ij,ij->i", fn_unit[f1], fn_unit[f2]) >= math.cos(math.radians(crease_deg))
    e1, e2 = e1[smooth], e2[smooth]
    same_dir = va[e1] == va[e2]
    # Link the corners that sit on the same vertex on both sides of the shared edge.
    link_a = np.where(same_dir, corner_a[e2], corner_b[e2])
    link_b = np.where(same_dir, corner_b[e2], corner_a[e2])
    rows = np.r_[corner_a[e1], corner_b[e1]]
    cols = np.r_[link_a, link_b]
    n_corners = nf * 3
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_corners,) * 2)
    _, labels = connected_components(graph, directed=False)

    corner_vertex = faces.ravel()
    corner_normal = (fn_unit[:, None, :] * weights[:, :, None]).reshape(-1, 3)
    uniq, inverse = np.unique(labels, return_inverse=True)
    group_normal = np.zeros((len(uniq), 3))
    np.add.at(group_normal, inverse, corner_normal)
    group_vertex = np.zeros(len(uniq), dtype=np.int64)
    group_vertex[inverse] = corner_vertex

    # Degenerate-only groups fall back to the vertex's full angle-weighted normal.
    lengths = np.linalg.norm(group_normal, axis=1)
    weak = lengths < 1e-12
    if weak.any():
        vertex_normal = np.zeros((nv, 3))
        np.add.at(vertex_normal, corner_vertex, corner_normal)
        group_normal[weak] = vertex_normal[group_vertex[weak]]
        lengths = np.linalg.norm(group_normal, axis=1)
        still = lengths < 1e-12
        group_normal[still] = [0.0, 0.0, 1.0]
        lengths[still] = 1.0
    group_normal /= lengths[:, None]

    return MeshGeometry(
        name=name,
        positions=verts[group_vertex].astype(np.float32),
        normals=group_normal.astype(np.float32),
        indices=inverse.astype(np.uint32),
    )


# --------------------------------------------------------------------------- GLB io


def _pad4(data: bytes, fill: bytes = b"\x00") -> bytes:
    return data + fill * ((-len(data)) % 4)


def write_glb(path: Path, meshes: list[MeshGeometry], nested: bool) -> None:
    """Write plain glTF 2.0 (float32 POSITION/NORMAL, uint32/uint16 indices).

    nested=False: one root node per mesh holding the mesh.
    nested=True: one identity root node per mesh with a single child holding the mesh, so
    gltf-transform's quantize puts its transform on the child, not on the named root.
    """
    blob = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []
    gl_meshes: list[dict] = []
    nodes: list[dict] = []
    roots: list[int] = []

    def add_view(data: bytes, target: int) -> int:
        offset = len(blob)
        blob.extend(_pad4(data))
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
        return len(views) - 1

    for mesh in meshes:
        pos = np.ascontiguousarray(mesh.positions, dtype=np.float32)
        nrm = np.ascontiguousarray(mesh.normals, dtype=np.float32)
        small = len(pos) < 65535
        idx = np.ascontiguousarray(mesh.indices, dtype=np.uint16 if small else np.uint32)
        a_pos = len(accessors)
        accessors.append(
            {
                "bufferView": add_view(pos.tobytes(), _ARRAY_BUFFER),
                "componentType": _FLOAT,
                "count": len(pos),
                "type": "VEC3",
                "min": [float(x) for x in pos.min(axis=0)],
                "max": [float(x) for x in pos.max(axis=0)],
            }
        )
        accessors.append(
            {
                "bufferView": add_view(nrm.tobytes(), _ARRAY_BUFFER),
                "componentType": _FLOAT,
                "count": len(nrm),
                "type": "VEC3",
            }
        )
        accessors.append(
            {
                "bufferView": add_view(idx.tobytes(), _ELEMENT_ARRAY_BUFFER),
                "componentType": _UINT16 if small else _UINT32,
                "count": int(idx.size),
                "type": "SCALAR",
            }
        )
        gl_meshes.append(
            {
                "name": mesh.name,
                "primitives": [
                    {
                        "attributes": {"POSITION": a_pos, "NORMAL": a_pos + 1},
                        "indices": a_pos + 2,
                        "mode": 4,
                    }
                ],
            }
        )
        mesh_index = len(gl_meshes) - 1
        if nested:
            nodes.append({"name": mesh.name, "children": [len(nodes) + 1]})
            roots.append(len(nodes) - 1)
            nodes.append({"mesh": mesh_index})
        else:
            nodes.append({"name": mesh.name, "mesh": mesh_index})
            roots.append(len(nodes) - 1)

    doc = {
        "asset": {"version": "2.0", "generator": "olympicbench scripts/build_web_assets.py"},
        "scene": 0,
        "scenes": [{"name": "g1", "nodes": roots}],
        "nodes": nodes,
        "meshes": gl_meshes,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    json_chunk = _pad4(json.dumps(doc, separators=(",", ":")).encode(), b" ")
    bin_chunk = bytes(blob)
    total = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    out = bytearray(struct.pack("<4sII", b"glTF", 2, total))
    out += struct.pack("<I4s", len(json_chunk), b"JSON") + json_chunk
    out += struct.pack("<I4s", len(bin_chunk), b"BIN\x00") + bin_chunk
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


def read_glb(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    magic, version, _ = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"{path}: not a glTF 2.0 binary")
    json_len, _ = struct.unpack_from("<I4s", raw, 12)
    doc = json.loads(raw[20 : 20 + json_len])
    off = 20 + json_len
    binary = b""
    if off < len(raw):
        bin_len, _ = struct.unpack_from("<I4s", raw, off)
        binary = raw[off + 8 : off + 8 + bin_len]
    return doc, binary


def accessor_array(doc: dict, binary: bytes, index: int) -> np.ndarray:
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    if "extensions" in view:
        raise ValueError("compressed bufferView; read the uncompressed intermediate instead")
    dtype = np.dtype(_COMPONENT_DTYPE[acc["componentType"]])
    width = _TYPE_WIDTH[acc["type"]]
    stride = view.get("byteStride", dtype.itemsize * width)
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    rows = np.ndarray(
        (acc["count"], width),
        dtype=dtype,
        buffer=binary,
        offset=start,
        strides=(stride, dtype.itemsize),
    )
    out = np.array(rows)
    if acc.get("normalized"):
        out = np.maximum(out.astype(np.float64) / _NORMALIZE_DIVISOR[acc["componentType"]], -1.0)
    return out


def read_single_mesh(path: Path, name: str) -> MeshGeometry:
    doc, binary = read_glb(path)
    [mesh] = [m for m in doc["meshes"] if m.get("name") == name]
    [prim] = mesh["primitives"]
    return MeshGeometry(
        name=name,
        positions=accessor_array(doc, binary, prim["attributes"]["POSITION"]).astype(np.float32),
        normals=accessor_array(doc, binary, prim["attributes"]["NORMAL"]).astype(np.float32),
        indices=accessor_array(doc, binary, prim["indices"]).astype(np.uint32).ravel(),
    )


# --------------------------------------------------------------------------- gltf-transform


def gltf_transform(*args: str | Path) -> None:
    cmd = [*GLTF_TRANSFORM, *(str(a) for a in args)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}")


def is_hand(name: str) -> bool:
    return "_hand_" in name


def error_budget(name: str, scale: float) -> float:
    return (HAND_ERROR_M if is_hand(name) else BODY_ERROR_M) * scale


def simplify_mesh(work: Path, mesh: MeshGeometry, abs_error: float) -> MeshGeometry:
    """weld + simplify one mesh with an absolute error budget (meters).

    meshopt measures error relative to the mesh extent (largest AABB side), so the absolute
    budget is divided by this mesh's extent. Results are cached under a hash of the raw GLB.
    """
    raw = work / "raw" / f"{mesh.name}.glb"
    digest = hashlib.sha1(raw.read_bytes()).hexdigest()[:12]
    extent = float(np.ptp(mesh.positions, axis=0).max())
    rel_error = abs_error / extent
    welded = work / "welded" / f"{mesh.name}__{digest}.glb"
    if not welded.exists():
        gltf_transform("weld", raw, welded)
    out = work / "simplified" / f"{mesh.name}__{digest}__e{abs_error * 1e6:.1f}um.glb"
    if not out.exists():
        gltf_transform("simplify", welded, out, "--ratio", "0", "--error", f"{rel_error:.8f}")
    return read_single_mesh(out, mesh.name)


# --------------------------------------------------------------------------- outputs


def visual_mesh_geoms(model: mujoco.MjModel) -> list[int]:
    return [
        g
        for g in range(model.ngeom)
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        and model.geom_contype[g] == 0
        and model.geom_conaffinity[g] == 0
        and model.geom_group[g] == 2
    ]


def stand_pose(model: mujoco.MjModel, event_id: str) -> dict:
    """World pose of every visual mesh geom in the G1 stand keyframe pose at the origin."""
    data = mujoco.MjData(model)
    reset_g1_pose(model, data)
    mujoco.mj_forward(model, data)
    geoms = []
    for g in visual_mesh_geoms(model):
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, data.geom_xmat[g])
        quat /= np.linalg.norm(quat)
        mat = int(model.geom_matid[g])
        rgba = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[g]
        body = int(model.geom_bodyid[g])
        geoms.append(
            {
                "geom": g,
                "mesh": mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[g])
                ),
                "body": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body),
                "pos": [round(float(x), 7) for x in data.geom_xpos[g]],
                "quat": [round(float(x), 8) for x in quat],
                "local_pos": [round(float(x), 7) for x in model.geom_pos[g]],
                "local_quat": [round(float(x), 8) for x in model.geom_quat[g]],
                "rgba": [round(float(x), 4) for x in rgba],
            }
        )
    return {
        "event": event_id,
        "frame": "MuJoCo world, Z-up, meters; quat = [w, x, y, z]",
        "qpos": [round(float(x), 7) for x in data.qpos[:50]],
        "geoms": geoms,
    }


def meta_from_glb(path: Path, before: dict[str, int]) -> dict[str, dict[str, int]]:
    """Per mesh: source/final triangle counts and its share of the GLB's compressed bytes.

    gltf-transform packs accessors of many meshes into one bufferView (e.g. all indices), and
    dedup may share an accessor between meshes. A view's compressed bytes are split over its
    accessors by uncompressed size, and an accessor's share evenly over the meshes using it.
    """
    doc, _ = read_glb(path)
    acc_users: dict[int, list[str]] = {}
    tris: dict[str, int] = {}
    for mesh in doc["meshes"]:
        [prim] = mesh["primitives"]
        for acc in {prim["indices"], *prim["attributes"].values()}:
            acc_users.setdefault(acc, []).append(mesh["name"])
        tris[mesh["name"]] = doc["accessors"][prim["indices"]]["count"] // 3
    view_accs: dict[int, list[int]] = {}
    for acc in acc_users:
        view_accs.setdefault(doc["accessors"][acc]["bufferView"], []).append(acc)

    def raw_size(acc_id: int) -> int:
        acc = doc["accessors"][acc_id]
        width = _TYPE_WIDTH[acc["type"]] * np.dtype(_COMPONENT_DTYPE[acc["componentType"]]).itemsize
        return acc["count"] * width

    nbytes = {name: 0.0 for name in tris}
    for view_id, accs in view_accs.items():
        view = doc["bufferViews"][view_id]
        ext = view.get("extensions", {}).get("EXT_meshopt_compression")
        size = ext["byteLength"] if ext else view["byteLength"]
        total = sum(raw_size(a) for a in accs)
        for acc in accs:
            users = acc_users[acc]
            for name in users:
                nbytes[name] += size * raw_size(acc) / total / len(users)
    return {
        name: {"tris_before": before[name], "tris_after": tris[name], "bytes": round(nbytes[name])}
        for name in before
    }


# --------------------------------------------------------------------------- main


def build(event_id: str, out_dir: Path, work: Path, jobs: int) -> dict:
    model = compile_model(event_id)
    names = mesh_names(model)
    before = {}
    raw: list[MeshGeometry] = []
    for i, name in enumerate(names):
        verts, faces = mesh_arrays(model, i)
        before[name] = len(faces)
        mesh = crease_normals(name, verts, faces)
        raw.append(mesh)
        write_glb(work / "raw" / f"{name}.glb", [mesh], nested=False)
    for sub in ("welded", "simplified"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    gltf_transform("--version")  # fetch the pinned CLI once before parallel npx calls

    scale = 1.0
    for _ in range(MAX_BUDGET_ROUNDS):
        budgets = [error_budget(m.name, scale) for m in raw]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            simplified = list(pool.map(partial(simplify_mesh, work), raw, budgets))
        total = sum(m.n_tris for m in simplified)
        print(
            f"budget x{scale:.3f}: {total} tris (body {BODY_ERROR_M * scale * 1e3:.3f} mm, "
            f"hand {HAND_ERROR_M * scale * 1e3:.3f} mm)"
        )
        if total <= MAX_TRIS:
            break
        scale *= BUDGET_GROWTH
    else:
        raise RuntimeError(f"could not reach {MAX_TRIS} triangles")

    intermediate = work / "g1.simplified.glb"
    write_glb(intermediate, simplified, nested=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    glb = out_dir / "g1.glb"
    gltf_transform("meshopt", intermediate, glb, "--level", "medium")
    size = glb.stat().st_size
    if size > MAX_BYTES:
        raise RuntimeError(f"{glb} is {size} bytes > {MAX_BYTES}")

    meta = meta_from_glb(glb, before)
    (out_dir / "g1.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    pose = stand_pose(model, event_id)
    (out_dir / "g1.standpose.json").write_text(json.dumps(pose, indent=1) + "\n")
    summary = {
        "event": event_id,
        "meshes": len(names),
        "tris_before": sum(before.values()),
        "tris_after": sum(m["tris_after"] for m in meta.values()),
        "glb_bytes": size,
        "intermediate_bytes": intermediate.stat().st_size,
        "error_budget_mm": {"body": BODY_ERROR_M * scale * 1e3, "hand": HAND_ERROR_M * scale * 1e3},
    }
    print(json.dumps(summary, indent=1))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--event", default="long_jump", help="event whose compiled model to use")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "web" / "public" / "assets")
    parser.add_argument(
        "--work",
        type=Path,
        default=REPO_ROOT / "build" / "web_assets",
        help="intermediate files (gitignored)",
    )
    parser.add_argument("--jobs", type=int, default=8, help="parallel gltf-transform processes")
    parser.add_argument("--clean", action="store_true", help="drop cached intermediates first")
    args = parser.parse_args(argv)
    if shutil.which("npx") is None:
        parser.error("npx (Node.js) is required for @gltf-transform/cli")
    if args.clean and args.work.exists():
        shutil.rmtree(args.work)
    build(args.event, args.out, args.work, args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
