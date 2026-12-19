"""
Pure-Python glTF 2.0 (.glb) Binary Parser & Pre-Baked Statue Cache Loader.
Supports scene hierarchy transforms, interleaved bufferViews, UV seam-safe vertex
clustering decimation, embedded PBR baseColorTexture extraction, and fast .npz caching
so Athens3D.exe loads real museum-scanned statues offline in < 20ms.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import struct
from typing import Optional

import numpy as np
from PIL import Image

from engine.math3d import model_trs


class DracoUnsupportedError(RuntimeError):
    """Raised when a GLB requires KHR_draco_mesh_compression without fallback geometry."""


_COMP_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

_TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATUES_DIR = os.path.join(BASE_DIR, "assets", "models", "statues")
TREES_DIR = os.path.join(BASE_DIR, "assets", "models", "trees")


def _quat_to_mat4(q: list[float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-8:
        x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), 0.0],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), 0.0],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _node_local_mat4(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = node.get("translation", [0.0, 0.0, 0.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    m_t = np.eye(4, dtype=np.float64)
    m_t[0, 3], m_t[1, 3], m_t[2, 3] = float(t[0]), float(t[1]), float(t[2])
    m_r = _quat_to_mat4(r)
    m_s = np.diag([float(s[0]), float(s[1]), float(s[2]), 1.0])
    return m_t @ m_r @ m_s


def _read_accessor(gltf: dict, bin_blob: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv_idx = acc.get("bufferView")
    count = int(acc["count"])
    comp_type = int(acc["componentType"])
    dtype = _COMP_DTYPES[comp_type]
    n_comp = _TYPE_COUNTS[acc["type"]]
    acc_off = int(acc.get("byteOffset", 0))

    if bv_idx is None:
        return np.zeros((count, n_comp) if n_comp > 1 else (count,), dtype=np.float32)

    bv = gltf["bufferViews"][bv_idx]
    bv_off = int(bv.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0))
    item_bytes = np.dtype(dtype).itemsize * n_comp
    start = bv_off + acc_off

    if stride == 0 or stride == item_bytes:
        raw = np.frombuffer(bin_blob, dtype=dtype, count=count * n_comp, offset=start)
        arr = raw.reshape((count, n_comp)) if n_comp > 1 else raw.copy()
    else:
        mv = memoryview(bin_blob)[start : start + (count - 1) * stride + item_bytes]
        raw_u8 = np.frombuffer(mv, dtype=np.uint8)
        # Re-view interleaved strided slices cleanly
        step_view = np.lib.stride_tricks.as_strided(
            raw_u8,
            shape=(count, item_bytes),
            strides=(stride, 1),
        )
        arr = np.ascontiguousarray(step_view).view(dtype).reshape((count, n_comp) if n_comp > 1 else (count,))

    if acc.get("normalized", False):
        if comp_type == 5121:
            arr = arr.astype(np.float32) / 255.0
        elif comp_type == 5123:
            arr = arr.astype(np.float32) / 65535.0
        elif comp_type == 5120:
            arr = np.maximum(-1.0, arr.astype(np.float32) / 127.0)
        elif comp_type == 5122:
            arr = np.maximum(-1.0, arr.astype(np.float32) / 32767.0)
    return arr


def _extract_image_bytes(gltf: dict, bin_blob: bytes, tex_idx: int) -> Optional[bytes]:
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    if tex_idx < 0 or tex_idx >= len(textures):
        return None
    src_idx = textures[tex_idx].get("source")
    if src_idx is None or src_idx >= len(images):
        return None
    img_info = images[src_idx]
    if "bufferView" in img_info:
        bv = gltf["bufferViews"][img_info["bufferView"]]
        off = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        return bin_blob[off : off + length]
    uri = img_info.get("uri", "")
    if uri.startswith("data:") and ";base64," in uri:
        b64_part = uri.split(";base64,", 1)[1]
        return base64.b64decode(b64_part)
    return None


def _decimate_tri_soup(verts: np.ndarray, max_tris: int) -> np.ndarray:
    """Watertight spatial-voxel clustering: snaps shared corners identically (zero cracks) while preserving corner UVs."""
    n_tris = len(verts) // 3
    if n_tris <= max_tris:
        return verts

    pos = verts[:, 0:3]
    verts_t = verts.reshape(-1, 3, 11)
    grid_res = 240 if max_tris > 1500 else 110
    min_grid = 28 if max_tris > 1500 else 10
    for _ in range(14):
        qpos = np.clip(np.floor((pos - pos.min(axis=0)) * grid_res).astype(np.int64), 0, 8191)
        keys = (qpos[:, 0] << 26) | (qpos[:, 1] << 13) | qpos[:, 2]
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        tri_ids = inv.reshape(-1, 3)
        keep = (tri_ids[:, 0] != tri_ids[:, 1]) & (tri_ids[:, 1] != tri_ids[:, 2]) & (tri_ids[:, 0] != tri_ids[:, 2])
        kept_tris = tri_ids[keep]
        if len(kept_tris) > 0:
            counts = np.bincount(inv, minlength=len(uniq_keys)).astype(np.float32).clip(min=1.0)
            pos_avg = np.column_stack([
                np.bincount(inv, weights=verts[:, 0], minlength=len(uniq_keys)) / counts,
                np.bincount(inv, weights=verts[:, 1], minlength=len(uniq_keys)) / counts,
                np.bincount(inv, weights=verts[:, 2], minlength=len(uniq_keys)) / counts,
            ]).astype(np.float32)
            nrm_avg = np.column_stack([
                np.bincount(inv, weights=verts[:, 3], minlength=len(uniq_keys)),
                np.bincount(inv, weights=verts[:, 4], minlength=len(uniq_keys)),
                np.bincount(inv, weights=verts[:, 5], minlength=len(uniq_keys)),
            ]).astype(np.float32)
            nl = np.linalg.norm(nrm_avg, axis=1, keepdims=True)
            nrm_avg = np.where(nl > 1e-6, nrm_avg / np.maximum(nl, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32))
            if len(kept_tris) <= max_tris or grid_res <= min_grid:
                out_p = pos_avg[kept_tris]
                out_n = nrm_avg[kept_tris]
                out_uv_col = verts_t[keep, :, 6:11]
                out = np.concatenate([out_p, out_n, out_uv_col], axis=2).reshape(-1, 11)
                return np.ascontiguousarray(out, dtype=np.float32)
        grid_res = max(min_grid, int(grid_res * 0.68))
    return verts


def parse_and_bake_glb(glb_path: str, name: str, out_dir: str = STATUES_DIR, max_tris: int = 55000) -> dict:
    """Parse a .glb file, normalize upright scale=1.0, extract primary albedo texture, and save .npz + _albedo.png."""
    with open(glb_path, "rb") as f:
        data = f.read()

    if len(data) < 12:
        raise ValueError(f"Truncated GLB file: {glb_path}")
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"Unsupported GLB header magic={hex(magic)} version={version}")

    offset = 12
    gltf_json = None
    bin_blob = b""
    while offset + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk_data = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            bin_blob = chunk_data

    if gltf_json is None:
        raise ValueError("Missing JSON chunk in GLB")
    if "KHR_draco_mesh_compression" in gltf_json.get("extensionsRequired", []):
        raise DracoUnsupportedError("GLB requires KHR_draco_mesh_compression")

    nodes = gltf_json.get("nodes", [])
    meshes = gltf_json.get("meshes", [])
    materials = gltf_json.get("materials", [])
    scenes = gltf_json.get("scenes", [])
    scene_idx = int(gltf_json.get("scene", 0))

    if scenes and 0 <= scene_idx < len(scenes):
        root_nodes = scenes[scene_idx].get("nodes", [])
    else:
        child_set = {c for n in nodes for c in n.get("children", [])}
        root_nodes = [i for i in range(len(nodes)) if i not in child_set]

    tri_chunks: list[np.ndarray] = []
    tex_usage: dict[int, int] = {}

    def _visit(node_idx: int, parent_m: np.ndarray):
        node = nodes[node_idx]
        world_m = parent_m @ _node_local_mat4(node)
        if "mesh" in node:
            mesh = meshes[node["mesh"]]
            norm_m = np.linalg.inv(world_m[:3, :3]).T
            for prim in mesh.get("primitives", []):
                exts = prim.get("extensions", {})
                if "KHR_draco_mesh_compression" in exts:
                    raise DracoUnsupportedError("Primitive requires KHR_draco_mesh_compression")
                mode = int(prim.get("mode", 4))
                if mode != 4:
                    continue
                attrs = prim.get("attributes", {})
                if "POSITION" not in attrs:
                    continue
                pos_local = _read_accessor(gltf_json, bin_blob, attrs["POSITION"]).astype(np.float64)
                n_v = len(pos_local)
                if n_v == 0:
                    continue
                pos_world = (pos_local @ world_m[:3, :3].T + world_m[:3, 3]).astype(np.float32)

                if "NORMAL" in attrs:
                    nrm_local = _read_accessor(gltf_json, bin_blob, attrs["NORMAL"]).astype(np.float64)
                    nrm_world = nrm_local @ norm_m.T
                    nl = np.linalg.norm(nrm_world, axis=1, keepdims=True)
                    nrm_world = np.where(nl > 1e-8, nrm_world / np.maximum(nl, 1e-8), np.array([0.0, 1.0, 0.0])).astype(np.float32)
                else:
                    nrm_world = None

                if "TEXCOORD_0" in attrs:
                    uv = _read_accessor(gltf_json, bin_blob, attrs["TEXCOORD_0"]).astype(np.float32)
                else:
                    uv = np.zeros((n_v, 2), dtype=np.float32)

                mat_tint = np.array([1.0, 1.0, 1.0], dtype=np.float32)
                mat_idx = prim.get("material")
                if mat_idx is not None and 0 <= mat_idx < len(materials):
                    pbr = materials[mat_idx].get("pbrMetallicRoughness", {})
                    bcf = pbr.get("baseColorFactor")
                    if bcf and len(bcf) >= 3:
                        mat_tint = np.array(bcf[:3], dtype=np.float32)
                    bct = pbr.get("baseColorTexture")
                    if bct and "index" in bct:
                        t_id = int(bct["index"])
                        tex_usage[t_id] = tex_usage.get(t_id, 0) + n_v

                if "COLOR_0" in attrs:
                    vcol = _read_accessor(gltf_json, bin_blob, attrs["COLOR_0"]).astype(np.float32)[:, :3]
                    vcol = vcol * mat_tint
                else:
                    vcol = np.broadcast_to(mat_tint, (n_v, 3)).copy()

                if "indices" in prim:
                    idx = _read_accessor(gltf_json, bin_blob, prim["indices"]).astype(np.int64).reshape(-1)
                else:
                    idx = np.arange(n_v, dtype=np.int64)
                n_tri_verts = (len(idx) // 3) * 3
                if n_tri_verts < 3:
                    continue
                idx = idx[:n_tri_verts]

                p_soup = pos_world[idx]
                if nrm_world is not None:
                    n_soup = nrm_world[idx]
                else:
                    p_t = p_soup.reshape(-1, 3, 3)
                    e1 = p_t[:, 1] - p_t[:, 0]
                    e2 = p_t[:, 2] - p_t[:, 0]
                    fn = np.cross(e1, e2)
                    fnl = np.linalg.norm(fn, axis=1, keepdims=True)
                    fn = np.where(fnl > 1e-8, fn / np.maximum(fnl, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
                    n_soup = np.repeat(fn, 3, axis=0)
                uv_soup = uv[idx]
                col_soup = vcol[idx]

                chunk = np.column_stack([p_soup, n_soup, uv_soup, col_soup]).astype(np.float32)
                tri_chunks.append(chunk)

        for c_idx in node.get("children", []):
            _visit(c_idx, world_m)

    eye4 = np.eye(4, dtype=np.float64)
    for rn in root_nodes:
        _visit(rn, eye4)

    if not tri_chunks:
        raise ValueError(f"No triangle primitives found in {glb_path}")

    verts = np.ascontiguousarray(np.vstack(tri_chunks), dtype=np.float32)
    raw_tris = len(verts) // 3
    vmin = verts[:, 0:3].min(axis=0)
    vmax = verts[:, 0:3].max(axis=0)
    raw_dims = (vmax - vmin).astype(np.float32)
    h_raw = float(max(raw_dims[1], 1e-5))

    # Normalize to min_y=0, horizontal center=(0, 0), height=1.0
    cx = float(vmin[0] + vmax[0]) * 0.5
    cz = float(vmin[2] + vmax[2]) * 0.5
    verts[:, 0] = (verts[:, 0] - cx) / h_raw
    verts[:, 1] = (verts[:, 1] - float(vmin[1])) / h_raw
    verts[:, 2] = (verts[:, 2] - cz) / h_raw

    verts = _decimate_tri_soup(verts, max_tris=max_tris)
    baked_tris = len(verts) // 3

    os.makedirs(out_dir, exist_ok=True)
    albedo_rel = ""
    if tex_usage:
        best_tex_id = max(tex_usage.items(), key=lambda kv: kv[1])[0]
        img_bytes = _extract_image_bytes(gltf_json, bin_blob, best_tex_id)
        if img_bytes:
            im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            if max(im.size) > 1024:
                im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            albedo_fname = f"{name}_albedo.png"
            im.save(os.path.join(out_dir, albedo_fname), format="PNG", optimize=True)
            albedo_rel = albedo_fname

    npz_path = os.path.join(out_dir, f"{name}.npz")
    np.savez_compressed(npz_path, verts=verts, albedo=np.array(albedo_rel), raw_dims=raw_dims)
    return {
        "name": name,
        "raw_tris": raw_tris,
        "baked_tris": baked_tris,
        "raw_dims": [float(v) for v in raw_dims],
        "albedo": albedo_rel or None,
        "npz_kb": os.path.getsize(npz_path) // 1024,
    }


def load_baked_statue(
    name: str,
    target_height: float,
    rx: float = 0.0,
    ry: float = 0.0,
    rz: float = 0.0,
    seat_percentile: float = 0.0,
    sink_m: float = 0.0,
    clip_below: Optional[float] = None,
    max_tris: Optional[int] = None,
    trim_bottom_frac: float = 0.0,
    center_on_base: bool = True,
) -> tuple[np.ndarray, Optional[str]]:
    """Load pre-baked museum statue .npz in <20ms, apply optional orientation fix, plinth trim, base centering & flush seat."""
    npz_path = os.path.join(STATUES_DIR, f"{name}.npz")
    data = np.load(npz_path, allow_pickle=False)
    verts = data["verts"].astype(np.float32).copy()
    if max_tris is not None and (len(verts) // 3) > int(max_tris):
        verts = _decimate_tri_soup(verts, max_tris=int(max_tris))
    albedo_fname = str(data["albedo"].item()) if "albedo" in data else ""
    albedo_path = os.path.join(STATUES_DIR, albedo_fname) if albedo_fname else None
    if albedo_path and not os.path.isfile(albedo_path):
        albedo_path = None

    if rx != 0.0 or ry != 0.0 or rz != 0.0:
        m = model_trs(0.0, 0.0, 0.0, rx=rx, ry=ry, rz=rz)
        verts[:, 0:3] = verts[:, 0:3] @ m[:3, :3].T
        verts[:, 3:6] = verts[:, 3:6] @ m[:3, :3].T
        nl = np.linalg.norm(verts[:, 3:6], axis=1, keepdims=True)
        verts[:, 3:6] /= np.maximum(nl, 1e-6)

    if trim_bottom_frac > 0.0 and len(verts) >= 3:
        vmin_r = verts[:, 0:3].min(axis=0)
        vmax_r = verts[:, 0:3].max(axis=0)
        cut_y = float(vmin_r[1] + (vmax_r[1] - vmin_r[1]) * trim_bottom_frac)
        tris = verts.reshape(-1, 3, 11)
        keep = ~np.all(tris[:, :, 1] < cut_y, axis=1)
        tris = tris[keep]
        if len(tris) > 0:
            tris[:, :, 1] = np.maximum(tris[:, :, 1], cut_y)
            verts = tris.reshape(-1, 11)

    vmin = verts[:, 0:3].min(axis=0)
    vmax = verts[:, 0:3].max(axis=0)
    base_y = float(np.percentile(verts[:, 1], seat_percentile)) if seat_percentile > 0.0 else float(vmin[1])
    h = float(max(vmax[1] - base_y, 1e-5))
    sc = float(target_height) / h
    if center_on_base:
        bot_mask = verts[:, 1] <= (base_y + 0.18 * h)
        ref = verts[bot_mask, 0:3] if np.any(bot_mask) else verts[:, 0:3]
        cx = float(ref[:, 0].min() + ref[:, 0].max()) * 0.5
        cz = float(ref[:, 2].min() + ref[:, 2].max()) * 0.5
    else:
        cx = float(vmin[0] + vmax[0]) * 0.5
        cz = float(vmin[2] + vmax[2]) * 0.5
    verts[:, 0] = (verts[:, 0] - cx) * sc
    verts[:, 1] = (verts[:, 1] - base_y) * sc - float(sink_m)
    verts[:, 2] = (verts[:, 2] - cz) * sc

    if clip_below is not None:
        tris = verts.reshape(-1, 3, 11)
        keep = ~(np.all(tris[:, :, 1] < float(clip_below), axis=1))
        tris = tris[keep]
        tris[:, :, 1] = np.maximum(tris[:, :, 1], float(clip_below))
        verts = tris.reshape(-1, 11)

    return np.ascontiguousarray(verts, dtype=np.float32), albedo_path


def _extract_image_bytes_any(gltf: dict, bin_blob: bytes, base_dir: str, tex_idx: int) -> Optional[bytes]:
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    if tex_idx < 0 or tex_idx >= len(textures):
        return None
    src_idx = textures[tex_idx].get("source")
    if src_idx is None or src_idx >= len(images):
        return None
    img_info = images[src_idx]
    if "bufferView" in img_info:
        bv = gltf["bufferViews"][img_info["bufferView"]]
        off = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        return bin_blob[off : off + length]
    uri = img_info.get("uri", "")
    if uri.startswith("data:") and ";base64," in uri:
        return base64.b64decode(uri.split(";base64,", 1)[1])
    if uri and base_dir:
        import urllib.parse
        rel = urllib.parse.unquote(uri).replace("/", os.sep)
        fp = os.path.join(base_dir, rel)
        if os.path.isfile(fp):
            with open(fp, "rb") as f:
                return f.read()
    return None


def _load_gltf_scene_raw(src_path: str) -> tuple[dict, bytes, str]:
    ext = os.path.splitext(src_path)[1].lower()
    base_dir = os.path.dirname(src_path)
    if ext == ".gltf":
        with open(src_path, "r", encoding="utf-8") as f:
            gltf_json = json.load(f)
        bin_blob = b""
        bufs = gltf_json.get("buffers", [])
        if bufs:
            uri = bufs[0].get("uri", "")
            if uri.startswith("data:") and ";base64," in uri:
                bin_blob = base64.b64decode(uri.split(";base64,", 1)[1])
            elif uri:
                import urllib.parse
                bin_path = os.path.join(base_dir, urllib.parse.unquote(uri).replace("/", os.sep))
                with open(bin_path, "rb") as bf:
                    bin_blob = bf.read()
        return gltf_json, bin_blob, base_dir

    with open(src_path, "rb") as f:
        data = f.read()
    magic, version, _ = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"Unsupported GLB header magic={hex(magic)} version={version}")
    offset = 12
    gltf_json = None
    bin_blob = b""
    while offset + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk_data = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            bin_blob = chunk_data
    if gltf_json is None:
        raise ValueError("Missing JSON chunk in GLB")
    return gltf_json, bin_blob, base_dir


def _dilate_foliage_rgba(im: Image.Image) -> Image.Image:
    """Replace white/anti-aliased RGB outside solid opaque leaves (alpha < 220) with pure interior leaf RGB."""
    arr = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
    rgb = arr[:, :, :3].astype(np.float32)
    alpha = arr[:, :, 3]
    # Only trust deep interior pixels (alpha >= 220) with zero white-matte contamination!
    opaque = alpha >= 220
    if not np.any(opaque):
        opaque = alpha >= 160
    if not np.any(opaque) or np.all(opaque):
        return im
    alpha_boosted = np.where(alpha > 40, np.clip(alpha.astype(np.float32) * 1.25 + 12.0, 0.0, 255.0), alpha).astype(np.uint8)
    valid = opaque
    for _ in range(10):
        h, w = valid.shape
        acc_rgb = np.zeros_like(rgb)
        acc_cnt = np.zeros((h, w, 1), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                y0, y1 = max(0, -dy), h - max(0, dy)
                x0, x1 = max(0, -dx), w - max(0, dx)
                sy0, sy1 = max(0, dy), h - max(0, -dy)
                sx0, sx1 = max(0, dx), w - max(0, -dx)
                m = valid[sy0:sy1, sx0:sx1, None].astype(np.float32)
                acc_rgb[y0:y1, x0:x1] += rgb[sy0:sy1, sx0:sx1] * m
                acc_cnt[y0:y1, x0:x1] += m
        fill = (~valid) & (acc_cnt[:, :, 0] > 0.0)
        if not np.any(fill):
            break
        rgb[fill] = acc_rgb[fill] / acc_cnt[fill]
        valid = valid | fill
    # Fill any distant background pixels with median pure leaf color
    if not np.all(valid):
        med = np.median(rgb[opaque], axis=0)
        rgb[~valid] = med
    arr[:, :, :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    arr[:, :, 3] = alpha_boosted
    return Image.fromarray(arr, mode="RGBA")


def _thin_foliage_tris(verts: np.ndarray, max_tris: int) -> np.ndarray:
    """Spatially stratified foliage-card thinning with subtle leaf expansion to keep crowns airy & full."""
    tris = verts.reshape(-1, 3, 11)
    n_tris = len(tris)
    if n_tris <= max_tris or max_tris <= 0:
        return verts
    # Sort deterministically by quantized 3D voxel + height so evenly taking stride preserves whole crown silhouette
    cent = tris[:, :, 0:3].mean(axis=1)
    span = np.maximum(cent.max(axis=0) - cent.min(axis=0), 1e-4)
    q = np.clip(np.floor(((cent - cent.min(axis=0)) / span) * 18.0).astype(np.int64), 0, 17)
    order = np.lexsort((cent[:, 0] + cent[:, 2] * 1.37, q[:, 2], q[:, 0], q[:, 1]))
    pick_idx = order[np.linspace(0, n_tris - 1, max_tris, dtype=np.int64)]
    kept = tris[pick_idx].copy()
    expand = min(1.36, 1.0 + 0.14 * max(0.0, math.sqrt(n_tris / float(max_tris)) - 1.0))
    if expand > 1.01:
        kc = kept[:, :, 0:3].mean(axis=1, keepdims=True)
        kept[:, :, 0:3] = kc + (kept[:, :, 0:3] - kc) * expand
    return np.ascontiguousarray(kept.reshape(-1, 11), dtype=np.float32)


def parse_and_bake_tree(
    src_path: str,
    name: str,
    out_dir: str = TREES_DIR,
    near_tris: int = 1200,
    far_tris: int = 300,
    rx: float = 0.0,
    crop_bottom_frac: float = 0.0,
) -> dict:
    """
    Parse a multi-material .gltf or .glb real 3D tree, preserve RGBA foliage cutout alpha,
    bake both Near & Far LODs without destroying leaf cards, and save assets/models/trees/{name}.npz.
    """
    gltf_json, bin_blob, base_dir = _load_gltf_scene_raw(src_path)
    if "KHR_draco_mesh_compression" in gltf_json.get("extensionsRequired", []):
        raise DracoUnsupportedError("glTF/GLB requires KHR_draco_mesh_compression")

    nodes = gltf_json.get("nodes", [])
    meshes = gltf_json.get("meshes", [])
    materials = gltf_json.get("materials", [])
    scenes = gltf_json.get("scenes", [])
    scene_idx = int(gltf_json.get("scene", 0))
    if scenes and 0 <= scene_idx < len(scenes):
        root_nodes = scenes[scene_idx].get("nodes", [])
    else:
        child_set = {c for n in nodes for c in n.get("children", [])}
        root_nodes = [i for i in range(len(nodes)) if i not in child_set]

    mat_chunks: dict[int, list[np.ndarray]] = {}

    def _visit(node_idx: int, parent_m: np.ndarray):
        node = nodes[node_idx]
        world_m = parent_m @ _node_local_mat4(node)
        if "mesh" in node:
            mesh = meshes[node["mesh"]]
            norm_m = np.linalg.inv(world_m[:3, :3]).T
            for prim in mesh.get("primitives", []):
                if "KHR_draco_mesh_compression" in prim.get("extensions", {}):
                    raise DracoUnsupportedError("Primitive requires KHR_draco_mesh_compression")
                if int(prim.get("mode", 4)) != 4:
                    continue
                attrs = prim.get("attributes", {})
                if "POSITION" not in attrs:
                    continue
                pos_local = _read_accessor(gltf_json, bin_blob, attrs["POSITION"]).astype(np.float64)
                n_v = len(pos_local)
                if n_v == 0:
                    continue
                pos_world = (pos_local @ world_m[:3, :3].T + world_m[:3, 3]).astype(np.float32)

                if "NORMAL" in attrs:
                    nrm_local = _read_accessor(gltf_json, bin_blob, attrs["NORMAL"]).astype(np.float64)
                    nrm_world = nrm_local @ norm_m.T
                    nl = np.linalg.norm(nrm_world, axis=1, keepdims=True)
                    nrm_world = np.where(nl > 1e-8, nrm_world / np.maximum(nl, 1e-8), np.array([0.0, 1.0, 0.0])).astype(np.float32)
                else:
                    nrm_world = None

                uv = _read_accessor(gltf_json, bin_blob, attrs["TEXCOORD_0"]).astype(np.float32)[:, :2] if "TEXCOORD_0" in attrs else np.zeros((n_v, 2), dtype=np.float32)
                mat_idx = int(prim.get("material", -1))
                mat_tint = np.array([1.0, 1.0, 1.0], dtype=np.float32)
                if 0 <= mat_idx < len(materials):
                    bcf = materials[mat_idx].get("pbrMetallicRoughness", {}).get("baseColorFactor")
                    if bcf and len(bcf) >= 3:
                        mat_tint = np.array(bcf[:3], dtype=np.float32)
                if "COLOR_0" in attrs:
                    vcol = _read_accessor(gltf_json, bin_blob, attrs["COLOR_0"]).astype(np.float32)[:, :3] * mat_tint
                else:
                    vcol = np.broadcast_to(mat_tint, (n_v, 3)).copy()

                idx = _read_accessor(gltf_json, bin_blob, prim["indices"]).astype(np.int64).reshape(-1) if "indices" in prim else np.arange(n_v, dtype=np.int64)
                n_tri_verts = (len(idx) // 3) * 3
                if n_tri_verts < 3:
                    continue
                idx = idx[:n_tri_verts]
                p_soup = pos_world[idx]
                if nrm_world is not None:
                    n_soup = nrm_world[idx]
                else:
                    p_t = p_soup.reshape(-1, 3, 3)
                    fn = np.cross(p_t[:, 1] - p_t[:, 0], p_t[:, 2] - p_t[:, 0])
                    fnl = np.linalg.norm(fn, axis=1, keepdims=True)
                    fn = np.where(fnl > 1e-8, fn / np.maximum(fnl, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
                    n_soup = np.repeat(fn, 3, axis=0)
                chunk = np.column_stack([p_soup, n_soup, uv[idx], vcol[idx]]).astype(np.float32)
                mat_chunks.setdefault(mat_idx, []).append(chunk)
        for c_idx in node.get("children", []):
            _visit(c_idx, world_m)

    eye4 = np.eye(4, dtype=np.float64)
    for rn in root_nodes:
        _visit(rn, eye4)
    if not mat_chunks:
        raise ValueError(f"No triangle meshes found in {src_path}")

    merged = {m_id: np.ascontiguousarray(np.vstack(ch), dtype=np.float32) for m_id, ch in mat_chunks.items()}
    if rx != 0.0:
        rm = model_trs(0.0, 0.0, 0.0, rx=rx)
        for m_id, v in merged.items():
            v[:, 0:3] = v[:, 0:3] @ rm[:3, :3].T
            v[:, 3:6] = v[:, 3:6] @ rm[:3, :3].T

    all_pts = np.vstack([v[:, 0:3] for v in merged.values()])
    vmin, vmax = all_pts.min(axis=0), all_pts.max(axis=0)
    if crop_bottom_frac > 0.0:
        cut_y = float(vmin[1] + (vmax[1] - vmin[1]) * crop_bottom_frac)
        cropped = {}
        for m_id, v in merged.items():
            tris = v.reshape(-1, 3, 11)
            keep = ~np.all(tris[:, :, 1] < cut_y, axis=1)
            tris = tris[keep]
            if len(tris) > 0:
                tris[:, :, 1] = np.maximum(tris[:, :, 1], cut_y)
                cropped[m_id] = np.ascontiguousarray(tris.reshape(-1, 11), dtype=np.float32)
        if cropped:
            merged = cropped
            all_pts = np.vstack([v[:, 0:3] for v in merged.values()])
            vmin, vmax = all_pts.min(axis=0), all_pts.max(axis=0)
    raw_dims = (vmax - vmin).astype(np.float32)
    h_raw = float(max(raw_dims[1], 1e-5))
    # Center around the base trunk footprint (bottom 15% of tree height) so angled branches don't shift trunk off-center!
    bot_mask = all_pts[:, 1] <= (float(vmin[1]) + 0.16 * h_raw)
    base_pts = all_pts[bot_mask] if np.any(bot_mask) else all_pts
    cx = float(base_pts[:, 0].min() + base_pts[:, 0].max()) * 0.5
    cz = float(base_pts[:, 2].min() + base_pts[:, 2].max()) * 0.5
    for v in merged.values():
        v[:, 0] = (v[:, 0] - cx) / h_raw
        v[:, 1] = (v[:, 1] - float(vmin[1])) / h_raw
        v[:, 2] = (v[:, 2] - cz) / h_raw

    os.makedirs(out_dir, exist_ok=True)
    total_raw_tris = sum(len(v) // 3 for v in merged.values())
    sub_infos = []
    # Classify materials and allocate Near/Far triangle budgets proportionally (minimum 25% bark, 75% foliage if mixed)
    mat_roles = {}
    extracted_tex = {}
    for m_id in merged:
        mat = materials[m_id] if (0 <= m_id < len(materials)) else {}
        mname = mat.get("name", "").lower()
        pbr = mat.get("pbrMetallicRoughness", {})
        amode = mat.get("alphaMode", "OPAQUE")
        acut = float(mat.get("alphaCutoff", 0.42))
        bct = pbr.get("baseColorTexture", {})
        has_alpha_tex = False
        alb_fname = ""
        if "index" in bct:
            ib = _extract_image_bytes_any(gltf_json, bin_blob, base_dir, int(bct["index"]))
            if ib:
                im = Image.open(io.BytesIO(ib)).convert("RGBA")
                a_np = np.asarray(im.getchannel("A"), dtype=np.uint8)
                if float(np.mean(a_np < 210)) >= 0.02:
                    has_alpha_tex = True
                if max(im.size) > 512:
                    im.thumbnail((512, 512), Image.Resampling.LANCZOS)
                if has_alpha_tex:
                    im = _dilate_foliage_rgba(im)
                alb_fname = f"{name}_m{m_id}_albedo.png"
                im.save(os.path.join(out_dir, alb_fname), format="PNG", optimize=True)
        norm_fname = ""
        nrm_info = mat.get("normalTexture", {})
        if "index" in nrm_info:
            nb = _extract_image_bytes_any(gltf_json, bin_blob, base_dir, int(nrm_info["index"]))
            if nb:
                nim = Image.open(io.BytesIO(nb)).convert("RGB")
                if max(nim.size) > 256:
                    nim.thumbnail((256, 256), Image.Resampling.LANCZOS)
                norm_fname = f"{name}_m{m_id}_normal.png"
                nim.save(os.path.join(out_dir, norm_fname), format="PNG", optimize=True)
        arm_fname = ""
        mrt = pbr.get("metallicRoughnessTexture", {})
        if "index" in mrt:
            ab = _extract_image_bytes_any(gltf_json, bin_blob, base_dir, int(mrt["index"]))
            if ab:
                aim = Image.open(io.BytesIO(ab)).convert("RGB")
                if max(aim.size) > 256:
                    aim.thumbnail((256, 256), Image.Resampling.LANCZOS)
                arm_fname = f"{name}_m{m_id}_arm.png"
                aim.save(os.path.join(out_dir, arm_fname), format="PNG", optimize=True)

        is_fol = (
            has_alpha_tex
            or amode in ("MASK", "BLEND")
            or any(k in mname for k in ("leaf", "leaves", "needle", "foliage", "frond", "crown", "twig", "shrub", "pine"))
        )
        eff_cut = max(0.24, min(0.32, acut * 0.72)) if has_alpha_tex else 0.0
        mat_roles[m_id] = (is_fol, eff_cut, alb_fname, norm_fname, arm_fname, mname)

    fol_tris_raw = sum(len(merged[m]) // 3 for m in merged if mat_roles[m][0])
    bark_tris_raw = max(1, total_raw_tris - fol_tris_raw)

    save_dict: dict[str, np.ndarray] = {}
    has_foliage_alpha = any(mat_roles[m][1] > 0.0 for m in merged)
    sub_idx = 0
    for m_id, verts in merged.items():
        is_fol, eff_cut, alb_f, norm_f, arm_f, mname = mat_roles[m_id]
        r_tris = len(verts) // 3
        if fol_tris_raw > 0 and bark_tris_raw > 0:
            fol_frac = 0.72
            share = (r_tris / fol_tris_raw) * fol_frac if is_fol else (r_tris / max(1, bark_tris_raw)) * (1.0 - fol_frac)
        else:
            share = r_tris / max(1, total_raw_tris)
        n_near = max(60 if is_fol else 40, int(near_tris * share))
        n_far = max(36 if is_fol else 18, int(far_tris * share))
        if is_fol:
            v_near = _thin_foliage_tris(verts, n_near)
            v_far = _thin_foliage_tris(verts, n_far)
        else:
            v_near = _decimate_tri_soup(verts, n_near)
            v_far = _decimate_tri_soup(verts, n_far)
        save_dict[f"near_{sub_idx}"] = v_near
        save_dict[f"far_{sub_idx}"] = v_far
        sub_infos.append({
            "mat_key": f"tree_{name}_m{m_id}",
            "is_foliage": bool(is_fol),
            "alpha_cutoff": float(eff_cut),
            "albedo_fname": alb_f,
            "normal_fname": norm_f,
            "arm_fname": arm_f,
            "near_tris": int(len(v_near) // 3),
            "far_tris": int(len(v_far) // 3),
        })
        sub_idx += 1

    save_dict["meta_json"] = np.array(json.dumps({
        "subs": sub_infos,
        "raw_dims": [float(x) for x in raw_dims],
        "has_alpha": bool(has_foliage_alpha),
    }))
    npz_path = os.path.join(out_dir, f"{name}.npz")
    np.savez_compressed(npz_path, **save_dict)
    return {
        "name": name,
        "raw_tris": total_raw_tris,
        "near_tris": sum(s["near_tris"] for s in sub_infos),
        "far_tris": sum(s["far_tris"] for s in sub_infos),
        "raw_dims": [float(x) for x in raw_dims],
        "has_alpha": has_foliage_alpha,
        "subs": sub_infos,
        "npz_kb": os.path.getsize(npz_path) // 1024,
    }


def load_baked_tree(
    name: str,
    target_height: float,
    lod: str = "near",
    sink_m: float = 0.45,
    scale_xz: float = 1.0,
) -> list[dict]:
    """Load baked multi-material real 3D tree .npz and scale to target_height with trunk base rooted by sink_m."""
    npz_path = os.path.join(TREES_DIR, f"{name}.npz")
    data = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"].item()))
    prefix = "far_" if lod == "far" else "near_"
    out = []
    for idx, sub in enumerate(meta["subs"]):
        verts = data[f"{prefix}{idx}"].astype(np.float32).copy()
        if sub["is_foliage"] and len(verts) >= 3:
            # Expand leaf/needle cards slightly so mipmapped foliage remains thick & verdant at every distance
            f_expand = 1.48 if lod == "far" else 1.18
            tris_f = verts.reshape(-1, 3, 11)
            kc = tris_f[:, :, 0:3].mean(axis=1, keepdims=True)
            tris_f[:, :, 0:3] = kc + (tris_f[:, :, 0:3] - kc) * f_expand
            verts = tris_f.reshape(-1, 11)
        verts[:, 0] *= float(target_height) * float(scale_xz)
        verts[:, 1] = verts[:, 1] * float(target_height) - float(sink_m)
        verts[:, 2] *= float(target_height) * float(scale_xz)
        if abs(scale_xz - 1.0) > 1e-3:
            verts[:, 3] /= float(scale_xz)
            verts[:, 5] /= float(scale_xz)
            nl = np.linalg.norm(verts[:, 3:6], axis=1, keepdims=True)
            verts[:, 3:6] /= np.maximum(nl, 1e-6)
        def _p(fn: str) -> Optional[str]:
            if not fn:
                return None
            fp = os.path.join(TREES_DIR, fn)
            return fp if os.path.isfile(fp) else None
        out.append({
            "mat_key": sub["mat_key"],
            "is_foliage": bool(sub["is_foliage"]),
            "alpha_cutoff": float(sub["alpha_cutoff"]),
            "albedo_path": _p(sub.get("albedo_fname", "")),
            "normal_path": _p(sub.get("normal_fname", "")),
            "arm_path": _p(sub.get("arm_fname", "")),
            "verts": np.ascontiguousarray(verts, dtype=np.float32),
        })
    return out
