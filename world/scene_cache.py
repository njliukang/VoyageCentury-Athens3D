"""
Binary Scene Cache for Classical Athens 3D World.
On first run, records all procedural terrain, 95 buildings, 64+ road segments, museum statues,
forest LODs, fleet animation specs, ocean mesh, wave splashes, and bronze fire emitters into
assets/cache/world_v1.pkl + world_v1.bin (~60 MB raw arrays).
On subsequent runs, replays pre-built numpy buffers straight into OpenGL VBOs in <200ms (~12x faster).
Automatically invalidates whenever world/city_athens.py, world/geometry.py, world/glb_loader.py, or world/scene_cache.py changes.
"""
from __future__ import annotations

import math
import os
import pickle
import numpy as np

from engine.math3d import model_trs


def make_dynamic_fleet_fn(kind: str, rows: list[tuple]):
    """Construct cache-serializable dynamic ship/boat bobbing & rolling function."""
    r_tuple = tuple(tuple(float(v) for v in row) for row in rows)
    if kind == "ship":
        def _fn(t: float) -> np.ndarray:
            return np.array([
                model_trs(
                    x0, y0 + math.sin(t * 1.15 + ph0) * 0.16, z0,
                    ry=ry0, sx=sc0, sy=sc0, sz=sc0,
                    rx=math.cos(t * 0.8 + ph0) * 0.014,
                    rz=math.sin(t * 0.95 + ph0) * 0.025,
                )
                for x0, y0, z0, ry0, sc0, ph0 in r_tuple
            ], dtype=np.float32)
    else:
        def _fn(t: float) -> np.ndarray:
            return np.array([
                model_trs(
                    x0, y0 + math.sin(t * 1.45 + ph0) * amp_y, z0,
                    ry=ry0, sx=sc0, sy=sc0, sz=sc0,
                    rx=math.cos(t * 1.05 + ph0) * (roll_amp * 0.55),
                    rz=math.sin(t * 1.25 + ph0) * roll_amp,
                )
                for x0, y0, z0, ry0, sc0, ph0, amp_y, roll_amp in r_tuple
            ], dtype=np.float32)
    _fn.cache_spec = (kind, r_tuple)
    return _fn


def _source_fingerprint(base_dir: str) -> tuple:
    files = [
        os.path.join(base_dir, "world", "city_athens.py"),
        os.path.join(base_dir, "world", "geometry.py"),
        os.path.join(base_dir, "world", "glb_loader.py"),
        os.path.join(base_dir, "world", "scene_cache.py"),
    ]
    trees_dir = os.path.join(base_dir, "assets", "models", "trees")
    if os.path.isdir(trees_dir):
        for fn in sorted(os.listdir(trees_dir)):
            if fn.endswith(".npz"):
                files.append(os.path.join(trees_dir, fn))
    fp = []
    for p in files:
        st = os.stat(p)
        fp.append((os.path.basename(p), int(st.st_mtime_ns), int(st.st_size)))
    return tuple(fp)


class _RecordingRenderer:
    """Forwards all world upload calls to real AthensGLRenderer while recording numpy arrays to pack into cache."""
    def __init__(self, real_renderer):
        self._real = real_renderer
        self.point_lights = real_renderer.point_lights
        self.statue_mats: list[tuple] = []
        self.tree_mats: list[tuple] = []
        self.blobs: list[np.ndarray] = []
        self.static_cmds: list[tuple] = []
        self.inst_cmds: list[tuple] = []
        self.dyn_fn_map: dict[int, int] = {}
        self.dyn_specs: list[tuple] = []
        self.water_blob_idx: int | None = None
        self.fountain_blob_idx: int | None = None
        self.splash_blob_idx: int | None = None
        self.fire_blob_idx: int | None = None

    def _rec_arr(self, arr: np.ndarray) -> int:
        c = np.ascontiguousarray(arr, dtype=np.float32)
        idx = len(self.blobs)
        self.blobs.append(c)
        return idx

    def register_statue_material(self, mat_key: str, albedo_path: str | None, fallback_mat: str = "marble",
                                 tint=(1.0, 1.0, 1.0), roughness: float = 0.48, metallic: float = 0.04):
        self._real.register_statue_material(mat_key, albedo_path, fallback_mat, tint, roughness, metallic)
        self.statue_mats.append((mat_key, albedo_path, fallback_mat, tuple(tint), float(roughness), float(metallic)))

    def register_tree_material(self, mat_key: str, albedo_path: str | None, normal_path: str | None = None,
                               arm_path: str | None = None, fallback_mat: str = "bark", tint=(1.0, 1.0, 1.0),
                               roughness_mul: float = 1.08, metallic: float = 0.02, alpha_cutoff: float = 0.0,
                               cull: bool = False, repeat: bool = True):
        self._real.register_tree_material(
            mat_key, albedo_path, normal_path=normal_path, arm_path=arm_path,
            fallback_mat=fallback_mat, tint=tint, roughness_mul=roughness_mul,
            metallic=metallic, alpha_cutoff=alpha_cutoff, cull=cull, repeat=repeat,
        )
        self.tree_mats.append((
            mat_key, albedo_path, normal_path, arm_path, fallback_mat,
            tuple(tint), float(roughness_mul), float(metallic), float(alpha_cutoff), bool(cull), bool(repeat),
        ))

    def add_static_mesh(self, verts: np.ndarray, mat_key: str, model: np.ndarray = None,
                        cast_shadow: bool = True, dynamic_fn=None):
        self._real.add_static_mesh(verts, mat_key, model=model, cast_shadow=cast_shadow, dynamic_fn=dynamic_fn)
        if len(verts) == 0 or dynamic_fn is not None:
            return
        v_idx = self._rec_arr(verts)
        m_idx = self._rec_arr(model) if model is not None else None
        self.static_cmds.append((v_idx, mat_key, m_idx, bool(cast_shadow)))

    def add_instanced_mesh(self, verts: np.ndarray, models: np.ndarray, tints: np.ndarray,
                           mat_key: str, cast_shadow: bool = True, dynamic_fn=None):
        self._real.add_instanced_mesh(verts, models, tints, mat_key, cast_shadow=cast_shadow, dynamic_fn=dynamic_fn)
        if len(verts) == 0 or len(models) == 0:
            return
        v_idx = self._rec_arr(verts)
        m_idx = self._rec_arr(models)
        t_idx = self._rec_arr(tints)
        dyn_id = None
        if dynamic_fn is not None and hasattr(dynamic_fn, "cache_spec"):
            fid = id(dynamic_fn)
            if fid not in self.dyn_fn_map:
                self.dyn_fn_map[fid] = len(self.dyn_specs)
                self.dyn_specs.append(dynamic_fn.cache_spec)
            dyn_id = self.dyn_fn_map[fid]
        self.inst_cmds.append((v_idx, m_idx, t_idx, mat_key, bool(cast_shadow), dyn_id))

    def sort_batches(self):
        self._real.sort_batches()

    def set_water_mesh(self, verts_pos: np.ndarray, model: np.ndarray = None):
        self._real.set_water_mesh(verts_pos, model=model)
        if verts_pos is not None and len(verts_pos) > 0:
            self.water_blob_idx = self._rec_arr(verts_pos)

    def set_fountain_mesh(self, verts: np.ndarray):
        self._real.set_fountain_mesh(verts)
        if verts is not None and len(verts) > 0:
            self.fountain_blob_idx = self._rec_arr(verts)

    def set_wave_splashes(self, splashes: np.ndarray):
        self._real.set_wave_splashes(splashes)
        if splashes is not None and len(splashes) > 0:
            self.splash_blob_idx = self._rec_arr(splashes)

    def set_fire_emitters(self, emitters: np.ndarray):
        self._real.set_fire_emitters(emitters)
        if emitters is not None and len(emitters) > 0:
            self.fire_blob_idx = self._rec_arr(emitters)


def build_or_load_athens_world(renderer, build_fn) -> bool:
    """Load pre-built world binary cache if valid, else build via build_fn and write cache. Returns True on cache hit."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = os.path.join(base_dir, "assets", "cache")
    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, "world_v1.pkl")
    bin_path = os.path.join(cache_dir, "world_v1.bin")
    fp = _source_fingerprint(base_dir)

    if os.path.isfile(meta_path) and os.path.isfile(bin_path):
        try:
            with open(meta_path, "rb") as mf:
                meta = pickle.load(mf)
            if meta.get("fp") == fp and meta.get("ver") == 3:
                with open(bin_path, "rb") as bf:
                    raw_bytes = bf.read()
                mv = memoryview(raw_bytes)
                blob_specs = meta["blob_specs"]
                arrays = [
                    np.frombuffer(mv, dtype=np.float32, count=cnt, offset=off).reshape(shp)
                    for off, cnt, shp in blob_specs
                ]
                for sm in meta["statue_mats"]:
                    renderer.register_statue_material(*sm)
                for tm in meta.get("tree_mats", []):
                    renderer.register_tree_material(*tm)
                for pl in meta["point_lights"]:
                    renderer.point_lights.append(pl)
                dyn_fns = [make_dynamic_fleet_fn(kind, rows) for kind, rows in meta["dyn_specs"]]
                for v_idx, mat_key, m_idx, cast_sh in meta["static_cmds"]:
                    m = arrays[m_idx] if m_idx is not None else None
                    renderer.add_static_mesh(arrays[v_idx], mat_key, model=m, cast_shadow=cast_sh)
                for v_idx, m_idx, t_idx, mat_key, cast_sh, dyn_id in meta["inst_cmds"]:
                    dfn = dyn_fns[dyn_id] if dyn_id is not None else None
                    renderer.add_instanced_mesh(arrays[v_idx], arrays[m_idx], arrays[t_idx], mat_key, cast_shadow=cast_sh, dynamic_fn=dfn)
                renderer.sort_batches()
                if meta["water_blob_idx"] is not None:
                    renderer.set_water_mesh(arrays[meta["water_blob_idx"]])
                if meta.get("fountain_blob_idx") is not None:
                    renderer.set_fountain_mesh(arrays[meta["fountain_blob_idx"]])
                if meta["splash_blob_idx"] is not None:
                    renderer.set_wave_splashes(arrays[meta["splash_blob_idx"]])
                if meta["fire_blob_idx"] is not None:
                    renderer.set_fire_emitters(arrays[meta["fire_blob_idx"]])
                return True
        except Exception:
            pass

    rec = _RecordingRenderer(renderer)
    build_fn(rec)

    blob_specs = []
    offset = 0
    tmp_bin = bin_path + ".tmp"
    with open(tmp_bin, "wb") as bf:
        for arr in rec.blobs:
            b = arr.tobytes()
            bf.write(b)
            blob_specs.append((offset, int(arr.size), tuple(int(s) for s in arr.shape)))
            offset += len(b)
    os.replace(tmp_bin, bin_path)

    meta = {
        "ver": 3,
        "fp": fp,
        "statue_mats": rec.statue_mats,
        "tree_mats": rec.tree_mats,
        "point_lights": list(renderer.point_lights),
        "dyn_specs": rec.dyn_specs,
        "static_cmds": rec.static_cmds,
        "inst_cmds": rec.inst_cmds,
        "water_blob_idx": rec.water_blob_idx,
        "fountain_blob_idx": rec.fountain_blob_idx,
        "splash_blob_idx": rec.splash_blob_idx,
        "fire_blob_idx": rec.fire_blob_idx,
        "blob_specs": blob_specs,
    }
    tmp_meta = meta_path + ".tmp"
    with open(tmp_meta, "wb") as mf:
        pickle.dump(meta, mf, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_meta, meta_path)
    return False
