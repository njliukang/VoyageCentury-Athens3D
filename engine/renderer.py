import math
import os
import struct
import hashlib
import numpy as np
import moderngl
from PIL import Image

from .math3d import look_at, ortho
from .ocean_fft import get_ocean_fft_rgba
from .shaders import (
    COPY_DEPTH_FRAG,
    FIRE_FRAG,
    FIRE_VERT,
    FOUNTAIN_FRAG,
    FOUNTAIN_VERT,
    FULLSCREEN_VERT,
    PBR_FRAG,
    PBR_INST_VERT,
    PBR_VERT,
    POST_BLUR_FRAG,
    POST_BRIGHT_FRAG,
    POST_FINAL_FRAG,
    POST_GODRAYS_FRAG,
    POST_SSAO_FRAG,
    SHADOW_FRAG,
    SHADOW_INST_VERT,
    SHADOW_VERT,
    SKY_FRAG,
    SKY_VERT,
    SPLASH_FRAG,
    SPLASH_VERT,
    WATER_FRAG,
    WATER_VERT,
)

# Precomputed sRGB -> Linear LUT for fast 1-time texture upload
_SRGB_LUT = np.array([((i / 255.0) ** 2.2) * 255.0 for i in range(256)], dtype=np.float32).clip(0, 255).astype(np.uint8)

TIME_PRESETS = [
    {
        "name": "黄金日落 (Golden Hour)",
        "elev": 17.5,
        "azim": 225.0,
        "sun_col": (3.2, 2.15, 1.30),
        "sky_col": (0.28, 0.44, 0.74),
        "ground_col": (0.20, 0.16, 0.12),
        "zenith_col": (0.07, 0.18, 0.42),
        "hor_col": (0.40, 0.52, 0.68),
        "sun_hor_col": (1.08, 0.62, 0.32),
        "fog_col": (0.36, 0.44, 0.58),
        "sun_fog_col": (0.94, 0.58, 0.30),
        "fog_density": 0.00052,
        "height_fog": 0.052,
        "exposure": 0.78,
    },
    {
        "name": "爱琴晴昼 (Aegean Noon)",
        "elev": 46.0,
        "azim": 205.0,
        "sun_col": (3.1, 2.85, 2.45),
        "sky_col": (0.34, 0.58, 0.88),
        "ground_col": (0.24, 0.21, 0.16),
        "zenith_col": (0.07, 0.24, 0.58),
        "hor_col": (0.48, 0.66, 0.86),
        "sun_hor_col": (0.92, 0.84, 0.70),
        "fog_col": (0.46, 0.62, 0.78),
        "sun_fog_col": (0.88, 0.80, 0.66),
        "fog_density": 0.00046,
        "height_fog": 0.060,
        "exposure": 0.74,
    },
    {
        "name": "希腊拂晓 (Misty Dawn)",
        "elev": 10.5,
        "azim": 118.0,
        "sun_col": (2.8, 1.75, 1.25),
        "sky_col": (0.24, 0.34, 0.60),
        "ground_col": (0.16, 0.14, 0.12),
        "zenith_col": (0.06, 0.12, 0.30),
        "hor_col": (0.38, 0.44, 0.58),
        "sun_hor_col": (1.05, 0.55, 0.40),
        "fog_col": (0.38, 0.42, 0.54),
        "sun_fog_col": (0.92, 0.54, 0.38),
        "fog_density": 0.00068,
        "height_fog": 0.048,
        "exposure": 0.84,
    },
    {
        "name": "神庙暮蓝 (Twilight Torch)",
        "elev": 4.2,
        "azim": 248.0,
        "sun_col": (1.65, 0.86, 0.56),
        "sky_col": (0.15, 0.22, 0.44),
        "ground_col": (0.11, 0.10, 0.11),
        "zenith_col": (0.03, 0.06, 0.18),
        "hor_col": (0.20, 0.25, 0.42),
        "sun_hor_col": (0.82, 0.38, 0.24),
        "fog_col": (0.18, 0.22, 0.36),
        "sun_fog_col": (0.74, 0.38, 0.24),
        "fog_density": 0.00062,
        "height_fog": 0.048,
        "exposure": 0.96,
    },
]


class MaterialBundle:
    def __init__(
        self,
        albedo,
        normal,
        arm,
        tint=(1.0, 1.0, 1.0),
        metallic=0.04,
        roughness_mul=1.0,
        normal_strength=1.0,
        alpha_cutoff=0.0,
        emissive=(0.0, 0.0, 0.0),
        cull=True,
    ):
        self.albedo = albedo
        self.normal = normal
        self.arm = arm
        self.tint = tint
        self.metallic = metallic
        self.roughness_mul = roughness_mul
        self.normal_strength = normal_strength
        self.alpha_cutoff = alpha_cutoff
        self.emissive = emissive
        self.cull = cull


class StaticBatch:
    def __init__(self, vao, mat: MaterialBundle, model: np.ndarray = None, cast_shadow: bool = True, dynamic_fn=None, bsphere=None):
        self.vao = vao
        self.mat = mat
        self.model = model if model is not None else np.eye(4, dtype=np.float32)
        self.model_bytes = np.ascontiguousarray(self.model.T, dtype=np.float32).tobytes()
        self.cast_shadow = cast_shadow
        self.dynamic_fn = dynamic_fn
        self.bsphere = bsphere  # (cx, cy, cz, radius)


class InstancedBatch:
    def __init__(
        self,
        vao,
        vao_shadow,
        mat: MaterialBundle,
        count: int,
        cast_shadow: bool = True,
        inst_vbo=None,
        inst_data: np.ndarray = None,
        dynamic_fn=None,
        bsphere=None,
    ):
        self.vao = vao
        self.vao_shadow = vao_shadow
        self.mat = mat
        self.count = count
        self.cast_shadow = cast_shadow
        self.inst_vbo = inst_vbo
        self.inst_data = inst_data
        self.dynamic_fn = dynamic_fn
        self.bsphere = bsphere  # (cx, cy, cz, radius)


def _extract_frustum_planes(vp: np.ndarray) -> tuple[tuple[float, float, float, float], ...]:
    """Gribb-Hartmann normalized 6 frustum planes for row-major clip matrix M = P * V."""
    r0, r1, r2, r3 = vp[0], vp[1], vp[2], vp[3]
    raw = (r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 + r2, r3 - r2)
    planes = []
    for p in raw:
        n = math.sqrt(float(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])) + 1e-8
        planes.append((float(p[0]) / n, float(p[1]) / n, float(p[2]) / n, float(p[3]) / n))
    return tuple(planes)


def _sphere_visible(planes, bsphere) -> bool:
    if bsphere is None:
        return True
    cx, cy, cz, rad = bsphere
    for a, b, c, d in planes:
        if a * cx + b * cy + c * cz + d < -rad:
            return False
    return True


class AthensGLRenderer:
    def __init__(self, ctx: moderngl.Context, tex_dir: str, width: int, height: int):
        self.ctx = ctx
        self.tex_dir = tex_dir
        self.cache_dir = os.path.join(os.path.dirname(os.path.abspath(tex_dir)), "cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.width = max(2, width)
        self.height = max(2, height)
        self.shadow_size = 2048

        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.cull_face = "back"

        # Compile shader programs
        self.prog_shadow = ctx.program(vertex_shader=SHADOW_VERT, fragment_shader=SHADOW_FRAG)
        self.prog_shadow_inst = ctx.program(vertex_shader=SHADOW_INST_VERT, fragment_shader=SHADOW_FRAG)
        self.prog_pbr = ctx.program(vertex_shader=PBR_VERT, fragment_shader=PBR_FRAG)
        self.prog_pbr_inst = ctx.program(vertex_shader=PBR_INST_VERT, fragment_shader=PBR_FRAG)
        self.prog_water = ctx.program(vertex_shader=WATER_VERT, fragment_shader=WATER_FRAG)
        self.prog_fountain = ctx.program(vertex_shader=FOUNTAIN_VERT, fragment_shader=FOUNTAIN_FRAG)
        self.prog_splash = ctx.program(vertex_shader=SPLASH_VERT, fragment_shader=SPLASH_FRAG)
        self.prog_fire = ctx.program(vertex_shader=FIRE_VERT, fragment_shader=FIRE_FRAG)
        self.prog_sky = ctx.program(vertex_shader=SKY_VERT, fragment_shader=SKY_FRAG)
        self.prog_copy_depth = ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=COPY_DEPTH_FRAG)

        self.prog_ssao = ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=POST_SSAO_FRAG)
        self.prog_godrays = ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=POST_GODRAYS_FRAG)
        self.prog_bright = ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=POST_BRIGHT_FRAG)
        self.prog_blur = ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=POST_BLUR_FRAG)
        self.prog_final = ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=POST_FINAL_FRAG)

        # Bind static sampler units
        for p in (self.prog_pbr, self.prog_pbr_inst):
            p["uAlbedoMap"] = 0
            p["uNormalMap"] = 1
            p["uArmMap"] = 2
            p["uShadowMap"] = 3
        self.prog_shadow["uAlbedoMap"] = 0
        self.prog_shadow_inst["uAlbedoMap"] = 0

        # Fullscreen quad VAO
        quad_data = np.array([
            -1.0, -1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 0.0,
             1.0,  1.0, 1.0, 1.0,
            -1.0, -1.0, 0.0, 0.0,
             1.0,  1.0, 1.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ], dtype=np.float32)
        self.quad_vbo = ctx.buffer(quad_data.tobytes())
        self.quad_vao_copy_depth = ctx.vertex_array(self.prog_copy_depth, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self.quad_vao_ssao = ctx.vertex_array(self.prog_ssao, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self.quad_vao_godrays = ctx.vertex_array(self.prog_godrays, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self.quad_vao_bright = ctx.vertex_array(self.prog_bright, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self.quad_vao_blur = ctx.vertex_array(self.prog_blur, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self.quad_vao_final = ctx.vertex_array(self.prog_final, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])

        # Skybox cube VAO
        sky_verts = np.array([
            -1,  1, -1, -1, -1, -1,  1, -1, -1,  1, -1, -1,  1,  1, -1, -1,  1, -1,
            -1, -1,  1, -1, -1, -1, -1,  1, -1, -1,  1, -1, -1,  1,  1, -1, -1,  1,
             1, -1, -1,  1, -1,  1,  1,  1,  1,  1,  1,  1,  1,  1, -1,  1, -1, -1,
            -1, -1,  1, -1,  1,  1,  1,  1,  1,  1,  1,  1,  1, -1,  1, -1, -1,  1,
            -1,  1, -1,  1,  1, -1,  1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1, -1,
            -1, -1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1,
        ], dtype=np.float32)
        self.sky_vbo = ctx.buffer(sky_verts.tobytes())
        self.sky_vao = ctx.vertex_array(self.prog_sky, [(self.sky_vbo, "3f", "in_pos")])

        # 4096x4096 Shadow Map FBO
        self.shadow_tex = ctx.depth_texture((self.shadow_size, self.shadow_size))
        self.shadow_tex.compare_func = ""
        self.shadow_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.shadow_tex.repeat_x = False
        self.shadow_tex.repeat_y = False
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)
        self.shadow_dirty = True

        # Create screen-dependent HDR + SSAO + GodRays + Bloom FBOs
        self.hdr_fbo = None
        self.scene_depth_fbo = None
        self.ssao_fbo = None
        self.god_fbo = None
        self.bloom_fbos = []
        self._alloc_targets(self.width, self.height)

        # Load PBR texture library + pre-baked seamless 2D-FFT ocean texture
        self.materials = {}
        self.tex_cache = {}
        self._load_materials()
        fft_rgba = get_ocean_fft_rgba(self.cache_dir, size=256)
        self.ocean_fft_tex = ctx.texture((256, 256), 4, fft_rgba.tobytes())
        self.ocean_fft_tex.build_mipmaps()
        self.ocean_fft_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.ocean_fft_tex.anisotropy = 8.0
        self.ocean_fft_tex.repeat_x = True
        self.ocean_fft_tex.repeat_y = True

        # Scene containers
        self.static_batches: list[StaticBatch] = []
        self.instanced_batches: list[InstancedBatch] = []
        self.water_vao = None
        self.water_model = np.eye(4, dtype=np.float32)
        self.fountain_vao = None
        self.splash_vao = None
        self.splash_count = 0
        self.fire_vao = None
        self.fire_count = 0
        self.point_lights: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []

        # Shared unit quads for GPU-instanced wave splashes (centered [-0.5..0.5]) & volumetric fire (bottom-pivoted [0..1])
        splash_quad = np.array([
            -0.5, -0.5,  0.5, -0.5,  0.5,  0.5,
            -0.5, -0.5,  0.5,  0.5, -0.5,  0.5,
        ], dtype=np.float32)
        self._splash_quad_vbo = ctx.buffer(splash_quad.tobytes())
        fire_quad = np.array([
            -0.5, 0.0,  0.5, 0.0,  0.5, 1.0,
            -0.5, 0.0,  0.5, 1.0, -0.5, 1.0,
        ], dtype=np.float32)
        self._fire_quad_vbo = ctx.buffer(fire_quad.tobytes())

        self.tod_index = 0
        self.ssao_enabled = True
        self.last_draw_calls = 0
        self.last_triangles = 0

    def _alloc_targets(self, w: int, h: int):
        for fbo in [self.hdr_fbo, self.scene_depth_fbo, self.ssao_fbo, self.god_fbo] + self.bloom_fbos:
            if fbo is not None:
                fbo.release()
        self.bloom_fbos.clear()

        self.width = max(2, w)
        self.height = max(2, h)

        self.hdr_color = self.ctx.texture((self.width, self.height), 4, dtype="f2")
        self.hdr_color.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hdr_color.repeat_x = False
        self.hdr_color.repeat_y = False
        self.hdr_depth = self.ctx.depth_texture((self.width, self.height))
        self.hdr_depth.compare_func = ""
        self.hdr_depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.hdr_depth.repeat_x = False
        self.hdr_depth.repeat_y = False
        self.hdr_fbo = self.ctx.framebuffer(color_attachments=[self.hdr_color], depth_attachment=self.hdr_depth)

        self.scene_depth_tex = self.ctx.texture((self.width, self.height), 4, dtype="f4")
        self.scene_depth_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.scene_depth_tex.repeat_x = False
        self.scene_depth_tex.repeat_y = False
        self.scene_depth_fbo = self.ctx.framebuffer(color_attachments=[self.scene_depth_tex])

        hw = max(2, self.width // 2)
        hh = max(2, self.height // 2)
        self.ssao_tex = self.ctx.texture((hw, hh), 4)
        self.ssao_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.ssao_tex.repeat_x = False
        self.ssao_tex.repeat_y = False
        self.ssao_fbo = self.ctx.framebuffer(color_attachments=[self.ssao_tex])

        self.god_tex = self.ctx.texture((hw, hh), 4, dtype="f2")
        self.god_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.god_tex.repeat_x = False
        self.god_tex.repeat_y = False
        self.god_fbo = self.ctx.framebuffer(color_attachments=[self.god_tex])

        bw = max(2, self.width // 4)
        bh = max(2, self.height // 4)
        self.bloom_texs = []
        for _ in range(2):
            bt = self.ctx.texture((bw, bh), 4, dtype="f2")
            bt.filter = (moderngl.LINEAR, moderngl.LINEAR)
            bt.repeat_x = False
            bt.repeat_y = False
            self.bloom_texs.append(bt)
            self.bloom_fbos.append(self.ctx.framebuffer(color_attachments=[bt]))

    def resize(self, w: int, h: int):
        if w > 16 and h > 16 and (w != self.width or h != self.height):
            self._alloc_targets(w, h)

    def _load_tex(self, filename: str, is_srgb: bool = False, repeat: bool = True):
        key = (filename, is_srgb, repeat)
        if key in self.tex_cache:
            return self.tex_cache[key]
        path = filename if os.path.isabs(filename) else os.path.join(self.tex_dir, filename)
        st = os.stat(path)
        src_sig = f"{os.path.basename(path)}|{int(is_srgb)}|{int(st.st_size)}|{int(st.st_mtime)}".encode("utf-8")
        digest = hashlib.md5(src_sig).hexdigest()[:12]
        cache_path = os.path.join(self.cache_dir, f"tex_{os.path.splitext(os.path.basename(path))[0]}_{digest}.raw")

        tex_size = None
        raw_bytes = None
        if os.path.isfile(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    hdr = f.read(8)
                    if len(hdr) == 8:
                        w, h = struct.unpack("<II", hdr)
                        buf = f.read()
                        if len(buf) == w * h * 4:
                            tex_size = (w, h)
                            raw_bytes = buf
            except Exception:
                tex_size = None
                raw_bytes = None

        if raw_bytes is None:
            im = Image.open(path).convert("RGBA")
            base_l = os.path.basename(path).lower()
            cap = 512 if ("_normal." in base_l or "_arm." in base_l) else 1024
            if max(im.size) > cap:
                im.thumbnail((cap, cap), Image.Resampling.LANCZOS)
            arr = np.asarray(im, dtype=np.uint8).copy()
            if is_srgb:
                arr[:, :, :3] = _SRGB_LUT[arr[:, :, :3]]
            tex_size = im.size
            raw_bytes = arr.tobytes()
            tmp_cp = cache_path + ".tmp"
            with open(tmp_cp, "wb") as f:
                f.write(struct.pack("<II", tex_size[0], tex_size[1]))
                f.write(raw_bytes)
            os.replace(tmp_cp, cache_path)

        tex = self.ctx.texture(tex_size, 4, raw_bytes)
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.anisotropy = min(16.0, float(getattr(self.ctx, "max_anisotropy", 8.0) or 8.0))
        tex.repeat_x = repeat
        tex.repeat_y = repeat
        self.tex_cache[key] = tex
        return tex

    def _make_solid_tex(self, rgba: tuple[int, int, int, int]):
        key = ("solid", rgba)
        if key in self.tex_cache:
            return self.tex_cache[key]
        arr = np.array(rgba, dtype=np.uint8)
        tex = self.ctx.texture((1, 1), 4, arr.tobytes())
        tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.tex_cache[key] = tex
        return tex

    def _load_materials(self):
        flat_norm = self._make_solid_tex((128, 128, 255, 255))
        white_tex = self._make_solid_tex((255, 255, 255, 255))
        metal_arm = self._make_solid_tex((235, 76, 200, 255))

        def load_set(prefix: str, **kw):
            return MaterialBundle(
                albedo=self._load_tex(f"{prefix}_albedo.png", is_srgb=True, repeat=kw.pop("repeat", True)),
                normal=self._load_tex(f"{prefix}_normal.png", is_srgb=False, repeat=True),
                arm=self._load_tex(f"{prefix}_arm.png", is_srgb=False, repeat=True),
                **kw,
            )

        self.materials["marble"] = load_set("marble", tint=(0.98, 0.94, 0.87), roughness_mul=0.95, normal_strength=0.9)
        self.materials["marble_fluted"] = load_set("marble_fluted", tint=(0.99, 0.95, 0.89), roughness_mul=0.9, normal_strength=0.75)
        self.materials["marble_dark"] = load_set("marble", tint=(0.82, 0.77, 0.69), roughness_mul=1.0, normal_strength=1.0)
        self.materials["cliff"] = load_set("cliff", tint=(0.92, 0.89, 0.84), roughness_mul=1.05, normal_strength=1.2)
        self.materials["paving"] = load_set("paving", tint=(0.94, 0.91, 0.85), roughness_mul=0.96, normal_strength=1.05)
        self.materials["terracotta"] = load_set("terracotta", tint=(0.96, 0.92, 0.88), roughness_mul=0.95, normal_strength=1.15)
        self.materials["temple_roof"] = load_set("terracotta", tint=(0.95, 0.85, 0.74), roughness_mul=0.92, normal_strength=1.0)
        self.materials["stucco"] = load_set("stucco", tint=(0.97, 0.94, 0.88), roughness_mul=1.02, normal_strength=0.8)
        self.materials["stucco_ochre"] = load_set("stucco", tint=(0.95, 0.78, 0.56), roughness_mul=1.02, normal_strength=0.85)
        self.materials["stucco_rose"] = load_set("stucco", tint=(0.88, 0.63, 0.50), roughness_mul=1.02, normal_strength=0.85)
        self.materials["stucco_white"] = load_set("stucco", tint=(1.02, 1.00, 0.96), roughness_mul=0.98, normal_strength=0.75)
        self.materials["stucco_aged"] = load_set("stucco", tint=(0.73, 0.68, 0.60), roughness_mul=1.18, normal_strength=1.35)
        self.materials["stucco_terracotta"] = load_set("stucco", tint=(0.88, 0.54, 0.38), roughness_mul=1.06, normal_strength=1.22)
        self.materials["stucco_cream"] = load_set("stucco", tint=(1.02, 0.96, 0.86), roughness_mul=0.92, normal_strength=1.05)
        self.materials["roof_slate"] = load_set("terracotta", tint=(0.54, 0.52, 0.50), roughness_mul=1.0, normal_strength=1.1)
        self.materials["roof_aged"] = load_set("terracotta", tint=(0.62, 0.54, 0.46), roughness_mul=1.22, normal_strength=1.35)
        self.materials["dome_copper"] = load_set("marble", tint=(0.34, 0.52, 0.45), metallic=0.45, roughness_mul=0.78, normal_strength=0.6)
        self.materials["seawall"] = load_set("seawall", tint=(0.92, 0.90, 0.86), roughness_mul=1.0, normal_strength=1.1)
        self.materials["oak"] = load_set("oak", tint=(0.92, 0.88, 0.84), roughness_mul=0.98, normal_strength=1.0)
        self.materials["rope"] = load_set("sail", tint=(0.74, 0.59, 0.37), roughness_mul=1.18, normal_strength=1.15)
        self.materials["sail"] = load_set("sail", tint=(0.96, 0.94, 0.90), roughness_mul=1.0, normal_strength=0.85, cull=False)
        self.materials["cloth_crimson"] = load_set("sail", tint=(0.74, 0.18, 0.16), roughness_mul=1.0, normal_strength=0.8, cull=False)
        self.materials["cloth_cobalt"] = load_set("sail", tint=(0.16, 0.34, 0.66), roughness_mul=1.0, normal_strength=0.8, cull=False)

        self.materials["gold"] = MaterialBundle(
            white_tex, flat_norm, metal_arm, tint=(0.96, 0.78, 0.28), metallic=0.94, roughness_mul=0.75, normal_strength=0.0
        )
        self.materials["bronze"] = MaterialBundle(
            white_tex, flat_norm, metal_arm, tint=(0.42, 0.34, 0.22), metallic=0.86, roughness_mul=1.1, normal_strength=0.0
        )
        self.materials["iron"] = MaterialBundle(
            white_tex, flat_norm, metal_arm, tint=(0.14, 0.16, 0.19), metallic=0.84, roughness_mul=1.25, normal_strength=0.0
        )
        self.materials["glass"] = MaterialBundle(
            white_tex, flat_norm, self._make_solid_tex((255, 25, 255, 255)), tint=(0.08, 0.14, 0.20), metallic=0.78, roughness_mul=0.5, normal_strength=0.0
        )
        self.materials["shutter_blue"] = MaterialBundle(
            white_tex, flat_norm, self._make_solid_tex((240, 175, 180, 255)), tint=(0.18, 0.36, 0.54), metallic=0.02, roughness_mul=1.0
        )
        self.materials["shutter_red"] = MaterialBundle(
            white_tex, flat_norm, self._make_solid_tex((240, 175, 180, 255)), tint=(0.54, 0.22, 0.15), metallic=0.02, roughness_mul=1.0
        )
        self.materials["shutter_green"] = MaterialBundle(
            white_tex, flat_norm, self._make_solid_tex((240, 175, 180, 255)), tint=(0.24, 0.38, 0.24), metallic=0.02, roughness_mul=1.0
        )
        self.materials["beacon"] = MaterialBundle(
            white_tex, flat_norm, white_tex, tint=(1.0, 0.85, 0.45), emissive=(4.8, 3.2, 1.2)
        )
        self.materials["flame"] = MaterialBundle(
            white_tex, flat_norm, white_tex, tint=(1.0, 0.62, 0.18), emissive=(2.35, 0.98, 0.20), cull=False
        )
        self.materials["bark"] = load_set("bark", tint=(0.96, 0.94, 0.90), roughness_mul=1.05, normal_strength=1.15)

        self.materials["foliage_olive"] = load_set(
            "foliage_olive", repeat=False, tint=(0.95, 0.96, 0.90), roughness_mul=1.18, normal_strength=0.95, alpha_cutoff=0.42, cull=False
        )
        self.materials["foliage_cypress"] = load_set(
            "foliage_cypress", repeat=False, tint=(0.92, 0.96, 0.90), roughness_mul=1.18, normal_strength=0.95, alpha_cutoff=0.42, cull=False
        )
        self.materials["foliage_shrub"] = load_set(
            "foliage_shrub", repeat=False, tint=(0.92, 0.94, 0.88), roughness_mul=1.18, normal_strength=0.90, alpha_cutoff=0.40, cull=False
        )
        self.materials["pine_needles"] = load_set(
            "foliage_cypress", repeat=False, tint=(0.84, 0.98, 0.76), roughness_mul=1.18, normal_strength=0.95, alpha_cutoff=0.38, cull=False
        )
        self.materials["olive_silver"] = load_set(
            "foliage_olive", repeat=False, tint=(0.88, 0.98, 0.85), roughness_mul=1.18, normal_strength=0.95, alpha_cutoff=0.38, cull=False
        )

    def register_statue_material(
        self,
        mat_key: str,
        albedo_path: str | None,
        fallback_mat: str = "marble",
        tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
        roughness: float = 0.48,
        metallic: float = 0.0,
    ):
        """Registers an embedded photogrammetry museum albedo (or curated metal/stone fallback) for a baked 3D statue."""
        if albedo_path and os.path.isfile(albedo_path):
            flat_norm = self._make_solid_tex((128, 128, 255, 255))
            marble_mat = self.materials.get("marble")
            norm_tex = marble_mat.normal if marble_mat is not None else flat_norm
            norm_str = 0.22 if marble_mat is not None else 0.0
            arm_tex = self._make_solid_tex((255, max(10, min(255, int(roughness * 255))), max(0, min(255, int(metallic * 255))), 255))
            albedo_tex = self._load_tex(albedo_path, is_srgb=True, repeat=True)
            self.materials[mat_key] = MaterialBundle(
                albedo=albedo_tex,
                normal=norm_tex,
                arm=arm_tex,
                tint=tint,
                metallic=metallic,
                roughness_mul=1.0,
                normal_strength=norm_str,
                cull=False,
            )
            return
        fb = self.materials.get(fallback_mat, self.materials["marble"])
        self.materials[mat_key] = MaterialBundle(
            albedo=fb.albedo,
            normal=fb.normal,
            arm=fb.arm,
            tint=tint,
            metallic=metallic if metallic > 0.0 else fb.metallic,
            roughness_mul=max(0.4, roughness / 0.55) if roughness > 0.0 else fb.roughness_mul,
            normal_strength=fb.normal_strength,
            cull=False,
        )

    def register_tree_material(
        self,
        mat_key: str,
        albedo_path: str | None,
        normal_path: str | None = None,
        arm_path: str | None = None,
        fallback_mat: str = "bark",
        tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
        roughness_mul: float = 1.08,
        metallic: float = 0.02,
        alpha_cutoff: float = 0.0,
        cull: bool = False,
        repeat: bool = True,
    ):
        """Registers an authentic 3D tree bark/foliage PBR material with full RGBA alpha cutout."""
        if mat_key in self.materials:
            return
        fb = self.materials.get(fallback_mat, self.materials["bark"])
        albedo_tex = self._load_tex(albedo_path, is_srgb=True, repeat=repeat) if (albedo_path and os.path.isfile(albedo_path)) else fb.albedo
        norm_tex = self._load_tex(normal_path, is_srgb=False, repeat=repeat) if (normal_path and os.path.isfile(normal_path)) else self._make_solid_tex((128, 128, 255, 255))
        if arm_path and os.path.isfile(arm_path):
            arm_tex = self._load_tex(arm_path, is_srgb=False, repeat=repeat)
        else:
            arm_tex = self._make_solid_tex((235, 215, 0, 255))
        self.materials[mat_key] = MaterialBundle(
            albedo=albedo_tex,
            normal=norm_tex,
            arm=arm_tex,
            tint=tint,
            metallic=metallic,
            roughness_mul=roughness_mul,
            normal_strength=0.95 if (normal_path and os.path.isfile(normal_path)) else 0.0,
            alpha_cutoff=alpha_cutoff,
            cull=cull,
        )

    def sort_batches(self):
        """Groups batches by material identity to minimize GPU state & texture bindings per frame."""
        self.static_batches.sort(key=lambda b: id(b.mat))
        self.instanced_batches.sort(key=lambda ib: id(ib.mat))

    def add_static_mesh(self, verts: np.ndarray, mat_key: str, model: np.ndarray = None, cast_shadow: bool = True, dynamic_fn=None):
        """
        verts: float32 array shape (N, 11) -> pos(3), norm(3), uv(2), col(3)
        """
        if len(verts) == 0:
            return
        vbo = self.ctx.buffer(np.ascontiguousarray(verts, dtype=np.float32).tobytes())
        vao = self.ctx.vertex_array(
            self.prog_pbr,
            [(vbo, "3f 3f 2f 3f", "in_pos", "in_norm", "in_uv", "in_col")],
        )
        # Also create shadow VAO skipping normals/colors via stride
        vao_sh = self.ctx.vertex_array(
            self.prog_shadow,
            [(vbo, "3f 12x 2f 12x", "in_pos", "in_uv")],
        )
        b = StaticBatch(vao, self.materials[mat_key], model=model, cast_shadow=cast_shadow, dynamic_fn=dynamic_fn)
        if dynamic_fn is None:
            pts = verts[:, 0:3]
            if model is not None:
                pts = pts @ model[:3, :3].T + model[:3, 3]
            pmin = pts.min(axis=0)
            pmax = pts.max(axis=0)
            cen = (pmin + pmax) * 0.5
            rad = float(np.linalg.norm(pmax - cen)) + 0.5
            b.bsphere = (float(cen[0]), float(cen[1]), float(cen[2]), rad)
        b.vao_shadow = vao_sh
        self.static_batches.append(b)

    def add_instanced_mesh(self, verts: np.ndarray, models: np.ndarray, tints: np.ndarray, mat_key: str, cast_shadow: bool = True, dynamic_fn=None):
        """
        models: float32 shape (M, 4, 4) row-major numpy matrices (transposed here cleanly for OpenGL mat4!)
        tints: float32 shape (M, 3)
        """
        if len(verts) == 0 or len(models) == 0:
            return
        count = len(models)
        # OpenGL mat4 vertex attributes expect 4 columns -> transpose row-major numpy (M,4,4)
        gl_mats = np.ascontiguousarray(np.transpose(models, (0, 2, 1)), dtype=np.float32)
        inst_data = np.empty((count, 19), dtype=np.float32)
        inst_data[:, 0:16] = gl_mats.reshape(count, 16)
        inst_data[:, 16:19] = tints.astype(np.float32)

        vbo = self.ctx.buffer(np.ascontiguousarray(verts, dtype=np.float32).tobytes())
        inst_vbo = self.ctx.buffer(inst_data.tobytes(), dynamic=(dynamic_fn is not None))

        vao = self.ctx.vertex_array(
            self.prog_pbr_inst,
            [
                (vbo, "3f 3f 2f 3f", "in_pos", "in_norm", "in_uv", "in_col"),
                (inst_vbo, "16f 3f /i", "in_inst_model", "in_inst_tint"),
            ],
        )
        vao_sh = self.ctx.vertex_array(
            self.prog_shadow_inst,
            [
                (vbo, "3f 12x 2f 12x", "in_pos", "in_uv"),
                (inst_vbo, "16f 12x /i", "in_inst_model"),
            ],
        )
        mesh_rad = float(np.max(np.linalg.norm(verts[:, 0:3], axis=1)))
        max_sc = float(np.max(np.linalg.norm(models[:, :3, :3], axis=1)))
        trans = models[:, :3, 3]
        tmin = trans.min(axis=0)
        tmax = trans.max(axis=0)
        cen = (tmin + tmax) * 0.5
        rad = float(np.linalg.norm(tmax - cen)) + mesh_rad * max_sc + 1.5
        self.instanced_batches.append(
            InstancedBatch(vao, vao_sh, self.materials[mat_key], count, cast_shadow, inst_vbo=inst_vbo, inst_data=inst_data, dynamic_fn=dynamic_fn, bsphere=(float(cen[0]), float(cen[1]), float(cen[2]), rad))
        )

    def set_water_mesh(self, verts_pos: np.ndarray, model: np.ndarray = None):
        vbo = self.ctx.buffer(np.ascontiguousarray(verts_pos, dtype=np.float32).tobytes())
        self.water_vao = self.ctx.vertex_array(self.prog_water, [(vbo, "3f", "in_pos")])
        if model is not None:
            self.water_model = model

    def set_fountain_mesh(self, verts: np.ndarray):
        """Upload combined animated pool/well water, silky parabolic jets & impact splash rings: (N, 11)."""
        if verts is None or len(verts) == 0:
            self.fountain_vao = None
            return
        arr = np.ascontiguousarray(verts, dtype=np.float32)
        vbo = self.ctx.buffer(arr.tobytes())
        self.fountain_vao = self.ctx.vertex_array(
            self.prog_fountain,
            [(vbo, "3f 3f 2f 3f", "in_pos", "in_norm", "in_uv", "in_params")],
        )

    def set_wave_splashes(self, splashes: np.ndarray):
        """Upload GPU-instanced wave collision spray emitters: (N, 10) [ox,oy,oz, nx,ny,nz, phase,period,h,w]."""
        if splashes is None or len(splashes) == 0:
            self.splash_vao = None
            self.splash_count = 0
            return
        arr = np.ascontiguousarray(splashes, dtype=np.float32)
        self.splash_count = len(arr)
        inst_vbo = self.ctx.buffer(arr.tobytes())
        self.splash_vao = self.ctx.vertex_array(
            self.prog_splash,
            [
                (self._splash_quad_vbo, "2f", "in_pos"),
                (inst_vbo, "3f 3f 4f /i", "in_origin", "in_normal", "in_params"),
            ],
        )

    def set_fire_emitters(self, emitters: np.ndarray):
        """Upload GPU-instanced volumetric fire & smoke emitters: (N, 7) [x,y,z, width,height,phase,angle_rad]."""
        if emitters is None or len(emitters) == 0:
            self.fire_vao = None
            self.fire_count = 0
            return
        arr = np.ascontiguousarray(emitters, dtype=np.float32)
        self.fire_count = len(arr)
        inst_vbo = self.ctx.buffer(arr.tobytes())
        self.fire_vao = self.ctx.vertex_array(
            self.prog_fire,
            [
                (self._fire_quad_vbo, "2f", "in_pos"),
                (inst_vbo, "3f 4f /i", "in_origin", "in_params"),
            ],
        )

    def cycle_time_of_day(self):
        self.tod_index = (self.tod_index + 1) % len(TIME_PRESETS)
        self.shadow_dirty = True
        return TIME_PRESETS[self.tod_index]["name"]

    def _sun_dir(self, preset) -> np.ndarray:
        elev = math.radians(preset["elev"])
        azim = math.radians(preset["azim"])
        x = math.cos(elev) * math.sin(azim)
        y = math.sin(elev)
        z = math.cos(elev) * math.cos(azim)
        v = np.array([x, y, z], dtype=np.float32)
        return v / np.linalg.norm(v)

    def _bind_mat(self, prog, mat: MaterialBundle, bind_pbr: bool = True):
        mat.albedo.use(0)
        if bind_pbr:
            mat.normal.use(1)
            mat.arm.use(2)
            prog["uTint"] = mat.tint
            prog["uMetallic"] = mat.metallic
            prog["uRoughnessMul"] = mat.roughness_mul
            prog["uNormalStrength"] = mat.normal_strength
            prog["uAlphaCutoff"] = mat.alpha_cutoff
            prog["uEmissive"] = mat.emissive
        else:
            prog["uAlphaCutoff"] = mat.alpha_cutoff
        if mat.cull:
            self.ctx.enable(moderngl.CULL_FACE)
        else:
            self.ctx.disable(moderngl.CULL_FACE)

    def render(self, proj: np.ndarray, view: np.ndarray, cam_pos: np.ndarray, elapsed: float):
        preset = TIME_PRESETS[self.tod_index]
        sun_dir = self._sun_dir(preset)
        vp = (proj @ view).astype(np.float32)

        # Light VP covering entire 790x790 Athens Metropolis (Harbor to Olympieion/Stadium & Rear Aqueduct) cleanly
        light_target = np.array([28.0, 18.0, -68.0], dtype=np.float32)
        light_eye = light_target + sun_dir * 420.0
        light_view = look_at(light_eye, light_target)
        light_proj = ortho(-380.0, 380.0, -380.0, 380.0, 80.0, 820.0)
        light_vp = (light_proj @ light_view).astype(np.float32)
        light_vp_gl = np.ascontiguousarray(light_vp.T).tobytes()

        draw_calls = 0

        # 1. Shadow Pass (rendered once on load / ToD change -> 0 ms/frame steady state!)
        if self.shadow_dirty:
            self.shadow_fbo.use()
            self.ctx.viewport = (0, 0, self.shadow_size, self.shadow_size)
            self.ctx.clear(depth=1.0)
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.ctx.cull_face = "back"  # Back-face culling ensures thin props/ropes/awnings/cannons cast full shadows!

            self.prog_shadow["uLightVP"].write(light_vp_gl)
            last_sh_mat = None
            for b in self.static_batches:
                if not b.cast_shadow:
                    continue
                if b.mat is not last_sh_mat:
                    self._bind_mat(self.prog_shadow, b.mat, bind_pbr=False)
                    last_sh_mat = b.mat
                if b.dynamic_fn is not None:
                    self.prog_shadow["uModel"].write(np.ascontiguousarray(b.dynamic_fn(elapsed).T).tobytes())
                else:
                    self.prog_shadow["uModel"].write(b.model_bytes)
                b.vao_shadow.render()

            self.prog_shadow_inst["uLightVP"].write(light_vp_gl)
            last_sh_mat = None
            for ib in self.instanced_batches:
                if not ib.cast_shadow:
                    continue
                if ib.mat is not last_sh_mat:
                    self._bind_mat(self.prog_shadow_inst, ib.mat, bind_pbr=False)
                    last_sh_mat = ib.mat
                ib.vao_shadow.render(instances=ib.count)

            self.ctx.cull_face = "back"
            self.shadow_dirty = False

        # 2. Main HDR Geometry Pass
        self.hdr_fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)

        # Skybox first with depth func LEQUAL
        self.ctx.depth_func = "<="
        self.ctx.disable(moderngl.CULL_FACE)
        view_no_trans = view.copy()
        view_no_trans[0:3, 3] = 0.0
        vp_sky = (proj @ view_no_trans).astype(np.float32)
        self.prog_sky["uVP_NoTrans"].write(np.ascontiguousarray(vp_sky.T).tobytes())
        self.prog_sky["uSunDir"] = tuple(sun_dir)
        self.prog_sky["uSunColor"] = preset["sun_col"]
        self.prog_sky["uZenithColor"] = preset["zenith_col"]
        self.prog_sky["uHorizonColor"] = preset["hor_col"]
        self.prog_sky["uSunHorizonColor"] = preset["sun_hor_col"]
        self.prog_sky["uTime"] = elapsed
        self.sky_vao.render()
        draw_calls += 1
        self.ctx.depth_func = "<"
        self.ctx.enable(moderngl.CULL_FACE)

        vp_gl = np.ascontiguousarray(vp.T).tobytes()
        self.shadow_tex.use(3)

        # Upload shared lighting uniforms to both PBR & Instanced PBR programs
        n_pts = min(8, len(self.point_lights))
        pts_pos = [(0.0, 0.0, 0.0)] * 8
        pts_col = [(0.0, 0.0, 0.0)] * 8
        pts_rad = [1.0] * 8
        for i in range(n_pts):
            p_pos, p_col, p_rad = self.point_lights[i]
            if p_col[0] > p_col[2] * 3.5:
                flicker = 0.86 + 0.14 * math.sin(elapsed * 7.8 + i * 2.1) * math.cos(elapsed * 12.3 + i)
                p_col = (p_col[0] * flicker, p_col[1] * flicker, p_col[2] * flicker)
            pts_pos[i], pts_col[i], pts_rad[i] = p_pos, p_col, p_rad

        for p in (self.prog_pbr, self.prog_pbr_inst):
            p["uVP"].write(vp_gl)
            p["uLightVP"].write(light_vp_gl)
            p["uCamPos"] = tuple(cam_pos)
            p["uSunDir"] = tuple(sun_dir)
            p["uSunColor"] = preset["sun_col"]
            p["uSkyColor"] = preset["sky_col"]
            p["uGroundColor"] = preset["ground_col"]
            p["uFogColor"] = preset["fog_col"]
            p["uSunFogColor"] = preset["sun_fog_col"]
            p["uFogDensity"] = preset["fog_density"]
            p["uHeightFogDensity"] = preset["height_fog"]
            p["uNumPoints"] = n_pts
            p["uPointPos"] = pts_pos
            p["uPointCol"] = pts_col
            p["uPointRadius"] = pts_rad

        frustum_planes = _extract_frustum_planes(vp)

        # Draw static batches (material-deduplicated, frustum-culled & pre-cached model matrix bytes)
        last_mat = None
        for b in self.static_batches:
            if not _sphere_visible(frustum_planes, b.bsphere):
                continue
            if b.mat is not last_mat:
                self._bind_mat(self.prog_pbr, b.mat, bind_pbr=True)
                last_mat = b.mat
            if b.dynamic_fn is not None:
                self.prog_pbr["uModel"].write(np.ascontiguousarray(b.dynamic_fn(elapsed).T).tobytes())
            else:
                self.prog_pbr["uModel"].write(b.model_bytes)
            b.vao.render()
            draw_calls += 1

        # Draw GPU-instanced batches (fleet, columns, villas, Mediterranean pine/olive/cypress LODs)
        last_mat = None
        dyn_cache: dict[int, np.ndarray] = {}
        for ib in self.instanced_batches:
            if not _sphere_visible(frustum_planes, ib.bsphere):
                continue
            if ib.dynamic_fn is not None:
                fid = id(ib.dynamic_fn)
                gl_mats = dyn_cache.get(fid)
                if gl_mats is None:
                    dyn_mats = ib.dynamic_fn(elapsed)
                    gl_mats = np.ascontiguousarray(np.transpose(dyn_mats, (0, 2, 1)), dtype=np.float32).reshape(ib.count, 16)
                    dyn_cache[fid] = gl_mats
                ib.inst_data[:, 0:16] = gl_mats
                ib.inst_vbo.write(ib.inst_data.tobytes())
            if ib.mat is not last_mat:
                self._bind_mat(self.prog_pbr_inst, ib.mat, bind_pbr=True)
                last_mat = ib.mat
            ib.vao.render(instances=ib.count)
            draw_calls += 1

        # Draw animated Aegean Coastal Ocean with true Scene-Depth contact foam & shoreline feathering
        if self.water_vao is not None:
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.ctx.disable(moderngl.CULL_FACE)
            self.scene_depth_fbo.use()
            self.ctx.viewport = (0, 0, self.width, self.height)
            self.hdr_depth.use(0)
            self.prog_copy_depth["uDepthTex"] = 0
            self.quad_vao_copy_depth.render()

            self.hdr_fbo.use()
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self.scene_depth_tex.use(0)
            self.ocean_fft_tex.use(1)
            self.prog_water["uSceneDepthTex"] = 0
            self.prog_water["uOceanTex"] = 1
            self.prog_water["uInvVP"].write(np.ascontiguousarray(np.linalg.inv(vp).T, dtype=np.float32).tobytes())
            self.prog_water["uResolution"] = (float(self.width), float(self.height))
            self.prog_water["uVP"].write(vp_gl)
            self.prog_water["uModel"].write(np.ascontiguousarray(self.water_model.T).tobytes())
            self.prog_water["uCamPos"] = tuple(cam_pos)
            self.prog_water["uSunDir"] = tuple(sun_dir)
            self.prog_water["uSunColor"] = preset["sun_col"]
            self.prog_water["uSkyColor"] = preset["sky_col"]
            self.prog_water["uFogColor"] = preset["fog_col"]
            self.prog_water["uSunFogColor"] = preset["sun_fog_col"]
            self.prog_water["uTime"] = elapsed
            self.prog_water["uFogDensity"] = preset["fog_density"]
            self.water_vao.render()
            draw_calls += 1

            # Draw animated Agora Fountain Pool, Silky Water Jets, Splash Rings & Open Stone Well Water
            if self.fountain_vao is not None:
                self.prog_fountain["uVP"].write(vp_gl)
                self.prog_fountain["uCamPos"] = tuple(cam_pos)
                self.prog_fountain["uSunDir"] = tuple(sun_dir)
                self.prog_fountain["uSunColor"] = preset["sun_col"]
                self.prog_fountain["uSkyColor"] = preset["sky_col"]
                self.prog_fountain["uFogColor"] = preset["fog_col"]
                self.prog_fountain["uSunFogColor"] = preset["sun_fog_col"]
                self.prog_fountain["uFogDensity"] = preset["fog_density"]
                self.prog_fountain["uTime"] = elapsed
                self.fountain_vao.render()
                draw_calls += 1

            # Draw GPU-instanced 3D ballistic wave impact splashes + bronze brazier volumetric fire & smoke
            cam_right = (float(view[0, 0]), float(view[0, 1]), float(view[0, 2]))
            cam_up = (float(view[1, 0]), float(view[1, 1]), float(view[1, 2]))
            self.ctx.depth_mask = False

            if self.splash_vao is not None and self.splash_count > 0:
                self.scene_depth_tex.use(0)
                self.prog_splash["uSceneDepthTex"] = 0
                self.prog_splash["uResolution"] = (float(self.width), float(self.height))
                self.prog_splash["uVP"].write(vp_gl)
                self.prog_splash["uCamPos"] = tuple(cam_pos)
                self.prog_splash["uCamRight"] = cam_right
                self.prog_splash["uCamUp"] = cam_up
                self.prog_splash["uSunDir"] = tuple(sun_dir)
                self.prog_splash["uSunColor"] = preset["sun_col"]
                self.prog_splash["uSkyColor"] = preset["sky_col"]
                self.prog_splash["uFogColor"] = preset["fog_col"]
                self.prog_splash["uSunFogColor"] = preset["sun_fog_col"]
                self.prog_splash["uFogDensity"] = preset["fog_density"]
                self.prog_splash["uTime"] = elapsed
                self.splash_vao.render(instances=self.splash_count)
                draw_calls += 1

            if self.fire_vao is not None and self.fire_count > 0:
                self.prog_fire["uVP"].write(vp_gl)
                self.prog_fire["uCamPos"] = tuple(cam_pos)
                self.prog_fire["uCamRight"] = cam_right
                self.prog_fire["uSunDir"] = tuple(sun_dir)
                self.prog_fire["uSkyColor"] = preset["sky_col"]
                self.prog_fire["uFogColor"] = preset["fog_col"]
                self.prog_fire["uSunFogColor"] = preset["sun_fog_col"]
                self.prog_fire["uFogDensity"] = preset["fog_density"]
                self.prog_fire["uTime"] = elapsed
                self.fire_vao.render(instances=self.fire_count)
                draw_calls += 1

            self.ctx.depth_mask = True
            self.ctx.disable(moderngl.BLEND)
            self.ctx.enable(moderngl.CULL_FACE)

        # 3. Post-Processing Pipeline (Half-Res SSAO + Volumetric God Rays + HDR Bloom + ACES Grading)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        if self.ssao_enabled:
            self.ssao_fbo.use()
            self.ctx.viewport = (0, 0, max(2, self.width // 2), max(2, self.height // 2))
            self.hdr_depth.use(0)
            self.prog_ssao["uDepthTex"] = 0
            self.prog_ssao["uInvProj"].write(np.ascontiguousarray(np.linalg.inv(proj).T, dtype=np.float32).tobytes())
            self.prog_ssao["uProj"].write(np.ascontiguousarray(proj.T, dtype=np.float32).tobytes())
            self.quad_vao_ssao.render()

        # Volumetric Sun Shafts (God Rays)
        sun_clip = vp @ np.array([cam_pos[0] + sun_dir[0] * 500.0, cam_pos[1] + sun_dir[1] * 500.0, cam_pos[2] + sun_dir[2] * 500.0, 1.0], dtype=np.float32)
        sun_w = float(sun_clip[3])
        sun_uv_x, sun_uv_y = 0.5, 0.5
        sun_vis = 0.0
        if sun_w > 0.01:
            ndc_x = float(sun_clip[0]) / sun_w
            ndc_y = float(sun_clip[1]) / sun_w
            sun_uv_x = ndc_x * 0.5 + 0.5
            sun_uv_y = ndc_y * 0.5 + 0.5
            sun_vis = max(0.0, min(1.0, 1.2 - max(abs(ndc_x), abs(ndc_y)) * 0.55))

        self.god_fbo.use()
        self.ctx.viewport = (0, 0, max(2, self.width // 2), max(2, self.height // 2))
        self.hdr_depth.use(0)
        self.hdr_color.use(1)
        self.prog_godrays["uDepthTex"] = 0
        self.prog_godrays["uHdrTex"] = 1
        self.prog_godrays["uSunScreenPos"] = (sun_uv_x, sun_uv_y)
        self.prog_godrays["uSunVisible"] = sun_vis
        self.prog_godrays["uSunColor"] = preset["sun_col"]
        self.quad_vao_godrays.render()

        # HDR Bloom (bright pass + separable blur)
        bw, bh = max(2, self.width // 4), max(2, self.height // 4)
        self.ctx.viewport = (0, 0, bw, bh)
        self.bloom_fbos[0].use()
        self.hdr_color.use(0)
        self.prog_bright["uTex"] = 0
        self.prog_bright["uThreshold"] = 1.55
        self.quad_vao_bright.render()

        self.bloom_fbos[1].use()
        self.bloom_texs[0].use(0)
        self.prog_blur["uTex"] = 0
        self.prog_blur["uTexelOffset"] = (1.5 / bw, 0.0)
        self.quad_vao_blur.render()

        self.bloom_fbos[0].use()
        self.bloom_texs[1].use(0)
        self.prog_blur["uTexelOffset"] = (0.0, 1.5 / bh)
        self.quad_vao_blur.render()

        # Final Screen Composite (ACES Filmic + FXAA + Color Grading)
        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.hdr_color.use(0)
        self.ssao_tex.use(1)
        self.god_tex.use(2)
        self.bloom_texs[0].use(3)
        self.prog_final["uHdrTex"] = 0
        self.prog_final["uSsaoTex"] = 1
        self.prog_final["uGodRayTex"] = 2
        self.prog_final["uBloomTex"] = 3
        self.prog_final["uExposure"] = preset["exposure"]
        self.prog_final["uSsaoStrength"] = 0.72 if self.ssao_enabled else 0.0
        self.quad_vao_final.render()

        self.last_draw_calls = draw_calls

    def save_screenshot(self, filepath: str):
        raw = self.ctx.screen.read(components=3, alignment=1)
        im = Image.frombytes("RGB", (self.width, self.height), raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        im.save(filepath)
