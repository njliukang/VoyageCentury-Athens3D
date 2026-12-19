import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TEX_DIR = r"D:\game\VoyageCentury_Athens3D\assets\textures"
os.makedirs(TEX_DIR, exist_ok=True)

RAW_SOURCES = {
    "marble": r"C:\Users\72921\.gemini\antigravity\brain\b1900e6c-5d5f-4b2b-959a-e856125726d8\pentelic_marble_ashlar_albedo_v2_1797283873363.jpg",
    "cliff": r"C:\Users\72921\.gemini\antigravity\brain\b1900e6c-5d5f-4b2b-959a-e856125726d8\acropolis_limestone_albedo_1797283819196.jpg",
    "paving": r"C:\Users\72921\.gemini\antigravity\brain\b1900e6c-5d5f-4b2b-959a-e856125726d8\ancient_greek_limestone_flagstones_albedo_v2_1797283867315.jpg",
    "terracotta": r"C:\Users\72921\.gemini\antigravity\brain\b1900e6c-5d5f-4b2b-959a-e856125726d8\mediterranean_terracotta_roof_albedo_v2_1797283871279.jpg",
    "stucco": r"C:\Users\72921\.gemini\antigravity\brain\b1900e6c-5d5f-4b2b-959a-e856125726d8\mediterranean_stucco_albedo_v1_1797284748039.jpg",
    "seawall": r"C:\Users\72921\.gemini\antigravity\brain\b1900e6c-5d5f-4b2b-959a-e856125726d8\venetian_harbor_limestone_albedo_1797284749896.jpg",
    "oak": r"C:\Users\72921\.gemini\antigravity\brain\b1900e6c-5d5f-4b2b-959a-e856125726d8\oak_harbor_planks_albedo_1797284749498.jpg",
}

MATERIAL_PARAMS = {
    "marble": dict(norm_strength=2.8, base_rough=0.64, rough_var=0.22, ao_strength=0.42, seamless_mode="blend"),
    "cliff": dict(norm_strength=4.2, base_rough=0.88, rough_var=0.12, ao_strength=0.58, seamless_mode="blend"),
    "paving": dict(norm_strength=3.6, base_rough=0.72, rough_var=0.24, ao_strength=0.52, seamless_mode="blend"),
    "terracotta": dict(norm_strength=4.0, base_rough=0.74, rough_var=0.20, ao_strength=0.55, seamless_mode="blend"),
    "stucco": dict(norm_strength=2.2, base_rough=0.86, rough_var=0.14, ao_strength=0.35, seamless_mode="blend"),
    "seawall": dict(norm_strength=3.8, base_rough=0.80, rough_var=0.20, ao_strength=0.55, seamless_mode="blend"),
    "oak": dict(norm_strength=3.2, base_rough=0.76, rough_var=0.18, ao_strength=0.48, seamless_mode="blend"),
}


def make_seamless(arr: np.ndarray, margin: int = 96) -> np.ndarray:
    """
    Applies smooth toroidal edge crossfade along X and Y wrap boundaries so
    repeating textures exhibit zero visible seams on large walls and terrain.
    """
    h, w, _ = arr.shape
    shifted = np.roll(np.roll(arr, h // 2, axis=0), w // 2, axis=1)

    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    # Weight 1 in interior, smoothly dropping to 0 near wrap edges where shifted is clean
    wx = np.clip((1.0 - np.abs(x)) * (w / (2.0 * margin)), 0.0, 1.0)
    wy = np.clip((1.0 - np.abs(y)) * (h / (2.0 * margin)), 0.0, 1.0)
    mask = (wx * wy)[:, :, None]
    mask = mask * mask * (3.0 - 2.0 * mask)
    return arr * mask + shifted * (1.0 - mask)


def compute_normal_and_arm(albedo_u8: np.ndarray, norm_strength: float, base_rough: float, rough_var: float, ao_strength: float):
    f = albedo_u8.astype(np.float32) / 255.0
    lum = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]

    # Multi-scale height approximation: fine detail + smoothed macro mortar/stone relief
    pil_l = Image.fromarray((lum * 255.0).astype(np.uint8), mode="L")
    broad = np.asarray(pil_l.filter(ImageFilter.GaussianBlur(radius=4.0)), dtype=np.float32) / 255.0
    med = np.asarray(pil_l.filter(ImageFilter.GaussianBlur(radius=1.4)), dtype=np.float32) / 255.0
    height = 0.45 * broad + 0.35 * med + 0.20 * lum

    # Tileable Scharr gradient
    p_l = np.roll(height, 1, axis=1)
    p_r = np.roll(height, -1, axis=1)
    p_u = np.roll(height, 1, axis=0)
    p_d = np.roll(height, -1, axis=0)
    p_lu = np.roll(p_u, 1, axis=1)
    p_ru = np.roll(p_u, -1, axis=1)
    p_ld = np.roll(p_d, 1, axis=1)
    p_rd = np.roll(p_d, -1, axis=1)

    dx = ((3.0 * p_ru + 10.0 * p_r + 3.0 * p_rd) - (3.0 * p_lu + 10.0 * p_l + 3.0 * p_ld)) / 16.0
    dy = ((3.0 * p_ld + 10.0 * p_d + 3.0 * p_rd) - (3.0 * p_lu + 10.0 * p_u + 3.0 * p_ru)) / 16.0

    nx = -dx * norm_strength * 4.5
    ny = -dy * norm_strength * 4.5
    nz = np.ones_like(nx)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    normal_u8 = np.stack([
        np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255),
    ], axis=-1).astype(np.uint8)

    # Crevice AO: darkened crevices relative to local broader neighborhood
    very_broad = np.asarray(pil_l.filter(ImageFilter.GaussianBlur(radius=14.0)), dtype=np.float32) / 255.0
    crevice = np.clip((lum - very_broad) * 2.4 + 0.72, 0.0, 1.0)
    ao = np.clip(1.0 - (1.0 - crevice) * ao_strength, 0.25, 1.0)
    rough = np.clip(base_rough + (0.65 - lum) * rough_var, 0.14, 0.96)
    arm_u8 = np.stack([
        (ao * 255.0).astype(np.uint8),
        (rough * 255.0).astype(np.uint8),
        (np.clip(height, 0.0, 1.0) * 255.0).astype(np.uint8),
    ], axis=-1)

    return normal_u8, arm_u8


def build_pbr_from_raw():
    size = 1024
    for name, src in RAW_SOURCES.items():
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing generated texture for {name}: {src}")
        im = Image.open(src).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32)
        seamless = np.clip(make_seamless(arr, margin=72), 0, 255).astype(np.uint8)
        params = MATERIAL_PARAMS[name]
        normal_u8, arm_u8 = compute_normal_and_arm(
            seamless,
            params["norm_strength"],
            params["base_rough"],
            params["rough_var"],
            params["ao_strength"],
        )

        Image.fromarray(seamless, mode="RGB").save(os.path.join(TEX_DIR, f"{name}_albedo.png"))
        Image.fromarray(normal_u8, mode="RGB").save(os.path.join(TEX_DIR, f"{name}_normal.png"))
        Image.fromarray(arm_u8, mode="RGB").save(os.path.join(TEX_DIR, f"{name}_arm.png"))
        print(f"Built 1024x1024 PBR set: {name}")

    # Build clean column drum marble (warm Pentelic marble with subtle horizontal drum joints)
    marble_arr = np.asarray(Image.open(os.path.join(TEX_DIR, "marble_albedo.png")), dtype=np.float32)
    # Soften block vertical joints slightly and emphasize warm Pentelic grain
    pil_m = Image.fromarray(marble_arr.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.5))
    fluted_arr = (0.55 * marble_arr + 0.45 * np.asarray(pil_m, dtype=np.float32))
    # Add subtle golden patina near bottom of column UV (v near 1.0)
    y_grad = np.linspace(1.0, 0.88, size, dtype=np.float32)[:, None, None]
    fluted_arr[:, :, 0] *= np.clip(y_grad[:, :, 0] * 1.02, 0.85, 1.02)
    fluted_arr[:, :, 1] *= y_grad[:, :, 0]
    fluted_arr[:, :, 2] *= np.clip(y_grad[:, :, 0] * 0.94, 0.76, 1.0)
    # Subtle classical drum lines every 170px
    for dy in range(170, size, 170):
        fluted_arr[dy - 1 : dy + 2, :, :] *= 0.80
    fluted_u8 = np.clip(fluted_arr, 0, 255).astype(np.uint8)
    n_fl, a_fl = compute_normal_and_arm(fluted_u8, 2.0, 0.56, 0.18, 0.30)
    Image.fromarray(fluted_u8).save(os.path.join(TEX_DIR, "marble_fluted_albedo.png"))
    Image.fromarray(n_fl).save(os.path.join(TEX_DIR, "marble_fluted_normal.png"))
    Image.fromarray(a_fl).save(os.path.join(TEX_DIR, "marble_fluted_arm.png"))
    print("Built 1024x1024 PBR set: marble_fluted")

    # Build weathered linen sail canvas PBR
    rng = np.random.default_rng(42)
    canvas = np.full((512, 512, 3), [228, 214, 186], dtype=np.float32)
    weave_x = np.sin(np.arange(512)[None, :] * 1.57) * 6.0
    weave_y = np.sin(np.arange(512)[:, None] * 1.57) * 6.0
    noise = rng.normal(0.0, 4.5, (512, 512, 1))
    canvas += (weave_x + weave_y)[:, :, None] + noise
    for sx in range(64, 512, 64):
        canvas[:, sx - 1 : sx + 1, :] *= 0.84
    for sy in range(128, 512, 128):
        canvas[sy - 1 : sy + 1, :, :] *= 0.86
    canvas_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
    n_c, a_c = compute_normal_and_arm(canvas_u8, 2.4, 0.84, 0.14, 0.35)
    Image.fromarray(canvas_u8).save(os.path.join(TEX_DIR, "sail_albedo.png"))
    Image.fromarray(n_c).save(os.path.join(TEX_DIR, "sail_normal.png"))
    Image.fromarray(a_c).save(os.path.join(TEX_DIR, "sail_arm.png"))


def build_foliage_atlases():
    rng = np.random.default_rng(777)

    # 1. Botanical Olive Sprigs (512x512 RGBA)
    S = 512
    olive = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(olive)

    def draw_twig(x0, y0, ang, length, depth):
        x1 = x0 + math.cos(ang) * length
        y1 = y0 + math.sin(ang) * length
        draw.line((x0, y0, x1, y1), fill=(92, 74, 54, 255), width=max(2, depth * 2))
        cnt = 9 if depth <= 1 else 6
        for i in range(1, cnt + 1):
            t = i / cnt
            lx = x0 + (x1 - x0) * t
            ly = y0 + (y1 - y0) * t
            for side in (-1, 1):
                la = ang + side * (0.48 + rng.uniform(0.0, 0.45))
                lw = 16 + rng.uniform(0, 10)
                lh = 4.8 + rng.uniform(0, 2.2)
                cx = lx + math.cos(la) * lw * 0.55
                cy = ly + math.sin(la) * lw * 0.55
                pts = []
                for k in range(10):
                    a = (k / 10.0) * math.pi * 2.0
                    px = math.cos(a) * lw * 0.55
                    py = math.sin(a) * lh
                    rx = px * math.cos(la) - py * math.sin(la) + cx
                    ry = px * math.sin(la) + py * math.cos(la) + cy
                    pts.append((rx, ry))
                if rng.random() > 0.42:
                    col = (int(96 + rng.uniform(0, 24)), int(122 + rng.uniform(0, 24)), int(76 + rng.uniform(0, 16)), 255)
                else:
                    col = (int(128 + rng.uniform(0, 22)), int(146 + rng.uniform(0, 18)), int(104 + rng.uniform(0, 16)), 255)
                draw.polygon(pts, fill=col)
        if depth > 0:
            draw_twig(x1, y1, ang - 0.52 + rng.uniform(-0.12, 0.12), length * 0.72, depth - 1)
            draw_twig(x1, y1, ang + 0.52 + rng.uniform(-0.12, 0.12), length * 0.72, depth - 1)

    for b in range(8):
        ba = (b / 8.0) * math.pi * 2.0 + rng.uniform(-0.18, 0.18)
        draw_twig(256, 272, ba, 76 + rng.uniform(0, 22), 2)
    olive.save(os.path.join(TEX_DIR, "foliage_olive_albedo.png"))
    arr_o = np.asarray(olive.convert("RGB"))
    no, ao = compute_normal_and_arm(arr_o, 2.5, 0.78, 0.18, 0.4)
    Image.fromarray(no).save(os.path.join(TEX_DIR, "foliage_olive_normal.png"))
    Image.fromarray(ao).save(os.path.join(TEX_DIR, "foliage_olive_arm.png"))

    # 2. Mediterranean Cypress Boughs (512x512 RGBA)
    cyp = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dc = ImageDraw.Draw(cyp)
    for _ in range(720):
        ty = rng.random()
        max_w = math.sin((ty ** 0.74) * math.pi * 0.92) * 145 + 14
        x = 256 + (rng.random() - 0.5) * 2.0 * max_w * (0.35 + rng.random() * 0.65)
        y = 32 + ty * 448
        ln = 18 + rng.uniform(0, 22)
        ang = -math.pi * 0.5 + (x - 256) * 0.0025 + rng.uniform(-0.25, 0.25)
        sh = 0.62 + (1.0 - abs(x - 256) / 160.0) * 0.40
        pts = []
        for k in range(8):
            a = (k / 8.0) * math.pi * 2.0
            px = math.cos(a) * ln * 0.55
            py = math.sin(a) * (5.2 + rng.uniform(0, 3.0))
            pts.append((px * math.cos(ang) - py * math.sin(ang) + x, px * math.sin(ang) + py * math.cos(ang) + y))
        col = (int(32 * sh + rng.uniform(0, 14)), int(74 * sh + rng.uniform(0, 22)), int(38 * sh + rng.uniform(0, 14)), 255)
        dc.polygon(pts, fill=col)
    cyp.save(os.path.join(TEX_DIR, "foliage_cypress_albedo.png"))
    nc, ac = compute_normal_and_arm(np.asarray(cyp.convert("RGB")), 2.6, 0.84, 0.14, 0.45)
    Image.fromarray(nc).save(os.path.join(TEX_DIR, "foliage_cypress_normal.png"))
    Image.fromarray(ac).save(os.path.join(TEX_DIR, "foliage_cypress_arm.png"))

    # 3. Mediterranean Cliff Scrub (512x512 RGBA)
    shb = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ds = ImageDraw.Draw(shb)
    for _ in range(260):
        ang = -math.pi * (0.10 + rng.random() * 0.80)
        dist = 35 + rng.uniform(0, 175)
        x = 256 + math.cos(ang) * dist
        y = 452 + math.sin(ang) * dist
        ds.line((256, 468, x, y), fill=(90, 74, 56, 255), width=2)
        for _ in range(5):
            lx = x + rng.uniform(-14, 14)
            ly = y + rng.uniform(-12, 12)
            rw, rh = 9 + rng.uniform(0, 6), 4 + rng.uniform(0, 3)
            la = rng.uniform(0, math.pi)
            pts = []
            for k in range(8):
                a = (k / 8.0) * math.pi * 2.0
                px, py = math.cos(a) * rw, math.sin(a) * rh
                pts.append((px * math.cos(la) - py * math.sin(la) + lx, px * math.sin(la) + py * math.cos(la) + ly))
            col = (int(82 + rng.uniform(0, 26)), int(110 + rng.uniform(0, 24)), int(62 + rng.uniform(0, 18)), 255)
            ds.polygon(pts, fill=col)
    shb.save(os.path.join(TEX_DIR, "foliage_shrub_albedo.png"))
    ns, as_ = compute_normal_and_arm(np.asarray(shb.convert("RGB")), 2.4, 0.84, 0.14, 0.4)
    Image.fromarray(ns).save(os.path.join(TEX_DIR, "foliage_shrub_normal.png"))
    Image.fromarray(as_).save(os.path.join(TEX_DIR, "foliage_shrub_arm.png"))
    print("Built 512x512 foliage atlases.")


if __name__ == "__main__":
    build_pbr_from_raw()
    build_foliage_atlases()
