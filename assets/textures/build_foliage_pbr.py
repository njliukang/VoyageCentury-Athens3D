import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def _make_maps_from_height_and_color(rgba: np.ndarray, height: np.ndarray, ao: np.ndarray, rough_base: float, normal_strength: float = 2.8):
    # Compute smooth tangent-space normal map from per-pixel leaf cluster heightfield
    hy = np.gradient(height, axis=0) * normal_strength
    hx = np.gradient(height, axis=1) * normal_strength
    nx = -hx
    ny = -hy
    nz = np.ones_like(height)
    nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    n_rgb = np.stack([
        np.clip((nx / nl) * 0.5 + 0.5, 0.0, 1.0) * 255.0,
        np.clip((ny / nl) * 0.5 + 0.5, 0.0, 1.0) * 255.0,
        np.clip((nz / nl) * 0.5 + 0.5, 0.0, 1.0) * 255.0,
    ], axis=-1).astype(np.uint8)

    rough = np.clip(rough_base - 0.14 * (height - 0.5) + (1.0 - ao) * 0.12, 0.35, 0.94)
    arm_rgb = np.stack([
        np.clip(ao * 255.0, 0.0, 255.0),
        np.clip(rough * 255.0, 0.0, 255.0),
        np.zeros_like(ao),
    ], axis=-1).astype(np.uint8)
    return Image.fromarray(rgba), Image.fromarray(n_rgb), Image.fromarray(arm_rgb)


def _draw_leaf_poly(draw_col, draw_h, cx, cy, angle, length, width, col_rgb, h_val):
    ca, sa = math.cos(angle), math.sin(angle)
    px, py = -sa, ca
    p_base = (cx, cy)
    p_l1 = (cx + ca * length * 0.34 + px * width * 0.48, cy + sa * length * 0.34 + py * width * 0.48)
    p_l2 = (cx + ca * length * 0.72 + px * width * 0.36, cy + sa * length * 0.72 + py * width * 0.36)
    p_tip = (cx + ca * length, cy + sa * length)
    p_r2 = (cx + ca * length * 0.72 - px * width * 0.36, cy + sa * length * 0.72 - py * width * 0.36)
    p_r1 = (cx + ca * length * 0.34 - px * width * 0.48, cy + sa * length * 0.34 - py * width * 0.48)
    pts = [p_base, p_l1, p_l2, p_tip, p_r2, p_r1]
    draw_col.polygon(pts, fill=(*col_rgb, 255))
    hi = int(max(10, min(255, h_val)))
    draw_h.polygon(pts, fill=hi)
    # Subtle midrib highlight along center of each leaf
    p_mid = (cx + ca * length * 0.85, cy + sa * length * 0.85)
    draw_h.line([p_base, p_mid], fill=min(255, hi + 24), width=1)


def generate_olive_cluster(size: int = 512, seed: int = 101):
    rng = np.random.default_rng(seed)
    col_im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    h_im = Image.new("L", (size, size), 0)
    dc = ImageDraw.Draw(col_im)
    dh = ImageDraw.Draw(h_im)

    c = size * 0.5
    # Woody inner twig skeleton
    for i in range(14):
        ang = (i / 14.0) * math.pi * 2.0 + rng.uniform(-0.18, 0.18)
        r_end = size * rng.uniform(0.28, 0.39)
        dc.line([(c, c), (c + math.cos(ang) * r_end, c + math.sin(ang) * r_end)], fill=(68, 56, 42, 255), width=4)
        dh.line([(c, c), (c + math.cos(ang) * r_end, c + math.sin(ang) * r_end)], fill=70, width=4)

    # Dense solid shadowed interior bed + layered olive foliage rings (crisp fine leaves, zero bald holes!)
    dc.ellipse([c - size * 0.28, c - size * 0.28, c + size * 0.28, c + size * 0.28], fill=(42, 60, 32, 255))
    dh.ellipse([c - size * 0.28, c - size * 0.28, c + size * 0.28, c + size * 0.28], fill=70)
    sc_l = size / 512.0
    layers = [
        (680, 0.00, 0.30, (44, 64, 34), (78, 100, 58), (22 * sc_l, 32 * sc_l), (8 * sc_l, 12 * sc_l), (80, 145)),
        (620, 0.14, 0.40, (70, 94, 54), (112, 134, 86), (20 * sc_l, 30 * sc_l), (7 * sc_l, 11 * sc_l), (130, 198)),
        (460, 0.25, 0.45, (104, 130, 84), (152, 172, 126), (18 * sc_l, 26 * sc_l), (6 * sc_l, 10 * sc_l), (185, 248)),
    ]
    for idx_l, (count, r_min, r_max, c0, c1, l_rng, w_rng, h_rng) in enumerate(layers):
        for _ in range(count):
            rad = size * math.sqrt(rng.uniform(r_min ** 2, r_max ** 2))
            ang = float(rng.uniform(0.0, math.pi * 2.0))
            lx = c + math.cos(ang) * rad
            ly = c + math.sin(ang) * rad
            leaf_ang = float(rng.uniform(0.0, math.pi * 2.0)) if idx_l == 0 else ang + float(rng.uniform(-0.95, 0.95))
            mix_t = float(rng.random())
            rgb = tuple(int(c0[k] * (1.0 - mix_t) + c1[k] * mix_t) for k in range(3))
            _draw_leaf_poly(
                dc, dh, lx, ly, leaf_ang,
                float(rng.uniform(*l_rng)), float(rng.uniform(*w_rng)),
                rgb, float(rng.uniform(*h_rng)),
            )

    h_blur = h_im.filter(ImageFilter.GaussianBlur(radius=1.0))
    rgba = np.asarray(col_im, dtype=np.uint8)
    h_arr = np.asarray(h_blur, dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:size, 0:size]
    dist_n = np.hypot(xx - c, yy - c) / (size * 0.48)
    ao = np.clip(0.45 + 0.36 * h_arr + 0.24 * np.clip(dist_n, 0.0, 1.0), 0.25, 1.0)
    return _make_maps_from_height_and_color(rgba, h_arr, ao, rough_base=0.88, normal_strength=3.6)


def generate_pine_cypress_cluster(size: int = 512, seed: int = 202):
    rng = np.random.default_rng(seed)
    col_im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    h_im = Image.new("L", (size, size), 0)
    dc = ImageDraw.Draw(col_im)
    dh = ImageDraw.Draw(h_im)

    c = size * 0.5
    # Inner dark pine branchlets
    for i in range(18):
        ang = (i / 18.0) * math.pi * 2.0 + rng.uniform(-0.15, 0.15)
        r_end = size * rng.uniform(0.24, 0.37)
        dc.line([(c, c), (c + math.cos(ang) * r_end, c + math.sin(ang) * r_end)], fill=(54, 42, 30, 255), width=3)
        dh.line([(c, c), (c + math.cos(ang) * r_end, c + math.sin(ang) * r_end)], fill=65, width=3)

    # Dense solid shadowed interior bed + crisp fine Mediterranean pine needle fascicles
    dc.ellipse([c - size * 0.28, c - size * 0.28, c + size * 0.28, c + size * 0.28], fill=(20, 44, 18, 255))
    dh.ellipse([c - size * 0.28, c - size * 0.28, c + size * 0.28, c + size * 0.28], fill=68)
    sc_l = size / 512.0
    layers = [
        (880, 0.00, 0.31, (22, 48, 20), (42, 76, 34), (16 * sc_l, 26 * sc_l), (4.5 * sc_l, 7 * sc_l), (75, 140)),
        (820, 0.13, 0.40, (32, 66, 26), (62, 100, 44), (15 * sc_l, 24 * sc_l), (4 * sc_l, 6.5 * sc_l), (130, 198)),
        (680, 0.24, 0.45, (50, 90, 38), (88, 128, 62), (13 * sc_l, 20 * sc_l), (3.5 * sc_l, 5.5 * sc_l), (190, 250)),
    ]
    for idx_l, (count, r_min, r_max, c0, c1, l_rng, w_rng, h_rng) in enumerate(layers):
        for _ in range(count):
            rad = size * math.sqrt(rng.uniform(r_min ** 2, r_max ** 2))
            ang = float(rng.uniform(0.0, math.pi * 2.0))
            tx = c + math.cos(ang) * rad
            ty = c + math.sin(ang) * rad
            base_ang = float(rng.uniform(0.0, math.pi * 2.0)) if idx_l == 0 else ang + float(rng.uniform(-0.85, 0.85))
            # Paint a 3-needle tuft fan per pine fascicle
            for sub in (-0.34, 0.0, 0.34):
                mix_t = float(rng.random())
                rgb = tuple(int(c0[k] * (1.0 - mix_t) + c1[k] * mix_t) for k in range(3))
                _draw_leaf_poly(
                    dc, dh, tx, ty, base_ang + sub,
                    float(rng.uniform(*l_rng)), float(rng.uniform(*w_rng)),
                    rgb, float(rng.uniform(*h_rng)),
                )

    h_blur = h_im.filter(ImageFilter.GaussianBlur(radius=0.9))
    rgba = np.asarray(col_im, dtype=np.uint8)
    h_arr = np.asarray(h_blur, dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:size, 0:size]
    dist_n = np.hypot(xx - c, yy - c) / (size * 0.48)
    ao = np.clip(0.40 + 0.40 * h_arr + 0.24 * np.clip(dist_n, 0.0, 1.0), 0.20, 1.0)
    return _make_maps_from_height_and_color(rgba, h_arr, ao, rough_base=0.90, normal_strength=3.8)


def generate_shrub_cluster(size: int = 512, seed: int = 303):
    rng = np.random.default_rng(seed)
    col_im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    h_im = Image.new("L", (size, size), 0)
    dc = ImageDraw.Draw(col_im)
    dh = ImageDraw.Draw(h_im)

    c = size * 0.5
    dc.ellipse([c - size * 0.28, c - size * 0.28, c + size * 0.28, c + size * 0.28], fill=(30, 50, 20, 255))
    dh.ellipse([c - size * 0.28, c - size * 0.28, c + size * 0.28, c + size * 0.28], fill=72)
    sc_l = size / 512.0
    layers = [
        (680, 0.00, 0.29, (34, 54, 24), (58, 82, 38), (19 * sc_l, 29 * sc_l), (10 * sc_l, 15 * sc_l), (75, 135)),
        (580, 0.14, 0.40, (52, 76, 32), (88, 112, 50), (17 * sc_l, 26 * sc_l), (9 * sc_l, 13 * sc_l), (130, 195)),
        (460, 0.25, 0.45, (76, 100, 44), (118, 138, 68), (15 * sc_l, 23 * sc_l), (7 * sc_l, 11 * sc_l), (185, 248)),
    ]
    for idx_l, (count, r_min, r_max, c0, c1, l_rng, w_rng, h_rng) in enumerate(layers):
        for _ in range(count):
            rad = size * math.sqrt(rng.uniform(r_min ** 2, r_max ** 2))
            ang = float(rng.uniform(0.0, math.pi * 2.0))
            lx = c + math.cos(ang) * rad
            ly = c + math.sin(ang) * rad
            leaf_ang = float(rng.uniform(0.0, math.pi * 2.0)) if idx_l == 0 else ang + float(rng.uniform(-1.0, 1.0))
            mix_t = float(rng.random())
            rgb = tuple(int(c0[k] * (1.0 - mix_t) + c1[k] * mix_t) for k in range(3))
            _draw_leaf_poly(
                dc, dh, lx, ly, leaf_ang,
                float(rng.uniform(*l_rng)), float(rng.uniform(*w_rng)),
                rgb, float(rng.uniform(*h_rng)),
            )

    h_blur = h_im.filter(ImageFilter.GaussianBlur(radius=1.0))
    rgba = np.asarray(col_im, dtype=np.uint8)
    h_arr = np.asarray(h_blur, dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:size, 0:size]
    dist_n = np.hypot(xx - c, yy - c) / (size * 0.48)
    ao = np.clip(0.44 + 0.38 * h_arr + 0.22 * np.clip(dist_n, 0.0, 1.0), 0.24, 1.0)
    return _make_maps_from_height_and_color(rgba, h_arr, ao, rough_base=0.88, normal_strength=3.4)


def main():
    specs = [
        ("foliage_olive", generate_olive_cluster),
        ("foliage_cypress", generate_pine_cypress_cluster),
        ("foliage_shrub", generate_shrub_cluster),
    ]
    for name, fn in specs:
        alb, nrm, arm = fn(1024)
        alb.save(os.path.join(OUT_DIR, f"{name}_albedo.png"))
        nrm.save(os.path.join(OUT_DIR, f"{name}_normal.png"))
        arm.save(os.path.join(OUT_DIR, f"{name}_arm.png"))
        print(f"Generated {name}_[albedo|normal|arm].png cleanly.")


if __name__ == "__main__":
    main()
