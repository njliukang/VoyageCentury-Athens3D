import os
import math
import numpy as np
from PIL import Image, ImageFilter

TEX_DIR = r"D:\game\VoyageCentury_Athens3D\assets\textures"


def generate_historical_flagstone_pbr():
    size = 1024
    rng = np.random.default_rng(4242)

    # Sample continuous limestone/stucco rock grain (ZERO inner brick seams inside flagstones!)
    cliff_src = np.asarray(Image.open(os.path.join(TEX_DIR, "cliff_albedo.png")).convert("RGB"), dtype=np.float32) / 255.0
    stucco_src = np.asarray(Image.open(os.path.join(TEX_DIR, "stucco_albedo.png")).convert("RGB"), dtype=np.float32) / 255.0
    if cliff_src.shape[0] != size:
        cliff_src = np.asarray(Image.fromarray((cliff_src * 255).astype(np.uint8)).resize((size, size)), dtype=np.float32) / 255.0
    if stucco_src.shape[0] != size:
        stucco_src = np.asarray(Image.fromarray((stucco_src * 255).astype(np.uint8)).resize((size, size)), dtype=np.float32) / 255.0

    def stone_lum_detail(src):
        lum = 0.299 * src[:, :, 0] + 0.587 * src[:, :, 1] + 0.114 * src[:, :, 2]
        blur = np.asarray(Image.fromarray((np.clip(lum, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=22)), dtype=np.float32) / 255.0
        detail = np.clip(0.86 + (lum - blur) * 1.15, 0.66, 1.06)
        return detail

    det_m = stone_lum_detail(stucco_src)
    det_s = stone_lum_detail(cliff_src)

    # Build weighted toroidal seeds for genuine mixed LARGE, MEDIUM & SMALL flagstones
    seeds = []  # (x, y, power_weight_sq)
    # 7 large megalithic stones (well separated across torus)
    for _ in range(8):
        for attempt in range(40):
            sx, sy = float(rng.uniform(0, size)), float(rng.uniform(0, size))
            ok = True
            for px, py, _ in seeds:
                dx = min(abs(sx - px), size - abs(sx - px))
                dy = min(abs(sy - py), size - abs(sy - py))
                if math.hypot(dx, dy) < 225.0:
                    ok = False
                    break
            if ok or attempt == 39:
                seeds.append((sx, sy, float(rng.uniform(118.0, 148.0)) ** 2))
                break

    # 15 medium stones
    for _ in range(15):
        for attempt in range(40):
            sx, sy = float(rng.uniform(0, size)), float(rng.uniform(0, size))
            ok = True
            for px, py, pw in seeds:
                dx = min(abs(sx - px), size - abs(sx - px))
                dy = min(abs(sy - py), size - abs(sy - py))
                min_d = 155.0 if pw > 9000 else 110.0
                if math.hypot(dx, dy) < min_d:
                    ok = False
                    break
            if ok or attempt == 39:
                seeds.append((sx, sy, float(rng.uniform(52.0, 78.0)) ** 2))
                break

    # 18 small wedge & corner infill stones
    for _ in range(18):
        for attempt in range(40):
            sx, sy = float(rng.uniform(0, size)), float(rng.uniform(0, size))
            ok = True
            for px, py, pw in seeds:
                dx = min(abs(sx - px), size - abs(sx - px))
                dy = min(abs(sy - py), size - abs(sy - py))
                min_d = 108.0 if pw > 9000 else (76.0 if pw > 2000 else 58.0)
                if math.hypot(dx, dy) < min_d:
                    ok = False
                    break
            if ok or attempt == 39:
                seeds.append((sx, sy, float(rng.uniform(0.0, 22.0)) ** 2))
                break

    # Toroidally warped coordinate grid so boundaries are organically wavy & hand-chipped
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    tau = 2.0 * math.pi / size
    wx = (
        5.5 * np.sin(xx * tau * 3.0 + yy * tau * 2.0 + 0.5)
        + 2.8 * np.cos(xx * tau * 8.0 - yy * tau * 6.0 + 1.4)
        + 1.6 * np.sin(xx * tau * 19.0 + yy * tau * 15.0)
    )
    wy = (
        5.5 * np.cos(xx * tau * 2.0 - yy * tau * 3.0 + 1.1)
        + 2.8 * np.sin(xx * tau * 6.0 + yy * tau * 9.0 + 2.2)
        + 1.6 * np.cos(xx * tau * 16.0 - yy * tau * 18.0)
    )
    qx = (xx + wx) % size
    qy = (yy + wy) % size

    # Exact weighted Power-Voronoi best1 & best2 scores -> clean boundary distance in pixels
    n_seeds = len(seeds)
    best1_val = np.full((size, size), 1e15, dtype=np.float32)
    best2_val = np.full((size, size), 1e15, dtype=np.float32)
    best1_id = np.zeros((size, size), dtype=np.int32)
    best1_xy = np.zeros((size, size, 2), dtype=np.float32)
    best2_xy = np.zeros((size, size, 2), dtype=np.float32)

    for sid, (sx, sy, pw) in enumerate(seeds):
        # Shortest signed toroidal delta
        dx = ((qx - sx + size * 0.5) % size) - size * 0.5
        dy = ((qy - sy + size * 0.5) % size) - size * 0.5
        val = dx * dx + dy * dy - pw

        mask1 = val < best1_val
        # Old best1 becomes candidate for best2
        push_to_2 = mask1 & (best1_val < best2_val)
        best2_val = np.where(push_to_2, best1_val, best2_val)
        best2_xy[:, :, 0] = np.where(push_to_2, best1_xy[:, :, 0], best2_xy[:, :, 0])
        best2_xy[:, :, 1] = np.where(push_to_2, best1_xy[:, :, 1], best2_xy[:, :, 1])

        best1_val = np.where(mask1, val, best1_val)
        best1_id = np.where(mask1, sid, best1_id)
        best1_xy[:, :, 0] = np.where(mask1, qx - dx, best1_xy[:, :, 0])
        best1_xy[:, :, 1] = np.where(mask1, qy - dy, best1_xy[:, :, 1])

        mask2 = (~mask1) & (val < best2_val)
        best2_val = np.where(mask2, val, best2_val)
        best2_xy[:, :, 0] = np.where(mask2, qx - dx, best2_xy[:, :, 0])
        best2_xy[:, :, 1] = np.where(mask2, qy - dy, best2_xy[:, :, 1])

    sep = np.maximum(6.0, np.hypot(best2_xy[:, :, 0] - best1_xy[:, :, 0], best2_xy[:, :, 1] - best1_xy[:, :, 1]))
    edge_dist = np.maximum(0.0, (best2_val - best1_val) / (2.0 * sep))

    # Color & mineral grain per stone
    albedo = np.zeros((size, size, 3), dtype=np.float32)
    height = np.zeros((size, size), dtype=np.float32)

    # Palettes of classical Attica limestone, weathered Pentelic marble, warm travertine & grey slate
    stone_palettes = [
        (0.76, 0.72, 0.64),
        (0.69, 0.65, 0.58),
        (0.73, 0.66, 0.54),
        (0.63, 0.61, 0.57),
        (0.79, 0.75, 0.68),
        (0.66, 0.60, 0.51),
    ]

    for sid in range(n_seeds):
        m = best1_id == sid
        if not np.any(m):
            continue
        ox = int(rng.integers(0, size))
        oy = int(rng.integers(0, size))
        src_det = det_m if (sid % 2 == 0) else det_s
        rolled = np.roll(np.roll(src_det, oy, axis=0), ox, axis=1)
        if sid % 4 == 1:
            rolled = np.transpose(rolled)
        elif sid % 4 == 2:
            rolled = np.flipud(rolled)

        base_col = stone_palettes[int(rng.integers(0, len(stone_palettes)))]
        bright = float(rng.uniform(0.90, 1.08))
        stone_h_off = float(rng.uniform(0.72, 0.90))

        for c in range(3):
            albedo[:, :, c] = np.where(m, rolled * base_col[c] * bright, albedo[:, :, c])
        height = np.where(m, stone_h_off + (rolled - 0.85) * 0.35, height)

    # Crisp recessed sandy-earth mortar joints + chiseled stone bevel
    mortar_w = 2.8 + 1.1 * np.sin(xx * tau * 11.0 + yy * tau * 9.0)
    bevel_t = np.clip((edge_dist - mortar_w) / 7.5, 0.0, 1.0)
    bevel_s = bevel_t * bevel_t * (3.0 - 2.0 * bevel_t)

    # Fine sandy mortar grain
    mortar_tex = np.roll(det_s, 173, axis=0) * 0.44
    mortar_col = np.stack([
        mortar_tex * 0.94,
        mortar_tex * 0.89,
        mortar_tex * 0.74,
    ], axis=-1)
    # Mild dust weathering beside stone joints
    joint_dust = np.clip((edge_dist - mortar_w) / 14.0, 0.0, 1.0)
    albedo = albedo * (0.82 + 0.18 * joint_dust[:, :, None])
    albedo = mortar_col * (1.0 - bevel_s[:, :, None]) + albedo * bevel_s[:, :, None]

    height = 0.08 * (1.0 - bevel_s) + np.clip(height, 0.2, 1.0) * bevel_s

    # Scharr normal map on continuous toroidal canvas
    p_l = np.roll(height, 1, axis=1)
    p_r = np.roll(height, -1, axis=1)
    p_u = np.roll(height, 1, axis=0)
    p_d = np.roll(height, -1, axis=0)
    p_lu = np.roll(p_u, 1, axis=1)
    p_ru = np.roll(p_u, -1, axis=1)
    p_ld = np.roll(p_d, 1, axis=1)
    p_rd = np.roll(p_d, -1, axis=1)

    dx_g = ((3.0 * p_ru + 10.0 * p_r + 3.0 * p_rd) - (3.0 * p_lu + 10.0 * p_l + 3.0 * p_ld)) / 16.0
    dy_g = ((3.0 * p_ld + 10.0 * p_d + 3.0 * p_rd) - (3.0 * p_lu + 10.0 * p_u + 3.0 * p_ru)) / 16.0

    norm_str = 14.0
    nx = -dx_g * norm_str
    ny = -dy_g * norm_str
    nz = np.ones_like(nx)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_l
    ny *= inv_l
    nz *= inv_l

    normal_u8 = np.stack([
        np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255),
    ], axis=-1).astype(np.uint8)

    ao = np.clip(0.32 + 0.68 * bevel_s * (0.86 + 0.14 * det_m), 0.28, 1.0)
    rough = np.clip(0.95 * (1.0 - bevel_s) + (0.64 + (1.0 - det_m) * 0.25) * bevel_s, 0.35, 0.97)
    arm_u8 = np.stack([
        (ao * 255.0).astype(np.uint8),
        (rough * 255.0).astype(np.uint8),
        (np.clip(height, 0.0, 1.0) * 255.0).astype(np.uint8),
    ], axis=-1)

    albedo_u8 = np.clip(albedo * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(albedo_u8, "RGB").save(os.path.join(TEX_DIR, "paving_albedo.png"))
    Image.fromarray(normal_u8, "RGB").save(os.path.join(TEX_DIR, "paving_normal.png"))
    Image.fromarray(arm_u8, "RGB").save(os.path.join(TEX_DIR, "paving_arm.png"))
    print(f"Generated multi-size irregular flagstone PBR maps ({n_seeds} varied stones) in {TEX_DIR}")


if __name__ == "__main__":
    generate_historical_flagstone_pbr()
