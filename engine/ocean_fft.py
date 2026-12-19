"""
Phillips 2D-FFT Ocean Spectrum & Seamless Periodic Voronoi Sea-Foam Texture Generator.
Bakes once to assets/cache/ocean_fft_v1.npz (~90ms) and reloads in <2ms on subsequent runs.
RGBA8 channels:
  R, G: Normalized spectral surface slopes (dh/dx, dh/dz) mapped [-1, 1] -> [0, 255]
  B   : Normalized continuous Phillips wave crest height [0, 255]
  A   : Seamless periodic multi-scale Voronoi honeycomb foam-lace web [0, 255]
"""
from __future__ import annotations

import math
import os
import numpy as np


def _tiled_voronoi_lace(size: int, grid_n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = (np.mgrid[0:grid_n, 0:grid_n].astype(np.float32) + rng.uniform(0.12, 0.88, (2, grid_n, grid_n)).astype(np.float32)) / float(grid_n)
    pts_x = pts[0]
    pts_y = pts[1]

    lin = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    gy, gx = np.meshgrid(lin, lin, indexing="ij")

    cx = np.floor(gx * grid_n).astype(np.int32) % grid_n
    cy = np.floor(gy * grid_n).astype(np.int32) % grid_n

    d1 = np.full((size, size), 10.0, dtype=np.float32)
    d2 = np.full((size, size), 10.0, dtype=np.float32)

    for ox in (-1, 0, 1):
        nx = (cx + ox) % grid_n
        for oy in (-1, 0, 1):
            ny = (cy + oy) % grid_n
            px = pts_x[ny, nx]
            py = pts_y[ny, nx]
            dx = ((px - gx + 0.5) % 1.0) - 0.5
            dy = ((py - gy + 0.5) % 1.0) - 0.5
            dist = np.sqrt(dx * dx + dy * dy)
            mask1 = dist < d1
            d2 = np.where(mask1, d1, np.minimum(d2, dist))
            d1 = np.where(mask1, dist, d1)

    edge = (d2 - d1) * float(grid_n)
    t = np.clip((edge - 0.04) / (0.28 - 0.04), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return 1.0 - smooth


def _bake_ocean_fft_rgba(size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(2026)
    l_dom = 64.0
    freq = np.fft.fftfreq(size, d=l_dom / float(size)).astype(np.float64) * (2.0 * math.pi)
    kz, kx = np.meshgrid(freq, freq, indexing="ij")
    k2 = kx * kx + kz * kz
    k = np.sqrt(np.maximum(k2, 1e-8))

    # Aegean Meltemi directional Phillips spectrum (non-axis-aligned, broad natural spread)
    wx, wz = math.cos(0.46), -math.sin(0.46)
    k_dot_w = (kx / k) * wx + (kz / k) * wz
    dir_spread = (k_dot_w * k_dot_w) * 0.82 + 0.18
    l_wind = 26.0
    l_small = 0.09
    phil = np.exp(-1.0 / np.maximum(k2 * (l_wind * l_wind), 1e-6)) / np.maximum(k2 * k2, 1e-8)
    phil *= dir_spread * np.exp(-k2 * (l_small * l_small))
    phil[0, 0] = 0.0

    g_re = rng.standard_normal((size, size))
    g_im = rng.standard_normal((size, size))
    h_spec = np.sqrt(phil * 0.5) * (g_re + 1j * g_im)

    h = np.fft.ifft2(h_spec).real.astype(np.float32)
    dh_dx = np.fft.ifft2(1j * kx * h_spec).real.astype(np.float32)
    dh_dz = np.fft.ifft2(1j * kz * h_spec).real.astype(np.float32)

    slope_scale = float(max(1e-5, np.percentile(np.hypot(dh_dx, dh_dz), 99.6) * 1.15))
    nx_u8 = np.clip((dh_dx / slope_scale) * 0.5 + 0.5, 0.0, 1.0)
    nz_u8 = np.clip((dh_dz / slope_scale) * 0.5 + 0.5, 0.0, 1.0)

    h_lo, h_hi = np.percentile(h, [0.5, 99.5])
    h_u8 = np.clip((h - h_lo) / max(1e-5, h_hi - h_lo), 0.0, 1.0)

    lace_coarse = _tiled_voronoi_lace(size, 14, seed=41)
    lace_fine = _tiled_voronoi_lace(size, 26, seed=97)
    lace_u8 = np.clip(lace_coarse * 0.65 + lace_fine * 0.55, 0.0, 1.0)

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[:, :, 0] = (nx_u8 * 255.0).astype(np.uint8)
    rgba[:, :, 1] = (nz_u8 * 255.0).astype(np.uint8)
    rgba[:, :, 2] = (h_u8 * 255.0).astype(np.uint8)
    rgba[:, :, 3] = (lace_u8 * 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgba)


def get_ocean_fft_rgba(cache_dir: str, size: int = 256) -> np.ndarray:
    """Return cached (size, size, 4) uint8 Phillips FFT ocean normal/crest/Voronoi-foam atlas."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"ocean_fft_v1_{size}.npz")
    if os.path.isfile(cache_path):
        try:
            with np.load(cache_path, allow_pickle=False) as d:
                arr = d["rgba"]
                if arr.shape == (size, size, 4) and arr.dtype == np.uint8:
                    return np.ascontiguousarray(arr)
        except Exception:
            pass
    rgba = _bake_ocean_fft_rgba(size=size)
    np.savez(cache_path, rgba=rgba)
    return rgba
