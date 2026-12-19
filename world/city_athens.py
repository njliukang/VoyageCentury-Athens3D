import math
import numpy as np

from engine.math3d import model_trs
from engine.renderer import AthensGLRenderer
from world.glb_loader import load_baked_statue, load_baked_tree
from world.scene_cache import build_or_load_athens_world, make_dynamic_fleet_fn
from world.geometry import (
    MaterialBuckets,
    _add_arched_doorway,
    _add_catenary_rope,
    _add_coiled_rope,
    _add_detailed_naval_cannon,
    _add_detailed_window,
    _add_straight_rope,
    _make_uv_ellipsoid_verts,
    _transform_verts,
    make_aged_plaka_house_template,
    make_amphora_barrel_cluster_template,
    make_ancient_ruin_colonnade_template,
    make_arched_wall_verts,
    make_arc_step_verts,
    make_bakery_oven_template,
    make_bathhouse_hammam_template,
    make_blacksmith_forge_template,
    make_box_verts,
    make_byzantine_church_template,
    make_caravanserai_inn_template,
    make_cargo_barge_template,
    make_civic_hall_template,
    make_classical_tripod_brazier_template,
    make_coastal_trawler_template,
    make_courtyard_villa_template,
    make_covered_bazaar_template,
    make_cycladic_dome_villa_template,
    make_cycladic_stepped_house_template,
    make_cylinder_verts,
    make_fishing_dory_template,
    make_fluted_doric_column,
    make_galleon_ship_template,
    make_harbor_warehouse_template,
    make_kaiki_fishing_boat_template,
    make_karst_crag_template,
    make_lathe_verts,
    make_mediterranean_house_template,
    make_oil_street_lantern_template,
    make_palaestra_gymnasium_template,
    make_pottery_kiln_template,
    make_public_latrine_template,
    make_quad_verts,
    make_sculpted_rock_verts,
    make_splash_ring_verts,
    make_stone_tower_house_template,
    make_stone_well_template,
    make_tall_townhouse_template,
    make_terracotta_tavern_template,
    make_triangular_prism_verts,
    make_watchtower_template,
    make_water_disk_verts,
    make_water_jet_tube_verts,
    make_water_rect_verts,
    make_weathered_stone_slab_verts,
    make_wooden_cart_template,
)


def acropolis_terrain_height(x: float, z: float) -> float:
    """
    Continuous, zero-clipping terrain height across the 1440x920m Attica Basin:
    - Open Aegean Bay (z >= 109): drops cleanly down to -6.5m seabed.
    - Grand Twin-Basin Harbor Quay (|x| <= 168, z in [72, 108]): below y = 3.2m seawall deck with C1 skirts.
    - Agora Plaza Core (|x| <= 108, z in [-24, 50]): cleanly under y = 12.0m flagstone deck with C1 skirts.
    - Sacred Way, Odeon (+58,-44), Athena Nike (-34,-62), Acropolis Plateau (|x|<=68.5, z in [-197,-75.5]).
    - Western Sacred Hill (Agoraios Kolonos at -132, -32): y = 24.8m plateau for Temple of Hephaestus.
    - Broad Habitable Rear Valley (z in [-420, -218], |x| <= 340): gentle 15..34m urban basin.
    - Mount Lycabettus Peak (+245, -455 -> 152m) & Hymettus / Pentelicus coastal mountain ranges.
    """
    def _smooth(u: float) -> float:
        u = max(0.0, min(1.0, u))
        return u * u * (3.0 - 2.0 * u)

    coast_z = 109.0 + max(0.0, abs(x) - 188.0) * 0.08
    if z >= coast_z:
        sea_drop = min(1.0, (z - coast_z) / 14.0)
        return -6.5 * sea_drop

    # Smooth transition to coastline on south edges
    south_coast = max(0.0, min(1.0, (coast_z - z) / 48.0))

    # Continuous Outer Urban Valley & Mountain Ranges (north urban basin expanded to z=-474 west of Lycabettus)
    bay_dist = max(0.0, abs(x) - 275.0)
    n_limit = -474.0 + 59.0 * _smooth((x - 85.0) / 55.0)
    north_dist = max(0.0, n_limit - z)
    t_mid = _smooth((z + 235.0) / 50.0)
    t_harbor_z = _smooth((76.0 - z) / 40.0)
    mid_slope = max(0.0, abs(x) - 115.0) * (0.35 + 0.65 * t_mid) * (0.45 + 0.55 * t_harbor_z)

    valley_base = 12.2 + min(18.0, mid_slope * 0.125)
    if z < -205.0:
        val_t = _smooth((-205.0 - z) / 42.0)
        rear_rolling = 16.5 + (-210.0 - max(n_limit, z)) * 0.042 + max(0.0, abs(x) - 140.0) * 0.048
        valley_base = valley_base * (1.0 - val_t) + rear_rolling * val_t

    ridge_boost = bay_dist * 0.24 + north_dist * 0.36
    wave = (
        math.sin(x * 0.015 + z * 0.017) * 15.0
        + math.cos(x * 0.036 - z * 0.029) * 8.0
        + math.sin(x * 0.080 + z * 0.070) * 2.8
    )
    mountain_mask = min(1.0, max(bay_dist, north_dist) / 85.0)
    gentle_undulation = math.sin(x * 0.024 + z * 0.021) * 2.2
    h = (valley_base + gentle_undulation + (ridge_boost + wave) * mountain_mask) * south_coast - (1.0 - south_coast) * 6.5

    # Smooth C1 Harbor Basin + Front Agora-Harbor Ramp + Agora Plateau (zero lateral shelf cliffs!)
    dx_harb = max(0.0, abs(x) - 168.0) / 52.0
    dz_harb = max(0.0, 74.0 - z) / 42.0
    w_harb = _smooth(1.0 - math.hypot(dx_harb, dz_harb))
    h_harb_slope = 2.2 + _smooth((74.0 - z) / 38.0) * 9.2
    h = h * (1.0 - w_harb) + h_harb_slope * w_harb

    dx_ag = max(0.0, abs(x) - 106.0) / 26.0
    dz_ag_f = max(0.0, z - 50.0) / 20.0
    dz_ag_b = max(0.0, -24.0 - z) / 18.0
    w_ag = _smooth(1.0 - math.hypot(dx_ag, max(dz_ag_f, dz_ag_b)))
    h = h * (1.0 - w_ag) + 9.5 * w_ag

    # Sacred Way cutout (|x| <= 14.5, z in [-78, -24]) with soft 7m side blend
    if abs(x) <= 21.5 and -78.0 <= z <= -24.0:
        w_sw = 1.0 if abs(x) <= 14.5 else _smooth((21.5 - abs(x)) / 7.0)
        st = max(0.0, min(1.0, (-24.0 - z) / 52.0))
        h_sw = 12.0 + st * 34.0 - 2.4
        h = h * (1.0 - w_sw) + h_sw * w_sw

    # Odeon Amphitheater cutout (x=58, z=-44) with C1 rim fade
    d_ode = math.hypot(x - 58.0, z + 44.0)
    if d_ode < 31.0 and z > -75.0:
        w_ode = _smooth((31.0 - d_ode) / 7.0)
        h = h * (1.0 - w_ode) + 10.2 * w_ode

    # Theater of Dionysus SE Acropolis Slope Terrace (x=100, z=-112), stopping cleanly before x=126 avenue
    d_dio = math.hypot(x - 100.0, z + 112.0)
    if d_dio < 28.0 and 74.0 < x < 123.0:
        w_dio = _smooth((28.0 - d_dio) / 8.0) * _smooth((123.0 - x) / 6.0) * _smooth((x - 74.0) / 4.0)
        h = h * (1.0 - w_dio) + 12.2 * w_dio

    # Temple of Athena Nike Bastion cutout (-42..-24, -76..-52) blended
    if -44.0 <= x <= -22.0 and -78.0 <= z <= -50.0:
        h = 30.0

    # Acropolis Summit plateau floor (|x|<=68.5, z in [-197,-75.5]) + rear descent finished cleanly by z=-217
    if abs(x) <= 68.5 and -197.0 <= z <= -75.5:
        h = 42.5
    elif abs(x) <= 86.0 and -218.0 <= z < -24.0:
        lat_w = 1.0 if abs(x) <= 68.5 else _smooth(1.0 - (abs(x) - 68.5) / 17.5)
        if z < -197.0:
            drop = _smooth((-197.0 - z) / 20.5)
            h_acr = 42.5 * (1.0 - drop) + h * drop
        else:
            rise = max(0.0, min(1.0, (-24.0 - z) / 50.0))
            h_acr = 10.5 + (rise ** 0.75) * 32.5
            if abs(x) > 64.0:
                h_acr -= (abs(x) - 64.0) * 1.15
            crag = math.sin(x * 0.14 + z * 0.12) * 1.8 + math.cos(x * 0.31 - z * 0.25) * 0.9
            h_acr = max(4.0, min(43.8, h_acr + crag))
        h = h * (1.0 - lat_w) + h_acr * lat_w

    # Western Sacred Hill (Agoraios Kolonos plateau at -132, -32 -> y=24.8m)
    d_heph = math.hypot(x + 132.0, z + 32.0)
    if d_heph < 48.0:
        blend = 1.0 if d_heph <= 23.0 else _smooth(1.0 - (d_heph - 23.0) / 25.0)
        h = h * (1.0 - blend) + 24.8 * blend

    # Iconic Conical Mount Lycabettus Peak (+245, -455 -> 152m peak) with smooth zero-step C1 foot blend
    d_lyc = math.hypot(x - 245.0, z + 455.0)
    if d_lyc < 200.0:
        edge_fade = _smooth((200.0 - d_lyc) / 60.0)
        r_eff = max(11.0, d_lyc)
        lyc_profile = 24.0 + 128.0 * math.exp(-((r_eff / 88.0) ** 2))
        w_lyc = edge_fade * edge_fade
        h = h * (1.0 - w_lyc) + max(h, lyc_profile) * w_lyc

    # Southwest Philopappos Limestone Crest (-282, +18 -> y=42m summit terrace) with smooth C1 blend
    d_phil = math.hypot(x + 282.0, z - 18.0)
    if d_phil < 72.0 and z < coast_z - 12.0:
        phil_edge = _smooth((72.0 - d_phil) / 20.0)
        phil_h = 42.0 if d_phil <= 13.0 else 42.0 * math.exp(-(((d_phil - 13.0) / 34.0) ** 2))
        if d_phil < 36.0:
            blend_p = _smooth(1.0 - max(0.0, (d_phil - 13.0) / 23.0))
            h = h * (1.0 - blend_p) + 42.0 * blend_p
        else:
            h = h * (1.0 - phil_edge) + max(h, phil_h) * phil_edge

    # Temple of Olympian Zeus (Olympieion) Raised Plateau (192, -24 -> y=16.5m flat core with gentle 36m skirt)
    dx_oly = max(0.0, abs(x - 192.0) - 44.0)
    dz_oly = max(0.0, abs(z + 24.0) - 30.0)
    d_oly = math.hypot(dx_oly, dz_oly)
    if d_oly < 36.0:
        blend_o = _smooth(1.0 - d_oly / 36.0)
        h = h * (1.0 - blend_o) + 16.5 * blend_o

    # Panathenaic Marble Stadium (Kallimarmaro) Eastern Valley Track & Bowl (242, -148 -> y=20.5m)
    dx_st = max(0.0, abs(x - 242.0) - 26.0)
    dz_st = max(0.0, abs(z + 148.0) - 52.0)
    d_st = math.hypot(dx_st, dz_st)
    if d_st < 30.0:
        blend_s = _smooth(1.0 - d_st / 30.0)
        h = h * (1.0 - blend_s) + 20.5 * blend_s

    return max(-6.5, min(175.0, h))


def get_walk_height(x: float, z: float) -> float:
    """Walkable ground elevation across piers, agora, Sacred Way, Acropolis, Olympieion, Stadium & outer city."""
    if 111.0 <= z <= 141.0 and (abs(x) <= 8.5 or abs(x + 95.0) <= 8.5 or abs(x - 43.0) <= 9.5 or abs(x - 110.0) <= 8.5):
        return 3.3
    if abs(x) <= 172.0 and 72.0 <= z <= 109.0:
        return 3.2
    if abs(x) <= 20.0 and 50.0 < z < 72.0:
        return 3.2 + ((72.0 - z) / 22.0) * 8.8
    if abs(x) <= 115.0 and -24.0 <= z <= 50.0:
        return 12.0
    if abs(x) <= 14.0 and -76.0 < z < -24.0:
        return 12.0 + ((-24.0 - z) / 52.0) * 34.0
    if abs(x) <= 68.0 and -196.0 <= z <= -76.0:
        return 46.0
    if abs(x - 192.0) <= 42.0 and abs(z + 24.0) <= 26.0:
        return 18.0
    if abs(x - 242.0) <= 15.0 and -192.0 <= z <= -94.0:
        return 21.5
    return max(1.8, acropolis_terrain_height(x, z))


def build_terrain_verts(
    x0: float,
    x1: float,
    z0: float,
    z1: float,
    nx: int,
    nz: int,
    uv_scale: float = 0.042,
) -> np.ndarray:
    xs = np.linspace(x0, x1, nx + 1, dtype=np.float32)
    zs = np.linspace(z0, z1, nz + 1, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)
    gy = np.zeros_like(gx)
    for j in range(nz + 1):
        for i in range(nx + 1):
            gy[j, i] = acropolis_terrain_height(float(gx[j, i]), float(gz[j, i]))

    dx = (x1 - x0) / nx
    dz = (z1 - z0) / nz
    hy_x = np.gradient(gy, dx, axis=1)
    hy_z = np.gradient(gy, dz, axis=0)
    norm_x = -hy_x
    norm_y = np.ones_like(gy)
    norm_z = -hy_z
    n_len = np.sqrt(norm_x ** 2 + norm_y ** 2 + norm_z ** 2) + 1e-6
    norm_x /= n_len
    norm_y /= n_len
    norm_z /= n_len

    slope = 1.0 - norm_y
    n_pat = 0.5 + 0.5 * np.sin(gx * 0.045 + gz * 0.038) * np.cos(gx * 0.024 - gz * 0.035)
    strata = 0.88 + 0.14 * np.sin(gy * 0.65 + gx * 0.035)
    scrub = np.clip((1.0 - slope * 1.65) * (0.42 + 0.58 * n_pat) * np.clip((gy - 3.2) / 9.0, 0.0, 1.0), 0.0, 0.90)
    # Denser lush Mediterranean maquis turf & pine needle humus across mid/mountain slopes (22..118m)
    mtn_green = np.clip((gy - 20.0) / 24.0, 0.0, 1.0) * np.clip((125.0 - gy) / 20.0, 0.0, 1.0) * (1.0 - slope * 1.45)
    scrub = np.clip(scrub + mtn_green * 0.35, 0.0, 0.92)

    rock_r = 0.60 * strata
    rock_g = 0.53 * strata
    rock_b = 0.44 * strata

    col_r = rock_r * (1.0 - scrub) + 0.19 * scrub
    col_g = rock_g * (1.0 - scrub) + 0.28 * scrub
    col_b = rock_b * (1.0 - scrub) + 0.15 * scrub
    wet = np.clip((2.5 - gy) / 3.8, 0.0, 0.62)
    col_r *= (1.0 - wet * 0.68)
    col_g *= (1.0 - wet * 0.62)
    col_b *= (1.0 - wet * 0.65)

    u = gx * uv_scale
    v = gz * uv_scale

    grid = np.stack([gx, gy, gz, norm_x, norm_y, norm_z, u, v, col_r, col_g, col_b], axis=-1)
    v00 = grid[:-1, :-1].reshape(-1, 11)
    v10 = grid[:-1, 1:].reshape(-1, 11)
    v01 = grid[1:, :-1].reshape(-1, 11)
    v11 = grid[1:, 1:].reshape(-1, 11)
    tris = np.empty((len(v00) * 6, 11), dtype=np.float32)
    tris[0::6] = v00
    tris[1::6] = v01
    tris[2::6] = v11
    tris[3::6] = v00
    tris[4::6] = v11
    tris[5::6] = v10
    return tris


def build_water_grid_verts() -> np.ndarray:
    """
    Single seamless rectilinear non-uniform coastal ocean mesh (~36k tris, 100% shared vertices):
    - ~4.3m surf resolution through harbor & z=340m paired with Phillips 2D-FFT ocean texture
    """
    xs = np.concatenate([
        np.linspace(-1800.0, -240.0, 20, endpoint=False, dtype=np.float32),
        np.linspace(-240.0, 240.0, 110, endpoint=False, dtype=np.float32),
        np.linspace(240.0, 1800.0, 20, dtype=np.float32),
    ])
    zs = np.concatenate([
        np.linspace(-200.0, 90.0, 12, endpoint=False, dtype=np.float32),
        np.linspace(90.0, 340.0, 76, endpoint=False, dtype=np.float32),
        np.linspace(340.0, 720.0, 32, endpoint=False, dtype=np.float32),
        np.linspace(720.0, 2600.0, 24, dtype=np.float32),
    ])
    gx, gz = np.meshgrid(xs, zs)
    gy = np.zeros_like(gx)
    grid = np.stack([gx, gy, gz], axis=-1)
    v00 = grid[:-1, :-1].reshape(-1, 3)
    v10 = grid[:-1, 1:].reshape(-1, 3)
    v01 = grid[1:, :-1].reshape(-1, 3)
    v11 = grid[1:, 1:].reshape(-1, 3)
    tris = np.empty((len(v00) * 6, 3), dtype=np.float32)
    tris[0::6] = v00
    tris[1::6] = v01
    tris[2::6] = v11
    tris[3::6] = v00
    tris[4::6] = v11
    tris[5::6] = v10
    return tris


def _build_athens_world_uncached(renderer):
    b = MaterialBuckets()
    wave_splashes: list[list[float]] = []
    fire_emitters: list[list[float]] = []
    fountain_verts_list: list[np.ndarray] = []
    rng_fx = np.random.default_rng(7701)

    def add_splash(ox: float, oy: float, oz: float, nx: float, ny: float, nz: float,
                   h_sc: float, w_sc: float, period: float = 2.6, phase: float | None = None):
        ph = float(rng_fx.random()) if phase is None else float(phase)
        nl = math.hypot(nx, ny, nz) + 1e-6
        wave_splashes.append([ox, oy, oz, nx / nl, ny / nl, nz / nl, ph, period, h_sc, w_sc])

    doric_col_mats = []
    crag_mats = []
    stone_pine_mats = []
    stone_pine_tints = []
    aleppo_pine_mats = []
    aleppo_pine_tints = []
    olive_mats = []
    olive_tints = []
    cypress_mats = []
    cypress_tints = []
    maquis_mats = []
    maquis_tints = []
    far_stone_pine_mats = []
    far_stone_pine_tints = []
    far_aleppo_pine_mats = []
    far_aleppo_pine_tints = []
    far_olive_mats = []
    far_olive_tints = []
    far_cypress_mats = []
    far_cypress_tints = []
    far_maquis_mats = []
    far_maquis_tints = []

    def add_pediment_roof(
        mat_key_roof: str,
        x: float,
        y: float,
        z: float,
        width: float,
        ped_h: float,
        length: float,
        rot_y: float = 0.0,
    ):
        g = MaterialBuckets()
        hw = width * 0.5
        tymp = make_triangular_prism_verts(width - 1.1, ped_h - 0.3, length - 1.5)
        g.add("marble_dark", tymp, model_trs(0.0, 0.15, 0.0))

        for zs in (-1.0, 1.0):
            pz = zs * (length * 0.5 - 0.62)
            # Carved horizontal tympanum floor ledge flush under pediment columns & relief
            g.add("marble", make_box_verts(max(2.0, width - 1.2), 0.24, 0.48), model_trs(0.0, 0.12, pz))
            w_eff = max(1.5, hw - 0.62)
            p_eff = max(0.6, ped_h - 0.24)
            # Full-height engaged fluted marble pediment pilasters reaching 100% flush to raking cornice soffit
            for k in (-3, -2, -1, 0, 1, 2, 3):
                fx = k * (width * 0.105)
                if abs(fx) > w_eff - 0.75:
                    continue
                col_r = 0.24 if k == 0 else 0.19
                cap_w = col_r * 2.5
                h_outer = max(0.32, (1.0 - (abs(fx) + col_r) / w_eff) * p_eff)
                h_inner = max(0.38, (1.0 - max(0.0, abs(fx) - col_r) / w_eff) * p_eff)
                h_mid = 0.5 * (h_outer + h_inner)
                # Base plinth + full-height fluted shaft + moulded Doric capital touching roof soffit
                g.add("marble", make_box_verts(cap_w, 0.16, 0.38), model_trs(fx, 0.28, pz))
                shaft_h = max(0.18, h_mid - 0.26)
                g.add("marble_fluted", make_cylinder_verts(col_r, col_r * 0.90, shaft_h, segs=12, ao_bot=0.72),
                      model_trs(fx, 0.34, pz))
                g.add("marble", make_box_verts(cap_w * 1.06, 0.22, 0.42),
                      model_trs(fx, 0.34 + shaft_h - 0.02, pz))
            # Central sculpted gilded bronze classical sun-shield medallion framed on the central pilaster
            med_r = min(0.88, ped_h * 0.23)
            g.add("bronze", make_cylinder_verts(med_r, med_r, 0.18, segs=18),
                  model_trs(0.0, ped_h * 0.46, pz + zs * 0.22, rx=math.pi * 0.5))
            g.add("gold", make_cylinder_verts(med_r * 0.56, med_r * 0.18, 0.16, segs=12),
                  model_trs(0.0, ped_h * 0.46, pz + zs * 0.30, rx=math.pi * 0.5))

        ov = 0.9
        sl = math.hypot(hw + ov, ped_h)
        ang = math.atan2(ped_h, hw + ov)
        for side in (-1.0, 1.0):
            g.add(mat_key_roof, make_box_verts(sl, 0.35, length + ov * 2),
                  model_trs(side * (hw + ov) * 0.5, ped_h * 0.5, 0.0, rz=-side * ang))
            g.add("marble", make_box_verts(sl + 0.2, 0.32, 0.52),
                  model_trs(side * (hw + ov) * 0.5, ped_h * 0.5 - 0.2, length * 0.5 + ov - 0.26, rz=-side * ang))
            g.add("marble", make_box_verts(sl + 0.2, 0.32, 0.52),
                  model_trs(side * (hw + ov) * 0.5, ped_h * 0.5 - 0.2, -length * 0.5 - ov + 0.26, rz=-side * ang))

        a_sc = min(1.0, max(0.55, width / 18.0))
        palmette = make_lathe_verts([
            (0.24 * a_sc, 0.0), (0.16 * a_sc, 0.25 * a_sc), (0.22 * a_sc, 0.55 * a_sc),
            (0.10 * a_sc, 0.85 * a_sc), (0.02, 1.02 * a_sc),
        ], segs=8)
        for ax, az in [(0.0, length * 0.5 + ov * 0.5), (0.0, -length * 0.5 - ov * 0.5),
                       (-hw - ov * 0.35, length * 0.5 + ov * 0.4), (hw + ov * 0.35, length * 0.5 + ov * 0.4),
                       (-hw - ov * 0.35, -length * 0.5 - ov * 0.4), (hw + ov * 0.35, -length * 0.5 - ov * 0.4)]:
            ay = ped_h if abs(ax) < 0.1 else 0.32
            g.add("marble", palmette, model_trs(ax, ay, az))

        m_roof = model_trs(x, y, z, ry=rot_y)
        for mk, arr in g.build_arrays().items():
            b.add(mk, arr, m_roof)

    # ==================== 1. Attica Metropolis Terrain & Sculpted Aegean Islands ====================
    b.add("cliff", build_terrain_verts(-720.0, 720.0, -680.0, 1080.0, 145, 155, uv_scale=0.042))

    island_registry = []

    def add_organic_island(name: str, cx: float, cz: float, rx: float, max_h: float, rz: float, seed: float):
        nx_i, nz_i = 30, 22
        xs_i = np.linspace(-rx, rx, nx_i + 1, dtype=np.float32)
        zs_i = np.linspace(-rz, rz, nz_i + 1, dtype=np.float32)
        gxi, gzi = np.meshgrid(xs_i, zs_i)
        rr = np.sqrt((gxi / (rx * 0.90)) ** 2 + (gzi / (rz * 0.90)) ** 2)
        falloff = np.clip(1.0 - rr ** 2, 0.0, 1.0) ** 1.48
        ridge = (
            0.64
            + 0.26 * np.sin(gxi * 0.032 + seed) * np.cos(gzi * 0.041 - seed * 0.7)
            + 0.14 * np.cos(gxi * 0.075 - gzi * 0.068 + seed * 1.9)
        )
        # Drop skirt cleanly to -8.5m below the -6.5m Aegean seabed so zero rectangular shallow-water edge appears!
        gyi = -8.5 + (max_h + 8.5) * falloff * np.clip(ridge, 0.25, 1.15)
        hx = np.gradient(gyi, (2.0 * rx) / nx_i, axis=1)
        hz = np.gradient(gyi, (2.0 * rz) / nz_i, axis=0)
        ny = np.ones_like(gyi)
        nl = np.sqrt(hx ** 2 + ny ** 2 + hz ** 2) + 1e-6
        slope_i = 1.0 - ny / nl

        # Rich sunlit Greek island colors: golden cove beaches, wet tidal limestone, terracotta earth & olive-pine macchia!
        n_isl = 0.5 + 0.5 * np.sin(gxi * 0.06 + seed) * np.cos(gzi * 0.05 - seed)
        scrub_i = np.clip((1.0 - slope_i * 1.9) * (0.45 + 0.55 * n_isl) * np.clip((gyi - 2.2) / 6.0, 0.0, 1.0), 0.0, 0.88)
        beach_i = np.clip((1.0 - np.abs(gyi - 1.1) / 1.9), 0.0, 1.0) * np.clip(1.0 - slope_i * 2.5, 0.0, 1.0)
        wet_i = np.clip((0.7 - gyi) / 2.5, 0.0, 0.65)
        rock_col = np.stack([0.62 * np.ones_like(gyi), 0.56 * np.ones_like(gyi), 0.47 * np.ones_like(gyi)], axis=-1)
        col_r = rock_col[..., 0] * (1.0 - scrub_i) + 0.18 * scrub_i
        col_g = rock_col[..., 1] * (1.0 - scrub_i) + 0.29 * scrub_i
        col_b = rock_col[..., 2] * (1.0 - scrub_i) + 0.15 * scrub_i
        col_r = col_r * (1.0 - beach_i * 0.65) + 0.68 * beach_i * 0.65
        col_g = col_g * (1.0 - beach_i * 0.65) + 0.61 * beach_i * 0.65
        col_b = col_b * (1.0 - beach_i * 0.65) + 0.46 * beach_i * 0.65
        col_r *= (1.0 - wet_i * 0.55)
        col_g *= (1.0 - wet_i * 0.52)
        col_b *= (1.0 - wet_i * 0.55)

        grid_i = np.stack([
            gxi + cx, gyi, gzi + cz,
            -hx / nl, ny / nl, -hz / nl,
            gxi * 0.032, gzi * 0.032,
            col_r, col_g, col_b,
        ], axis=-1)
        i00 = grid_i[:-1, :-1].reshape(-1, 11)
        i10 = grid_i[:-1, 1:].reshape(-1, 11)
        i01 = grid_i[1:, :-1].reshape(-1, 11)
        i11 = grid_i[1:, 1:].reshape(-1, 11)
        itr = np.empty((len(i00) * 6, 11), dtype=np.float32)
        itr[0::6] = i00
        itr[1::6] = i01
        itr[2::6] = i11
        itr[3::6] = i00
        itr[4::6] = i11
        itr[5::6] = i10
        b.add("cliff", itr)

        def _eval_h(px: float, pz: float) -> float:
            lx, lz = px - cx, pz - cz
            r2 = (lx / (rx * 0.90)) ** 2 + (lz / (rz * 0.90)) ** 2
            if r2 >= 1.0:
                return -8.5
            fl = max(0.0, 1.0 - r2) ** 1.48
            rg = (
                0.64
                + 0.26 * math.sin(lx * 0.032 + seed) * math.cos(lz * 0.041 - seed * 0.7)
                + 0.14 * math.cos(lx * 0.075 - lz * 0.068 + seed * 1.9)
            )
            return -8.5 + (max_h + 8.5) * fl * max(0.25, min(1.15, rg))

        island_registry.append((name, cx, cz, rx, max_h, rz, _eval_h))

    add_organic_island("west_village", -380.0, 520.0, 145.0, 38.0, 92.0, 1.1)
    add_organic_island("east_monastery", 420.0, 560.0, 165.0, 44.0, 102.0, 2.7)
    add_organic_island("horizon_sacred", 155.0, 880.0, 195.0, 54.0, 120.0, 4.3)
    add_organic_island("west_pine_islet", -235.0, 365.0, 62.0, 17.0, 44.0, 5.4)
    add_organic_island("east_pine_islet", 275.0, 385.0, 68.0, 19.5, 48.0, 6.2)

    # ==================== 2. Grand Twin-Basin Harbor (344m Quay, 4 Piers, Breakwaters & Lighthouse) ====================
    b.add("paving", make_box_verts(344.0, 9.2, 37.0, ao_bot=0.65), model_trs(0.0, -1.4, 90.5))
    b.add("seawall", make_arched_wall_verts(344.0, 8.7, 2.0, 28, 6.2, 4.6), model_trs(0.0, -5.5, 110.0))
    b.add("marble", make_box_verts(345.0, 0.42, 2.4), model_trs(0.0, 3.41, 110.0))

    bx = -160.0
    while bx <= 160.0:
        if abs(bx) > 9.0:
            b.add("iron", make_cylinder_verts(0.34, 0.42, 1.15, segs=10), model_trs(bx, 3.62, 109.8))
            b.add("oak", make_cylinder_verts(0.52, 0.52, 0.22, segs=12), model_trs(bx + 1.3, 3.2, 108.4))
        bx += 18.0

    def add_pier(cx: float, z0: float, pw: float, pd: float):
        cz = z0 + pd * 0.5
        b.add("oak", make_box_verts(pw, 0.48, pd), model_trs(cx, 3.06, cz))
        for px in (cx - pw * 0.44, cx, cx + pw * 0.44):
            sz = z0 + 2.0
            while sz <= z0 + pd - 1.0:
                b.add("oak", make_cylinder_verts(0.32, 0.36, 9.5, segs=8, ao_bot=0.45), model_trs(px, -6.2, sz))
                if sz > z0 + pd * 0.45:
                    add_splash(px, 0.12, sz, 0.0, 0.45, 0.9, 0.52, 1.35, period=float(rng_fx.uniform(2.3, 3.4)))
                sz += pd * 0.32
        for bx_p in (cx - pw * 0.42, cx + pw * 0.42):
            for bz_p in (z0 + 10.0, z0 + pd - 3.0):
                b.add("iron", make_cylinder_verts(0.28, 0.34, 0.95, segs=8), model_trs(bx_p, 3.28, bz_p))
        add_splash(cx, 0.14, z0 + pd + 0.4, 0.0, 0.5, 0.85, 0.72, 1.85, period=2.5)
        add_splash(cx, 0.14, z0 + pd + 0.4, 0.0, 0.5, 0.85, 0.68, 1.75, period=2.9)

    add_pier(-95.0, 111.0, 16.0, 28.0)
    add_pier(0.0, 111.0, 16.0, 30.0)
    add_pier(43.0, 111.0, 18.0, 26.0)
    add_pier(110.0, 111.0, 16.0, 28.0)

    # Gentle harbor quay seawall wave-lap splashes + West/East open sandy-beach curling surf!
    for qx in range(-162, 163, 7):
        add_splash(float(qx), 0.12, 111.3, 0.0, 0.40, 0.90, float(rng_fx.uniform(0.42, 0.72)), float(rng_fx.uniform(1.4, 2.3)), period=float(rng_fx.uniform(2.6, 3.8)))
    for bx_s in list(np.arange(-345.0, -173.0, 4.5)) + list(np.arange(174.0, 360.0, 4.5)):
        cz_shore = 109.0 + max(0.0, abs(float(bx_s)) - 188.0) * 0.08 + 1.0
        add_splash(float(bx_s), 0.15, cz_shore, 0.0, 0.35, -0.94, float(rng_fx.uniform(0.62, 1.15)), float(rng_fx.uniform(3.2, 5.0)), period=float(rng_fx.uniform(2.8, 3.9)))
        add_splash(float(bx_s) + 2.0, 0.12, cz_shore + 1.8, 0.0, 0.30, -0.95, float(rng_fx.uniform(0.45, 0.85)), float(rng_fx.uniform(2.8, 4.2)), period=float(rng_fx.uniform(3.1, 4.3)))

    # 3 Wooden Treadwheel Harbor Cranes with Full Winding Drum, Pulley, Hoist Cable & 4-Strand Crate Slings
    for cr_x, cr_z, cr_ry in [(43.0, 123.0, 0.0), (-95.0, 124.0, 0.3), (-42.0, 105.0, 0.4)]:
        y_cr = 3.30 if cr_z > 110.0 else 3.20
        mc = model_trs(cr_x, y_cr, cr_z, ry=cr_ry)

        def _cpt(x: float, y: float, z: float) -> tuple[float, float, float]:
            v = mc @ np.array([x, y, z, 1.0], dtype=np.float32)
            return (float(v[0]), float(v[1]), float(v[2]))

        # Timber cross-sill base, 4 knee braces & vertical kingpost
        b.add("oak", make_box_verts(3.6, 0.28, 0.45), mc @ model_trs(0.0, 0.14, 0.0))
        b.add("oak", make_box_verts(0.45, 0.28, 3.6), mc @ model_trs(0.0, 0.14, 0.0))
        for br_a in (0.0, math.pi * 0.5, math.pi, -math.pi * 0.5):
            b.add("oak", make_box_verts(0.24, 2.2, 0.24),
                  mc @ model_trs(math.sin(br_a) * 0.72, 1.02, math.cos(br_a) * 0.72, ry=br_a, rx=-0.52))
        b.add("oak", make_cylinder_verts(0.42, 0.34, 9.0, segs=8), mc @ model_trs(0.0, 0.0, 0.0))
        # Treadwheel + horizontal winding drum + wound rope wraps + overhanging jib & pulley sheave
        b.add("oak", make_cylinder_verts(2.0, 2.0, 0.42, segs=16), mc @ model_trs(0.85, 2.85, 0.0, rz=math.pi * 0.5))
        b.add("oak", make_cylinder_verts(0.24, 0.24, 1.35, segs=10), mc @ model_trs(0.95, 2.85, 0.0, rz=math.pi * 0.5))
        b.add("rope", make_cylinder_verts(0.29, 0.29, 0.65, segs=12), mc @ model_trs(0.45, 2.85, 0.0, rz=math.pi * 0.5))
        b.add("oak", make_box_verts(0.38, 0.40, 8.6), mc @ model_trs(0.0, 8.45, 2.85, rx=-0.34))
        b.add("oak", make_box_verts(0.28, 0.28, 4.6), mc @ model_trs(0.0, 6.75, 2.05, rx=-0.78))
        b.add("iron", make_cylinder_verts(0.28, 0.28, 0.16, segs=10), mc @ model_trs(-0.08, 9.75, 6.65, rz=-math.pi * 0.5))
        # Thick visible hemp hoist cable: drum -> upper guide -> tip pulley -> vertical drop -> forged iron hook
        p_drum = _cpt(-0.05, 2.95, 0.24)
        p_guide = _cpt(0.0, 7.80, 0.42)
        p_tip = _cpt(0.0, 9.75, 6.65)
        p_hook = _cpt(0.0, 4.82, 6.65)
        _add_straight_rope(b, p_drum, p_guide, radius=0.064)
        _add_straight_rope(b, p_guide, p_tip, radius=0.064)
        _add_straight_rope(b, p_tip, p_hook, radius=0.068)
        b.add("iron", make_cylinder_verts(0.11, 0.08, 0.36, segs=8), mc @ model_trs(0.0, 4.52, 6.65))
        # 4-strand diagonal rope sling cradling suspended wooden cargo crate cleanly above pier/water
        for sx_c in (-0.82, 0.82):
            for sz_c in (-0.82, 0.82):
                _add_straight_rope(b, _cpt(0.0, 4.58, 6.65), _cpt(sx_c, 3.92, 6.65 + sz_c), radius=0.044)
        b.add("oak", make_box_verts(1.75, 1.55, 1.75), mc @ model_trs(0.0, 3.15, 6.65))
        b.add("rope", make_box_verts(1.82, 0.12, 1.82), mc @ model_trs(0.0, 3.45, 6.65))
        b.add("rope", make_box_verts(1.82, 0.12, 1.82), mc @ model_trs(0.0, 2.75, 6.65))

    # Mooring Hawsers tying Moored Galleons & Harbor Craft directly to Quay/Pier Bollards + Coiled Lines
    moor_pairs = [
        ((-101.72, 3.72, 121.0), (-113.5, 4.10, 127.8), 0.52, 0.074),
        ((-101.72, 3.72, 136.0), (-106.5, 4.25, 129.2), 0.45, 0.074),
        ((-124.0, 3.92, 109.8), (-124.5, 4.05, 125.0), 0.65, 0.072),
        ((-6.72, 3.72, 121.0), (-24.5, 4.05, 127.8), 0.60, 0.074),
        ((-6.72, 3.72, 138.0), (-19.2, 4.25, 129.8), 0.55, 0.074),
        ((50.56, 3.72, 121.0), (59.5, 4.10, 130.5), 0.55, 0.074),
        ((50.56, 3.72, 134.0), (57.2, 4.25, 133.8), 0.42, 0.074),
        ((116.72, 3.72, 121.0), (124.5, 4.05, 129.4), 0.48, 0.074),
        ((116.72, 3.72, 136.0), (120.8, 4.25, 131.0), 0.40, 0.074),
        # Moored Kaiki fishing boats & supply barges tied right to harbor quay & pier bollards
        ((-136.0, 3.92, 109.8), (-136.0, 1.55, 117.6), 0.35, 0.052),
        ((-78.0, 3.92, 109.8), (-78.0, 1.55, 117.6), 0.35, 0.052),
        ((84.0, 3.92, 109.8), (84.0, 1.55, 119.6), 0.38, 0.052),
        ((136.0, 3.92, 109.8), (136.0, 1.55, 117.6), 0.35, 0.052),
        ((-101.72, 3.72, 136.0), (-106.5, 1.55, 138.0), 0.30, 0.050),
        ((50.56, 3.72, 134.0), (53.2, 1.55, 135.8), 0.25, 0.050),
    ]
    for p_b, p_s, sag_m, r_m in moor_pairs:
        _add_catenary_rope(b, p_b, p_s, sag=sag_m, radius=r_m, steps=7)
    for cq_x, cq_y, cq_z in [(-101.72, 3.30, 122.2), (-6.72, 3.30, 122.2), (50.56, 3.30, 122.2), (116.72, 3.30, 122.2), (-78.0, 3.41, 108.6), (84.0, 3.41, 108.6)]:
        _add_coiled_rope(b, cq_x, cq_y, cq_z, outer_r=0.38, tube_r=0.042, turns=2.5)

    # Cargo stacks along extended harbor piers
    amphora_geo = make_lathe_verts([
        (0.08, 0.0), (0.34, 0.30), (0.42, 0.72), (0.16, 1.08), (0.15, 1.32), (0.24, 1.42),
    ], segs=12)
    for ax, ay, az in [(37.0, 3.3, 114.0), (38.2, 3.3, 114.6), (-14.0, 3.2, 104.0), (-96.0, 3.3, 116.0), (112.0, 3.3, 116.0)]:
        b.add("terracotta", amphora_geo, model_trs(ax, ay, az))
        b.add("oak", make_cylinder_verts(0.55, 0.58, 1.35, segs=12), model_trs(ax + 1.4, ay, az + 0.4))

    # Sweeping Outer Harbor Stone Breakwater Moles + Wide Solid Pierhead Bastions + Impact Spray!
    def add_mole(pts: list[tuple[float, float]], width: float):
        for i in range(len(pts) - 1):
            x1, z1 = pts[i]
            x2, z2 = pts[i + 1]
            dx, dz = x2 - x1, z2 - z1
            seg_len = math.hypot(dx, dz)
            ln = seg_len + 2.8
            ang = math.atan2(dx, dz)
            nx_sea = -dz / max(seg_len, 1e-4)
            nz_sea = dx / max(seg_len, 1e-4)
            if nz_sea < 0.0:
                nx_sea, nz_sea = -nx_sea, -nz_sea
            b.add("seawall", make_box_verts(width, 10.6, ln, ao_bot=0.42), model_trs((x1 + x2) * 0.5, -1.1, (z1 + z2) * 0.5, ry=ang))
            b.add("marble", make_box_verts(width + 0.4, 0.4, ln), model_trs((x1 + x2) * 0.5, 4.4, (z1 + z2) * 0.5, ry=ang))
            # Seaward mole seawall crashing surf plumes
            n_sp = max(4, int(seg_len / 4.2))
            for si in range(n_sp):
                st = (si + 0.5) / n_sp
                sx, sz = x1 + dx * st, z1 + dz * st
                wx_s = sx + nx_sea * (width * 0.52 + 0.35)
                wz_s = sz + nz_sea * (width * 0.52 + 0.35)
                add_splash(wx_s, 0.25, wz_s, nx_sea, 0.65, nz_sea, float(rng_fx.uniform(1.35, 2.55)), float(rng_fx.uniform(2.2, 3.6)), period=float(rng_fx.uniform(2.3, 3.3)))
                if si % 2 == 0:
                    add_splash(sx - nx_sea * (width * 0.52), 0.14, sz - nz_sea * (width * 0.52), -nx_sea, 0.45, -nz_sea, 0.65, 1.8, period=float(rng_fx.uniform(2.6, 3.6)))
            # Natural high-detail deep-rooted breakwater boulders guarding seaward toe of mole + boulder surf spray
            rbx = x2 + (-width * 0.62 if x2 < 0 else width * 0.62)
            rbz = z2 + 2.2
            b.add("cliff", make_sculpted_rock_verts(4.2, 3.0, 3.6, subdiv=2, seed=i * 1.9),
                  model_trs(rbx, -0.35, rbz, ry=i * 0.8),
                  tint=(0.62, 0.58, 0.52))
            for bs_i in range(5):
                ba = (bs_i / 5.0) * math.pi * 1.4 - math.pi * 0.7
                bnx, bnz = math.sin(ba), math.cos(ba)
                add_splash(rbx + bnx * 3.1, 0.08, rbz + bnz * 2.8, bnx, 0.55, bnz, float(rng_fx.uniform(0.65, 1.35)), float(rng_fx.uniform(1.8, 3.0)), period=float(rng_fx.uniform(2.1, 3.2)))

    add_mole([(-166.0, 110.0), (-150.0, 144.0), (-118.0, 168.0), (-64.0, 178.0)], 10.5)
    add_mole([(166.0, 110.0), (152.0, 142.0), (118.0, 166.0), (66.0, 176.0)], 10.5)

    # Wide Circular Battered Sea-Fort Pierhead & Venetian Stone Harbor Lighthouse at West Mole Tip (-64, 4.4, 178)
    lx, ly, lz = -64.0, 4.4, 178.0
    b.add("seawall", make_cylinder_verts(12.8, 11.4, 11.4, segs=20), model_trs(lx, -7.0, lz))
    b.add("marble", make_cylinder_verts(11.6, 11.6, 0.42, segs=20), model_trs(lx, ly - 0.15, lz))
    for pa_i in range(22):
        pa = (pa_i / 22.0) * math.pi * 2.0
        pnx, pnz = math.cos(pa), math.sin(pa)
        seaward_mul = 1.25 if pnz > -0.2 else 0.72
        add_splash(lx + pnx * 13.0, 0.08, lz + pnz * 13.0, pnx, 0.55, pnz, float(rng_fx.uniform(0.62, 1.25)) * seaward_mul, float(rng_fx.uniform(1.8, 3.0)) * seaward_mul, period=float(rng_fx.uniform(2.2, 3.3)))
    for k in range(12):
        a = (k / 12.0) * math.pi * 2.0
        # Leave entrance passage facing back toward west breakwater mole (-X)
        if math.cos(a) < -0.70 and abs(math.sin(a)) < 0.55:
            continue
        b.add("seawall", make_box_verts(2.45, 1.05, 0.9), model_trs(lx + math.cos(a) * 10.8, ly + 0.52, lz + math.sin(a) * 10.8, ry=-a + math.pi * 0.5))
    # 4 Harbor-Defense Coastal Bronze Cannons aligned squarely inside open seaward embrasures (between merlons!)
    for m_c in (0, 1, 2, 3):
        a_emb = (m_c + 0.5) * (math.pi * 2.0 / 12.0)
        cx_l, cz_l = lx + math.cos(a_emb) * 8.65, lz + math.sin(a_emb) * 8.65
        _add_detailed_naval_cannon(
            b,
            model_trs(cx_l, ly + 0.27, cz_l, ry=-a_emb + math.pi * 0.5),
            scale=1.0,
            with_tackle=True,
            with_ammo=True,
            parapet_dist=1.85,
            parapet_span=1.42,
        )
    for rk in range(7):
        ra = -0.9 + rk * 0.42
        rbx, rbz = lx + math.cos(ra) * 12.8, lz + math.sin(ra) * 12.8
        b.add("cliff", make_sculpted_rock_verts(3.6, 3.0, 3.0, subdiv=2, seed=rk * 1.3),
              model_trs(rbx, -0.35, rbz, ry=ra), tint=(0.62, 0.58, 0.52))
        for bs_i in range(4):
            ba = ra + (bs_i - 1.5) * 0.45
            add_splash(rbx + math.cos(ba) * 2.9, 0.08, rbz + math.sin(ba) * 2.6, math.cos(ba), 0.58, math.sin(ba), float(rng_fx.uniform(0.70, 1.45)), float(rng_fx.uniform(1.9, 3.1)), period=float(rng_fx.uniform(2.0, 3.1)))
    # Lighthouse sits centered squarely inside the 23m-wide stone pierhead
    b.add("seawall", make_cylinder_verts(5.8, 5.1, 5.6, segs=8), model_trs(lx, ly, lz, ry=math.pi / 8.0))
    _add_arched_doorway(b, lx - 4.92, ly, lz, rot_y=-math.pi * 0.5, w=1.65, h=2.85, door_mat="oak", frame_mat="marble", step=True)
    for wy_l, la_l in [(ly + 7.5, -1.6), (ly + 12.0, -0.4), (ly + 16.5, 0.8), (ly + 21.0, 2.0)]:
        r_l = 4.35 - ((wy_l - ly - 5.6) / 19.5) * 1.45
        _add_detailed_window(b, lx + math.sin(la_l) * r_l, wy_l, lz + math.cos(la_l) * r_l, rot_y=la_l, w=0.62, h=1.22, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    b.add("marble", make_cylinder_verts(4.4, 2.9, 19.5, segs=16), model_trs(lx, ly + 5.6, lz))
    b.add("marble_dark", make_cylinder_verts(3.6, 4.1, 1.4, segs=16), model_trs(lx, ly + 25.1, lz))
    # Venetian Bronze/Iron Beacon Fire-Grate & Live Animated Volumetric Fire inside 8-pillar Lantern Room (NO bulb cylinder!)
    b.add("seawall", make_cylinder_verts(1.35, 1.15, 0.95, segs=12), model_trs(lx, ly + 26.5, lz))
    b.add("bronze", make_lathe_verts([(1.15, 0.0), (1.32, 0.35), (1.42, 0.62), (1.05, 0.62), (0.05, 0.45)], segs=14),
          model_trs(lx, ly + 27.45, lz))
    b.add("flame", _make_uv_ellipsoid_verts(0.88, 0.22, 0.88, segs=12, rings=5),
          model_trs(lx, ly + 27.95, lz), tint=(1.0, 0.48, 0.12))
    for k_f in range(4):
        fire_emitters.append([lx, ly + 27.92, lz, 2.3, 3.1, k_f * 0.25, k_f * (math.pi * 0.25)])
    fire_emitters.append([lx, ly + 28.05, lz, 2.5, 4.2, 0.4, -1.0])
    for lk in range(8):
        la = (lk / 8.0) * math.pi * 2.0
        b.add("iron", make_cylinder_verts(0.10, 0.08, 3.0, segs=6), model_trs(lx + math.cos(la) * 2.2, ly + 26.5, lz + math.sin(la) * 2.2))
    b.add("dome_copper", make_lathe_verts([(2.55, 0.0), (2.4, 0.9), (1.7, 1.9), (0.65, 2.55), (0.05, 2.8)], segs=14), model_trs(lx, ly + 29.3, lz))
    b.add("gold", make_cylinder_verts(0.10, 0.03, 1.2, segs=6), model_trs(lx, ly + 32.1, lz))
    renderer.point_lights.append(((lx, ly + 28.5, lz), (18.0, 12.5, 5.5), 75.0))

    # Wide Circular Battered Sea-Fort Bastion & Coastal Cannon Battery at East Mole Tip (66, 4.4, 176)
    bx_f, by_f, bz_f = 66.0, 4.4, 176.0
    b.add("seawall", make_cylinder_verts(14.0, 12.6, 11.4, segs=22), model_trs(bx_f, -7.0, bz_f))
    b.add("marble", make_cylinder_verts(12.8, 12.8, 0.42, segs=22), model_trs(bx_f, by_f - 0.15, bz_f))
    for pa_i in range(24):
        pa = (pa_i / 24.0) * math.pi * 2.0
        pnx, pnz = math.cos(pa), math.sin(pa)
        seaward_mul = 1.25 if pnz > -0.2 else 0.72
        add_splash(bx_f + pnx * 14.2, 0.08, bz_f + pnz * 14.2, pnx, 0.55, pnz, float(rng_fx.uniform(0.65, 1.30)) * seaward_mul, float(rng_fx.uniform(1.9, 3.2)) * seaward_mul, period=float(rng_fx.uniform(2.2, 3.3)))
    for rk in range(7):
        ra = 1.6 + rk * 0.42
        rbx, rbz = bx_f + math.cos(ra) * 14.0, bz_f + math.sin(ra) * 14.0
        b.add("cliff", make_sculpted_rock_verts(3.6, 3.0, 3.0, subdiv=2, seed=rk * 1.7 + 4.0),
              model_trs(rbx, -0.35, rbz, ry=ra), tint=(0.62, 0.58, 0.52))
        for bs_i in range(4):
            ba = ra + (bs_i - 1.5) * 0.45
            add_splash(rbx + math.cos(ba) * 2.9, 0.08, rbz + math.sin(ba) * 2.6, math.cos(ba), 0.58, math.sin(ba), float(rng_fx.uniform(0.70, 1.45)), float(rng_fx.uniform(1.9, 3.1)), period=float(rng_fx.uniform(2.0, 3.1)))
    # Main Fort Drum centered cleanly inside wide bastion terrace (leaving 4m walkable apron around it!)
    b.add("seawall", make_cylinder_verts(8.8, 8.2, 6.4, segs=16), model_trs(bx_f, by_f, bz_f))
    b.add("paving", make_cylinder_verts(8.1, 8.1, 0.35, segs=16), model_trs(bx_f, by_f + 6.3, bz_f))
    _add_arched_doorway(b, bx_f + 8.42, by_f, bz_f, rot_y=math.pi * 0.5, w=1.75, h=2.75, door_mat="oak", frame_mat="marble", step=True)
    for fa in (0.4, 1.9, -2.5, -1.0):
        _add_detailed_window(b, bx_f + math.sin(fa) * 8.45, by_f + 3.5, bz_f + math.cos(fa) * 8.45, rot_y=fa,
                             w=0.72, h=1.25, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    # Exterior curved stone fortress stairs climbing from apron (-0.65 rad) up to unblocked cannon deck landing (-2.05 rad)
    for fs_i in range(14):
        ft = (fs_i + 0.5) / 14.0
        fa = -0.65 + ft * (-1.40)
        fh = (fs_i + 1) * (6.45 / 14.0)
        fx_s, fz_s = bx_f + math.cos(fa) * 9.35, bz_f + math.sin(fa) * 9.35
        fry_s = -fa
        b.add("seawall", make_box_verts(1.75, fh, 1.05), model_trs(fx_s, by_f + fh * 0.5, fz_s, ry=fry_s))
        b.add("marble", make_box_verts(1.85, 0.16, 1.12), model_trs(fx_s, by_f + fh - 0.05, fz_s, ry=fry_s))
    # Stone stair landing bridge connecting stair top (r=9.35) cleanly onto open parapet gap (m=8 at -2.094 rad)
    fa_land = -2.08
    b.add("seawall", make_box_verts(1.95, 6.49, 2.2), model_trs(bx_f + math.cos(fa_land) * 8.45, by_f + 3.245, bz_f + math.sin(fa_land) * 8.45, ry=-fa_land + math.pi * 0.5))
    b.add("marble", make_box_verts(2.05, 0.16, 2.3), model_trs(bx_f + math.cos(fa_land) * 8.45, by_f + 6.57, bz_f + math.sin(fa_land) * 8.45, ry=-fa_land + math.pi * 0.5))

    # Central Powder Magazine & Stairwell Block with Walkable Paved Observation Deck & Climbing Ladder (NO unwalkable cone roof!)
    y_fdeck = by_f + 6.65
    b.add("seawall", make_box_verts(3.6, 2.55, 3.6), model_trs(bx_f, y_fdeck + 1.275, bz_f))
    _add_arched_doorway(b, bx_f, y_fdeck, bz_f - 1.82, rot_y=math.pi, w=1.22, h=2.05, door_mat="oak", frame_mat="marble", step=False)
    for g_ang in (0.0, math.pi * 0.5, -math.pi * 0.5):
        g_off = 0.72 if g_ang < -0.5 else 0.0
        _add_detailed_window(b, bx_f + math.sin(g_ang) * 1.82, y_fdeck + 1.38, bz_f + math.cos(g_ang) * 1.82 + g_off, rot_y=g_ang,
                             w=0.68, h=0.95, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    # Flat walkable paved stone observation platform above magazine (y_fdeck + 2.55 .. + 2.73) with parapet & ladder opening on -X side
    b.add("paving", make_box_verts(3.9, 0.18, 3.9), model_trs(bx_f, y_fdeck + 2.64, bz_f))
    for px_o, pz_o, pw_o, pd_o in [
        (0.0, 1.78, 3.9, 0.34), (0.0, -1.78, 3.9, 0.34), (1.78, 0.0, 0.34, 3.3),
        (-1.78, 0.75, 0.34, 2.0), (-1.78, -1.55, 0.34, 0.50),
    ]:
        b.add("seawall", make_box_verts(pw_o, 0.78, pd_o), model_trs(bx_f + px_o, y_fdeck + 3.12, bz_f + pz_o))
    # Iron/oak climbing ladder up the clear -X wall section (z = bz_f - 0.85) to the open roof parapet gap!
    for lz_lad in (-1.22, -0.52):
        b.add("oak", make_cylinder_verts(0.045, 0.045, 3.15, segs=6), model_trs(bx_f - 2.02, y_fdeck, bz_f + lz_lad, rz=-0.10))
    for lr_i in range(7):
        ry_lad = y_fdeck + 0.35 + lr_i * 0.38
        rx_lad = bx_f - 2.02 + math.sin(0.10) * (0.35 + lr_i * 0.38)
        b.add("oak", make_cylinder_verts(0.030, 0.030, 0.74, segs=6), model_trs(rx_lad, ry_lad, bz_f - 1.24, rx=math.pi * 0.5))
    b.add("oak", make_box_verts(0.95, 0.48, 0.55), model_trs(bx_f + 0.85, y_fdeck + 2.96, bz_f + 0.95))
    b.add("cloth_crimson", make_box_verts(0.08, 1.15, 2.35), model_trs(bx_f + 1.78, y_fdeck + 5.75, bz_f + 0.62))
    b.add("oak", make_cylinder_verts(0.075, 0.055, 3.4, segs=6), model_trs(bx_f + 1.78, y_fdeck + 3.45, bz_f + 1.78))

    # 11 Stone Merlons around cannon deck (m=8 skipped so curved stairs exit cleanly onto the battery!)
    for m in range(12):
        if m == 8:
            continue
        a = (m / 12.0) * math.pi * 2.0
        b.add("seawall", make_box_verts(1.65, 1.35, 1.05), model_trs(bx_f + math.cos(a) * 7.42, by_f + 7.1, bz_f + math.sin(a) * 7.42, ry=-a + math.pi * 0.5))

    # 6 Exquisite Bronze Coastal Cannons aligned mathematically at exact open embrasure midpoints (m=0..5)!
    for m_c in (0, 1, 2, 3, 4, 5):
        a_emb = (m_c + 0.5) * (math.pi * 2.0 / 12.0)
        cx_c, cz_c = bx_f + math.cos(a_emb) * 5.45, bz_f + math.sin(a_emb) * 5.45
        _add_detailed_naval_cannon(
            b,
            model_trs(cx_c, y_fdeck, cz_c, ry=-a_emb + math.pi * 0.5),
            scale=1.0,
            with_tackle=True,
            with_ammo=True,
            parapet_dist=1.65,
            parapet_span=1.25,
        )

    # ==================== 3. Grand Armada Fleet (Dynamic GPU-Instanced Galleons & Skiffs) ====================
    furled_crim = make_galleon_ship_template(28.0, 7.6, furled=True, pennant_key="cloth_crimson")
    furled_cob = make_galleon_ship_template(26.0, 7.2, furled=True, pennant_key="cloth_cobalt")
    sailing_crim = make_galleon_ship_template(35.0, 9.0, furled=False, pennant_key="cloth_crimson")
    sailing_cob = make_galleon_ship_template(31.0, 8.2, furled=False, pennant_key="cloth_cobalt")

    ship_groups = [
        (furled_crim, [(-118.0, 0.6, 128.0, 1.45, 0.85, 0.2), (68.0, 0.6, 132.0, -1.35, 0.86, 1.4)]),
        (furled_cob, [(-30.0, 0.6, 128.0, 1.38, 0.80, 0.9), (132.0, 0.6, 130.0, -1.48, 0.84, 2.0), (168.0, 0.6, 290.0, -0.92, 0.98, 1.7)]),
        (sailing_crim, [(6.0, 0.6, 166.0, 0.26, 1.05, 0.9), (48.0, 0.6, 214.0, -0.44, 0.95, 3.8), (114.0, 0.6, 238.0, -0.78, 1.00, 5.7), (-162.0, 0.6, 286.0, 0.88, 1.08, 4.4)]),
        (sailing_cob, [(-38.0, 0.6, 206.0, 0.42, 0.96, 2.5), (-108.0, 0.6, 232.0, 0.72, 1.06, 4.9), (-12.0, 0.6, 275.0, 0.14, 1.12, 3.1)]),
    ]
    for tpl, ships in ship_groups:
        is_sailing = (tpl is sailing_crim) or (tpl is sailing_cob)
        s_len = 34.0 if is_sailing else 27.0
        s_beam = 8.6 if is_sailing else 7.4
        for x0, y0, z0, ry0, sc0, ph0 in ships:
            fwd_x, fwd_z = math.sin(ry0), math.cos(ry0)
            rgt_x, rgt_z = math.cos(ry0), -math.sin(ry0)
            half_l = 0.5 * s_len * sc0
            half_b = 0.5 * s_beam * sc0
            # Twin bow-wave spray plumes crashing off prow shoulders (positioned outside waterline hull!)
            bow_h = (0.75, 1.25) if is_sailing else (0.35, 0.62)
            bow_w = (1.9, 3.0) if is_sailing else (1.4, 2.1)
            for s_side in (-1.0, 1.0):
                bx_w = x0 + fwd_x * (half_l * 0.90) + rgt_x * (s_side * (half_b * 0.52 + 0.55))
                bz_w = z0 + fwd_z * (half_l * 0.90) + rgt_z * (s_side * (half_b * 0.52 + 0.55))
                nx_b = fwd_x * 0.55 + rgt_x * (s_side * 0.82)
                nz_b = fwd_z * 0.55 + rgt_z * (s_side * 0.82)
                add_splash(bx_w, 0.06, bz_w, nx_b, 0.55, nz_b, float(rng_fx.uniform(*bow_h)), float(rng_fx.uniform(*bow_w)), period=float(rng_fx.uniform(1.8, 2.7)))
                add_splash(bx_w - fwd_x * 2.8, 0.05, bz_w - fwd_z * 2.8, rgt_x * s_side, 0.50, rgt_z * s_side, float(rng_fx.uniform(*bow_h)) * 0.80, float(rng_fx.uniform(*bow_w)), period=float(rng_fx.uniform(2.0, 2.9)))
                # Midship & quarter hull wave-slap spray outside maximum hull beam (half_b * 1.05 + 0.95)
                for frac in (0.18, -0.25):
                    hx_w = x0 + fwd_x * (half_l * frac) + rgt_x * (s_side * (half_b * 1.06 + 0.95))
                    hz_w = z0 + fwd_z * (half_l * frac) + rgt_z * (s_side * (half_b * 1.06 + 0.95))
                    add_splash(hx_w, 0.05, hz_w, rgt_x * s_side, 0.45, rgt_z * s_side, float(rng_fx.uniform(0.45, 0.85)), float(rng_fx.uniform(1.8, 2.8)), period=float(rng_fx.uniform(2.3, 3.3)))
            if is_sailing:
                # Churning white stern wake trail
                add_splash(x0 - fwd_x * (half_l * 1.04), 0.12, z0 - fwd_z * (half_l * 1.04), -fwd_x, 0.35, -fwd_z, 0.62, 3.6, period=2.2)

        g_fn = make_dynamic_fleet_fn("ship", ships)
        init_mats = g_fn(0.0)
        tints = np.ones((len(init_mats), 3), dtype=np.float32)
        for mk, arr in tpl.items():
            renderer.add_instanced_mesh(arr, init_mats, tints, mk, cast_shadow=True, dynamic_fn=g_fn)

    # Rich Mediterranean Fishing Fleet & Harbor Working Craft (50 Varied-Size Boats via Dynamic GPU Instancing!)
    kaiki_blue_sail = make_kaiki_fishing_boat_template("shutter_blue", sail_up=True, length=10.2, beam=3.3)
    kaiki_red_sail = make_kaiki_fishing_boat_template("shutter_red", sail_up=True, length=9.2, beam=3.0)
    kaiki_moored = make_kaiki_fishing_boat_template("shutter_blue", sail_up=False, length=9.6, beam=3.1)
    trawler_sail = make_coastal_trawler_template(sail_up=True)
    cargo_barge = make_cargo_barge_template()
    dory_blue = make_fishing_dory_template("shutter_blue")
    dory_red = make_fishing_dory_template("shutter_red")

    boat_groups = [
        # (tpl, ships: (x, y, z, ry, sc, phase, amp_y, roll_amp))
        (kaiki_blue_sail, [
            (-22.0, 0.25, 190.0, 0.48, 1.02, 0.5, 0.14, 0.035),
            (28.0, 0.25, 198.0, -0.52, 0.96, 1.7, 0.14, 0.035),
            (-76.0, 0.25, 255.0, 0.85, 1.05, 2.8, 0.15, 0.038),
            (84.0, 0.25, 265.0, -0.78, 1.00, 3.9, 0.15, 0.038),
            (-285.0, 0.25, 395.0, 0.35, 1.08, 1.1, 0.15, 0.038),
            (315.0, 0.25, 425.0, -0.45, 1.04, 2.3, 0.15, 0.038),
        ]),
        (kaiki_red_sail, [
            (-52.0, 0.25, 228.0, 0.62, 0.98, 0.9, 0.14, 0.035),
            (62.0, 0.25, 240.0, -0.65, 1.04, 2.1, 0.14, 0.035),
            (18.0, 0.25, 320.0, 0.18, 1.06, 3.4, 0.16, 0.040),
            (-145.0, 0.25, 335.0, 1.05, 1.00, 4.5, 0.16, 0.040),
            (195.0, 0.25, 445.0, -0.92, 1.08, 5.2, 0.16, 0.040),
            (92.0, 0.25, 680.0, 0.42, 1.12, 1.9, 0.16, 0.040),
        ]),
        (kaiki_moored, [
            (-136.0, 0.25, 118.0, 1.52, 0.96, 0.3, 0.09, 0.022),
            (-78.0, 0.25, 118.0, 1.48, 0.92, 1.4, 0.09, 0.022),
            (-16.0, 0.25, 134.0, 1.58, 0.98, 2.5, 0.09, 0.022),
            (24.0, 0.25, 134.0, -1.55, 0.95, 3.6, 0.09, 0.022),
            (84.0, 0.25, 120.0, -1.52, 1.00, 4.7, 0.09, 0.022),
            (136.0, 0.25, 118.0, -1.50, 0.94, 5.8, 0.09, 0.022),
            (-348.5, 0.25, 456.0, 0.08, 1.00, 1.1, 0.10, 0.024),
            (375.5, 0.25, 480.0, -0.10, 1.02, 2.2, 0.10, 0.024),
            (132.5, 0.25, 784.0, 0.06, 1.02, 3.3, 0.10, 0.024),
        ]),
        (trawler_sail, [
            (22.0, 0.35, 182.0, 0.15, 0.92, 0.8, 0.16, 0.032),
            (-82.0, 0.35, 222.0, 0.65, 1.00, 2.4, 0.16, 0.032),
            (92.0, 0.35, 226.0, -0.58, 0.98, 3.7, 0.16, 0.032),
            (-195.0, 0.35, 295.0, 0.95, 1.05, 5.1, 0.17, 0.035),
            (185.0, 0.35, 315.0, -0.82, 1.02, 1.5, 0.17, 0.035),
            (48.0, 0.35, 480.0, 0.28, 1.06, 4.2, 0.17, 0.035),
        ]),
        (cargo_barge, [
            (-108.0, 0.25, 138.0, 1.42, 0.94, 0.6, 0.08, 0.018),
            (-42.0, 0.25, 138.0, 1.32, 0.96, 1.9, 0.08, 0.018),
            (54.0, 0.25, 136.0, -1.40, 0.98, 3.2, 0.08, 0.018),
            (118.0, 0.25, 136.0, -1.45, 0.92, 4.4, 0.08, 0.018),
            (-26.0, 0.25, 152.0, 0.18, 0.95, 2.7, 0.09, 0.020),
            (32.0, 0.25, 154.0, -0.24, 0.95, 5.0, 0.09, 0.020),
        ]),
        (dory_blue, [
            (-146.0, 0.16, 132.0, 0.4, 0.95, 0.4, 0.07, 0.035),
            (-106.0, 0.16, 120.0, 0.5, 0.92, 2.2, 0.07, 0.035),
            (-86.0, 0.16, 126.0, -0.3, 1.00, 1.2, 0.07, 0.035),
            (-64.0, 0.16, 146.0, 0.7, 0.92, 2.1, 0.07, 0.035),
            (-14.0, 0.16, 122.0, 0.35, 0.90, 0.4, 0.07, 0.035),
            (12.0, 0.16, 126.0, -0.5, 1.05, 3.0, 0.07, 0.035),
            (58.0, 0.16, 118.0, 0.22, 0.92, 2.9, 0.07, 0.035),
            (72.0, 0.16, 146.0, 0.3, 0.96, 3.9, 0.07, 0.035),
            (142.0, 0.16, 136.0, -0.8, 0.98, 4.8, 0.07, 0.035),
            (-198.0, 0.16, 136.0, 0.6, 1.02, 1.6, 0.08, 0.038),
            (-361.5, 0.16, 460.0, 0.12, 1.00, 2.8, 0.08, 0.038),
            (119.5, 0.16, 785.0, 0.06, 1.04, 3.5, 0.08, 0.038),
        ]),
        (dory_red, [
            (-128.0, 0.16, 144.0, -0.5, 1.02, 0.8, 0.07, 0.035),
            (-58.0, 0.16, 118.0, -0.3, 0.92, 4.1, 0.07, 0.035),
            (-48.0, 0.16, 126.0, 0.2, 0.94, 1.7, 0.07, 0.035),
            (-8.0, 0.16, 142.0, -0.6, 1.00, 2.6, 0.07, 0.035),
            (20.0, 0.16, 120.0, -0.48, 0.92, 1.8, 0.07, 0.035),
            (36.0, 0.16, 124.0, 0.5, 0.96, 3.5, 0.07, 0.035),
            (96.0, 0.16, 144.0, -0.4, 1.04, 4.4, 0.07, 0.035),
            (102.0, 0.16, 120.0, -0.4, 0.94, 3.6, 0.07, 0.035),
            (154.0, 0.16, 124.0, 0.7, 0.95, 5.3, 0.07, 0.035),
            (208.0, 0.16, 140.0, -0.9, 1.00, 2.2, 0.08, 0.038),
            (388.5, 0.16, 484.0, -0.15, 1.02, 3.1, 0.08, 0.038),
        ]),
    ]
    for tpl, boats in boat_groups:
        is_dory = (tpl is dory_blue) or (tpl is dory_red)
        b_len = 5.2 if is_dory else 9.5
        b_beam = 1.9 if is_dory else 3.1
        is_boat_moving = (tpl is kaiki_blue_sail) or (tpl is kaiki_red_sail) or (tpl is trawler_sail)
        for x0, y0, z0, ry0, sc0, ph0, amp_y, roll_amp in boats:
            fwd_x, fwd_z = math.sin(ry0), math.cos(ry0)
            rgt_x, rgt_z = math.cos(ry0), -math.sin(ry0)
            half_l = 0.5 * b_len * sc0
            half_b = 0.5 * b_beam * sc0
            h_lim = (0.65, 1.15) if is_boat_moving else (0.38, 0.68)
            w_lim = (1.2, 2.1) if is_boat_moving else (0.95, 1.65)
            add_splash(x0 + fwd_x * (half_l * 0.92), 0.15, z0 + fwd_z * (half_l * 0.92), fwd_x, 0.72, fwd_z, float(rng_fx.uniform(*h_lim)), float(rng_fx.uniform(*w_lim)), period=float(rng_fx.uniform(2.0, 3.0)))
            if not is_dory:
                for s_side in (-1.0, 1.0):
                    add_splash(x0 + rgt_x * (s_side * (half_b + 0.25)), 0.12, z0 + rgt_z * (s_side * (half_b + 0.25)), rgt_x * s_side, 0.58, rgt_z * s_side, float(rng_fx.uniform(0.42, 0.78)), float(rng_fx.uniform(1.2, 2.0)), period=float(rng_fx.uniform(2.4, 3.4)))

        b_fn = make_dynamic_fleet_fn("boat", boats)
        init_mats = b_fn(0.0)
        tints = np.ones((len(init_mats), 3), dtype=np.float32)
        for mk, arr in tpl.items():
            renderer.add_instanced_mesh(arr, init_mats, tints, mk, cast_shadow=True, dynamic_fn=b_fn)

    # ==================== 4. Grand Agora, Triumphal Arch, Tholos & Temple of Hephaestus ====================
    rng_stairs = np.random.default_rng(777)

    def add_weathered_stair_flight(
        z0: float,
        z1: float,
        y0: float,
        y1: float,
        width: float,
        n_steps: int,
        mat_pool=("marble", "marble_dark", "paving"),
        add_parapets: bool = True,
        add_moss: bool = True,
    ):
        """Builds an ancient weathered staircase out of staggered irregular chipped flagstones + recessed dark sub-base."""
        dz = (z1 - z0) / n_steps
        dy = (y1 - y0) / n_steps
        step_d = abs(dz)
        step_h = abs(dy)
        z_dir = 1.0 if dz >= 0 else -1.0  # steps climb along dz direction (front riser faces -z_dir)

        for i in range(n_steps):
            sz = z0 + (i + 0.5) * dz
            sy = y0 + (i + 1) * dy

            # Recessed dark stone/bedrock sub-core so gaps between individual flagstones show real crevice shadow (zero light leak)
            sub_h = step_h + 2.4
            b.add("seawall", make_box_verts(width + 0.4, sub_h, step_d + 0.12, ao_bot=0.35, ao_top=0.45),
                  model_trs(0.0, sy - 0.085 - sub_h * 0.5, sz + z_dir * 0.055), tint=(0.48, 0.46, 0.42))

            # Historical multi-size masonry (small wedge 0.55-1.05m, medium 1.25-2.15m, megalithic 2.7-4.35m)
            cur_x = -width * 0.5
            slab_idx = 0
            while cur_x < width * 0.5 - 0.05:
                rem = width * 0.5 - cur_x
                if slab_idx == 0:
                    raw_w = float(rng_stairs.uniform(0.65, 1.15)) if (i % 2 == 0) else float(rng_stairs.uniform(2.35, 3.85))
                else:
                    r_cat = rng_stairs.random()
                    if r_cat < 0.28:
                        raw_w = float(rng_stairs.uniform(0.55, 1.05))
                    elif r_cat < 0.72:
                        raw_w = float(rng_stairs.uniform(1.25, 2.15))
                    else:
                        raw_w = float(rng_stairs.uniform(2.70, 4.35))
                if rem - raw_w < 0.58:
                    raw_w = rem
                cx = cur_x + raw_w * 0.5
                cur_x += raw_w
                slab_idx += 1

                edge_ratio = abs(cx) / (width * 0.5)
                wear = max(0.0, 1.0 - edge_ratio / 0.72)
                edge_moss = max(0.0, (edge_ratio - 0.62) / 0.38)

                gap_w = float(rng_stairs.uniform(0.04, 0.11))
                w_slab = max(0.48, raw_w - gap_w)
                d_slab = step_d + float(rng_stairs.uniform(0.07, 0.18))
                h_slab = step_h + float(rng_stairs.uniform(0.32, 0.40))

                settle_y = float(rng_stairs.uniform(-0.022, 0.022))
                if edge_ratio > 0.55 and rng_stairs.random() < 0.09:
                    settle_y -= float(rng_stairs.uniform(0.025, 0.048))  # Occasional ancient sunken stone slab

                chip = float(rng_stairs.uniform(0.11, 0.24)) if edge_ratio > 0.5 else float(rng_stairs.uniform(0.08, 0.16))
                rx = float(rng_stairs.uniform(-0.022, 0.022))
                ry = float(rng_stairs.uniform(-0.024, 0.024))
                rz = float(rng_stairs.uniform(-0.018, 0.018))
                nosing_out = -z_dir * float(rng_stairs.uniform(0.01, 0.06))

                mat_key = str(rng_stairs.choice(mat_pool))
                if edge_ratio > 0.68 and rng_stairs.random() < 0.18:
                    mat_key = "seawall"  # Weathered ancient repair stone near cheek walls

                slab_v = make_weathered_stone_slab_verts(
                    w_slab, h_slab, d_slab, rng_stairs,
                    uv_scale=0.26, chip=chip, wear_center=wear, edge_moss=edge_moss,
                )
                b.add(mat_key, slab_v, model_trs(
                    cx, sy + settle_y - h_slab * 0.5, sz + nosing_out,
                    rx=rx, ry=ry, rz=rz,
                ))

            # Occasional tiny moss/weed tufts tucked tightly in stair-corner crevices
            if add_moss and (i % 3 == 1) and rng_stairs.random() < 0.68:
                side_m = -1.0 if rng_stairs.random() < 0.5 else 1.0
                mx_p = side_m * (width * 0.5 - float(rng_stairs.uniform(0.28, 0.75)))
                sc_m = float(rng_stairs.uniform(0.20, 0.34))
                maquis_mats.append(model_trs(
                    mx_p, sy - 0.04, sz + float(rng_stairs.uniform(-0.15, 0.15)),
                    ry=float(rng_stairs.uniform(0, 6.28)), sx=sc_m, sy=sc_m * 0.72, sz=sc_m,
                ))
                maquis_tints.append((0.78, 0.88, 0.72))

        # Weathered Cheek Walls + Individual Stepped Ancient Capstone Blocks along flanks
        if add_parapets:
            span_z = abs(z1 - z0)
            mid_z = (z0 + z1) * 0.5
            ang = math.atan2(y1 - y0, span_z) * (-1.0 if dz < 0 else 1.0)
            slope_len = math.hypot(span_z, y1 - y0)
            for side in (-1.0, 1.0):
                px = side * (width * 0.5 + 1.0)
                b.add("seawall", make_box_verts(1.75, 4.4, slope_len, ao_bot=0.45, ao_top=0.82),
                      model_trs(px, (y0 + y1) * 0.5 - 0.35, mid_z, rx=-ang), tint=(0.68, 0.66, 0.62))
                n_blocks = max(6, int(span_z / 2.2))
                for bi in range(n_blocks):
                    bt = (bi + 0.5) / n_blocks
                    bz_b = z0 + (z1 - z0) * bt
                    by_b = y0 + (y1 - y0) * bt + 1.85
                    bw_c = float(rng_stairs.uniform(2.05, 2.28))
                    bd_c = (span_z / n_blocks) + float(rng_stairs.uniform(0.05, 0.22))
                    cap_v = make_weathered_stone_slab_verts(
                        bw_c, float(rng_stairs.uniform(0.68, 0.85)), bd_c,
                        rng_stairs, uv_scale=0.22, chip=0.18, wear_center=0.1, edge_moss=0.35,
                    )
                    mat_c = "marble_dark" if bi % 2 == 0 else "paving"
                    b.add(mat_c, cap_v, model_trs(
                        px + float(rng_stairs.uniform(-0.04, 0.04)),
                        by_b + float(rng_stairs.uniform(-0.04, 0.04)),
                        bz_b,
                        rx=float(rng_stairs.uniform(-0.025, 0.025)),
                        ry=float(rng_stairs.uniform(-0.03, 0.03)),
                    ))

    # Harbor-to-Agora Grand Weathered Staircase (z: 72 -> 50, y: 3.2 -> 12.0)
    add_weathered_stair_flight(
        72.0, 50.0, 3.2, 12.0, 34.0, 22,
        mat_pool=("paving", "marble_dark", "marble", "seawall"),
        add_parapets=True, add_moss=True,
    )
    for sx in (-66.0, 66.0):
        b.add("seawall", make_box_verts(96.0, 10.5, 22.0), model_trs(sx, 6.75, 61.0))

    # Broad Ancient Agora Flagstone Square (228m wide!)
    b.add("paving", make_box_verts(228.0, 12.0, 74.0, uv_scale=0.14), model_trs(0.0, 6.0, 13.0))

    # Classical Hollow Multi-Tier Agora Marble Fountain with Silky Flowing Water Basin, 25 Parabolic Jets & Splash Rings at (0, 12.0, 14)
    fx_c, fy_c, fz_c = 0.0, 12.0, 14.0
    # Outer octagonal wet marble floor + 8 carved stone basin curb walls forming a deep 1.1m hollow pool
    b.add("marble_dark", make_cylinder_verts(7.35, 7.35, 0.28, segs=8), model_trs(fx_c, fy_c, fz_c), tint=(0.56, 0.66, 0.70))
    for i in range(8):
        ang = (i / 8.0) * math.pi * 2.0 + math.pi / 8.0
        ry_w = -ang + math.pi * 0.5
        b.add("marble", make_box_verts(6.05, 1.28, 0.84),
              model_trs(fx_c + math.cos(ang) * 6.92, fy_c + 0.64, fz_c + math.sin(ang) * 6.92, ry=ry_w))
        b.add("marble", make_box_verts(6.48, 0.24, 1.10),
              model_trs(fx_c + math.cos(ang) * 6.94, fy_c + 1.36, fz_c + math.sin(ang) * 6.94, ry=ry_w))
    # Central fluted pedestal & hollow upper marble catch-basin with 12 rim blocks
    b.add("marble", make_lathe_verts([
        (1.42, 0.26), (1.02, 0.72), (0.76, 1.45), (0.86, 2.85), (1.35, 3.65), (2.75, 4.08), (0.05, 4.08),
    ], segs=18), model_trs(fx_c, fy_c, fz_c))
    for i in range(12):
        ang = (i / 12.0) * math.pi * 2.0
        ry_b = -ang + math.pi * 0.5
        b.add("marble", make_box_verts(1.62, 0.82, 0.42),
              model_trs(fx_c + math.cos(ang) * 2.74, fy_c + 4.44, fz_c + math.sin(ang) * 2.74, ry=ry_b))
    # Upper fluted bronze-spouting column & sculpted finial crown
    b.add("marble_fluted", make_cylinder_verts(0.46, 0.36, 2.85, segs=14), model_trs(fx_c, fy_c + 4.08, fz_c))
    b.add("marble", make_lathe_verts([
        (0.36, 0.0), (0.68, 0.24), (0.48, 0.52), (0.14, 0.72),
    ], segs=14), model_trs(fx_c, fy_c + 6.72, fz_c))
    for i in range(8):
        ang = (i / 8.0) * math.pi * 2.0
        b.add("bronze", make_cylinder_verts(0.08, 0.055, 0.42, segs=8),
              model_trs(fx_c + math.cos(ang) * 0.38, fy_c + 6.45, fz_c + math.sin(ang) * 0.38, ry=-ang + math.pi * 0.5, rx=math.pi * 0.5))

    # Animated fountain water pools, central bell-plume, 8 upper spout jets & 16 cascading lower pool arcs
    fountain_verts_list.append(make_water_disk_verts(fx_c, fy_c + 1.12, fz_c, radius=6.55, speed=2.6, depth_flag=0.0, segs=24))
    fountain_verts_list.append(make_water_disk_verts(fx_c, fy_c + 4.66, fz_c, radius=2.55, speed=3.2, depth_flag=0.0, segs=20))
    for i in range(8):
        ang = (i / 8.0) * math.pi * 2.0
        ca, sa = math.cos(ang), math.sin(ang)
        # Crown plume arching gracefully from apex finial
        fountain_verts_list.append(make_water_jet_tube_verts(
            (fx_c + ca * 0.08, fy_c + 7.42, fz_c + sa * 0.08),
            (fx_c + ca * 0.62, fy_c + 6.50, fz_c + sa * 0.62),
            apex_y=fy_c + 8.65, r0=0.045, r1=0.075, speed=3.5, phase=i * 0.7, segs_t=12, segs_r=6,
        ))
        # Upper bronze spout jet arcing smoothly into upper catch-basin
        p0_u = (fx_c + ca * 0.76, fy_c + 6.45, fz_c + sa * 0.76)
        p1_u = (fx_c + ca * 1.98, fy_c + 4.66, fz_c + sa * 1.98)
        fountain_verts_list.append(make_water_jet_tube_verts(
            p0_u, p1_u, apex_y=fy_c + 6.88, r0=0.048, r1=0.082, speed=3.2, phase=i * 0.85, segs_t=12, segs_r=6,
        ))
        fountain_verts_list.append(make_splash_ring_verts(p1_u[0], fy_c + 4.69, p1_u[2], radius=0.44, speed=4.2, phase=i * 0.9))
    for i in range(16):
        ang = (i / 16.0) * math.pi * 2.0 + 0.12
        ca, sa = math.cos(ang), math.sin(ang)
        # Cascading upper bowl overflow jets spilling cleanly over the rim into the lower octagonal pool
        p0_l = (fx_c + ca * 2.86, fy_c + 4.86, fz_c + sa * 2.86)
        p1_l = (fx_c + ca * 4.78, fy_c + 1.12, fz_c + sa * 4.78)
        fountain_verts_list.append(make_water_jet_tube_verts(
            p0_l, p1_l, apex_y=fy_c + 4.98, r0=0.056, r1=0.105, speed=2.9, phase=i * 0.55, segs_t=14, segs_r=6,
        ))
        fountain_verts_list.append(make_splash_ring_verts(p1_l[0], fy_c + 1.15, p1_l[2], radius=0.62, speed=3.8, phase=i * 0.6))

    # Marble Triumphal Arch (Arch of Hadrian) straddling Avenue at (0, 12.0, 45)
    b.add("marble", make_arched_wall_verts(26.0, 11.5, 3.2, 3, 5.4, 8.6), model_trs(0.0, 12.0, 45.0))
    b.add("marble_dark", make_box_verts(27.2, 2.0, 3.8), model_trs(0.0, 24.5, 45.0))
    b.add("marble", make_box_verts(28.0, 0.55, 4.2), model_trs(0.0, 25.75, 45.0))
    b.add("marble", make_triangular_prism_verts(11.0, 2.2, 3.6), model_trs(0.0, 26.0, 45.0))
    for kx in (-10.5, 10.5):
        b.add("bronze", make_lathe_verts([(0.42, 0.0), (0.30, 0.5), (0.48, 1.1), (0.18, 1.45)], segs=10), model_trs(kx, 26.0, 45.0))
    b.add("gold", make_lathe_verts([(0.48, 0.0), (0.36, 0.9), (0.55, 1.7), (0.28, 2.3), (0.08, 2.7)], segs=12), model_trs(0.0, 28.2, 45.0))

    # Circular Marble Tholos Sanctuary at (-26, 12.0, -6) with East bronze/oak portal & cella windows
    th_x, th_y, th_z = -26.0, 12.0, -6.0
    b.add("marble", make_cylinder_verts(7.6, 7.2, 1.0, segs=18), model_trs(th_x, th_y, th_z))
    b.add("marble_dark", make_cylinder_verts(4.2, 4.2, 7.6, segs=16), model_trs(th_x, th_y + 1.0, th_z))
    _add_arched_doorway(b, th_x + 4.18, th_y + 1.0, th_z, rot_y=math.pi * 0.5, w=1.55, h=2.85, door_mat="oak", frame_mat="marble", step=False)
    for ta in (0.9, 2.2, -2.2, -0.9):
        _add_detailed_window(b, th_x + math.sin(ta) * 4.18, th_y + 4.6, th_z + math.cos(ta) * 4.18, rot_y=ta,
                             w=0.88, h=1.65, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    for k in range(12):
        ang = (k / 12.0) * math.pi * 2.0
        doric_col_mats.append(model_trs(th_x + math.cos(ang) * 6.2, th_y + 1.0, th_z + math.sin(ang) * 6.2, sx=0.45, sy=0.62, sz=0.45))
    b.add("marble", make_cylinder_verts(7.2, 7.4, 1.1, segs=18), model_trs(th_x, th_y + 8.6, th_z))
    b.add("terracotta", make_cylinder_verts(7.8, 0.25, 3.0, segs=18), model_trs(th_x, th_y + 9.7, th_z))

    # Octagonal Marble Tower of the Winds (Horologion of Andronikos) with North portico door & upper windows
    tw_x, tw_y, tw_z = 40.0, 12.0, -14.0
    b.add("marble", make_cylinder_verts(4.8, 4.4, 1.0, segs=8), model_trs(tw_x, tw_y, tw_z, ry=math.pi / 8.0))
    b.add("marble", make_cylinder_verts(4.0, 3.9, 10.2, segs=8), model_trs(tw_x, tw_y + 1.0, tw_z, ry=math.pi / 8.0))
    for w_a in (0.0, math.pi * 0.5, -math.pi * 0.5):
        _add_detailed_window(b, tw_x + math.sin(w_a) * 3.72, tw_y + 6.8, tw_z + math.cos(w_a) * 3.72, rot_y=w_a,
                             w=0.78, h=1.45, shutter_mat="oak", frame_mat="marble_dark", ground_grille=True)
    b.add("marble_dark", make_cylinder_verts(4.35, 4.35, 0.7, segs=8), model_trs(tw_x, tw_y + 10.6, tw_z, ry=math.pi / 8.0))
    b.add("terracotta", make_cylinder_verts(4.5, 0.2, 2.4, segs=8), model_trs(tw_x, tw_y + 11.3, tw_z, ry=math.pi / 8.0))
    b.add("bronze", make_cylinder_verts(0.14, 0.05, 1.8, segs=8), model_trs(tw_x, tw_y + 13.7, tw_z))
    b.add("marble", make_box_verts(3.6, 5.0, 2.8), model_trs(tw_x, tw_y + 3.0, tw_z - 3.6))
    _add_arched_doorway(b, tw_x, tw_y + 0.5, tw_z - 5.02, rot_y=math.pi, w=1.45, h=2.65, door_mat="oak", frame_mat="marble_dark", step=True)
    b.add("marble", make_triangular_prism_verts(3.8, 1.1, 2.9), model_trs(tw_x, tw_y + 5.5, tw_z - 3.6))

    # Agora Market Stalls & Quay Cargo Clusters
    for sx, sz, sry, canopy_mat in [
        (-34.0, 28.0, 0.12, "cloth_crimson"), (-34.0, 12.0, -0.05, "shutter_blue"), (-34.0, -20.0, 0.08, "terracotta"),
        (36.0, 28.0, -0.10, "terracotta"), (36.0, 12.0, 0.06, "cloth_cobalt"), (34.0, 1.5, -0.08, "cloth_crimson"),
        (-16.0, 28.0, 0.04, "sail"), (16.0, 28.0, -0.04, "shutter_blue"), (-84.0, 32.0, 0.15, "cloth_crimson"), (36.0, 40.0, -0.15, "sail"),
    ]:
        m_st = model_trs(sx, 12.0, sz, ry=sry)
        for px_c in (-2.4, 2.4):
            for pz_c in (-1.5, 1.5):
                b.add("oak", make_box_verts(0.24, 3.4, 0.24), m_st @ model_trs(px_c, 1.7, pz_c))
        b.add(canopy_mat, make_triangular_prism_verts(5.8, 1.15, 3.8), m_st @ model_trs(0.0, 3.4, 0.0))
        b.add("oak", make_box_verts(3.6, 0.85, 1.4), m_st @ model_trs(0.0, 0.425, 0.8))
        b.add("terracotta", amphora_geo, m_st @ model_trs(1.8, 0.0, -0.6))

    for qx, qz in [(-24.0, 102.0), (-84.0, 102.0), (20.0, 102.0), (74.0, 101.0), (124.0, 101.0), (-124.0, 101.0)]:
        b.add("oak", make_box_verts(1.4, 1.2, 1.4), model_trs(qx, 3.8, qz, ry=qx * 0.15))
        b.add("oak", make_cylinder_verts(0.55, 0.55, 1.35, segs=10), model_trs(qx + 1.5, 3.2, qz - 0.6))
        b.add("terracotta", amphora_geo, model_trs(qx - 1.3, 3.2, qz + 0.5))

    # Monumental 56m-Long Stoa of Attalos: Full Enclosed 2-Story 7m-Deep Shop Wing + East Doric Colonnade Promenade!
    stoa_x, stoa_y, stoa_z = -56.0, 12.0, 14.0
    b.add("marble", make_box_verts(18.6, 0.9, 58.0), model_trs(stoa_x - 1.2, stoa_y + 0.45, stoa_z))
    b.add("marble", make_box_verts(7.0, 10.4, 56.5), model_trs(stoa_x - 5.5, stoa_y + 6.1, stoa_z))
    for sz_sh in (stoa_z - 19.2, stoa_z - 9.6, stoa_z, stoa_z + 9.6, stoa_z + 19.2):
        # East shops facing covered promenade & Agora
        _add_arched_doorway(b, stoa_x - 1.98, stoa_y + 0.9, sz_sh, rot_y=math.pi * 0.5, w=1.95, h=3.65, door_mat="oak", frame_mat="marble_dark", step=False)
        _add_detailed_window(b, stoa_x - 1.98, stoa_y + 7.2, sz_sh, rot_y=math.pi * 0.5, w=1.45, h=2.15, shutter_mat="oak", frame_mat="marble_dark", ground_grille=True)
        # West rear street facade windows (so rear buildings see an authentic inhabited commercial facade, zero blank wall)
        _add_detailed_window(b, stoa_x - 9.02, stoa_y + 3.4, sz_sh, rot_y=-math.pi * 0.5, w=1.35, h=1.85, shutter_mat="oak", frame_mat="marble_dark", ground_grille=True)
        _add_detailed_window(b, stoa_x - 9.02, stoa_y + 7.4, sz_sh, rot_y=-math.pi * 0.5, w=1.35, h=1.85, shutter_mat="oak", frame_mat="marble_dark", ground_grille=True)
    for sz_end, r_end in ((stoa_z + 28.28, 0.0), (stoa_z - 28.28, math.pi)):
        _add_arched_doorway(b, stoa_x - 5.5, stoa_y + 0.9, sz_end, rot_y=r_end, w=1.85, h=3.45, door_mat="oak", frame_mat="marble_dark", step=False)
        _add_detailed_window(b, stoa_x - 5.5, stoa_y + 7.3, sz_end, rot_y=r_end, w=1.45, h=2.05, shutter_mat="oak", frame_mat="marble_dark", ground_grille=True)
    for i in range(17):
        cz = stoa_z - 25.6 + i * 3.2
        doric_col_mats.append(model_trs(stoa_x + 6.2, stoa_y + 0.9, cz, sx=0.68, sy=0.72, sz=0.68))
    b.add("marble", make_box_verts(18.2, 1.7, 58.0), model_trs(stoa_x - 1.2, stoa_y + 10.6, stoa_z))
    add_pediment_roof("terracotta", stoa_x - 1.2, stoa_y + 11.45, stoa_z, 18.6, 3.2, 58.0)

    # Temple of Hephaestus crowning Western Sacred Hill (-132, 26.0, -32, ry=0.22) -> deep -18m masonry base (never hovers!)
    hx, hy, hz, hry = -132.0, 26.0, -32.0, 0.22
    m_heph = model_trs(hx, hy, hz, ry=hry)
    b.add("seawall", make_box_verts(28.0, 18.0, 48.0), model_trs(hx, hy - 9.0, hz, ry=hry))
    b.add("marble", make_box_verts(24.0, 1.3, 44.0), m_heph @ model_trs(0.0, 0.65, 0.0))
    for ix in range(6):
        for iz in range(13):
            if ix in (0, 5) or iz in (0, 12):
                cx = -9.5 + (ix / 5.0) * 19.0
                cz = -19.2 + (iz / 12.0) * 38.4
                doric_col_mats.append(m_heph @ model_trs(cx, 1.3, cz, sx=0.62, sy=0.70, sz=0.62))
    b.add("marble_dark", make_box_verts(11.0, 8.6, 26.5), m_heph @ model_trs(0.0, 5.6, 0.0))
    b.add("marble", make_box_verts(3.8, 5.8, 0.45), m_heph @ model_trs(0.0, 4.2, 13.28))
    b.add("bronze", make_box_verts(2.8, 5.2, 0.25), m_heph @ model_trs(0.0, 3.9, 13.38))
    b.add("marble", make_box_verts(21.4, 1.6, 41.2), m_heph @ model_trs(0.0, 10.75, 0.0))
    add_pediment_roof("temple_roof", hx, hy + 11.55, hz, 22.0, 3.4, 41.8, rot_y=hry)
    # Real Museum Cult Statue inside Temple of Hephaestus (East Porch overlooking Agora)
    b.add("marble_dark", make_box_verts(3.4, 0.65, 3.2), m_heph @ model_trs(0.0, 1.3 + 0.325, 15.8))
    b.add("marble", make_box_verts(2.9, 0.65, 2.7), m_heph @ model_trs(0.0, 1.3 + 0.975, 15.8))
    v_heph, alb_heph = load_baked_statue(
        "hephaestus_vulcan", target_height=5.0, seat_percentile=1.5, sink_m=0.05,
        clip_below=-0.10, max_tris=None, center_on_base=True,
    )
    renderer.register_statue_material("statue_hephaestus", alb_heph, fallback_mat="bronze", tint=(1.08, 1.00, 0.88), roughness=0.48, metallic=0.35)
    b.add("statue_hephaestus", v_heph, m_heph @ model_trs(0.0, 2.60, 15.8))
    wp_heph = m_heph @ np.array([0.0, 6.4, 18.2, 1.0], dtype=np.float32)
    renderer.point_lights.append(((float(wp_heph[0]), float(wp_heph[1]), float(wp_heph[2])), (3.4, 2.6, 1.5), 22.0))

    # ==================== 5. Acropolis Citadel, Odeon, Theater of Dionysus & Sacred Way ====================
    def add_fort_wall(x: float, z: float, w: float, d: float, top_y: float = 47.4, bot_y: float = 10.0):
        h = top_y - bot_y
        b.add("seawall", make_box_verts(w, h, d), model_trs(x, bot_y + h * 0.5, z))

    add_fort_wall(-41.0, -76.5, 56.0, 2.8)
    add_fort_wall(41.0, -76.5, 56.0, 2.8)
    add_fort_wall(0.0, -196.0, 140.0, 3.2)
    add_fort_wall(-68.5, -136.0, 3.2, 122.0)
    add_fort_wall(68.5, -136.0, 3.2, 122.0)
    for bx in (-62, -48, -34, -22, 22, 34, 48, 62):
        b.add("seawall", make_box_verts(2.4, 38.0, 2.6), model_trs(bx, 28.0, -74.6))

    # Monumental Odeon of Herodes Atticus Amphitheater (x = +58, y = 12.0, z = -44)
    ox, oy, oz, ory = 58.0, 12.0, -44.0, -0.32
    m_odeon = model_trs(ox, oy, oz, ry=ory)
    b.add("seawall", make_cylinder_verts(27.5, 28.2, 12.2, segs=32), model_trs(ox, 0.0, oz, ry=ory))
    for t in range(14):
        r_in = 7.4 + t * 1.38
        r_out = r_in + 1.44
        step_h = (t + 1) * 0.92
        tier_v = make_arc_step_verts(r_in, r_out, step_h, math.pi * 1.08, math.pi * 1.92, segs=26)
        b.add("marble" if t % 2 == 0 else "marble_dark", tier_v, m_odeon)
    b.add("paving", make_cylinder_verts(7.6, 7.6, 0.25, segs=26), m_odeon)
    b.add("seawall", make_arched_wall_verts(28.0, 8.2, 1.8, 5, 3.6, 5.8), model_trs(ox, oy, oz, ry=ory) @ model_trs(0.0, 0.0, 10.5))
    b.add("marble", make_box_verts(28.6, 0.72, 2.2), model_trs(ox, oy, oz, ry=ory) @ model_trs(0.0, 8.56, 10.5))

    # Ancient Theater of Dionysus (x = +100, y = 12.2, z = -112) & Stoa of Eumenes on SE Acropolis Slope
    dx_t, dy_t, dz_t, dry_t = 100.0, 12.2, -112.0, -0.82
    m_dio = model_trs(dx_t, dy_t, dz_t, ry=dry_t)
    b.add("seawall", make_cylinder_verts(26.5, 27.2, 12.4, segs=32), model_trs(dx_t, 0.0, dz_t, ry=dry_t))
    for t in range(15):
        r_in = 6.8 + t * 1.30
        r_out = r_in + 1.36
        step_h = (t + 1) * 0.88
        tier_v = make_arc_step_verts(r_in, r_out, step_h, math.pi * 1.05, math.pi * 1.95, segs=28)
        b.add("marble_dark" if t % 2 == 0 else "paving", tier_v, m_dio)
    b.add("paving", make_cylinder_verts(7.0, 7.0, 0.25, segs=26), m_dio)
    # Classical arched proscenium & colonnaded marble skene stage facade
    b.add("marble_dark", make_arched_wall_verts(24.0, 6.2, 2.0, 5, 3.0, 4.4), m_dio @ model_trs(0.0, 0.0, 9.6))
    b.add("marble", make_box_verts(24.6, 0.75, 2.4), m_dio @ model_trs(0.0, 6.55, 9.6))
    for scx in (-7.2, -3.6, 0.0, 3.6, 7.2):
        doric_col_mats.append(m_dio @ model_trs(scx, 0.25, 7.8, sx=0.35, sy=0.45, sz=0.35))
    # Stoa of Eumenes colonnaded retaining gallery connecting Odeon to Theater of Dionysus
    b.add("seawall", make_arched_wall_verts(34.0, 9.5, 2.4, 7, 3.4, 6.2), model_trs(79.0, 11.8, -78.0, ry=-0.92))
    b.add("marble", make_box_verts(34.6, 0.8, 2.8), model_trs(79.0, 21.7, -78.0, ry=-0.92))

    # Sacred Way Monumental Weathered Ancient Marble Staircase + Chipped Flagstone Mid-Landing
    add_weathered_stair_flight(
        -24.0, -48.0, 12.0, 29.0, 22.0, 22,
        mat_pool=("marble", "marble", "marble_dark", "paving"),
        add_parapets=True, add_moss=True,
    )
    b.add("seawall", make_box_verts(24.0, 18.0, 4.5), model_trs(0.0, 19.85, -50.25), tint=(0.56, 0.54, 0.50))
    # Lay irregular weathered flagstones across the Sacred Way mid-landing (z: -48..-52.5, y=29.0)
    for row_z in (-48.8, -50.25, -51.7):
        cur_lx = -11.0
        while cur_lx < 10.9:
            rw = float(rng_stairs.uniform(1.6, 3.2))
            if 11.0 - cur_lx - rw < 0.9:
                rw = 11.0 - cur_lx
            cx_l = cur_lx + rw * 0.5
            cur_lx += rw
            l_slab = make_weathered_stone_slab_verts(
                rw - 0.06, 0.34, float(rng_stairs.uniform(1.36, 1.54)),
                rng_stairs, uv_scale=0.24, chip=0.14, wear_center=1.0 - abs(cx_l) / 11.0,
            )
            b.add(str(rng_stairs.choice(["marble", "marble_dark", "paving"])), l_slab,
                  model_trs(cx_l, 28.86 + float(rng_stairs.uniform(-0.02, 0.02)), row_z,
                            rx=float(rng_stairs.uniform(-0.015, 0.015)), ry=float(rng_stairs.uniform(-0.02, 0.02))))
    add_weathered_stair_flight(
        -52.5, -76.0, 29.0, 46.0, 22.0, 22,
        mat_pool=("marble", "marble", "marble_dark", "paving"),
        add_parapets=True, add_moss=True,
    )

    brazier_tpl = make_classical_tripod_brazier_template()
    for b_idx, (bx, by, bz) in enumerate([
        (-12.7, 12.0, -23.6), (12.7, 12.0, -23.6),
        (-12.7, 29.0, -50.2), (12.7, 29.0, -50.2),
        (-9.8, 46.0, -70.6), (9.8, 46.0, -70.6),
    ]):
        m_bz = model_trs(bx, by, bz, ry=b_idx * 0.7)
        for mk_bz, arr_bz in brazier_tpl.items():
            b.add(mk_bz, arr_bz, m_bz)
        b_ph = b_idx * 0.37
        for f_ang in (0.0, math.pi / 3.0, 2.0 * math.pi / 3.0):
            fire_emitters.append([bx, by + 3.12, bz, 1.25, 1.85, b_ph + f_ang * 0.15, f_ang])
        fire_emitters.append([bx, by + 3.18, bz, 1.55, 2.65, b_ph + 0.5, -1.0])
        if b_idx < 4:
            renderer.point_lights.append(((bx, by + 3.9, bz), (8.2, 3.4, 0.85), 32.0))

    # ==================== 6. Acropolis Summit Sanctuary (Propylaea, Athena Nike, Parthenon, Erechtheion) ====================
    b.add("paving", make_box_verts(136.0, 4.5, 120.0, uv_scale=0.12), model_trs(0.0, 43.75, -136.0))

    pr_y, pr_z = 46.0, -76.0
    for sx in (-1.0, 1.0):
        b.add("seawall", make_box_verts(13.6, 26.0, 9.6), model_trs(sx * 15.2, 33.0, pr_z))
    for px in (-17.5, -12.0, -6.5, 6.5, 12.0, 17.5):
        for pz in (pr_z - 3.8, pr_z + 3.8):
            doric_col_mats.append(model_trs(px, pr_y, pz, sx=0.82, sy=0.84, sz=0.82))
    for sx in (-1.0, 1.0):
        b.add("marble", make_box_verts(12.0, 10.5, 8.2), model_trs(sx * 15.2, pr_y + 5.25, pr_z))
    b.add("marble", make_box_verts(40.0, 2.2, 10.6), model_trs(0.0, pr_y + 11.6, pr_z))
    add_pediment_roof("temple_roof", 0.0, pr_y + 12.7, pr_z, 40.4, 4.4, 10.6)

    nx, ny, nz, nry = -34.0, 44.5, -62.0, 0.25
    b.add("seawall", make_box_verts(15.0, 44.5, 18.0), model_trs(nx, 22.25, nz, ry=nry))
    m_nike = model_trs(nx, ny, nz, ry=nry)
    b.add("marble", make_box_verts(12.5, 1.4, 15.5), m_nike @ model_trs(0.0, 0.7, 0.0))
    b.add("marble", make_box_verts(7.2, 6.8, 8.5), m_nike @ model_trs(0.0, 4.8, 0.0))
    for cx in (-4.4, -1.5, 1.5, 4.4):
        for cz in (-6.2, 6.2):
            doric_col_mats.append(m_nike @ model_trs(cx, 1.4, cz, sx=0.45, sy=0.54, sz=0.45))
    b.add("marble", make_box_verts(11.6, 1.3, 14.6), m_nike @ model_trs(0.0, 8.85, 0.0))
    add_pediment_roof("temple_roof", nx, ny + 9.5, nz, 12.0, 2.3, 15.0, rot_y=nry)
    # Recessed bronze double cella doors facing Propylaea / East entrance + Louvre Winged Victory Statue + marble bridge
    b.add("marble_dark", make_box_verts(3.4, 5.2, 0.45), m_nike @ model_trs(0.0, 4.0, -4.18))
    b.add("bronze", make_box_verts(2.6, 4.6, 0.24), m_nike @ model_trs(0.0, 3.7, -4.28))
    b.add("marble_dark", make_box_verts(2.2, 0.85, 2.2), m_nike @ model_trs(0.0, 1.4 + 0.425, -5.2))
    v_nike, alb_nike = load_baked_statue(
        "nike_victory", target_height=3.6, ry=math.pi, seat_percentile=1.0,
        sink_m=0.04, clip_below=-0.05, max_tris=None, center_on_base=True,
    )
    renderer.register_statue_material("statue_nike", alb_nike, fallback_mat="marble", tint=(1.04, 1.00, 0.94), roughness=0.52)
    b.add("statue_nike", v_nike, m_nike @ model_trs(0.0, 2.25, -5.2))
    # Flush, Wide-Open Walkable Marble Causeway bridging Propylaea Terrace (y=46.0) <-> Athena Nike Platform (y=45.9)
    p_br0 = (-20.6, 46.0, -72.6)
    wp_nike_e = m_nike @ np.array([6.15, 1.4, -1.5, 1.0], dtype=np.float32)
    p_br1 = (float(wp_nike_e[0]), float(wp_nike_e[1]), float(wp_nike_e[2]))
    dx_b, dy_b, dz_b = p_br1[0] - p_br0[0], p_br1[1] - p_br0[1], p_br1[2] - p_br0[2]
    br_len = math.hypot(dx_b, dz_b)
    br_ang = math.atan2(dx_b, dz_b)
    br_pitch = -math.atan2(dy_b, br_len)
    mx_b = 0.5 * (p_br0[0] + p_br1[0])
    my_b = 0.5 * (p_br0[1] + p_br1[1])
    mz_b = 0.5 * (p_br0[2] + p_br1[2])
    m_br = model_trs(mx_b, my_b, mz_b, ry=br_ang)
    # Flush terrace landing pads so zero corner gap or step blocks either entrance
    b.add("seawall", make_box_verts(5.2, 26.0, 5.2), model_trs(-20.6, 33.0, -72.6))
    b.add("marble", make_box_verts(5.2, 0.44, 5.2), model_trs(-20.6, 45.78, -72.6))
    b.add("marble", make_box_verts(3.0, 0.44, 5.0), m_nike @ model_trs(5.85, 1.18, -1.5))
    # Causeway masonry pier strictly BELOW deck top (y_top = 45.50), continuous marble deck & open-ended side balustrades
    b.add("seawall", make_box_verts(4.4, 24.0, br_len - 0.6), m_br @ model_trs(0.0, -12.45, 0.0))
    b.add("marble", make_box_verts(4.8, 0.44, br_len + 0.8), m_br @ model_trs(0.0, -0.22, 0.0, rx=br_pitch))
    for sd_p in (-2.18, 2.18):
        b.add("marble_dark", make_box_verts(0.38, 0.86, max(2.0, br_len - 1.4)), m_br @ model_trs(sd_p, 0.43, 0.0, rx=br_pitch))

    # THE PARTHENON — Iconic 8x17 Octastyle Doric Peristyle (true ~31m x 69m proportions!)
    px_p, py_p, pz_p, pry_p = 14.0, 46.0, -140.0, -0.14
    m_parth = model_trs(px_p, py_p, pz_p, ry=pry_p)
    cur_y = 0.0
    for sw, sh, sd in [(36.8, 0.8, 72.4), (35.0, 0.8, 70.6), (33.2, 0.85, 68.8)]:
        b.add("marble", make_box_verts(sw, sh, sd), m_parth @ model_trs(0.0, cur_y + sh * 0.5, 0.0))
        cur_y += sh
    col_h = 12.5
    span_x, span_z = 28.8, 64.4
    for ix in range(8):
        for iz in range(17):
            if ix in (0, 7) or iz in (0, 16):
                cx = -span_x * 0.5 + (ix / 7.0) * span_x
                cz = -span_z * 0.5 + (iz / 16.0) * span_z
                doric_col_mats.append(m_parth @ model_trs(cx, cur_y, cz, sx=1.0, sy=1.0, sz=1.0))
    for cx in (-8.5, -2.8, 2.8, 8.5):
        doric_col_mats.append(m_parth @ model_trs(cx, cur_y, span_z * 0.5 - 5.5, sx=0.92, sy=1.0, sz=0.92))

    b.add("marble", make_box_verts(1.6, col_h, 44.0), m_parth @ model_trs(-9.2, cur_y + col_h * 0.5, -2.0))
    b.add("marble", make_box_verts(1.6, col_h, 44.0), m_parth @ model_trs(9.2, cur_y + col_h * 0.5, -2.0))
    b.add("marble", make_box_verts(20.0, col_h, 1.8), m_parth @ model_trs(0.0, cur_y + col_h * 0.5, -23.2))
    for sx in (-6.6, 6.6):
        b.add("marble", make_box_verts(6.0, col_h, 1.6), m_parth @ model_trs(sx, cur_y + col_h * 0.5, 19.2))

    # Real Museum 3D Scan of Athena Parthenos seated flush atop 3-Tiered Pentelic Marble Plinth inside Parthenon Cella
    m_ath = m_parth @ model_trs(0.0, cur_y, -4.5)
    b.add("marble", make_box_verts(6.0, 0.45, 5.6), m_ath @ model_trs(0.0, 0.225, 0.0))
    b.add("marble_dark", make_box_verts(5.2, 0.85, 4.9), m_ath @ model_trs(0.0, 0.875, 0.0))
    b.add("marble", make_box_verts(5.5, 0.35, 5.2), m_ath @ model_trs(0.0, 1.475, 0.0))
    v_parth, alb_parth = load_baked_statue(
        "athena_parthenos", target_height=8.6, seat_percentile=1.5, sink_m=0.06,
        clip_below=-0.04, trim_bottom_frac=0.160, center_on_base=True, max_tris=None,
    )
    renderer.register_statue_material("statue_parthenos", alb_parth, fallback_mat="gold", tint=(1.10, 1.04, 0.94), roughness=0.42, metallic=0.28)
    b.add("statue_parthenos", v_parth, m_ath @ model_trs(0.0, 1.65, 0.0))
    wp_ath = m_ath @ np.array([2.2, 7.2, 6.2, 1.0], dtype=np.float32)
    renderer.point_lights.append(((float(wp_ath[0]), float(wp_ath[1]), float(wp_ath[2])), (5.6, 4.2, 2.1), 40.0))

    eb_y = cur_y + col_h
    b.add("marble", make_box_verts(31.8, 1.35, 67.2), m_parth @ model_trs(0.0, eb_y + 0.675, 0.0))
    b.add("marble_dark", make_box_verts(31.2, 1.55, 66.6), m_parth @ model_trs(0.0, eb_y + 2.12, 0.0))
    tx = -14.0
    while tx <= 14.01:
        for tz in (-33.4, 33.4):
            b.add("marble", make_box_verts(0.68, 1.48, 0.35), m_parth @ model_trs(tx, eb_y + 2.12, tz))
        tx += 2.35
    tz = -31.0
    while tz <= 31.01:
        for tx_s in (-15.7, 15.7):
            b.add("marble", make_box_verts(0.35, 1.48, 0.68), m_parth @ model_trs(tx_s, eb_y + 2.12, tz))
        tz += 2.48
    b.add("marble", make_box_verts(33.0, 0.72, 68.4), m_parth @ model_trs(0.0, eb_y + 3.25, 0.0))
    add_pediment_roof("temple_roof", px_p, py_p + eb_y + 3.6, pz_p, 33.0, 4.9, 68.4, rot_y=pry_p)

    # THE ERECHTHEION & CARYATIDS
    ex, ey, ez, ery = -38.0, 46.0, -124.0, 0.14
    m_er = model_trs(ex, ey, ez, ry=ery)
    b.add("marble", make_box_verts(16.5, 1.3, 25.0), m_er @ model_trs(0.0, 0.65, 0.0))
    b.add("marble", make_box_verts(12.8, 8.2, 18.5), m_er @ model_trs(0.0, 5.4, 0.0))
    b.add("marble_dark", make_box_verts(0.45, 5.4, 3.4), m_er @ model_trs(6.42, 4.0, 0.0))
    b.add("bronze", make_box_verts(0.25, 4.8, 2.5), m_er @ model_trs(6.52, 3.7, 0.0))
    for ez_w in (-5.0, 5.0):
        _add_detailed_window(b, -6.42, 6.2, ez_w, rot_y=-math.pi * 0.5, w=1.05, h=1.85, shutter_mat="oak", frame_mat="marble_dark", ground_grille=True)
    for cz in (-7.2, -2.4, 2.4, 7.2):
        doric_col_mats.append(m_er @ model_trs(7.2, 1.3, cz, sx=0.52, sy=0.66, sz=0.52))
    b.add("marble", make_box_verts(16.0, 1.3, 20.5), m_er @ model_trs(0.0, 10.15, 0.0))
    add_pediment_roof("temple_roof", ex, ey + 10.8, ez, 16.0, 2.6, 20.5, rot_y=ery)

    b.add("marble", make_box_verts(10.0, 1.9, 5.5), m_er @ model_trs(1.0, 2.25, 11.8))
    v_cary, alb_cary = load_baked_statue(
        "caryatid", target_height=4.65, seat_percentile=1.2, sink_m=0.03,
        clip_below=-0.08, max_tris=None, center_on_base=True,
    )
    renderer.register_statue_material("statue_caryatid", alb_cary, fallback_mat="marble", tint=(1.22, 1.17, 1.08), roughness=0.56)
    caryatid_mats: list[np.ndarray] = []
    for k in range(6):
        cx = -2.8 + k * 1.52
        caryatid_mats.append(m_er @ model_trs(cx, 3.2, 13.8))
    b.add("marble", make_box_verts(10.4, 1.1, 5.8), m_er @ model_trs(1.0, 8.4, 11.8))

    # Real Museum 3D Scan of Standing Athena Promachos (-22, 46, -104) with trimmed museum slab & smooth patinated bronze
    m_pro = model_trs(-22.0, 46.0, -104.0, ry=0.42)
    b.add("marble", make_box_verts(4.4, 0.45, 4.4), m_pro @ model_trs(0.0, 0.225, 0.0))
    b.add("marble_dark", make_box_verts(3.5, 0.90, 3.5), m_pro @ model_trs(0.0, 0.90, 0.0))
    b.add("marble", make_box_verts(3.8, 0.35, 3.8), m_pro @ model_trs(0.0, 1.525, 0.0))
    v_pro, _ = load_baked_statue(
        "athena_promachos", target_height=6.8, rx=-math.pi * 0.5, seat_percentile=1.0,
        sink_m=0.05, clip_below=-0.04, trim_bottom_frac=0.168, center_on_base=True, max_tris=None,
    )
    renderer.register_statue_material("statue_promachos", None, fallback_mat="marble", tint=(0.82, 0.64, 0.38), roughness=0.40, metallic=0.34)
    b.add("statue_promachos", v_pro, m_pro @ model_trs(0.0, 1.70, 0.0))

    for dx, dz, ry in [(-18.0, -155.0, 0.4), (-16.2, -157.5, -0.7)]:
        b.add("marble_fluted", make_cylinder_verts(1.0, 1.05, 1.75, segs=16), model_trs(dx, 46.9, dz, ry=ry, rz=math.pi * 0.5))

    # ==================== 7. Arch of Hadrian, Temple of Olympian Zeus, Panathenaic Stadium, Philopappos & Aqueduct ====================
    # Authentic 2-Story Arch of Hadrian at (136.0, 16.5, -24.0) guarding Gateway to Olympieion
    had_x, had_y, had_z, had_ry = 136.0, 16.5, -24.0, math.pi * 0.5
    m_had = model_trs(had_x, had_y, had_z, ry=had_ry)
    b.add("seawall", make_box_verts(15.2, 8.0, 4.2), m_had @ model_trs(0.0, -4.0, 0.0))
    b.add("marble", make_arched_wall_verts(13.6, 8.6, 2.8, 1, 5.8, 7.2), m_had)
    b.add("marble_dark", make_box_verts(14.4, 1.35, 3.2), m_had @ model_trs(0.0, 9.25, 0.0))
    # Upper 3-bay Corinthian attic colonnade + central triangular marble pediment
    for hcx in (-5.6, -2.1, 2.1, 5.6):
        doric_col_mats.append(m_had @ model_trs(hcx, 9.9, 0.0, sx=0.38, sy=0.44, sz=0.38))
    b.add("marble", make_box_verts(13.4, 1.15, 2.8), m_had @ model_trs(0.0, 15.8, 0.0))
    b.add("marble", make_triangular_prism_verts(6.0, 1.85, 2.8), m_had @ model_trs(0.0, 16.38, 0.0))

    # TEMPLE OF OLYMPIAN ZEUS (OLYMPIEION) at (192.0, 16.5, -24.0) — Massive 17m Corinthian Sanctuary!
    ox_z, oy_z, oz_z = 192.0, 16.5, -24.0
    b.add("seawall", make_box_verts(84.0, 8.0, 52.0), model_trs(ox_z, oy_z - 2.5, oz_z))
    b.add("paving", make_box_verts(82.0, 0.6, 50.0, uv_scale=0.14), model_trs(ox_z, oy_z + 1.5, oz_z))
    oy_deck = oy_z + 1.8
    # 3-stepped Pentelic marble crepidoma (70m x 36m)
    for sw, sh, sd, sy_off in [(70.0, 0.6, 36.0, 0.3), (68.2, 0.6, 34.2, 0.9), (66.4, 0.6, 32.4, 1.5)]:
        b.add("marble", make_box_verts(sw, sh, sd), model_trs(ox_z, oy_deck + sy_off, oz_z))
    oy_col = oy_deck + 1.8
    # Monumental Sanctuary Pedestal + Real Museum Statue of Olympian Zeus seated cleanly inside widened marble tiers
    b.add("marble_dark", make_box_verts(11.2, 1.2, 7.6), model_trs(ox_z - 2.0, oy_col + 0.6, oz_z))
    b.add("marble", make_box_verts(10.2, 1.2, 6.6), model_trs(ox_z - 2.0, oy_col + 1.8, oz_z))
    v_zeus, alb_zeus = load_baked_statue(
        "zeus_olympia", target_height=9.2, ry=math.pi * 0.5, seat_percentile=1.8,
        sink_m=0.06, clip_below=-0.12, trim_bottom_frac=0.06, center_on_base=True, max_tris=None,
    )
    renderer.register_statue_material("statue_zeus", alb_zeus, fallback_mat="marble", tint=(1.04, 0.99, 0.90), roughness=0.52)
    b.add("statue_zeus", v_zeus, model_trs(ox_z - 2.0, oy_col + 2.4, oz_z))
    # Main cluster of 13 towering 17m Corinthian fluted columns with surviving heavy marble architrave
    oly_xs = [ox_z - 16.0 + k * 7.2 for k in range(6)]
    oly_zs = [oz_z - 11.5, oz_z - 5.5, oz_z + 11.5]
    for cxi, cx in enumerate(oly_xs):
        for czi, cz in enumerate(oly_zs):
            # Authentic clustered survival: outer & southern sanctuary cluster + isolated west corner pair
            if (cxi >= 1 and czi in (0, 2)) or (cxi in (2, 3, 4) and czi == 1) or (cxi == 0 and czi == 0):
                doric_col_mats.append(model_trs(cx, oy_col, cz, sx=1.12, sy=1.36, sz=1.12))
                b.add("marble", make_box_verts(2.8, 0.95, 2.8), model_trs(cx, oy_col + 17.0, cz))
    # Continuous surviving marble architrave lintels uniting the eastern Olympieion clusters
    b.add("marble", make_box_verts(32.5, 1.85, 2.6), model_trs(ox_z + 5.6, oy_col + 18.2, oz_z - 11.5))
    b.add("marble", make_box_verts(32.5, 1.85, 2.6), model_trs(ox_z + 5.6, oy_col + 18.2, oz_z + 11.5))
    b.add("marble", make_box_verts(18.0, 1.85, 2.6), model_trs(ox_z + 5.6, oy_col + 18.2, oz_z - 5.5))
    # Iconic 19th-century fallen column broken into aligned fluted drums on the sanctuary plaza
    for dk in range(6):
        b.add("marble_fluted", make_cylinder_verts(1.12, 1.15, 2.0, segs=16),
              model_trs(ox_z - 22.0 + dk * 2.35, oy_col + 1.12, oz_z + 2.5 + dk * 0.25, ry=0.12, rz=math.pi * 0.5))

    # PANATHENAIC MARBLE STADIUM (KALLIMARMARO) at (242.0, 20.5, -148.0) — Iconic All-White U-Shaped Marble Arena!
    sx_k, sy_k, sz_k = 242.0, 20.5, -148.0
    b.add("seawall", make_box_verts(56.0, 8.0, 108.0), model_trs(sx_k, sy_k - 3.5, sz_k))
    b.add("paving", make_box_verts(26.5, 0.5, 96.0, uv_scale=0.16), model_trs(sx_k, sy_k + 0.5, sz_k + 4.0))
    # Central ancient turning-post spine (spina) & starting line
    b.add("marble", make_box_verts(1.0, 0.5, 58.0), model_trs(sx_k, sy_k + 0.9, sz_k + 4.0))
    for tz_k in (sz_k - 25.0, sz_k + 33.0):
        b.add("marble", make_cylinder_verts(0.75, 0.35, 3.2, segs=12), model_trs(sx_k, sy_k + 0.9, tz_k))
    # 12 tiered all-white Pentelic marble grandstands (West, East & semicircular Northern Sphendone)
    sphend_z = sz_k - 22.0
    for t in range(12):
        r_in = 13.0 + t * 1.15
        r_out = r_in + 1.22
        step_h = (t + 1) * 0.95
        mat_st = "marble" if t % 2 == 0 else "marble_dark"
        # Northern U-turn horseshoe curve (theta pi -> 2pi gives z <= 0 -> -Z north!)
        b.add(mat_st, make_arc_step_verts(r_in, r_out, step_h, math.pi, math.pi * 2.0, segs=26),
              model_trs(sx_k, sy_k + 0.7, sphend_z))
        # West & East straight marble grandstands extending South to z = sz_k + 48
        tier_len = 70.0
        tier_zc = sphend_z + tier_len * 0.5
        for side in (-1.0, 1.0):
            b.add(mat_st, make_box_verts(1.22, step_h, tier_len),
                  model_trs(sx_k + side * (r_in + 0.61), sy_k + 0.7 + step_h * 0.5, tier_zc))
    # Upper white marble stadium rim gallery & entrance propylon piers
    b.add("marble", make_box_verts(2.4, 2.2, 71.0), model_trs(sx_k - 27.2, sy_k + 12.8, sphend_z + 35.0))
    b.add("marble", make_box_verts(2.4, 2.2, 71.0), model_trs(sx_k + 27.2, sy_k + 12.8, sphend_z + 35.0))
    b.add("marble", make_box_verts(3.2, 6.2, 3.2), model_trs(sx_k - 14.5, sy_k + 3.6, sz_k + 49.0))
    b.add("marble", make_box_verts(3.2, 6.2, 3.2), model_trs(sx_k + 14.5, sy_k + 3.6, sz_k + 49.0))

    # PHILOPAPPOS MONUMENT crowning SW Limestone Hill (-282.0, 42.0, 18.0, ry=0.68)
    ph_x, ph_y, ph_z, ph_ry = -282.0, 42.0, 18.0, 0.68
    m_ph = model_trs(ph_x, ph_y, ph_z, ry=ph_ry)
    b.add("seawall", make_box_verts(15.0, 9.0, 8.0), m_ph @ model_trs(0.0, -4.5, 0.0))
    b.add("marble_dark", make_box_verts(13.6, 2.6, 5.2), m_ph @ model_trs(0.0, 1.3, 0.0))
    b.add("marble", make_box_verts(12.2, 7.8, 2.2), m_ph @ model_trs(0.0, 6.5, -0.6))
    for px_f in (-5.2, -1.8, 1.8, 5.2):
        b.add("marble_fluted", make_cylinder_verts(0.45, 0.38, 7.8, segs=12), m_ph @ model_trs(px_f, 2.6, 0.65))
    for nx_f in (-3.5, 0.0, 3.5):
        caryatid_mats.append(m_ph @ model_trs(nx_f, 4.4, 0.55) @ model_trs(0.0, 0.0, 0.0, sx=0.60, sy=0.58, sz=0.60))
    b.add("marble", make_box_verts(13.2, 1.4, 3.0), m_ph @ model_trs(0.0, 11.1, -0.4))

    # Two-tier stone aqueduct spanning Rear Athens Valley (z = -255, centered cleanly at x = 0!)
    aq_z = -255.0
    aq_top_y = acropolis_terrain_height(0.0, aq_z) + 23.5
    aq_x = -216.0
    while aq_x <= 216.5:
        span = 36.0
        bot_y = acropolis_terrain_height(aq_x, aq_z) - 2.5
        low_h = max(6.0, aq_top_y - 10.5 - bot_y)
        b.add("seawall", make_arched_wall_verts(span, low_h, 3.4, 3, 8.4, low_h * 0.72), model_trs(aq_x, bot_y, aq_z))
        b.add("marble", make_box_verts(span + 0.4, 0.9, 3.8), model_trs(aq_x, aq_top_y - 10.05, aq_z))
        b.add("seawall", make_arched_wall_verts(span, 8.6, 2.8, 6, 3.8, 6.2), model_trs(aq_x, aq_top_y - 9.6, aq_z))
        b.add("marble", make_box_verts(span + 0.5, 1.4, 3.3), model_trs(aq_x, aq_top_y - 0.3, aq_z))
        aq_x += span

    # Outer City Long Walls framing West (x=-258, extended north to -468) & East (x=+298) with coping walkway & outer battlements
    for wall_x in (-258.0, 298.0):
        wz = -468.0 if wall_x < 0 else -360.0
        par_off = -1.35 if wall_x < 0 else 1.35
        while wz <= 30.0:
            wy = acropolis_terrain_height(wall_x, wz) - 2.0
            b.add("seawall", make_box_verts(3.4, 11.5, 38.0), model_trs(wall_x, wy + 5.75, wz))
            b.add("marble", make_box_verts(3.8, 0.35, 38.0), model_trs(wall_x, wy + 11.55, wz))
            for mz_b in (-15.0, -9.0, -3.0, 3.0, 9.0, 15.0):
                b.add("seawall", make_box_verts(0.85, 1.1, 2.6), model_trs(wall_x + par_off, wy + 12.25, wz + mz_b))
            wz += 36.0

    # ==================== 8. Connected Paved Street Network & Walkable Mountain Trails (Intersection- & Plaza-Clean) ====================
    road_segments: list[tuple[float, float, float, float, float]] = []
    road_seg_meta: list[tuple[int, int]] = []
    trail_segments: list[tuple[float, float, float, float]] = []
    planned_roads: list[tuple[int, list[tuple[float, float]], float, str, str, bool, bool]] = []
    oil_lamp_mats: list[np.ndarray] = []

    def closest_point_on_seg(px: float, pz: float, ax: float, az: float, bx: float, bz: float) -> tuple[float, float, float]:
        vx, vz = bx - ax, bz - az
        wx, wz = px - ax, pz - az
        denom = vx * vx + vz * vz
        if denom < 1e-6:
            return math.hypot(wx, wz), ax, az
        t = max(0.0, min(1.0, (wx * vx + wz * vz) / denom))
        cx, cz = ax + t * vx, az + t * vz
        return math.hypot(px - cx, pz - cz), cx, cz

    def dist_point_to_seg(px: float, pz: float, ax: float, az: float, bx: float, bz: float) -> float:
        return closest_point_on_seg(px, pz, ax, az, bx, bz)[0]

    def is_in_paved_plaza(px: float, pz: float, pad: float = 0.0) -> bool:
        if abs(px) <= 113.5 - pad and -23.5 + pad <= pz <= 49.5 - pad:
            return True
        if abs(px) <= 171.5 - pad and 72.5 + pad <= pz <= 108.5 - pad:
            return True
        return False

    def _road_surface_y(x: float, z: float) -> float:
        if math.hypot(x + 127.2, z + 10.5) < 4.5:
            return 26.0
        if abs(x) <= 115.0 and -24.0 <= z <= 50.0:
            return 12.02
        if abs(x) <= 172.0 and 72.0 <= z <= 108.0:
            return 3.22
        return acropolis_terrain_height(x, z) + 0.08

    def add_paved_road(
        pts: list[tuple[float, float]],
        width: float = 7.5,
        mat_key: str = "paving",
        curb_mat: str = "marble_dark",
        step_mode: bool = False,
        add_lamps: bool = False,
    ):
        """Registers a road polyline so Pass 2 trims overlapping intersection curbs & plazas cleanly."""
        rid = len(planned_roads)
        planned_roads.append((rid, pts, width, mat_key, curb_mat, step_mode, add_lamps))
        hw = width * 0.5
        for i in range(len(pts) - 1):
            x0, z0 = pts[i]
            x1, z1 = pts[i + 1]
            if math.hypot(x1 - x0, z1 - z0) >= 0.5:
                road_segments.append((x0, z0, x1, z1, hw))
                road_seg_meta.append((rid, i))
                if step_mode:
                    trail_segments.append((x0, z0, x1, z1))

    def _hits_other_road(px: float, pz: float, my_rid: int, my_si: int, pad: float = 0.55) -> bool:
        for (ax, az, bx, bz, rhw), (o_rid, o_si) in zip(road_segments, road_seg_meta):
            if o_rid == my_rid and abs(o_si - my_si) <= 1:
                continue
            if dist_point_to_seg(px, pz, ax, az, bx, bz) < (rhw + pad):
                return True
        return False

    def build_planned_roads():
        """Pass 2: emits continuous road ribbons, omitting curbs inside plazas & perpendicular junctions, placing forged oil lanterns."""
        def _emit_quad(bucket_key: str, p00, p10, p01, p11, uv00, uv10, uv01, uv11, ao0=0.95, ao1=0.95, tint_rgb=(1.0, 1.0, 1.0)):
            e1 = (p10[0] - p00[0], p10[1] - p00[1], p10[2] - p00[2])
            e2 = (p11[0] - p00[0], p11[1] - p00[1], p11[2] - p00[2])
            nx = e1[1] * e2[2] - e1[2] * e2[1]
            ny = e1[2] * e2[0] - e1[0] * e2[2]
            nz = e1[0] * e2[1] - e1[1] * e2[0]
            nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
            nx, ny, nz = nx / nl, ny / nl, nz / nl
            c0r, c0g, c0b = ao0 * tint_rgb[0], ao0 * tint_rgb[1], ao0 * tint_rgb[2]
            c1r, c1g, c1b = ao1 * tint_rgb[0], ao1 * tint_rgb[1], ao1 * tint_rgb[2]
            verts = np.array([
                [p00[0], p00[1], p00[2], nx, ny, nz, uv00[0], uv00[1], c0r, c0g, c0b],
                [p10[0], p10[1], p10[2], nx, ny, nz, uv10[0], uv10[1], c0r, c0g, c0b],
                [p11[0], p11[1], p11[2], nx, ny, nz, uv11[0], uv11[1], c1r, c1g, c1b],
                [p00[0], p00[1], p00[2], nx, ny, nz, uv00[0], uv00[1], c0r, c0g, c0b],
                [p11[0], p11[1], p11[2], nx, ny, nz, uv11[0], uv11[1], c1r, c1g, c1b],
                [p01[0], p01[1], p01[2], nx, ny, nz, uv01[0], uv01[1], c1r, c1g, c1b],
            ], dtype=np.float32)
            b.add(bucket_key, verts)

        curb_w = 0.44
        curb_h = 0.18
        wall_drop = 3.4
        uv_s = 0.16
        for rid, pts, width, mat_key, curb_mat, step_mode, add_lamps in planned_roads:
            hw = width * 0.5
            for i in range(len(pts) - 1):
                x0, z0 = pts[i]
                x1, z1 = pts[i + 1]
                dx_s, dz_s = x1 - x0, z1 - z0
                seg_total = math.hypot(dx_s, dz_s)
                if seg_total < 0.5:
                    continue
                n_sub = max(1, int(math.ceil(seg_total / (2.5 if step_mode else 3.8))))
                ang_y = math.atan2(dx_s, dz_s)
                fx, fz = dx_s / seg_total, dz_s / seg_total
                rx_u, rz_u = -fz, fx
                lx_u, lz_u = fz, -fx
                # Tiny vertical tie-breaker on EW crossings so coplanar deck triangles never Z-fight
                deck_bias = 0.016 if abs(dx_s) > abs(dz_s) else 0.0

                y_seg0 = _road_surface_y(x0, z0) + 0.18 + deck_bias
                y_seg1 = _road_surface_y(x1, z1) + 0.18 + deck_bias
                stations = []
                for k in range(n_sub + 1):
                    t = k / n_sub
                    xc, zc = x0 + dx_s * t, z0 + dz_s * t
                    xL, zL = xc + lx_u * hw, zc + lz_u * hw
                    xR, zR = xc + rx_u * hw, zc + rz_u * hw
                    xLo, zLo = xc + lx_u * (hw + curb_w), zc + lz_u * (hw + curb_w)
                    xRo, zRo = xc + rx_u * (hw + curb_w), zc + rz_u * (hw + curb_w)

                    if step_mode:
                        # Follow smooth stair line while ensuring terrain crest never buries treads!
                        y_lin = y_seg0 + (y_seg1 - y_seg0) * t
                        yM_t = _road_surface_y(xc, zc) + 0.18 + deck_bias
                        y_cur = max(y_lin, yM_t)
                        yL = y_cur
                        yR = y_cur
                        yM = y_cur + 0.02
                    else:
                        yM_t = _road_surface_y(xc, zc)
                        yL_t = _road_surface_y(xL, zL)
                        yR_t = _road_surface_y(xR, zR)
                        yL = max(yL_t, yM_t - 0.55) + 0.18 + deck_bias
                        yR = max(yR_t, yM_t - 0.55) + 0.18 + deck_bias
                        yM = max(yM_t + 0.18 + deck_bias, (yL + yR) * 0.5) + 0.03
                    w_drop = 14.0 if step_mode else wall_drop
                    stations.append((
                        t * seg_total,
                        (xLo, yL + curb_h, zLo), (xLo, yL - w_drop, zLo),
                        (xL, yL + curb_h, zL), (xL, yL, zL),
                        (xc, yM, zc),
                        (xR, yR, zR), (xR, yR + curb_h, zR),
                        (xRo, yR + curb_h, zRo), (xRo, yR - w_drop, zRo),
                    ))

                lamp_dist = 0.0
                for k in range(n_sub):
                    s0, LoT0, LoB0, LiT0, L0, M0, R0, RiT0, RoT0, RoB0 = stations[k]
                    s1, LoT1, LoB1, LiT1, L1, M1, R1, RiT1, RoT1, RoB1 = stations[k + 1]
                    if is_in_paved_plaza(M0[0], M0[2], pad=0.5) and is_in_paved_plaza(M1[0], M1[2], pad=0.5):
                        continue
                    v0, v1 = s0 * uv_s, s1 * uv_s
                    uL, uM, uR = -hw * uv_s, 0.0, hw * uv_s

                    h_len = s1 - s0
                    dy_seg = M1[1] - M0[1]
                    slope_seg = abs(dy_seg) / max(0.1, h_len)
                    mx_c, mz_c = (M0[0] + M1[0]) * 0.5, (M0[2] + M1[2]) * 0.5
                    in_junction = (not step_mode) and _hits_other_road(mx_c, mz_c, rid, i, pad=0.65)
                    use_steps = ((slope_seg > 0.24) or (step_mode and slope_seg > 0.14)) and not in_junction
                    if not use_steps:
                        _emit_quad(mat_key, L0, M0, L1, M1, (uL, v0), (uM, v0), (uL, v1), (uM, v1), ao0=0.92, ao1=0.92)
                        _emit_quad(mat_key, M0, R0, M1, R1, (uM, v0), (uR, v0), (uM, v1), (uR, v1), ao0=0.92, ao1=0.92)

                    # Emit left curb & bank ONLY outside intersections and plazas!
                    mxL, mzL = 0.5 * (L0[0] + L1[0]), 0.5 * (L0[2] + L1[2])
                    if not _hits_other_road(mxL, mzL, rid, i, pad=0.55) and not is_in_paved_plaza(mxL, mzL, pad=-0.3):
                        _emit_quad(curb_mat, LoT0, LiT0, LoT1, LiT1, (0.0, v0), (0.12, v0), (0.0, v1), (0.12, v1), ao0=0.95, ao1=0.95)
                        _emit_quad(curb_mat, LiT0, L0, LiT1, L1, (0.0, v0), (0.1, v0), (0.0, v1), (0.1, v1), ao0=0.72, ao1=0.72)
                        _emit_quad("seawall", LoB1, LoB0, LoT1, LoT0, (v1, 0.0), (v0, 0.0), (v1, 0.85), (v0, 0.85), ao0=0.45, ao1=0.88)

                    # Emit right curb & bank ONLY outside intersections and plazas!
                    mxR, mzR = 0.5 * (R0[0] + R1[0]), 0.5 * (R0[2] + R1[2])
                    if not _hits_other_road(mxR, mzR, rid, i, pad=0.55) and not is_in_paved_plaza(mxR, mzR, pad=-0.3):
                        _emit_quad(curb_mat, RiT0, RoT0, RiT1, RoT1, (0.0, v0), (0.12, v0), (0.0, v1), (0.12, v1), ao0=0.95, ao1=0.95)
                        _emit_quad(curb_mat, R0, RiT0, R1, RiT1, (0.0, v0), (0.1, v0), (0.0, v1), (0.1, v1), ao0=0.72, ao1=0.72)
                        _emit_quad("seawall", RoB0, RoB1, RoT0, RoT1, (v0, 0.0), (v1, 0.0), (v0, 0.85), (v1, 0.85), ao0=0.45, ao1=0.88)

                    # Convert ANY steep street/trail segment automatically into walkable horizontal stone stair treads + safety parapets!
                    if use_steps:
                        n_st = max(2, min(10, int(math.ceil(abs(dy_seg) / 0.28))))
                        step_d = (h_len / n_st) + 0.16
                        riser_h = abs(dy_seg) / n_st
                        block_h = riser_h + (14.0 if step_mode else 0.65)
                        for st_k in range(n_st):
                            st_t = (st_k + 0.5) / n_st
                            sx_s = M0[0] + (M1[0] - M0[0]) * st_t
                            sz_s = M0[2] + (M1[2] - M0[2]) * st_t
                            sy_s = M0[1] + dy_seg * st_t + 0.06
                            mat_t = str(rng_stairs.choice(["paving", "marble", "marble_dark"]))
                            b.add(mat_t, make_box_verts(width + 0.08, block_h, step_d),
                                  model_trs(sx_s, sy_s - block_h * 0.5 + riser_h * 0.45, sz_s, ry=ang_y))
                        # Raise cliff-side stone safety parapets ONLY outside intersections, plazas & trail bend landings!
                        if slope_seg > 0.24:
                            near_bend = step_mode and len(pts) > 2 and (
                                (k == 0 and i > 0) or (k == n_sub - 1 and i < len(pts) - 2)
                            )
                            p_len = math.hypot(h_len, dy_seg) * (0.72 if near_bend else 1.0) + 0.15
                            p_pitch = -math.atan2(dy_seg, h_len)
                            for side_p, p_edge in [(L0, L1), (R0, R1)]:
                                t_mid_p = 0.64 if (k == 0 and i > 0 and step_mode) else (0.36 if (k == n_sub - 1 and i < len(pts) - 2 and step_mode) else 0.5)
                                px_p = side_p[0] + (p_edge[0] - side_p[0]) * t_mid_p
                                py_p = side_p[1] + (p_edge[1] - side_p[1]) * t_mid_p
                                pz_p = side_p[2] + (p_edge[2] - side_p[2]) * t_mid_p
                                if _hits_other_road(px_p, pz_p, rid, i, pad=1.35) or is_in_paved_plaza(px_p, pz_p, pad=-0.35):
                                    continue
                                b.add("seawall", make_box_verts(0.46, 0.72, p_len), model_trs(px_p, py_p + 0.36, pz_p, ry=ang_y, rx=p_pitch))
                                b.add("marble", make_box_verts(0.52, 0.14, p_len), model_trs(px_p, py_p + 0.76, pz_p, ry=ang_y, rx=p_pitch))

                    lamp_dist += h_len
                    if add_lamps and lamp_dist >= 34.0:
                        lamp_dist = 0.0
                        lx_p = (LoT0[0] + LoT1[0]) * 0.5
                        lz_p = (LoT0[2] + LoT1[2]) * 0.5
                        ly_p = (LoT0[1] + LoT1[1]) * 0.5
                        if not _hits_other_road(lx_p, lz_p, rid, i, pad=2.4) and not is_in_paved_plaza(lx_p, lz_p):
                            oil_lamp_mats.append(model_trs(lx_p, ly_p, lz_p, ry=math.atan2(rx_u, rz_u)))

            # Emit level circular paved stone turning landings anchored -14m at every bend of stepped trails
            if step_mode and len(pts) > 2:
                for vx_t, vz_t in pts[1:-1]:
                    vy_t = _road_surface_y(vx_t, vz_t) + 0.18
                    r_pad = width * 0.65
                    b.add("seawall", make_cylinder_verts(r_pad + 0.25, r_pad + 0.15, 14.0, segs=14, ao_bot=0.45),
                          model_trs(vx_t, vy_t - 14.0, vz_t))
                    b.add(mat_key, make_cylinder_verts(r_pad, r_pad, 0.22, segs=14),
                          model_trs(vx_t, vy_t - 0.12, vz_t))

    # City-wide connected paved avenues & mountain trails:
    urban_streets_for_buildings: list[tuple[float, float, float, float, float]] = []

    def add_city_street(pts: list[tuple[float, float]], width: float = 7.5, add_lamps: bool = False):
        add_paved_road(pts, width=width, add_lamps=add_lamps)
        for i in range(len(pts) - 1):
            urban_streets_for_buildings.append((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], width))

    # (1) Sacred Hill Straight Monumental Staircase to Temple of Hephaestus Front Entrance (-127.2, 26.0, -10.5)
    add_paved_road([(-104.0, -4.0), (-127.2, -10.5)], width=8.2, mat_key="marble", step_mode=True, add_lamps=True)

    # (2) West Plaka Street Grid (cleanly bounded around Agora x=-114 & Hephaestus Sacred Hill -132,-32)
    add_city_street([(-124.0, 72.0), (-124.0, 52.0)], width=8.0)
    add_city_street([(-124.0, 48.0), (-124.0, 6.0)], width=8.0, add_lamps=True)
    add_city_street([(-124.0, -76.0), (-124.0, -162.0)], width=8.0, add_lamps=True)
    add_city_street([(-176.0, 72.0), (-176.0, -162.0)], width=7.5)
    add_city_street([(-226.0, 62.0), (-226.0, -162.0)], width=7.0)
    for wz_r in (48.0, 22.0, 6.0):
        add_city_street([(-114.0, wz_r), (-248.0, wz_r)], width=6.4)
    add_city_street([(-162.0, -34.0), (-248.0, -34.0)], width=6.4)
    for wz_r in (-76.0, -112.0, -146.0):
        add_city_street([(-124.0, wz_r), (-248.0, wz_r)], width=6.4)

    # (3) East Quarter, Hadrian's Arch, Olympieion & Panathenaic Stadium Avenue Network (zero plaza overlap!)
    add_paved_road([(114.0, 10.0), (126.0, 10.0), (126.0, -206.0)], width=8.0, add_lamps=True)
    add_city_street([(126.0, 72.0), (126.0, 10.0)], width=8.0)
    add_city_street([(178.0, 72.0), (178.0, 12.0)], width=7.5)
    add_city_street([(228.0, 62.0), (228.0, 12.0)], width=7.0)
    add_city_street([(276.0, 62.0), (276.0, -206.0)], width=7.2, add_lamps=True)
    for ez_r in (48.0, 22.0, 12.0):
        add_city_street([(114.0, ez_r), (276.0, ez_r)], width=6.6)
    # Ceremonial Hadrian's Arch & Olympieion West Boulevard + North Stadium Approach
    add_paved_road([(114.0, -24.0), (148.0, -24.0)], width=7.6, mat_key="marble", add_lamps=True)
    add_city_street([(126.0, -76.0), (242.0, -76.0)], width=7.4, add_lamps=True)
    add_paved_road([(242.0, -76.0), (242.0, -96.0)], width=10.5, mat_key="marble", add_lamps=True)
    add_city_street([(126.0, -206.0), (276.0, -206.0)], width=6.8)

    # (4) Acropolis Northern Perimeter Ring Road (Peripatos connecting West & East Quarters behind Acropolis)
    add_city_street([(-124.0, -146.0), (-96.0, -222.0), (96.0, -222.0), (126.0, -146.0)], width=8.0, add_lamps=True)

    # Palaestra Stadium-North Side Access Lane in East Quarter (126,-148 -> 150,-148)
    add_city_street([(126.0, -148.0), (150.0, -148.0)], width=6.4)

    # (5) Expanded Rear North Metropolis & East-North Avenue Grid — clipped cleanly outside Mount Lycabettus foothill slope!
    add_city_street([(0.0, -222.0), (0.0, -462.0)], width=7.8, add_lamps=True)
    for nx_r, w_n, z_end in [
        (-196.0, 7.2, -454.0), (-150.0, 6.2, -454.0), (-108.0, 7.6, -454.0), (-54.0, 6.2, -454.0),
        (54.0, 6.2, -454.0), (108.0, 7.6, -422.0), (150.0, 6.2, -334.0), (196.0, 7.2, -304.0), (240.0, 6.8, -304.0),
    ]:
        add_city_street([(nx_r, -222.0 if nx_r < 210.0 else -206.0), (nx_r, z_end)], width=w_n, add_lamps=(abs(nx_r) == 108.0))
    for nz_r, x_hi in [
        (-222.0, 289.0), (-242.0, 289.0), (-276.0, 289.0), (-304.0, 289.0),
        (-334.0, 150.0), (-364.0, 108.0), (-392.0, 108.0), (-422.0, 108.0), (-452.0, 54.0),
    ]:
        add_city_street([(-246.0, nz_r), (x_hi, nz_r)], width=6.8, add_lamps=(nz_r in (-304.0, -364.0, -422.0)))
    # Gentle Lycabettus Foothill Boulevard connecting eastern NE grid cleanly into spiral trailhead at (150, -334)
    add_city_street([(54.0, -452.0), (108.0, -422.0)], width=6.8, add_lamps=True)
    add_city_street([(108.0, -392.0), (128.0, -364.0), (150.0, -334.0)], width=6.8, add_lamps=True)

    # (6) Long Wall Garrison Patrol Roads (direct walkable road access to every West & East Watchtower!)
    add_city_street([(-249.0, 22.0), (-249.0, -452.0)], width=5.8, add_lamps=True)
    add_city_street([(-249.0, -222.0), (-246.0, -222.0)], width=5.8)
    add_city_street([(-249.0, -304.0), (-246.0, -304.0)], width=5.8)
    add_city_street([(-249.0, -364.0), (-246.0, -364.0)], width=5.8)
    add_city_street([(-249.0, -422.0), (-246.0, -422.0)], width=5.8)
    add_city_street([(-249.0, -452.0), (-246.0, -452.0)], width=5.8)
    add_city_street([(289.0, 22.0), (289.0, -310.0)], width=5.8, add_lamps=True)
    add_city_street([(276.0, 22.0), (289.0, 22.0)], width=5.8)
    add_city_street([(276.0, -76.0), (289.0, -76.0)], width=5.8)
    add_city_street([(276.0, -206.0), (289.0, -206.0)], width=5.8)

    # (7) True Non-Overlapping Monotonic Stone Mountain Trails (Lycabettus Spiral + Philopappos + NW Ridge)
    _lyc_cx, _lyc_cz = 245.0, -455.0
    _lyc_r0 = math.hypot(150.0 - _lyc_cx, -334.0 - _lyc_cz)
    _lyc_a0 = math.atan2(-334.0 - _lyc_cz, 150.0 - _lyc_cx)
    _lyc_pts = [(150.0, -334.0)]
    for _lk in range(1, 37):
        _lt = _lk / 36.0
        _lang = _lyc_a0 - _lt * (2.42 * math.pi * 2.0)
        _lr = _lyc_r0 * (1.0 - _lt) + 13.5 * _lt
        _lyc_pts.append((round(_lyc_cx + math.cos(_lang) * _lr, 2), round(_lyc_cz + math.sin(_lang) * _lr, 2)))
    add_paved_road(_lyc_pts, width=5.2, mat_key="marble", step_mode=True, add_lamps=True)
    add_paved_road(
        [(-249.0, 22.0), (-249.0, 36.0), (-268.0, 44.0), (-296.0, 36.0), (-304.0, 16.0), (-286.0, 6.0)],
        width=4.8, mat_key="marble", step_mode=True, add_lamps=True,
    )
    add_paved_road(
        [(-249.0, -146.0), (-276.0, -166.0), (-302.0, -196.0), (-314.0, -230.0), (-306.0, -264.0)],
        width=5.2, mat_key="marble", step_mode=True, add_lamps=True,
    )

    build_planned_roads()

    # Harbor & Agora Hero Wrought-Iron Olive-Oil Street Lanterns
    for lx, ly, lz, lry in [
        (-12, 3.2, 98, math.pi), (12, 3.2, 98, math.pi), (-32, 3.2, 98, math.pi), (32, 3.2, 98, math.pi),
        (-78, 3.2, 98, math.pi), (78, 3.2, 98, math.pi),
        (-16, 12.0, 32, math.pi * 0.5), (16, 12.0, 32, -math.pi * 0.5),
        (-16, 12.0, -4, math.pi * 0.5), (16, 12.0, -4, -math.pi * 0.5),
    ]:
        oil_lamp_mats.append(model_trs(lx, ly, lz, ry=lry))
    renderer.point_lights.append(((-16.0, 18.0, 14.0), (9.0, 6.2, 2.8), 34.0))
    renderer.point_lights.append(((16.0, 18.0, 14.0), (9.0, 6.2, 2.8), 34.0))

    # ==================== 9. 29 Architectural Templates (Civic, Daily-Life Functional, New / Aged / Ruins) ====================
    tpl_specs = {
        "house_blue": make_mediterranean_house_template("shutter_blue", "stucco", "terracotta"),
        "house_fresh": make_mediterranean_house_template("shutter_blue", "stucco_cream", "terracotta"),
        "house_ochre": make_mediterranean_house_template("shutter_red", "stucco_ochre", "temple_roof"),
        "house_rose": make_mediterranean_house_template("shutter_green", "stucco_rose", "terracotta"),
        "house_aged": make_mediterranean_house_template("oak", "stucco_aged", "roof_aged"),
        "tall_ochre": make_tall_townhouse_template("stucco_ochre", "shutter_green", "cloth_crimson", "terracotta"),
        "tall_rose": make_tall_townhouse_template("stucco_terracotta", "shutter_blue", "cloth_cobalt", "temple_roof"),
        "cycladic_blue": make_cycladic_stepped_house_template("shutter_blue"),
        "cycladic_crimson": make_cycladic_stepped_house_template("cloth_crimson"),
        "cycladic_dome_blue": make_cycladic_dome_villa_template("shutter_blue", "shutter_blue"),
        "cycladic_dome_copper": make_cycladic_dome_villa_template("shutter_green", "dome_copper"),
        "tavern_crimson": make_terracotta_tavern_template("cloth_crimson"),
        "tavern_cobalt": make_terracotta_tavern_template("cloth_cobalt"),
        "aged_plaka": make_aged_plaka_house_template(),
        "stone_tower": make_stone_tower_house_template(),
        "ruin_colonnade": make_ancient_ruin_colonnade_template(),
        "courtyard": make_courtyard_villa_template("stucco_ochre", "terracotta"),
        "warehouse": make_harbor_warehouse_template("roof_slate"),
        "church": make_byzantine_church_template(),
        "civic": make_civic_hall_template(),
        "watchtower": make_watchtower_template(),
        "bathhouse_hammam": make_bathhouse_hammam_template(),
        "public_latrine": make_public_latrine_template(),
        "covered_bazaar": make_covered_bazaar_template(),
        "bakery_oven": make_bakery_oven_template(),
        "blacksmith_forge": make_blacksmith_forge_template(),
        "pottery_kiln": make_pottery_kiln_template(),
        "palaestra_gym": make_palaestra_gymnasium_template(),
        "caravanserai_inn": make_caravanserai_inn_template(),
    }
    inst_mats: dict[str, list[np.ndarray]] = {k: [] for k in tpl_specs}
    inst_tints: dict[str, list[tuple[float, float, float]]] = {k: [] for k in tpl_specs}
    placed_spots: list[tuple[float, float, float]] = []

    def is_clear_building_spot(
        x: float,
        z: float,
        r: float,
        check_slope: bool = True,
        check_roads: bool = True,
        r_road: float | None = None,
        check_plaza: bool = True,
    ) -> bool:
        if z > 96.0 or z < -472.0 or abs(x) > 305.0:
            return False
        if check_plaza and abs(x) < 118.0 and -28.0 <= z <= 74.0:
            return False
        if abs(x) < 82.0 and -208.0 <= z <= -24.0:
            return False
        if math.hypot(x - 58.0, z + 44.0) < 35.0:
            return False
        if math.hypot(x - 100.0, z + 112.0) < 35.0:
            return False
        # Protect Stoa of Eumenes gallery & SE Acropolis slope corridor between Odeon & Dionysus
        if 52.0 <= x <= 114.0 and -124.0 <= z <= -36.0:
            return False
        if math.hypot(x + 132.0, z + 32.0) < 38.0:
            return False
        # Protect Hadrian's Arch, Olympieion Sanctuary Plateau & Panathenaic Marble Stadium!
        if math.hypot(x - 136.0, z + 24.0) < 15.0:
            return False
        if abs(x - 192.0) < 48.0 + r and abs(z + 24.0) < 33.0 + r:
            return False
        if abs(x - 242.0) < 34.0 + r and -204.0 - r < z < -86.0 + r:
            return False
        if -270.0 <= z <= -240.0 and abs(x) <= 238.0:
            return False
        # Stay clear of West/East Long Walls
        if abs(x + 258.0) < 11.5 or abs(x - 298.0) < 11.5:
            return False
        # Strictly protect every paved street & mountain trail using accurate forward/back depth margin!
        road_clear = r_road if r_road is not None else r
        if check_roads:
            for ax, az, bx, bz, rhw in road_segments:
                if dist_point_to_seg(x, z, ax, az, bx, bz) < (road_clear + rhw + 0.35):
                    return False
        h_c = acropolis_terrain_height(x, z)
        if check_slope:
            if h_c < 3.0 or h_c > 46.0:
                return False
            sample_hs = [
                h_c,
                acropolis_terrain_height(x + 6.0, z), acropolis_terrain_height(x - 6.0, z),
                acropolis_terrain_height(x, z + 6.0), acropolis_terrain_height(x, z - 6.0),
                acropolis_terrain_height(x + 5.0, z + 5.0), acropolis_terrain_height(x - 5.0, z - 5.0),
                acropolis_terrain_height(x + 5.0, z - 5.0), acropolis_terrain_height(x - 5.0, z + 5.0),
            ]
            if max(sample_hs) - min(sample_hs) > 4.8:
                return False
        for px, pz, pr in placed_spots:
            if math.hypot(x - px, z - pz) < (r + pr + 0.25):
                return False
        return True

    rng = np.random.default_rng(2026)

    DOOR_SPECS = {
        "church": (-1.5, 1.10, 12.40, 4.4),
        "civic": (0.0, 1.20, 6.20, 3.2),
        "courtyard": (0.0, 0.85, 7.40, 2.4),
        "cycladic_blue": (-2.1, 0.85, 5.80, 2.0),
        "cycladic_crimson": (-2.1, 0.85, 5.80, 2.0),
        "cycladic_dome_blue": (0.0, 0.75, 4.90, 2.0),
        "cycladic_dome_copper": (0.0, 0.75, 4.90, 2.0),
        "house_blue": (0.0, 0.70, 5.00, 2.0),
        "house_fresh": (0.0, 0.70, 5.00, 2.0),
        "house_ochre": (0.0, 0.70, 5.00, 2.0),
        "house_rose": (0.0, 0.70, 5.00, 2.0),
        "house_aged": (0.0, 0.70, 5.00, 2.0),
        "tall_ochre": (0.0, 0.60, 5.40, 6.0),
        "tall_rose": (0.0, 0.60, 5.40, 6.0),
        "tavern_crimson": (0.0, 0.65, 5.10, 2.2),
        "tavern_cobalt": (0.0, 0.65, 5.10, 2.2),
        "aged_plaka": (0.0, 0.00, 4.60, 1.9),
        "stone_tower": (0.0, 0.00, 4.10, 1.8),
        "warehouse": (0.0, 0.00, 12.25, 3.4),
        "bathhouse_hammam": (0.0, 0.65, 6.20, 2.4),
        "public_latrine": (0.0, 0.65, 5.75, 2.2),
        "covered_bazaar": (0.0, 0.65, 6.80, 3.0),
        "bakery_oven": (-3.4, 0.65, 4.95, 1.9),
        "blacksmith_forge": (-3.1, 0.65, 4.85, 1.9),
        "pottery_kiln": (-2.8, 0.65, 4.95, 1.9),
        "palaestra_gym": (0.0, 0.75, 9.15, 3.2),
        "caravanserai_inn": (0.0, 0.65, 8.15, 3.4),
    }

    def place_building(kind: str, x: float, y: float, z: float, ry: float, sc: float, r_footprint: float, vary_axes: bool = True):
        if vary_axes:
            sx = sc * float(rng.uniform(0.90, 1.12))
            sy = sc * float(rng.uniform(0.88, 1.18))
            sz = sc * float(rng.uniform(0.90, 1.12))
        else:
            sx = sy = sz = sc
        m_bld = model_trs(x, y, z, ry=ry, sx=sx, sy=sy, sz=sz)
        inst_mats[kind].append(m_bld)
        if kind in ("aged_plaka", "stone_tower", "house_aged", "ruin_colonnade", "pottery_kiln", "blacksmith_forge"):
            tv = float(rng.uniform(0.78, 0.94))
            tw = float(rng.uniform(-0.03, 0.05))
        elif kind.startswith("cycladic") or kind == "house_fresh":
            tv = float(rng.uniform(0.95, 1.07))
            tw = float(rng.uniform(-0.02, 0.03))
        else:
            tv = float(rng.uniform(0.86, 1.03))
            tw = float(rng.uniform(-0.05, 0.05))
        inst_tints[kind].append((min(1.08, tv + tw), tv, max(0.72, tv - tw)))
        placed_spots.append((x, z, r_footprint))

        # Watchtower rooftop tripod bronze brazier live volumetric fire + rising smoke
        if kind == "watchtower":
            wf = m_bld @ np.array([1.85, 17.75, 1.85, 1.0], dtype=np.float32)
            w_idx = len(inst_mats["watchtower"])
            for f_ang in (0.0, math.pi / 3.0, 2.0 * math.pi / 3.0):
                fire_emitters.append([float(wf[0]), float(wf[1]), float(wf[2]), 0.85, 1.35, w_idx * 0.41 + f_ang * 0.15, f_ang])
            fire_emitters.append([float(wf[0]), float(wf[1]) + 0.05, float(wf[2]), 1.10, 1.95, w_idx * 0.41 + 0.5, -1.0])

        # Functional water & fire/smoke emitters for Bathhouses, Latrines, Bakeries, Forges, Palaestrae & Caravanserais
        if kind == "bathhouse_hammam":
            fountain_verts_list.append(_transform_verts(make_water_disk_verts(5.6, 1.24, 5.8, radius=1.02, speed=2.6, depth_flag=0.0, segs=16), m_bld))
            sm_w = m_bld @ np.array([-5.0, 7.95, -6.5, 1.0], dtype=np.float32)
            b_idx = len(inst_mats["bathhouse_hammam"])
            fire_emitters.append([float(sm_w[0]), float(sm_w[1]), float(sm_w[2]), 0.95, 2.05, b_idx * 0.7, -1.0])
        elif kind == "public_latrine":
            fountain_verts_list.append(_transform_verts(make_water_rect_verts(-4.88, 0.72, -0.10, 0.56, 8.2, speed=3.2, depth_flag=0.0), m_bld))
            fountain_verts_list.append(_transform_verts(make_water_rect_verts(4.88, 0.72, -0.10, 0.56, 8.2, speed=3.2, depth_flag=0.0), m_bld))
            fountain_verts_list.append(_transform_verts(make_water_rect_verts(0.0, 0.72, -3.96, 10.2, 0.56, speed=3.2, depth_flag=0.0), m_bld))
            fountain_verts_list.append(_transform_verts(make_water_disk_verts(0.0, 1.48, 0.10, radius=0.78, speed=2.4, depth_flag=0.0, segs=16), m_bld))
        elif kind == "bakery_oven":
            ow = m_bld @ np.array([3.55, 2.15, 2.05, 1.0], dtype=np.float32)
            sm = m_bld @ np.array([3.55, 6.25, -0.40, 1.0], dtype=np.float32)
            bi = len(inst_mats["bakery_oven"])
            fire_emitters.append([float(ow[0]), float(ow[1]), float(ow[2]), 0.52, 0.72, bi * 0.5, 0.3])
            fire_emitters.append([float(sm[0]), float(sm[1]), float(sm[2]), 0.75, 1.65, bi * 0.5 + 0.2, -1.0])
        elif kind == "blacksmith_forge":
            fw = m_bld @ np.array([2.80, 1.88, -1.78, 1.0], dtype=np.float32)
            sm = m_bld @ np.array([2.80, 6.72, -2.50, 1.0], dtype=np.float32)
            fi = len(inst_mats["blacksmith_forge"])
            fire_emitters.append([float(fw[0]), float(fw[1]), float(fw[2]), 0.62, 0.92, fi * 0.6, 0.0])
            fire_emitters.append([float(sm[0]), float(sm[1]), float(sm[2]), 0.82, 1.75, fi * 0.6 + 0.3, -1.0])
            fountain_verts_list.append(_transform_verts(make_water_rect_verts(4.2, 1.18, 2.1, 1.12, 0.56, speed=1.8, depth_flag=0.0), m_bld))
        elif kind == "palaestra_gym":
            fountain_verts_list.append(_transform_verts(make_water_disk_verts(0.0, 1.70, 0.0, radius=1.08, speed=2.2, depth_flag=0.0, segs=16), m_bld))
        elif kind == "caravanserai_inn":
            fountain_verts_list.append(_transform_verts(make_water_rect_verts(0.0, 1.18, -0.65, 2.44, 0.82, speed=1.9, depth_flag=0.0), m_bld))

        # Automatically build carved stone entry stairs with flat-stepped cheek parapets (zero cliff-edge/terrace dropoffs!)
        extra_doors = [(6.2, 1.10, 12.40, 2.4)] if kind == "church" else []
        doors_to_stair = ([DOOR_SPECS[kind]] + extra_doors) if kind in DOOR_SPECS else []
        for d_lx, d_ly, d_lz, d_w in doors_to_stair:
            top_w = m_bld @ np.array([d_lx, d_ly, d_lz, 1.0], dtype=np.float32)
            dir_x, dir_z = math.sin(ry), math.cos(ry)
            fwd_y_near = _road_surface_y(float(top_w[0]) + dir_x * 1.4, float(top_w[2]) + dir_z * 1.4)
            fwd_y_far = _road_surface_y(float(top_w[0]) + dir_x * 3.4, float(top_w[2]) + dir_z * 3.4)
            bot_y = min(fwd_y_near, fwd_y_far) if abs(fwd_y_near - fwd_y_far) < 2.0 else fwd_y_near
            drop = float(top_w[1]) - bot_y
            if 0.32 <= drop <= 4.2:
                n_st = max(2, min(14, int(math.ceil(drop / 0.25))))
                run_len = max(1.3, min(4.8, drop * 1.45))
                sd_each = run_len / n_st
                m_door = model_trs(float(top_w[0]), float(top_w[1]), float(top_w[2]), ry=ry)
                for si in range(n_st):
                    st_drop = (si + 1) * (drop / n_st)
                    st_h = max(0.35, drop - st_drop + 1.45)
                    st_z = (si + 0.5) * sd_each
                    b.add("marble" if si % 2 == 0 else "paving",
                          make_box_verts(d_w * sx, st_h, sd_each + 0.08),
                          m_door @ model_trs(0.0, -st_drop - st_h * 0.5 + 0.02, st_z))
                    for cs in (-1.0, 1.0):
                        chk_h = st_h + 0.42
                        b.add("seawall", make_box_verts(0.30, chk_h, sd_each + 0.08),
                              m_door @ model_trs(cs * (d_w * sx * 0.5 + 0.15), -st_drop - chk_h * 0.5 + 0.44, st_z))

    # (A) Hero Fixed Civic, Functional Landmarks (Bathhouses, Latrines, Bazaars, Bakeries, Forges, Kilns, Palaestrae, Inns) & Watchtowers
    for kind, x, y_ov, z, ry, sc, r_fp in [
        ("warehouse", -144.0, 3.2, 84.0, 0.02, 1.0, 15.0),
        ("warehouse", -108.0, 3.2, 84.0, 0.02, 1.0, 15.0),
        ("warehouse", 142.0, 3.2, 84.0, -0.02, 1.0, 15.0),
        ("civic", 56.0, 12.0, 10.0, -1.57, 1.08, 13.0),
        ("civic", -74.0, None, -278.0, 0.0, 1.05, 13.0),
        ("church", -142.0, None, 32.0, math.pi * 0.5, 1.0, 16.0),
        ("church", 142.0, None, 26.0, -1.57, 1.02, 16.0),
        ("church", -78.0, None, -314.0, 0.0, 1.06, 16.0),
        ("church", 140.0, None, -314.0, 0.0, 1.02, 16.0),
        ("cycladic_dome_blue", 248.0, None, -456.0, -0.5, 0.92, 9.0),  # Chapel of St. George atop Mount Lycabettus!
        # Historical Athenian Bathhouses (Hammams), Covered Bazaars, Public Latrines, Palaestrae, Caravanserais & Craft Guilds
        ("bathhouse_hammam", -201.0, None, -94.0, 0.0, 1.0, 10.2),
        ("bathhouse_hammam", 81.0, None, -349.0, 0.0, 1.0, 10.2),
        ("bathhouse_hammam", 166.0, None, -290.0, 0.0, 1.0, 10.2),
        ("public_latrine", -150.0, None, 35.0, 0.0, 1.0, 8.6),
        ("public_latrine", -129.0, None, -290.0, 0.0, 1.0, 8.6),
        ("public_latrine", 27.0, None, -378.0, 0.0, 1.0, 8.6),
        ("covered_bazaar", 152.0, None, 35.0, 0.0, 1.0, 11.2),
        ("covered_bazaar", -27.0, None, -290.0, 0.0, 1.0, 11.2),
        ("covered_bazaar", -27.0, None, -407.0, 0.0, 1.0, 11.2),
        ("palaestra_gym", 166.0, None, -148.0, -math.pi * 0.5, 1.0, 13.8),
        ("palaestra_gym", -81.0, None, -349.0, 0.0, 1.0, 13.8),
        ("palaestra_gym", -81.0, None, -437.0, 0.0, 1.0, 13.8),
        ("caravanserai_inn", -198.0, None, -129.0, 0.0, 1.0, 12.2),
        ("caravanserai_inn", -173.0, None, -319.0, 0.0, 1.0, 12.2),
        ("caravanserai_inn", 27.0, None, -437.0, 0.0, 1.0, 12.2),
        ("bakery_oven", -201.0, None, -18.0, 0.0, 1.0, 7.8),
        ("bakery_oven", -150.0, None, -129.0, 0.0, 1.0, 7.8),
        ("bakery_oven", -27.0, None, -319.0, 0.0, 1.0, 7.8),
        ("bakery_oven", 27.0, None, -407.0, 0.0, 1.0, 7.8),
        ("blacksmith_forge", -150.0, None, -56.0, math.pi * 0.5, 1.0, 8.0),
        ("blacksmith_forge", 202.0, None, 35.0, 0.0, 1.0, 8.0),
        ("blacksmith_forge", -81.0, None, -319.0, 0.0, 1.0, 8.0),
        ("blacksmith_forge", -129.0, None, -437.0, 0.0, 1.0, 8.0),
        ("pottery_kiln", -201.0, None, -56.0, 0.0, 1.0, 8.0),
        ("pottery_kiln", -222.0, None, -349.0, 0.0, 1.0, 8.0),
        ("pottery_kiln", -173.0, None, -407.0, 0.0, 1.0, 8.0),
        ("pottery_kiln", 218.0, None, -260.0, 0.0, 1.0, 8.0),
    ]:
        vy = y_ov if y_ov is not None else acropolis_terrain_height(x, z)
        place_building(kind, x, vy, z, ry, sc, r_fp, vary_axes=False)

    # 12 Watchtowers along breakwaters & Long Walls — gates & garrison stairs oriented cleanly toward Patrol Roads & Quays!
    for wx, wy_ov, wz, wry in [
        (-162.0, 4.4, 114.0, math.pi), (162.0, 4.4, 114.0, math.pi),
        (-258.0, None, 20.0, math.pi * 0.5), (-258.0, None, -90.0, math.pi * 0.5),
        (-258.0, None, -200.0, math.pi * 0.5), (-258.0, None, -310.0, math.pi * 0.5),
        (-258.0, None, -420.0, math.pi * 0.5),
        (298.0, None, 20.0, -math.pi * 0.5), (298.0, None, -90.0, -math.pi * 0.5),
        (298.0, None, -200.0, -math.pi * 0.5), (298.0, None, -310.0, -math.pi * 0.5),
        (0.0, None, -468.0, 0.0),
    ]:
        vy = wy_ov if wy_ov is not None else acropolis_terrain_height(wx, wz)
        place_building("watchtower", wx, vy, wz, wry, 1.0, 6.5, vary_axes=False)

    # (B) Harbor Quay Commercial Row (cleanly aligned facing South to Harbor Promenade)
    harbor_kinds = ["tall_ochre", "tavern_crimson", "cycladic_dome_blue", "tall_rose", "tavern_cobalt", "house_fresh"]
    hx_cursor = -156.0
    hi = 0
    while hx_cursor <= 156.0:
        if 20.0 <= abs(hx_cursor) <= 154.0:
            kind = harbor_kinds[hi % len(harbor_kinds)]
            r_fp = 7.4 if kind.startswith("tall") else 8.4
            if is_clear_building_spot(hx_cursor, 84.0, r_fp, check_slope=False, check_roads=False):
                ry = rng.uniform(-0.04, 0.04)
                sc = rng.uniform(1.04, 1.18)
                place_building(kind, hx_cursor, 3.2, 84.0, ry, sc, r_fp)
        hx_cursor += 15.0
        hi += 1

    # (C) Agora Side Guildhall, Bath House of the Winds & Roman Agora Vespasianae Public Latrines
    for ax, az, ary, kind, sc_a, r_a in [
        (56.0, 32.0, -1.57, "tall_ochre", 1.10, 8.2), (56.0, -14.0, -1.57, "tavern_cobalt", 1.04, 8.2),
        (88.0, 26.0, -1.57, "public_latrine", 1.0, 8.5), (88.0, -4.0, -1.57, "bathhouse_hammam", 1.0, 10.0),
        (-86.0, 28.0, 1.57, "tall_rose", 1.10, 8.2), (-86.0, 4.0, 1.57, "aged_plaka", 1.10, 8.5), (-86.0, -16.0, 1.57, "ruin_colonnade", 1.10, 8.5),
    ]:
        if is_clear_building_spot(ax, az, r_a, check_slope=False, check_roads=False, check_plaza=False):
            place_building(kind, ax, 12.0, az, ary, sc_a, r_a, vary_axes=False)

    # (D) District-Aware Authentic New vs. Old Mediterranean City Blocks + Artisanal Workshops & Dense Rowhouse Packing
    harbor_mix = [
        ("cycladic_dome_blue", 8.0, 5.8, 0.92, 1.06),
        ("cycladic_dome_copper", 8.0, 5.8, 0.92, 1.06),
        ("cycladic_blue", 7.8, 5.6, 0.92, 1.06),
        ("tavern_crimson", 8.2, 6.0, 0.92, 1.06),
        ("tavern_cobalt", 8.2, 6.0, 0.92, 1.06),
        ("tall_ochre", 6.6, 5.4, 0.94, 1.08),
        ("house_fresh", 7.8, 5.2, 0.92, 1.06),
        ("courtyard", 10.2, 8.0, 0.90, 1.02),
    ]
    plaka_old_mix = [
        ("aged_plaka", 7.8, 5.2, 0.90, 1.06),
        ("house_aged", 7.8, 5.2, 0.90, 1.06),
        ("stone_tower", 6.2, 4.3, 0.90, 1.08),
        ("cycladic_dome_blue", 8.0, 5.8, 0.90, 1.04),
        ("cycladic_blue", 7.8, 5.6, 0.90, 1.04),
        ("tavern_crimson", 8.2, 6.0, 0.92, 1.05),
        ("house_ochre", 7.8, 5.2, 0.92, 1.06),
        ("tall_rose", 6.6, 5.4, 0.94, 1.08),
        ("cycladic_crimson", 7.8, 5.6, 0.90, 1.04),
        ("bakery_oven", 7.4, 5.4, 0.94, 1.02),
        ("blacksmith_forge", 7.6, 5.4, 0.94, 1.02),
        ("courtyard", 10.2, 8.0, 0.90, 1.00),
    ]
    north_mix = [
        ("house_fresh", 7.8, 5.2, 0.92, 1.06),
        ("house_aged", 7.8, 5.2, 0.90, 1.06),
        ("aged_plaka", 7.8, 5.2, 0.90, 1.06),
        ("stone_tower", 6.2, 4.3, 0.90, 1.08),
        ("cycladic_dome_blue", 8.0, 5.8, 0.90, 1.05),
        ("cycladic_blue", 7.8, 5.6, 0.90, 1.05),
        ("cycladic_dome_copper", 8.0, 5.8, 0.90, 1.04),
        ("tavern_cobalt", 8.2, 6.0, 0.92, 1.05),
        ("tall_ochre", 6.6, 5.4, 0.94, 1.08),
        ("tall_rose", 6.6, 5.4, 0.94, 1.08),
        ("bakery_oven", 7.4, 5.4, 0.94, 1.02),
        ("pottery_kiln", 7.6, 5.4, 0.94, 1.02),
        ("courtyard", 10.2, 8.0, 0.90, 1.00),
    ]
    compact_pool = [
        ("tall_ochre", 6.4, 5.2, 0.88, 1.00),
        ("tall_rose", 6.4, 5.2, 0.88, 1.00),
        ("stone_tower", 5.8, 4.1, 0.88, 1.02),
        ("aged_plaka", 7.0, 4.9, 0.88, 0.98),
        ("house_fresh", 7.2, 4.8, 0.86, 0.96),
    ]

    for x0, z0, x1, z1, r_w in urban_streets_for_buildings:
        dx_s, dz_s = x1 - x0, z1 - z0
        seg_len = math.hypot(dx_s, dz_s)
        if seg_len < 14.0:
            continue
        nx_r, nz_r = dz_s / seg_len, -dx_s / seg_len
        s = 6.5
        while s <= seg_len - 6.5:
            bx_c = x0 + (dx_s / seg_len) * s
            bz_c = z0 + (dz_s / seg_len) * s
            pool = harbor_mix if bz_c > 28.0 else (north_mix if bz_c < -190.0 else plaka_old_mix)
            for side in (-1.0, 1.0):
                first = pool[int(rng.integers(0, len(pool)))]
                candidates = [first] + compact_pool
                for cand_i, (kind, r_base, half_d, sc_lo, sc_hi) in enumerate(candidates):
                    sc = float(rng.uniform(sc_lo, sc_hi))
                    setback = r_w * 0.5 + half_d * sc + 0.85
                    px = bx_c + nx_r * side * setback
                    pz = bz_c + nz_r * side * setback
                    r_fp = r_base * sc * 0.80
                    r_rd = half_d * sc
                    if is_clear_building_spot(px, pz, r_fp, r_road=r_rd):
                        vy = acropolis_terrain_height(px, pz)
                        road_y = _road_surface_y(bx_c, bz_c)
                        ry = math.atan2(-nx_r * side, -nz_r * side) + float(rng.uniform(-0.04, 0.04))
                        fx, fz = px + math.sin(ry) * (half_d * sc + 2.0), pz + math.cos(ry) * (half_d * sc + 2.0)
                        fy = _road_surface_y(fx, fz)
                        if abs(vy - road_y) <= 3.0 and -0.5 <= (vy - fy) <= 3.8:
                            place_building(kind, px, min(vy, road_y + 0.55), pz, ry, sc, r_fp)
                            break
                    if cand_i >= 2:
                        break
            s += 10.6

    # (E) Interior Block Estates, Infill Townhouses & Scenic Ancient Classical Ruin Pockets
    for rx_r, rz_r, ry_r in [
        (-112.0, -88.0, 0.35), (104.0, -56.0, -0.45), (-96.0, -172.0, 0.15),
        (98.0, -182.0, -0.25), (-148.0, -236.0, 0.55), (122.0, -236.0, -0.50),
    ]:
        if is_clear_building_spot(rx_r, rz_r, 8.0, r_road=5.0):
            place_building("ruin_colonnade", rx_r, acropolis_terrain_height(rx_r, rz_r), rz_r, ry_r, 1.05, 8.2, vary_axes=False)

    for gx in range(-244, 286, 12):
        for gz in range(-456, 66, 12):
            pool = harbor_mix if gz > 28.0 else (north_mix if gz < -190.0 else plaka_old_mix)
            first = pool[int(rng.integers(0, len(pool)))]
            candidates = [first] + compact_pool
            best_d = None
            for cand_i, (kind, r_base, half_d, sc_lo, sc_hi) in enumerate(candidates):
                sc = float(rng.uniform(sc_lo, sc_hi))
                r_fp = r_base * sc * 0.80
                r_rd = half_d * sc
                if not is_clear_building_spot(float(gx), float(gz), r_fp, r_road=r_rd):
                    if cand_i >= 2:
                        break
                    continue
                if best_d is None:
                    best_d, best_nx, best_nz = 999.0, float(gx), float(gz)
                    for ax, az, bx, bz, _ in urban_streets_for_buildings:
                        d_s, cx_s, cz_s = closest_point_on_seg(float(gx), float(gz), ax, az, bx, bz)
                        if d_s < best_d:
                            best_d, best_nx, best_nz = d_s, cx_s, cz_s
                vy = acropolis_terrain_height(float(gx), float(gz))
                if best_d <= 24.0 and abs(vy - _road_surface_y(best_nx, best_nz)) <= 2.8:
                    ry = math.atan2(best_nx - float(gx), best_nz - float(gz)) + float(rng.uniform(-0.04, 0.04))
                    fx_b, fz_b = float(gx) + math.sin(ry) * (half_d * sc + 1.8), float(gz) + math.cos(ry) * (half_d * sc + 1.8)
                    fy_b = _road_surface_y(fx_b, fz_b)
                    clear_front = all(math.hypot(fx_b - spx, fz_b - spz) >= (spr + 1.4) for spx, spz, spr in placed_spots)
                    if clear_front and -0.5 <= (vy - fy_b) <= 3.6:
                        place_building(kind, float(gx), vy, float(gz), ry, sc, r_fp)
                        break
                break

    print(f"[AthensWorld] Placed {len(placed_spots)} varied Mediterranean buildings + {len(road_segments)} road/trail segments!")

    # ==================== 10. Karst Crags & 1,700+ Ecological Mediterranean Trees & Mountain Pine Forests ====================
    rng_c = np.random.default_rng(404)
    def try_add_crag(cx_b: float, cz_b: float, sx_r=(0.9, 1.4), sz_r=(0.8, 1.3), max_top: float = 43.0):
        if abs(cx_b) < 25.0 and cz_b > -96.0:
            return
        if 52.0 <= cx_b <= 116.0 and -134.0 <= cz_b <= -32.0:
            return
        if math.hypot(cx_b - 58.0, cz_b + 44.0) < 34.0:
            return
        if math.hypot(cx_b - 100.0, cz_b + 112.0) < 34.0:
            return
        if math.hypot(cx_b + 282.0, cz_b - 18.0) < 26.0:
            return
        if -46.0 <= cx_b <= -20.0 and -80.0 <= cz_b <= -48.0:
            return
        if abs(cx_b - 192.0) < 48.0 and abs(cz_b + 24.0) < 34.0:
            return
        if abs(cx_b - 242.0) < 36.0 and -206.0 <= cz_b <= -84.0:
            return
        for px, pz, pr in placed_spots:
            if math.hypot(cx_b - px, cz_b - pz) < pr + 4.5:
                return
        # Reject overly sheer cliff walls (prevents rocks poking out sideways!) & seat deeply into natural slope ledges
        h_c = acropolis_terrain_height(cx_b, cz_b)
        neighbors = [
            acropolis_terrain_height(cx_b - 4.0, cz_b),
            acropolis_terrain_height(cx_b + 4.0, cz_b),
            acropolis_terrain_height(cx_b, cz_b - 4.0),
            acropolis_terrain_height(cx_b, cz_b + 4.0),
        ]
        h_min = min(h_c, *neighbors)
        h_max = max(h_c, *neighbors)
        if h_max - h_min > 5.0:
            return
        cy = h_min - 1.0
        if cy > max_top - 4.0:
            return
        sy_max = max(0.38, min(0.92, (max_top - cy) / 7.5))
        sy = rng_c.uniform(min(0.55, sy_max), sy_max)
        crag_mats.append(model_trs(
            cx_b, cy, cz_b,
            ry=rng_c.uniform(0, 6.28),
            sx=rng_c.uniform(*sx_r), sy=sy, sz=rng_c.uniform(*sz_r),
        ))

    for cx_b in range(-72, 74, 8):
        try_add_crag(cx_b + rng_c.uniform(-1.5, 1.5), -34.0 + rng_c.uniform(-3.0, 3.0))
        try_add_crag(cx_b + rng_c.uniform(-1.5, 1.5), -218.0 + rng_c.uniform(-3.0, 3.0))
    for cz_b in range(-212, -36, 10):
        for cx_b in (-78.0, 78.0):
            try_add_crag(cx_b + rng_c.uniform(-2.0, 2.0), cz_b + rng_c.uniform(-1.5, 1.5))
    for _ in range(70):
        cx_b = rng_c.uniform(-420.0, 420.0)
        cz_b = rng_c.uniform(-500.0, 95.0)
        if abs(cx_b) < 260.0 and -475.0 <= cz_b <= 95.0:
            continue
        if acropolis_terrain_height(cx_b, cz_b) > 22.0:
            try_add_crag(cx_b, cz_b, sx_r=(1.1, 2.2), sz_r=(1.0, 2.0), max_top=140.0)

    def add_tree(species: str, tx: float, ty: float, tz: float, rot: float, sc: float, shade: tuple[float, float, float]):
        m = model_trs(tx, ty, tz, ry=rot, sx=sc, sy=sc * float(rng_t.uniform(0.92, 1.10)), sz=sc)
        in_core_city = (abs(tx) <= 250.0 and -285.0 <= tz <= 165.0)
        near_trail = any(dist_point_to_seg(tx, tz, ax, az, bx, bz) < 55.0 for ax, az, bx, bz in trail_segments)
        is_far = (not in_core_city) and (not near_trail) and ((tz > 220.0) or (ty > 38.0) or (math.hypot(tx, tz + 60.0) > 250.0))
        if species == "stone_pine":
            if is_far: far_stone_pine_mats.append(m); far_stone_pine_tints.append(shade)
            else: stone_pine_mats.append(m); stone_pine_tints.append(shade)
        elif species == "aleppo_pine":
            if is_far: far_aleppo_pine_mats.append(m); far_aleppo_pine_tints.append(shade)
            else: aleppo_pine_mats.append(m); aleppo_pine_tints.append(shade)
        elif species == "olive":
            if is_far: far_olive_mats.append(m); far_olive_tints.append(shade)
            else: olive_mats.append(m); olive_tints.append(shade)
        elif species == "cypress":
            if is_far: far_cypress_mats.append(m); far_cypress_tints.append(shade)
            else: cypress_mats.append(m); cypress_tints.append(shade)
        else:
            if is_far: far_maquis_mats.append(m); far_maquis_tints.append(shade)
            else: maquis_mats.append(m); maquis_tints.append(shade)

    rng_t = np.random.default_rng(888)

    # Curated Hero Trees framing Acropolis, Agora, Olympieion Sanctuary Park, Stadium Rim & Philopappos Crest
    for ox, oy, oz, sc in [
        (-24, 46.0, -130, 1.35),
        (-28, 12.0, 38, 1.15), (28, 12.0, 38, 1.15), (-28, 12.0, -8, 1.2), (28, 12.0, -8, 1.2),
        (-26, 3.2, 80, 1.05), (26, 3.2, 80, 1.05), (96, 3.2, 80, 1.1), (-96, 3.2, 80, 1.1),
        (156, 18.0, -6, 1.15), (156, 18.0, -42, 1.15), (226, 18.0, -42, 1.18), (226, 18.0, -6, 1.15),
    ]:
        add_tree("olive", ox, oy, oz, ox * 0.3, sc, (0.98, 1.00, 0.94))

    for cx, cy, cz, sc in [
        (-19, 12.0, 44, 1.2), (19, 12.0, 44, 1.2), (-18, 12.0, -18, 1.25), (18, 12.0, -18, 1.25),
        (-56, 46.0, -84, 1.15), (56, 46.0, -84, 1.15), (-58, 46.0, -172, 1.2), (58, 46.0, -172, 1.2),
        (-102, None, -28, 1.15), (-102, None, -38, 1.15),
        (212, 21.0, -110, 1.18), (212, 21.0, -148, 1.22), (272, 21.0, -110, 1.18), (272, 21.0, -148, 1.22),
    ]:
        vy_c = cy if cy is not None else acropolis_terrain_height(cx, cz) - 0.15
        add_tree("cypress", cx, vy_c, cz, cx * 0.2, sc, (0.94, 0.98, 0.90))

    for px, py, pz, sc in [
        (146, 16.5, -48, 1.08), (146, 16.5, 2, 1.12), (232, 16.5, 4, 1.15),
        (-266, None, 2, 1.12), (-268, None, 34, 1.08), (226, None, -88, 1.10), (258, None, -88, 1.10),
    ]:
        vy_p = py if py is not None else acropolis_terrain_height(px, pz)
        add_tree("stone_pine", px, vy_p - 0.15, pz, px * 0.17, sc, (0.98, 1.02, 0.92))

    # Ecological Multi-Zone Woodland Forests across Mount Lycabettus, Philopappos, Hymettus & Attica Slopes!
    for _ in range(3200):
        tx = float(rng_t.uniform(-590.0, 590.0))
        tz = float(rng_t.uniform(-590.0, 96.0))
        # Protect Agora, Acropolis Summit plateau, Odeon, Dionysus, Hephaestus, Hadrian, Olympieion, Stadium, Philopappos & Lycabettus chapel
        if abs(tx) < 120.0 and -204.0 <= tz <= 108.0:
            continue
        if math.hypot(tx + 132.0, tz + 32.0) < 28.0:
            continue
        if math.hypot(tx - 100.0, tz + 112.0) < 32.0:
            continue
        if math.hypot(tx + 282.0, tz - 18.0) < 16.0:
            continue
        if math.hypot(tx - 248.0, tz + 456.0) < 14.0:
            continue
        if abs(tx - 192.0) < 46.0 and abs(tz + 24.0) < 31.0:
            continue
        if abs(tx - 242.0) < 32.0 and -202.0 <= tz <= -88.0:
            continue

        ty = acropolis_terrain_height(tx, tz)
        if ty < 3.6:
            continue

        # Multi-octave natural woodland grove probability -> dense mountain forests + sunlit clearings
        grove = 0.50 + 0.30 * math.sin(tx * 0.022 + tz * 0.018) + 0.20 * math.cos(tx * 0.054 - tz * 0.046)
        is_mountain = (ty > 22.0)
        if is_mountain:
            if ty > 128.0:
                continue
            if grove < (0.20 if ty < 105.0 else 0.50):
                continue
        else:
            if grove < 0.45:
                continue

        too_close = False
        for ax, az, bx, bz, rhw in road_segments:
            if dist_point_to_seg(tx, tz, ax, az, bx, bz) < rhw + 2.8:
                too_close = True
                break
        if not too_close:
            for px, pz, pr in placed_spots:
                if abs(tx - px) < pr + 2.2 and abs(tz - pz) < pr + 2.2:
                    too_close = True
                    break
        if too_close:
            continue

        rot = float(rng_t.uniform(0.0, math.pi * 2.0))
        r_pick = float(rng_t.random())
        tv = float(rng_t.uniform(0.82, 1.12))
        shade = (tv * float(rng_t.uniform(0.95, 1.05)), tv, tv * float(rng_t.uniform(0.90, 1.02)))

        if is_mountain:
            sc = float(rng_t.uniform(0.94, 1.44))
            if r_pick < 0.50:
                add_tree("aleppo_pine", tx, ty - 0.25, tz, rot, sc, shade)
            elif r_pick < 0.76:
                add_tree("stone_pine", tx, ty - 0.25, tz, rot, sc * 0.96, shade)
            elif r_pick < 0.90:
                add_tree("cypress", tx, ty - 0.25, tz, rot, sc * 1.06, shade)
            else:
                add_tree("maquis", tx, ty - 0.14, tz, rot, sc * 1.25, shade)
        else:
            sc = float(rng_t.uniform(0.92, 1.45))
            if r_pick < 0.38:
                add_tree("olive", tx, ty - 0.15, tz, rot, sc, shade)
            elif r_pick < 0.66:
                add_tree("stone_pine", tx, ty - 0.18, tz, rot, sc * 0.94, shade)
            elif r_pick < 0.86:
                add_tree("cypress", tx, ty - 0.15, tz, rot, sc, shade)
            else:
                add_tree("maquis", tx, ty - 0.10, tz, rot, sc * 1.15, shade)

    for sx, sz in [(-24, -32), (-36, -42), (-52, -55), (22, -32), (-54, -70), (54, -70), (72, -58), (-74, -100)]:
        sy = acropolis_terrain_height(sx, sz)
        add_tree("maquis", sx, sy - 0.2, sz, sx * 0.3, 1.35, (0.94, 0.98, 0.88))

    # ==================== 10b. Transform Offshore Aegean Islands into Lush Inhabited Greek Islands! ====================
    island_jetty_specs = {
        "west_village": (-355.0, 0.08, 24.0),
        "east_monastery": (382.0, -0.10, 24.0),
        "horizon_sacred": (126.0, 0.06, 24.0),
    }

    island_buildings = {
        "west_village": [
            ("ruin_colonnade", -380.0, 520.0, 0.3, 1.05),
            ("cycladic_dome_blue", -362.0, 488.0, 2.9, 1.00),
            ("cycladic_blue", -395.0, 482.0, 3.1, 0.96),
            ("cycladic_crimson", -342.0, 474.0, 2.8, 0.94),
            ("tavern_cobalt", -368.0, 458.0, 3.05, 0.96),
            ("house_fresh", -338.0, 452.0, 2.75, 0.92),
            ("aged_plaka", -412.0, 470.0, 2.6, 0.92),
        ],
        "east_monastery": [
            ("church", 422.0, 558.0, 3.1, 1.06),
            ("watchtower", 362.0, 496.0, 0.0, 0.96),
            ("cycladic_dome_copper", 394.0, 502.0, 2.9, 0.98),
            ("cycladic_blue", 435.0, 496.0, 2.7, 0.94),
            ("stone_tower", 458.0, 514.0, 3.1, 0.96),
            ("house_fresh", 386.0, 476.0, 3.1, 0.94),
            ("tavern_crimson", 412.0, 474.0, 3.0, 0.95),
        ],
        "horizon_sacred": [
            ("cycladic_dome_blue", 156.0, 882.0, 3.0, 1.15),
            ("ruin_colonnade", 122.0, 868.0, 0.4, 1.10),
            ("watchtower", 198.0, 845.0, 0.0, 1.05),
            ("cycladic_blue", 136.0, 810.0, 3.05, 1.04),
            ("cycladic_crimson", 164.0, 804.0, 2.95, 1.04),
            ("house_fresh", 112.0, 796.0, 2.8, 1.02),
            ("tavern_cobalt", 142.0, 784.0, 3.1, 1.02),
        ],
        "west_pine_islet": [
            ("cycladic_dome_blue", -235.0, 365.0, 3.1, 0.90),
        ],
        "east_pine_islet": [
            ("watchtower", 275.0, 385.0, 0.0, 0.88),
        ],
    }

    rng_isl = np.random.default_rng(31415)
    for iname, cx_i, cz_i, rx_i, maxh_i, rz_i, eval_fn in island_registry:
        isl_spots = []
        # Anchored island stone-abutment & timber fishing jetty seated directly into north cove shoreline
        if iname in island_jetty_specs:
            jx, jry, jlen = island_jetty_specs[iname]
            z_deck = cz_i - rz_i * 0.45
            for dz_s in range(0, int(rz_i * 1.4) * 5):
                zt = cz_i - rz_i + dz_s * 0.2
                if eval_fn(jx, zt) >= 2.1:
                    z_deck = zt
                    break
            z_land = z_deck + 4.0
            z_sea = z_deck - (jlen - 4.0)
            jz = 0.5 * (z_land + z_sea)
            m_jet = model_trs(jx, 0.0, jz, ry=jry)
            # Solid carved stone shore abutment + stepped landing connecting jetty up to island trail/bank
            b.add("seawall", make_box_verts(7.2, 6.2, 7.2, ao_bot=0.45), m_jet @ model_trs(0.0, -0.8, jlen * 0.5 - 1.6))
            b.add("marble", make_box_verts(7.4, 0.32, 7.4), m_jet @ model_trs(0.0, 2.26, jlen * 0.5 - 1.6))
            for st_i in range(4):
                b.add("marble", make_box_verts(4.8, 0.38, 1.35), m_jet @ model_trs(0.0, 2.42 + st_i * 0.36, jlen * 0.5 + 1.4 + st_i * 1.15))
            # Timber pier deck + rotated oak pilings + bollards + cargo
            b.add("oak", make_box_verts(6.5, 0.46, jlen), m_jet @ model_trs(0.0, 2.1, 0.0))
            for p_off in (-jlen * 0.44, -jlen * 0.16, jlen * 0.12):
                for s_off in (-2.6, 2.6):
                    b.add("oak", make_cylinder_verts(0.28, 0.32, 8.6, segs=8, ao_bot=0.20),
                          m_jet @ model_trs(s_off, -6.5, p_off), tint=(0.68, 0.62, 0.54))
                    w_pile = m_jet @ np.array([s_off, 0.0, p_off, 1.0], dtype=np.float32)
                    add_splash(float(w_pile[0]), 0.10, float(w_pile[2]), float(s_off * 0.25), 0.45, -0.85, 0.48, 1.25, period=float(rng_fx.uniform(2.3, 3.3)))
            for s_off in (-2.5, 2.5):
                b.add("iron", make_cylinder_verts(0.24, 0.28, 0.82, segs=8), m_jet @ model_trs(s_off, 2.33, -jlen * 0.40))
            # Visible hemp mooring lines tying island jetty's east iron bollard to nearby moored Kaiki boat
            v_eb = m_jet @ np.array([2.5, 2.95, -jlen * 0.40, 1.0], dtype=np.float32)
            _add_catenary_rope(b, (float(v_eb[0]), float(v_eb[1]), float(v_eb[2])), (jx + 6.2, 1.55, float(v_eb[2]) + 1.8), sag=0.34, radius=0.055)
            _add_catenary_rope(b, (float(v_eb[0]), float(v_eb[1]), float(v_eb[2])), (jx + 6.5, 1.55, float(v_eb[2]) - 1.6), sag=0.30, radius=0.052)
            _add_coiled_rope(b, float(v_eb[0]) - 0.65, 2.33, float(v_eb[2]) + 0.35, outer_r=0.30, tube_r=0.036, turns=2.3)
            isl_spots.append((jx, z_deck + 2.5, 9.5))

        for kind, bx, bz, bry, bsc in island_buildings.get(iname, []):
            by = eval_fn(bx, bz)
            if by > 2.0:
                place_building(kind, bx, by, bz, bry, bsc, 8.5, vary_axes=False)
                isl_spots.append((bx, bz, 11.5))

        # Coastal limestone crags anchoring island shoreline cliffs + island surf spray
        for ang_s in np.linspace(0.0, math.pi * 2.0, 28, endpoint=False):
            ca_s, sa_s = math.cos(float(ang_s)), math.sin(float(ang_s))
            best_r = None
            for rr_f in np.linspace(0.55, 0.98, 12):
                px_s, pz_s = cx_i + ca_s * rx_i * rr_f, cz_i + sa_s * rz_i * rr_f
                if eval_fn(px_s, pz_s) <= 0.45:
                    best_r = (px_s, pz_s)
                    break
            if best_r is not None:
                add_splash(best_r[0], 0.20, best_r[1], ca_s, 0.65, sa_s, float(rng_fx.uniform(0.9, 1.85)), float(rng_fx.uniform(2.2, 3.8)), period=float(rng_fx.uniform(2.2, 3.4)))
        for _ in range(12):
            ang_c = float(rng_isl.uniform(0.0, math.pi * 2.0))
            rad_c = float(rng_isl.uniform(0.55, 0.86))
            kx = cx_i + math.cos(ang_c) * rx_i * rad_c
            kz = cz_i + math.sin(ang_c) * rz_i * rad_c
            ky = eval_fn(kx, kz)
            if ky > 1.5:
                crag_mats.append(model_trs(
                    kx, ky - 2.0, kz, ry=float(rng_isl.uniform(0.0, 6.28)),
                    sx=float(rng_isl.uniform(0.95, 1.7)), sy=float(rng_isl.uniform(0.55, 1.05)), sz=float(rng_isl.uniform(0.9, 1.6)),
                ))

        # Lush Mediterranean island pine/cypress/olive/maquis woodlands!
        n_samples = 110 if maxh_i > 25.0 else 45
        for _ in range(n_samples):
            ang_t = float(rng_isl.uniform(0.0, math.pi * 2.0))
            rad_t = math.sqrt(float(rng_isl.random())) * 0.84
            tx = cx_i + math.cos(ang_t) * rx_i * rad_t
            tz = cz_i + math.sin(ang_t) * rz_i * rad_t
            ty = eval_fn(tx, tz)
            if ty < 2.6:
                continue
            if any(math.hypot(tx - sx, tz - sz) < sr for sx, sz, sr in isl_spots):
                continue
            rot = float(rng_isl.uniform(0.0, math.pi * 2.0))
            sc = float(rng_isl.uniform(0.95, 1.65))
            tv = float(rng_isl.uniform(0.84, 1.12))
            shade = (tv * float(rng_isl.uniform(0.95, 1.05)), tv, tv * float(rng_isl.uniform(0.90, 1.02)))
            rp = float(rng_isl.random())
            if ty > maxh_i * 0.45:
                if rp < 0.46:
                    add_tree("aleppo_pine", tx, ty - 0.2, tz, rot, sc, shade)
                elif rp < 0.74:
                    add_tree("stone_pine", tx, ty - 0.2, tz, rot, sc * 0.96, shade)
                elif rp < 0.88:
                    add_tree("cypress", tx, ty - 0.2, tz, rot, sc * 1.05, shade)
                else:
                    add_tree("maquis", tx, ty - 0.1, tz, rot, sc * 1.2, shade)
            else:
                if rp < 0.34:
                    add_tree("olive", tx, ty - 0.15, tz, rot, sc * 0.95, shade)
                elif rp < 0.62:
                    add_tree("stone_pine", tx, ty - 0.18, tz, rot, sc * 0.95, shade)
                elif rp < 0.80:
                    add_tree("cypress", tx, ty - 0.15, tz, rot, sc, shade)
                else:
                    add_tree("maquis", tx, ty - 0.10, tz, rot, sc * 1.15, shade)

    print(
        f"[AthensWorld] Ecological Forests + Islands: {len(aleppo_pine_mats)+len(far_aleppo_pine_mats)} Aleppo Pines, "
        f"{len(stone_pine_mats)+len(far_stone_pine_mats)} Stone Pines, {len(olive_mats)+len(far_olive_mats)} Olives, "
        f"{len(cypress_mats)+len(far_cypress_mats)} Cypresses, {len(maquis_mats)+len(far_maquis_mats)} Maquis shrubs!"
    )

    # ==================== 11. Merge Static City/Props into Zero-Overhead Batches + GPU Instances ====================
    # Bake 17 architectural styles + oil lamps + street carts/wells/amphorae directly into static MaterialBuckets
    # -> collapses ~210 small draw calls into existing ~25 per-material batches!
    for kind, tpl in tpl_specs.items():
        mats_list = inst_mats[kind]
        tints_list = inst_tints[kind]
        for m_b, t_b in zip(mats_list, tints_list):
            t_tup = (float(t_b[0]), float(t_b[1]), float(t_b[2]))
            for mk, arr in tpl.items():
                b.add(mk, arr, m_b, tint=t_tup)

    if oil_lamp_mats:
        lamp_tpl = make_oil_street_lantern_template()
        for m_l in oil_lamp_mats:
            for mk, arr in lamp_tpl.items():
                b.add(mk, arr, m_l)

    cart_mats: list[np.ndarray] = []
    well_mats: list[np.ndarray] = []
    cluster_mats: list[np.ndarray] = []
    rng_life = np.random.default_rng(1570)

    def _prop_surface_y(px: float, pz: float) -> float:
        if abs(px) <= 113.5 and -23.5 <= pz <= 49.5:
            return 12.0
        if abs(px) <= 171.5 and 72.5 <= pz <= 108.5:
            return 3.2
        return acropolis_terrain_height(px, pz)

    def _clear_prop_spot(px: float, pz: float, rad: float) -> bool:
        for ax, az, bx, bz, rhw in road_segments:
            if dist_point_to_seg(px, pz, ax, az, bx, bz) < (rhw + rad + 0.25):
                return False
        for bx_p, bz_p, br_p in placed_spots:
            if math.hypot(px - bx_p, pz - bz_p) < (br_p + rad):
                return False
        return True

    # Handcarts along Harbor Quay cargo apron & Agora edges
    for cx_c, cz_c, cry in [
        (-136.0, 96.0, 0.4), (-92.0, 96.5, -0.35), (-52.0, 97.0, 0.8), (48.0, 96.5, -0.7), (98.0, 96.0, 0.3), (138.0, 96.5, -0.4),
        (-36.0, 26.0, 1.1), (34.0, 22.0, -1.2), (-38.0, 0.0, 0.5), (36.0, -4.0, -0.5),
    ]:
        cart_mats.append(model_trs(cx_c, _prop_surface_y(cx_c, cz_c), cz_c, ry=cry))
    for (ax, az, bx, bz, rhw) in urban_streets_for_buildings[::6]:
        mx, mz = 0.5 * (ax + bx) + float(rng_life.uniform(rhw + 1.4, rhw + 2.5)), 0.5 * (az + bz)
        if len(cart_mats) < 18 and _clear_prop_spot(mx, mz, 1.6):
            cart_mats.append(model_trs(mx, _prop_surface_y(mx, mz), mz, ry=math.atan2(bx - ax, bz - az)))

    # Stone neighborhood water wells in Agora corners & Plaka / North Athens squares
    for wx_p, wz_p in [
        (-44.0, 34.0), (44.0, 34.0), (-98.0, 14.0), (98.0, 14.0),
        (-148.0, 35.0), (-148.0, -94.0), (-198.0, -54.0), (152.0, 35.0),
        (152.0, -54.0), (-78.0, -258.0), (78.0, -258.0), (-130.0, -348.0), (130.0, -348.0), (0.0, -320.0),
    ]:
        if _clear_prop_spot(wx_p, wz_p, 1.8):
            well_mats.append(model_trs(wx_p, _prop_surface_y(wx_p, wz_p), wz_p, ry=float(rng_life.uniform(0.0, 6.28))))

    # Olive-oil amphora, hooped oak barrel & cargo crate clusters on Harbor Quay, Agora & street corners
    for kx, kz in [
        (-148.0, 90.0), (-118.0, 90.5), (-82.0, 91.5), (-22.0, 91.5), (22.0, 91.5), (72.0, 91.5), (124.0, 90.5), (154.0, 90.0),
        (-44.0, 14.0), (44.0, 14.0), (-44.0, -10.0), (44.0, -10.0), (-26.0, 38.0), (26.0, 38.0),
        (-92.0, 42.0), (92.0, 42.0), (-92.0, -12.0), (92.0, -12.0),
    ]:
        cluster_mats.append(model_trs(kx, _prop_surface_y(kx, kz), kz, ry=float(rng_life.uniform(0.0, 6.28))))
    for (ax, az, bx, bz, rhw) in urban_streets_for_buildings[::3]:
        if len(cluster_mats) >= 44:
            break
        px = 0.5 * (ax + bx) + float(rng_life.choice([-1.0, 1.0])) * (rhw + 1.2)
        pz = 0.5 * (az + bz) + float(rng_life.uniform(-3.0, 3.0))
        if _clear_prop_spot(px, pz, 1.2):
            cluster_mats.append(model_trs(px, _prop_surface_y(px, pz), pz, ry=float(rng_life.uniform(0.0, 6.28))))

    for p_list, p_fn in [
        (cart_mats, make_wooden_cart_template),
        (well_mats, make_stone_well_template),
        (cluster_mats, make_amphora_barrel_cluster_template),
    ]:
        if p_list:
            ptpl = p_fn()
            for wi, m_p in enumerate(p_list):
                for mk, arr in ptpl.items():
                    b.add(mk, arr, m_p)
                if p_fn is make_stone_well_template:
                    # Emit sparkling shadowed rippling water inside every open stone well shaft!
                    fountain_verts_list.append(
                        make_water_disk_verts(
                            float(m_p[0, 3]), float(m_p[1, 3]) + 0.62, float(m_p[2, 3]),
                            radius=0.76, speed=2.0, depth_flag=1.0 + (wi % 3) * 0.1, segs=18,
                        )
                    )

    for mk, arr in b.build_arrays().items():
        renderer.add_static_mesh(arr, mk, cast_shadow=(mk not in ("beacon", "flame", "glass")))

    col_verts = make_fluted_doric_column(1.05, 0.82, 12.5, flutes=12)
    doric_arr = np.array(doric_col_mats, dtype=np.float32)
    doric_tints = np.ones((len(doric_arr), 3), dtype=np.float32)
    renderer.add_instanced_mesh(col_verts, doric_arr, doric_tints, "marble_fluted", cast_shadow=True)

    if caryatid_mats:
        cary_arr = np.array(caryatid_mats, dtype=np.float32)
        cary_tints = np.ones((len(cary_arr), 3), dtype=np.float32)
        renderer.add_instanced_mesh(v_cary, cary_arr, cary_tints, "statue_caryatid", cast_shadow=True)

    # Upload Karst Cliff Crags
    if crag_mats:
        crag_tpl = make_karst_crag_template()
        m_arr = np.array(crag_mats, dtype=np.float32)
        t_arr = np.ones((len(m_arr), 3), dtype=np.float32)
        for mk, arr in crag_tpl.items():
            renderer.add_instanced_mesh(arr, m_arr, t_arr, mk, cast_shadow=True)

    # Upload Real Multi-Material Baked 3D Mediterranean Trees (Near Hero/Trail Detail + Far Frustum-Split LODs)
    tree_specs = [
        ("stone_pine", stone_pine_mats, stone_pine_tints, "near", 12.4, 0.50, 1.12, (0.64, 0.80, 0.50), True, False),
        ("aleppo_pine", aleppo_pine_mats, aleppo_pine_tints, "near", 11.8, 0.50, 1.10, (0.68, 0.84, 0.54), True, False),
        ("olive", olive_mats, olive_tints, "near", 6.0, 0.45, 1.00, (0.78, 0.88, 0.70), True, False),
        ("cypress", cypress_mats, cypress_tints, "near", 11.4, 0.45, 0.92, (0.62, 0.78, 0.52), True, False),
        ("maquis", maquis_mats, maquis_tints, "near", 2.3, 0.35, 1.15, (0.62, 0.76, 0.52), True, False),
        ("stone_pine", far_stone_pine_mats, far_stone_pine_tints, "far", 12.4, 0.50, 1.12, (0.64, 0.80, 0.50), False, True),
        ("aleppo_pine", far_aleppo_pine_mats, far_aleppo_pine_tints, "far", 11.8, 0.50, 1.10, (0.68, 0.84, 0.54), False, True),
        ("olive", far_olive_mats, far_olive_tints, "far", 6.0, 0.45, 1.00, (0.78, 0.88, 0.70), False, True),
        ("cypress", far_cypress_mats, far_cypress_tints, "far", 11.4, 0.45, 0.92, (0.62, 0.78, 0.52), False, True),
        ("maquis", far_maquis_mats, far_maquis_tints, "far", 2.3, 0.35, 1.15, (0.62, 0.76, 0.52), False, True),
    ]
    for sp_name, m_list, t_list, lod_mode, tgt_h, sink_h, sxz, fol_tint, c_sh, split_we in tree_specs:
        if not m_list:
            continue
        subs = load_baked_tree(sp_name, target_height=tgt_h, lod=lod_mode, sink_m=sink_h, scale_xz=sxz)
        m_arr = np.array(m_list, dtype=np.float32)
        t_arr_fol = np.array(t_list, dtype=np.float32)
        bark_luma = np.mean(t_arr_fol, axis=1, keepdims=True)
        t_arr_bark = np.repeat(bark_luma, 3, axis=1).astype(np.float32)
        for sub in subs:
            renderer.register_tree_material(
                sub["mat_key"],
                sub["albedo_path"],
                normal_path=sub["normal_path"],
                arm_path=sub["arm_path"],
                fallback_mat="bark",
                tint=fol_tint if sub["is_foliage"] else (1.0, 1.0, 1.0),
                roughness_mul=1.12 if sub["is_foliage"] else 1.08,
                metallic=0.02,
                alpha_cutoff=sub["alpha_cutoff"],
                cull=(not sub["is_foliage"]),
                repeat=True,
            )
            t_use = t_arr_fol if sub["is_foliage"] else t_arr_bark
            if split_we:
                mask_w = m_arr[:, 0, 3] < 0.0
                for mask in (mask_w, ~mask_w):
                    if np.any(mask):
                        renderer.add_instanced_mesh(sub["verts"], m_arr[mask], t_use[mask], sub["mat_key"], cast_shadow=c_sh)
            else:
                renderer.add_instanced_mesh(sub["verts"], m_arr, t_use, sub["mat_key"], cast_shadow=c_sh)

    # Sort batches by material identity for zero redundant state/texture switches per frame!
    renderer.sort_batches()

    # Upload Seamless Coastal Ocean + Flowing Fountain/Well Waterworks + 3D Ballistic Wave Splashes + Fire
    water_verts = build_water_grid_verts()
    renderer.set_water_mesh(water_verts)
    if fountain_verts_list:
        renderer.set_fountain_mesh(np.ascontiguousarray(np.vstack(fountain_verts_list), dtype=np.float32))
    if wave_splashes:
        renderer.set_wave_splashes(np.array(wave_splashes, dtype=np.float32))
    if fire_emitters:
        renderer.set_fire_emitters(np.array(fire_emitters, dtype=np.float32))
    print(f"[AthensWorld] Dynamic FX: {len(wave_splashes)} wave-impact splash emitters + {len(fire_emitters)} fire/smoke sheets!")


def build_athens_world(renderer: AthensGLRenderer):
    build_or_load_athens_world(renderer, _build_athens_world_uncached)
