import math
import numpy as np

from engine.math3d import model_trs


def _transform_verts(verts: np.ndarray, mat: np.ndarray) -> np.ndarray:
    out = verts.copy()
    p = np.ones((len(verts), 4), dtype=np.float32)
    p[:, 0:3] = verts[:, 0:3]
    out[:, 0:3] = (p @ mat.T)[:, 0:3]

    rot3 = mat[0:3, 0:3]
    inv_rot3 = np.linalg.inv(rot3).T
    n = verts[:, 3:6] @ inv_rot3.T
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    out[:, 3:6] = n / np.maximum(lens, 1e-6)
    return out


class MaterialBuckets:
    """Collects non-indexed triangle vertices (N, 11) per material key for zero-overhead batched VAOs."""

    def __init__(self):
        self.buckets: dict[str, list[np.ndarray]] = {}

    def add(self, mat_key: str, verts: np.ndarray, mat: np.ndarray = None, tint=(1.0, 1.0, 1.0)):
        if len(verts) == 0:
            return
        v = _transform_verts(verts, mat) if mat is not None else verts.copy()
        if tint != (1.0, 1.0, 1.0):
            v[:, 8] *= tint[0]
            v[:, 9] *= tint[1]
            v[:, 10] *= tint[2]
        self.buckets.setdefault(mat_key, []).append(v)

    def build_arrays(self) -> dict[str, np.ndarray]:
        out = {}
        for k, chunks in self.buckets.items():
            out[k] = np.concatenate(chunks, axis=0)
        return out


def make_box_verts(
    w: float,
    h: float,
    d: float,
    uv_scale: float = 0.22,
    ao_bot: float = 1.0,
    ao_top: float = 1.0,
) -> np.ndarray:
    hx, hy, hz = w * 0.5, h * 0.5, d * 0.5
    # 6 faces, 2 tris each, CCW outward
    faces = [
        # +Z front
        ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz), (0, 0, 1), w * uv_scale, h * uv_scale),
        # -Z back
        ((hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz), (0, 0, -1), w * uv_scale, h * uv_scale),
        # +X right
        ((hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (1, 0, 0), d * uv_scale, h * uv_scale),
        # -X left
        ((-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz), (-1, 0, 0), d * uv_scale, h * uv_scale),
        # +Y top
        ((-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz), (0, 1, 0), w * uv_scale, d * uv_scale),
        # -Y bottom
        ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz), (0, -1, 0), w * uv_scale, d * uv_scale),
    ]
    rows = []
    for p0, p1, p2, p3, n, su, sv in faces:
        c0 = ao_top if p0[1] > 0 else ao_bot
        c1 = ao_top if p1[1] > 0 else ao_bot
        c2 = ao_top if p2[1] > 0 else ao_bot
        c3 = ao_top if p3[1] > 0 else ao_bot
        v0 = [*p0, *n, 0.0, 0.0, c0, c0, c0]
        v1 = [*p1, *n, su, 0.0, c1, c1, c1]
        v2 = [*p2, *n, su, sv, c2, c2, c2]
        v3 = [*p3, *n, 0.0, sv, c3, c3, c3]
        rows.extend([v0, v1, v2, v0, v2, v3])
    return np.array(rows, dtype=np.float32)


def make_weathered_stone_slab_verts(
    w: float,
    h: float,
    d: float,
    rng: np.random.Generator,
    uv_scale: float = 0.24,
    chip: float = 0.14,
    wear_center: float = 0.0,
    edge_moss: float = 0.0,
) -> np.ndarray:
    """
    Hand-hewn irregular chipped & beveled ancient Greek flagstone slab (40 tris)
    centered at (0, 0, 0) with staggered corner chamfers, worn nosing bevel,
    concave center tread wear, randomized planar UVs & weathered patina color.
    """
    hx, hy, hz = w * 0.5, h * 0.5, d * 0.5
    c_lim = min(w, d) * chip
    jit = min(w, d) * 0.032

    cx = [float(rng.uniform(0.03, 0.22)) * min(w * 0.45, c_lim + 0.06) for _ in range(4)]
    cz = [float(rng.uniform(0.03, 0.22)) * min(d * 0.45, c_lim + 0.06) for _ in range(4)]
    jv = [float(rng.uniform(-jit, jit)) for _ in range(8)]

    # 8-vertex CCW footprint around XZ (+X right, +Z front)
    ring_xz = [
        (-hx + cx[0],  hz + jv[0]),
        ( hx - cx[1],  hz + jv[1]),
        ( hx + jv[2],  hz - cz[1]),
        ( hx + jv[3], -hz + cz[2]),
        ( hx - cx[2], -hz + jv[4]),
        (-hx + cx[3], -hz + jv[5]),
        (-hx + jv[6], -hz + cz[3]),
        (-hx + jv[7],  hz - cz[0]),
    ]

    bevel_h = min(0.085, h * 0.26)
    bevel_in = min(0.075, min(w, d) * 0.09)
    y_bot = -hy
    y_sh = hy - bevel_h
    y_top = hy
    y_cen = hy - max(0.0, wear_center) * float(rng.uniform(0.015, 0.042))

    # Per-slab patina color & anti-repetition planar UV transform
    tone = float(rng.uniform(0.75, 1.00))
    warm = float(rng.uniform(-0.04, 0.05))
    pat_r = min(1.04, tone + warm)
    pat_g = tone
    pat_b = max(0.68, tone - warm * 1.15)
    if edge_moss > 0.01:
        pat_r *= (1.0 - 0.14 * edge_moss)
        pat_g *= (1.0 - 0.04 * edge_moss)
        pat_b *= (1.0 - 0.24 * edge_moss)

    du = float(rng.uniform(0.0, 4.0))
    dv = float(rng.uniform(0.0, 4.0))
    uv_ang = float(rng.uniform(-0.32, 0.32))
    ca, sa = math.cos(uv_ang), math.sin(uv_ang)

    def uv_xz(px: float, pz: float):
        return (du + (px * ca - pz * sa) * uv_scale, dv + (px * sa + pz * ca) * uv_scale)

    bot_pts = [(x, y_bot, z) for x, z in ring_xz]
    sh_pts = [(x, y_sh, z) for x, z in ring_xz]
    top_pts = []
    for x, z in ring_xz:
        ln = max(1e-4, math.hypot(x, z))
        top_pts.append((x - (x / ln) * bevel_in, y_top, z - (z / ln) * bevel_in))
    cen_pt = (0.0, y_cen, 0.0)

    def add_tri(out, a, b_pt, c, aoa, aob, aoc, uva, uvb, uvc):
        e1 = (b_pt[0] - a[0], b_pt[1] - a[1], b_pt[2] - a[2])
        e2 = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
        nx = e1[1] * e2[2] - e1[2] * e2[1]
        ny = e1[2] * e2[0] - e1[0] * e2[2]
        nz = e1[0] * e2[1] - e1[1] * e2[0]
        nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        out.append([a[0], a[1], a[2], nx, ny, nz, uva[0], uva[1], pat_r * aoa, pat_g * aoa, pat_b * aoa])
        out.append([b_pt[0], b_pt[1], b_pt[2], nx, ny, nz, uvb[0], uvb[1], pat_r * aob, pat_g * aob, pat_b * aob])
        out.append([c[0], c[1], c[2], nx, ny, nz, uvc[0], uvc[1], pat_r * aoc, pat_g * aoc, pat_b * aoc])

    rows = []
    n_v = 8
    c_uv = uv_xz(0.0, 0.0)
    cen_ao = 1.03 if wear_center > 0.2 else 0.98

    for i in range(n_v):
        j = (i + 1) % n_v
        b0, b1 = bot_pts[i], bot_pts[j]
        s0, s1 = sh_pts[i], sh_pts[j]
        t0, t1 = top_pts[i], top_pts[j]

        u_s0 = (b0[0] + b0[2]) * uv_scale + du
        u_s1 = (b1[0] + b1[2]) * uv_scale + du
        # Riser/side joint darkened at bottom crevice
        add_tri(rows, b0, b1, s1, 0.50, 0.50, 0.85, (u_s0, 0.0), (u_s1, 0.0), (u_s1, (y_sh - y_bot) * uv_scale))
        add_tri(rows, b0, s1, s0, 0.50, 0.85, 0.85, (u_s0, 0.0), (u_s1, (y_sh - y_bot) * uv_scale), (u_s0, (y_sh - y_bot) * uv_scale))

        # Beveled upper nosing/edge chamfer catching grazing sunlight
        ut0, ut1 = uv_xz(t0[0], t0[2]), uv_xz(t1[0], t1[2])
        us0, us1 = uv_xz(s0[0], s0[2]), uv_xz(s1[0], s1[2])
        add_tri(rows, s0, s1, t1, 0.85, 0.85, 0.96, us0, us1, ut1)
        add_tri(rows, s0, t1, t0, 0.85, 0.96, 0.96, us0, ut1, ut0)

        # Worn top face triangle fan
        add_tri(rows, cen_pt, t0, t1, cen_ao, 0.96, 0.96, c_uv, ut0, ut1)

    return np.array(rows, dtype=np.float32)


def make_cylinder_verts(
    r_bot: float,
    r_top: float,
    height: float,
    segs: int = 16,
    uv_scale: float = 0.25,
    ao_bot: float = 0.78,
    ao_top: float = 0.85,
    arc_start: float = 0.0,
    arc_len: float = math.pi * 2.0,
    cap_top: bool = True,
    cap_bot: bool = True,
) -> np.ndarray:
    rows = []
    full = abs(arc_len - math.pi * 2.0) < 1e-4
    slope = (r_bot - r_top) / max(height, 1e-4)
    u_len = max(r_bot, r_top) * arc_len * uv_scale
    v_len = height * uv_scale

    for i in range(segs):
        t0 = arc_start + (i / segs) * arc_len
        t1 = arc_start + ((i + 1) / segs) * arc_len
        u0 = (i / segs) * u_len
        u1 = ((i + 1) / segs) * u_len

        c0, s0 = math.cos(t0), math.sin(t0)
        c1, s1 = math.cos(t1), math.sin(t1)

        n0 = np.array([c0, slope, s0], dtype=np.float32)
        n0 /= np.linalg.norm(n0)
        n1 = np.array([c1, slope, s1], dtype=np.float32)
        n1 /= np.linalg.norm(n1)

        pb0 = (c0 * r_bot, 0.0, s0 * r_bot)
        pb1 = (c1 * r_bot, 0.0, s1 * r_bot)
        pt0 = (c0 * r_top, height, s0 * r_top)
        pt1 = (c1 * r_top, height, s1 * r_top)

        vb0 = [*pb0, *n0, u0, 0.0, ao_bot, ao_bot, ao_bot]
        vb1 = [*pb1, *n1, u1, 0.0, ao_bot, ao_bot, ao_bot]
        vt0 = [*pt0, *n0, u0, v_len, ao_top, ao_top, ao_top]
        vt1 = [*pt1, *n1, u1, v_len, ao_top, ao_top, ao_top]
        rows.extend([vb0, vt0, vt1, vb0, vt1, vb1])

        if full and cap_top and r_top > 1e-4:
            ct = [0.0, height, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5, ao_top, ao_top, ao_top]
            p_a = [pt0[0], height, pt0[2], 0.0, 1.0, 0.0, c0 * 0.5 + 0.5, s0 * 0.5 + 0.5, ao_top, ao_top, ao_top]
            p_b = [pt1[0], height, pt1[2], 0.0, 1.0, 0.0, c1 * 0.5 + 0.5, s1 * 0.5 + 0.5, ao_top, ao_top, ao_top]
            rows.extend([ct, p_b, p_a])

        if full and cap_bot and r_bot > 1e-4:
            cb = [0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.5, 0.5, ao_bot, ao_bot, ao_bot]
            p_a = [pb0[0], 0.0, pb0[2], 0.0, -1.0, 0.0, c0 * 0.5 + 0.5, s0 * 0.5 + 0.5, ao_bot, ao_bot, ao_bot]
            p_b = [pb1[0], 0.0, pb1[2], 0.0, -1.0, 0.0, c1 * 0.5 + 0.5, s1 * 0.5 + 0.5, ao_bot, ao_bot, ao_bot]
            rows.extend([cb, p_a, p_b])

    return np.array(rows, dtype=np.float32)


def make_lathe_verts(pts: list[tuple[float, float]], segs: int = 16, uv_scale: float = 0.28) -> np.ndarray:
    rows = []
    for j in range(len(pts) - 1):
        r0, y0 = pts[j]
        r1, y1 = pts[j + 1]
        dy = y1 - y0
        dr = r1 - r0
        seg_len = math.hypot(dr, dy)
        if seg_len < 1e-5:
            continue
        ny = -dr / seg_len
        nr = dy / seg_len
        for i in range(segs):
            a0 = (i / segs) * math.pi * 2.0
            a1 = ((i + 1) / segs) * math.pi * 2.0
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            n0 = (c0 * nr, ny, s0 * nr)
            n1 = (c1 * nr, ny, s1 * nr)
            v00 = [c0 * r0, y0, s0 * r0, *n0, (i / segs) * 2.0, y0 * uv_scale, 1.0, 1.0, 1.0]
            v01 = [c1 * r0, y0, s1 * r0, *n1, ((i + 1) / segs) * 2.0, y0 * uv_scale, 1.0, 1.0, 1.0]
            v10 = [c0 * r1, y1, s0 * r1, *n0, (i / segs) * 2.0, y1 * uv_scale, 1.0, 1.0, 1.0]
            v11 = [c1 * r1, y1, s1 * r1, *n1, ((i + 1) / segs) * 2.0, y1 * uv_scale, 1.0, 1.0, 1.0]
            rows.extend([v00, v10, v11, v00, v11, v01])
    return np.array(rows, dtype=np.float32)


def make_fluted_doric_column(r_bot: float, r_top: float, height: float, flutes: int = 16) -> np.ndarray:
    """Classical fluted Greek Doric column with entasis, necking rings, Lathe echinus & square abacus."""
    cap_h = r_bot * 0.72
    shaft_h = height - cap_h
    rad_segs = flutes * 2
    h_segs = 4

    ring_verts = []
    for iy in range(h_segs + 1):
        v = iy / h_segs
        y = v * shaft_h
        entasis = math.sin(v * math.pi) * 0.04 * r_bot
        base_r = r_bot + (r_top - r_bot) * (v ** 1.15) + entasis
        fade = max(0.0, 1.0 - max(0.0, v - 0.92) / 0.08)
        ao = 0.65 + 0.35 * min(1.0, v / 0.14) if v < 0.14 else (0.76 + 0.24 * (1.0 - v) / 0.12 if v > 0.88 else 1.0)

        ring = []
        for ix in range(rad_segs + 1):
            u = ix / rad_segs
            theta = u * math.pi * 2.0
            phase = (theta * flutes) % (math.pi * 2.0)
            groove = math.sin(phase * 0.5)
            r = base_r * (1.0 - 0.062 * groove * fade)
            px, pz = math.cos(theta) * r, math.sin(theta) * r
            # Compute outward fluted normal
            d_r = -base_r * 0.062 * fade * flutes * 0.5 * math.cos(phase * 0.5)
            tx = -math.sin(theta) * r + math.cos(theta) * d_r
            tz = math.cos(theta) * r + math.sin(theta) * d_r
            nx, nz = tz, -tx
            nl = math.hypot(nx, nz) + 1e-6
            ring.append((px, y, pz, nx / nl, 0.02, nz / nl, u * 2.0, y * 0.18, ao))
        ring_verts.append(ring)

    rows = []
    for iy in range(h_segs):
        for ix in range(rad_segs):
            a = ring_verts[iy][ix]
            b = ring_verts[iy][ix + 1]
            c = ring_verts[iy + 1][ix]
            d = ring_verts[iy + 1][ix + 1]
            va = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[8], a[8]]
            vb = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[8], b[8]]
            vc = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[8], c[8]]
            vd = [d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[8], d[8]]
            rows.extend([va, vc, vd, va, vd, vb])

    shaft_arr = np.array(rows, dtype=np.float32)

    echinus = make_lathe_verts([
        (r_top * 0.98, shaft_h),
        (r_top * 1.06, shaft_h + cap_h * 0.12),
        (r_top * 0.97, shaft_h + cap_h * 0.16),
        (r_top * 1.22, shaft_h + cap_h * 0.36),
        (r_top * 1.48, shaft_h + cap_h * 0.62),
        (r_top * 1.48, shaft_h + cap_h * 0.66),
    ], segs=12)
    abacus = make_box_verts(r_bot * 2.32, cap_h * 0.38, r_bot * 2.32, uv_scale=0.22, ao_bot=0.82, ao_top=0.95)
    abacus = _transform_verts(abacus, model_trs(0.0, shaft_h + cap_h * 0.82, 0.0))

    return np.concatenate([shaft_arr, echinus, abacus], axis=0)


def make_arched_wall_verts(
    width: float,
    height: float,
    depth: float,
    arch_count: int,
    arch_w: float,
    arch_h: float,
    uv_scale: float = 0.22,
) -> np.ndarray:
    """Builds a real pierced stone wall with semicircular arch bays & solid arch soffits."""
    rows = []
    span = width / arch_count
    r = min(arch_w * 0.5, span * 0.44)
    spring_y = max(0.2, arch_h - r)
    segs = 10
    hz = depth * 0.5

    def add_quad_2sided(p0, p1, p2, p3):
        # Front (+Z) & Back (-Z) + vertical edges
        # p0..p3 are (x, y) in XY plane
        a = [p0[0], p0[1], hz, 0, 0, 1, p0[0] * uv_scale, p0[1] * uv_scale, 1, 1, 1]
        b = [p1[0], p1[1], hz, 0, 0, 1, p1[0] * uv_scale, p1[1] * uv_scale, 1, 1, 1]
        c = [p2[0], p2[1], hz, 0, 0, 1, p2[0] * uv_scale, p2[1] * uv_scale, 1, 1, 1]
        d = [p3[0], p3[1], hz, 0, 0, 1, p3[0] * uv_scale, p3[1] * uv_scale, 1, 1, 1]
        rows.extend([a, b, c, a, c, d])

        ab = [p0[0], p0[1], -hz, 0, 0, -1, p0[0] * uv_scale, p0[1] * uv_scale, 1, 1, 1]
        bb = [p1[0], p1[1], -hz, 0, 0, -1, p1[0] * uv_scale, p1[1] * uv_scale, 1, 1, 1]
        cb = [p2[0], p2[1], -hz, 0, 0, -1, p2[0] * uv_scale, p2[1] * uv_scale, 1, 1, 1]
        db = [p3[0], p3[1], -hz, 0, 0, -1, p3[0] * uv_scale, p3[1] * uv_scale, 1, 1, 1]
        rows.extend([ab, cb, bb, ab, db, cb])

    # Top spandrel + pillar pier sections per arch bay
    for i in range(arch_count):
        bx0 = -width * 0.5 + i * span
        bx1 = bx0 + span
        cx = (bx0 + bx1) * 0.5
        # Left & right vertical pier blocks from y=0 to spring_y
        pw = (span - 2.0 * r) * 0.5
        if pw > 0.05:
            pL = make_box_verts(pw, spring_y, depth, uv_scale=uv_scale, ao_bot=0.72, ao_top=0.95)
            rows.append(_transform_verts(pL, model_trs(bx0 + pw * 0.5, spring_y * 0.5, 0.0)))
            pR = make_box_verts(pw, spring_y, depth, uv_scale=uv_scale, ao_bot=0.72, ao_top=0.95)
            rows.append(_transform_verts(pR, model_trs(bx1 - pw * 0.5, spring_y * 0.5, 0.0)))

        # Semicircular spandrel wedge quads + curved inner arch soffit!
        for k in range(segs):
            a0 = math.pi - (k / segs) * math.pi
            a1 = math.pi - ((k + 1) / segs) * math.pi
            ix0, iy0 = cx + math.cos(a0) * r, spring_y + math.sin(a0) * r
            ix1, iy1 = cx + math.cos(a1) * r, spring_y + math.sin(a1) * r
            ox0 = bx0 + (k / segs) * span
            ox1 = bx0 + ((k + 1) / segs) * span

            add_quad_2sided((ix0, iy0), (ix1, iy1), (ox1, height), (ox0, height))
            # Inner soffit quad between -hz and +hz facing inward toward arch center
            nx = -math.cos((a0 + a1) * 0.5)
            ny = -math.sin((a0 + a1) * 0.5)
            s0 = [ix0, iy0, -hz, nx, ny, 0, 0.0, 0.0, 0.65, 0.65, 0.65]
            s1 = [ix1, iy1, -hz, nx, ny, 0, 0.5, 0.0, 0.65, 0.65, 0.65]
            s2 = [ix1, iy1, hz, nx, ny, 0, 0.5, 0.4, 0.72, 0.72, 0.72]
            s3 = [ix0, iy0, hz, nx, ny, 0, 0.0, 0.4, 0.72, 0.72, 0.72]
            rows.extend([s0, s1, s2, s0, s2, s3])

        # Close corner triangles between pier outer edge and top spandrel
        add_quad_2sided((bx0, spring_y), (cx - r, spring_y), (bx0, height), (bx0, height))
        add_quad_2sided((cx + r, spring_y), (bx1, spring_y), (bx1, height), (bx1, height))

    # Solid left/right end caps (y: y_cap0..height) and solid top cap (y = height) so arched walls are never paper-thin!
    hw = width * 0.5
    y_cap0 = spring_y if (span - 2.0 * r) * 0.5 > 0.05 else 0.0
    cap_vh = (height - y_cap0) * uv_scale
    cap_vd = depth * uv_scale
    cap_vw = width * uv_scale
    # Left cap (-X)
    rows.append(np.array([
        [-hw, y_cap0, -hz, -1, 0, 0, 0, 0, 0.78, 0.78, 0.78],
        [-hw, y_cap0,  hz, -1, 0, 0, cap_vd, 0, 0.78, 0.78, 0.78],
        [-hw, height,  hz, -1, 0, 0, cap_vd, cap_vh, 0.96, 0.96, 0.96],
        [-hw, y_cap0, -hz, -1, 0, 0, 0, 0, 0.78, 0.78, 0.78],
        [-hw, height,  hz, -1, 0, 0, cap_vd, cap_vh, 0.96, 0.96, 0.96],
        [-hw, height, -hz, -1, 0, 0, 0, cap_vh, 0.96, 0.96, 0.96],
    ], dtype=np.float32))
    # Right cap (+X)
    rows.append(np.array([
        [ hw, y_cap0,  hz, 1, 0, 0, 0, 0, 0.78, 0.78, 0.78],
        [ hw, y_cap0, -hz, 1, 0, 0, cap_vd, 0, 0.78, 0.78, 0.78],
        [ hw, height, -hz, 1, 0, 0, cap_vd, cap_vh, 0.96, 0.96, 0.96],
        [ hw, y_cap0,  hz, 1, 0, 0, 0, 0, 0.78, 0.78, 0.78],
        [ hw, height, -hz, 1, 0, 0, cap_vd, cap_vh, 0.96, 0.96, 0.96],
        [ hw, height,  hz, 1, 0, 0, 0, cap_vh, 0.96, 0.96, 0.96],
    ], dtype=np.float32))
    # Top cap (+Y)
    rows.append(np.array([
        [-hw, height,  hz, 0, 1, 0, 0, 0, 0.98, 0.98, 0.98],
        [ hw, height,  hz, 0, 1, 0, cap_vw, 0, 0.98, 0.98, 0.98],
        [ hw, height, -hz, 0, 1, 0, cap_vw, cap_vd, 0.98, 0.98, 0.98],
        [-hw, height,  hz, 0, 1, 0, 0, 0, 0.98, 0.98, 0.98],
        [ hw, height, -hz, 0, 1, 0, cap_vw, cap_vd, 0.98, 0.98, 0.98],
        [-hw, height, -hz, 0, 1, 0, 0, cap_vd, 0.98, 0.98, 0.98],
    ], dtype=np.float32))

    # Separate numpy arrays cleanly
    final_rows = []
    for item in rows:
        if isinstance(item, np.ndarray):
            final_rows.append(item)
        else:
            final_rows.append(np.array([item], dtype=np.float32))
    return np.concatenate(final_rows, axis=0)


def make_triangular_prism_verts(width: float, height: float, depth: float, uv_scale: float = 0.22) -> np.ndarray:
    """Triangular gable/tympanum prism centered at X=0, bottom Y=0, Z in [-depth/2, +depth/2]."""
    hw = width * 0.5
    hz = depth * 0.5
    # Front (+Z), Back (-Z), two roof slopes
    rows = []
    # Front +Z
    rows.extend([
        [-hw, 0, hz, 0, 0, 1, 0, 0, 1, 1, 1],
        [hw, 0, hz, 0, 0, 1, width * uv_scale, 0, 1, 1, 1],
        [0, height, hz, 0, 0, 1, hw * uv_scale, height * uv_scale, 1, 1, 1],
    ])
    # Back -Z
    rows.extend([
        [hw, 0, -hz, 0, 0, -1, 0, 0, 1, 1, 1],
        [-hw, 0, -hz, 0, 0, -1, width * uv_scale, 0, 1, 1, 1],
        [0, height, -hz, 0, 0, -1, hw * uv_scale, height * uv_scale, 1, 1, 1],
    ])
    # Slopes
    sl = math.hypot(hw, height)
    nx, ny = height / sl, hw / sl
    # Right slope (+X)
    rows.extend([
        [hw, 0, hz, nx, ny, 0, 0, 0, 1, 1, 1],
        [hw, 0, -hz, nx, ny, 0, depth * uv_scale, 0, 1, 1, 1],
        [0, height, -hz, nx, ny, 0, depth * uv_scale, sl * uv_scale, 1, 1, 1],
        [hw, 0, hz, nx, ny, 0, 0, 0, 1, 1, 1],
        [0, height, -hz, nx, ny, 0, depth * uv_scale, sl * uv_scale, 1, 1, 1],
        [0, height, hz, nx, ny, 0, 0, sl * uv_scale, 1, 1, 1],
    ])
    # Left slope (-X)
    rows.extend([
        [-hw, 0, -hz, -nx, ny, 0, 0, 0, 1, 1, 1],
        [-hw, 0, hz, -nx, ny, 0, depth * uv_scale, 0, 1, 1, 1],
        [0, height, hz, -nx, ny, 0, depth * uv_scale, sl * uv_scale, 1, 1, 1],
        [-hw, 0, -hz, -nx, ny, 0, 0, 0, 1, 1, 1],
        [0, height, hz, -nx, ny, 0, depth * uv_scale, sl * uv_scale, 1, 1, 1],
        [0, height, -hz, -nx, ny, 0, 0, sl * uv_scale, 1, 1, 1],
    ])
    # Solid bottom (-Y)
    rows.extend([
        [-hw, 0, -hz, 0, -1, 0, 0, 0, 0.72, 0.72, 0.72],
        [ hw, 0, -hz, 0, -1, 0, width * uv_scale, 0, 0.72, 0.72, 0.72],
        [ hw, 0,  hz, 0, -1, 0, width * uv_scale, depth * uv_scale, 0.72, 0.72, 0.72],
        [-hw, 0, -hz, 0, -1, 0, 0, 0, 0.72, 0.72, 0.72],
        [ hw, 0,  hz, 0, -1, 0, width * uv_scale, depth * uv_scale, 0.72, 0.72, 0.72],
        [-hw, 0,  hz, 0, -1, 0, 0, depth * uv_scale, 0.72, 0.72, 0.72],
    ])
    return np.array(rows, dtype=np.float32)


def make_arc_step_verts(r_in: float, r_out: float, height: float, a_start: float, a_end: float, segs: int = 24, uv_scale: float = 0.24) -> np.ndarray:
    """Solid 3D curved wedge tier (for the Odeon amphitheater): top, inner vertical face, outer vertical face, end caps."""
    rows = []
    for i in range(segs):
        t0 = a_start + (i / segs) * (a_end - a_start)
        t1 = a_start + ((i + 1) / segs) * (a_end - a_start)
        c0, s0 = math.cos(t0), math.sin(t0)
        c1, s1 = math.cos(t1), math.sin(t1)

        # Top surface (Y = height) — CCW outward (+Y normal!)
        p_i0 = (c0 * r_in, height, s0 * r_in)
        p_i1 = (c1 * r_in, height, s1 * r_in)
        p_o0 = (c0 * r_out, height, s0 * r_out)
        p_o1 = (c1 * r_out, height, s1 * r_out)
        u0, u1 = t0 * r_out * uv_scale, t1 * r_out * uv_scale
        vw = (r_out - r_in) * uv_scale
        rows.extend([
            [*p_i0, 0, 1, 0, u0, 0, 1, 1, 1],
            [*p_o1, 0, 1, 0, u1, vw, 1, 1, 1],
            [*p_o0, 0, 1, 0, u0, vw, 1, 1, 1],
            [*p_i0, 0, 1, 0, u0, 0, 1, 1, 1],
            [*p_i1, 0, 1, 0, u1, 0, 1, 1, 1],
            [*p_o1, 0, 1, 0, u1, vw, 1, 1, 1],
        ])

        # Inner riser face (facing center!)
        vh = height * uv_scale
        rows.extend([
            [c0 * r_in, 0, s0 * r_in, -c0, 0, -s0, u0, 0, 0.72, 0.72, 0.72],
            [c1 * r_in, 0, s1 * r_in, -c1, 0, -s1, u1, 0, 0.72, 0.72, 0.72],
            [c1 * r_in, height, s1 * r_in, -c1, 0, -s1, u1, vh, 0.96, 0.96, 0.96],
            [c0 * r_in, 0, s0 * r_in, -c0, 0, -s0, u0, 0, 0.72, 0.72, 0.72],
            [c1 * r_in, height, s1 * r_in, -c1, 0, -s1, u1, vh, 0.96, 0.96, 0.96],
            [c0 * r_in, height, s0 * r_in, -c0, 0, -s0, u0, vh, 0.96, 0.96, 0.96],
        ])

        # Outer face
        rows.extend([
            [c1 * r_out, 0, s1 * r_out, c1, 0, s1, u1, 0, 0.75, 0.75, 0.75],
            [c0 * r_out, 0, s0 * r_out, c0, 0, s0, u0, 0, 0.75, 0.75, 0.75],
            [c0 * r_out, height, s0 * r_out, c0, 0, s0, u0, vh, 0.95, 0.95, 0.95],
            [c1 * r_out, 0, s1 * r_out, c1, 0, s1, u1, 0, 0.75, 0.75, 0.75],
            [c0 * r_out, height, s0 * r_out, c0, 0, s0, u0, vh, 0.95, 0.95, 0.95],
            [c1 * r_out, height, s1 * r_out, c1, 0, s1, u1, vh, 0.95, 0.95, 0.95],
        ])

    # Solid outward-CCW radial end caps at a_start and a_end (never back-face culled!)
    vh = height * uv_scale
    vw = (r_out - r_in) * uv_scale
    cs, ss = math.cos(a_start), math.sin(a_start)
    nsx, nsz = ss, -cs
    rows.extend([
        [cs * r_in,  0,      ss * r_in,  nsx, 0, nsz, 0,  0,  0.80, 0.80, 0.80],
        [cs * r_out, height, ss * r_out, nsx, 0, nsz, vw, vh, 0.94, 0.94, 0.94],
        [cs * r_out, 0,      ss * r_out, nsx, 0, nsz, vw, 0,  0.80, 0.80, 0.80],
        [cs * r_in,  0,      ss * r_in,  nsx, 0, nsz, 0,  0,  0.80, 0.80, 0.80],
        [cs * r_in,  height, ss * r_in,  nsx, 0, nsz, 0,  vh, 0.94, 0.94, 0.94],
        [cs * r_out, height, ss * r_out, nsx, 0, nsz, vw, vh, 0.94, 0.94, 0.94],
    ])
    ce, se = math.cos(a_end), math.sin(a_end)
    nex, nez = -se, ce
    rows.extend([
        [ce * r_out, 0,      se * r_out, nex, 0, nez, 0,  0,  0.80, 0.80, 0.80],
        [ce * r_in,  height, se * r_in,  nex, 0, nez, vw, vh, 0.94, 0.94, 0.94],
        [ce * r_in,  0,      se * r_in,  nex, 0, nez, vw, 0,  0.80, 0.80, 0.80],
        [ce * r_out, 0,      se * r_out, nex, 0, nez, 0,  0,  0.80, 0.80, 0.80],
        [ce * r_out, height, se * r_out, nex, 0, nez, 0,  vh, 0.94, 0.94, 0.94],
        [ce * r_in,  height, se * r_in,  nex, 0, nez, vw, vh, 0.94, 0.94, 0.94],
    ])

    return np.array(rows, dtype=np.float32)


def make_quad_verts(w: float, h: float) -> np.ndarray:
    hw, hh = w * 0.5, h * 0.5
    return np.array([
        [-hw, -hh, 0, 0, 0, 1, 0, 1, 1, 1, 1],
        [ hw, -hh, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        [ hw,  hh, 0, 0, 0, 1, 1, 0, 1, 1, 1],
        [-hw, -hh, 0, 0, 0, 1, 0, 1, 1, 1, 1],
        [ hw,  hh, 0, 0, 0, 1, 1, 0, 1, 1, 1],
        [-hw,  hh, 0, 0, 0, 1, 0, 0, 1, 1, 1],
    ], dtype=np.float32)


def _make_uv_ellipsoid_verts(
    rx: float,
    ry: float,
    rz: float,
    segs: int = 12,
    rings: int = 8,
    uv_scale: float = 0.35,
    ao_bot: float = 0.72,
    ao_top: float = 1.0,
) -> np.ndarray:
    """Smooth closed 3D ellipsoid with outward CCW normals."""
    rows = []
    for j in range(rings):
        phi0 = -math.pi * 0.5 + (j / rings) * math.pi
        phi1 = -math.pi * 0.5 + ((j + 1) / rings) * math.pi
        ao0 = ao_bot + (ao_top - ao_bot) * (j / rings)
        ao1 = ao_bot + (ao_top - ao_bot) * ((j + 1) / rings)
        for i in range(segs):
            th0 = (i / segs) * math.pi * 2.0
            th1 = ((i + 1) / segs) * math.pi * 2.0
            pts = []
            for phi, th, ao in [(phi0, th0, ao0), (phi0, th1, ao0), (phi1, th0, ao1), (phi1, th1, ao1)]:
                cp = math.cos(phi)
                nx, ny, nz = cp * math.cos(th), math.sin(phi), cp * math.sin(th)
                px, py, pz = nx * rx, ny * ry, nz * rz
                nnx, nny, nnz = nx / max(1e-4, rx), ny / max(1e-4, ry), nz / max(1e-4, rz)
                nl = math.sqrt(nnx * nnx + nny * nny + nnz * nnz) + 1e-6
                pts.append([px, py, pz, nnx / nl, nny / nl, nnz / nl, (th / (2.0 * math.pi)) * 2.0, (phi / math.pi + 0.5) * uv_scale * 2.0, ao, ao, ao])
            p00, p01, p10, p11 = pts
            rows.extend([p00, p10, p11, p00, p11, p01])
    return np.array(rows, dtype=np.float32)


def _make_sculpted_tube_verts(pts: list[tuple[float, float, float, float]], segs: int = 10, uv_scale: float = 0.35) -> np.ndarray:
    """Smooth bent 3D tube along spine waypoints (cx, cy, cz, radius) with outward CCW winding & parallel-transport rings."""
    n = len(pts)
    rings = []
    prev_b1 = None
    for k, (cx, cy, cz, rad) in enumerate(pts):
        p_prev = np.array(pts[max(0, k - 1)][:3], dtype=np.float32)
        p_next = np.array(pts[min(n - 1, k + 1)][:3], dtype=np.float32)
        tangent = p_next - p_prev
        tl = float(np.linalg.norm(tangent))
        tangent = tangent / tl if tl > 1e-5 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if prev_b1 is None:
            ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(tangent[2])) < 0.85 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            b1 = np.cross(tangent, ref)
        else:
            b1 = prev_b1 - tangent * float(np.dot(prev_b1, tangent))
            if float(np.linalg.norm(b1)) < 1e-4:
                ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(tangent[2])) < 0.85 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                b1 = np.cross(tangent, ref)
        b1 /= max(1e-5, float(np.linalg.norm(b1)))
        prev_b1 = b1
        b2 = np.cross(tangent, b1)
        b2 /= max(1e-5, float(np.linalg.norm(b2)))
        ao = 0.84 + 0.16 * (k / max(1, n - 1))
        ring = []
        for i in range(segs + 1):
            a = (i / segs) * math.pi * 2.0
            nvec = b1 * math.cos(a) + b2 * math.sin(a)
            pos = np.array([cx, cy, cz], dtype=np.float32) + nvec * rad
            ring.append([float(pos[0]), float(pos[1]), float(pos[2]), float(nvec[0]), float(nvec[1]), float(nvec[2]), i / segs, k * uv_scale, ao, ao, ao])
        rings.append(ring)

    rows = []
    for k in range(n - 1):
        for i in range(segs):
            v00 = rings[k][i]
            v01 = rings[k][i + 1]
            v10 = rings[k + 1][i]
            v11 = rings[k + 1][i + 1]
            # Outward CCW winding when viewed from outside (+nvec)
            rows.extend([v00, v11, v10, v00, v01, v11])
    return np.array(rows, dtype=np.float32)


def _add_straight_rope(
    b: MaterialBuckets,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    radius: float = 0.055,
    mat: str = "rope",
    segs: int = 6,
):
    """Add a clearly visible 3D taut braided rope/cable segment connecting two world/local points."""
    b.add(mat, _make_sculpted_tube_verts([
        (p0[0], p0[1], p0[2], radius),
        (p1[0], p1[1], p1[2], radius),
    ], segs=segs, uv_scale=1.6))


def _add_catenary_rope(
    b: MaterialBuckets,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    sag: float = 0.45,
    radius: float = 0.06,
    steps: int = 7,
    mat: str = "rope",
    segs: int = 6,
):
    """Add a sagging catenary hemp rope/hawser between two 3D endpoints."""
    pts = []
    for k in range(steps + 1):
        t = k / steps
        px = p0[0] + (p1[0] - p0[0]) * t
        py = p0[1] + (p1[1] - p0[1]) * t - 4.0 * sag * t * (1.0 - t)
        pz = p0[2] + (p1[2] - p0[2]) * t
        pts.append((px, py, pz, radius))
    b.add(mat, _make_sculpted_tube_verts(pts, segs=segs, uv_scale=1.2))


def _add_coiled_rope(
    b: MaterialBuckets,
    cx: float,
    cy: float,
    cz: float,
    outer_r: float = 0.36,
    tube_r: float = 0.042,
    turns: float = 2.6,
    mat: str = "rope",
):
    """Add a neatly flemished deck/quay coil of braided hemp rope."""
    pts = []
    n_pts = 20
    for k in range(n_pts + 1):
        t = k / n_pts
        ang = t * turns * math.pi * 2.0
        r = max(tube_r * 1.4, outer_r * (1.0 - t * 0.72))
        pts.append((cx + math.cos(ang) * r, cy + tube_r * 0.92, cz + math.sin(ang) * r, tube_r))
    b.add(mat, _make_sculpted_tube_verts(pts, segs=5, uv_scale=1.4))


def _add_detailed_naval_cannon(
    b: MaterialBuckets,
    base_m: np.ndarray,
    scale: float = 1.0,
    with_tackle: bool = True,
    with_ammo: bool = True,
    parapet_dist: float = 1.55,
    parapet_span: float = 1.18,
):
    """
    Exquisite 16th-century Age of Discovery cast-bronze culverin on a 4-wheel stepped oak naval carriage:
    - Wheels flush on local y = 0.0; barrel aims along local +Z (+2.3 deg elevation).
    - Includes cascabel knob, base ring, first/second reinforces, astragals, trunnions & iron cap-squares,
      flared tulip muzzle with recessed dark iron bore, dolphin lifting handles, quoin elevation wedge,
      visible hemp recoil breeching + tackle ropes, iron cannonball pyramid & rammer/sponge staff.
    """
    m = base_m @ model_trs(0.0, 0.0, 0.0, sx=scale, sy=scale, sz=scale)

    # 1. Multi-ringed Cast-Bronze Culverin Barrel (revolved around +Y, pitched +87.7 deg onto +Z)
    barrel_profile = [
        (0.01, 0.00), (0.095, 0.04), (0.115, 0.11), (0.070, 0.18),
        (0.062, 0.25), (0.285, 0.30), (0.285, 0.39), (0.258, 0.42),
        (0.246, 1.15), (0.268, 1.18), (0.268, 1.24), (0.232, 1.27),
        (0.214, 1.98), (0.235, 2.01), (0.235, 2.07), (0.200, 2.10),
        (0.165, 2.98), (0.232, 3.16), (0.208, 3.28), (0.132, 3.28),
    ]
    b_m = m @ model_trs(0.0, 0.78, -1.16, rx=math.pi * 0.5 - 0.04)
    b.add("bronze", make_lathe_verts(barrel_profile, segs=14, uv_scale=0.5), b_m)
    # Recessed dark iron muzzle bore
    b.add("iron", make_cylinder_verts(0.132, 0.132, 0.10, segs=12),
          b_m @ model_trs(0.0, 3.19, 0.0), tint=(0.04, 0.04, 0.05))
    # Bronze trunnions + forged iron cap-square straps + breech vent block + dolphin lifting loops
    b.add("bronze", make_cylinder_verts(0.088, 0.088, 0.96, segs=10), m @ model_trs(-0.48, 0.79, 0.24, rz=-math.pi * 0.5))
    for sx in (-1.0, 1.0):
        b.add("iron", make_box_verts(0.18, 0.18, 0.24), m @ model_trs(sx * 0.34, 0.80, 0.24))
        b.add("bronze", make_box_verts(0.055, 0.12, 0.26), m @ model_trs(sx * 0.13, 1.04, 0.38))
    b.add("bronze", make_box_verts(0.12, 0.07, 0.14), m @ model_trs(0.0, 1.01, -0.78))

    # 2. Stepped Oak Naval Gun Carriage + 4 Iron-Rimmed Oak Truck Wheels (bottom flush at y = 0.0)
    for sx in (-1.0, 1.0):
        cx = sx * 0.34
        # Four ascending carriage cheek steps from rear trail to trunnion housing
        for sz_c, l_c, h_c in [(0.52, 0.92, 0.58), (0.02, 0.62, 0.46), (-0.42, 0.56, 0.34), (-0.82, 0.52, 0.24)]:
            b.add("oak", make_box_verts(0.16, h_c, l_c), m @ model_trs(cx, 0.24 + h_c * 0.5, sz_c))
        b.add("iron", make_cylinder_verts(0.045, 0.045, 0.12, segs=6), m @ model_trs(sx * 0.43, 0.60, -0.45, rz=sx * -math.pi * 0.5))
        b.add("iron", make_cylinder_verts(0.040, 0.040, 0.12, segs=6), m @ model_trs(sx * 0.43, 0.54, 0.54, rz=sx * -math.pi * 0.5))

    # Front & rear oak axletrees, transom, stool bed & elevation wedge (quoin)
    b.add("oak", make_box_verts(1.16, 0.20, 0.24), m @ model_trs(0.0, 0.24, 0.58))
    b.add("oak", make_box_verts(1.18, 0.19, 0.22), m @ model_trs(0.0, 0.24, -0.68))
    b.add("oak", make_box_verts(0.56, 0.36, 0.24), m @ model_trs(0.0, 0.44, 0.68))
    b.add("oak", make_box_verts(0.56, 0.16, 1.32), m @ model_trs(0.0, 0.42, -0.18))
    b.add("oak", make_box_verts(0.32, 0.14, 0.42), m @ model_trs(0.0, 0.54, -0.58, rx=-0.18))

    for sx in (-1.0, 1.0):
        for wx, wz, wr in [(sx * 0.51, 0.58, 0.24), (sx * 0.53, -0.68, 0.22)]:
            b.add("oak", make_cylinder_verts(wr, wr, 0.14, segs=12),
                  m @ model_trs(wx - sx * 0.07, wr, wz, rz=sx * math.pi * 0.5))
            b.add("iron", make_cylinder_verts(wr + 0.014, wr + 0.014, 0.10, segs=12),
                  m @ model_trs(wx - sx * 0.05, wr, wz, rz=sx * math.pi * 0.5))
            b.add("iron", make_cylinder_verts(0.065, 0.055, 0.18, segs=8),
                  m @ model_trs(wx, wr, wz, rz=sx * -math.pi * 0.5))

    # 3. Thick Braided Hemp Recoil Breeching Rope & Side Training Tackle Ropes
    if with_tackle:
        # Transform local rope anchor into model coordinates
        def _pt(x: float, y: float, z: float) -> tuple[float, float, float]:
            v = m @ np.array([x, y, z, 1.0], dtype=np.float32)
            return (float(v[0]), float(v[1]), float(v[2]))

        p_casc_l = _pt(-0.10, 0.78, -1.04)
        p_casc_r = _pt(0.10, 0.78, -1.04)
        p_chk_l = _pt(-0.44, 0.60, -0.45)
        p_chk_r = _pt(0.44, 0.60, -0.45)
        p_wall_l = _pt(-parapet_span, 0.62, parapet_dist)
        p_wall_r = _pt(parapet_span, 0.62, parapet_dist)
        # Heavy 5.5cm-radius hemp breeching hawser: Left Parapet Ring -> Left Cheek -> Cascabel -> Right Cheek -> Right Parapet Ring
        _add_straight_rope(b, p_casc_l, p_casc_r, radius=0.052 * scale)
        _add_catenary_rope(b, p_chk_l, p_casc_l, sag=0.08 * scale, radius=0.050 * scale, steps=4)
        _add_catenary_rope(b, p_chk_r, p_casc_r, sag=0.08 * scale, radius=0.050 * scale, steps=4)
        _add_catenary_rope(b, p_wall_l, p_chk_l, sag=0.22 * scale, radius=0.052 * scale, steps=6)
        _add_catenary_rope(b, p_wall_r, p_chk_r, sag=0.22 * scale, radius=0.052 * scale, steps=6)
        # Side training tackle ropes + forged iron parapet ring-bolts
        for sx in (-1.0, 1.0):
            _add_catenary_rope(b, _pt(sx * 0.44, 0.54, 0.54), _pt(sx * parapet_span * 0.90, 0.56, parapet_dist),
                               sag=0.10 * scale, radius=0.032 * scale, steps=4)
            b.add("iron", make_cylinder_verts(0.08, 0.08, 0.14, segs=8),
                  m @ model_trs(sx * parapet_span, 0.62, parapet_dist, rx=math.pi * 0.5))

    # 4. Iron Cannonball Shot Pyramid + Wooden Garland + Gunner's Rammer/Sponge Staff
    if with_ammo:
        b.add("oak", make_box_verts(0.62, 0.08, 0.62), m @ model_trs(0.98, 0.04, -0.48))
        ball = _make_uv_ellipsoid_verts(0.115, 0.115, 0.115, segs=8, rings=5)
        for bx_o in (-0.115, 0.115):
            for bz_o in (-0.115, 0.115):
                b.add("iron", ball, m @ model_trs(0.98 + bx_o, 0.19, -0.48 + bz_o))
        b.add("iron", ball, m @ model_trs(0.98, 0.35, -0.48))
        # Oak rammer/sponge staff resting cleanly beside left flank
        b.add("oak", make_cylinder_verts(0.032, 0.028, 2.35, segs=6),
              m @ model_trs(-0.98, 0.04, -0.55, rx=math.pi * 0.5 - 0.03, ry=0.08))
        b.add("sail", make_cylinder_verts(0.085, 0.085, 0.24, segs=8),
              m @ model_trs(-0.80, 0.11, 1.72, rx=math.pi * 0.5 - 0.03, ry=0.08), tint=(0.62, 0.56, 0.44))


def make_foliage_dome_verts(
    rx: float,
    ry: float,
    rz: float,
    seed: float = 0.0,
    rings: int = 4,
    segs: int = 8,
    ao_bot: float = 0.56,
    ao_top: float = 1.06,
) -> np.ndarray:
    """Bumpy 3D organic foliage crown dome using dense inner leaf texture UV region (zero flat paper cards!)."""
    ring_grid = []
    for j in range(rings + 1):
        v = j / rings
        # Closed ovoid dome slightly flattened underneath so canopies look thick & sculpted from below too
        phi = -math.pi * 0.42 + v * (math.pi * 0.92)
        cp, sp = math.cos(phi), math.sin(phi)
        ao = ao_bot + (ao_top - ao_bot) * (v ** 0.85)
        row = []
        for i in range(segs + 1):
            th = (i / segs) * math.pi * 2.0
            nx, ny, nz = cp * math.cos(th), sp, cp * math.sin(th)
            lobe = 1.0 + 0.16 * math.sin(th * 3.0 + seed) * math.cos(phi * 2.0 - seed * 0.7) + 0.08 * math.cos(th * 5.0 - seed)
            px, py, pz = nx * rx * lobe, ny * ry * (0.72 if ny < 0 else 1.0) * lobe, nz * rz * lobe
            # Orthographic lateral-vertical dense leaf mapping: eliminates vertical UV stretching stripes!
            tu = 0.5 + 0.22 * (nx * 0.75 - nz * 0.65)
            tv = 0.5 + 0.22 * ny
            # Bias normal slightly upward for soft atmospheric foliage wrap shading
            bnx, bny, bnz = nx * 0.82, max(-0.2, ny * 0.85 + 0.28), nz * 0.82
            nl = math.sqrt(bnx * bnx + bny * bny + bnz * bnz) + 1e-6
            row.append([px, py, pz, bnx / nl, bny / nl, bnz / nl, tu, tv, ao, ao, ao])
        ring_grid.append(row)

    rows = []
    for j in range(rings):
        for i in range(segs):
            v00 = ring_grid[j][i]
            v01 = ring_grid[j][i + 1]
            v10 = ring_grid[j + 1][i]
            v11 = ring_grid[j + 1][i + 1]
            rows.extend([v00, v10, v11, v00, v11, v01])
    return np.array(rows, dtype=np.float32)


def make_curved_frond_verts(w: float, h: float, bend: float = 0.38, segs: int = 2) -> np.ndarray:
    """Curved 3D arched botanical leaf bough tuft (replaces flat paper cards with volumetric foliage depth)."""
    pts = []
    for j in range(segs + 1):
        v = j / float(segs)
        row = []
        for i in range(segs + 1):
            u = i / float(segs)
            x = (u - 0.5) * w
            y = (0.5 - v) * h
            z = bend * (1.0 - ((2.0 * u - 1.0) ** 2 + (2.0 * v - 1.0) ** 2) * 0.5)
            nx = (2.0 * u - 1.0) * 0.45
            ny = -(2.0 * v - 1.0) * 0.35 + 0.25
            nz = 1.0
            nl = math.sqrt(nx * nx + ny * ny + nz * nz)
            row.append([x, y, z, nx / nl, ny / nl, nz / nl, u, v, 0.96, 0.98, 0.94])
        pts.append(row)
    rows = []
    for j in range(segs):
        for i in range(segs):
            v00, v01 = pts[j][i], pts[j][i + 1]
            v10, v11 = pts[j + 1][i], pts[j + 1][i + 1]
            rows.extend([v00, v10, v11, v00, v11, v01])
    return np.array(rows, dtype=np.float32)


def _add_curved_rosette(
    buckets: MaterialBuckets,
    mat_key: str,
    cx: float,
    cy: float,
    cz: float,
    scale: float,
    seed: float,
    n_fronds: int = 4,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """Arrange lush 3D curved leaf boughs around & atop an inner shadow core so crisp foliage silhouettes wrap 360 degrees."""
    frond = make_curved_frond_verts(1.92 * scale, 1.56 * scale, bend=0.40, segs=2)
    ring_n = max(3, n_fronds - 1)
    for k in range(ring_n):
        ang = seed + (k / ring_n) * math.pi * 2.0
        tilt_x = -0.30 + 0.18 * math.sin(seed * 1.7 + k * 2.1)
        roll_z = 0.16 * math.cos(seed * 2.3 + k * 1.9)
        r_off = 0.34 * scale
        px = cx + math.cos(ang) * r_off
        pz = cz + math.sin(ang) * r_off
        py = cy + 0.10 * scale * math.sin(k * 2.4 + seed)
        b_tint = (
            tint[0] * (0.94 + 0.08 * math.cos(k * 1.8 + seed)),
            tint[1] * (0.95 + 0.07 * math.cos(k * 1.8 + seed)),
            tint[2] * (0.92 + 0.08 * math.cos(k * 1.8 + seed)),
        )
        buckets.add(
            mat_key,
            frond,
            model_trs(px, py, pz, ry=-ang + math.pi * 0.5, rx=tilt_x, rz=roll_z),
            tint=b_tint,
        )
    # Sunlit top foliage cap hugging the upper dome crown
    cap_frond = make_curved_frond_verts(1.85 * scale, 1.65 * scale, bend=0.45, segs=2)
    buckets.add(
        mat_key,
        cap_frond,
        model_trs(cx, cy + 0.34 * scale, cz, ry=seed + 0.7, rx=-1.18),
        tint=(min(1.08, tint[0] * 1.03), min(1.08, tint[1] * 1.04), min(1.08, tint[2] * 1.02)),
    )


def _add_tree_limb(
    buckets: MaterialBuckets,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    r_bot: float,
    r_top: float,
    segs: int = 5,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """Build a tapered woody limb aimed mathematically from p0 directly into target point p1."""
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    ln = math.sqrt(dx * dx + dy * dy + dz * dz)
    if ln < 1e-4:
        return
    horiz = math.hypot(dx, dz)
    yaw = math.atan2(dx, dz)
    pitch = math.atan2(horiz, dy)
    buckets.add(
        "bark",
        make_cylinder_verts(r_bot, r_top, ln, segs=segs, ao_bot=0.70, ao_top=0.88),
        model_trs(p0[0], p0[1], p0[2], ry=yaw, rx=pitch),
        tint=tint,
    )


def make_olive_tree_template() -> dict[str, np.ndarray]:
    """Gnarled ancient Mediterranean olive tree (deeply rooted trunk, true spreading boughs reaching inside every volumetric crown dome)."""
    buckets = MaterialBuckets()
    # Root trunk -0.55m into hillside so slopes never expose trunk bottoms
    buckets.add("bark", make_cylinder_verts(0.48, 0.28, 2.75, segs=7, ao_bot=0.58, ao_top=0.92), model_trs(0.0, -0.55, 0.0))

    clusters = [
        (-1.45, 3.35, 0.85, 1.10, 0.4, (0.95, 0.99, 0.89)),
        (1.55, 3.45, -0.75, 1.12, 1.3, (0.99, 1.03, 0.93)),
        (0.32, 3.70, 1.48, 1.05, 2.2, (0.97, 1.01, 0.91)),
        (-0.82, 3.55, -1.42, 1.08, 3.1, (0.93, 0.97, 0.87)),
        (0.05, 4.40, 0.05, 1.32, 5.7, (1.03, 1.06, 0.97)),
    ]
    fork = (0.0, 1.95, 0.0)
    for cx, cy, cz, sc, sd, col in clusters:
        _add_tree_limb(buckets, fork, (cx * 0.82, cy - 0.15, cz * 0.82), 0.22, 0.09, segs=5)
        buckets.add(
            "olive_silver",
            make_foliage_dome_verts(0.64 * sc, 0.46 * sc, 0.62 * sc, seed=sd, rings=3, segs=6),
            model_trs(cx, cy, cz),
            tint=(col[0] * 0.66, col[1] * 0.70, col[2] * 0.60),
        )
        _add_curved_rosette(buckets, "olive_silver", cx, cy, cz, sc, sd, n_fronds=4, tint=col)
    return buckets.build_arrays()


def make_cypress_tree_template() -> dict[str, np.ndarray]:
    """Volumetric sculpted Mediterranean flame-cypress spire (continuous core trunk & overlapping 3D bough plumes, zero gaps)."""
    buckets = MaterialBuckets()
    buckets.add("bark", make_cylinder_verts(0.30, 0.05, 10.2, segs=6, ao_bot=0.58, ao_top=0.84), model_trs(0.0, -0.55, 0.0))
    tiers = [
        (2.7, 1.08, 1.85, 0.4, (0.82, 0.90, 0.78)),
        (4.4, 0.98, 1.80, 1.3, (0.90, 0.96, 0.85)),
        (6.1, 0.84, 1.70, 2.4, (0.96, 1.01, 0.90)),
        (7.8, 0.66, 1.55, 3.5, (1.00, 1.05, 0.94)),
        (9.5, 0.46, 1.38, 4.3, (1.03, 1.08, 0.96)),
    ]
    for ty, rx, ry, sd, s_col in tiers:
        buckets.add(
            "foliage_cypress",
            make_foliage_dome_verts(rx * 0.60, ry * 0.72, rx * 0.58, seed=sd, rings=3, segs=6),
            model_trs(0.0, ty, 0.0),
            tint=(s_col[0] * 0.68, s_col[1] * 0.72, s_col[2] * 0.64),
        )
        frond = make_curved_frond_verts(rx * 1.62, ry * 1.32, bend=0.38, segs=2)
        for k in range(4):
            ang = sd + k * (math.pi * 0.5)
            buckets.add(
                "foliage_cypress",
                frond,
                model_trs(math.cos(ang) * rx * 0.34, ty + 0.06 * (k % 2), math.sin(ang) * rx * 0.34, ry=-ang + math.pi * 0.5, rx=-0.26 + 0.08 * (k % 2)),
                tint=s_col,
            )
    return buckets.build_arrays()


def make_stone_pine_template() -> dict[str, np.ndarray]:
    """Iconic Mediterranean Umbrella Stone Pine (Pinus pinea): rooted curved trunk, true spreading boughs into every crown dome."""
    buckets = MaterialBuckets()
    buckets.add("bark", make_cylinder_verts(0.42, 0.24, 8.2, segs=6, ao_bot=0.60, ao_top=0.92),
                model_trs(0.0, -0.55, 0.0, rx=0.03, rz=-0.02), tint=(0.94, 0.88, 0.82))
    crown_hub = (0.20, 7.25, -0.15)
    _add_tree_limb(buckets, crown_hub, (0.0, 10.15, 0.0), 0.22, 0.12, segs=5, tint=(0.96, 0.90, 0.84))

    for i in range(5):
        ang = (i / 5.0) * math.pi * 2.0
        rad = 2.05 if i % 2 == 0 else 1.72
        cy = 9.40 if i % 2 == 0 else 9.75
        col = (0.94, 1.02, 0.86) if i % 2 == 0 else (0.88, 0.96, 0.82)
        px, pz = math.cos(ang) * rad, math.sin(ang) * rad
        _add_tree_limb(buckets, crown_hub, (px * 0.90, cy - 0.12, pz * 0.90), 0.17, 0.08, segs=5, tint=(0.96, 0.90, 0.84))
        buckets.add(
            "pine_needles",
            make_foliage_dome_verts(0.84, 0.46, 0.80, seed=ang * 2.1, rings=3, segs=6),
            model_trs(px, cy, pz, ry=ang),
            tint=(col[0] * 0.65, col[1] * 0.70, col[2] * 0.60),
        )
        _add_curved_rosette(buckets, "pine_needles", px, cy, pz, 1.32, ang * 2.1, n_fronds=4, tint=col)
    buckets.add(
        "pine_needles",
        make_foliage_dome_verts(1.12, 0.58, 1.12, seed=0.9, rings=3, segs=6),
        model_trs(0.0, 10.25, 0.0),
        tint=(0.68, 0.76, 0.62),
    )
    _add_curved_rosette(buckets, "pine_needles", 0.0, 10.35, 0.0, 1.52, 0.9, n_fronds=4, tint=(1.02, 1.08, 0.94))
    return buckets.build_arrays()


def make_aleppo_pine_template() -> dict[str, np.ndarray]:
    """Rugged Greek mountain Aleppo Pine (Pinus halepensis): rooted trunk, true limbs reaching into overlapping 3D bough crowns."""
    buckets = MaterialBuckets()
    buckets.add("bark", make_cylinder_verts(0.38, 0.12, 10.8, segs=6, ao_bot=0.58), model_trs(0.0, -0.55, 0.0, rx=0.02, rz=-0.02), tint=(0.90, 0.85, 0.78))

    boughs = [
        ((0.08, 4.3, -0.06), (1.85, 5.75, 0.75), 1.25, 0.48),
        ((0.10, 5.5, -0.08), (-1.45, 7.05, 1.20), 1.18, 0.45),
        ((0.14, 6.8, -0.12), (-0.75, 8.40, -1.65), 1.12, 0.42),
        ((0.18, 8.1, -0.16), (0.35, 9.45, 1.35), 1.04, 0.40),
    ]
    for p0, p1, sc, dry in boughs:
        _add_tree_limb(buckets, p0, p1, 0.14, 0.06, segs=4)
        buckets.add(
            "pine_needles",
            make_foliage_dome_verts(sc * 0.64, dry, sc * 0.60, seed=p1[0] + p1[1], rings=3, segs=6),
            model_trs(p1[0], p1[1], p1[2]),
            tint=(0.64, 0.72, 0.58),
        )
        _add_curved_rosette(buckets, "pine_needles", p1[0], p1[1], p1[2], sc, p1[0] + p1[1], n_fronds=4, tint=(0.94, 1.01, 0.86))
    buckets.add(
        "pine_needles",
        make_foliage_dome_verts(0.76, 0.48, 0.76, seed=3.7, rings=3, segs=6),
        model_trs(0.22, 10.35, -0.20),
        tint=(0.66, 0.74, 0.60),
    )
    _add_curved_rosette(buckets, "pine_needles", 0.22, 10.45, -0.20, 1.16, 3.7, n_fronds=4, tint=(1.00, 1.06, 0.90))
    return buckets.build_arrays()


def make_maquis_shrub_template() -> dict[str, np.ndarray]:
    """Lush wild Mediterranean maquis scrub mound (rooted woody stems + compact 3D shrub core & lush exterior leaf rosettes)."""
    buckets = MaterialBuckets()
    buckets.add("bark", make_cylinder_verts(0.14, 0.05, 1.15, segs=4, ao_bot=0.55), model_trs(0.0, -0.35, 0.0, rz=0.18))
    buckets.add("foliage_shrub", make_foliage_dome_verts(0.60, 0.42, 0.58, seed=0.6, rings=3, segs=6), model_trs(0.0, 0.62, 0.0), tint=(0.66, 0.74, 0.58))
    _add_curved_rosette(buckets, "foliage_shrub", 0.0, 0.68, 0.0, 0.96, 0.6, n_fronds=4)
    return buckets.build_arrays()


def make_far_tree_lod_template(species: str) -> dict[str, np.ndarray]:
    """Connected 100% 3D volumetric mountain/island LOD trees (~36-58 tris): zero flat cards & zero floating crown gaps."""
    b = MaterialBuckets()
    if species == "cypress":
        b.add("bark", make_cylinder_verts(0.28, 0.05, 9.6, segs=4, ao_bot=0.55), model_trs(0.0, -0.55, 0.0))
        for ty, rx, ry, sd, col in [
            (3.2, 1.12, 2.20, 0.5, (0.82, 0.90, 0.78)),
            (6.0, 0.92, 2.10, 1.8, (0.90, 0.97, 0.86)),
            (8.6, 0.60, 1.80, 3.1, (0.98, 1.04, 0.92)),
        ]:
            b.add("foliage_cypress", make_foliage_dome_verts(rx, ry, rx * 0.96, seed=sd, rings=2, segs=5),
                  model_trs(0.0, ty, 0.0), tint=col)
        return b.build_arrays()

    if species == "stone_pine":
        b.add("bark", make_cylinder_verts(0.40, 0.20, 9.2, segs=4, ao_bot=0.58), model_trs(0.0, -0.55, 0.0), tint=(0.92, 0.86, 0.80))
        for ang in (0.2, 2.3, 4.4):
            _add_tree_limb(b, (0.0, 7.3, 0.0), (math.cos(ang) * 1.45, 9.2, math.sin(ang) * 1.45), 0.16, 0.07, segs=4)
        b.add("pine_needles", make_foliage_dome_verts(2.85, 1.25, 2.85, seed=1.2, rings=2, segs=6),
              model_trs(0.0, 9.5, 0.0), tint=(0.90, 0.98, 0.84))
        return b.build_arrays()

    if species == "olive":
        b.add("bark", make_cylinder_verts(0.45, 0.22, 3.2, segs=4, ao_bot=0.58), model_trs(0.0, -0.55, 0.0))
        for ang in (0.4, 2.5, 4.6):
            _add_tree_limb(b, (0.0, 1.9, 0.0), (math.cos(ang) * 1.25, 3.3, math.sin(ang) * 1.25), 0.18, 0.08, segs=4)
        b.add("olive_silver", make_foliage_dome_verts(2.10, 1.10, 2.05, seed=1.4, rings=2, segs=5),
              model_trs(0.0, 3.4, 0.0), tint=(0.94, 0.99, 0.89))
        b.add("olive_silver", make_foliage_dome_verts(1.45, 0.85, 1.45, seed=3.2, rings=2, segs=5),
              model_trs(0.2, 4.1, -0.1), tint=(0.98, 1.03, 0.93))
        return b.build_arrays()

    if species == "maquis":
        b.add("foliage_shrub", make_foliage_dome_verts(0.95, 0.68, 0.95, seed=0.8, rings=2, segs=5),
              model_trs(0.0, 0.50, 0.0), tint=(0.88, 0.95, 0.80))
        return b.build_arrays()

    # Aleppo Pine default
    b.add("bark", make_cylinder_verts(0.36, 0.10, 10.0, segs=4, ao_bot=0.58), model_trs(0.0, -0.55, 0.0), tint=(0.90, 0.84, 0.78))
    _add_tree_limb(b, (0.0, 5.2, 0.0), (1.3, 6.6, 0.6), 0.13, 0.06, segs=4)
    _add_tree_limb(b, (0.0, 6.8, 0.0), (-1.1, 8.2, -0.5), 0.12, 0.06, segs=4)
    b.add("pine_needles", make_foliage_dome_verts(2.05, 1.25, 2.00, seed=0.7, rings=2, segs=5),
          model_trs(0.1, 6.6, 0.1), tint=(0.86, 0.94, 0.78))
    b.add("pine_needles", make_foliage_dome_verts(1.75, 1.15, 1.75, seed=2.4, rings=2, segs=5),
          model_trs(-0.1, 9.4, -0.1), tint=(0.96, 1.03, 0.88))
    return b.build_arrays()


def _add_arched_doorway(
    b: MaterialBuckets,
    cx: float,
    bot_y: float,
    cz: float,
    rot_y: float = 0.0,
    w: float = 1.55,
    h: float = 2.55,
    door_mat: str = "oak",
    frame_mat: str = "marble",
    step: bool = True,
) -> None:
    """Detailed recessed wooden street portal with carved stone threshold step, jambs, voussoir arch, iron straps & knockers."""
    m = model_trs(cx, bot_y, cz, ry=rot_y)
    base_y = 0.0
    if step:
        b.add(frame_mat, make_box_verts(w + 0.56, 0.24, 0.72), m @ model_trs(0.0, 0.12, 0.22))
        base_y = 0.24
    door_h = max(1.8, h - base_y)
    # Stone jambs & moulded voussoir arch header
    b.add(frame_mat, make_box_verts(0.22, door_h, 0.34), m @ model_trs(-w * 0.5 - 0.11, base_y + door_h * 0.5, 0.06))
    b.add(frame_mat, make_box_verts(0.22, door_h, 0.34), m @ model_trs(w * 0.5 + 0.11, base_y + door_h * 0.5, 0.06))
    b.add(frame_mat, make_box_verts(w + 0.56, 0.26, 0.42), m @ model_trs(0.0, base_y + door_h + 0.13, 0.08))
    b.add(frame_mat, make_box_verts(0.32, 0.34, 0.46), m @ model_trs(0.0, base_y + door_h + 0.17, 0.10), tint=(0.82, 0.80, 0.76))
    # Recessed double-leaf planked door leaves + center stile + wrought-iron hinges & ring knockers + transom grille
    b.add(door_mat, make_box_verts(w * 0.48, door_h * 0.78, 0.14), m @ model_trs(-w * 0.25, base_y + door_h * 0.39, -0.05), tint=(0.88, 0.84, 0.80))
    b.add(door_mat, make_box_verts(w * 0.48, door_h * 0.78, 0.14), m @ model_trs(w * 0.25, base_y + door_h * 0.39, -0.05), tint=(0.94, 0.90, 0.86))
    b.add("iron", make_box_verts(0.07, door_h * 0.78, 0.17), m @ model_trs(0.0, base_y + door_h * 0.39, -0.03))
    for hy in (base_y + 0.38, base_y + door_h * 0.62):
        b.add("iron", make_box_verts(w * 0.88, 0.07, 0.18), m @ model_trs(0.0, hy, -0.02))
    for ks in (-0.16, 0.16):
        b.add("iron", make_cylinder_verts(0.065, 0.065, 0.05, segs=8), m @ model_trs(ks, base_y + door_h * 0.42, 0.04, rx=math.pi * 0.5))
    # Upper transom fanlight grille
    trans_y = base_y + door_h * 0.89
    b.add("oak", make_box_verts(w + 0.06, 0.08, 0.18), m @ model_trs(0.0, base_y + door_h * 0.79, -0.02))
    b.add("glass", make_box_verts(w * 0.92, door_h * 0.19, 0.08), m @ model_trs(0.0, trans_y, -0.06))
    for gx in (-w * 0.28, 0.0, w * 0.28):
        b.add("iron", make_cylinder_verts(0.022, 0.022, door_h * 0.19, segs=6), m @ model_trs(gx, base_y + door_h * 0.80, -0.01))


def _add_detailed_window(
    b: MaterialBuckets,
    cx: float,
    cy: float,
    cz: float,
    rot_y: float = 0.0,
    w: float = 1.22,
    h: float = 1.72,
    shutter_mat: str = "shutter_blue",
    frame_mat: str = "marble",
    ground_grille: bool = False,
) -> None:
    """Deep-reveal window with 4-sided stone surround, sill corbels, oak sash mullions & louvered shutters or iron grille."""
    m = model_trs(cx, cy, cz, ry=rot_y)
    # Stone surround: sill + twin corbels + jambs + projecting lintel
    b.add(frame_mat, make_box_verts(w + 0.38, 0.16, 0.36), m @ model_trs(0.0, -h * 0.5 - 0.07, 0.07))
    for cb_x in (-w * 0.38, w * 0.38):
        b.add(frame_mat, make_box_verts(0.16, 0.20, 0.28), m @ model_trs(cb_x, -h * 0.5 - 0.22, 0.06))
    b.add(frame_mat, make_box_verts(0.15, h, 0.28), m @ model_trs(-w * 0.5 - 0.075, 0.0, 0.02))
    b.add(frame_mat, make_box_verts(0.15, h, 0.28), m @ model_trs(w * 0.5 + 0.075, 0.0, 0.02))
    b.add(frame_mat, make_box_verts(w + 0.42, 0.20, 0.38), m @ model_trs(0.0, h * 0.5 + 0.09, 0.08))
    # Recessed glass pane + 2x3 wooden window mullions
    b.add("glass", make_box_verts(w, h, 0.08), m @ model_trs(0.0, 0.0, -0.06))
    b.add("oak", make_box_verts(0.06, h, 0.12), m @ model_trs(0.0, 0.0, -0.02))
    for my in (-h * 0.18, h * 0.18):
        b.add("oak", make_box_verts(w, 0.055, 0.12), m @ model_trs(0.0, my, -0.02))
    if ground_grille:
        for bx in (-w * 0.28, 0.0, w * 0.28):
            b.add("iron", make_cylinder_verts(0.022, 0.022, h - 0.04, segs=6), m @ model_trs(bx, -h * 0.5 + 0.02, 0.06))
        for by in (-h * 0.25, h * 0.25):
            b.add("iron", make_box_verts(w - 0.02, 0.04, 0.04), m @ model_trs(0.0, by, 0.06))
    else:
        sh_w = min(0.48, w * 0.42)
        for sd in (-1.0, 1.0):
            sm = m @ model_trs(sd * (w * 0.5 + sh_w * 0.5 + 0.12), 0.0, 0.12, ry=sd * -0.24)
            b.add(shutter_mat, make_box_verts(sh_w, h - 0.06, 0.05), sm, tint=(0.94, 0.94, 0.94))
            for lv in (-0.34, -0.11, 0.11, 0.34):
                b.add(shutter_mat, make_box_verts(sh_w * 0.82, 0.09, 0.075), sm @ model_trs(0.0, lv * h, 0.015, rx=0.35), tint=(0.78, 0.78, 0.78))
            for hg_y in (-h * 0.32, h * 0.32):
                b.add("iron", make_box_verts(sh_w * 0.65, 0.045, 0.09), sm @ model_trs(-sd * sh_w * 0.14, hg_y, 0.01))


def _add_open_mediterranean_chimney(
    b: MaterialBuckets,
    cx: float,
    bot_y: float,
    cz: float,
    shaft_h: float = 2.05,
    w: float = 0.96,
    shaft_mat: str = "seawall",
    cap_mat: str = "terracotta",
) -> None:
    """True hollow open-flue chimney with soot-darkened throat, neck band, 4 open corner piers & terracotta rain cowl."""
    m = model_trs(cx, bot_y, cz)
    wt = 0.18
    body_h = max(1.0, shaft_h - 0.45)
    inner_w = w - 2.0 * wt
    # Dark soot flue floor & hollow 4-wall shaft (open from top!)
    b.add(shaft_mat, make_box_verts(inner_w, 0.06, inner_w), m @ model_trs(0.0, body_h * 0.35, 0.0), tint=(0.08, 0.08, 0.08))
    for sz in (-1.0, 1.0):
        b.add(shaft_mat, make_box_verts(w, body_h, wt), m @ model_trs(0.0, body_h * 0.5, sz * (w - wt) * 0.5))
    for sx in (-1.0, 1.0):
        b.add(shaft_mat, make_box_verts(wt, body_h, inner_w), m @ model_trs(sx * (w - wt) * 0.5, body_h * 0.5, 0.0))
    # Moulded stone neck ring (4 perimeter strips keeping center open!)
    nw = w + 0.22
    nt = wt + 0.10
    for sz in (-1.0, 1.0):
        b.add(shaft_mat, make_box_verts(nw, 0.14, nt), m @ model_trs(0.0, body_h + 0.07, sz * (nw - nt) * 0.5), tint=(0.84, 0.82, 0.78))
    for sx in (-1.0, 1.0):
        b.add(shaft_mat, make_box_verts(nt, 0.14, inner_w), m @ model_trs(sx * (nw - nt) * 0.5, body_h + 0.07, 0.0), tint=(0.84, 0.82, 0.78))
    # 4 corner vent piers leaving all 4 sides open + terracotta rain cowl hood
    pier_h = 0.44
    for px in (-1.0, 1.0):
        for pz in (-1.0, 1.0):
            b.add(shaft_mat, make_box_verts(0.18, pier_h, 0.18), m @ model_trs(px * (w * 0.5 - 0.09), body_h + 0.14 + pier_h * 0.5, pz * (w * 0.5 - 0.09)))
    hood_y = body_h + 0.14 + pier_h
    for side in (-1.0, 1.0):
        b.add(cap_mat, make_box_verts(w + 0.34, 0.10, w * 0.72), m @ model_trs(0.0, hood_y + 0.14, side * w * 0.24, rx=side * 0.44))
    b.add(cap_mat, make_cylinder_verts(0.09, 0.09, w + 0.36, segs=7), m @ model_trs(-(w + 0.36) * 0.5, hood_y + 0.28, 0.0, rz=-math.pi * 0.5))


def _add_wall_oil_lantern(b: MaterialBuckets, cx: float, cy: float, cz: float, rot_y: float = 0.0) -> None:
    """Forged iron wall-bracket olive-oil lantern with iron bowl, 4-rib cage & glowing amber wick flame."""
    m = model_trs(cx, cy, cz, ry=rot_y)
    b.add("iron", make_box_verts(0.14, 0.34, 0.06), m @ model_trs(0.0, 0.0, 0.03))
    b.add("iron", _make_sculpted_tube_verts([
        (0.0, 0.08, 0.04, 0.025), (0.0, 0.26, 0.26, 0.022), (0.0, 0.22, 0.50, 0.020),
    ], segs=6), m)
    lx, lz = 0.0, 0.50
    b.add("iron", make_cylinder_verts(0.11, 0.06, 0.10, segs=8), m @ model_trs(lx, -0.22, lz), tint=(0.82, 0.62, 0.38))
    b.add("flame", make_lathe_verts([(0.01, 0.0), (0.055, 0.06), (0.040, 0.13), (0.008, 0.19)], segs=8), m @ model_trs(lx, -0.12, lz))
    for i in range(4):
        ang = (i / 4.0) * math.pi * 2.0 + math.pi * 0.25
        b.add("iron", make_cylinder_verts(0.014, 0.014, 0.32, segs=5), m @ model_trs(lx + math.cos(ang) * 0.12, -0.14, lz + math.sin(ang) * 0.12))
    b.add("iron", make_cylinder_verts(0.17, 0.03, 0.15, segs=8), m @ model_trs(lx, 0.16, lz), tint=(0.82, 0.62, 0.38))


def make_mediterranean_house_template(
    shutter_key: str = "shutter_blue",
    stucco_key: str = "stucco",
    roof_key: str = "terracotta",
) -> dict[str, np.ndarray]:
    """
    True zero-Z-fighting 16th-century Mediterranean port house (12m x 7.5m x 9.6m)
    with -8.5m stone terrace skirt, stone arcade loggia, arched iron-studded doorway,
    deep stone-framed shuttered & iron-grilled windows, oil wall lantern & hollow open chimney.
    """
    b = MaterialBuckets()
    w, hg, hu, d = 12.0, 3.8, 3.7, 9.6

    # Deep stone foundation skirt (-8.5m..0.0m) so hillside houses never float
    b.add("seawall", make_box_verts(w + 0.35, 8.5, d + 0.35, ao_bot=0.52, ao_top=0.88), model_trs(0.0, -4.25, 0.0))

    # Stone foundation & recessed ground arcade
    b.add("seawall", make_box_verts(w + 0.5, 0.7, d + 0.5, ao_bot=0.65, ao_top=0.95), model_trs(0.0, 0.35, 0.0))
    b.add("seawall", make_arched_wall_verts(w, hg, 0.75, 3, 2.15, hg * 0.76), model_trs(0.0, 0.7, d * 0.5 - 0.375))
    b.add("seawall", make_box_verts(w - 0.6, hg, d - 1.9, ao_bot=0.68, ao_top=0.92), model_trs(0.0, 0.7 + hg * 0.5, -0.75))
    _add_arched_doorway(b, 0.0, 0.7, d * 0.5 - 1.65, w=1.65, h=hg * 0.74, door_mat="oak", frame_mat="marble", step=True)
    # Authentic Ottoman-era ground-floor iron-grilled side windows + olive oil jar & wall lantern
    for sx in (-1.0, 1.0):
        _add_detailed_window(b, sx * (w * 0.5 - 0.30), 0.7 + hg * 0.52, -0.8, rot_y=sx * math.pi * 0.5, w=0.95, h=1.25, shutter_mat=shutter_key, ground_grille=True)
    _add_wall_oil_lantern(b, w * 0.24, 0.7 + hg * 0.72, d * 0.5 + 0.02)
    b.add("terracotta", make_lathe_verts([(0.22, 0.0), (0.38, 0.42), (0.34, 0.85), (0.18, 1.05), (0.24, 1.15)], segs=10), model_trs(-w * 0.24, 0.7, d * 0.5 - 0.95))

    belt_y = 0.7 + hg
    b.add("marble", make_box_verts(w + 0.55, 0.38, d + 0.55, ao_bot=0.82), model_trs(0.0, belt_y + 0.19, 0.0))

    # Upper stucco core + recessed window facade piers
    ub_y = belt_y + 0.38
    b.add(stucco_key, make_box_verts(w - 0.65, hu, d - 0.55, ao_bot=0.85), model_trs(0.0, ub_y + hu * 0.5, -0.22))
    win_w, win_h = 1.3, 1.95
    win_bot = ub_y + hu * 0.23
    win_top = win_bot + win_h
    b.add(stucco_key, make_box_verts(w - 0.1, hu * 0.23, 0.38), model_trs(0.0, ub_y + hu * 0.115, d * 0.5 - 0.19))
    top_h = max(0.35, hu - (hu * 0.23 + win_h))
    b.add(stucco_key, make_box_verts(w - 0.1, top_h, 0.38), model_trs(0.0, win_top + top_h * 0.5, d * 0.5 - 0.19))

    win_xs = [-w * 0.28, 0.0, w * 0.28]
    pier_spans = [
        (-w * 0.5 + 0.05, win_xs[0] - win_w * 0.5),
        (win_xs[0] + win_w * 0.5, win_xs[1] - win_w * 0.5),
        (win_xs[1] + win_w * 0.5, win_xs[2] - win_w * 0.5),
        (win_xs[2] + win_w * 0.5, w * 0.5 - 0.05),
    ]
    for x1, x2 in pier_spans:
        pw = max(0.3, x2 - x1)
        b.add(stucco_key, make_box_verts(pw, win_h, 0.38), model_trs((x1 + x2) * 0.5, win_bot + win_h * 0.5, d * 0.5 - 0.19))

    for wx in win_xs:
        _add_detailed_window(b, wx, win_bot + win_h * 0.5, d * 0.5 - 0.22, w=win_w, h=win_h, shutter_mat=shutter_key)
    for sx in (-1.0, 1.0):
        _add_detailed_window(b, sx * (w * 0.5 - 0.32), win_bot + win_h * 0.5, -0.25, rot_y=sx * math.pi * 0.5, w=1.18, h=1.68, shutter_mat=shutter_key)

    # Corner stone quoins
    for qx in (-w * 0.49, w * 0.49):
        for qz in (-d * 0.49, d * 0.49):
            qy = 0.45
            while qy < hu - 0.3:
                b.add("marble_dark", make_box_verts(0.5, 0.4, 0.5), model_trs(qx, ub_y + qy, qz))
                qy += 0.85

    # Iron balcony
    b.add("marble", make_box_verts(w * 0.42, 0.16, 1.05), model_trs(0.0, ub_y + 0.08, d * 0.5 + 0.48))
    b.add("iron", make_box_verts(w * 0.42, 0.08, 0.08), model_trs(0.0, ub_y + 0.94, d * 0.5 + 0.95))
    bx = -w * 0.19
    while bx <= w * 0.19 + 0.01:
        b.add("iron", make_cylinder_verts(0.028, 0.028, 0.84, segs=6), model_trs(bx, ub_y + 0.12, d * 0.5 + 0.95))
        bx += 0.36

    # Gable stucco ends + barrel-tile pitched roof + oak rafters + true open hollow chimney
    roof_y = ub_y + hu
    ridge_h = 3.2
    gable = make_triangular_prism_verts(d, ridge_h, w - 0.16)
    b.add(stucco_key, gable, model_trs(0.0, roof_y, 0.0, ry=math.pi * 0.5))

    overhang = 0.8
    slope_len = math.hypot(d * 0.5 + overhang, ridge_h + 0.18)
    slope_ang = math.atan2(ridge_h + 0.18, d * 0.5 + overhang)
    for side in (-1, 1):
        b.add(
            roof_key,
            make_box_verts(w + overhang * 2, 0.24, slope_len),
            model_trs(0.0, roof_y + ridge_h * 0.5, side * (d * 0.25 + overhang * 0.45), rx=side * slope_ang),
        )
    b.add(roof_key, make_cylinder_verts(0.24, 0.24, w + overhang * 2 + 0.1, segs=8), model_trs(-(w + overhang * 2) * 0.5, roof_y + ridge_h + 0.22, 0.0, rz=-math.pi * 0.5))

    rx = -w * 0.44
    while rx <= w * 0.45:
        for side in (-1, 1):
            b.add("oak", make_box_verts(0.14, 0.16, 0.78), model_trs(rx, roof_y - 0.12, side * (d * 0.5 + 0.24)))
        rx += 1.25

    _add_open_mediterranean_chimney(b, w * 0.28, roof_y + ridge_h * 0.45, -d * 0.15, shaft_h=2.35, w=0.98, shaft_mat="seawall", cap_mat=roof_key)
    return b.build_arrays()


def make_billowing_sail_verts(w: float, h: float, belly: float = 1.35, nx: int = 10, ny: int = 8, stripe_rgb=None) -> np.ndarray:
    """Smooth-normal 10x8 wind-filled 3D sail hanging downward from yard (y: 0 -> -h), billowing +Z."""
    pts = np.zeros((ny + 1, nx + 1, 3), dtype=np.float32)
    uvs = np.zeros((ny + 1, nx + 1, 2), dtype=np.float32)
    cols = np.ones((ny + 1, nx + 1, 3), dtype=np.float32)
    for j in range(ny + 1):
        v = j / ny
        for i in range(nx + 1):
            u = i / nx
            taper = 1.0 - 0.10 * math.sin(v * math.pi)
            x = (u - 0.5) * w * taper
            y = -v * h
            z = belly * math.sin(u * math.pi) * (math.sin(v * math.pi) * 0.88 + 0.12 * v)
            pts[j, i] = (x, y, z)
            uvs[j, i] = (u * 2.0, v * 2.0)
            shade = 0.85 + 0.14 * (1.0 - v) - 0.04 * abs(math.sin(u * math.pi * 4.0))
            if stripe_rgb is not None and (0.36 <= u <= 0.64 or 0.36 <= v <= 0.62):
                cols[j, i] = (stripe_rgb[0] * shade, stripe_rgb[1] * shade, stripe_rgb[2] * shade)
            else:
                cols[j, i] = (shade, shade * 0.98, shade * 0.94)

    nrm_acc = np.zeros((ny + 1, nx + 1, 3), dtype=np.float32)
    for j in range(ny):
        for i in range(nx):
            p00, p10, p01, p11 = pts[j, i], pts[j, i + 1], pts[j + 1, i], pts[j + 1, i + 1]
            fn1 = np.cross(p01 - p00, p11 - p00)
            fn2 = np.cross(p11 - p00, p10 - p00)
            nrm_acc[j, i] += fn1 + fn2
            nrm_acc[j + 1, i] += fn1
            nrm_acc[j + 1, i + 1] += fn1 + fn2
            nrm_acc[j, i + 1] += fn2
    nl = np.linalg.norm(nrm_acc, axis=2, keepdims=True) + 1e-6
    nrms = nrm_acc / nl

    rows = []
    for j in range(ny):
        for i in range(nx):
            v00 = [*pts[j, i], *nrms[j, i], *uvs[j, i], *cols[j, i]]
            v10 = [*pts[j, i + 1], *nrms[j, i + 1], *uvs[j, i + 1], *cols[j, i + 1]]
            v01 = [*pts[j + 1, i], *nrms[j + 1, i], *uvs[j + 1, i], *cols[j + 1, i]]
            v11 = [*pts[j + 1, i + 1], *nrms[j + 1, i + 1], *uvs[j + 1, i + 1], *cols[j + 1, i + 1]]
            rows.extend([v00, v01, v11, v00, v11, v10])
    return np.array(rows, dtype=np.float32)


def make_galleon_ship_template(length: float = 30.0, beam: float = 7.8, furled: bool = True, pennant_key: str = "cloth_crimson") -> dict[str, np.ndarray]:
    """High-detail 16-station smooth-hull 16th-century galleon with bronze cannons, rubbing wales, prow beakhead & anchors, ornate stern windows & lanterns, ratline shrouds & smooth billowing heraldic sails."""
    b = MaterialBuckets()
    mid_h = 3.7

    # 16 smooth longitudinal hull stations: (z_norm, width_factor, sheer_factor, keel_y)
    n_st = 16
    n_pr = 9  # 9 cross-section vertices per station (port gunwale -> keel -> starboard gunwale)
    grid_pts = np.zeros((n_st, n_pr, 3), dtype=np.float32)
    grid_uvs = np.zeros((n_st, n_pr, 2), dtype=np.float32)
    grid_col = np.ones((n_st, n_pr, 3), dtype=np.float32)

    for si in range(n_st):
        u = si / (n_st - 1)  # 0 stern -> 1 prow
        t = -0.48 + u * 1.02
        z = t * length
        # Smooth beam, sheer & keel profiles
        wf = math.sin(min(1.0, max(0.05, u * 0.94 + 0.06)) * math.pi * 0.88) ** 0.72
        if u < 0.15:
            wf = max(0.46, wf)
        if u > 0.88:
            wf *= max(0.04, 1.0 - ((u - 0.88) / 0.12) ** 1.35)
        sf = 0.68 * ((1.0 - u) ** 2.2) + 0.78 * (max(0.0, u - 0.45) / 0.55) ** 1.8
        ky = -1.9 + 2.5 * ((2.0 * u - 1.0) ** 4)
        hw = beam * 0.5 * wf
        ty = mid_h + sf * 2.15
        my = (ty + ky) * 0.52
        pts_cs = [
            (-hw * 0.88, ty),
            (-hw * 0.98, ty * 0.75 + my * 0.25),
            (-hw * 1.04, my + 0.15),
            (-hw * 0.74, ky + 0.85),
            (0.0, ky),
            (hw * 0.74, ky + 0.85),
            (hw * 1.04, my + 0.15),
            (hw * 0.98, ty * 0.75 + my * 0.25),
            (hw * 0.88, ty),
        ]
        for pi, (px, py) in enumerate(pts_cs):
            grid_pts[si, pi] = (px, py, z)
            grid_uvs[si, pi] = (u * 5.0, (pi / (n_pr - 1)) * 2.0)
            shade = 0.64 if py < 0.6 else (0.86 if pi in (0, 8) else 0.96)
            grid_col[si, pi] = (shade, shade * 0.97, shade * 0.92)

    # Smooth vertex-averaged normals across hull mesh
    n_acc = np.zeros_like(grid_pts)
    for si in range(n_st - 1):
        for pi in range(n_pr - 1):
            a = grid_pts[si, pi]
            c = grid_pts[si, pi + 1]
            d = grid_pts[si + 1, pi]
            e = grid_pts[si + 1, pi + 1]
            f1 = np.cross(c - a, e - a)
            f2 = np.cross(e - a, d - a)
            n_acc[si, pi] += f1 + f2
            n_acc[si, pi + 1] += f1
            n_acc[si + 1, pi + 1] += f1 + f2
            n_acc[si + 1, pi] += f2
    n_acc /= (np.linalg.norm(n_acc, axis=2, keepdims=True) + 1e-6)

    hull_rows = []
    for si in range(n_st - 1):
        for pi in range(n_pr - 1):
            va = [*grid_pts[si, pi], *n_acc[si, pi], *grid_uvs[si, pi], *grid_col[si, pi]]
            vc = [*grid_pts[si, pi + 1], *n_acc[si, pi + 1], *grid_uvs[si, pi + 1], *grid_col[si, pi + 1]]
            vd = [*grid_pts[si + 1, pi], *n_acc[si + 1, pi], *grid_uvs[si + 1, pi], *grid_col[si + 1, pi]]
            ve = [*grid_pts[si + 1, pi + 1], *n_acc[si + 1, pi + 1], *grid_uvs[si + 1, pi + 1], *grid_col[si + 1, pi + 1]]
            hull_rows.extend([va, vc, ve, va, ve, vd])
    b.add("oak", np.array(hull_rows, dtype=np.float32))

    # Raised Gunwale Bulwark Rails & 3 Horizontal Rubbing Wales hugging hull curves
    for si in range(n_st - 2):
        for side_idx in (0, n_pr - 1):
            p0 = grid_pts[si, side_idx]
            p1 = grid_pts[si + 1, side_idx]
            seg_len = float(np.linalg.norm(p1 - p0)) + 0.08
            ang_y = math.atan2(float(p1[0] - p0[0]), float(p1[2] - p0[2]))
            ang_x = -math.atan2(float(p1[1] - p0[1]), max(1e-4, math.hypot(float(p1[0] - p0[0]), float(p1[2] - p0[2]))))
            mx, my_g, mz_g = (p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5
            b.add("oak", make_box_verts(0.24, 0.72, seg_len), model_trs(mx, my_g + 0.36, mz_g, ry=ang_y, rx=ang_x), tint=(0.76, 0.72, 0.68))
            b.add("oak", make_box_verts(0.32, 0.22, seg_len), model_trs(mx, my_g - 0.75, mz_g, ry=ang_y, rx=ang_x), tint=(0.55, 0.50, 0.45))

    # Flat transom close + rudder blade + prow carved beakhead & figurehead
    b.add("oak", make_box_verts(beam * 0.46, 4.6, 0.35), model_trs(0.0, mid_h - 0.1, -0.478 * length), tint=(0.68, 0.64, 0.60))
    b.add("oak", make_box_verts(0.22, 3.6, 1.35), model_trs(0.0, 0.6, -0.495 * length), tint=(0.62, 0.56, 0.50))
    b.add("gold", make_lathe_verts([(0.24, 0.0), (0.36, 0.5), (0.22, 1.1), (0.30, 1.5), (0.08, 1.85)], segs=10),
          model_trs(0.0, mid_h + 1.5, 0.54 * length, rx=0.65))

    # Twin Hanging Bow Anchors with Visible Braided Hemp Anchor Cables
    for sx in (-1.0, 1.0):
        ax, ay, az = sx * beam * 0.28, mid_h + 1.2, 0.40 * length
        b.add("iron", make_cylinder_verts(0.08, 0.08, 1.65, segs=6), model_trs(ax, ay - 1.5, az))
        b.add("iron", make_box_verts(1.05, 0.16, 0.16), model_trs(ax, ay - 0.1, az))
        b.add("iron", make_box_verts(0.95, 0.18, 0.16), model_trs(ax, ay - 1.5, az, rz=0.18))
        _add_catenary_rope(b, (ax, ay + 0.16, az), (sx * beam * 0.20, mid_h + 0.45, 0.44 * length), sag=0.22, radius=0.068)

    # 14 Detailed Broadside Bronze Cannons (7 per side) with Framed Open Gunport Lids & Lanyards
    for si_c in range(3, 10):
        pz_c = float(grid_pts[si_c, 0, 2])
        px_c = abs(float(grid_pts[si_c, 1, 0]))
        py_c = float(grid_pts[si_c, 1, 1]) + 0.15
        for sx in (-1.0, 1.0):
            # Framed gunport aperture + dark iron recoil housing + hinged open oak port lid with hemp lift lanyard
            b.add("iron", make_box_verts(0.18, 0.56, 0.62), model_trs(sx * (px_c + 0.05), py_c, pz_c))
            b.add("oak", make_box_verts(0.10, 0.52, 0.58),
                  model_trs(sx * (px_c + 0.26), py_c + 0.42, pz_c, rz=sx * 0.68), tint=(0.68, 0.62, 0.56))
            _add_straight_rope(b, (sx * (px_c + 0.42), py_c + 0.55, pz_c), (sx * (px_c + 0.02), py_c + 0.88, pz_c), radius=0.030)
            b.add("bronze", make_lathe_verts([
                (0.18, 0.0), (0.17, 0.45), (0.19, 0.48), (0.15, 0.95), (0.12, 1.24), (0.16, 1.34), (0.145, 1.40)
            ], segs=10, uv_scale=0.6), model_trs(sx * (px_c - 0.02), py_c, pz_c, rz=sx * -math.pi * 0.5))
            b.add("iron", make_cylinder_verts(0.092, 0.092, 0.08, segs=8),
                  model_trs(sx * (px_c + 1.34), py_c, pz_c, rz=sx * -math.pi * 0.5), tint=(0.04, 0.04, 0.05))

    # Decks, Raised Quarterdeck / Forecastle, Companionway Stairs, Cargo Grating & Capstan
    b.add("oak", make_box_verts(beam * 0.84, 0.35, length * 0.84), model_trs(0.0, mid_h * 0.94, 0.0))
    b.add("oak", make_box_verts(beam * 0.68, 1.65, length * 0.28), model_trs(0.0, mid_h + 1.0, -length * 0.32))
    b.add("oak", make_box_verts(beam * 0.60, 1.25, length * 0.22), model_trs(0.0, mid_h + 2.35, -length * 0.37))
    b.add("oak", make_box_verts(beam * 0.54, 1.2, length * 0.18), model_trs(0.0, mid_h + 0.82, length * 0.33))
    b.add("oak", make_box_verts(2.4, 0.24, 3.2), model_trs(0.0, mid_h + 0.16, 0.08 * length), tint=(0.62, 0.58, 0.54))
    b.add("oak", make_cylinder_verts(0.38, 0.44, 0.95, segs=10), model_trs(0.0, mid_h + 0.12, -0.06 * length))
    for sb in (-1.3, 1.3):
        b.add("oak", make_cylinder_verts(0.34, 0.34, 0.85, segs=8), model_trs(sb, mid_h + 0.12, 0.02 * length))

    # Ornate Stern Gallery: Gold Transom, 5 Arched Glass Windows, Quarter Galleries & 3 Glowing Stern Lanterns
    b.add("gold", make_box_verts(beam * 0.54, 1.25, 0.32), model_trs(0.0, mid_h + 1.45, -length * 0.472))
    b.add("gold", make_box_verts(beam * 0.46, 0.95, 0.28), model_trs(0.0, mid_h + 2.65, -length * 0.468))
    for wx in (-beam * 0.18, -beam * 0.09, 0.0, beam * 0.09, beam * 0.18):
        b.add("glass", make_box_verts(0.54, 0.82, 0.14), model_trs(wx, mid_h + 1.45, -length * 0.482))
    for sx in (-1.0, 1.0):
        b.add("gold", make_box_verts(0.55, 1.3, 2.2), model_trs(sx * beam * 0.30, mid_h + 1.5, -length * 0.42))
    # 3 Forged Gold/Iron Stern Ship Lanterns with Framed Glass Cages, Cupola Caps & Oil-Wick Flames
    for lx_l, ly_l in [(-1.1, mid_h + 3.45), (0.0, mid_h + 3.72), (1.1, mid_h + 3.45)]:
        b.add("gold", make_cylinder_verts(0.16, 0.24, 0.50, segs=8), model_trs(lx_l, ly_l - 0.25, -length * 0.485))
        b.add("glass", make_cylinder_verts(0.17, 0.19, 0.40, segs=8), model_trs(lx_l, ly_l + 0.25, -length * 0.485), tint=(1.4, 1.05, 0.55))
        for k_bar in range(6):
            ba = (k_bar / 6.0) * math.pi * 2.0
            b.add("iron", make_cylinder_verts(0.018, 0.018, 0.44, segs=4),
                  model_trs(lx_l + math.cos(ba) * 0.20, ly_l + 0.24, -length * 0.485 + math.sin(ba) * 0.20))
        b.add("gold", make_lathe_verts([(0.23, 0.0), (0.21, 0.08), (0.10, 0.20), (0.01, 0.28)], segs=8),
              model_trs(lx_l, ly_l + 0.65, -length * 0.485))
        b.add("flame", make_lathe_verts([(0.01, 0.0), (0.055, 0.07), (0.042, 0.15), (0.008, 0.23)], segs=7),
              model_trs(lx_l, ly_l + 0.30, -length * 0.485))

    # Bowsprit + Stay & Billowing Spritsail + Visible Hemp Bobstay/Jibstay
    b.add("oak", make_cylinder_verts(0.24, 0.10, length * 0.38, segs=8), model_trs(0.0, mid_h + 1.5, length * 0.46, rx=1.18))
    bs_tip = (0.0, mid_h + 1.5 + math.cos(1.18) * length * 0.36, length * 0.46 + math.sin(1.18) * length * 0.36)
    _add_straight_rope(b, (0.0, mid_h + 0.15, length * 0.49), bs_tip, radius=0.070)
    _add_straight_rope(b, (0.0, mid_h + 1.9, length * 0.44), bs_tip, radius=0.062)
    if not furled:
        b.add("oak", make_cylinder_verts(0.10, 0.08, beam * 0.72, segs=6), model_trs(-beam * 0.36, mid_h + 2.45, length * 0.62, rz=-math.pi * 0.5))
        b.add("sail", make_billowing_sail_verts(beam * 0.66, 2.9, belly=0.75), model_trs(0.0, mid_h + 2.45, length * 0.62, rx=-0.18))

    # 3 Stepped Masts, Fenced Fighting Tops, Clearly Visible Hemp Shroud Ladders, Stays, Lifts & Sails
    masts = [
        (0.24 * length, 17.5, 0.38, beam * 1.18, False, None),
        (-0.02 * length, 22.0, 0.46, beam * 1.50, False, (0.76, 0.22, 0.18)),
        (-0.30 * length, 15.2, 0.32, beam * 0.94, True, None),
    ]
    # Heavy standing longitudinal stays between bowsprit, masts & stern
    _add_catenary_rope(b, bs_tip, (0.0, mid_h + 17.5 * 0.63, 0.24 * length), sag=0.35, radius=0.072)
    _add_catenary_rope(b, (0.0, mid_h + 17.5 * 0.92, 0.24 * length), (0.0, mid_h + 22.0 * 0.64, -0.02 * length), sag=0.28, radius=0.076)
    _add_catenary_rope(b, (0.0, mid_h + 22.0 * 0.92, -0.02 * length), (0.0, mid_h + 15.2 * 0.64, -0.30 * length), sag=0.25, radius=0.072)
    _add_catenary_rope(b, (0.0, mid_h + 15.2 * 0.90, -0.30 * length), (0.0, mid_h + 2.9, -0.47 * length), sag=0.28, radius=0.064)

    for mz, mh, mr, yw, is_mizzen, heraldic_rgb in masts:
        b.add("oak", make_cylinder_verts(mr, mr * 0.74, mh * 0.64, segs=10), model_trs(0.0, mid_h, mz))
        b.add("oak", make_box_verts(mr * 2.6, 0.45, mr * 2.6), model_trs(0.0, mid_h + mh * 0.63, mz))
        b.add("oak", make_cylinder_verts(mr * 0.68, mr * 0.42, mh * 0.38, segs=10), model_trs(0.0, mid_h + mh * 0.62, mz + 0.18))
        # Fenced circular crow's nest fighting top
        b.add("oak", make_cylinder_verts(1.22, 0.98, 0.85, segs=12), model_trs(0.0, mid_h + mh * 0.60, mz))

        # Full standing braided-hemp shroud rope ladders (3 thick shrouds/side + horizontal ratlines + upper topmast stays)
        for side in (-1.0, 1.0):
            sh_h = mh * 0.60
            sh_dx = side * (beam * 0.42)
            for sz_off in (-1.35, 0.0, 1.35):
                _add_straight_rope(
                    b,
                    (sh_dx, mid_h + 0.25, mz + sz_off),
                    (side * 0.72, mid_h + sh_h + 0.10, mz + sz_off * 0.25),
                    radius=0.056,
                )
            _add_straight_rope(b, (side * 0.95, mid_h + sh_h + 0.20, mz), (0.0, mid_h + mh * 0.94, mz), radius=0.046)
            # Horizontal ratline rungs climbing shrouds
            for rf in (0.14, 0.28, 0.42, 0.56, 0.70, 0.84):
                rx_r = side * (beam * 0.42 * (1.0 - rf) + 0.72 * rf)
                ry_r = mid_h + 0.25 + sh_h * rf
                rz_span = 1.35 * (1.0 - rf * 0.72)
                _add_straight_rope(b, (rx_r, ry_r, mz - rz_span), (rx_r, ry_r, mz + rz_span), radius=0.036, segs=4)

        # Twin-tail masthead heraldic pennant
        b.add(pennant_key, make_box_verts(0.10, 0.65, 3.2), model_trs(0.0, mid_h + mh - 0.35, mz - 1.5, ry=0.14))

        if is_mizzen:
            b.add("oak", make_cylinder_verts(0.13, 0.09, yw * 1.18, segs=7), model_trs(0.0, mid_h + mh * 0.48, mz - yw * 0.52, rx=1.12))
            _add_straight_rope(b, (0.0, mid_h + mh * 0.78, mz), (0.0, mid_h + mh * 0.48 + math.cos(1.12) * yw * 0.48, mz + yw * 0.42), radius=0.044)
            if not furled:
                b.add("sail", make_billowing_sail_verts(yw * 0.80, mh * 0.38, belly=0.78, nx=8, ny=6), model_trs(0.0, mid_h + mh * 0.62, mz - 0.4, ry=0.45))
            else:
                b.add("sail", make_cylinder_verts(0.32, 0.26, yw * 0.95, segs=7), model_trs(0.0, mid_h + mh * 0.46, mz - yw * 0.44, rx=1.12))
        else:
            for yf in (0.42, 0.76):
                yy = mid_h + mh * yf
                cur_w = yw * (1.0 if yf < 0.5 else 0.72)
                b.add("oak", make_cylinder_verts(0.14, 0.11, cur_w, segs=8), model_trs(-cur_w * 0.5, yy, mz + 0.25, rz=-math.pi * 0.5))
                # Port & starboard yardarm lift ropes up to masthead
                for side_l in (-1.0, 1.0):
                    _add_straight_rope(b, (side_l * cur_w * 0.48, yy, mz + 0.25), (0.0, mid_h + mh * (0.64 if yf < 0.5 else 0.96), mz), radius=0.042)
                if furled:
                    b.add("sail", make_cylinder_verts(0.42, 0.36, cur_w * 0.92, segs=8), model_trs(-cur_w * 0.46, yy - 0.32, mz + 0.35, rz=-math.pi * 0.5))
                else:
                    sh = mh * (0.31 if yf < 0.5 else 0.22)
                    cur_stripe = heraldic_rgb if yf < 0.5 else None
                    b.add("sail", make_billowing_sail_verts(cur_w * 0.92, sh, belly=1.40 if yf < 0.5 else 0.95, stripe_rgb=cur_stripe), model_trs(0.0, yy - 0.1, mz + 0.35))

    return b.build_arrays()


def make_open_skiff_verts() -> np.ndarray:
    """Open U-shaped hollow wooden harbor rowing boat with thwarts & oars."""
    b = MaterialBuckets()
    segs = 10
    rows = []
    stations = [(-1.7, 0.12), (-1.0, 0.65), (0.0, 0.85), (1.0, 0.65), (1.7, 0.10)]
    for si in range(len(stations) - 1):
        z0, w0 = stations[si]
        z1, w1 = stations[si + 1]
        for k in range(segs):
            a0 = math.pi + (k / segs) * math.pi
            a1 = math.pi + ((k + 1) / segs) * math.pi
            x00, y00 = math.cos(a0) * w0, math.sin(a0) * 0.58 + 0.45
            x01, y01 = math.cos(a1) * w0, math.sin(a1) * 0.58 + 0.45
            x10, y10 = math.cos(a0) * w1, math.sin(a0) * 0.58 + 0.45
            x11, y11 = math.cos(a1) * w1, math.sin(a1) * 0.58 + 0.45
            nx, ny = math.cos((a0 + a1) * 0.5), math.sin((a0 + a1) * 0.5)
            v00 = [x00, y00, z0, nx, ny, 0, si * 0.5, k * 0.25, 0.9, 0.9, 0.9]
            v01 = [x01, y01, z0, nx, ny, 0, si * 0.5, (k + 1) * 0.25, 0.9, 0.9, 0.9]
            v10 = [x10, y10, z1, nx, ny, 0, (si + 1) * 0.5, k * 0.25, 0.9, 0.9, 0.9]
            v11 = [x11, y11, z1, nx, ny, 0, (si + 1) * 0.5, (k + 1) * 0.25, 0.9, 0.9, 0.9]
            rows.extend([v00, v01, v11, v00, v11, v10])
            # Inner hull surface
            vi00 = [x00, y00, z0, -nx, -ny, 0, si * 0.5, k * 0.25, 0.65, 0.65, 0.65]
            vi01 = [x01, y01, z0, -nx, -ny, 0, si * 0.5, (k + 1) * 0.25, 0.65, 0.65, 0.65]
            vi10 = [x10, y10, z1, -nx, -ny, 0, (si + 1) * 0.5, k * 0.25, 0.65, 0.65, 0.65]
            vi11 = [x11, y11, z1, -nx, -ny, 0, (si + 1) * 0.5, (k + 1) * 0.25, 0.65, 0.65, 0.65]
            rows.extend([vi00, vi11, vi01, vi00, vi10, vi11])
    b.add("oak", np.array(rows, dtype=np.float32))
    for tz in (-0.45, 0.45):
        b.add("oak", make_box_verts(1.25, 0.07, 0.32), model_trs(0.0, 0.38, tz))
    for side in (-1, 1):
        b.add("oak", make_cylinder_verts(0.03, 0.035, 2.4, segs=6), model_trs(side * 0.35, 0.45, -1.0, rx=math.pi * 0.5, rz=side * 0.14))
    return b.buckets["oak"][0] if len(b.buckets["oak"]) == 1 else np.concatenate(b.buckets["oak"], axis=0)


def make_lateen_sail_verts(yard_len: float, drop_h: float, belly: float = 0.55, nx: int = 8, ny: int = 7) -> np.ndarray:
    """Curved wind-filled Mediterranean triangular lateen sail hanging below masthead."""
    pts = np.zeros((ny + 1, nx + 1, 3), dtype=np.float32)
    uvs = np.zeros((ny + 1, nx + 1, 2), dtype=np.float32)
    cols = np.ones((ny + 1, nx + 1, 3), dtype=np.float32)
    for j in range(ny + 1):
        v = j / ny
        for i in range(nx + 1):
            u = i / nx
            # Triangle converging to peak aft/high and broad base forward/low
            z_span = yard_len * (1.0 - v * 0.85)
            z = (u - 0.48) * z_span + v * 0.25 * yard_len
            y = -v * drop_h + (u - 0.5) * yard_len * 0.26 * (1.0 - v)
            x = belly * math.sin(u * math.pi) * math.sin(max(0.08, 1.0 - v) * math.pi * 0.85)
            pts[j, i] = (x, y, z)
            uvs[j, i] = (u * 2.0, v * 2.0)
            s = 0.88 + 0.12 * (1.0 - v)
            cols[j, i] = (s, s * 0.98, s * 0.94)

    nrm = np.zeros_like(pts)
    for j in range(ny):
        for i in range(nx):
            p00, p10, p01, p11 = pts[j, i], pts[j, i + 1], pts[j + 1, i], pts[j + 1, i + 1]
            f1 = np.cross(p01 - p00, p11 - p00)
            f2 = np.cross(p11 - p00, p10 - p00)
            nrm[j, i] += f1 + f2
            nrm[j + 1, i] += f1
            nrm[j + 1, i + 1] += f1 + f2
            nrm[j, i + 1] += f2
    nrm /= (np.linalg.norm(nrm, axis=2, keepdims=True) + 1e-6)

    rows = []
    for j in range(ny):
        for i in range(nx):
            rows.extend([
                [*pts[j, i], *nrm[j, i], *uvs[j, i], *cols[j, i]],
                [*pts[j + 1, i], *nrm[j + 1, i], *uvs[j + 1, i], *cols[j + 1, i]],
                [*pts[j + 1, i + 1], *nrm[j + 1, i + 1], *uvs[j + 1, i + 1], *cols[j + 1, i + 1]],
                [*pts[j, i], *nrm[j, i], *uvs[j, i], *cols[j, i]],
                [*pts[j + 1, i + 1], *nrm[j + 1, i + 1], *uvs[j + 1, i + 1], *cols[j + 1, i + 1]],
                [*pts[j, i + 1], *nrm[j, i + 1], *uvs[j, i + 1], *cols[j, i + 1]],
            ])
    return np.array(rows, dtype=np.float32)


def _add_lofted_boat_hull(
    b: MaterialBuckets,
    length: float,
    beam: float,
    hull_h: float,
    sheer_lift: float = 0.65,
    keel_depth: float = -0.65,
    trim_key: str = "shutter_blue",
    white_upper: bool = True,
):
    """Builds a solid double-ended/curved Mediterranean wooden boat hull with painted sheer strake & solid deck."""
    n_st = 11
    n_pr = 7
    grid = np.zeros((n_st, n_pr, 3), dtype=np.float32)
    uvs = np.zeros((n_st, n_pr, 2), dtype=np.float32)
    cols = np.ones((n_st, n_pr, 3), dtype=np.float32)
    for si in range(n_st):
        u = si / (n_st - 1)
        z = (u - 0.5) * length
        wf = math.sin(max(0.06, min(0.94, u * 0.90 + 0.05)) * math.pi) ** 0.78
        hw = max(0.08, beam * 0.5 * wf)
        ty = hull_h + sheer_lift * ((2.0 * u - 1.0) ** 2)
        ky = keel_depth + 0.55 * ((2.0 * u - 1.0) ** 4)
        my = (ty + ky) * 0.45
        pts_cs = [
            (-hw * 0.94, ty),
            (-hw * 1.02, my + 0.15),
            (-hw * 0.68, ky + 0.35),
            (0.0, ky),
            (hw * 0.68, ky + 0.35),
            (hw * 1.02, my + 0.15),
            (hw * 0.94, ty),
        ]
        for pi, (px, py) in enumerate(pts_cs):
            grid[si, pi] = (px, py, z)
            uvs[si, pi] = (u * 3.0, pi / (n_pr - 1))
            s = 0.68 if py < 0.2 else (0.94 if pi in (0, 6) else 0.86)
            cols[si, pi] = (s, s * 0.97, s * 0.92)

    nrm = np.zeros_like(grid)
    for si in range(n_st - 1):
        for pi in range(n_pr - 1):
            a, c, d, e = grid[si, pi], grid[si, pi + 1], grid[si + 1, pi], grid[si + 1, pi + 1]
            f1 = np.cross(c - a, e - a)
            f2 = np.cross(e - a, d - a)
            nrm[si, pi] += f1 + f2
            nrm[si, pi + 1] += f1
            nrm[si + 1, pi + 1] += f1 + f2
            nrm[si + 1, pi] += f2
    nrm /= (np.linalg.norm(nrm, axis=2, keepdims=True) + 1e-6)

    lower_rows = []
    upper_rows = []
    for si in range(n_st - 1):
        for pi in range(n_pr - 1):
            va = [*grid[si, pi], *nrm[si, pi], *uvs[si, pi], *cols[si, pi]]
            vc = [*grid[si, pi + 1], *nrm[si, pi + 1], *uvs[si, pi + 1], *cols[si, pi + 1]]
            vd = [*grid[si + 1, pi], *nrm[si + 1, pi], *uvs[si + 1, pi], *cols[si + 1, pi]]
            ve = [*grid[si + 1, pi + 1], *nrm[si + 1, pi + 1], *uvs[si + 1, pi + 1], *cols[si + 1, pi + 1]]
            target = upper_rows if (white_upper and pi in (0, n_pr - 2)) else lower_rows
            target.extend([va, vc, ve, va, ve, vd])
    if lower_rows:
        b.add("oak", np.array(lower_rows, dtype=np.float32))
    if upper_rows:
        b.add("stucco_white", np.array(upper_rows, dtype=np.float32))

    # Solid deck planks spanning inside the gunwales + painted sheer gunwale trim + stem/stern posts
    deck_rows = []
    for si in range(n_st - 1):
        l0, r0 = grid[si, 0], grid[si, -1]
        l1, r1 = grid[si + 1, 0], grid[si + 1, -1]
        for pt_a, pt_b in ((l0, l1), (r0, r1)):
            ln = float(np.linalg.norm(pt_b - pt_a)) + 0.06
            ay = math.atan2(float(pt_b[0] - pt_a[0]), float(pt_b[2] - pt_a[2]))
            ax = -math.atan2(float(pt_b[1] - pt_a[1]), max(1e-4, math.hypot(float(pt_b[0] - pt_a[0]), float(pt_b[2] - pt_a[2]))))
            b.add(trim_key, make_box_verts(0.16, 0.24, ln),
                  model_trs((pt_a[0] + pt_b[0]) * 0.5, (pt_a[1] + pt_b[1]) * 0.5 + 0.12, (pt_a[2] + pt_b[2]) * 0.5, ry=ay, rx=ax))
        y_d0 = float(l0[1]) - 0.14
        y_d1 = float(l1[1]) - 0.14
        dl0 = [float(l0[0]) * 0.94, y_d0, float(l0[2]), 0, 1, 0, 0, si * 0.5, 0.9, 0.9, 0.9]
        dr0 = [float(r0[0]) * 0.94, y_d0, float(r0[2]), 0, 1, 0, 1, si * 0.5, 0.9, 0.9, 0.9]
        dl1 = [float(l1[0]) * 0.94, y_d1, float(l1[2]), 0, 1, 0, 0, (si + 1) * 0.5, 0.9, 0.9, 0.9]
        dr1 = [float(r1[0]) * 0.94, y_d1, float(r1[2]), 0, 1, 0, 1, (si + 1) * 0.5, 0.9, 0.9, 0.9]
        deck_rows.extend([dl0, dl1, dr1, dl0, dr1, dr0])
    b.add("oak", np.array(deck_rows, dtype=np.float32))
    b.add("oak", make_box_verts(0.18, 1.45, 0.26), model_trs(0.0, hull_h + sheer_lift + 0.3, length * 0.49, rx=0.22))
    b.add("oak", make_box_verts(0.16, 1.25, 0.22), model_trs(0.0, hull_h + sheer_lift + 0.1, -length * 0.49, rx=-0.18))
    b.add("oak", make_box_verts(0.12, 1.15, 0.55), model_trs(0.0, 0.15, -length * 0.51))


def make_kaiki_fishing_boat_template(
    trim_key: str = "shutter_blue",
    sail_up: bool = True,
    length: float = 9.8,
    beam: float = 3.2,
) -> dict[str, np.ndarray]:
    """Traditional Greek Aegean Kaiki fishing boat (~10m) with painted gunwales, fish crates, mast & lateen rig."""
    b = MaterialBuckets()
    hull_h = 1.05
    _add_lofted_boat_hull(b, length, beam, hull_h, sheer_lift=0.62, keel_depth=-0.55, trim_key=trim_key, white_upper=True)

    # Central cargo hatch, stacked fish crates, amphorae & stern tiller lantern
    b.add("oak", make_box_verts(beam * 0.48, 0.42, length * 0.24), model_trs(0.0, hull_h + 0.05, 0.04 * length))
    b.add("terracotta", make_cylinder_verts(0.24, 0.26, 0.58, segs=8), model_trs(-beam * 0.22, hull_h - 0.05, -0.18 * length))
    b.add("oak", make_box_verts(0.85, 0.42, 0.65), model_trs(beam * 0.18, hull_h + 0.02, 0.22 * length))
    b.add(trim_key, make_box_verts(beam * 0.36, 0.72, 1.15), model_trs(0.0, hull_h + 0.25, -0.28 * length))
    b.add("gold", make_cylinder_verts(0.14, 0.16, 0.32, segs=7), model_trs(0.0, hull_h + 1.05, -0.44 * length))

    # Raked mast, visible hemp stays/shrouds/halyards & lateen yard (with either triangular billowing lateen sail or furled spar + net)
    mast_h = length * 0.72
    b.add("oak", make_cylinder_verts(0.13, 0.07, mast_h, segs=7), model_trs(0.0, hull_h, 0.08 * length, rx=0.06))
    mh_pt = (0.0, hull_h + mast_h * 0.92, 0.08 * length + math.sin(0.06) * mast_h * 0.92)
    _add_straight_rope(b, (0.0, hull_h + 0.60, 0.47 * length), mh_pt, radius=0.044)
    for side in (-1.0, 1.0):
        _add_straight_rope(b, (side * beam * 0.44, hull_h + 0.15, 0.02 * length), mh_pt, radius=0.042)
    yard_len = length * 0.92
    b.add("oak", make_cylinder_verts(0.08, 0.05, yard_len, segs=6),
          model_trs(0.14, hull_h + mast_h * 0.62, 0.06 * length - yard_len * 0.45, rx=1.18))
    _add_straight_rope(b, (0.14, hull_h + mast_h * 0.78, 0.10 * length), mh_pt, radius=0.036)
    if sail_up:
        b.add("sail", make_lateen_sail_verts(yard_len * 0.92, mast_h * 0.72, belly=0.65),
              model_trs(0.12, hull_h + mast_h * 0.84, 0.06 * length))
    else:
        b.add("sail", make_cylinder_verts(0.24, 0.16, yard_len * 0.85, segs=7),
              model_trs(0.18, hull_h + mast_h * 0.60, 0.06 * length - yard_len * 0.42, rx=1.18))
        b.add("cloth_crimson", make_box_verts(0.95, 0.35, 1.45), model_trs(-beam * 0.20, hull_h + 0.12, -0.05 * length))
    return b.build_arrays()


def make_coastal_trawler_template(sail_up: bool = True) -> dict[str, np.ndarray]:
    """Medium two-masted Mediterranean coastal fishing trawler / felucca (14.6m x 4.5m) with aft wheelhouse."""
    b = MaterialBuckets()
    length, beam, hull_h = 14.6, 4.5, 1.45
    _add_lofted_boat_hull(b, length, beam, hull_h, sheer_lift=0.85, keel_depth=-0.85, trim_key="shutter_red", white_upper=True)

    # Aft timber deckhouse cabin
    b.add("stucco_white", make_box_verts(beam * 0.56, 1.55, 2.8), model_trs(0.0, hull_h + 0.62, -0.26 * length))
    b.add("oak", make_box_verts(beam * 0.60, 0.18, 3.0), model_trs(0.0, hull_h + 1.44, -0.26 * length))
    b.add("oak", make_box_verts(beam * 0.36, 0.55, 0.12), model_trs(0.0, hull_h + 0.75, -0.26 * length + 1.38))
    b.add("gold", make_cylinder_verts(0.18, 0.20, 0.40, segs=8), model_trs(0.0, hull_h + 1.72, -0.28 * length))

    # Stacked barrels, fish baskets & outrigger net boom
    for bx, bz in [(-1.05, 1.4), (-1.05, 2.2), (1.05, 1.6)]:
        b.add("oak", make_cylinder_verts(0.32, 0.34, 0.78, segs=8), model_trs(bx, hull_h - 0.1, bz))
    b.add("terracotta", make_cylinder_verts(0.30, 0.32, 0.72, segs=8), model_trs(0.95, hull_h - 0.1, 0.4))

    for mz, mh, yl in [(0.16 * length, 9.8, 10.6), (-0.12 * length, 7.6, 8.2)]:
        b.add("oak", make_cylinder_verts(0.17, 0.09, mh, segs=7), model_trs(0.0, hull_h, mz, rx=0.05))
        mh_pt = (0.0, hull_h + mh * 0.92, mz + math.sin(0.05) * mh * 0.92)
        for side in (-1.0, 1.0):
            _add_straight_rope(b, (side * beam * 0.44, hull_h + 0.25, mz - 0.5), mh_pt, radius=0.044)
        b.add("oak", make_cylinder_verts(0.10, 0.06, yl, segs=6), model_trs(0.15, hull_h + mh * 0.60, mz - yl * 0.44, rx=1.22))
        if sail_up:
            b.add("sail", make_lateen_sail_verts(yl * 0.90, mh * 0.68, belly=0.78), model_trs(0.14, hull_h + mh * 0.84, mz))
        else:
            b.add("sail", make_cylinder_verts(0.28, 0.18, yl * 0.84, segs=7), model_trs(0.20, hull_h + mh * 0.58, mz - yl * 0.42, rx=1.22))
    _add_catenary_rope(b, (0.0, hull_h + 0.72, 0.47 * length), (0.0, hull_h + 9.8 * 0.90, 0.16 * length), sag=0.22, radius=0.048)
    _add_catenary_rope(b, (0.0, hull_h + 9.8 * 0.88, 0.16 * length), (0.0, hull_h + 7.6 * 0.90, -0.12 * length), sag=0.20, radius=0.046)
    return b.build_arrays()


def make_cargo_barge_template() -> dict[str, np.ndarray]:
    """Broad flat-decked oak harbor supply lighter / cargo barge (11.5m x 4.3m) piled with amphorae & crates."""
    b = MaterialBuckets()
    length, beam, hull_h = 11.5, 4.3, 1.15
    _add_lofted_boat_hull(b, length, beam, hull_h, sheer_lift=0.38, keel_depth=-0.55, trim_key="shutter_blue", white_upper=False)
    for cx, cz, cw, ch in [(-0.85, -0.5, 1.25, 0.95), (0.8, 0.2, 1.35, 1.1), (-0.2, 1.8, 1.5, 0.85), (0.7, -2.0, 1.1, 0.85)]:
        b.add("oak", make_box_verts(cw, ch, cw * 0.9), model_trs(cx, hull_h - 0.15 + ch * 0.5, cz, ry=cx * 0.3))
    for ax, az in [(-0.9, 2.2), (1.1, 2.0), (-0.95, -2.2), (0.0, -2.4)]:
        b.add("terracotta", make_cylinder_verts(0.26, 0.30, 0.78, segs=8), model_trs(ax, hull_h - 0.15, az))
    # Aft canvas sunshade & steering pole
    for sx in (-1.25, 1.25):
        b.add("oak", make_cylinder_verts(0.06, 0.06, 1.9, segs=6), model_trs(sx, hull_h - 0.1, -3.9))
    b.add("sail", make_box_verts(2.8, 0.10, 2.2), model_trs(0.0, hull_h + 1.75, -3.5, rx=-0.12))
    b.add("oak", make_cylinder_verts(0.07, 0.05, 4.2, segs=6), model_trs(0.0, hull_h + 0.15, -length * 0.5 - 1.2, rx=1.22))
    return b.build_arrays()


def make_fishing_dory_template(trim_key: str = "shutter_blue") -> dict[str, np.ndarray]:
    """Compact colorful Aegean wooden fishing dory / rowboat (5.4m x 1.95m) with thwarts, oars & net crate."""
    b = MaterialBuckets()
    length, beam, hull_h = 5.4, 1.95, 0.62
    _add_lofted_boat_hull(b, length, beam, hull_h, sheer_lift=0.32, keel_depth=-0.35, trim_key=trim_key, white_upper=True)
    for tz in (-0.95, 0.0, 0.95):
        b.add("oak", make_box_verts(beam * 0.68, 0.08, 0.36), model_trs(0.0, hull_h - 0.05, tz))
    for side in (-1.0, 1.0):
        b.add("oak", make_cylinder_verts(0.04, 0.03, 3.0, segs=6), model_trs(side * 0.55, hull_h + 0.12, -1.2, rx=math.pi * 0.5, rz=side * 0.15))
    b.add("terracotta", make_cylinder_verts(0.18, 0.20, 0.45, segs=7), model_trs(-0.32, hull_h - 0.10, 0.55))
    b.add("oak", make_box_verts(0.62, 0.28, 0.48), model_trs(0.28, hull_h - 0.05, -0.55))
    return b.build_arrays()



def make_tall_townhouse_template(
    stucco_key: str = "stucco_ochre",
    shutter_key: str = "shutter_green",
    awning_key: str = "cloth_crimson",
    roof_key: str = "terracotta",
) -> dict[str, np.ndarray]:
    """3-story narrow merchant townhouse (9.2m x 12.6m x 10.4m) with stone shop arches, striped awning, oak loggia & pitched tile roof."""
    b = MaterialBuckets()
    w, h1, h2, h3, d = 9.2, 3.9, 3.4, 3.1, 10.4

    # -8.5m terrace foundation skirt so hillside houses never float
    b.add("seawall", make_box_verts(w + 0.35, 8.5, d + 0.35, ao_bot=0.52, ao_top=0.88), model_trs(0.0, -4.25, 0.0))

    # Ground floor arched commercial masonry loggia
    b.add("seawall", make_box_verts(w + 0.4, 0.6, d + 0.4, ao_bot=0.65), model_trs(0.0, 0.3, 0.0))
    b.add("seawall", make_arched_wall_verts(w, h1, 0.72, 2, 2.75, h1 * 0.78), model_trs(0.0, 0.6, d * 0.5 - 0.36))
    b.add("seawall", make_box_verts(w - 0.5, h1, d - 1.5, ao_bot=0.70, ao_top=0.92), model_trs(0.0, 0.6 + h1 * 0.5, -0.55))
    _add_arched_doorway(b, -2.1, 0.6, d * 0.5 - 1.22, w=1.75, h=h1 * 0.74, door_mat="oak", frame_mat="marble", step=True)
    _add_arched_doorway(b, 2.1, 0.6, d * 0.5 - 1.22, w=1.75, h=h1 * 0.74, door_mat="oak", frame_mat="marble", step=True)
    # Projecting ground-floor shop awning cleanly supported by diagonal oak pier brackets + wall oil lantern below awning
    b.add(awning_key, make_box_verts(w * 0.88, 0.14, 1.95), model_trs(0.0, 0.6 + h1 * 0.76, d * 0.5 + 0.85, rx=0.30))
    b.add("oak", make_box_verts(w * 0.86, 0.11, 0.12), model_trs(0.0, 3.18, d * 0.5 + 1.56))
    for px_b in (-4.10, 0.0, 4.10):
        b.add("oak", _make_sculpted_tube_verts([
            (px_b, 2.38, d * 0.5 - 0.02, 0.075),
            (px_b, 2.78, d * 0.5 + 0.78, 0.068),
            (px_b, 3.18, d * 0.5 + 1.54, 0.062),
        ], segs=6))
    _add_wall_oil_lantern(b, 0.0, 2.38, d * 0.5 + 0.02)

    y2 = 0.6 + h1
    b.add("marble", make_box_verts(w + 0.48, 0.34, d + 0.48), model_trs(0.0, y2 + 0.17, 0.0))
    y2_core = y2 + 0.34
    for cx_b in (-w * 0.36, 0.0, w * 0.36):
        b.add("oak", make_box_verts(0.24, 0.62, 0.46), model_trs(cx_b, y2 - 0.18, d * 0.5 + 0.14, rx=0.45))

    # 2nd floor + 3rd floor stucco volumes + projecting oak loggia balcony on 2nd floor
    b.add(stucco_key, make_box_verts(w - 0.3, h2, d - 0.3, ao_bot=0.84), model_trs(0.0, y2_core + h2 * 0.5, 0.0))
    y3 = y2_core + h2
    b.add("marble_dark", make_box_verts(w + 0.3, 0.28, d + 0.3), model_trs(0.0, y3 + 0.14, 0.0))
    y3_core = y3 + 0.28
    b.add(stucco_key, make_box_verts(w - 0.45, h3, d - 0.45, ao_bot=0.86), model_trs(0.0, y3_core + h3 * 0.5, 0.0))

    # Recessed shuttered windows on 2nd & 3rd floors (front + both sides) + ground side grilles
    for fy, wh in [(y2_core + h2 * 0.52, 1.85), (y3_core + h3 * 0.50, 1.55)]:
        for wx in (-w * 0.24, w * 0.24):
            _add_detailed_window(b, wx, fy, d * 0.5 - 0.14, w=1.22, h=wh, shutter_mat=shutter_key)
    for sx in (-1.0, 1.0):
        _add_detailed_window(b, sx * (w * 0.5 - 0.26), 0.6 + h1 * 0.52, -0.6, rot_y=sx * math.pi * 0.5, w=0.95, h=1.25, shutter_mat=shutter_key, ground_grille=True)
        _add_detailed_window(b, sx * (w * 0.5 - 0.15), y2_core + h2 * 0.52, -0.2, rot_y=sx * math.pi * 0.5, w=1.10, h=1.65, shutter_mat=shutter_key)
        _add_detailed_window(b, sx * (w * 0.5 - 0.22), y3_core + h3 * 0.50, -0.2, rot_y=sx * math.pi * 0.5, w=1.02, h=1.42, shutter_mat=shutter_key)

    # Projecting 2nd-floor cantilevered oak veranda
    b.add("oak", make_box_verts(w * 0.68, 0.18, 1.35), model_trs(0.0, y2_core + 0.08, d * 0.5 + 0.55))
    b.add("oak", make_box_verts(w * 0.68, 0.12, 0.12), model_trs(0.0, y2_core + 0.95, d * 0.5 + 1.15))
    bx = -w * 0.30
    while bx <= w * 0.31:
        b.add("oak", make_box_verts(0.10, 0.86, 0.10), model_trs(bx, y2_core + 0.52, d * 0.5 + 1.15))
        bx += 0.45

    # Pitched barrel-tile roof & twin open hollow chimneys
    roof_y = y3_core + h3
    ridge_h = 2.6
    gable = make_triangular_prism_verts(w - 0.3, ridge_h, d - 0.2)
    b.add(stucco_key, gable, model_trs(0.0, roof_y, 0.0))
    slope_len = math.hypot(w * 0.5 + 0.65, ridge_h + 0.16)
    slope_ang = math.atan2(ridge_h + 0.16, w * 0.5 + 0.65)
    for sd in (-1, 1):
        b.add(roof_key, make_box_verts(slope_len, 0.24, d + 1.3),
              model_trs(sd * (w * 0.25 + 0.3), roof_y + ridge_h * 0.5, 0.0, rz=-sd * slope_ang))
    b.add(roof_key, make_cylinder_verts(0.22, 0.22, d + 1.4, segs=8), model_trs(0.0, roof_y + ridge_h + 0.18, -(d + 1.4) * 0.5, rx=math.pi * 0.5))
    for cx in (-w * 0.24, w * 0.24):
        _add_open_mediterranean_chimney(b, cx, roof_y + ridge_h * 0.42, -d * 0.22, shaft_h=2.05, w=0.80, shaft_mat="seawall", cap_mat=roof_key)
    return b.build_arrays()


def make_courtyard_villa_template(stucco_key: str = "stucco_ochre", roof_key: str = "terracotta") -> dict[str, np.ndarray]:
    """Classical Greek peristyle atrium estate (17.0m x 8.4m x 15.0m) with doors, shuttered windows, open chimney & fountain."""
    b = MaterialBuckets()
    w, d = 17.0, 15.0

    # Deep -8.5m retaining foundation skirt
    b.add("seawall", make_box_verts(w + 0.4, 8.5, d + 0.4, ao_bot=0.52, ao_top=0.88), model_trs(0.0, -4.25, 0.0))
    # Marble podium floor + central impluvium court
    b.add("paving", make_box_verts(w + 0.5, 0.85, d + 0.5), model_trs(0.0, 0.425, 0.0))
    b.add("marble", make_box_verts(4.2, 0.55, 4.2), model_trs(0.0, 0.95, 1.2))
    b.add("marble_dark", make_cylinder_verts(0.65, 0.95, 1.4, segs=12), model_trs(0.0, 1.15, 1.2))

    # Rear main house wing (north -Z) + West & East side wings framing open south atrium!
    b.add("seawall", make_box_verts(w - 0.6, 3.2, 5.8), model_trs(0.0, 2.45, -4.4))
    b.add(stucco_key, make_box_verts(w - 0.9, 2.9, 5.4), model_trs(0.0, 5.5, -4.4))
    b.add(roof_key, make_triangular_prism_verts(5.8, 2.1, w + 0.4), model_trs(0.0, 6.95, -4.4, ry=math.pi * 0.5))
    _add_arched_doorway(b, 0.0, 0.85, -1.52, w=1.85, h=2.75, door_mat="oak", frame_mat="marble", step=True)
    for wx in (-5.2, -2.6, 2.6, 5.2):
        _add_detailed_window(b, wx, 5.55, -1.72, w=1.18, h=1.62, shutter_mat="shutter_green")
    _add_open_mediterranean_chimney(b, -4.5, 7.6, -4.4, shaft_h=1.9, w=0.92, shaft_mat="seawall", cap_mat=roof_key)

    for sx in (-1.0, 1.0):
        wx = sx * 5.8
        b.add("seawall", make_box_verts(4.8, 3.0, 8.8), model_trs(wx, 2.35, 2.8))
        b.add(stucco_key, make_box_verts(4.5, 2.6, 8.5), model_trs(wx, 5.15, 2.8))
        b.add(roof_key, make_triangular_prism_verts(5.3, 1.75, 9.4), model_trs(wx, 6.45, 2.8))
        _add_arched_doorway(b, wx - sx * 2.42, 0.85, 2.8, rot_y=-sx * math.pi * 0.5, w=1.40, h=2.45, door_mat="oak", frame_mat="marble", step=False)
        for wz in (0.4, 2.8, 5.2):
            _add_detailed_window(b, wx + sx * 2.26, 5.15, wz, rot_y=sx * math.pi * 0.5, w=1.10, h=1.48, shutter_mat="shutter_green")
            _add_detailed_window(b, wx + sx * 2.42, 2.35, wz, rot_y=sx * math.pi * 0.5, w=0.95, h=1.20, shutter_mat="shutter_green", ground_grille=True)

    # Front courtyard low stone parapet & grand arched portal + twin unobstructed colonnade rows with marble architraves
    b.add("seawall", make_arched_wall_verts(7.2, 3.4, 0.75, 3, 1.75, 2.6), model_trs(0.0, 0.85, 6.9))
    _add_arched_doorway(b, 0.0, 0.85, 7.22, w=1.75, h=2.65, door_mat="oak", frame_mat="marble", step=True)
    col_geo = make_fluted_doric_column(0.28, 0.22, 3.6, flutes=12)
    for cx, cz in [(-3.0, -1.0), (3.0, -1.0), (-3.0, 2.4), (3.0, 2.4), (-3.0, 5.4), (3.0, 5.4)]:
        b.add("marble_fluted", col_geo, model_trs(cx, 0.85, cz))
    for sx in (-1.0, 1.0):
        b.add("marble", make_box_verts(0.66, 0.42, 7.1), model_trs(sx * 3.0, 4.66, 2.2))
        b.add("marble", make_box_verts(0.60, 0.40, 1.2), model_trs(sx * 3.0, 4.66, -1.35))
    return b.build_arrays()


def make_cycladic_stepped_house_template(accent_key: str = "shutter_blue") -> dict[str, np.ndarray]:
    """Asymmetrical multi-terrace Aegean/Plaka residence (13.0m x 9.6m x 11.2m) with arched door, shuttered windows, open chimney & pergola."""
    b = MaterialBuckets()
    # Deep -8.5m retaining terrace base
    b.add("seawall", make_box_verts(13.2, 8.5, 11.4, ao_bot=0.52, ao_top=0.88), model_trs(0.0, -4.25, 0.0))
    b.add("seawall", make_box_verts(13.4, 0.85, 11.6), model_trs(0.0, 0.425, 0.0))

    # 3 interlocking whitewashed cubic volumes creating iconic Aegean stepped silhouette
    b.add("stucco_white", make_box_verts(7.6, 4.4, 7.8), model_trs(-2.1, 3.05, -0.6))
    b.add("stucco_white", make_box_verts(5.8, 3.6, 5.6), model_trs(3.1, 2.65, 0.8))
    b.add("stucco_white", make_box_verts(5.2, 3.4, 5.0), model_trs(-1.8, 6.95, -1.5))

    # Rooftop masonry parapet trims
    b.add("marble", make_box_verts(7.9, 0.38, 8.1), model_trs(-2.1, 5.25, -0.6))
    b.add("marble", make_box_verts(6.1, 0.35, 5.9), model_trs(3.1, 4.45, 0.8))
    b.add("marble", make_box_verts(5.5, 0.35, 5.3), model_trs(-1.8, 8.65, -1.5))

    # Painted arched portal, recessed shuttered windows & exterior stone staircase climbing to terrace
    _add_arched_doorway(b, -2.1, 0.85, 3.32, w=1.50, h=2.50, door_mat=accent_key, frame_mat="marble", step=True)
    for wx, wy, wz, ry_w in [
        (3.1, 2.8, 3.60, 0.0), (-1.8, 7.0, 1.00, 0.0), (-4.0, 3.1, 3.30, 0.0),
        (-5.90, 3.1, -0.6, -math.pi * 0.5), (6.00, 2.8, 0.8, math.pi * 0.5),
    ]:
        _add_detailed_window(b, wx, wy, wz, rot_y=ry_w, w=1.15, h=1.48, shutter_mat=accent_key)
    _add_open_mediterranean_chimney(b, -3.2, 8.70, -2.6, shaft_h=1.75, w=0.84, shaft_mat="stucco_white", cap_mat="terracotta")

    # Exterior stone staircase cleanly outside East wall (x=6.95) with deep masonry piers & upper terrace landing
    for s in range(7):
        sy_top = 1.25 + s * 0.54
        sz_st = 3.10 - s * 0.64
        b.add("seawall", make_box_verts(1.75, sy_top + 8.3, 0.72, ao_bot=0.55), model_trs(6.95, (sy_top - 8.5) * 0.5, sz_st))
        b.add("marble", make_box_verts(1.85, 0.20, 0.78), model_trs(6.95, sy_top - 0.10, sz_st))
    b.add("marble", make_box_verts(2.1, 0.26, 1.6), model_trs(6.85, 4.48, -1.2))

    # Wooden pergola beams shading terrace deck
    for px in (1.1, 5.1):
        b.add("oak", make_cylinder_verts(0.11, 0.10, 2.8, segs=6), model_trs(px, 4.6, 2.8))
        b.add("oak", make_cylinder_verts(0.11, 0.10, 2.8, segs=6), model_trs(px, 4.6, -1.2))
    b.add("oak", make_box_verts(4.6, 0.16, 0.22), model_trs(3.1, 7.4, 2.8))
    for rz in (-1.0, -0.1, 0.8, 1.7, 2.6):
        b.add("oak", make_box_verts(4.5, 0.12, 0.16), model_trs(3.1, 7.52, rz))
    return b.build_arrays()


def make_harbor_warehouse_template(roof_key: str = "roof_slate") -> dict[str, np.ndarray]:
    """16th-century Venetian Vaulted Shipyard Arsenal (15m x 9.8m x 24m) with arched cargo gates, vaulted bays & loft windows."""
    b = MaterialBuckets()
    w, d = 15.0, 24.0
    b.add("seawall", make_box_verts(w + 0.5, 6.0, d + 0.5, ao_bot=0.55), model_trs(0.0, -3.0, 0.0))
    # Main stone shell + 4 side vaulted arch arcades
    b.add("seawall", make_box_verts(w - 1.2, 6.4, d - 1.0), model_trs(0.0, 3.2, 0.0))
    for sx in (-1.0, 1.0):
        b.add("seawall", make_arched_wall_verts(d, 6.4, 0.85, 4, 4.2, 4.8), model_trs(sx * (w * 0.5 - 0.42), 0.0, 0.0, ry=math.pi * 0.5))
        for bz in (-10.0, -3.3, 3.3, 10.0):
            b.add("seawall", make_box_verts(1.2, 6.2, 1.1), model_trs(sx * (w * 0.5 + 0.35), 3.1, bz))
        # Arched timber bay doors in center bays & iron-grilled ventilation windows in outer bays
        for bz in (-2.9, 2.9):
            _add_arched_doorway(b, sx * (w * 0.5 - 0.60), 0.0, bz, rot_y=sx * math.pi * 0.5, w=2.1, h=3.2, door_mat="oak", frame_mat="marble", step=False)
        for bz in (-8.6, 8.6):
            _add_detailed_window(b, sx * (w * 0.5 - 0.60), 3.1, bz, rot_y=sx * math.pi * 0.5, w=1.55, h=2.15, shutter_mat="oak", frame_mat="marble", ground_grille=True)

    # Wide front & rear arched cargo double doors + upper timber cargo loft shutter doors & hoist crane
    _add_arched_doorway(b, 0.0, 0.0, d * 0.5 - 0.48, w=3.1, h=4.2, door_mat="oak", frame_mat="marble", step=False)
    _add_arched_doorway(b, 0.0, 0.0, -d * 0.5 + 0.48, rot_y=math.pi, w=2.8, h=3.8, door_mat="oak", frame_mat="marble", step=False)
    b.add("oak", make_box_verts(w - 0.6, 2.4, d - 0.6), model_trs(0.0, 7.6, 0.0))
    for gz in (-d * 0.5 + 0.28, d * 0.5 - 0.28):
        _add_detailed_window(b, 0.0, 7.55, gz, rot_y=(math.pi if gz < 0 else 0.0), w=1.85, h=1.65, shutter_mat="oak", frame_mat="oak")
    for sx in (-1.0, 1.0):
        for bz in (-6.0, 0.0, 6.0):
            _add_detailed_window(b, sx * (w * 0.5 - 0.30), 7.55, bz, rot_y=sx * math.pi * 0.5, w=1.25, h=1.35, shutter_mat="oak", frame_mat="oak", ground_grille=True)
    b.add("oak", make_box_verts(0.32, 0.36, 4.4), model_trs(0.0, 9.6, d * 0.5 + 1.3))
    b.add("oak", make_box_verts(0.24, 0.24, 1.65), model_trs(0.0, 8.95, d * 0.5 + 0.50, rx=-0.62))
    b.add("iron", make_cylinder_verts(0.22, 0.22, 0.12, segs=10), model_trs(-0.06, 9.28, d * 0.5 + 3.05, rz=-math.pi * 0.5))
    # Visible hemp loft hoist rope, pulley hook & suspended merchant cargo crate
    _add_straight_rope(b, (0.0, 9.28, d * 0.5 + 3.05), (0.0, 5.75, d * 0.5 + 3.05), radius=0.052)
    _add_straight_rope(b, (0.0, 9.28, d * 0.5 + 3.05), (0.0, 7.65, d * 0.5 - 0.28), radius=0.042)
    b.add("iron", make_cylinder_verts(0.08, 0.06, 0.28, segs=8), model_trs(0.0, 5.48, d * 0.5 + 3.05))
    for cx_c in (-0.52, 0.52):
        for cz_c in (-0.52, 0.52):
            _add_straight_rope(b, (0.0, 5.55, d * 0.5 + 3.05), (cx_c, 4.92, d * 0.5 + 3.05 + cz_c), radius=0.036)
    b.add("oak", make_box_verts(1.12, 0.96, 1.12), model_trs(0.0, 4.44, d * 0.5 + 3.05))
    b.add(roof_key, make_triangular_prism_verts(w + 1.4, 3.2, d + 1.6), model_trs(0.0, 8.8, 0.0))
    return b.build_arrays()


def make_byzantine_church_template() -> dict[str, np.ndarray]:
    """Mediterranean Domed Basilica & 24m Campanile Bell Tower (18m x 24m x 24m) with portals, clerestory & dome-drum windows."""
    b = MaterialBuckets()
    # -9.0m stone terrace skirt
    b.add("seawall", make_box_verts(18.6, 9.0, 24.6, ao_bot=0.52, ao_top=0.88), model_trs(0.0, -4.5, 0.0))
    b.add("seawall", make_box_verts(18.8, 1.1, 24.8), model_trs(0.0, 0.55, 0.0))

    # Cruciform stone & ochre nave + rear semicircular sanctuary apse
    b.add("stucco_ochre", make_box_verts(10.8, 8.6, 20.0), model_trs(-1.5, 5.4, 0.0))
    b.add("stucco_ochre", make_box_verts(16.6, 7.8, 9.2), model_trs(-1.5, 5.0, -1.0))
    b.add("seawall", make_cylinder_verts(4.2, 4.1, 7.6, segs=14), model_trs(-1.5, 1.1, -10.2))
    b.add("terracotta", make_cylinder_verts(4.4, 0.2, 2.6, segs=14), model_trs(-1.5, 8.7, -10.2))

    # Nave pitched roofs
    b.add("terracotta", make_triangular_prism_verts(11.4, 2.8, 20.6), model_trs(-1.5, 9.7, 0.0))
    b.add("terracotta", make_triangular_prism_verts(9.8, 2.5, 17.2), model_trs(-1.5, 8.9, -1.0, ry=math.pi * 0.5))

    # Central octagonal stone drum + 8 arched dome-drum windows + copper dome
    b.add("marble", make_cylinder_verts(4.6, 4.4, 4.2, segs=8), model_trs(-1.5, 11.0, -1.0))
    for k in range(8):
        ang = (k / 8.0) * math.pi * 2.0 + math.pi / 8.0
        _add_detailed_window(b, -1.5 + math.cos(ang) * 4.16, 13.0, -1.0 + math.sin(ang) * 4.16,
                             rot_y=-ang + math.pi * 0.5, w=0.82, h=1.75, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    dome_pts = [(4.4, 0.0), (4.25, 1.4), (3.55, 2.8), (2.25, 4.0), (0.85, 4.65), (0.05, 4.85)]
    b.add("dome_copper", make_lathe_verts(dome_pts, segs=16), model_trs(-1.5, 15.2, -1.0))
    b.add("gold", make_cylinder_verts(0.18, 0.04, 2.0, segs=8), model_trs(-1.5, 20.0, -1.0))

    # Arched front narthex entry portal + recessed main basilica wooden doors + nave & transept grilled windows
    b.add("seawall", make_arched_wall_verts(9.6, 5.2, 1.2, 3, 2.1, 3.8), model_trs(-1.5, 1.1, 10.4))
    _add_arched_doorway(b, -1.5, 1.1, 10.02, w=2.2, h=3.4, door_mat="oak", frame_mat="marble", step=True)
    for nx_w in (-4.4, 1.4):
        _add_detailed_window(b, nx_w, 3.6, 10.02, w=0.92, h=1.85, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    for sx in (-1.0, 1.0):
        bx_wall = -1.5 + sx * 5.42
        for bz in (-7.2, 5.2):
            _add_detailed_window(b, bx_wall, 6.2, bz, rot_y=sx * math.pi * 0.5, w=0.95, h=1.90, shutter_mat="oak", frame_mat="marble", ground_grille=True)
        tx_end = -1.5 + sx * 8.32
        for tz_w in (-3.2, 1.2):
            _add_detailed_window(b, tx_end, 5.4, tz_w, rot_y=sx * math.pi * 0.5, w=0.95, h=1.95, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    # Rear sanctuary apse windows
    for ap_ang in (-0.55, 0.0, 0.55):
        _add_detailed_window(b, -1.5 + math.sin(ap_ang) * 4.12, 5.4, -10.2 - math.cos(ap_ang) * 4.12,
                             rot_y=math.pi - ap_ang, w=0.80, h=1.70, shutter_mat="oak", frame_mat="marble", ground_grille=True)

    # 24m Southeast Campanile Bell Tower with door, slit windows & open arched belfry
    tx, tz = 6.2, 7.8
    b.add("seawall", make_box_verts(4.4, 16.5, 4.4), model_trs(tx, 9.35, tz))
    _add_arched_doorway(b, tx, 1.1, tz + 2.22, w=1.45, h=2.45, door_mat="oak", frame_mat="marble", step=True)
    for wy_t in (6.5, 10.5, 14.5):
        _add_detailed_window(b, tx, wy_t, tz + 2.22, w=0.68, h=1.45, shutter_mat="oak", frame_mat="marble", ground_grille=True)
        _add_detailed_window(b, tx + 2.22, wy_t, tz, rot_y=math.pi * 0.5, w=0.68, h=1.45, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    b.add("marble", make_box_verts(4.8, 0.45, 4.8), model_trs(tx, 17.6, tz))
    for sx in (-1.45, 1.45):
        for sz in (-1.45, 1.45):
            b.add("marble", make_box_verts(0.85, 3.6, 0.85), model_trs(tx + sx, 19.6, tz + sz))
    b.add("bronze", make_cylinder_verts(0.55, 0.25, 1.1, segs=10), model_trs(tx, 19.3, tz))
    b.add("terracotta", make_cylinder_verts(3.1, 0.12, 3.4, segs=4), model_trs(tx, 21.4, tz, ry=math.pi * 0.25))
    b.add("gold", make_cylinder_verts(0.14, 0.04, 1.5, segs=6), model_trs(tx, 24.7, tz))
    return b.build_arrays()


def make_civic_hall_template() -> dict[str, np.ndarray]:
    """Classical columned Bouleuterion / Merchant Guildhall (18.5m x 11.8m x 15m) with double portal, colonnade windows & pediment."""
    b = MaterialBuckets()
    w, d = 18.5, 15.0
    b.add("seawall", make_box_verts(w + 0.5, 8.5, d + 0.5, ao_bot=0.52), model_trs(0.0, -4.25, 0.0))
    b.add("marble", make_box_verts(w + 0.6, 1.2, d + 0.6), model_trs(0.0, 0.6, 0.0))
    b.add("marble_dark", make_box_verts(w - 2.4, 7.4, d - 4.0), model_trs(0.0, 4.9, -1.6))
    # Grand classical double oak/bronze entrance portal behind front Doric portico + front/side/rear windows
    _add_arched_doorway(b, 0.0, 1.2, 3.92, w=2.35, h=3.85, door_mat="oak", frame_mat="marble", step=True)
    for fx_w in (-4.6, 4.6):
        _add_detailed_window(b, fx_w, 5.1, 3.92, w=1.25, h=2.05, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    for sx in (-1.0, 1.0):
        for wz in (-5.0, -1.6, 1.8):
            _add_detailed_window(b, sx * (w * 0.5 - 1.18), 5.1, wz, rot_y=sx * math.pi * 0.5, w=1.25, h=2.05, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    for rx_w in (-4.0, 4.0):
        _add_detailed_window(b, rx_w, 5.1, -7.12, rot_y=math.pi, w=1.25, h=2.05, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    col_geo = make_fluted_doric_column(0.48, 0.38, 7.2, flutes=14)
    for cx in (-7.2, -4.3, -1.4, 1.4, 4.3, 7.2):
        b.add("marble_fluted", col_geo, model_trs(cx, 1.2, 6.2))
    b.add("marble", make_box_verts(w - 0.4, 1.25, d - 0.6), model_trs(0.0, 9.0, 0.0))
    b.add("terracotta", make_triangular_prism_verts(w, 2.8, d), model_trs(0.0, 9.62, 0.0))
    return b.build_arrays()


def make_watchtower_template() -> dict[str, np.ndarray]:
    """Fortified city bastion & stone watchtower (8.2m x 19.0m x 8.2m) with fortified gate, rampart doors, slit windows & exterior garrison stairs."""
    b = MaterialBuckets()
    b.add("seawall", make_box_verts(8.4, 8.5, 8.4, ao_bot=0.50), model_trs(0.0, -4.25, 0.0))
    b.add("seawall", make_cylinder_verts(4.6, 3.9, 13.8, segs=8), model_trs(0.0, 0.0, 0.0, ry=math.pi / 8.0))
    # Ground-floor fortified city gate (+Z) + 4 rampart-level patrol doorways (y = 9.0m) + mid/upper iron-grilled arrow-slit windows
    _add_arched_doorway(b, 0.0, 0.0, 4.20, w=1.75, h=2.75, door_mat="oak", frame_mat="marble", step=True)
    _add_arched_doorway(b, 0.0, 9.0, 3.80, w=1.45, h=2.30, door_mat="oak", frame_mat="marble", step=False)
    _add_arched_doorway(b, 0.0, 9.0, -3.80, rot_y=math.pi, w=1.45, h=2.30, door_mat="oak", frame_mat="marble", step=False)
    for sx in (-1.0, 1.0):
        _add_arched_doorway(b, sx * 3.80, 9.0, 0.0, rot_y=sx * math.pi * 0.5, w=1.45, h=2.30, door_mat="oak", frame_mat="marble", step=False)
    for wy, r_off in [(5.4, 3.98), (11.8, 3.68)]:
        for d_ang in (0.0, math.pi * 0.5, math.pi, -math.pi * 0.5):
            _add_detailed_window(b, math.sin(d_ang) * r_off, wy, math.cos(d_ang) * r_off, rot_y=d_ang,
                                 w=0.72, h=1.35, shutter_mat="oak", frame_mat="marble", ground_grille=True)

    # Exterior stone garrison staircase climbing city-side (+Z) up to rampart walk landing at y = 9.0m!
    n_steps = 12
    x_start, x_end = -6.2, -0.35
    z_st = 4.95
    dx_step = (x_end - x_start) / n_steps
    dy_step = 9.0 / n_steps
    for s_i in range(n_steps):
        sh = (s_i + 1) * dy_step
        sx_c = x_start + (s_i + 0.5) * dx_step
        # Sink masonry pier -3.5m below y=0 so outer stairs never overhang sloped Long Wall terrain
        b.add("seawall", make_box_verts(abs(dx_step) + 0.06, sh + 3.5, 1.85, ao_bot=0.58), model_trs(sx_c, (sh - 3.5) * 0.5, z_st))
        b.add("marble", make_box_verts(abs(dx_step) + 0.10, 0.18, 1.95), model_trs(sx_c, sh - 0.06, z_st))
        b.add("marble_dark", make_box_verts(abs(dx_step) + 0.06, 0.85, 0.22), model_trs(sx_c, sh + 0.42, z_st + 0.86))
    # Stone rampart landing deck connecting staircase directly into +Z doorway at y=9.0m & Long Wall parapet!
    b.add("seawall", make_box_verts(2.6, 9.0, 2.2, ao_bot=0.55), model_trs(0.85, 4.5, z_st - 0.15))
    b.add("marble", make_box_verts(2.8, 0.24, 2.4), model_trs(0.85, 8.95, z_st - 0.15))

    b.add("marble", make_box_verts(7.6, 0.6, 7.6), model_trs(0.0, 14.1, 0.0))
    # Open, walkable stone crenellated fighting platform + stair-head stairwell turret with oak doorway!
    b.add("paving", make_box_verts(6.8, 0.24, 6.8), model_trs(0.0, 14.42, 0.0))
    b.add("seawall", make_box_verts(7.4, 1.35, 7.4), model_trs(0.0, 15.05, 0.0))
    for d_ang in (0.0, math.pi * 0.5, math.pi, -math.pi * 0.5):
        _add_detailed_window(b, math.sin(d_ang) * 3.72, 15.10, math.cos(d_ang) * 3.72, rot_y=d_ang,
                             w=0.95, h=0.88, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    # Waist-high stone parapet wall + spaced crenellated merlons leaving walkable embrasures (y = 15.72 floor)
    b.add("paving", make_box_verts(6.7, 0.16, 6.7), model_trs(0.0, 15.74, 0.0))
    for s_side in (-1.0, 1.0):
        b.add("seawall", make_box_verts(7.5, 0.78, 0.62), model_trs(0.0, 16.12, s_side * 3.44))
        b.add("seawall", make_box_verts(0.62, 0.78, 6.3), model_trs(s_side * 3.44, 16.12, 0.0))
    for mx_c in (-3.35, -1.15, 1.15, 3.35):
        for mz_c in (-3.44, 3.44):
            b.add("seawall", make_box_verts(1.22, 0.92, 0.68), model_trs(mx_c, 16.95, mz_c))
            b.add("marble_dark", make_box_verts(1.30, 0.14, 0.76), model_trs(mx_c, 17.46, mz_c))
    for mz_c in (-1.15, 1.15):
        for mx_c in (-3.44, 3.44):
            b.add("seawall", make_box_verts(0.68, 0.92, 1.22), model_trs(mx_c, 16.95, mz_c))
            b.add("marble_dark", make_box_verts(0.76, 0.14, 1.30), model_trs(mx_c, 17.46, mz_c))
    # Compact interior stairwell access penthouse in NW deck corner opening cleanly (+Z) onto the fighting platform
    b.add("seawall", make_box_verts(2.05, 2.15, 2.05), model_trs(-2.05, 16.82, -2.05))
    b.add("terracotta", make_triangular_prism_verts(2.28, 0.55, 2.28), model_trs(-2.05, 17.90, -2.05))
    _add_arched_doorway(b, -2.05, 15.80, -1.00, rot_y=0.0, w=0.98, h=1.78, door_mat="oak", frame_mat="marble", step=True)
    # Rooftop Classical Cast-Bronze Tripod Signal Brazier (live volumetric flame added in city_athens.py), chest & flagpole
    bz_tpl = make_classical_tripod_brazier_template()
    m_bz = model_trs(1.85, 15.82, 1.85, ry=0.4, sx=0.62, sy=0.62, sz=0.62)
    for mk_bz, arr_bz in bz_tpl.items():
        b.add(mk_bz, arr_bz, m_bz)
    b.add("oak", make_box_verts(1.15, 0.62, 0.68), model_trs(1.65, 16.12, -2.15))
    b.add("oak", make_cylinder_verts(0.065, 0.048, 3.8, segs=6), model_trs(3.35, 17.45, 3.44))
    b.add("cloth_crimson", make_box_verts(0.06, 0.85, 1.85), model_trs(3.35, 20.6, 2.52))
    return b.build_arrays()


def make_sculpted_rock_verts(
    rx: float,
    ry: float,
    rz: float,
    subdiv: int = 1,
    seed: float = 1.0,
    uv_scale: float = 0.14,
) -> np.ndarray:
    """True 3D geodesic displaced limestone rock outcrop (strata cleavage, angular ridges & flat buried base)."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw_v = [
        (-1,  phi, 0), ( 1,  phi, 0), (-1, -phi, 0), ( 1, -phi, 0),
        ( 0, -1,  phi), ( 0,  1,  phi), ( 0, -1, -phi), ( 0,  1, -phi),
        ( phi, 0, -1), ( phi, 0,  1), (-phi, 0, -1), (-phi, 0,  1),
    ]
    verts = [np.array(v, dtype=np.float32) / math.hypot(*v) for v in raw_v]
    # Standard outward CCW icosahedron faces
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    for _ in range(subdiv):
        mid_cache = {}
        new_faces = []
        def _mid(a, b):
            key = (min(a, b), max(a, b))
            if key in mid_cache:
                return mid_cache[key]
            m = (verts[a] + verts[b]) * 0.5
            m /= max(1e-6, float(np.linalg.norm(m)))
            idx = len(verts)
            verts.append(m)
            mid_cache[key] = idx
            return idx
        for i0, i1, i2 in faces:
            a = _mid(i0, i1)
            b = _mid(i1, i2)
            c = _mid(i2, i0)
            new_faces.extend([(i0, a, c), (i1, b, a), (i2, c, b), (a, b, c)])
        faces = new_faces

    disp_v = []
    for p in verts:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        strata = 1.0 + 0.24 * math.sin(x * 3.1 + z * 2.4 + seed) + 0.14 * math.cos(y * 4.6 - x * 2.9 + seed * 1.4) + 0.09 * math.sin(z * 6.0 + y * 3.5)
        vx = x * rx * strata
        vy = y * ry * (0.65 + 0.35 * strata)
        vz = z * rz * strata
        if vy < -ry * 0.55:
            vy = -ry * 0.55 + (vy + ry * 0.55) * 0.25
        disp_v.append(np.array([vx, vy, vz], dtype=np.float32))

    rows = []
    for i0, i1, i2 in faces:
        p0, p1, p2 = disp_v[i0], disp_v[i1], disp_v[i2]
        fn = np.cross(p1 - p0, p2 - p0)
        fl = float(np.linalg.norm(fn)) + 1e-6
        fn /= fl
        for p in (p0, p1, p2):
            ao = max(0.42, min(0.95, 0.58 + (float(p[1]) / max(0.5, ry)) * 0.34))
            rows.append([float(p[0]), float(p[1]), float(p[2]), float(fn[0]), float(fn[1]), float(fn[2]),
                         (float(p[0]) + float(p[2])) * uv_scale, float(p[1]) * uv_scale, ao, ao, ao])
    return np.array(rows, dtype=np.float32)


def make_karst_crag_template() -> dict[str, np.ndarray]:
    """Natural cluster of 3 deeply rooted sculpted limestone outcrops (zero flat cylinders)."""
    b = MaterialBuckets()
    b.add("cliff", make_sculpted_rock_verts(4.8, 4.2, 3.6, subdiv=1, seed=1.3),
          model_trs(0.0, 0.6, 0.0, ry=0.2), tint=(0.64, 0.58, 0.49))
    b.add("cliff", make_sculpted_rock_verts(3.4, 5.2, 3.0, subdiv=1, seed=3.1),
          model_trs(2.6, 1.0, -1.2, rx=0.14, ry=1.1, rz=-0.12), tint=(0.56, 0.51, 0.43))
    b.add("cliff", make_sculpted_rock_verts(3.2, 3.4, 2.8, subdiv=1, seed=5.4),
          model_trs(-2.5, 0.2, 1.3, rx=-0.10, ry=2.2, rz=0.14), tint=(0.60, 0.54, 0.46))
    return b.build_arrays()


def _make_draped_peplos_verts(
    height: float,
    r_bot: float,
    r_waist: float,
    r_bust: float,
    pleats: int = 16,
    segs: int = 32,
    h_segs: int = 14,
) -> np.ndarray:
    """Sculpted classical Greek pleated peplos/chiton skirt + overfold + subtle contrapposto knee stance."""
    ring_verts = []
    for iy in range(h_segs + 1):
        v = iy / h_segs
        y = v * height
        # Silhouette profile: flared ankle -> fitted thigh -> belted waist (v=0.72) -> apoptygma overhang -> bust
        if v < 0.55:
            t = v / 0.55
            r_base = r_bot * (1.0 - t) + (r_waist * 1.24) * t
        elif v < 0.72:
            t = (v - 0.55) / 0.17
            r_base = (r_waist * 1.24) * (1.0 - t) + (r_waist * 0.94) * t
        else:
            t = (v - 0.72) / 0.28
            r_base = (r_waist * 0.94) * (1.0 - t) + r_bust * t

        overfold = 0.08 * math.sin(((v - 0.52) / 0.28) * math.pi) if 0.52 <= v <= 0.80 else 0.0
        ao = 0.76 + 0.24 * min(1.0, v / 0.22)
        ring = []
        for ix in range(segs + 1):
            ang = (ix / segs) * math.pi * 2.0
            # Contrapposto slight left-knee forward stance & hip shift
            knee_bulge = 0.14 * r_base * max(0.0, math.sin(ang - 0.28)) * math.exp(-(((v - 0.34) / 0.18) ** 2))
            hip_shift_x = -0.06 * r_waist * math.sin(v * math.pi)
            fold = 0.055 * r_base * math.cos(ang * pleats) * (1.0 - 0.55 * max(0.0, v - 0.72) / 0.28)
            r = r_base + overfold + fold + knee_bulge
            px = math.cos(ang) * r * 0.92 + hip_shift_x
            pz = math.sin(ang) * r * 0.76
            nx = math.cos(ang) + 0.35 * pleats * 0.055 * math.sin(ang * pleats) * math.sin(ang)
            nz = math.sin(ang) - 0.35 * pleats * 0.055 * math.sin(ang * pleats) * math.cos(ang)
            nl = math.hypot(nx, nz) + 1e-6
            ring.append([px, y, pz, nx / nl, 0.05, nz / nl, ix / segs * 2.0, v * 2.5, ao, ao, ao])
        ring_verts.append(ring)

    rows = []
    for iy in range(h_segs):
        for ix in range(segs):
            a = ring_verts[iy][ix]
            b = ring_verts[iy][ix + 1]
            c = ring_verts[iy + 1][ix]
            d = ring_verts[iy + 1][ix + 1]
            rows.extend([a, c, d, a, d, b])
    return np.array(rows, dtype=np.float32)


def make_caryatid_statue() -> np.ndarray:
    """Sculpted Erechtheion Draped Maiden Caryatid (~4.65m tall) with pleated peplos, braided locks & kalathos capital."""
    b = MaterialBuckets()
    b.add("marble_fluted", make_box_verts(0.92, 0.24, 0.92), model_trs(0.0, 0.12, 0.0))
    # Pleated classical peplos body
    b.add("marble_fluted", _make_draped_peplos_verts(2.85, 0.44, 0.30, 0.34, pleats=14, segs=24, h_segs=10), model_trs(0.0, 0.24, 0.0))
    # Draped bust & softly rounded shoulders + arms resting gracefully alongside hips
    b.add("marble_fluted", _make_uv_ellipsoid_verts(0.36, 0.38, 0.25, segs=12, rings=7), model_trs(0.0, 3.05, 0.0))
    for side in (-1.0, 1.0):
        b.add("marble_fluted", _make_sculpted_tube_verts([
            (side * 0.34, 3.22, 0.02, 0.095),
            (side * 0.40, 2.75, 0.04, 0.080),
            (side * 0.36, 2.25, 0.10, 0.068),
        ], segs=8), model_trs(0.0, 0.0, 0.0))
    # Sculpted neck, classical oval head, braided shoulder locks & molded kalathos basket capital
    b.add("marble_fluted", make_cylinder_verts(0.11, 0.10, 0.28, segs=10), model_trs(0.0, 3.40, 0.02))
    b.add("marble_fluted", _make_uv_ellipsoid_verts(0.19, 0.24, 0.21, segs=12, rings=8), model_trs(0.0, 3.78, 0.03))
    b.add("marble_fluted", _make_uv_ellipsoid_verts(0.24, 0.18, 0.24, segs=10, rings=6), model_trs(0.0, 3.85, -0.04))
    for side in (-1.0, 1.0):
        b.add("marble_fluted", make_cylinder_verts(0.065, 0.055, 0.48, segs=7), model_trs(side * 0.16, 3.28, -0.04, rz=side * 0.12))
    b.add("marble_fluted", make_cylinder_verts(0.22, 0.38, 0.48, segs=14), model_trs(0.0, 4.00, 0.02))
    b.add("marble_fluted", make_box_verts(0.84, 0.18, 0.84), model_trs(0.0, 4.56, 0.02))
    return b.buckets["marble_fluted"][0] if len(b.buckets["marble_fluted"]) == 1 else np.concatenate(b.buckets["marble_fluted"], axis=0)


def make_athena_parthenos_statue() -> dict[str, np.ndarray]:
    """
    Historically faithful Phidias Chryselephantine Athena Parthenos (~11.4m tall):
    Pedestal, golden pleated peplos, Gorgoneion Aegis, ivory head & arms, triple-crested Attic helmet (Sphinx + 2 griffins),
    winged golden Nike in outstretched right palm supported by slender fluted column, upright shield & serpent Erichthonios.
    """
    b = MaterialBuckets()
    # Stepped marble & relief-frieze pedestal (y = 0..1.65m)
    b.add("marble", make_box_verts(5.4, 0.45, 5.4), model_trs(0.0, 0.225, 0.0))
    b.add("marble_dark", make_box_verts(4.8, 0.85, 4.8), model_trs(0.0, 0.875, 0.0))
    b.add("marble", make_box_verts(5.1, 0.35, 5.1), model_trs(0.0, 1.475, 0.0))
    base_y = 1.65

    # Golden sandals peeking cleanly below peplos hem
    for sx in (-0.36, 0.36):
        b.add("gold", make_box_verts(0.38, 0.24, 0.82), model_trs(sx, base_y + 0.12, 0.32 if sx > 0 else 0.15))

    # Pleated golden peplos skirt + cinched belt + flared apoptygma (base_y + 0.15 .. base_y + 5.75)
    b.add("gold", _make_draped_peplos_verts(5.55, 1.18, 0.72, 0.86, pleats=20, segs=32, h_segs=14), model_trs(0.0, base_y + 0.15, 0.0))
    # Golden torso, sculpted Aegis snake-scaled mantle across shoulders & embossed ivory Gorgon Medusa medallion!
    ivory = (1.16, 1.07, 0.90)
    b.add("gold", _make_uv_ellipsoid_verts(0.96, 1.05, 0.62, segs=14, rings=8), model_trs(0.0, base_y + 6.05, 0.04))
    b.add("gold", _make_uv_ellipsoid_verts(1.06, 0.62, 0.68, segs=14, rings=7), model_trs(0.0, base_y + 6.38, 0.08))
    b.add("marble", _make_uv_ellipsoid_verts(0.32, 0.34, 0.14, segs=12, rings=6), model_trs(0.0, base_y + 6.28, 0.72), tint=ivory)

    # Exposed Ivory Neck, Classical Oval Face, Nose Bridge, Hair Locks & Crown Band
    b.add("marble", make_cylinder_verts(0.28, 0.24, 0.62, segs=12), model_trs(0.0, base_y + 6.95, 0.04), tint=ivory)
    b.add("marble", _make_uv_ellipsoid_verts(0.42, 0.54, 0.44, segs=14, rings=9), model_trs(0.0, base_y + 7.72, 0.10), tint=ivory)
    b.add("marble", make_box_verts(0.09, 0.22, 0.12), model_trs(0.0, base_y + 7.70, 0.52), tint=ivory)
    for side in (-1.0, 1.0):
        b.add("gold", make_cylinder_verts(0.14, 0.11, 1.15, segs=8), model_trs(side * 0.42, base_y + 6.75, 0.08, rz=side * 0.14))

    # Triple-Crested Ornate Attic Helmet: cap + brow guard + cheekpieces + central Sphinx crest + twin side crests!
    b.add("gold", _make_uv_ellipsoid_verts(0.47, 0.42, 0.49, segs=14, rings=8), model_trs(0.0, base_y + 8.05, 0.06))
    b.add("gold", make_box_verts(0.84, 0.16, 0.38), model_trs(0.0, base_y + 8.02, 0.36, rx=-0.35))
    for side in (-1.0, 1.0):
        b.add("gold", make_box_verts(0.10, 0.36, 0.28), model_trs(side * 0.44, base_y + 7.82, 0.18, rz=-side * 0.12))
    # Central Sphinx base + sweeping crest arch + flanking Pegasus/griffin crests
    b.add("gold", _make_uv_ellipsoid_verts(0.18, 0.28, 0.28, segs=10, rings=6), model_trs(0.0, base_y + 8.58, 0.08))
    b.add("gold", _make_sculpted_tube_verts([
        (0.0, base_y + 8.75, 0.32, 0.11), (0.0, base_y + 9.25, 0.12, 0.13),
        (0.0, base_y + 9.15, -0.35, 0.12), (0.0, base_y + 8.35, -0.62, 0.08),
    ], segs=8))
    for side in (-1.0, 1.0):
        b.add("gold", _make_sculpted_tube_verts([
            (side * 0.36, base_y + 8.55, 0.18, 0.08), (side * 0.44, base_y + 8.95, 0.0, 0.095),
            (side * 0.42, base_y + 8.80, -0.32, 0.08), (side * 0.38, base_y + 8.20, -0.45, 0.055),
        ], segs=7))

    # Outstretched Ivory Right Arm (-X when facing +Z) supporting Winged Golden Nike + Fluted Support Column
    b.add("marble", _make_uv_ellipsoid_verts(0.24, 0.23, 0.24, segs=10, rings=6), model_trs(-0.90, base_y + 6.56, 0.08), tint=ivory)
    b.add("marble", _make_sculpted_tube_verts([
        (-0.88, base_y + 6.56, 0.08, 0.24),
        (-1.20, base_y + 6.14, 0.30, 0.21),
        (-1.42, base_y + 5.78, 0.72, 0.19),
        (-1.60, base_y + 5.74, 1.24, 0.17),
        (-1.74, base_y + 5.78, 1.78, 0.15),
    ], segs=10), tint=ivory)
    b.add("marble", _make_uv_ellipsoid_verts(0.24, 0.14, 0.28, segs=10, rings=6), model_trs(-1.76, base_y + 5.82, 1.98), tint=ivory)
    # Fluted marble support column rising cleanly from pedestal up to her outstretched palm
    b.add("marble_fluted", make_fluted_doric_column(0.26, 0.21, 5.72, flutes=12), model_trs(-1.76, base_y, 1.95))
    # Winged Golden Nike standing in Athena's right palm, holding out a golden laurel wreath
    nx_k, ny_k, nz_k = -1.76, base_y + 5.95, 2.02
    b.add("gold", _make_draped_peplos_verts(1.25, 0.22, 0.14, 0.17, pleats=10, segs=16, h_segs=6), model_trs(nx_k, ny_k, nz_k, ry=0.35))
    b.add("gold", _make_uv_ellipsoid_verts(0.11, 0.14, 0.11, segs=8, rings=6), model_trs(nx_k, ny_k + 1.38, nz_k))
    # Sculpted curved feathered wings (primary & secondary tapered wing pinions)
    for w_s in (-1.0, 1.0):
        b.add("gold", _make_uv_ellipsoid_verts(0.36, 0.16, 0.055, segs=8, rings=5), model_trs(nx_k + w_s * 0.28, ny_k + 1.12, nz_k - 0.15, ry=w_s * 0.42, rz=w_s * 0.48))
        b.add("gold", _make_uv_ellipsoid_verts(0.46, 0.13, 0.045, segs=8, rings=5), model_trs(nx_k + w_s * 0.48, ny_k + 1.28, nz_k - 0.24, ry=w_s * 0.35, rz=w_s * 0.62))
    # Outstretched wreath arm toward Athena
    b.add("gold", _make_sculpted_tube_verts([
        (nx_k + 0.16, ny_k + 1.12, nz_k + 0.04, 0.055),
        (nx_k + 0.34, ny_k + 1.18, nz_k - 0.18, 0.045),
        (nx_k + 0.52, ny_k + 1.26, nz_k - 0.36, 0.04),
    ], segs=6))
    b.add("gold", make_cylinder_verts(0.16, 0.14, 0.04, segs=12), model_trs(nx_k + 0.56, ny_k + 1.30, nz_k - 0.42, rx=1.1, ry=-0.4))

    # Left Ivory Arm (+X when facing +Z) resting on Giant Circular Shield rim + Long Spear + Coiled Serpent Erichthonios
    b.add("marble", _make_uv_ellipsoid_verts(0.24, 0.23, 0.24, segs=10, rings=6), model_trs(0.90, base_y + 6.55, 0.06), tint=ivory)
    b.add("marble", _make_sculpted_tube_verts([
        (0.88, base_y + 6.55, 0.06, 0.24),
        (1.22, base_y + 6.02, 0.18, 0.21),
        (1.44, base_y + 5.38, 0.34, 0.19),
        (1.60, base_y + 4.58, 0.46, 0.17),
        (1.74, base_y + 3.72, 0.54, 0.15),
    ], segs=10), tint=ivory)
    b.add("marble", _make_uv_ellipsoid_verts(0.20, 0.16, 0.22, segs=8, rings=6), model_trs(1.76, base_y + 3.65, 0.56), tint=ivory)
    # Giant Upright Convex Circular Shield resting at left foot
    sh_x, sh_y, sh_z = 1.85, base_y + 1.85, 0.55
    b.add("gold", make_cylinder_verts(1.85, 1.82, 0.24, segs=24), model_trs(sh_x, sh_y, sh_z, ry=-0.18, rz=-math.pi * 0.5))
    b.add("bronze", make_cylinder_verts(1.52, 1.48, 0.28, segs=22), model_trs(sh_x + 0.02, sh_y, sh_z, ry=-0.18, rz=-math.pi * 0.5))
    b.add("gold", _make_uv_ellipsoid_verts(0.20, 0.42, 0.42, segs=12, rings=6), model_trs(sh_x + 0.18, sh_y, sh_z, ry=-0.18))
    # Tall gilded spear leaning naturally through crook of left arm
    b.add("gold", make_cylinder_verts(0.065, 0.05, 8.6, segs=8), model_trs(1.38, base_y + 0.15, 0.22, rx=-0.04, rz=0.05))
    b.add("gold", make_cylinder_verts(0.13, 0.015, 0.72, segs=8), model_trs(0.95, base_y + 8.70, -0.12, rx=-0.04, rz=0.05))
    # Coiled Sacred Serpent Erichthonios inside shield next to left leg
    b.add("bronze", _make_sculpted_tube_verts([
        (1.35, base_y + 0.20, 0.05, 0.18), (1.58, base_y + 0.45, 0.58, 0.16),
        (1.12, base_y + 0.75, 0.92, 0.15), (1.38, base_y + 1.25, 0.55, 0.13),
        (1.42, base_y + 2.05, 0.42, 0.11), (1.32, base_y + 2.55, 0.72, 0.12),
    ], segs=9))
    return b.build_arrays()


def make_athena_promachos_statue() -> dict[str, np.ndarray]:
    """
    Historically faithful Phidias Bronze Athena Promachos (~9.6m tall):
    3-tiered Pentelic marble plinth + patinated bronze striding warrior goddess with deeply pleated peplos,
    Gorgon Aegis cloak, upraised right arm physically gripping a 7.8m gilded-tip spear, left arm bearing a large hoplite shield,
    and classical bronze Attic helmet with towering gilded crest.
    """
    b = MaterialBuckets()
    b.add("marble", make_box_verts(4.8, 0.65, 4.8), model_trs(0.0, 0.325, 0.0))
    b.add("marble", make_box_verts(3.8, 1.55, 3.8), model_trs(0.0, 1.425, 0.0))
    b.add("marble_dark", make_box_verts(3.2, 0.95, 3.2), model_trs(0.0, 2.675, 0.0))
    b.add("marble", make_box_verts(3.5, 0.28, 3.5), model_trs(0.0, 3.29, 0.0))
    base_y = 3.43

    # Bronze Pleated Chiton / Peplos skirt with active striding contrapposto silhouette
    b.add("bronze", _make_draped_peplos_verts(3.65, 0.86, 0.52, 0.62, pleats=18, segs=28, h_segs=12), model_trs(0.0, base_y, 0.0))
    # Sculpted bronze torso + gilded-edged Aegis mantle + golden Gorgoneion chest boss
    b.add("bronze", _make_uv_ellipsoid_verts(0.66, 0.76, 0.44, segs=12, rings=8), model_trs(0.0, base_y + 4.02, 0.04))
    b.add("bronze", _make_uv_ellipsoid_verts(0.76, 0.44, 0.50, segs=12, rings=6), model_trs(0.0, base_y + 4.24, 0.08))
    b.add("gold", _make_uv_ellipsoid_verts(0.22, 0.24, 0.10, segs=10, rings=6), model_trs(0.0, base_y + 4.20, 0.54))

    # Classical Bronze Neck, Sculpted Head & Hair
    b.add("bronze", make_cylinder_verts(0.19, 0.16, 0.44, segs=10), model_trs(0.0, base_y + 4.65, 0.04))
    b.add("bronze", _make_uv_ellipsoid_verts(0.30, 0.38, 0.32, segs=12, rings=8), model_trs(0.0, base_y + 5.18, 0.08))
    b.add("bronze", make_box_verts(0.07, 0.16, 0.09), model_trs(0.0, base_y + 5.16, 0.39))

    # Towering Attic Bronze Helmet with Brow Visor + Cheekguards + Gleaming Gilded Horsehair Crest
    b.add("bronze", _make_uv_ellipsoid_verts(0.34, 0.31, 0.36, segs=12, rings=7), model_trs(0.0, base_y + 5.42, 0.05))
    b.add("bronze", make_box_verts(0.60, 0.12, 0.28), model_trs(0.0, base_y + 5.40, 0.28, rx=-0.35))
    b.add("gold", _make_sculpted_tube_verts([
        (0.0, base_y + 5.66, 0.26, 0.09), (0.0, base_y + 6.22, 0.08, 0.11),
        (0.0, base_y + 6.12, -0.32, 0.10), (0.0, base_y + 5.38, -0.52, 0.065),
    ], segs=8))

    # Upraised Right Arm (-X when facing +Z) physically gripping the tall Spear
    hand_x, hand_y, hand_z = -1.18, base_y + 4.85, 0.35
    b.add("bronze", _make_uv_ellipsoid_verts(0.18, 0.18, 0.18, segs=8, rings=6), model_trs(-0.64, base_y + 4.38, 0.04))
    b.add("bronze", _make_sculpted_tube_verts([
        (-0.62, base_y + 4.38, 0.04, 0.17),
        (-0.88, base_y + 4.24, 0.14, 0.15),
        (-1.05, base_y + 4.18, 0.22, 0.14),
        (-1.14, base_y + 4.48, 0.30, 0.13),
        (hand_x, hand_y, hand_z, 0.12),
    ], segs=9))
    b.add("bronze", _make_uv_ellipsoid_verts(0.15, 0.15, 0.15, segs=8, rings=6), model_trs(hand_x, hand_y, hand_z))
    b.add("bronze", make_cylinder_verts(0.052, 0.045, 7.6, segs=8), model_trs(hand_x, base_y + 0.05, hand_z))
    b.add("gold", make_cylinder_verts(0.14, 0.012, 0.72, segs=8), model_trs(hand_x, base_y + 7.65, hand_z))

    # Left Arm (+X when facing +Z) raised outward supporting Large Convex Circular Hoplite Shield with Gold Rim & Boss
    sh_x, sh_y, sh_z = 1.16, base_y + 3.65, 0.28
    b.add("bronze", _make_uv_ellipsoid_verts(0.18, 0.18, 0.18, segs=8, rings=6), model_trs(0.64, base_y + 4.38, 0.04))
    b.add("bronze", _make_sculpted_tube_verts([
        (0.62, base_y + 4.38, 0.04, 0.17),
        (0.82, base_y + 4.12, 0.12, 0.15),
        (0.96, base_y + 3.85, 0.20, 0.14),
        (1.06, base_y + 3.72, 0.25, 0.13),
        (sh_x - 0.12, sh_y, sh_z, 0.12),
    ], segs=9))
    b.add("bronze", make_cylinder_verts(1.22, 1.18, 0.20, segs=22), model_trs(sh_x, sh_y, sh_z, ry=-0.22, rx=0.10, rz=-math.pi * 0.5))
    b.add("gold", make_cylinder_verts(1.26, 1.24, 0.08, segs=22), model_trs(sh_x + 0.06, sh_y, sh_z, ry=-0.22, rx=0.10, rz=-math.pi * 0.5))
    b.add("gold", _make_uv_ellipsoid_verts(0.16, 0.30, 0.30, segs=10, rings=6), model_trs(sh_x + 0.14, sh_y, sh_z, ry=-0.22))
    return b.build_arrays()


def make_cycladic_dome_villa_template(accent_key: str = "shutter_blue", dome_key: str = "shutter_blue") -> dict[str, np.ndarray]:
    """Fresh sunlit whitewashed Aegean villa (11.2m x 10.6m) with cobalt blue dome, arched terrace loggia & pergola."""
    b = MaterialBuckets()
    w, d = 11.2, 10.6
    b.add("seawall", make_box_verts(w + 0.35, 8.5, d + 0.35, ao_bot=0.52, ao_top=0.88), model_trs(0.0, -4.25, 0.0))
    b.add("marble", make_box_verts(w + 0.45, 0.75, d + 0.45), model_trs(0.0, 0.375, 0.0))

    # Ground arched colonnade terrace + sunlit cream main volume
    b.add("stucco_cream", make_arched_wall_verts(w, 3.8, 0.75, 3, 2.2, 3.0), model_trs(0.0, 0.75, d * 0.5 - 0.38))
    b.add("stucco_cream", make_box_verts(w - 0.5, 3.8, d - 1.6), model_trs(0.0, 2.65, -0.6))
    b.add("stucco_white", make_box_verts(7.6, 3.4, 7.2), model_trs(-1.3, 6.25, -0.8))
    b.add("marble", make_box_verts(w + 0.25, 0.28, d + 0.25), model_trs(0.0, 4.65, 0.0))
    b.add("marble", make_box_verts(7.9, 0.28, 7.5), model_trs(-1.3, 8.05, -0.8))

    # Signature Aegean domed pavilion
    dome_pts = [(2.65, 0.0), (2.55, 0.85), (2.10, 1.75), (1.30, 2.45), (0.42, 2.85), (0.04, 2.98)]
    b.add("stucco_white", make_cylinder_verts(2.75, 2.70, 1.35, segs=16), model_trs(-1.3, 8.18, -0.8))
    b.add(dome_key, make_lathe_verts(dome_pts, segs=18), model_trs(-1.3, 9.53, -0.8))
    b.add("marble", make_cylinder_verts(0.16, 0.04, 0.9, segs=8), model_trs(-1.3, 12.50, -0.8))

    # Arched front portal, shuttered windows + open chimney & upper oak pergola
    _add_arched_doorway(b, 0.0, 0.75, d * 0.5 - 1.35, w=1.55, h=2.55, door_mat=accent_key, frame_mat="marble", step=True)
    for wx, wy, wz, ry_w in [
        (-1.3, 6.4, 2.80, 0.0), (-3.4, 6.4, 2.80, 0.0), (0.8, 6.4, 2.80, 0.0),
        (-5.10, 6.4, -0.8, -math.pi * 0.5), (5.35, 2.75, -0.6, math.pi * 0.5),
    ]:
        _add_detailed_window(b, wx, wy, wz, rot_y=ry_w, w=1.08, h=1.45, shutter_mat=accent_key)
    _add_open_mediterranean_chimney(b, 2.8, 4.78, -2.5, shaft_h=1.8, w=0.84, shaft_mat="stucco_white", cap_mat="terracotta")
    for px in (2.8, 4.9):
        b.add("oak", make_cylinder_verts(0.10, 0.09, 2.7, segs=6), model_trs(px, 4.78, 3.6))
        b.add("oak", make_cylinder_verts(0.10, 0.09, 2.7, segs=6), model_trs(px, 4.78, -0.4))
    for rz in (-0.2, 0.7, 1.6, 2.5, 3.4):
        b.add("oak", make_box_verts(2.6, 0.12, 0.14), model_trs(3.85, 7.50, rz))
    return b.build_arrays()


def make_terracotta_tavern_template(awning_key: str = "cloth_crimson") -> dict[str, np.ndarray]:
    """Lived-in Mediterranean L-shaped warm terracotta tavern (12.8m x 10.4m) with stone arcade, striped awning & oak veranda."""
    b = MaterialBuckets()
    w, d = 12.8, 10.4
    b.add("seawall", make_box_verts(w + 0.35, 8.5, d + 0.35, ao_bot=0.52, ao_top=0.88), model_trs(0.0, -4.25, 0.0))
    b.add("seawall", make_box_verts(w + 0.45, 0.65, d + 0.45), model_trs(0.0, 0.325, 0.0))

    # Vaulted stone ground floor arcade + main terracotta wing + projecting side wing
    b.add("seawall", make_arched_wall_verts(w, 3.85, 0.72, 3, 2.5, 3.05), model_trs(0.0, 0.65, d * 0.5 - 0.36))
    b.add("seawall", make_box_verts(w - 0.5, 3.85, d - 1.4), model_trs(0.0, 2.575, -0.5))
    b.add("marble_dark", make_box_verts(w + 0.35, 0.30, d + 0.35), model_trs(0.0, 4.65, 0.0))

    b.add("stucco_terracotta", make_box_verts(w - 0.4, 3.65, d - 1.2), model_trs(0.0, 6.625, -0.3))
    b.add("stucco_ochre", make_box_verts(5.0, 3.55, 3.4), model_trs(-3.7, 6.575, d * 0.5 - 1.5))

    # Solid -8.5m skirted right-wing stone patio terrace keeping front doorway & stairs (x in [-1.6, +1.6]) 100% clear!
    b.add("seawall", make_box_verts(4.8, 8.5, 2.75, ao_bot=0.52, ao_top=0.88), model_trs(4.05, -4.25, d * 0.5 + 1.25))
    b.add("seawall", make_box_verts(4.8, 0.65, 2.75), model_trs(4.05, 0.325, d * 0.5 + 1.25))

    # Right-wing tavern awning + grounded corner oak posts stopping cleanly beneath oak eaves beam (zero poke-through!)
    b.add(awning_key, make_box_verts(4.65, 0.14, 2.45), model_trs(4.05, 3.62, d * 0.5 + 1.15, rx=0.26))
    b.add("oak", make_box_verts(4.45, 0.12, 0.12), model_trs(4.05, 3.22, d * 0.5 + 2.25))
    for px in (1.95, 6.15):
        b.add("marble", make_box_verts(0.28, 0.16, 0.28), model_trs(px, 0.73, d * 0.5 + 2.25))
        b.add("oak", make_cylinder_verts(0.085, 0.075, 2.42, segs=8), model_trs(px, 0.80, d * 0.5 + 2.25))

    # Tavern front arched doors inside ground arcade + side door + patio oak table, benches & amphora (solidly on patio!)
    _add_arched_doorway(b, 0.0, 0.65, d * 0.5 - 1.18, w=1.70, h=2.60, door_mat="oak", frame_mat="marble", step=True)
    _add_arched_doorway(b, -w * 0.5 + 0.25, 0.65, -0.5, rot_y=-math.pi * 0.5, w=1.45, h=2.45, door_mat="oak", frame_mat="marble", step=True)
    _add_wall_oil_lantern(b, -1.75, 3.15, d * 0.5 + 0.02)
    tx_b = 3.85
    b.add("oak", make_box_verts(1.75, 0.12, 0.92), model_trs(tx_b, 1.38, d * 0.5 + 1.15))
    for lx_b in (-0.70, 0.70):
        b.add("oak", make_box_verts(0.12, 0.74, 0.80), model_trs(tx_b + lx_b, 1.00, d * 0.5 + 1.15))
    for bz_off in (-0.70, 0.70):
        b.add("oak", make_box_verts(1.65, 0.10, 0.34), model_trs(tx_b, 1.10, d * 0.5 + 1.15 + bz_off))
        for lx_b in (-0.64, 0.64):
            b.add("oak", make_box_verts(0.10, 0.45, 0.28), model_trs(tx_b + lx_b, 0.875, d * 0.5 + 1.15 + bz_off))
    b.add("terracotta", make_lathe_verts([(0.20, 0.0), (0.35, 0.38), (0.32, 0.78), (0.16, 0.98), (0.22, 1.08)], segs=10), model_trs(5.65, 0.65, d * 0.5 + 0.65))

    # Upper windows + louvered shutters (front & sides) + lower iron-grilled windows
    for wx in (-3.7, 0.4, 3.6):
        wz = d * 0.5 + 0.18 if wx < -1.0 else d * 0.5 - 0.90
        _add_detailed_window(b, wx, 6.55, wz, w=1.20, h=1.72, shutter_mat="shutter_green")
    for sx in (-1.0, 1.0):
        _add_detailed_window(b, sx * (w * 0.5 - 0.20), 6.55, -0.3, rot_y=sx * math.pi * 0.5, w=1.12, h=1.60, shutter_mat="shutter_green")
        _add_detailed_window(b, sx * (w * 0.5 - 0.25), 2.55, 1.2, rot_y=sx * math.pi * 0.5, w=0.95, h=1.22, shutter_mat="shutter_green", ground_grille=True)

    # Main hipped terracotta roof + side gable + open hollow hearth chimney
    b.add("terracotta", make_triangular_prism_verts(d - 0.4, 2.6, w + 0.7), model_trs(0.0, 8.45, -0.3, ry=math.pi * 0.5))
    b.add("terracotta", make_triangular_prism_verts(5.5, 2.1, 3.8), model_trs(-3.7, 8.35, d * 0.5 - 1.5))
    _add_open_mediterranean_chimney(b, 3.6, 8.70, -1.8, shaft_h=2.35, w=0.96, shaft_mat="seawall", cap_mat="terracotta")
    return b.build_arrays()


def make_aged_plaka_house_template() -> dict[str, np.ndarray]:
    """Historic weathered Plaka stone & aged-plaster artisan house (10.8m x 9.6m) with arched doors, grilled lower windows, sachnisi bay & open chimney."""
    b = MaterialBuckets()
    w, d = 10.8, 9.6
    b.add("seawall", make_box_verts(w + 0.4, 8.5, d + 0.4, ao_bot=0.50, ao_top=0.84), model_trs(0.0, -4.25, 0.0), tint=(0.82, 0.80, 0.76))
    # Heavy rough masonry ground floor & buttressed corners
    b.add("seawall", make_box_verts(w, 3.7, d, ao_bot=0.62, ao_top=0.90), model_trs(0.0, 1.85, 0.0), tint=(0.86, 0.83, 0.78))
    for sx in (-1.0, 1.0):
        b.add("seawall", make_box_verts(1.0, 3.4, 1.15), model_trs(sx * (w * 0.48), 1.7, d * 0.5 + 0.25), tint=(0.80, 0.77, 0.72))

    # Asymmetrical weathered upper plaster story + oak sachnisi brackets + lower workshop side annex
    b.add("stucco_aged", make_box_verts(w - 0.8, 3.4, d - 0.7, ao_bot=0.78), model_trs(-0.3, 5.4, -0.2))
    for cbx in (-w * 0.34, 0.0, w * 0.28):
        b.add("oak", make_box_verts(0.24, 0.65, 0.55), model_trs(cbx, 3.65, d * 0.5 - 0.42, rx=0.42))
    b.add("seawall", make_box_verts(4.2, 3.1, 5.2, ao_bot=0.68), model_trs(w * 0.5 + 1.4, 1.55, -0.6), tint=(0.84, 0.81, 0.76))
    b.add("roof_aged", make_triangular_prism_verts(5.8, 1.4, 4.6), model_trs(w * 0.5 + 1.4, 3.1, -0.6, ry=math.pi * 0.5))

    # Detailed arched timber street door + workshop door + oil wall lantern + ground-floor iron grilles + upper louvered windows
    _add_arched_doorway(b, 0.0, 0.0, d * 0.5, w=1.50, h=2.55, door_mat="oak", frame_mat="marble_dark", step=True)
    _add_arched_doorway(b, w * 0.5 + 1.4, 0.0, 2.0, w=1.32, h=2.25, door_mat="oak", frame_mat="marble_dark", step=True)
    _add_wall_oil_lantern(b, 1.55, 2.85, d * 0.5 + 0.02)
    for gx in (-2.8, 2.8):
        _add_detailed_window(b, gx, 2.05, d * 0.5, w=0.92, h=1.22, shutter_mat="oak", frame_mat="marble_dark", ground_grille=True)
    for wx in (-2.4, 1.9):
        _add_detailed_window(b, wx, 5.4, d * 0.5 - 0.52, w=1.08, h=1.48, shutter_mat="oak", frame_mat="marble_dark")
    for sx in (-1.0, 1.0):
        _add_detailed_window(b, sx * (w * 0.5 - 0.40) - 0.3, 5.4, -0.2, rot_y=sx * math.pi * 0.5, w=1.05, h=1.42, shutter_mat="oak", frame_mat="marble_dark")
    _add_detailed_window(b, -w * 0.5, 2.05, -0.8, rot_y=-math.pi * 0.5, w=0.92, h=1.22, shutter_mat="oak", frame_mat="marble_dark", ground_grille=True)

    b.add("roof_aged", make_triangular_prism_verts(d, 2.6, w + 0.4), model_trs(-0.3, 7.1, -0.2, ry=math.pi * 0.5))
    _add_open_mediterranean_chimney(b, -w * 0.36, 7.25, -1.6, shaft_h=2.55, w=0.98, shaft_mat="seawall", cap_mat="roof_aged")
    return b.build_arrays()


def make_stone_tower_house_template() -> dict[str, np.ndarray]:
    """Traditional weathered Peloponnesian/Attica stone tower house (7.8m x 7.8m x 14.5m) with arched door, iron grilles & open chimney."""
    b = MaterialBuckets()
    w, d = 7.8, 7.8
    b.add("seawall", make_box_verts(w + 0.4, 8.5, d + 0.4, ao_bot=0.50), model_trs(0.0, -4.25, 0.0), tint=(0.82, 0.80, 0.76))
    b.add("seawall", make_box_verts(w, 8.2, d, ao_bot=0.64, ao_top=0.92), model_trs(0.0, 4.1, 0.0), tint=(0.85, 0.83, 0.78))
    b.add("marble_dark", make_box_verts(w + 0.35, 0.38, d + 0.35), model_trs(0.0, 8.35, 0.0))

    # Cantilevered upper stone & timber lookouts with oak brackets
    b.add("stucco_aged", make_box_verts(w + 0.45, 3.6, d + 0.45), model_trs(0.0, 10.35, 0.0))
    for sx in (-2.4, 0.0, 2.4):
        b.add("oak", make_box_verts(0.28, 0.75, 0.48), model_trs(sx, 8.2, d * 0.5 + 0.16, rx=0.45))
        b.add("oak", make_box_verts(0.28, 0.75, 0.48), model_trs(sx, 8.2, -d * 0.5 - 0.16, rx=-0.45))

    # Fortified arched portal, iron-grilled lower slit windows & upper shuttered windows
    _add_arched_doorway(b, 0.0, 0.0, d * 0.5, w=1.42, h=2.45, door_mat="oak", frame_mat="marble_dark", step=True)
    for wx in (-1.65, 1.65):
        _add_detailed_window(b, wx, 5.6, d * 0.5, w=0.82, h=1.30, shutter_mat="oak", frame_mat="marble_dark", ground_grille=True)
        _add_detailed_window(b, wx, 10.4, d * 0.5 + 0.22, w=0.92, h=1.40, shutter_mat="oak", frame_mat="marble_dark")
    for sx in (-1.0, 1.0):
        _add_detailed_window(b, sx * (w * 0.5 + 0.22), 10.4, 0.0, rot_y=sx * math.pi * 0.5, w=0.92, h=1.40, shutter_mat="oak", frame_mat="marble_dark")

    b.add("roof_aged", make_cylinder_verts(5.9, 0.15, 2.5, segs=4), model_trs(0.0, 12.15, 0.0, ry=math.pi * 0.25))
    _add_open_mediterranean_chimney(b, -w * 0.26, 12.15, -d * 0.24, shaft_h=2.0, w=0.82, shaft_mat="seawall", cap_mat="roof_aged")
    return b.build_arrays()


def make_ancient_ruin_colonnade_template() -> dict[str, np.ndarray]:
    """2,500-year-old ancient Greek sanctuary ruin: weathered marble plinth, broken fluted Doric columns, partial lintel & fallen drums."""
    b = MaterialBuckets()
    b.add("seawall", make_box_verts(12.2, 8.5, 8.6, ao_bot=0.48, ao_top=0.80), model_trs(0.0, -4.25, 0.0), tint=(0.76, 0.73, 0.68))
    b.add("marble_dark", make_box_verts(12.0, 0.9, 8.4, ao_bot=0.65), model_trs(0.0, 0.45, 0.0))
    b.add("paving", make_box_verts(10.8, 0.65, 7.2), model_trs(0.0, 1.225, 0.0))

    # Partial weathered ashlar corner wall
    b.add("marble_dark", make_box_verts(1.4, 5.2, 5.6), model_trs(-4.2, 4.15, -0.8))
    b.add("marble_dark", make_box_verts(5.2, 3.8, 1.3), model_trs(-2.3, 3.45, -3.0))

    # 3 Doric fluted columns at staggered ruin heights + surviving broken architrave
    col_full = make_fluted_doric_column(0.55, 0.42, 6.8, flutes=14)
    col_mid = make_cylinder_verts(0.54, 0.46, 5.1, segs=14, ao_bot=0.72)
    col_stump = make_cylinder_verts(0.54, 0.50, 2.6, segs=14, ao_bot=0.72)
    b.add("marble_fluted", col_full, model_trs(-1.6, 1.55, 2.4))
    b.add("marble_fluted", col_full, model_trs(1.6, 1.55, 2.4))
    b.add("marble_fluted", col_mid, model_trs(4.4, 1.55, 2.4))
    b.add("marble_fluted", col_stump, model_trs(4.4, 1.55, -1.6))

    # Surviving architrave beam spanning the two intact columns
    b.add("marble", make_box_verts(5.4, 0.95, 1.25), model_trs(0.0, 8.82, 2.4), tint=(0.90, 0.87, 0.80))

    # Fallen fluted marble column drums on the ancient sanctuary floor
    b.add("marble_fluted", make_cylinder_verts(0.50, 0.52, 1.45, segs=14), model_trs(1.4, 2.05, -1.1, ry=0.45, rz=math.pi * 0.5))
    b.add("marble_fluted", make_cylinder_verts(0.49, 0.50, 1.35, segs=14), model_trs(2.8, 2.04, -1.8, ry=0.78, rz=math.pi * 0.5))
    return b.build_arrays()


def make_bathhouse_hammam_template() -> dict[str, np.ndarray]:
    """16th-century Athenian Public Bathhouse / Hammam (Bath House of the Winds, 16m x 14m) with 5 skylight domes, hypocaust furnace chimney & ablution fountain."""
    b = MaterialBuckets()
    w, d = 16.0, 14.0
    b.add("seawall", make_box_verts(w + 0.5, 8.5, d + 0.5, ao_bot=0.52, ao_top=0.88), model_trs(0.0, -4.25, 0.0))
    b.add("marble", make_box_verts(w + 0.6, 0.65, d + 0.6, ao_bot=0.72), model_trs(0.0, 0.325, 0.0))

    # Ground banded masonry & ochre upper bathhouse chamber volume
    b.add("seawall", make_box_verts(15.4, 2.75, 11.8, ao_bot=0.68, ao_top=0.92), model_trs(0.0, 2.025, -0.5))
    b.add("stucco_ochre", make_box_verts(15.0, 2.35, 11.4, ao_bot=0.84), model_trs(0.0, 4.575, -0.5))
    b.add("marble", make_box_verts(15.6, 0.36, 12.0), model_trs(0.0, 5.93, -0.5))

    # Front 3-arch entrance portico (+Z) keeping center portal unobstructed
    b.add("seawall", make_arched_wall_verts(10.6, 4.4, 0.75, 3, 2.25, 3.35), model_trs(0.0, 0.65, 5.75))
    b.add("marble", make_box_verts(10.9, 0.32, 1.45), model_trs(0.0, 5.20, 5.55))
    _add_arched_doorway(b, 0.0, 0.65, 5.05, w=2.0, h=3.05, door_mat="oak", frame_mat="marble", step=True)
    for lx in (-1.85, 1.85):
        _add_wall_oil_lantern(b, lx, 2.95, 6.14)
    for sx in (-1.0, 1.0):
        for wz in (-3.6, 2.2):
            _add_detailed_window(b, sx * 7.72, 3.20, wz, rot_y=sx * math.pi * 0.5, w=1.05, h=1.55, shutter_mat="oak", frame_mat="marble", ground_grille=True)

    # Central great copper Hammam dome + 4 flanking warm/hot chamber domes + star/oculus skylights
    dome_big = [(3.45, 0.0), (3.32, 1.15), (2.72, 2.30), (1.72, 3.15), (0.65, 3.60), (0.04, 3.76)]
    b.add("marble", make_cylinder_verts(3.60, 3.50, 1.45, segs=12), model_trs(0.0, 6.10, -0.5))
    b.add("dome_copper", make_lathe_verts(dome_big, segs=16), model_trs(0.0, 7.55, -0.5))
    b.add("gold", make_cylinder_verts(0.14, 0.03, 1.25, segs=8), model_trs(0.0, 11.28, -0.5))
    for k in range(8):
        ang = (k / 8.0) * math.pi * 2.0
        b.add("flame", make_cylinder_verts(0.18, 0.14, 0.22, segs=6), model_trs(math.cos(ang) * 2.1, 9.78, -0.5 + math.sin(ang) * 2.1))

    dome_small = [(1.92, 0.0), (1.80, 0.72), (1.38, 1.42), (0.76, 1.88), (0.04, 2.10)]
    for cx_d, cz_d, dmat in [(-4.4, -3.5, "terracotta"), (4.4, -3.5, "dome_copper"), (-4.4, 2.4, "dome_copper"), (4.4, 2.4, "terracotta")]:
        b.add("stucco_cream", make_cylinder_verts(2.02, 1.96, 0.88, segs=10), model_trs(cx_d, 6.10, cz_d))
        b.add(dmat, make_lathe_verts(dome_small, segs=12), model_trs(cx_d, 6.98, cz_d))
        for k in range(4):
            ang = (k / 4.0) * math.pi * 2.0 + math.pi * 0.25
            b.add("flame", make_cylinder_verts(0.13, 0.10, 0.18, segs=6), model_trs(cx_d + math.cos(ang) * 1.15, 8.22, cz_d + math.sin(ang) * 1.15))

    # Rear wood-fired hypocaust boiler room, open chimney & firewood stack + front courtyard ablution basin
    b.add("seawall", make_box_verts(3.4, 2.8, 2.2), model_trs(-5.0, 2.05, -6.5))
    b.add("seawall", make_box_verts(0.18, 1.15, 1.05), model_trs(-6.72, 1.25, -6.5), tint=(0.14, 0.12, 0.11))
    for ly_f in (0.78, 1.02):
        for lz_f in (-7.25, -6.95, -6.65):
            b.add("oak", make_cylinder_verts(0.11, 0.10, 1.25, segs=6), model_trs(-7.35, ly_f, lz_f, rz=-math.pi * 0.5))
    _add_open_mediterranean_chimney(b, -5.0, 3.45, -6.5, shaft_h=4.6, w=1.18, shaft_mat="seawall", cap_mat="terracotta")

    bx_a, bz_a = 5.6, 5.8
    for i in range(8):
        a0 = (i / 8.0) * math.pi * 2.0 + math.pi / 8.0
        b.add("marble", make_box_verts(0.95, 0.72, 0.24), model_trs(bx_a + math.sin(a0) * 1.12, 1.01, bz_a + math.cos(a0) * 1.12, ry=a0))
    b.add("paving", make_cylinder_verts(1.08, 1.08, 0.18, segs=8), model_trs(bx_a, 0.65, bz_a), tint=(0.45, 0.48, 0.52))
    return b.build_arrays()


def make_public_latrine_template() -> dict[str, np.ndarray]:
    """Roman/Athenian Vespasianae Public Latrines (13.2m x 11.4m): open-sky peristyle courtyard, privacy screen, carved marble bench stalls & flushing channel."""
    b = MaterialBuckets()
    w, d = 13.2, 11.4
    b.add("seawall", make_box_verts(w + 0.4, 8.5, d + 0.4, ao_bot=0.50, ao_top=0.86), model_trs(0.0, -4.25, 0.0))
    b.add("paving", make_box_verts(w + 0.5, 0.65, d + 0.5, ao_bot=0.72), model_trs(0.0, 0.325, 0.0))

    # Hollow 4-sided stone outer enclosure walls (height = 4.0m, y = 0.65..4.65)
    wh = 4.0
    b.add("seawall", make_box_verts(0.68, wh, d), model_trs(-w * 0.5 + 0.34, 0.65 + wh * 0.5, 0.0))
    b.add("seawall", make_box_verts(0.68, wh, d), model_trs(w * 0.5 - 0.34, 0.65 + wh * 0.5, 0.0))
    b.add("seawall", make_box_verts(w, wh, 0.68), model_trs(0.0, 0.65 + wh * 0.5, -d * 0.5 + 0.34))
    # Front wall split left/right around arched portal (x in [-1.15, +1.15] open!)
    b.add("seawall", make_box_verts(5.45, wh, 0.68), model_trs(-3.875, 0.65 + wh * 0.5, d * 0.5 - 0.34))
    b.add("seawall", make_box_verts(5.45, wh, 0.68), model_trs(3.875, 0.65 + wh * 0.5, d * 0.5 - 0.34))
    b.add("seawall", make_box_verts(2.5, 1.05, 0.68), model_trs(0.0, 4.125, d * 0.5 - 0.34))
    _add_arched_doorway(b, 0.0, 0.65, d * 0.5 - 0.12, w=1.9, h=2.95, door_mat="oak", frame_mat="marble", step=True)
    _add_wall_oil_lantern(b, -1.55, 2.85, d * 0.5 + 0.02)
    _add_wall_oil_lantern(b, 1.55, 2.85, d * 0.5 + 0.02)

    # Outer clerestory ventilation windows
    for sx in (-1.0, 1.0):
        for wz in (-3.2, 0.0, 3.2):
            _add_detailed_window(b, sx * (w * 0.5 + 0.01), 3.45, wz, rot_y=sx * math.pi * 0.5, w=0.95, h=0.88, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    for rx in (-3.4, 0.0, 3.4):
        _add_detailed_window(b, rx, 3.45, -d * 0.5 - 0.01, rot_y=math.pi, w=0.95, h=0.88, shutter_mat="oak", frame_mat="marble", ground_grille=True)

    # Interior staggered marble privacy baffle screen behind entrance (patron walkways clear on both sides!)
    b.add("marble", make_box_verts(3.4, 2.45, 0.42), model_trs(0.0, 1.875, 3.45))
    b.add("marble_dark", make_box_verts(3.6, 0.16, 0.52), model_trs(0.0, 3.16, 3.45))

    # Open-sky 8-column fluted peristyle framing central sunlit courtyard + 4 perimeter terracotta aisle roofs
    col_geo = make_fluted_doric_column(0.24, 0.19, 3.35, flutes=10)
    for cx_p, cz_p in [(-2.8, -2.0), (0.0, -2.0), (2.8, -2.0), (-2.8, 0.2), (2.8, 0.2), (-2.8, 2.2), (0.0, 2.2), (2.8, 2.2)]:
        b.add("marble_fluted", col_geo, model_trs(cx_p, 0.65, cz_p))
    # Marble architrave beams & inward-sloping terracotta roofs ONLY over outer stall aisles (center stays open sky!)
    b.add("marble", make_box_verts(6.2, 0.34, 0.48), model_trs(0.0, 4.17, -2.0))
    b.add("marble", make_box_verts(6.2, 0.34, 0.48), model_trs(0.0, 4.17, 2.2))
    b.add("marble", make_box_verts(0.48, 0.34, 4.6), model_trs(-2.8, 4.17, 0.1))
    b.add("marble", make_box_verts(0.48, 0.34, 4.6), model_trs(2.8, 4.17, 0.1))
    b.add("terracotta", make_box_verts(13.8, 0.24, 3.85), model_trs(0.0, 4.72, -3.90, rx=0.22))
    b.add("terracotta", make_box_verts(13.8, 0.24, 3.85), model_trs(0.0, 4.72, 3.95, rx=-0.22))
    b.add("terracotta", make_box_verts(4.1, 0.24, 5.2), model_trs(-4.65, 4.72, 0.05, rz=-0.22))
    b.add("terracotta", make_box_verts(4.1, 0.24, 5.2), model_trs(4.65, 4.72, 0.05, rz=0.22))

    # Continuous carved marble perimeter toilet benches + dark recessed keyhole seats + armrest dividers
    # West wall bench (x = -5.52, z in [-4.5, +4.2]) & East wall bench (x = +5.52)
    for sx in (-1.0, 1.0):
        b.add("marble", make_box_verts(0.84, 0.54, 8.7), model_trs(sx * 5.52, 0.92, -0.15))
        b.add("marble", make_box_verts(0.92, 0.10, 8.8), model_trs(sx * 5.52, 1.24, -0.15))
        for kz in (-3.6, -2.4, -1.2, 0.0, 1.2, 2.4, 3.6):
            b.add("marble_dark", make_box_verts(0.38, 0.04, 0.36), model_trs(sx * 5.42, 1.30, kz), tint=(0.14, 0.13, 0.12))
            if kz < 3.5:
                b.add("marble", make_box_verts(0.72, 0.42, 0.12), model_trs(sx * 5.54, 1.48, kz + 0.60))
    # North wall bench (z = -4.62, x in [-4.9, +4.9])
    b.add("marble", make_box_verts(9.8, 0.54, 0.84), model_trs(0.0, 0.92, -4.62))
    b.add("marble", make_box_verts(9.9, 0.10, 0.92), model_trs(0.0, 1.24, -4.62))
    for kx in (-3.6, -2.4, -1.2, 0.0, 1.2, 2.4, 3.6):
        b.add("marble_dark", make_box_verts(0.36, 0.04, 0.38), model_trs(kx, 1.30, -4.52), tint=(0.14, 0.13, 0.12))
        if kx < 3.5:
            b.add("marble", make_box_verts(0.12, 0.42, 0.72), model_trs(kx + 0.60, 1.48, -4.64))

    # Flushing channel stone curb edges + central marble handwashing louterion basin
    b.add("marble_dark", make_box_verts(0.18, 0.16, 8.2), model_trs(-4.52, 0.73, -0.10))
    b.add("marble_dark", make_box_verts(0.18, 0.16, 8.2), model_trs(4.52, 0.73, -0.10))
    b.add("marble_dark", make_box_verts(9.2, 0.16, 0.18), model_trs(0.0, 0.73, -3.62))
    b.add("marble_fluted", make_cylinder_verts(0.28, 0.22, 0.78, segs=12), model_trs(0.0, 0.65, 0.10))
    b.add("marble", make_cylinder_verts(0.92, 0.86, 0.34, segs=12), model_trs(0.0, 1.35, 0.10))
    return b.build_arrays()


def make_covered_bazaar_template() -> dict[str, np.ndarray]:
    """16th-century Athenian Covered Bazaar / Bedesten (18.0m x 13.6m): 6-domed stone market hall with bracketed shop awnings, cloth bolts & spice barrels."""
    b = MaterialBuckets()
    w, d = 18.0, 13.6
    b.add("seawall", make_box_verts(w + 0.5, 8.5, d + 0.5, ao_bot=0.52, ao_top=0.88), model_trs(0.0, -4.25, 0.0))
    b.add("paving", make_box_verts(w + 0.6, 0.65, d + 0.6, ao_bot=0.72), model_trs(0.0, 0.325, 0.0))

    # 3-bay vaulted cut-stone market hall + wide front arcade + side cargo arches
    b.add("seawall", make_arched_wall_verts(w - 0.4, 5.1, 0.85, 3, 3.2, 3.85), model_trs(0.0, 0.65, d * 0.5 - 0.65))
    b.add("seawall", make_box_verts(w - 0.8, 5.1, d - 1.6, ao_bot=0.70, ao_top=0.92), model_trs(0.0, 3.20, -0.5))
    b.add("marble", make_box_verts(w + 0.1, 0.42, d - 0.2), model_trs(0.0, 5.96, 0.0))

    _add_arched_doorway(b, 0.0, 0.65, d * 0.5 - 1.35, w=2.4, h=3.55, door_mat="oak", frame_mat="marble", step=True)
    for sx in (-1.0, 1.0):
        _add_arched_doorway(b, sx * (w * 0.5 - 0.38), 0.65, 0.0, rot_y=sx * math.pi * 0.5, w=1.9, h=3.20, door_mat="oak", frame_mat="marble", step=True)
        for wz in (-3.6, 3.4):
            _add_detailed_window(b, sx * (w * 0.5 - 0.38), 3.65, wz, rot_y=sx * math.pi * 0.5, w=1.15, h=1.65, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    for lx in (-2.6, 2.6):
        _add_wall_oil_lantern(b, lx, 3.05, d * 0.5 - 0.20)

    # Flanking front bazaar merchant booths with wall-bracketed crimson/cobalt awnings (zero blocking posts!)
    for sx, aw_mat, bolt_mat in [(-1.0, "cloth_crimson", "cloth_cobalt"), (1.0, "cloth_cobalt", "cloth_crimson")]:
        bx_s = sx * 5.7
        b.add(aw_mat, make_box_verts(4.6, 0.13, 1.95), model_trs(bx_s, 3.68, d * 0.5 + 0.55, rx=0.28))
        b.add("oak", make_box_verts(4.4, 0.10, 0.12), model_trs(bx_s, 3.28, d * 0.5 + 1.38))
        for off_x in (-1.9, 1.9):
            b.add("oak", _make_sculpted_tube_verts([
                (bx_s + off_x, 2.38, d * 0.5 - 0.22, 0.072),
                (bx_s + off_x, 2.84, d * 0.5 + 0.58, 0.066),
                (bx_s + off_x, 3.26, d * 0.5 + 1.36, 0.060),
            ], segs=6))
        # Display stall counter seated on stone plinth + folded cloth bolts & spice barrels
        b.add("seawall", make_box_verts(4.2, 0.65, 1.85), model_trs(bx_s, 0.325, d * 0.5 + 0.65))
        b.add("seawall", make_box_verts(4.2, 8.5, 1.85, ao_bot=0.52), model_trs(bx_s, -4.25, d * 0.5 + 0.65))
        b.add("oak", make_box_verts(3.2, 0.88, 0.96), model_trs(bx_s, 1.09, d * 0.5 + 0.65))
        for rx_b, rm_b in [(-0.85, bolt_mat), (-0.15, aw_mat), (0.55, "gold")]:
            b.add(rm_b, make_cylinder_verts(0.18, 0.18, 0.66, segs=8), model_trs(bx_s + rx_b, 1.66, d * 0.5 + 0.62, rz=math.pi * 0.5))
        b.add("oak", make_cylinder_verts(0.38, 0.36, 0.92, segs=10), model_trs(bx_s - sx * 1.9, 0.65, d * 0.5 + 0.68))

    # 6 vaulted Bedesten domes (3x2 grid) atop marble hall roof
    b_dome = [(2.15, 0.0), (2.02, 0.72), (1.56, 1.48), (0.85, 2.02), (0.04, 2.26)]
    for ix, cx_d in enumerate((-5.2, 0.0, 5.2)):
        for iz, cz_d in enumerate((-3.1, 2.8)):
            dmat = "dome_copper" if (ix + iz) % 2 == 0 else "terracotta"
            b.add("stucco_cream", make_cylinder_verts(2.28, 2.20, 1.05, segs=8), model_trs(cx_d, 6.17, cz_d))
            b.add(dmat, make_lathe_verts(b_dome, segs=14), model_trs(cx_d, 7.22, cz_d))
            b.add("gold", make_cylinder_verts(0.10, 0.025, 0.75, segs=6), model_trs(cx_d, 9.48, cz_d))
    return b.build_arrays()


def make_bakery_oven_template() -> dict[str, np.ndarray]:
    """Athenian Neighborhood Bakery / Artokopeia (11.6m x 10.2m): bread serving hatch with loaves, domed brick bread oven, millstone & woodpile."""
    b = MaterialBuckets()
    w, d = 11.6, 10.2
    b.add("seawall", make_box_verts(w + 0.4, 8.5, d + 0.4, ao_bot=0.52, ao_top=0.88), model_trs(0.0, -4.25, 0.0))
    b.add("seawall", make_box_verts(w + 0.5, 0.65, d + 0.5, ao_bot=0.70), model_trs(0.0, 0.325, 0.0))

    # Main 2-story warm ochre bakery house (x = -2.0, w = 7.2, d = 9.2)
    hx, hd = -2.0, 9.2
    b.add("seawall", make_box_verts(7.2, 3.6, hd, ao_bot=0.68), model_trs(hx, 2.45, -0.1))
    b.add("stucco_ochre", make_box_verts(6.9, 3.2, hd - 0.3, ao_bot=0.84), model_trs(hx, 5.85, -0.1))
    b.add("marble", make_box_verts(7.4, 0.28, hd + 0.2), model_trs(hx, 4.18, -0.1))
    b.add("terracotta", make_triangular_prism_verts(7.6, 2.35, hd + 0.5), model_trs(hx, 7.45, -0.1))

    # Clear bakery front door (-3.4) + wide bread counter window (-0.3) with golden loaves & flour sacks
    _add_arched_doorway(b, -3.4, 0.65, hd * 0.5 - 0.08, w=1.45, h=2.50, door_mat="oak", frame_mat="marble", step=True)
    _add_wall_oil_lantern(b, -4.75, 2.75, hd * 0.5 - 0.06)
    _add_detailed_window(b, -0.3, 2.45, hd * 0.5 - 0.08, w=1.75, h=1.35, shutter_mat="shutter_green", frame_mat="marble")
    b.add("oak", make_box_verts(2.05, 0.14, 0.78), model_trs(-0.3, 1.65, hd * 0.5 + 0.30))
    for lx_b in (-0.8, 0.2):
        b.add("gold", _make_uv_ellipsoid_verts(0.22, 0.12, 0.18, segs=8, rings=5), model_trs(-0.3 + lx_b, 1.78, hd * 0.5 + 0.32), tint=(0.88, 0.66, 0.30))
    for sx_f in (-1.35, -0.85):
        b.add("stucco_cream", _make_uv_ellipsoid_verts(0.30, 0.42, 0.28, segs=8, rings=5), model_trs(sx_f, 1.05, hd * 0.5 + 0.35))
    for wx in (-3.6, -0.4):
        _add_detailed_window(b, wx, 5.85, hd * 0.5 - 0.24, w=1.12, h=1.52, shutter_mat="shutter_green")
    _add_detailed_window(b, hx - 3.46, 5.85, -0.1, rot_y=-math.pi * 0.5, w=1.08, h=1.48, shutter_mat="shutter_green")

    # Right projecting domed terracotta brick bread oven + open brick flue + millstone + stacked firewood
    ox, oz = 3.55, 0.1
    b.add("seawall", make_box_verts(3.8, 1.25, 4.0), model_trs(ox, 1.275, oz))
    oven_pts = [(1.78, 0.0), (1.72, 0.55), (1.35, 1.15), (0.68, 1.55), (0.05, 1.72)]
    b.add("terracotta", make_lathe_verts(oven_pts, segs=14), model_trs(ox, 1.90, oz))
    b.add("seawall", make_box_verts(1.25, 1.05, 0.95), model_trs(ox, 2.38, oz + 1.55))
    b.add("flame", make_box_verts(0.76, 0.56, 0.24), model_trs(ox, 2.20, oz + 1.95))
    _add_open_mediterranean_chimney(b, ox, 3.20, oz - 0.5, shaft_h=3.1, w=0.92, shaft_mat="seawall", cap_mat="terracotta")
    b.add("marble_dark", make_cylinder_verts(0.76, 0.72, 0.42, segs=12), model_trs(ox - 0.3, 0.65, 3.2))
    for ly_s in (0.78, 1.00, 1.22):
        for lx_s in (-0.38, -0.12, 0.14, 0.40):
            b.add("oak", make_cylinder_verts(0.11, 0.10, 1.15, segs=6), model_trs(ox + 0.95 + lx_s, ly_s, 2.85, rx=math.pi * 0.5))
    return b.build_arrays()


def make_blacksmith_forge_template() -> dict[str, np.ndarray]:
    """16th-century Athenian Blacksmith Forge & Bronze Foundry (12.4m x 10.2m): stone smithy, open hearth forge canopy, horn anvil & quenching trough."""
    b = MaterialBuckets()
    w, d = 12.4, 10.2
    b.add("seawall", make_box_verts(w + 0.4, 8.5, d + 0.4, ao_bot=0.50, ao_top=0.86), model_trs(0.0, -4.25, 0.0))
    b.add("seawall", make_box_verts(w + 0.5, 0.65, d + 0.5, ao_bot=0.70), model_trs(0.0, 0.325, 0.0))

    # Left enclosed stone workshop (x = -3.1, w = 5.6, d = 9.2)
    wx_c, wd = -3.1, 9.2
    b.add("seawall", make_box_verts(5.6, 3.8, wd, ao_bot=0.68), model_trs(wx_c, 2.55, -0.1))
    b.add("stucco_aged", make_box_verts(5.3, 2.9, wd - 0.3), model_trs(wx_c, 5.90, -0.1))
    b.add("roof_slate", make_triangular_prism_verts(5.9, 2.1, wd + 0.4), model_trs(wx_c, 7.35, -0.1))
    _add_arched_doorway(b, wx_c, 0.65, wd * 0.5 - 0.08, w=1.50, h=2.55, door_mat="oak", frame_mat="marble_dark", step=True)
    _add_wall_oil_lantern(b, wx_c - 1.55, 2.75, wd * 0.5 - 0.06)
    _add_detailed_window(b, wx_c, 5.90, wd * 0.5 - 0.24, w=1.10, h=1.42, shutter_mat="oak", frame_mat="marble_dark")
    _add_detailed_window(b, wx_c - 2.82, 2.55, -0.1, rot_y=-math.pi * 0.5, w=0.98, h=1.28, shutter_mat="oak", frame_mat="marble_dark", ground_grille=True)

    # Right open-sided timber & tile forge canopy (posts grounded at marble plinths, stopping under oak eaves beam!)
    b.add("terracotta", make_box_verts(6.2, 0.22, 8.9), model_trs(2.85, 4.18, -0.1, rz=-0.16))
    b.add("oak", make_box_verts(0.18, 0.18, 8.7), model_trs(5.55, 3.65, -0.1))
    for pz_c in (-4.0, 3.8):
        b.add("marble_dark", make_box_verts(0.36, 0.16, 0.36), model_trs(5.55, 0.73, pz_c))
        b.add("oak", make_box_verts(0.22, 2.80, 0.22), model_trs(5.55, 2.21, pz_c))

    # Rear masonry forge furnace hearth & chimney passing cleanly through roof
    b.add("seawall", make_box_verts(2.6, 1.15, 2.0), model_trs(2.8, 1.225, -2.5))
    b.add("seawall", make_box_verts(2.2, 1.35, 1.7), model_trs(2.8, 2.45, -2.5))
    b.add("flame", make_box_verts(0.85, 0.42, 0.55), model_trs(2.8, 1.78, -1.78))
    _add_open_mediterranean_chimney(b, 2.8, 3.12, -2.5, shaft_h=3.65, w=1.08, shaft_mat="seawall", cap_mat="roof_slate")

    # Iron horn anvil on oak stump block + stone quenching water trough + bronze spear/shield rack
    b.add("oak", make_cylinder_verts(0.34, 0.36, 0.68, segs=10), model_trs(2.5, 0.65, 0.85))
    b.add("iron", make_box_verts(0.54, 0.34, 0.30), model_trs(2.5, 1.50, 0.85))
    b.add("iron", make_cylinder_verts(0.11, 0.02, 0.38, segs=8), model_trs(2.77, 1.55, 0.85, rz=-math.pi * 0.5))
    for side_q in (-1.0, 1.0):
        b.add("marble_dark", make_box_verts(1.45, 0.62, 0.16), model_trs(4.2, 0.96, 2.1 + side_q * 0.36))
        b.add("marble_dark", make_box_verts(0.16, 0.62, 0.88), model_trs(4.2 + side_q * 0.64, 0.96, 2.1))
    b.add("oak", make_box_verts(0.24, 1.75, 1.65), model_trs(-0.18, 1.52, 1.1))
    for sp_z in (0.65, 1.10, 1.55):
        b.add("bronze", make_cylinder_verts(0.032, 0.025, 1.95, segs=6), model_trs(0.0, 0.68, sp_z, rz=0.14))
    return b.build_arrays()


def make_pottery_kiln_template() -> dict[str, np.ndarray]:
    """Kerameikos Potters' Workshop & Beehive Kiln (12.2m x 10.4m): stone workshop, conical terracotta kiln & amphora drying racks."""
    b = MaterialBuckets()
    w, d = 12.2, 10.4
    b.add("seawall", make_box_verts(w + 0.4, 8.5, d + 0.4, ao_bot=0.52, ao_top=0.88), model_trs(0.0, -4.25, 0.0))
    b.add("paving", make_box_verts(w + 0.5, 0.65, d + 0.5, ao_bot=0.70), model_trs(0.0, 0.325, 0.0))

    # Left weathered Plaka stone pottery workshop
    px_c, pd = -2.8, 9.2
    b.add("seawall", make_box_verts(5.8, 3.7, pd, ao_bot=0.68), model_trs(px_c, 2.50, -0.1))
    b.add("stucco_aged", make_box_verts(5.5, 2.8, pd - 0.3), model_trs(px_c, 5.75, -0.1))
    b.add("roof_aged", make_triangular_prism_verts(6.1, 2.1, pd + 0.4), model_trs(px_c, 7.15, -0.1))
    _add_arched_doorway(b, px_c, 0.65, pd * 0.5 - 0.08, w=1.45, h=2.45, door_mat="oak", frame_mat="marble_dark", step=True)
    _add_wall_oil_lantern(b, px_c - 1.50, 2.75, pd * 0.5 - 0.06)
    _add_detailed_window(b, px_c, 5.75, pd * 0.5 - 0.24, w=1.10, h=1.42, shutter_mat="shutter_blue", frame_mat="marble_dark")
    _add_open_mediterranean_chimney(b, px_c - 1.4, 7.25, -1.6, shaft_h=2.0, w=0.84, shaft_mat="seawall", cap_mat="roof_aged")

    # Right open drying court: conical terracotta beehive kiln + firebox arch + stacked drying racks of amphorae
    kx, kz = 3.25, -1.8
    kiln_pts = [(1.88, 0.0), (1.82, 1.05), (1.42, 2.25), (0.86, 3.35), (0.48, 4.10), (0.56, 4.35)]
    b.add("terracotta", make_lathe_verts(kiln_pts, segs=16), model_trs(kx, 0.65, kz))
    b.add("seawall", make_box_verts(1.25, 1.15, 0.95), model_trs(kx, 1.225, kz + 1.65))
    b.add("flame", make_box_verts(0.68, 0.58, 0.20), model_trs(kx, 1.05, kz + 2.06))

    amph = make_lathe_verts([(0.12, 0.0), (0.28, 0.34), (0.25, 0.68), (0.11, 0.86), (0.16, 0.94)], segs=10)
    b.add("oak", make_box_verts(2.6, 0.10, 0.72), model_trs(3.2, 1.55, 2.4))
    b.add("oak", make_box_verts(2.6, 0.10, 0.72), model_trs(3.2, 2.45, 2.4))
    for rx_p in (2.05, 4.35):
        b.add("oak", make_box_verts(0.14, 1.95, 0.64), model_trs(rx_p, 1.625, 2.4))
    for ax_p in (2.45, 3.20, 3.95):
        b.add("terracotta", amph, model_trs(ax_p, 1.60, 2.4, sx=0.72, sy=0.72, sz=0.72))
        b.add("terracotta", amph, model_trs(ax_p, 2.50, 2.4, sx=0.66, sy=0.66, sz=0.66))
    b.add("terracotta", amph, model_trs(5.2, 0.65, 1.4, sx=1.1, sy=1.1, sz=1.1))
    b.add("terracotta", amph, model_trs(5.2, 0.65, 2.6, sx=0.95, sy=0.95, sz=0.95))
    return b.build_arrays()


def make_palaestra_gymnasium_template() -> dict[str, np.ndarray]:
    """Classical Athenian Gymnasium / Palaestra (22.0m x 18.0m): Doric colonnade surrounding open sand wrestling arena & marble louterion basin."""
    b = MaterialBuckets()
    w, d = 22.0, 18.0
    b.add("seawall", make_box_verts(w + 0.5, 8.5, d + 0.5, ao_bot=0.50, ao_top=0.88), model_trs(0.0, -4.25, 0.0))
    b.add("marble", make_box_verts(w + 0.6, 0.75, d + 0.6, ao_bot=0.72), model_trs(0.0, 0.375, 0.0))
    # Sunlit central wrestling sand arena inside peristyle
    b.add("paving", make_box_verts(11.4, 0.08, 8.8), model_trs(0.0, 0.79, 0.0), tint=(1.08, 0.94, 0.72))

    # Perimeter enclosed stone lecture & dressing wings + front arched entrance propylon
    b.add("seawall", make_box_verts(w - 0.6, 4.4, 3.4), model_trs(0.0, 2.95, -d * 0.5 + 1.8))
    b.add("seawall", make_box_verts(3.4, 4.4, d - 3.6), model_trs(-w * 0.5 + 1.8, 2.95, 0.0))
    b.add("seawall", make_box_verts(3.4, 4.4, d - 3.6), model_trs(w * 0.5 - 1.8, 2.95, 0.0))
    # Front wall flanking grand entrance portal
    b.add("seawall", make_box_verts(8.8, 4.4, 2.6), model_trs(-6.2, 2.95, d * 0.5 - 1.4))
    b.add("seawall", make_box_verts(8.8, 4.4, 2.6), model_trs(6.2, 2.95, d * 0.5 - 1.4))
    b.add("marble", make_box_verts(4.2, 1.15, 2.6), model_trs(0.0, 4.58, d * 0.5 - 1.4))
    _add_arched_doorway(b, 0.0, 0.75, d * 0.5 - 0.12, w=2.5, h=3.45, door_mat="oak", frame_mat="marble", step=True)
    for lx in (-2.0, 2.0):
        _add_wall_oil_lantern(b, lx, 3.15, d * 0.5 - 0.08)

    # Outer & inner grilled windows
    for sx in (-1.0, 1.0):
        for wz in (-4.4, 0.0, 4.4):
            _add_detailed_window(b, sx * (w * 0.5 - 0.12), 3.2, wz, rot_y=sx * math.pi * 0.5, w=1.15, h=1.55, shutter_mat="oak", frame_mat="marble", ground_grille=True)
    for rx in (-6.0, 0.0, 6.0):
        _add_detailed_window(b, rx, 3.2, -d * 0.5 + 0.12, rot_y=math.pi, w=1.15, h=1.55, shutter_mat="oak", frame_mat="marble", ground_grille=True)

    # Continuous inward Doric peristyle colonnade + marble architraves + perimeter pitched portico roofs
    col_geo = make_fluted_doric_column(0.30, 0.24, 4.15, flutes=12)
    for cx_p in (-5.6, -2.8, 0.0, 2.8, 5.6):
        b.add("marble_fluted", col_geo, model_trs(cx_p, 0.75, -4.4))
        if abs(cx_p) > 0.5:
            b.add("marble_fluted", col_geo, model_trs(cx_p, 0.75, 4.4))
    for cz_p in (-2.2, 0.0, 2.2):
        b.add("marble_fluted", col_geo, model_trs(-5.6, 0.75, cz_p))
        b.add("marble_fluted", col_geo, model_trs(5.6, 0.75, cz_p))

    b.add("marble", make_box_verts(12.2, 0.45, 0.65), model_trs(0.0, 5.12, -4.4))
    b.add("marble", make_box_verts(12.2, 0.45, 0.65), model_trs(0.0, 5.12, 4.4))
    b.add("marble", make_box_verts(0.65, 0.45, 9.4), model_trs(-5.6, 5.12, 0.0))
    b.add("marble", make_box_verts(0.65, 0.45, 9.4), model_trs(5.6, 5.12, 0.0))

    b.add("terracotta", make_box_verts(w + 0.8, 0.30, 5.2), model_trs(0.0, 5.55, -6.5, rx=0.16))
    b.add("terracotta", make_box_verts(w + 0.8, 0.30, 5.2), model_trs(0.0, 5.55, 6.5, rx=-0.16))
    b.add("terracotta", make_box_verts(5.6, 0.30, 9.0), model_trs(-8.2, 5.55, 0.0, rz=-0.16))
    b.add("terracotta", make_box_verts(5.6, 0.30, 9.0), model_trs(8.2, 5.55, 0.0, rz=0.16))

    # Central athlete's marble louterion basin
    b.add("marble_fluted", make_cylinder_verts(0.34, 0.26, 0.85, segs=12), model_trs(0.0, 0.79, 0.0))
    b.add("marble", make_cylinder_verts(1.25, 1.15, 0.36, segs=14), model_trs(0.0, 1.58, 0.0))
    return b.build_arrays()


def make_caravanserai_inn_template() -> dict[str, np.ndarray]:
    """16th-century Merchant Caravanserai / Khan (19.0m x 16.0m): vaulted carriage gate, 2-story galleried courtyard, horse watering trough & guest rooms."""
    b = MaterialBuckets()
    w, d = 19.0, 16.0
    b.add("seawall", make_box_verts(w + 0.5, 8.5, d + 0.5, ao_bot=0.52, ao_top=0.88), model_trs(0.0, -4.25, 0.0))
    b.add("paving", make_box_verts(w + 0.6, 0.65, d + 0.6, ao_bot=0.72), model_trs(0.0, 0.325, 0.0))

    # 2-story O-shaped enclosed stone & ochre inn wings framing a central 9m x 7.2m merchant court
    # North rear wing + West & East side wings
    b.add("seawall", make_box_verts(w - 0.4, 3.6, 4.4), model_trs(0.0, 2.45, -5.6))
    b.add("stucco_ochre", make_box_verts(w - 0.6, 3.2, 4.2), model_trs(0.0, 5.85, -5.6))
    b.add("terracotta", make_triangular_prism_verts(4.8, 1.8, w + 0.4), model_trs(0.0, 7.45, -5.6, ry=math.pi * 0.5))
    for sx in (-1.0, 1.0):
        b.add("seawall", make_box_verts(4.6, 3.6, 7.2), model_trs(sx * 7.0, 2.45, 0.2))
        b.add("stucco_ochre", make_box_verts(4.4, 3.2, 7.2), model_trs(sx * 7.0, 5.85, 0.2))
        b.add("terracotta", make_triangular_prism_verts(5.0, 1.8, 7.8), model_trs(sx * 7.0, 7.45, 0.2))
        for wz in (-2.2, 0.2, 2.6):
            _add_detailed_window(b, sx * 9.32, 5.85, wz, rot_y=sx * math.pi * 0.5, w=1.08, h=1.48, shutter_mat="shutter_green")
            _add_detailed_window(b, sx * 9.32, 2.45, wz, rot_y=sx * math.pi * 0.5, w=0.92, h=1.22, shutter_mat="oak", ground_grille=True)

    # South front facade split left/right around wide arched carriage gateway (+Z, x in [-1.8, +1.8] open!)
    for sx in (-1.0, 1.0):
        b.add("seawall", make_box_verts(7.6, 3.6, 4.0), model_trs(sx * 5.5, 2.45, 5.8))
        b.add("stucco_ochre", make_box_verts(7.6, 3.2, 3.8), model_trs(sx * 5.5, 5.85, 5.8))
        _add_detailed_window(b, sx * 5.5, 5.85, 7.72, w=1.18, h=1.55, shutter_mat="shutter_green")
    b.add("stucco_ochre", make_box_verts(4.2, 3.2, 3.8), model_trs(0.0, 5.85, 5.8))
    b.add("terracotta", make_triangular_prism_verts(4.5, 1.8, w + 0.4), model_trs(0.0, 7.45, 5.8, ry=math.pi * 0.5))
    _add_arched_doorway(b, 0.0, 0.65, 7.82, w=3.1, h=3.55, door_mat="oak", frame_mat="marble", step=True)
    for lx in (-2.35, 2.35):
        _add_wall_oil_lantern(b, lx, 3.10, 7.82)
    _add_open_mediterranean_chimney(b, -6.4, 7.6, -5.6, shaft_h=2.0, w=0.92, shaft_mat="seawall", cap_mat="terracotta")
    _add_open_mediterranean_chimney(b, 6.4, 7.6, 5.8, shaft_h=2.0, w=0.92, shaft_mat="seawall", cap_mat="terracotta")

    # Inner courtyard oak gallery balcony + central stone horse watering trough
    b.add("oak", make_box_verts(9.4, 0.16, 1.15), model_trs(0.0, 4.25, -2.85))
    b.add("oak", make_box_verts(9.4, 0.12, 0.12), model_trs(0.0, 5.15, -2.30))
    for bx_g in range(-4, 5):
        b.add("oak", make_box_verts(0.10, 0.86, 0.10), model_trs(bx_g * 1.0, 4.70, -2.30))
    b.add("seawall", make_box_verts(2.8, 0.62, 0.18), model_trs(0.0, 0.96, -0.15))
    b.add("seawall", make_box_verts(2.8, 0.62, 0.18), model_trs(0.0, 0.96, -1.15))
    b.add("seawall", make_box_verts(0.18, 0.62, 1.18), model_trs(-1.31, 0.96, -0.65))
    b.add("seawall", make_box_verts(0.18, 0.62, 1.18), model_trs(1.31, 0.96, -0.65))
    return b.build_arrays()


def make_oil_street_lantern_template() -> dict[str, np.ndarray]:
    """16th-century forged wrought-iron swan-neck street lamp with hammered bronze olive-oil bowl, hex iron cage & glowing oil wick flame."""
    b = MaterialBuckets()
    # Octagonal stone plinth + lathe wrought-iron tapered shaft with decorative collars
    b.add("marble_dark", make_cylinder_verts(0.36, 0.30, 0.68, segs=8), model_trs(0.0, 0.0, 0.0))
    b.add("iron", make_lathe_verts([
        (0.22, 0.68), (0.14, 0.90), (0.11, 2.20), (0.14, 2.30),
        (0.09, 2.40), (0.075, 3.85), (0.12, 3.95), (0.06, 4.10),
    ], segs=10))
    # Graceful S-curved wrought-iron swan-neck bracket arm extending +0.92m in +Z over roadway + scroll brace
    b.add("iron", _make_sculpted_tube_verts([
        (0.0, 4.02, 0.0, 0.055),
        (0.0, 4.46, 0.14, 0.045),
        (0.0, 4.68, 0.48, 0.040),
        (0.0, 4.58, 0.84, 0.036),
        (0.0, 4.38, 0.94, 0.032),
    ], segs=8))
    b.add("iron", _make_sculpted_tube_verts([
        (0.0, 3.45, 0.05, 0.024),
        (0.0, 3.82, 0.34, 0.022),
        (0.0, 4.42, 0.58, 0.022),
    ], segs=6))

    # Suspended hexagonal wrought-iron cage + hammered bronze olive-oil bowl + flickering teardrop flame + pagoda hood
    lx, lz = 0.0, 0.94
    b.add("bronze", make_lathe_verts([
        (0.06, 3.56), (0.20, 3.64), (0.22, 3.74), (0.10, 3.76),
    ], segs=12), model_trs(lx, 0.0, lz))
    b.add("flame", make_lathe_verts([
        (0.015, 3.74), (0.095, 3.84), (0.075, 3.96), (0.012, 4.07),
    ], segs=10), model_trs(lx, 0.0, lz))
    b.add("iron", make_cylinder_verts(0.24, 0.24, 0.04, segs=6), model_trs(lx, 3.73, lz))
    b.add("iron", make_cylinder_verts(0.27, 0.27, 0.04, segs=6), model_trs(lx, 4.10, lz))
    for i in range(6):
        ang = (i / 6.0) * math.pi * 2.0
        b.add("iron", make_cylinder_verts(0.018, 0.018, 0.42, segs=5), model_trs(lx + math.cos(ang) * 0.22, 3.73, lz + math.sin(ang) * 0.22))
    b.add("bronze", make_cylinder_verts(0.32, 0.08, 0.22, segs=6), model_trs(lx, 4.14, lz))
    b.add("iron", make_cylinder_verts(0.08, 0.02, 0.14, segs=6), model_trs(lx, 4.35, lz))
    return b.build_arrays()


def make_wooden_cart_template() -> dict[str, np.ndarray]:
    """Two-wheeled 16th-century Mediterranean oak merchant handcart loaded with terracotta olive-oil amphorae & linen sacks."""
    b = MaterialBuckets()
    # Axle & two 8-spoked wooden wheels with forged iron tire rims
    b.add("oak", make_cylinder_verts(0.08, 0.08, 1.95, segs=8), model_trs(-0.975, 0.58, 0.0, rz=-math.pi * 0.5))
    for sx in (-0.90, 0.90):
        b.add("iron", make_cylinder_verts(0.58, 0.58, 0.10, segs=16), model_trs(sx - 0.05, 0.58, 0.0, rz=-math.pi * 0.5))
        b.add("oak", make_cylinder_verts(0.14, 0.14, 0.14, segs=10), model_trs(sx - 0.07, 0.58, 0.0, rz=-math.pi * 0.5))
        for i in range(4):
            ang = (i / 4.0) * math.pi
            b.add("oak", make_box_verts(0.06, 1.08, 0.07), model_trs(sx, 0.58, 0.0, rx=ang))
    # Slatted oak cargo bed, side rails & pull shafts
    b.add("oak", make_box_verts(1.48, 0.12, 2.35), model_trs(0.0, 0.66, -0.05))
    for sx in (-0.70, 0.70):
        b.add("oak", make_box_verts(0.08, 0.55, 2.35), model_trs(sx, 0.98, -0.05))
        b.add("oak", make_box_verts(0.08, 0.09, 1.55), model_trs(sx * 0.72, 0.58, 1.80, rx=0.16))
    b.add("oak", make_box_verts(1.48, 0.55, 0.08), model_trs(0.0, 0.98, -1.18))
    # Loaded amphorae & merchant cargo sacks
    amph = make_lathe_verts([(0.12, 0.0), (0.30, 0.35), (0.26, 0.72), (0.11, 0.90), (0.16, 0.98)], segs=10)
    b.add("terracotta", amph, model_trs(-0.28, 0.72, -0.45, rz=0.06))
    b.add("terracotta", amph, model_trs(0.32, 0.72, -0.50, rx=-0.05))
    b.add("stucco_cream", _make_uv_ellipsoid_verts(0.38, 0.28, 0.46, segs=10, rings=6), model_trs(0.02, 0.95, 0.38))
    return b.build_arrays()


def make_stone_well_template() -> dict[str, np.ndarray]:
    """Traditional hollow open-mouth Athenian stone courtyard/street well with visible deep shaft, coping ring, iron pulley & oak bucket."""
    b = MaterialBuckets()
    # Exterior stepped marble plinth ring + hollow dark wet stone well floor at y = 0.14m
    for i in range(12):
        ang = (i / 12.0) * math.pi * 2.0
        ry_s = -ang + math.pi * 0.5
        b.add("marble_dark", make_box_verts(0.74, 0.18, 0.42),
              model_trs(math.cos(ang) * 1.16, 0.09, math.sin(ang) * 1.16, ry=ry_s))
        # Hollow 12-sided stone well cylinder wall (inner opening ~1.48m diameter down to deep water!)
        b.add("seawall", make_box_verts(0.54, 0.96, 0.30),
              model_trs(math.cos(ang) * 0.89, 0.66, math.sin(ang) * 0.89, ry=ry_s))
        # Carved marble coping capstones crowning open rim
        b.add("marble", make_box_verts(0.62, 0.18, 0.38),
              model_trs(math.cos(ang) * 0.91, 1.22, math.sin(ang) * 0.91, ry=ry_s))
    # Deep shadowed wet masonry shaft floor below water surface (y=0.14m) + wet inner dark stone rim collar
    b.add("seawall", make_cylinder_verts(0.84, 0.84, 0.14, segs=14), model_trs(0.0, 0.02, 0.0), tint=(0.24, 0.27, 0.29))
    # Forged iron pulley arch, pulley sheave wheel, visible braided hemp rope & hanging oak bucket
    b.add("iron", _make_sculpted_tube_verts([
        (-0.96, 1.30, 0.0, 0.044), (-0.86, 2.25, 0.0, 0.038),
        (0.0, 2.68, 0.0, 0.038), (0.86, 2.25, 0.0, 0.038), (0.96, 1.30, 0.0, 0.044),
    ], segs=7))
    b.add("iron", make_cylinder_verts(0.14, 0.14, 0.08, segs=10), model_trs(-0.04, 2.52, 0.0, rz=-math.pi * 0.5))
    # Bucket oak staves + forged iron rim hoops + arched iron bail handle + visible thick hemp rope
    b.add("oak", make_cylinder_verts(0.17, 0.21, 0.34, segs=10), model_trs(0.0, 1.44, 0.0))
    b.add("iron", make_cylinder_verts(0.215, 0.215, 0.04, segs=10), model_trs(0.0, 1.74, 0.0))
    b.add("iron", _make_sculpted_tube_verts([
        (-0.19, 1.77, 0.0, 0.018), (-0.11, 1.91, 0.0, 0.018), (0.0, 1.95, 0.0, 0.022),
        (0.11, 1.91, 0.0, 0.018), (0.19, 1.77, 0.0, 0.018),
    ], segs=6))
    _add_straight_rope(b, (0.0, 2.52, 0.0), (0.0, 1.93, 0.0), radius=0.036)
    _add_catenary_rope(b, (0.08, 2.52, 0.0), (0.82, 1.31, 0.06), sag=0.14, radius=0.032, steps=5)
    _add_coiled_rope(b, 0.72, 1.31, 0.52, outer_r=0.22, tube_r=0.026, turns=2.2)
    b.add("terracotta", make_lathe_verts([(0.12, 0.0), (0.28, 0.28), (0.22, 0.58), (0.10, 0.72), (0.14, 0.78)], segs=10), model_trs(1.22, 0.18, 0.55))
    return b.build_arrays()


def make_amphora_barrel_cluster_template() -> dict[str, np.ndarray]:
    """Age of Discovery Mediterranean commerce prop cluster: olive-oil terracotta pithoi, hooped oak wine barrel & timber crate."""
    b = MaterialBuckets()
    pithos = make_lathe_verts([(0.20, 0.0), (0.44, 0.42), (0.40, 0.88), (0.18, 1.10), (0.25, 1.20)], segs=12)
    b.add("terracotta", pithos, model_trs(-0.62, 0.0, -0.25))
    b.add("terracotta", make_lathe_verts([(0.12, 0.0), (0.28, 0.32), (0.24, 0.68), (0.10, 0.86), (0.15, 0.94)], segs=10), model_trs(-0.18, 0.0, 0.48))
    # Hooped oak barrel
    b.add("oak", make_lathe_verts([(0.34, 0.0), (0.42, 0.28), (0.44, 0.54), (0.42, 0.80), (0.34, 1.06)], segs=12), model_trs(0.58, 0.0, -0.18))
    for hy in (0.14, 0.54, 0.92):
        b.add("iron", make_cylinder_verts(0.45 if hy == 0.54 else 0.41, 0.45 if hy == 0.54 else 0.41, 0.05, segs=12), model_trs(0.58, hy, -0.18))
    # Banded wooden trade crate
    b.add("oak", make_box_verts(0.92, 0.72, 0.78), model_trs(0.48, 0.36, 0.65, ry=0.22))
    return b.build_arrays()


def make_classical_tripod_brazier_template() -> dict[str, np.ndarray]:
    """
    Historically authentic Classical & Age-of-Discovery cast-bronze tripod fire brazier
    grounded on a deep carved stone altar pedestal with charred olive-wood logs & glowing embers.
    (Flames & smoke are rendered separately via the animated volumetric FIRE shader.)
    """
    b = MaterialBuckets()
    # Grounded carved stone altar pedestal (sunk -2.2m below y=0 so sloped stair cheeks never float)
    b.add("marble_dark", make_box_verts(1.75, 2.55, 1.75, ao_bot=0.45), model_trs(0.0, -0.925, 0.0))
    b.add("marble", make_box_verts(1.48, 0.95, 1.48, ao_bot=0.68), model_trs(0.0, 0.825, 0.0))
    b.add("marble", make_box_verts(1.72, 0.35, 1.72, ao_bot=0.72), model_trs(0.0, 1.475, 0.0))

    # Central forged-iron support column & flared spider beneath bowl
    b.add("iron", make_lathe_verts([
        (0.24, 1.65), (0.14, 1.78), (0.09, 2.55), (0.22, 2.72), (0.05, 2.74),
    ], segs=10))

    # Three sculpted bronze tripod legs with lion-claw feet & upper ring mounts
    for k in range(3):
        ang = (k / 3.0) * math.pi * 2.0 + math.pi * 0.16
        c, s = math.cos(ang), math.sin(ang)
        b.add("bronze", _make_sculpted_tube_verts([
            (c * 0.56, 1.65, s * 0.56, 0.095),
            (c * 0.48, 1.82, s * 0.48, 0.068),
            (c * 0.40, 2.22, s * 0.40, 0.056),
            (c * 0.45, 2.66, s * 0.45, 0.058),
            (c * 0.62, 2.98, s * 0.62, 0.065),
        ], segs=8))
        # Cast-bronze carry ring handle attached to outer rim
        hx, hz = c * 0.82, s * 0.82
        tx, tz = -s, c
        ring_pts = []
        for ri in range(13):
            ra = (ri / 12.0) * math.pi * 2.0
            rx_o = math.cos(ra) * 0.14
            ry_o = math.sin(ra) * 0.14
            ring_pts.append((hx + tx * rx_o, 3.04 + ry_o, hz + tz * rx_o, 0.022))
        b.add("bronze", _make_sculpted_tube_verts(ring_pts, segs=6))

    # Two horizontal bronze tie-rings bracing the 3 tripod legs
    for ry_h, rr_h in [(2.05, 0.42), (2.62, 0.44)]:
        hoop = [
            (math.cos((hi / 14.0) * math.pi * 2.0) * rr_h, ry_h, math.sin((hi / 14.0) * math.pi * 2.0) * rr_h, 0.032)
            for hi in range(15)
        ]
        b.add("bronze", _make_sculpted_tube_verts(hoop, segs=6))

    # Hammered hollow cast-bronze fire cauldron (outer convex belly + curled lip + inner soot cavity)
    b.add("bronze", make_lathe_verts([
        (0.01, 2.68), (0.36, 2.74), (0.64, 2.94), (0.78, 3.16), (0.83, 3.24),
        (0.76, 3.28), (0.68, 3.24), (0.58, 3.06), (0.28, 2.96), (0.01, 2.95),
    ], segs=18))

    # Hot glowing charcoal ember mound + crossed charred olive-wood logs inside cauldron
    b.add("flame", _make_uv_ellipsoid_verts(0.46, 0.10, 0.46, segs=12, rings=6),
          model_trs(0.0, 3.06, 0.0), tint=(0.85, 0.30, 0.06))
    for li, (la, l_off, ltilt) in enumerate([
        (0.25, -0.14, 0.22), (1.35, 0.12, 0.28), (2.40, -0.10, 0.25),
        (-0.85, 0.14, 0.30), (0.75, 0.02, 0.36),
    ]):
        lx = math.cos(la + math.pi * 0.5) * l_off
        lz = math.sin(la + math.pi * 0.5) * l_off
        b.add("bark", make_cylinder_verts(0.072, 0.058, 0.86, segs=7),
              model_trs(lx, 3.08 + li * 0.035, lz, ry=la, rx=math.pi * 0.5 - ltilt) @ model_trs(0.0, -0.43, 0.0),
              tint=(0.22, 0.16, 0.12))
    return b.build_arrays()


def make_water_disk_verts(
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    speed: float = 2.6,
    depth_flag: float = 0.0,
    segs: int = 24,
) -> np.ndarray:
    """Animated circular/octagonal water surface disk for FOUNTAIN_VERT/FOUNTAIN_FRAG (mode=0)."""
    rows = []
    c_pt = [cx, cy, cz, 0.0, 1.0, 0.0, 0.5, 0.5, 0.0, speed, depth_flag]
    for i in range(segs):
        a0 = (i / segs) * math.pi * 2.0
        a1 = ((i + 1) / segs) * math.pi * 2.0
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        p0 = [cx + c0 * radius, cy, cz + s0 * radius, 0.0, 1.0, 0.0, 0.5 + 0.5 * c0, 0.5 + 0.5 * s0, 0.0, speed, depth_flag]
        p1 = [cx + c1 * radius, cy, cz + s1 * radius, 0.0, 1.0, 0.0, 0.5 + 0.5 * c1, 0.5 + 0.5 * s1, 0.0, speed, depth_flag]
        rows.extend([c_pt, p0, p1])
    return np.array(rows, dtype=np.float32)


def make_water_rect_verts(
    cx: float,
    cy: float,
    cz: float,
    w: float,
    d: float,
    ry: float = 0.0,
    speed: float = 2.4,
    depth_flag: float = 0.0,
) -> np.ndarray:
    """Animated rectangular water channel/trough surface for FOUNTAIN_VERT/FOUNTAIN_FRAG (mode=0)."""
    hw, hd = w * 0.5, d * 0.5
    c_r, s_r = math.cos(ry), math.sin(ry)

    def _pt(lx: float, lz: float, u: float, v: float):
        wx = cx + lx * c_r + lz * s_r
        wz = cz - lx * s_r + lz * c_r
        return [wx, cy, wz, 0.0, 1.0, 0.0, u, v, 0.0, speed, depth_flag]

    v00 = _pt(-hw, -hd, 0.0, 0.0)
    v10 = _pt(hw, -hd, 1.0, 0.0)
    v11 = _pt(hw, hd, 1.0, 1.0)
    v01 = _pt(-hw, hd, 0.0, 1.0)
    return np.array([v00, v01, v11, v00, v11, v10], dtype=np.float32)


def make_water_jet_tube_verts(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    apex_y: float,
    r0: float = 0.055,
    r1: float = 0.095,
    speed: float = 3.2,
    phase: float = 0.0,
    segs_t: int = 14,
    segs_r: int = 6,
) -> np.ndarray:
    """Smooth silky parabolic fountain water arc tube for FOUNTAIN_VERT/FOUNTAIN_FRAG (mode=1)."""
    # Quadratic Bezier arc with peak control height calibrated so midpoint hits apex_y
    ymid = 2.0 * apex_y - 0.5 * (p0[1] + p1[1])
    ctrl = (0.5 * (p0[0] + p1[0]), ymid, 0.5 * (p0[2] + p1[2]))
    pts = []
    rads = []
    for k in range(segs_t + 1):
        t = k / segs_t
        omt = 1.0 - t
        px = omt * omt * p0[0] + 2.0 * omt * t * ctrl[0] + t * t * p1[0]
        py = omt * omt * p0[1] + 2.0 * omt * t * ctrl[1] + t * t * p1[1]
        pz = omt * omt * p0[2] + 2.0 * omt * t * ctrl[2] + t * t * p1[2]
        pts.append(np.array([px, py, pz], dtype=np.float64))
        rads.append(r0 + (r1 - r0) * (t ** 0.85))

    rings = []
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    for k in range(segs_t + 1):
        p_prev = pts[max(0, k - 1)]
        p_next = pts[min(segs_t, k + 1)]
        tang = p_next - p_prev
        tl = float(np.linalg.norm(tang))
        tang = tang / tl if tl > 1e-6 else np.array([0.0, 1.0, 0.0])
        ref = up_ref if abs(float(tang[1])) < 0.92 else np.array([1.0, 0.0, 0.0])
        side = np.cross(tang, ref)
        side /= max(1e-6, float(np.linalg.norm(side)))
        binorm = np.cross(side, tang)
        v_coord = k / segs_t
        row = []
        for i in range(segs_r + 1):
            u_coord = i / segs_r
            ang = u_coord * math.pi * 2.0
            nrm = side * math.cos(ang) + binorm * math.sin(ang)
            pos = pts[k] + nrm * rads[k]
            row.append([float(pos[0]), float(pos[1]), float(pos[2]), float(nrm[0]), float(nrm[1]), float(nrm[2]), u_coord, v_coord, 1.0, speed, phase])
        rings.append(row)

    rows = []
    for k in range(segs_t):
        for i in range(segs_r):
            v00, v01 = rings[k][i], rings[k][i + 1]
            v10, v11 = rings[k + 1][i], rings[k + 1][i + 1]
            rows.extend([v00, v10, v11, v00, v11, v01])
    return np.array(rows, dtype=np.float32)


def make_splash_ring_verts(
    cx: float,
    cy: float,
    cz: float,
    radius: float = 0.52,
    speed: float = 4.0,
    phase: float = 0.0,
) -> np.ndarray:
    """Horizontal aerated water splash ring quad for FOUNTAIN_VERT/FOUNTAIN_FRAG (mode=2)."""
    r = radius
    v00 = [cx - r, cy, cz - r, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, speed, phase]
    v10 = [cx + r, cy, cz - r, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, speed, phase]
    v11 = [cx + r, cy, cz + r, 0.0, 1.0, 0.0, 1.0, 1.0, 2.0, speed, phase]
    v01 = [cx - r, cy, cz + r, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, speed, phase]
    return np.array([v00, v10, v11, v00, v11, v01], dtype=np.float32)
