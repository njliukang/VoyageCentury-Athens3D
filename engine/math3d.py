import math
import numpy as np


def perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(0.001, aspect)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray = None) -> np.ndarray:
    if up is None:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    f = target - eye
    fn = np.linalg.norm(f)
    f = f / (fn if fn > 1e-6 else 1.0)

    s = np.cross(f, up)
    sn = np.linalg.norm(s)
    if sn < 1e-6:
        s = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        s = s / sn
    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, 0:3] = s
    m[1, 0:3] = u
    m[2, 0:3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def ortho(left: float, right: float, bottom: float, top: float, near: float, far: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


def model_trs(
    tx: float = 0.0,
    ty: float = 0.0,
    tz: float = 0.0,
    ry: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    sz: float = 1.0,
    rx: float = 0.0,
    rz: float = 0.0,
) -> np.ndarray:
    """Intrinsic T * Ry * Rx * Rz * S (yaw sets local heading, then local pitch rx, then local roll rz)."""
    cy, sy_ = math.cos(ry), math.sin(ry)
    m_rot = np.array([
        [ cy, 0.0, sy_],
        [0.0, 1.0, 0.0],
        [-sy_, 0.0, cy],
    ], dtype=np.float32)
    if rx != 0.0:
        cx, sx_ = math.cos(rx), math.sin(rx)
        mr_x = np.array([
            [1.0, 0.0, 0.0],
            [0.0, cx, -sx_],
            [0.0, sx_, cx],
        ], dtype=np.float32)
        m_rot = m_rot @ mr_x
    if rz != 0.0:
        cz, sz_ = math.cos(rz), math.sin(rz)
        mr_z = np.array([
            [cz, -sz_, 0.0],
            [sz_, cz, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)
        m_rot = m_rot @ mr_z
    m = np.eye(4, dtype=np.float32)
    m[0:3, 0] = m_rot[:, 0] * sx
    m[0:3, 1] = m_rot[:, 1] * sy
    m[0:3, 2] = m_rot[:, 2] * sz
    m[0:3, 3] = (tx, ty, tz)
    return m
