import os
import sys
import time
import math
import argparse
import ctypes
import numpy as np
import glfw
import moderngl

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from engine.math3d import perspective, look_at
from engine.renderer import AthensGLRenderer, TIME_PRESETS
from engine.hud_overlay import NativeHUDOverlay
from world.city_athens import build_athens_world, get_walk_height


VIEWPOINTS = [
    ("全城全景鸟瞰 | Grand Metropolis Panorama",
     np.array([150.0, 148.0, 355.0], dtype=np.float32),
     np.array([25.0, 22.0, -105.0], dtype=np.float32)),
    ("大航海海滨港口与舰队 | Grand Harbor & Armada",
     np.array([36.0, 17.0, 178.0], dtype=np.float32),
     np.array([-10.0, 9.0, 134.0], dtype=np.float32)),
    ("古商业广场、风之塔与赫菲斯托斯神庙 | Agora, Tower of Winds & Hephaestus",
     np.array([62.0, 28.0, 56.0], dtype=np.float32),
     np.array([-32.0, 18.0, -22.0], dtype=np.float32)),
    ("卫城南坡：希罗德与狄俄尼索斯双剧场 | Odeon & Theater of Dionysus",
     np.array([128.0, 48.0, -4.0], dtype=np.float32),
     np.array([68.0, 20.0, -82.0], dtype=np.float32)),
    ("圣道古石阶、胜利神庙与山门 | Sacred Way, Athena Nike & Propylaea",
     np.array([14.0, 32.0, -26.0], dtype=np.float32),
     np.array([-8.0, 46.0, -86.0], dtype=np.float32)),
    ("帕特农神庙(8x17柱式)与伊瑞克提翁神庙 | Parthenon & Erechtheion",
     np.array([-11.5, 58.0, -82.0], dtype=np.float32),
     np.array([5.0, 54.0, -140.0], dtype=np.float32)),
    ("哈德良拱门、奥林匹亚宙斯神庙与泛雅典娜体育场 | Hadrian, Olympieion & Stadium",
     np.array([116.0, 42.0, 26.0], dtype=np.float32),
     np.array([204.0, 22.0, -76.0], dtype=np.float32)),
    ("卫城绝壁俯瞰海港与菲洛帕波斯山丘 | Acropolis Overlook & Philopappos",
     np.array([48.0, 68.0, -76.0], dtype=np.float32),
     np.array([-102.0, 20.0, 66.0], dtype=np.float32)),
    ("北城新旧地中海街区与440米引水渠 | Rear Metropolis, Plaka & Aqueduct",
     np.array([-115.0, 92.0, -350.0], dtype=np.float32),
     np.array([15.0, 36.0, -145.0], dtype=np.float32)),
    ("利卡维托斯松林步道与山顶白教堂全景 | Mount Lycabettus Forests & Chapel",
     np.array([222.0, 154.0, -430.0], dtype=np.float32),
     np.array([0.0, 28.0, -95.0], dtype=np.float32)),
]


def enable_dpi_awareness():
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def dir_to_yaw_pitch(eye: np.ndarray, target: np.ndarray):
    fwd = target - eye
    norm = float(np.linalg.norm(fwd))
    if norm < 1e-6:
        return 0.0, 0.0
    fwd = fwd / norm
    pitch = math.asin(max(-0.999, min(0.999, float(fwd[1]))))
    yaw = math.atan2(float(fwd[0]), float(-fwd[2]))
    return yaw, pitch


def yaw_pitch_to_dir(yaw: float, pitch: float) -> np.ndarray:
    cp = math.cos(pitch)
    return np.array([
        cp * math.sin(yaw),
        math.sin(pitch),
        -cp * math.cos(yaw),
    ], dtype=np.float32)


def wrap_angle_lerp(a: float, b: float, t: float) -> float:
    diff = (b - a + math.pi) % (2.0 * math.pi) - math.pi
    return a + diff * t


class AthensApp:
    def __init__(self, width=1440, height=860, title="航海世纪 · 古典雅典3D (Native OpenGL 3.3)",
                 capture_tour=False):
        enable_dpi_awareness()
        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")

        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
        glfw.window_hint(glfw.SAMPLES, 0)
        glfw.window_hint(glfw.RESIZABLE, glfw.FALSE if capture_tour else glfw.TRUE)

        self.window = glfw.create_window(width, height, title, None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Failed to create OpenGL 3.3 Core window")

        glfw.make_context_current(self.window)
        glfw.swap_interval(0 if capture_tour else 1)

        self.ctx = moderngl.create_context()
        self.gpu_renderer = self.ctx.info.get("GL_RENDERER", "OpenGL GPU")
        self.gpu_vendor = self.ctx.info.get("GL_VENDOR", "Unknown")

        fb_w, fb_h = glfw.get_framebuffer_size(self.window)
        self.fb_w = max(64, fb_w)
        self.fb_h = max(64, fb_h)

        tex_dir = os.path.join(BASE_DIR, "assets", "textures")
        self.renderer = AthensGLRenderer(self.ctx, tex_dir, self.fb_w, self.fb_h)
        build_athens_world(self.renderer)

        self.hud = NativeHUDOverlay(self.ctx)

        # Camera state initialized to View 1
        self.view_idx = 0
        _, init_eye, init_target = VIEWPOINTS[0]
        self.cam_pos = init_eye.copy()
        self.yaw, self.pitch = dir_to_yaw_pitch(init_eye, init_target)
        self.target_yaw = self.yaw
        self.target_pitch = self.pitch
        self.cam_vel = np.zeros(3, dtype=np.float32)

        self.fly_anim = None  # dict with start/end lerp parameters
        self.walk_mode = False
        self.cursor_locked = False
        self.rmb_down = False
        self.last_cursor = None
        self.move_speed = 36.0
        self.is_fullscreen = False
        self.windowed_rect = (100, 80, width, height)
        self.hud_timer = 0.0
        self.fps_ema = 60.0

        self._bind_callbacks()

    def _bind_callbacks(self):
        glfw.set_framebuffer_size_callback(self.window, self._on_resize)
        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_mouse_button_callback(self.window, self._on_mouse_button)
        glfw.set_cursor_pos_callback(self.window, self._on_cursor_pos)
        glfw.set_scroll_callback(self.window, self._on_scroll)

    def _on_resize(self, window, w, h):
        if w > 32 and h > 32:
            self.fb_w = w
            self.fb_h = h
            self.renderer.resize(w, h)

    def set_viewpoint_immediate(self, idx: int):
        idx = max(0, min(len(VIEWPOINTS) - 1, idx))
        self.view_idx = idx
        _, eye, target = VIEWPOINTS[idx]
        self.cam_pos = eye.copy()
        self.yaw, self.pitch = dir_to_yaw_pitch(eye, target)
        self.target_yaw = self.yaw
        self.target_pitch = self.pitch
        self.cam_vel[:] = 0.0
        self.fly_anim = None

    def fly_to_viewpoint(self, idx: int):
        idx = max(0, min(len(VIEWPOINTS) - 1, idx))
        self.view_idx = idx
        self.walk_mode = False
        self.cam_vel[:] = 0.0
        _, target_eye, target_look = VIEWPOINTS[idx]
        tyaw, tpitch = dir_to_yaw_pitch(target_eye, target_look)
        self.target_yaw = tyaw
        self.target_pitch = tpitch
        self.fly_anim = {
            "start_pos": self.cam_pos.copy(),
            "end_pos": target_eye.copy(),
            "start_yaw": self.yaw,
            "end_yaw": tyaw,
            "start_pitch": self.pitch,
            "end_pitch": tpitch,
            "t": 0.0,
            "duration": 1.05,
        }

    def toggle_fullscreen(self):
        if not self.is_fullscreen:
            x, y = glfw.get_window_pos(self.window)
            w, h = glfw.get_window_size(self.window)
            self.windowed_rect = (x, y, w, h)
            monitor = glfw.get_primary_monitor()
            mode = glfw.get_video_mode(monitor)
            glfw.set_window_monitor(
                self.window, monitor, 0, 0,
                mode.size.width, mode.size.height, mode.refresh_rate
            )
            self.is_fullscreen = True
        else:
            x, y, w, h = self.windowed_rect
            glfw.set_window_monitor(self.window, None, x, y, w, h, 0)
            self.is_fullscreen = False

    def _on_key(self, window, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            if self.cursor_locked:
                self.cursor_locked = False
                glfw.set_input_mode(self.window, glfw.CURSOR, glfw.CURSOR_NORMAL)
                self.last_cursor = None
            else:
                glfw.set_window_should_close(self.window, True)
        elif glfw.KEY_1 <= key <= glfw.KEY_9:
            self.fly_to_viewpoint(key - glfw.KEY_1)
        elif key == glfw.KEY_0:
            self.fly_to_viewpoint(9)
        elif key == glfw.KEY_T:
            self.renderer.cycle_time_of_day()
        elif key == glfw.KEY_O:
            self.renderer.ssao_enabled = not self.renderer.ssao_enabled
        elif key == glfw.KEY_H:
            self.hud.visible = not self.hud.visible
        elif key == glfw.KEY_F:
            self.walk_mode = not self.walk_mode
            self.fly_anim = None
        elif key == glfw.KEY_TAB:
            self.cursor_locked = not self.cursor_locked
            mode = glfw.CURSOR_DISABLED if self.cursor_locked else glfw.CURSOR_NORMAL
            glfw.set_input_mode(self.window, glfw.CURSOR, mode)
            self.last_cursor = None
        elif key == glfw.KEY_F11:
            self.toggle_fullscreen()
        elif key == glfw.KEY_F12:
            ss_dir = os.path.join(BASE_DIR, "screenshots")
            os.makedirs(ss_dir, exist_ok=True)
            out_path = os.path.join(ss_dir, f"capture_{int(time.time())}.png")
            self.renderer.save_screenshot(out_path)
            print(f"[F12] Saved screenshot: {out_path}")

    def _on_mouse_button(self, window, button, action, mods):
        if button == glfw.MOUSE_BUTTON_RIGHT:
            if action == glfw.PRESS:
                self.rmb_down = True
                self.last_cursor = glfw.get_cursor_pos(self.window)
            elif action == glfw.RELEASE:
                self.rmb_down = False
                self.last_cursor = None

    def _on_cursor_pos(self, window, xpos, ypos):
        if not (self.rmb_down or self.cursor_locked):
            self.last_cursor = (xpos, ypos)
            return
        if self.last_cursor is None:
            self.last_cursor = (xpos, ypos)
            return
        dx = xpos - self.last_cursor[0]
        dy = ypos - self.last_cursor[1]
        self.last_cursor = (xpos, ypos)
        if abs(dx) > 0.0 or abs(dy) > 0.0:
            self.fly_anim = None
        sens = 0.0032
        self.target_yaw += dx * sens
        self.target_pitch = max(-1.45, min(1.45, self.target_pitch - dy * sens))

    def _on_scroll(self, window, xoffset, yoffset):
        if abs(yoffset) > 0.0:
            fwd = yaw_pitch_to_dir(self.yaw, self.pitch)
            self.cam_pos = self.cam_pos + fwd * float(yoffset) * 8.0
            self.fly_anim = None

    def _update_camera(self, dt: float):
        dt = min(dt, 0.05)
        if self.fly_anim is not None:
            self.fly_anim["t"] = min(1.0, self.fly_anim["t"] + dt / self.fly_anim["duration"])
            u = self.fly_anim["t"]
            smooth = u * u * (3.0 - 2.0 * u)
            self.cam_pos = (
                self.fly_anim["start_pos"] * (1.0 - smooth)
                + self.fly_anim["end_pos"] * smooth
            )
            self.yaw = wrap_angle_lerp(self.fly_anim["start_yaw"], self.fly_anim["end_yaw"], smooth)
            self.pitch = (
                self.fly_anim["start_pitch"] * (1.0 - smooth)
                + self.fly_anim["end_pitch"] * smooth
            )
            self.target_yaw = self.yaw
            self.target_pitch = self.pitch
            if u >= 1.0:
                self.fly_anim = None
            return

        # Smooth exponential look inertia damping
        look_alpha = 1.0 - math.exp(-24.0 * dt)
        self.yaw = wrap_angle_lerp(self.yaw, self.target_yaw, look_alpha)
        self.pitch += (self.target_pitch - self.pitch) * look_alpha

        fwd = yaw_pitch_to_dir(self.yaw, self.pitch)
        if self.walk_mode:
            flat_fwd = np.array([fwd[0], 0.0, fwd[2]], dtype=np.float32)
            fn = float(np.linalg.norm(flat_fwd))
            move_fwd = flat_fwd / fn if fn > 1e-5 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
        else:
            move_fwd = fwd
        right = np.cross(move_fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        rn = float(np.linalg.norm(right))
        if rn > 1e-5:
            right = right / rn

        move = np.zeros(3, dtype=np.float32)
        w = self.window
        if glfw.get_key(w, glfw.KEY_W) == glfw.PRESS or glfw.get_key(w, glfw.KEY_UP) == glfw.PRESS:
            move += move_fwd
        if glfw.get_key(w, glfw.KEY_S) == glfw.PRESS or glfw.get_key(w, glfw.KEY_DOWN) == glfw.PRESS:
            move -= move_fwd
        if glfw.get_key(w, glfw.KEY_D) == glfw.PRESS or glfw.get_key(w, glfw.KEY_RIGHT) == glfw.PRESS:
            move += right
        if glfw.get_key(w, glfw.KEY_A) == glfw.PRESS or glfw.get_key(w, glfw.KEY_LEFT) == glfw.PRESS:
            move -= right

        if not self.walk_mode:
            if glfw.get_key(w, glfw.KEY_SPACE) == glfw.PRESS or glfw.get_key(w, glfw.KEY_E) == glfw.PRESS:
                move[1] += 1.0
            if glfw.get_key(w, glfw.KEY_LEFT_CONTROL) == glfw.PRESS or glfw.get_key(w, glfw.KEY_Q) == glfw.PRESS:
                move[1] -= 1.0

        desired_vel = np.zeros(3, dtype=np.float32)
        mn = float(np.linalg.norm(move))
        if mn > 1e-5:
            speed = 14.0 if self.walk_mode else self.move_speed
            if (glfw.get_key(w, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
                    or glfw.get_key(w, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS):
                speed *= 2.8
            desired_vel = (move / mn) * speed

        vel_alpha = 1.0 - math.exp(-12.0 * dt)
        self.cam_vel += (desired_vel - self.cam_vel) * vel_alpha
        self.cam_pos = self.cam_pos + self.cam_vel * dt

        # Clamp within world bounds
        self.cam_pos[0] = max(-650.0, min(650.0, float(self.cam_pos[0])))
        self.cam_pos[2] = max(-620.0, min(480.0, float(self.cam_pos[2])))
        if self.walk_mode:
            target_h = get_walk_height(float(self.cam_pos[0]), float(self.cam_pos[2])) + 1.85
            self.cam_pos[1] += (target_h - float(self.cam_pos[1])) * min(1.0, dt * 12.0)
        else:
            min_h = get_walk_height(float(self.cam_pos[0]), float(self.cam_pos[2])) + 1.2
            if self.cam_pos[1] < min_h:
                self.cam_pos[1] = min_h

    def render_frame(self, elapsed: float, draw_hud: bool = True):
        aspect = float(self.fb_w) / float(max(1, self.fb_h))
        proj = perspective(52.0, aspect, 0.6, 2200.0)
        fwd = yaw_pitch_to_dir(self.yaw, self.pitch)
        view = look_at(self.cam_pos, self.cam_pos + fwd)
        self.renderer.render(proj, view, self.cam_pos, elapsed)
        if draw_hud:
            self.hud.render()

    def capture_tour(self, tod_idx: int = None):
        ss_dir = os.path.join(BASE_DIR, "screenshots")
        os.makedirs(ss_dir, exist_ok=True)
        if tod_idx is not None:
            self.renderer.tod_index = tod_idx % len(TIME_PRESETS)

        tod_name = TIME_PRESETS[self.renderer.tod_index]["name"]
        print(f"GL_VENDOR:   {self.gpu_vendor}")
        print(f"GL_RENDERER: {self.gpu_renderer}")
        print(f"Resolution:  {self.fb_w}x{self.fb_h} | TimeOfDay: {tod_name}")

        for i in range(len(VIEWPOINTS)):
            self.set_viewpoint_immediate(i)
            view_name = VIEWPOINTS[i][0]
            self.hud.update(
                view_name=f"[{i + 1}/{len(VIEWPOINTS)}] {view_name}",
                tod_name=tod_name,
                mode_name="自由航拍 | Tour",
                fps=self.fps_ema,
                dc=self.renderer.last_draw_calls,
                gpu_name=self.gpu_renderer,
            )
            self.render_frame(elapsed=float(i) * 1.3, draw_hud=True)
            glfw.swap_buffers(self.window)
            self.ctx.finish()
            t0 = time.perf_counter()
            for f in range(4):
                glfw.poll_events()
                self.render_frame(elapsed=float(i) * 1.3 + float(f + 1) * 0.04, draw_hud=True)
                glfw.swap_buffers(self.window)
            self.ctx.finish()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 4.0
            fps_est = 1000.0 / max(1e-3, elapsed_ms)
            self.fps_ema = fps_est
            out_path = os.path.join(ss_dir, f"view_{i + 1}.png")
            self.renderer.save_screenshot(out_path)
            print(f"Saved view_{i + 1}.png ({view_name}) | DrawCalls: {self.renderer.last_draw_calls} | Frame: {elapsed_ms:.1f}ms (~{fps_est:.1f} FPS)")

    def run_interactive(self):
        last_t = time.perf_counter()
        start_t = last_t
        print(f"Athens 3D Native OpenGL started | GPU: {self.gpu_renderer}")

        while not glfw.window_should_close(self.window):
            now = time.perf_counter()
            dt = min(0.05, max(1e-4, now - last_t))
            last_t = now
            elapsed = now - start_t

            inst_fps = 1.0 / dt
            self.fps_ema = self.fps_ema * 0.92 + inst_fps * 0.08

            glfw.poll_events()
            self._update_camera(dt)

            self.hud_timer += dt
            if self.hud_timer >= 0.15:
                self.hud_timer = 0.0
                vname = VIEWPOINTS[self.view_idx][0]
                tod_name = TIME_PRESETS[self.renderer.tod_index]["name"]
                mode_name = "步行漫游(F)" if self.walk_mode else "自由飞行(F)"
                self.hud.update(
                    view_name=f"[{self.view_idx + 1}/{len(VIEWPOINTS)}] {vname}",
                    tod_name=tod_name,
                    mode_name=mode_name,
                    fps=self.fps_ema,
                    dc=self.renderer.last_draw_calls,
                    gpu_name=self.gpu_renderer,
                )

            self.render_frame(elapsed=elapsed, draw_hud=True)
            glfw.swap_buffers(self.window)

    def cleanup(self):
        glfw.destroy_window(self.window)
        glfw.terminate()


def main():
    parser = argparse.ArgumentParser(description="Voyage Century: Classical Athens Native 3D Engine")
    parser.add_argument("--capture-tour", action="store_true", help="Render and save views 1..7 screenshots and exit")
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=860)
    parser.add_argument("--tod", type=int, default=None, help="Time-of-day preset index (0..3)")
    args = parser.parse_args()

    w = 1280 if args.capture_tour and args.width == 1440 else args.width
    h = 720 if args.capture_tour and args.height == 860 else args.height

    app = AthensApp(width=w, height=h, capture_tour=args.capture_tour)
    try:
        if args.capture_tour:
            app.capture_tour(tod_idx=args.tod)
        else:
            if args.tod is not None:
                app.renderer.tod_index = args.tod % len(TIME_PRESETS)
            app.run_interactive()
    finally:
        app.cleanup()


if __name__ == "__main__":
    main()
