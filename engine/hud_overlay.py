import os
import numpy as np
import moderngl
from PIL import Image, ImageDraw, ImageFont


HUD_VERT = """
#version 330 core
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

HUD_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform sampler2D uTex;
void main() {
    frag_color = texture(uTex, v_uv);
}
"""


class NativeHUDOverlay:
    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=HUD_VERT, fragment_shader=HUD_FRAG)
        self.prog["uTex"] = 0
        self.w = 1440
        self.h = 96
        self.tex = ctx.texture((self.w, self.h), 4)
        self.tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.visible = True
        self.last_text = ""

        # Top banner quad in NDC: y from +0.865 to +1.0
        quad = np.array([
            -1.0,  0.865, 0.0, 1.0,
             1.0,  0.865, 1.0, 1.0,
             1.0,  1.000, 1.0, 0.0,
            -1.0,  0.865, 0.0, 1.0,
             1.0,  1.000, 1.0, 0.0,
            -1.0,  1.000, 0.0, 0.0,
        ], dtype=np.float32)
        self.vbo = ctx.buffer(quad.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f 2f", "in_pos", "in_uv")])

        font_path = r"C:\Windows\Fonts\msyh.ttc"
        if not os.path.exists(font_path):
            font_path = r"C:\Windows\Fonts\simhei.ttf"
        if os.path.exists(font_path):
            self.font_title = ImageFont.truetype(font_path, 17)
            self.font_sub = ImageFont.truetype(font_path, 13)
        else:
            self.font_title = ImageFont.load_default()
            self.font_sub = ImageFont.load_default()

    def update(self, view_name: str, tod_name: str, mode_name: str, fps: float, dc: int, gpu_name: str):
        key = f"{view_name}|{tod_name}|{mode_name}|{int(fps)}|{dc}"
        if key == self.last_text:
            return
        self.last_text = key

        im = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((12, 6, self.w - 12, self.h - 4), radius=8, fill=(10, 14, 22, 168), outline=(212, 172, 92, 195), width=2)

        line1 = f"航海世纪 · 古典雅典 3D 原生版  |  {view_name}  |  {tod_name}  |  {int(fps)} FPS · {dc} DC"
        line2 = "[1-9,0] 10大古迹机位  |  [右键按住拖拽] 自由旋转视角  |  [WASD/Shift] 移动/疾行  |  [T] 昼夜光影  |  [F] 漫步/飞行  |  [O] SSAO  |  [H] 隐藏UI  |  [F12] 截图"
        d.text((26, 12), line1, font=self.font_title, fill=(248, 222, 148, 255))
        d.text((26, 40), line2, font=self.font_sub, fill=(210, 224, 240, 240))
        d.text((26, 63), f"模式: {mode_name}  ·  GPU: {gpu_name}", font=self.font_sub, fill=(154, 230, 180, 230))

        self.tex.write(im.tobytes())

    def render(self):
        if not self.visible:
            return
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.tex.use(0)
        self.vao.render()
        self.ctx.disable(moderngl.BLEND)
