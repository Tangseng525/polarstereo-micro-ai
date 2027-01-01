# -*- coding: utf-8 -*-
"""生成「Porcelain Prism · 光学杂志发布会」系列定制艺术背景图与 GitHub 封面横幅。

输出 6 套全篇绝不重复的高分辨率艺术背景图（1920×1080）：
1. bg_hero_prism.png    ：深午夜蓝宝石 × 双折射棱镜光谱光束（封面专属）
2. bg_dark_sapphire.png ：深邃光学暗室 × 柔和青紫干涉光晕（英雄章节/结论页）
3. bg_dark_aurora.png   ：深邃蓝紫玻璃散射 × 玫瑰金微光点缀（架构/技术亮点页）
4. bg_porcelain_a.png   ：瓷白极简微光 × 淡青左上折射弧光（浅色证据页 A）
5. bg_porcelain_b.png   ：云雾冷白 × 淡紫右下弥散玻璃带（浅色证据页 B）
6. bg_porcelain_c.png   ：珍珠暖灰白 × 极细精密坐标点阵与琥珀微光（浅色证据页 C）
外加 GitHub 仓库封面横幅 `docs/assets/cover_banner.png`（1600×520）。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PPT_ASSET = ROOT / "outputs" / "ppt_assets"
DOC_ASSET = ROOT.parent / "docs" / "assets"


def _radial_glow(canvas: np.ndarray, cx: float, cy: float, rx: float, ry: float, color: tuple, strength: float) -> np.ndarray:
    h, w, _ = canvas.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    d2 = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
    g = np.exp(-d2 * 1.8) * strength
    col = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    return np.clip(canvas + col * g[..., None], 0, 255)


def _linear_bg(w: int, h: int, c0: tuple, c1: tuple, diag: float = 0.5) -> np.ndarray:
    ys = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xs = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    t = np.clip((1.0 - diag) * xs + diag * ys, 0, 1)[..., None]
    a = np.array(c0, dtype=np.float32).reshape(1, 1, 3)
    b = np.array(c1, dtype=np.float32).reshape(1, 1, 3)
    return a * (1 - t) + b * t


def _add_prism_geometry(img: Image.Image, dark: bool = True) -> Image.Image:
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    w, h = img.size

    # 优雅的斜向透明折射带与细微光学圆环
    if dark:
        for i in range(4):
            r = int(min(w, h) * (0.28 + i * 0.14))
            d.ellipse((w * 0.78 - r, h * 0.42 - r, w * 0.78 + r, h * 0.42 + r),
                      outline=(94, 234, 212, 26 - i * 4), width=2)
        # 几何棱镜轮廓
        pts = [(w * 0.72, h * 0.16), (w * 0.59, h * 0.66), (w * 0.87, h * 0.62)]
        d.polygon(pts, fill=(139, 92, 246, 30), outline=(186, 230, 253, 88))
        # 分色折射光束
        d.line([(w * 0.25, h * 0.55), (w * 0.64, h * 0.45)], fill=(255, 255, 255, 70), width=4)
        d.line([(w * 0.77, h * 0.36), (w * 1.0, h * 0.24)], fill=(94, 234, 212, 110), width=7)
        d.line([(w * 0.79, h * 0.43), (w * 1.0, h * 0.42)], fill=(196, 181, 253, 95), width=6)
        d.line([(w * 0.81, h * 0.50), (w * 1.0, h * 0.63)], fill=(244, 114, 182, 85), width=6)
    else:
        # 浅色瓷白：极其克制的微米级同心波纹与精密点阵
        for x in range(60, w, 64):
            for y in range(60, h, 64):
                d.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(15, 41, 66, 14))
        for i in range(3):
            r = int(min(w, h) * (0.24 + i * 0.11))
            d.ellipse((w * 0.94 - r, -h * 0.08 - r, w * 0.94 + r, -h * 0.08 + r),
                      outline=(13, 148, 136, 24 - i * 5), width=2)
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def _font(px: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    cands = (
        [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"]
        if bold
        else [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]
    )
    for c in cands:
        if Path(c).exists():
            return ImageFont.truetype(c, px)
    return ImageFont.load_default()


def generate_all() -> None:
    PPT_ASSET.mkdir(parents=True, exist_ok=True)
    DOC_ASSET.mkdir(parents=True, exist_ok=True)
    W, H = 1920, 1080

    # 1. 封面专属：深午夜蓝宝石棱镜光束
    c = _linear_bg(W, H, (5, 11, 28), (18, 18, 48), diag=0.45)
    c = _radial_glow(c, W * 0.78, H * 0.42, 680, 520, (20, 184, 166), 0.36)
    c = _radial_glow(c, W * 0.62, H * 0.66, 560, 440, (139, 92, 246), 0.34)
    c = _radial_glow(c, W * 0.16, H * 0.18, 520, 420, (56, 189, 248), 0.18)
    img = _add_prism_geometry(Image.fromarray(c.astype(np.uint8)), dark=True)
    img.save(PPT_ASSET / "bg_hero_prism.png", quality=95)

    # 2. 深色光学暗室（青紫极简）
    c = _linear_bg(W, H, (8, 18, 40), (12, 24, 54), diag=0.6)
    c = _radial_glow(c, W * 0.18, H * 0.22, 620, 460, (20, 184, 166), 0.24)
    c = _radial_glow(c, W * 0.85, H * 0.78, 660, 480, (139, 92, 246), 0.26)
    Image.fromarray(c.astype(np.uint8)).save(PPT_ASSET / "bg_dark_sapphire.png", quality=95)

    # 3. 深邃蓝紫玫瑰金微光
    c = _linear_bg(W, H, (12, 16, 40), (24, 18, 48), diag=0.35)
    c = _radial_glow(c, W * 0.82, H * 0.20, 580, 440, (244, 114, 182), 0.22)
    c = _radial_glow(c, W * 0.22, H * 0.82, 640, 440, (56, 189, 248), 0.20)
    Image.fromarray(c.astype(np.uint8)).save(PPT_ASSET / "bg_dark_aurora.png", quality=95)

    # 4. 瓷白 A：左上淡青折射弧光
    c = _linear_bg(W, H, (248, 251, 253), (238, 246, 250), diag=0.55)
    c = _radial_glow(c, W * 0.08, H * 0.08, 620, 460, (204, 251, 241), 0.55)
    c = _radial_glow(c, W * 0.94, H * 0.88, 520, 420, (224, 242, 254), 0.45)
    img = _add_prism_geometry(Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)), dark=False)
    img.save(PPT_ASSET / "bg_porcelain_a.png", quality=95)

    # 5. 瓷白 B：右下淡紫弥散玻璃带
    c = _linear_bg(W, H, (250, 250, 254), (241, 243, 252), diag=0.45)
    c = _radial_glow(c, W * 0.88, H * 0.16, 560, 420, (237, 233, 254), 0.60)
    c = _radial_glow(c, W * 0.14, H * 0.90, 560, 420, (252, 231, 243), 0.35)
    img = _add_prism_geometry(Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)), dark=False)
    img.save(PPT_ASSET / "bg_porcelain_b.png", quality=95)

    # 6. 瓷白 C：暖白 + 淡琥珀微光
    c = _linear_bg(W, H, (251, 251, 252), (244, 246, 250), diag=0.50)
    c = _radial_glow(c, W * 0.86, H * 0.86, 620, 440, (254, 243, 199), 0.42)
    c = _radial_glow(c, W * 0.12, H * 0.14, 520, 400, (219, 234, 254), 0.48)
    img = _add_prism_geometry(Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)), dark=False)
    img.save(PPT_ASSET / "bg_porcelain_c.png", quality=95)

    # 7. GitHub README 封面横幅 (1600×520)
    bw, bh = 1600, 520
    bc = _linear_bg(bw, bh, (6, 13, 30), (19, 17, 50), diag=0.45)
    bc = _radial_glow(bc, bw * 0.78, bh * 0.45, 520, 380, (20, 184, 166), 0.42)
    bc = _radial_glow(bc, bw * 0.60, bh * 0.70, 440, 320, (139, 92, 246), 0.38)
    bc = _radial_glow(bc, bw * 0.90, bh * 0.25, 320, 240, (244, 114, 182), 0.24)
    banner = _add_prism_geometry(Image.fromarray(np.clip(bc, 0, 255).astype(np.uint8)), dark=True).convert("RGBA")

    ov = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    # 左侧标签徽章（加宽右边界确保文字不贴边）
    d.rounded_rectangle((72, 92, 476, 132), radius=18, fill=(20, 184, 166, 52), outline=(94, 234, 212, 160), width=2)
    d.text((94, 100), "LCPG 3D MICROSCOPY  ·  REAL-TIME AI", font=_font(17, bold=True), fill=(94, 234, 212, 255))
    d.text((70, 158), "PolarStereo-Micro", font=_font(68, bold=True), fill=(248, 250, 255, 255))
    d.text((74, 256), "SGBM 双目立体匹配与最小 CNN 帧质量分类联合门控系统", font=_font(26, bold=False), fill=(203, 218, 238, 245))
    d.text((74, 304), "MinimalQualityCNN (24K Params) · StereoSGBM HH4 · Three-State Quality Gate · Offline Desktop", font=_font(19, bold=False), fill=(148, 172, 206, 235))

    # 底部四枚技术特性标签
    pills = ["12/3 Family Split", "24,305-Param CNN", "SGBM HH4 + LRC", "Three-State Gate"]
    px_cur = 74
    for p_txt in pills:
        pw = len(p_txt) * 11 + 36
        d.rounded_rectangle((px_cur, 382, px_cur + pw, 424), radius=12, fill=(255, 255, 255, 22), outline=(255, 255, 255, 80), width=1)
        d.text((px_cur + 18, 391), p_txt, font=_font(17, bold=True), fill=(244, 248, 255, 245))
        px_cur += pw + 16

    banner = Image.alpha_composite(banner, ov).convert("RGB")
    banner.save(DOC_ASSET / "cover_banner.png", quality=95)
    print("已生成 6 张 PPT 艺术背景与 GitHub 封面横幅 cover_banner.png")


if __name__ == "__main__":
    generate_all()
