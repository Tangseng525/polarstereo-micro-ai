# -*- coding: utf-8 -*-
"""生成高质感 PPT 背景图与 15 张 300-DPI 科研可视化插图（全部基于真实数据与算法输出）。

输出至 02_代码/outputs/ppt_assets/（并同步刷新 docs/assets/cover_banner.png）：
- bg_slide_01.jpg .. bg_slide_20.jpg：
    * 4 张深蓝宝石光学暗场锚点页（01, 09, 17, 20）
    * 16 张建筑珠光冷瓷浅场页（02–08, 10–16, 18–19）
    全部互不重复，矢量叠加层采用 2× 超采样抗锯齿（3840×2160 -> 1920×1080）。
- 15 张专属 300-DPI 科研可视化 PNG：
    vis_s01_hero_3d.png, vis_s02_gate_strip.png, vis_s03_lcpg_optics.png,
    vis_s03_silent_fail.png, vis_s04_inverse_curve.png, vis_s05_triangulation.png,
    vis_s06_pinhole_vs_telecentric.png, vis_s09_sgbm_flow.png, vis_s10_sgbm_params.png,
    vis_s11_valid_mask.png, vis_s12_lrc_compare.png, vis_s13_depth_preview.png,
    vis_s15_cnn_arch.png, vis_s16_cnn_ablation.png, vis_s17_gate_examples.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from io_utils import (
    colorize_disparity,
    find_stereo_pairs,
    imread_unicode,
    parse_calibration,
    read_disparity_gt,
    setup_matplotlib_chinese,
)
from minimal_quality_cnn import apply_synthetic_degradation
from stereo_matching_demo import (
    SGBMConfig,
    compute_sgbm_disparity,
    estimate_pinhole_depth,
    round_num_disparities,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
MET_DIR = CODE_ROOT / "outputs" / "metrics"
PPT_ASSET = CODE_ROOT / "outputs" / "ppt_assets"
DOC_ASSET = REPO_ROOT / "docs" / "assets"
MB_ROOT = CODE_ROOT / "data" / "middlebury_v3" / "MiddEval3"

DARK_PAGES = {1, 9, 17, 20}


# ==================== 通用绘图工具 ====================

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


def _bgr2rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _linear_bg(w: int, h: int, c0: tuple, c1: tuple, angle_deg: float = 35.0) -> np.ndarray:
    rad = math.radians(angle_deg)
    ys = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
    xs = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
    t = xs * math.cos(rad) + ys * math.sin(rad)
    t = np.clip((t - t.min()) / max(t.max() - t.min(), 1e-6), 0.0, 1.0)[..., None]
    a = np.array(c0, dtype=np.float32).reshape(1, 1, 3)
    b = np.array(c1, dtype=np.float32).reshape(1, 1, 3)
    return a * (1.0 - t) + b * t


def _radial_glow(canvas: np.ndarray, cx: float, cy: float, rx: float, ry: float,
                 color: tuple, strength: float, mode: str = "add") -> np.ndarray:
    h, w, _ = canvas.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    d2 = ((xs - cx) / max(rx, 1.0)) ** 2 + ((ys - cy) / max(ry, 1.0)) ** 2
    g = np.exp(-d2 * 1.45) * strength
    col = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    if mode == "blend":
        return canvas * (1.0 - g[..., None]) + col * g[..., None]
    return np.clip(canvas + col * g[..., None], 0.0, 255.0)


def _caustic_ribbon(canvas: np.ndarray, y_center: float, amp: float, freq: float,
                    phase: float, width_px: float, color: tuple, strength: float,
                    x_min_frac: float = 0.0, mode: str = "add") -> np.ndarray:
    h, w, _ = canvas.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xs / max(w, 1)
    yc = y_center + amp * np.sin(xn * freq * math.pi + phase)
    dist = (ys - yc) / max(width_px, 1.0)
    mask_x = np.clip((xn - x_min_frac) / 0.18, 0.0, 1.0) if x_min_frac > 0 else 1.0
    g = np.exp(-(dist ** 2) * 1.2) * strength * mask_x
    col = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    if mode == "blend":
        return canvas * (1.0 - g[..., None]) + col * g[..., None]
    return np.clip(canvas + col * g[..., None], 0.0, 255.0)


def _render_dark_bg(slide_no: int, W: int = 1920, H: int = 1080) -> Image.Image:
    configs = {
        1: dict(
            c0=(5, 11, 27), c1=(16, 28, 62), angle=32,
            g1=(0.79, 0.38, 640, 500, (20, 184, 166), 0.38),
            g2=(0.86, 0.72, 580, 420, (139, 92, 246), 0.35),
            g3=(0.66, 0.18, 420, 320, (56, 189, 248), 0.18),
            ribbons=[(0.30, 80, 1.8, 0.3, 95, (45, 212, 191), 0.15, 0.54),
                     (0.68, 70, 2.2, 2.1, 110, (167, 139, 250), 0.14, 0.56)],
            ring_c=(0.84, 0.48), ring_col=(94, 234, 212), ring_col2=(167, 139, 250),
        ),
        9: dict(
            c0=(6, 13, 30), c1=(18, 22, 56), angle=142,
            g1=(0.14, 0.24, 620, 440, (56, 189, 248), 0.28),
            g2=(0.88, 0.76, 620, 460, (20, 184, 166), 0.30),
            g3=(0.56, 0.12, 480, 300, (244, 63, 94), 0.14),
            ribbons=[(0.52, 65, 2.0, 0.9, 105, (56, 189, 248), 0.12, 0.0)],
            ring_c=(0.94, 0.14), ring_col=(56, 189, 248), ring_col2=(94, 234, 212),
        ),
        17: dict(
            c0=(7, 14, 28), c1=(14, 30, 54), angle=25,
            g1=(0.15, 0.78, 560, 420, (244, 63, 94), 0.24),
            g2=(0.50, 0.22, 520, 360, (245, 158, 11), 0.18),
            g3=(0.88, 0.62, 620, 460, (16, 185, 129), 0.29),
            ribbons=[(0.58, 55, 2.4, 1.5, 90, (52, 211, 153), 0.11, 0.0)],
            ring_c=(0.06, 0.88), ring_col=(244, 114, 182), ring_col2=(52, 211, 153),
        ),
        20: dict(
            c0=(6, 12, 32), c1=(20, 26, 64), angle=58,
            g1=(0.20, 0.22, 580, 420, (99, 102, 241), 0.30),
            g2=(0.82, 0.30, 620, 440, (45, 212, 191), 0.28),
            g3=(0.74, 0.84, 520, 340, (168, 85, 247), 0.22),
            ribbons=[(0.24, 60, 1.9, 2.7, 90, (94, 234, 212), 0.11, 0.0),
                     (0.76, 48, 2.5, 0.5, 85, (129, 140, 248), 0.10, 0.0)],
            ring_c=(0.90, 0.90), ring_col=(99, 102, 241), ring_col2=(45, 212, 191),
        ),
    }
    cfg = configs[slide_no]
    arr = _linear_bg(W, H, cfg["c0"], cfg["c1"], cfg["angle"])
    for gk in ("g1", "g2", "g3"):
        gx, gy, rx, ry, col, st = cfg[gk]
        arr = _radial_glow(arr, W * gx, H * gy, rx, ry, col, st, mode="add")
    for yc, amp, freq, ph, wd, col, st, xmin in cfg["ribbons"]:
        arr = _caustic_ribbon(arr, H * yc, amp, freq, ph, wd, col, st, x_min_frac=xmin, mode="add")

    # 极细噪点颗粒增强高级光学暗场质感
    rng = np.random.default_rng(1000 + slide_no)
    arr = np.clip(arr + rng.normal(0, 1.2, arr.shape).astype(np.float32), 0, 255)
    base = Image.fromarray(arr.astype(np.uint8)).convert("RGBA")

    # 2× 超采样抗锯齿几何叠加层
    S = 2
    ov = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # 精细网格点阵（封面严格避让左侧标题区）
    grid_step = 76 * S
    x_start = int(W * S * (0.58 if slide_no == 1 else 0.03))
    for x in range(x_start, W * S, grid_step):
        for y in range(44 * S, H * S, grid_step):
            a = 28 if slide_no == 1 else 18
            d.ellipse((x - 1.6 * S, y - 1.6 * S, x + 1.6 * S, y + 1.6 * S), fill=(186, 230, 253, a))

    # 细微光学坐标线
    if slide_no != 1:
        for fy in (0.18, 0.82):
            d.line([(0, int(H * S * fy)), (W * S, int(H * S * fy))], fill=(148, 163, 184, 18), width=S)
    else:
        # 封面右侧棱镜折光光束（绝不侵入 x < 58%）
        cx0, cy0 = W * S * 0.61, H * S * 0.50
        d.line([(cx0, cy0 + 80 * S), (W * S * 0.72, H * S * 0.42)], fill=(255, 255, 255, 38), width=2 * S)
        beams = [
            ((W * S * 0.72, H * S * 0.42), (W * S, H * S * 0.16), (94, 234, 212, 85), 5 * S),
            ((W * S * 0.72, H * S * 0.42), (W * S, H * S * 0.36), (125, 211, 252, 65), 4 * S),
            ((W * S * 0.72, H * S * 0.42), (W * S, H * S * 0.60), (196, 181, 253, 72), 4 * S),
            ((W * S * 0.72, H * S * 0.42), (W * S, H * S * 0.84), (244, 114, 182, 56), 3 * S),
        ]
        for p0, p1, col, wd in beams:
            d.line([p0, p1], fill=col, width=wd)

    # 同心干涉波纹弧
    rcx, rcy = cfg["ring_c"][0] * W * S, cfg["ring_c"][1] * H * S
    c_a, c_b = cfg["ring_col"], cfg["ring_col2"]
    for i in range(6):
        r = (210 + i * 95) * S
        col = c_a if i % 2 == 0 else c_b
        alpha = max(12, 52 - i * 7)
        d.ellipse((rcx - r, rcy - r, rcx + r, rcy + r), outline=(col[0], col[1], col[2], alpha), width=2 * S)

    # 边角细微科技折线饰边
    d.line([(54 * S, 36 * S), (180 * S, 36 * S)], fill=(c_a[0], c_a[1], c_a[2], 95), width=2 * S)
    d.line([(W * S - 210 * S, H * S - 32 * S), (W * S - 54 * S, H * S - 32 * S)], fill=(c_b[0], c_b[1], c_b[2], 70), width=2 * S)

    ov_small = ov.resize((W, H), Image.LANCZOS)
    return Image.alpha_composite(base, ov_small).convert("RGB")


def _render_light_bg(slide_no: int, W: int = 1920, H: int = 1080) -> Image.Image:
    # 6 组有厚度的建筑珠光冷瓷莫兰迪科技色系（避免惨白，让纯白阴影卡片自然浮出纸面）
    palettes = [
        # (c0, c1, glow1, glow2, ribbon_col, arc_col)
        ((231, 240, 248), (244, 248, 252), (167, 232, 224), (191, 219, 254), (153, 226, 218), (13, 148, 136)),
        ((236, 233, 248), (246, 245, 253), (216, 206, 252), (245, 210, 232), (209, 198, 252), (109, 40, 217)),
        ((229, 242, 240), (243, 249, 249), (173, 235, 214), (194, 228, 248), (162, 228, 220), (15, 118, 110)),
        ((233, 239, 247), (246, 244, 240), (196, 221, 252), (250, 228, 186), (205, 223, 248), (37, 99, 235)),
        ((241, 234, 244), (245, 247, 252), (248, 208, 222), (186, 230, 246), (222, 214, 248), (190, 18, 60)),
        ((230, 237, 246), (242, 247, 252), (199, 210, 254), (167, 243, 208), (188, 214, 246), (79, 70, 229)),
    ]
    idx = slide_no - 2
    c0, c1, g1, g2, rcol, acol = palettes[(idx + (idx // 6)) % len(palettes)]
    angle = (22 + idx * 31) % 180
    arr = _linear_bg(W, H, c0, c1, angle)

    gx1 = W * (0.08 + ((idx * 23) % 82) / 100.0)
    gy1 = H * (0.10 + ((idx * 17) % 76) / 100.0)
    gx2 = W * (0.92 - ((idx * 19) % 78) / 100.0)
    gy2 = H * (0.86 - ((idx * 29) % 70) / 100.0)
    arr = _radial_glow(arr, gx1, gy1, 680 + (idx % 4) * 55, 480 + (idx % 3) * 45, g1, 0.62, mode="blend")
    arr = _radial_glow(arr, gx2, gy2, 620 + (idx % 3) * 60, 440 + (idx % 4) * 40, g2, 0.56, mode="blend")

    # 丝带状柔和折射光晕
    yc = H * (0.22 + ((idx * 13) % 58) / 100.0)
    arr = _caustic_ribbon(arr, yc, 78, 1.6 + (idx % 3) * 0.4, idx * 0.9, 135, rcol, 0.40, mode="blend")
    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")

    # 2× 超采样精绘几何细节
    S = 2
    ov = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # 微米级坐标点阵（每页不同步长与相位）
    step = (58 + (idx % 4) * 10) * S
    ox = (28 + (idx * 21) % 36) * S
    oy = (24 + (idx * 15) % 32) * S
    for x in range(ox, W * S, step):
        for y in range(oy, H * S, step):
            d.ellipse((x - 1.5 * S, y - 1.5 * S, x + 1.5 * S, y + 1.5 * S), fill=(15, 41, 66, 20))

    # 不同方位的同心波纹光学弧
    corners = [(0.96, -0.04), (0.98, 1.05), (-0.03, 0.98), (-0.02, -0.05), (0.88, 0.12), (0.12, 0.92)]
    cx_f, cy_f = corners[idx % len(corners)]
    cx = (cx_f + (((idx * 7) % 9) - 4) * 0.012) * W * S
    cy = (cy_f + (((idx * 5) % 7) - 3) * 0.012) * H * S
    for i in range(4):
        r = (220 + i * 112 + (idx % 3) * 24) * S
        d.ellipse((cx - r, cy - r, cx + r, cy + r),
                  outline=(acol[0], acol[1], acol[2], max(14, 46 - i * 8)), width=2 * S)

    # 精致建筑几何斜切饰带（顶部极细边线 + 角落微折线）
    d.rectangle((0, 0, W * S, 6 * S), fill=(acol[0], acol[1], acol[2], 145))
    lx = W * S - (160 + (idx % 4) * 28) * S
    d.line([(lx, 0), (W * S, (115 + (idx % 3) * 22) * S)], fill=(acol[0], acol[1], acol[2], 32), width=2 * S)
    d.line([(lx + 42 * S, 0), (W * S, (157 + (idx % 3) * 22) * S)], fill=(acol[0], acol[1], acol[2], 22), width=1 * S)

    # 底部细微水平刻度标尺（与页码区分离，增强科研质感）
    d.line([(56 * S, (H - 36) * S), (W * S - 210 * S, (H - 36) * S)], fill=(15, 41, 66, 26), width=1 * S)
    for tx in range(56 * S, 360 * S, 44 * S):
        d.line([(tx, (H - 40) * S), (tx, (H - 32) * S)], fill=(acol[0], acol[1], acol[2], 70), width=1 * S)

    ov_small = ov.resize((W, H), Image.LANCZOS)
    return Image.alpha_composite(base, ov_small).convert("RGB")


def generate_backgrounds_and_banner() -> None:
    PPT_ASSET.mkdir(parents=True, exist_ok=True)
    DOC_ASSET.mkdir(parents=True, exist_ok=True)
    for old_png in PPT_ASSET.glob("bg_slide_*.png"):
        old_png.unlink()

    for slide_no in range(1, 21):
        if slide_no in DARK_PAGES:
            img = _render_dark_bg(slide_no)
        else:
            img = _render_light_bg(slide_no)
        img.save(PPT_ASSET / f"bg_slide_{slide_no:02d}.jpg", quality=94, optimize=True)
        if slide_no == 1:
            img.save(PPT_ASSET / "bg_hero_prism.png", quality=94)

    # 同步刷新 GitHub README 封面横幅 (1600×520)
    bw, bh = 1600, 520
    bc = _linear_bg(bw, bh, (5, 12, 30), (18, 22, 58), 32)
    bc = _radial_glow(bc, bw * 0.78, bh * 0.45, 520, 380, (20, 184, 166), 0.42)
    bc = _radial_glow(bc, bw * 0.62, bh * 0.72, 460, 320, (139, 92, 246), 0.36)
    bc = _radial_glow(bc, bw * 0.90, bh * 0.22, 340, 240, (56, 189, 248), 0.26)
    bc = _caustic_ribbon(bc, bh * 0.50, 48, 2.0, 0.8, 85, (45, 212, 191), 0.16, x_min_frac=0.45)
    banner = Image.fromarray(np.clip(bc, 0, 255).astype(np.uint8)).convert("RGBA")
    ov = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for i in range(4):
        r = 160 + i * 72
        d.ellipse((bw * 0.82 - r, bh * 0.48 - r, bw * 0.82 + r, bh * 0.48 + r),
                  outline=(94, 234, 212, 46 - i * 9), width=2)
    d.rounded_rectangle((72, 92, 486, 134), radius=20, fill=(20, 184, 166, 56), outline=(94, 234, 212, 180), width=2)
    d.text((94, 100), "LCPG 3D MICROSCOPY  ·  REAL-TIME AI", font=_font(17, bold=True), fill=(94, 234, 212, 255))
    d.text((70, 158), "PolarStereo-Micro", font=_font(68, bold=True), fill=(248, 250, 255, 255))
    d.text((74, 256), "SGBM 双目立体匹配与最小 CNN 帧质量分类联合门控系统", font=_font(26, bold=False), fill=(203, 218, 238, 245))
    d.text((74, 306), "MinimalQualityCNN (24K Params) · StereoSGBM HH4 · Three-State Quality Gate · Offline Desktop", font=_font(18, bold=False), fill=(148, 172, 206, 235))
    pills = ["12/3 Family Split", "24,305-Param CNN", "SGBM HH4 + LRC", "Three-State Gate"]
    px_cur = 74
    for p_txt in pills:
        pw = len(p_txt) * 11 + 38
        d.rounded_rectangle((px_cur, 382, px_cur + pw, 424), radius=14, fill=(255, 255, 255, 22), outline=(94, 234, 212, 95), width=1)
        d.text((px_cur + 19, 391), p_txt, font=_font(17, bold=True), fill=(244, 248, 255, 245))
        px_cur += pw + 16
    Image.alpha_composite(banner, ov).convert("RGB").save(DOC_ASSET / "cover_banner.png", quality=95)
    print("[背景完成] 已生成 bg_slide_01.jpg..bg_slide_20.jpg 与 cover_banner.png")


# ==================== 15 张 300-DPI 科研可视化图 ====================

def _load_scene_data(scene_id: str) -> dict:
    pairs = find_stereo_pairs(MB_ROOT, require_gt=True, subset_hint="trainingQ")
    rec = next(p for p in pairs if p["scene_id"] == scene_id)
    l_bgr = imread_unicode(rec["left_path"])
    r_bgr = imread_unicode(rec["right_path"])
    calib = parse_calibration(rec["calib_path"])
    gt_disp, gt_valid = read_disparity_gt(rec["gt_path"], calib=calib)
    ndisp = round_num_disparities(calib.get("ndisp", 128), l_bgr.shape[1])
    return dict(rec=rec, l_bgr=l_bgr, r_bgr=r_bgr, calib=calib, gt=gt_disp, gt_valid=gt_valid, ndisp=ndisp)


def make_vis_s01_hero_3d(ad: dict) -> None:
    """封面右侧：基于 Adirondack 真实 disp0GT.pfm 的 3D 视差地形浮雕。"""
    disp = ad["gt"].copy()
    valid = ad["gt_valid"].copy()
    # 用局部中值/近邻填补极少数遮挡空洞，避免 3D 表面破洞锯齿
    med = float(np.nanmedian(disp[valid]))
    disp_f = np.where(valid, disp, np.nan)
    h, w = disp_f.shape
    step = 6
    Z = disp_f[::step, ::step]
    mask = np.isfinite(Z)
    Z_clean = np.where(mask, Z, np.nan)
    # 轻量高斯平滑（按掩膜归一化）
    wmask = mask.astype(np.float32)
    z0 = np.where(mask, Z, 0.0).astype(np.float32)
    num = cv2.GaussianBlur(z0, (5, 5), 1.0)
    den = cv2.GaussianBlur(wmask, (5, 5), 1.0)
    Z_sm = np.where(den > 0.15, num / np.maximum(den, 1e-6), med * 0.45)
    lo, hi = np.percentile(Z_sm, [2, 98])
    Z_sm = np.clip(Z_sm, lo, hi)
    Z_fill = Z_sm.copy()
    Z_min = lo - (hi - lo) * 0.42

    ny, nx = Z_fill.shape
    xs = np.linspace(0, 1, nx)
    ys = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(xs, ys)

    fig = plt.figure(figsize=(6.4, 5.4), dpi=300)
    fig.patch.set_alpha(0.0)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor((0, 0, 0, 0))

    # 自定义高对比光学青→电蓝→紫→玫→琥珀色带
    cmap = LinearSegmentedColormap.from_list(
        "optic_prism",
        ["#0E2A47", "#0EA5E9", "#14B8A6", "#A78BFA", "#F472B6", "#FDE047"],
    )
    norm = Normalize(vmin=lo, vmax=hi)
    colors = cmap(norm(Z_fill))
    ax.plot_surface(
        X, 1.0 - Y, Z_fill,
        facecolors=colors, rstride=2, cstride=2,
        linewidth=0.22, edgecolor=(1, 1, 1, 0.14),
        antialiased=True, shade=True, alpha=0.96,
    )
    # 底部等高线投影增强空间纵深
    ax.contour(X, 1.0 - Y, Z_fill, levels=10, zdir="z", offset=Z_min,
               cmap=cmap, linewidths=1.1, alpha=0.82)
    ax.set_zlim(Z_min, hi * 1.04)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.view_init(elev=28, azim=-128)
    ax.set_axis_off()
    ax.set_box_aspect((1.18, 0.92, 0.56))
    plt.subplots_adjust(left=-0.10, right=1.10, top=1.08, bottom=-0.08)
    fig.savefig(PPT_ASSET / "vis_s01_hero_3d.png", transparent=True, dpi=300)
    plt.close(fig)


def make_vis_s02_gate_strip(pi: dict, jt: dict) -> None:
    """第 02 页底部：Pipes 正常放行 vs 暗帧拦截真实对比微条。"""
    setup_matplotlib_chinese()
    cases = {c["condition"]: c for c in jt["middlebury_test_cases"] if c["scene_id"] == "Pipes"}
    cfg = SGBMConfig(num_disparities=pi["ndisp"], block_size=5, use_lrc_median=False)
    res_n = compute_sgbm_disparity(pi["l_bgr"], pi["r_bgr"], cfg)
    disp_n = _bgr2rgb(colorize_disparity(res_n["disparity"], res_n["valid_mask"], vmin=0, vmax=pi["ndisp"]))

    rng = np.random.default_rng(7)
    dark_l, dark_r = apply_synthetic_degradation(pi["l_bgr"], pi["r_bgr"], "underexposed", rng)
    res_d = compute_sgbm_disparity(dark_l, dark_r, cfg)
    disp_d = _bgr2rgb(colorize_disparity(res_d["disparity"], res_d["valid_mask"], vmin=0, vmax=pi["ndisp"]))
    # 添加醒目半透明红遮罩表示被 CNN 拦截
    disp_d_blocked = (disp_d.astype(np.float32) * 0.42 + np.array([190, 18, 60], dtype=np.float32) * 0.58).astype(np.uint8)

    fig, ax = plt.subplots(figsize=(7.6, 1.55), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.05)
    ax.axis("off")

    def draw_img(arr, x, y, w, h, ec, lw=1.6):
        ax.imshow(arr, extent=(x, x + w, y, y + h), aspect="auto", zorder=2)
        ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, ec=ec, lw=lw, zorder=3))

    # 左侧：正常放行组
    ax.add_patch(FancyBboxPatch((0.08, 0.12), 4.66, 1.80, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc="#ECFDF5", ec="#0D9488", lw=1.3, zorder=0))
    draw_img(_bgr2rgb(pi["l_bgr"]), 0.20, 0.48, 1.56, 1.06, "#0D9488")
    ax.text(0.98, 0.28, "Pipes 正常帧", ha="center", va="center", fontsize=9.8, color="#0F2942", fontweight="bold")
    ax.annotate("", xy=(2.92, 1.01), xytext=(1.82, 1.01),
                arrowprops=dict(arrowstyle="-|>", color="#0D9488", lw=2.2))
    ax.text(2.37, 1.38, f"放行 √\np={cases['normal']['cnn_probability']:.3f}", ha="center", va="center",
            fontsize=9.2, color="#0F766E", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#0D9488", lw=1.1))
    draw_img(disp_n, 2.98, 0.48, 1.56, 1.06, "#0D9488")
    ax.text(3.76, 0.28, "输出可信视差", ha="center", va="center", fontsize=9.8, color="#0F766E", fontweight="bold")

    # 右侧：异常拦截组
    ax.add_patch(FancyBboxPatch((5.26, 0.12), 4.66, 1.80, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc="#FFF1F2", ec="#BE123C", lw=1.3, zorder=0))
    draw_img(_bgr2rgb(dark_l), 5.38, 0.48, 1.56, 1.06, "#BE123C")
    ax.text(6.16, 0.28, "欠曝退化帧", ha="center", va="center", fontsize=9.8, color="#0F2942", fontweight="bold")
    ax.annotate("", xy=(8.10, 1.01), xytext=(7.00, 1.01),
                arrowprops=dict(arrowstyle="-|>", color="#BE123C", lw=2.2))
    ax.text(7.55, 1.38, f"拦截 ×\np={cases['underexposed']['cnn_probability']:.3f}", ha="center", va="center",
            fontsize=9.2, color="#BE123C", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#BE123C", lw=1.1))
    draw_img(disp_d_blocked, 8.16, 0.48, 1.56, 1.06, "#BE123C")
    ax.text(8.94, 1.01, "已阻断\n不输出深度", ha="center", va="center", fontsize=9.8, color="white", fontweight="bold", zorder=4)
    ax.text(8.94, 0.28, "建议重新采集", ha="center", va="center", fontsize=9.8, color="#BE123C", fontweight="bold")

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(PPT_ASSET / "vis_s02_gate_strip.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_vis_s03_lcpg_optics() -> None:
    """第 03 页左侧：单物镜 + LCPG 液晶偏振光栅分时双视角光学原理图。"""
    setup_matplotlib_chinese()
    fig, ax = plt.subplots(figsize=(6.4, 3.15), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(-0.25, 10.35)
    ax.set_ylim(-0.08, 5.08)
    ax.axis("off")

    # 背景微网格
    for gx in np.linspace(0.5, 9.5, 19):
        ax.plot([gx, gx], [0.25, 4.65], color="#E2E8F0", lw=0.5, zorder=0)
    for gy in np.linspace(0.5, 4.5, 9):
        ax.plot([0.25, 9.75], [gy, gy], color="#E2E8F0", lw=0.5, zorder=0)

    # 主光轴
    ax.plot([0.4, 9.5], [2.45, 2.45], ls="--", color="#94A3B8", lw=1.0, zorder=1)

    # 1. 微观台阶样本表面
    sx = [0.65, 0.90, 0.90, 1.05, 1.05, 0.90, 0.90, 0.65]
    sy = [1.45, 1.45, 2.00, 2.00, 2.90, 2.90, 3.45, 3.45]
    ax.fill(sx, sy, color="#334155", alpha=0.88, zorder=3)
    ax.plot([1.05, 1.05], [2.45, 2.45], "o", color="#F59E0B", ms=8, mec="white", mew=1.2, zorder=6)
    ax.text(0.85, 3.92, "被测微结构\n(物点 P)", ha="center", va="center", fontsize=10.6, fontweight="bold", color="#0F2942")

    # 2. 单显微物镜（双凸透镜）
    lens = patches.Ellipse((2.95, 2.45), 0.56, 2.45, fc="#DBEAFE", ec="#0284C7", lw=2.0, alpha=0.90, zorder=4)
    ax.add_patch(lens)
    ax.text(2.95, 0.80, "单显微物镜\n(共用光路)", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0369A1")

    # 3. LCPG 液晶偏振光栅
    lcpg = FancyBboxPatch((4.62, 1.25), 0.42, 2.40, boxstyle="round,pad=0.02,rounding_size=0.08",
                          fc="#EDE9FE", ec="#6D28D9", lw=2.0, zorder=4)
    ax.add_patch(lcpg)
    for yy in np.linspace(1.50, 3.40, 8):
        ax.plot([4.67, 4.99], [yy, yy + 0.08], color="#7C3AED", lw=1.1, zorder=5)
    ax.text(4.83, 4.22, "LCPG 液晶偏振光栅\n(通电切换 ±1 级衍射)", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color="#5B21B6",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F5F3FF", ec="#A78BFA", lw=1.0))

    # 4. 成像透镜（简洁汇聚）
    ilens = patches.Ellipse((6.85, 2.45), 0.42, 2.35, fc="#CCFBF1", ec="#0D9488", lw=1.8, alpha=0.88, zorder=4)
    ax.add_patch(ilens)
    ax.text(6.85, 0.80, "成像镜组", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#0F766E")

    # 5. CMOS 相机靶面
    ax.add_patch(patches.Rectangle((8.55, 1.15), 0.24, 2.60, fc="#0F2942", ec="#334155", lw=1.5, zorder=4))
    ax.text(8.70, 4.22, "CMOS 相机\n交替拍 A / B", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0F2942",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CBD5E1", lw=0.9))

    # +1 级光路（青色，帧 A）
    ax.plot([1.05, 2.95, 4.83, 6.85, 8.55], [2.45, 3.05, 3.05, 3.25, 2.86], color="#0D9488", lw=2.3, zorder=3, label="+1 级衍射 (帧 A)")
    ax.plot([1.05, 2.95, 4.83, 6.85, 8.55], [2.45, 2.45, 2.45, 2.95, 2.86], color="#0D9488", lw=1.4, alpha=0.65, zorder=3)
    # -1 级光路（紫色，帧 B）
    ax.plot([1.05, 2.95, 4.83, 6.85, 8.55], [2.45, 1.85, 1.85, 1.65, 2.02], color="#7C3AED", lw=2.3, zorder=3, ls="-", label="-1 级衍射 (帧 B)")
    ax.plot([1.05, 2.95, 4.83, 6.85, 8.55], [2.45, 2.45, 2.45, 1.95, 2.02], color="#7C3AED", lw=1.4, alpha=0.65, zorder=3)

    # 靶面上两个像点与视差 d
    ax.plot(8.55, 2.86, "o", color="#14B8A6", ms=7.5, mec="white", mew=1.2, zorder=6)
    ax.plot(8.55, 2.02, "o", color="#8B5CF6", ms=7.5, mec="white", mew=1.2, zorder=6)
    ax.annotate("", xy=(9.06, 2.86), xytext=(9.06, 2.02),
                arrowprops=dict(arrowstyle="<->", color="#BE123C", lw=2.0))
    ax.text(9.62, 2.44, "视差\nd", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#BE123C")
    ax.text(7.72, 3.28, "帧 A", ha="center", va="center", fontsize=9.8, color="#0F766E", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="#ECFDF5", ec="#0D9488", lw=0.8), zorder=6)
    ax.text(7.72, 1.58, "帧 B", ha="center", va="center", fontsize=9.8, color="#6D28D9", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="#F5F3FF", ec="#7C3AED", lw=0.8), zorder=6)

    leg = ax.legend(loc="lower left", bbox_to_anchor=(0.01, -0.01), frameon=True, facecolor="white",
                    edgecolor="#CBD5E1", fontsize=9.8, ncol=2)
    for t in leg.get_texts():
        t.set_fontweight("bold")
    plt.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(PPT_ASSET / "vis_s03_lcpg_optics.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_vis_s03_silent_fail(pi: dict) -> None:
    """第 03 页右侧深色风险卡内：模糊退化左图 + SGBM 静默出错的假彩色视差图。"""
    setup_matplotlib_chinese()
    rng = np.random.default_rng(11)
    blur_l, blur_r = apply_synthetic_degradation(pi["l_bgr"], pi["r_bgr"], "gaussian_blur", rng)
    cfg = SGBMConfig(num_disparities=pi["ndisp"], block_size=5, use_lrc_median=False)
    res_b = compute_sgbm_disparity(blur_l, blur_r, cfg)
    disp_b = _bgr2rgb(colorize_disparity(res_b["disparity"], res_b["valid_mask"], vmin=0, vmax=pi["ndisp"]))

    fig, axes = plt.subplots(1, 2, figsize=(4.9, 1.85), dpi=300)
    fig.patch.set_facecolor("#0C1930")
    for ax in axes:
        ax.axis("off")
    axes[0].imshow(_bgr2rgb(blur_l))
    axes[0].set_title("退化输入（离焦/模糊）", fontsize=10.6, fontweight="bold", color="#E2E8F0", pad=5)
    axes[1].imshow(disp_b)
    axes[1].set_title(f"SGBM 静默输出（有效 {res_b['valid_ratio']*100:.1f}%）", fontsize=10.2, fontweight="bold", color="#FDA4AF", pad=5)
    fig.text(0.5, 0.055, "[风险] 程序无报错，但深度大面积失真", ha="center", va="center",
             fontsize=10.4, fontweight="bold", color="#5EEAD4")
    plt.subplots_adjust(left=0.02, right=0.98, top=0.81, bottom=0.17, wspace=0.06)
    fig.savefig(PPT_ASSET / "vis_s03_silent_fail.png", dpi=300, facecolor="#0C1930")
    plt.close(fig)


def make_vis_s04_inverse_curve() -> None:
    """第 04 页右下：z_norm = 10 / d 反比关系曲线，高亮 d=10, 20, 40。"""
    setup_matplotlib_chinese()
    d = np.linspace(6.5, 50.0, 300)
    z = 10.0 / d

    fig, ax = plt.subplots(figsize=(5.35, 2.32), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.fill_between(d, 0, z, color="#0D9488", alpha=0.14)
    ax.plot(d, z, color="#0D9488", lw=2.6, label=r"$z_{\mathrm{norm}} = 10 / d$")

    pts = [(10, 1.00, "#BE123C", (5.5, 0.14)), (20, 0.50, "#6D28D9", (4.5, 0.24)), (40, 0.25, "#0284C7", (-6.5, 0.30))]
    for px, py, col, (dx, dy) in pts:
        ax.plot([px, px], [0, py], ls=":", color=col, lw=1.4, alpha=0.75)
        ax.plot([6.5, px], [py, py], ls=":", color=col, lw=1.4, alpha=0.75)
        ax.scatter([px], [py], s=92, color=col, edgecolors="white", linewidth=1.8, zorder=5)
        ax.annotate(
            f"d={px} px → z={py:.2f}",
            xy=(px, py), xytext=(px + dx, py + dy),
            fontsize=10.2, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, lw=1.2),
            arrowprops=dict(arrowstyle="-", color=col, lw=1.2),
        )

    ax.set_xlim(6.5, 50.0)
    ax.set_ylim(0, 1.72)
    ax.set_xlabel("像素视差 d (px)", fontsize=11.0, fontweight="bold", color="#0F2942")
    ax.set_ylabel("归一化深度 (f·b 固定)", fontsize=10.8, fontweight="bold", color="#0F2942")
    ax.set_title("视差翻倍，对应距离减半（反比缩放）", fontsize=12.0, fontweight="bold", color="#0F2942", pad=6)
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(labelsize=9.8, colors="#334155")
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("bold")
    plt.tight_layout(pad=0.45)
    fig.savefig(PPT_ASSET / "vis_s04_inverse_curve.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_vis_s05_triangulation() -> None:
    """第 05 页左侧：双目三角测距相似三角形几何光路推导图。"""
    setup_matplotlib_chinese()
    fig, ax = plt.subplots(figsize=(5.85, 4.10), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(-1.72, 6.88)
    ax.set_ylim(-0.92, 5.42)
    ax.axis("off")

    OL = np.array([1.0, 0.55])
    OR = np.array([4.6, 0.55])
    P = np.array([2.55, 4.50])
    f_h = 1.25
    yf = OL[1] + f_h
    # 计算光线与成像平面交点
    xL = OL[0] + (P[0] - OL[0]) * f_h / (P[1] - OL[1])
    xR = OR[0] + (P[0] - OR[0]) * f_h / (P[1] - OR[1])

    # 相似三角形浅色填充
    ax.add_patch(Polygon([OL, OR, P], closed=True, fc="#CCFBF1", alpha=0.35, ec="none", zorder=1))
    ax.add_patch(Polygon([[xL, yf], [xR, yf], P], closed=True, fc="#EDE9FE", alpha=0.62, ec="none", zorder=2))

    # 深度轴参考线
    ax.plot([P[0], P[0]], [OL[1], P[1]], ls="--", color="#64748B", lw=1.3, zorder=2)
    ax.text(P[0], 2.72, "深度 Z", ha="center", va="center", fontsize=11.4, fontweight="bold", color="#0F2942",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#94A3B8", lw=0.9), zorder=5)

    # 基线与成像平面
    ax.plot([-0.6, 6.1], [OL[1], OL[1]], color="#334155", lw=1.8, zorder=3)
    ax.annotate("", xy=(OR[0], OL[1] - 0.50), xytext=(OL[0], OL[1] - 0.50),
                arrowprops=dict(arrowstyle="<->", color="#0F2942", lw=2.2))
    ax.text((OL[0] + OR[0]) / 2, OL[1] - 0.85, "基线 b", ha="center", va="center",
            fontsize=11.8, fontweight="bold", color="#0F2942")

    # 左/右像平面线段
    ax.plot([0.1, 2.2], [yf, yf], color="#0D9488", lw=3.0, zorder=3)
    ax.plot([3.3, 5.7], [yf, yf], color="#6D28D9", lw=3.0, zorder=3)
    ax.plot([2.2, 3.3], [yf, yf], color="#94A3B8", lw=1.2, ls=":", zorder=3)
    ax.text(-0.08, yf + 0.04, "像平面\nZ = f", ha="right", va="center", fontsize=10.2, fontweight="bold", color="#334155")

    # 焦距标尺
    ax.annotate("", xy=(-0.45, yf), xytext=(-0.45, OL[1]),
                arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.6))
    ax.text(-0.60, (OL[1] + yf) / 2, "f", ha="right", va="center", fontsize=12.6, fontweight="bold", color="#0F2942")

    # 主光线
    ax.plot([OL[0], P[0]], [OL[1], P[1]], color="#0D9488", lw=2.4, zorder=4)
    ax.plot([OR[0], P[0]], [OR[1], P[1]], color="#6D28D9", lw=2.4, zorder=4)
    ax.plot([OL[0], OL[0]], [OL[1], yf + 0.12], ls=":", color="#0D9488", lw=1.2)
    ax.plot([OR[0], OR[0]], [OR[1], yf + 0.12], ls=":", color="#6D28D9", lw=1.2)

    # 标记关键点
    ax.scatter([OL[0]], [OL[1]], s=95, color="#0D9488", edgecolors="white", lw=1.5, zorder=6)
    ax.scatter([OR[0]], [OR[1]], s=95, color="#6D28D9", edgecolors="white", lw=1.5, zorder=6)
    ax.scatter([P[0]], [P[1]], s=120, color="#BE123C", edgecolors="white", lw=1.6, zorder=6)
    ax.scatter([xL], [yf], s=68, color="#0D9488", edgecolors="white", lw=1.2, zorder=6)
    ax.scatter([xR], [yf], s=68, color="#6D28D9", edgecolors="white", lw=1.2, zorder=6)

    ax.text(OL[0], OL[1] - 0.14, r"$O_L(0, 0)$", ha="center", va="top", fontsize=11.0, fontweight="bold", color="#0F766E")
    ax.text(OR[0], OR[1] - 0.14, r"$O_R(b, 0)$", ha="center", va="top", fontsize=11.0, fontweight="bold", color="#5B21B6")
    ax.text(P[0], P[1] + 0.22, r"物点 $P(X, Z)$", ha="center", va="bottom", fontsize=12.6, fontweight="bold", color="#BE123C")
    ax.text(xL - 0.12, yf + 0.20, r"$x_L$", ha="right", va="bottom", fontsize=11.6, fontweight="bold", color="#0F766E")
    ax.text(xR + 0.12, yf + 0.20, r"$x_R$", ha="left", va="bottom", fontsize=11.6, fontweight="bold", color="#5B21B6")

    # 顶角视差提示卡
    ax.text(5.05, 3.82,
            "相似三角形：\n"
            r"$\frac{x_L}{f} = \frac{X}{Z},\ \frac{x_R}{f} = \frac{X-b}{Z}$"
            "\n\n相减消去 X：\n"
            r"$d = x_L - x_R = \frac{f \cdot b}{Z}$",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F2942",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#0D9488", lw=1.6), zorder=6)

    ax.set_title("双目三角测距与视差几何推导", fontsize=13.2, fontweight="bold", color="#0F2942", pad=4)
    plt.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.04)
    fig.savefig(PPT_ASSET / "vis_s05_triangulation.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_vis_s06_pinhole_vs_telecentric() -> None:
    """第 06 页右上：普通针孔透视光路 vs 远心显微平行光路对比。"""
    setup_matplotlib_chinese()
    fig, axes = plt.subplots(1, 2, figsize=(5.55, 2.28), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # 左：针孔透视
    ax = axes[0]
    ax.set_facecolor("#F0F9FF")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 3.1)
    ax.axis("off")
    ax.plot([2.5, 2.5], [0.4, 2.6], color="#0284C7", lw=2.2, ls="--")
    ax.plot([0.5, 2.5, 4.4], [2.25, 1.5, 0.95], color="#0284C7", lw=1.8)
    ax.plot([0.5, 2.5, 4.4], [0.75, 1.5, 2.05], color="#0D9488", lw=1.8)
    ax.plot([0.5, 4.4], [1.5, 1.5], color="#94A3B8", lw=0.9, ls=":")
    ax.scatter([2.5], [1.5], s=55, color="#0F2942", zorder=5)
    ax.text(2.5, 2.78, "针孔透视光路（汇聚）", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0369A1")
    ax.text(2.5, 0.24, r"反比：$z = f\cdot b / (d + d_{\mathrm{offs}})$", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color="#0F2942")

    # 右：远心显微
    ax = axes[1]
    ax.set_facecolor("#F5F3FF")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 3.1)
    ax.axis("off")
    ax.add_patch(patches.Ellipse((2.15, 1.5), 0.36, 1.85, fc="#DDD6FE", ec="#6D28D9", lw=1.6, zorder=3))
    ax.plot([3.7, 3.7], [0.55, 1.15], color="#334155", lw=3.0)
    ax.plot([3.7, 3.7], [1.85, 2.45], color="#334155", lw=3.0)
    ax.plot([0.45, 2.15, 3.7, 4.55], [2.15, 2.15, 1.5, 1.15], color="#6D28D9", lw=1.8)
    ax.plot([0.45, 2.15, 3.7, 4.55], [0.85, 0.85, 1.5, 1.85], color="#BE123C", lw=1.8)
    ax.plot([0.45, 4.55], [1.5, 1.5], color="#94A3B8", lw=0.9, ls=":")
    ax.text(2.5, 2.78, "远心显微（平行主光线）", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#5B21B6")
    ax.text(2.5, 0.24, "近似线性：须台阶实测标定", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color="#881337")

    plt.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.04, wspace=0.06)
    fig.savefig(PPT_ASSET / "vis_s06_pinhole_vs_telecentric.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_vis_s09_sgbm_flow(ad: dict) -> None:
    """第 09 页（深色开篇）：5 阶段真实 SGBM 数据流水线（透明底亮字）。"""
    setup_matplotlib_chinese()
    cfg_raw = SGBMConfig(num_disparities=ad["ndisp"], block_size=5, use_lrc_median=False)
    cfg_flt = SGBMConfig(num_disparities=ad["ndisp"], block_size=5, use_lrc_median=True)
    r_raw = compute_sgbm_disparity(ad["l_bgr"], ad["r_bgr"], cfg_raw)
    r_flt = compute_sgbm_disparity(ad["l_bgr"], ad["r_bgr"], cfg_flt)

    gray_l = cv2.cvtColor(ad["l_bgr"], cv2.COLOR_BGR2GRAY)
    disp_raw = _bgr2rgb(colorize_disparity(r_raw["disparity"], r_raw["valid_mask"], vmin=0, vmax=ad["ndisp"]))
    disp_flt = _bgr2rgb(colorize_disparity(r_flt["disparity"], r_flt["valid_mask"], vmin=0, vmax=ad["ndisp"]))
    vmask = np.zeros((*r_raw["valid_mask"].shape, 3), dtype=np.uint8)
    vmask[r_raw["valid_mask"]] = [45, 212, 191]
    vmask[~r_raw["valid_mask"]] = [15, 23, 42]

    fig = plt.figure(figsize=(12.2, 2.35), dpi=300)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 2.35)
    ax.axis("off")

    stages = [
        (0.18, "① 左右灰度输入", "im0 / im1 灰度化", "#38BDF8"),
        (2.60, "② 代价聚合 HH4", "5×5 窗 · P1/P2 平滑", "#A78BFA"),
        (5.02, "③ 原始浮点视差", "raw / 16 (px)", "#14B8A6"),
        (7.44, "④ 有效掩膜筛选", f"valid = {r_raw['valid_ratio']*100:.1f}%", "#34D399"),
        (9.86, "⑤ LRC + 中值清洗", f"EPE 降至 1.348 px", "#F472B6"),
    ]
    cw, ch = 2.02, 2.04
    y0 = 0.15

    for idx, (sx, ttl, sub, col) in enumerate(stages):
        ax.add_patch(FancyBboxPatch((sx, y0), cw, ch, boxstyle="round,pad=0.02,rounding_size=0.10",
                                    fc=(0.07, 0.13, 0.24, 0.86), ec=col, lw=1.8, zorder=1))
        ax.text(sx + cw / 2, y0 + ch - 0.24, ttl, ha="center", va="center",
                fontsize=11.4, fontweight="bold", color="#F8FAFC", zorder=3)
        ax.text(sx + cw / 2, y0 + 0.19, sub, ha="center", va="center",
                fontsize=9.9, fontweight="bold", color=col, zorder=3)
        if idx < 4:
            ax.annotate("", xy=(stages[idx + 1][0] - 0.04, y0 + ch / 2), xytext=(sx + cw + 0.04, y0 + ch / 2),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=col, lw=2.4), zorder=5)

    # 填入各阶段真实图像
    ix_pad, iy0, ih = 0.14, y0 + 0.37, 1.18
    ax.imshow(gray_l, cmap="gray", extent=(stages[0][0] + ix_pad, stages[0][0] + cw - ix_pad, iy0, iy0 + ih), aspect="auto", zorder=2)
    ax.imshow(disp_raw, extent=(stages[2][0] + ix_pad, stages[2][0] + cw - ix_pad, iy0, iy0 + ih), aspect="auto", zorder=2)
    ax.imshow(vmask, extent=(stages[3][0] + ix_pad, stages[3][0] + cw - ix_pad, iy0, iy0 + ih), aspect="auto", zorder=2)
    ax.imshow(disp_flt, extent=(stages[4][0] + ix_pad, stages[4][0] + cw - ix_pad, iy0, iy0 + ih), aspect="auto", zorder=2)

    # 阶段 ② 绘制 3D 代价立方体 + 4 方向聚合箭头示意
    bx = stages[1][0] + 0.42
    by = iy0 + 0.18
    for k, cc in enumerate(["#312E81", "#4C1D95", "#6D28D9", "#8B5CF6"]):
        off = k * 0.10
        ax.add_patch(patches.Rectangle((bx + off, by + off), 0.72, 0.62, fc=cc, ec="#DDD6FE", lw=1.0, alpha=0.88, zorder=2 + k * 0.1))
    # 4 向聚合箭头
    cx_h, cy_h = bx + 0.66, by + 0.61
    for dx, dy in [(-0.42, 0), (0.42, 0), (0, -0.34), (0, 0.34)]:
        ax.annotate("", xy=(cx_h + dx * 0.25, cy_h + dy * 0.25), xytext=(cx_h + dx, cy_h + dy),
                    arrowprops=dict(arrowstyle="-|>", color="#5EEAD4", lw=1.6), zorder=6)
    ax.text(cx_h, cy_h, "HH4", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#FFFFFF", zorder=7)

    fig.savefig(PPT_ASSET / "vis_s09_sgbm_flow.png", transparent=True, dpi=300)
    plt.close(fig)


def make_vis_s10_sgbm_params() -> None:
    """第 10 页右上：P1/P2 平滑惩罚阶梯图 + HH4 四方向聚合罗盘。"""
    setup_matplotlib_chinese()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.55, 2.02), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # 左：P1 / P2 惩罚阶梯
    dd = np.array([0, 1, 2, 3, 4])
    pen = np.array([0, 200, 800, 800, 800])
    cols = ["#10B981", "#0284C7", "#BE123C", "#BE123C", "#BE123C"]
    bars = ax1.bar(dd, pen, color=cols, width=0.64, edgecolor="white", lw=0.8)
    ax1.set_xticks(dd)
    ax1.set_xticklabels(["0", "1", "2", "3", "≥4"], fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0, 1120)
    ax1.set_title("视差跳变惩罚 (bs=5)", fontsize=10.8, fontweight="bold", color="#0F2942", pad=5)
    ax1.set_xlabel("相邻像素 |Δd|", fontsize=9.8, fontweight="bold", color="#334155")
    ax1.set_ylabel("代价惩罚", fontsize=9.8, fontweight="bold", color="#334155")
    ax1.text(1, 245, "P1=200", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color="#0369A1")
    ax1.text(3, 845, "P2=800", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color="#BE123C")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(labelsize=9.2)
    for lbl in ax1.get_yticklabels():
        lbl.set_fontweight("bold")
    ax1.grid(axis="y", ls="--", alpha=0.35)

    # 右：HH4 四方向罗盘
    ax2.set_facecolor("#F8FAFC")
    ax2.set_xlim(-1.25, 1.25)
    ax2.set_ylim(-1.25, 1.25)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.add_patch(patches.Circle((0, 0), 0.96, fc="#ECFEFF", ec="#0D9488", lw=1.2, ls="--"))
    # 5x5 像素点格中心
    for i in np.linspace(-0.22, 0.22, 5):
        for j in np.linspace(-0.22, 0.22, 5):
            ax2.plot(i, j, "s", ms=2.1, color="#0F2942", alpha=0.65)
    for dx, dy in [(1.02, 0), (-1.02, 0), (0, 1.02), (0, -1.02)]:
        ax2.annotate("", xy=(dx * 0.34, dy * 0.34), xytext=(dx, dy),
                     arrowprops=dict(arrowstyle="-|>", color="#0D9488", lw=2.2))
    ax2.set_title("HH4 四方向聚合", fontsize=10.8, fontweight="bold", color="#0F2942", pad=5)

    plt.tight_layout(pad=0.35)
    fig.savefig(PPT_ASSET / "vis_s10_sgbm_params.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_vis_s11_valid_mask(ad: dict) -> None:
    """第 11 页右上：Adirondack 原始 SGBM 视差彩图 vs valid_mask 有效掩膜。"""
    setup_matplotlib_chinese()
    cfg = SGBMConfig(num_disparities=ad["ndisp"], block_size=5, use_lrc_median=False)
    res = compute_sgbm_disparity(ad["l_bgr"], ad["r_bgr"], cfg)
    disp_c = _bgr2rgb(colorize_disparity(res["disparity"], res["valid_mask"], vmin=0, vmax=ad["ndisp"]))
    vmask = np.zeros((*res["valid_mask"].shape, 3), dtype=np.uint8)
    vmask[res["valid_mask"]] = [20, 184, 166]
    vmask[~res["valid_mask"]] = [30, 41, 59]

    fig, axes = plt.subplots(1, 2, figsize=(4.55, 2.02), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    for ax in axes:
        ax.axis("off")
    axes[0].imshow(disp_c)
    axes[0].set_title("浮点视差 (raw / 16)", fontsize=10.4, fontweight="bold", color="#0F2942", pad=5)
    axes[1].imshow(vmask)
    axes[1].set_title(f"valid_mask ({res['valid_ratio']*100:.1f}%)", fontsize=10.4, fontweight="bold", color="#0F766E", pad=5)
    fig.text(0.75, 0.055, "青: 有效   深灰: 无效 NaN", ha="center", va="center",
             fontsize=9.4, fontweight="bold", color="#334155")
    plt.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.13, wspace=0.06)
    fig.savefig(PPT_ASSET / "vis_s11_valid_mask.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_vis_s12_lrc_compare(ad: dict) -> None:
    """第 12 页右上：Adirondack 椅子与书本边缘局部放大（默认 vs LRC+中值）。"""
    setup_matplotlib_chinese()
    cfg_raw = SGBMConfig(num_disparities=ad["ndisp"], block_size=5, use_lrc_median=False)
    cfg_flt = SGBMConfig(num_disparities=ad["ndisp"], block_size=5, use_lrc_median=True)
    r_raw = compute_sgbm_disparity(ad["l_bgr"], ad["r_bgr"], cfg_raw)
    r_flt = compute_sgbm_disparity(ad["l_bgr"], ad["r_bgr"], cfg_flt)

    h, w = r_raw["disparity"].shape
    # 选取椅背与红布遮挡明显的局部区域
    y0, y1 = int(h * 0.25), int(h * 0.80)
    x0, x1 = int(w * 0.20), int(w * 0.72)

    c_raw = _bgr2rgb(colorize_disparity(r_raw["disparity"], r_raw["valid_mask"], vmin=0, vmax=ad["ndisp"]))[y0:y1, x0:x1]
    c_flt = _bgr2rgb(colorize_disparity(r_flt["disparity"], r_flt["valid_mask"], vmin=0, vmax=ad["ndisp"]))[y0:y1, x0:x1]

    fig, axes = plt.subplots(1, 2, figsize=(4.55, 2.02), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    for ax in axes:
        ax.axis("off")
    axes[0].imshow(c_raw)
    axes[0].set_title(f"默认 bs=5 ({r_raw['valid_ratio']*100:.1f}%)", fontsize=10.2, fontweight="bold", color="#BE123C", pad=5)
    axes[1].imshow(c_flt)
    axes[1].set_title(f"LRC+中值 ({r_flt['valid_ratio']*100:.1f}%)", fontsize=10.2, fontweight="bold", color="#0F766E", pad=5)
    fig.text(0.50, 0.055, "遮挡与孤立噪点置 NaN，边缘更干净", ha="center", va="center",
             fontsize=9.4, fontweight="bold", color="#334155")
    plt.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.13, wspace=0.06)
    fig.savefig(PPT_ASSET / "vis_s12_lrc_compare.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_vis_s13_depth_preview(ad: dict) -> None:
    """第 13 页右上：使用 estimate_pinhole_depth 计算的 Adirondack 真实针孔近似深度图。"""
    setup_matplotlib_chinese()
    cfg = SGBMConfig(num_disparities=ad["ndisp"], block_size=5, use_lrc_median=True)
    res = compute_sgbm_disparity(ad["l_bgr"], ad["r_bgr"], cfg)
    depth, _ = estimate_pinhole_depth(res["disparity"], ad["calib"], scale_factor=res["scale_factor"])

    d_mm = depth.copy() if depth is not None else res["disparity"].copy()
    valid = np.isfinite(d_mm)
    lo, hi = np.percentile(d_mm[valid], [2, 95])
    cmap = plt.cm.viridis_r.copy()
    cmap.set_bad("#E2E8F0")

    fig, ax = plt.subplots(figsize=(4.55, 2.08), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    im = ax.imshow(np.where(valid, d_mm, np.nan), cmap=cmap, vmin=lo, vmax=hi)
    ax.axis("off")
    ax.set_title("近似深度 (浅灰=NaN 保护区)", fontsize=10.4, fontweight="bold", color="#0F2942", pad=5)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("相对深度 (mm)", fontsize=9.6, fontweight="bold", color="#334155")
    cb.ax.tick_params(labelsize=9.0)
    for lbl in cb.ax.get_yticklabels():
        lbl.set_fontweight("bold")
    plt.subplots_adjust(left=0.02, right=0.84, top=0.83, bottom=0.04)
    fig.savefig(PPT_ASSET / "vis_s13_depth_preview.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_vis_s15_cnn_arch(ad: dict) -> None:
    """第 15 页左上：等轴测 3D 特征张量架构图（双目拼合 6 通道 MinimalQualityCNN）。"""
    setup_matplotlib_chinese()
    fig, ax = plt.subplots(figsize=(7.65, 3.00), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.75)
    ax.axis("off")

    def draw_cube(x, y, w, h, depth_x, depth_y, fc_front, fc_top, fc_side, ec):
        # 顶面
        ax.add_patch(Polygon([(x, y + h), (x + depth_x, y + h + depth_y),
                              (x + w + depth_x, y + h + depth_y), (x + w, y + h)],
                             closed=True, fc=fc_top, ec=ec, lw=1.1, zorder=3))
        # 右侧面
        ax.add_patch(Polygon([(x + w, y), (x + w + depth_x, y + depth_y),
                              (x + w + depth_x, y + h + depth_y), (x + w, y + h)],
                             closed=True, fc=fc_side, ec=ec, lw=1.1, zorder=3))
        # 正面
        ax.add_patch(patches.Rectangle((x, y), w, h, fc=fc_front, ec=ec, lw=1.3, zorder=4))

    # 真实左右图缩略输入
    img_l = _bgr2rgb(cv2.resize(ad["l_bgr"], (128, 128)))
    img_r = _bgr2rgb(cv2.resize(ad["r_bgr"], (128, 128)))
    ax.imshow(img_l, extent=(0.25, 1.38, 2.55, 3.68), zorder=3)
    ax.add_patch(patches.Rectangle((0.25, 2.55), 1.13, 1.13, fill=False, ec="#0D9488", lw=1.8, zorder=4))
    ax.text(0.82, 3.92, "左图 (3ch)", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F766E")

    ax.imshow(img_r, extent=(0.25, 1.38, 1.00, 2.13), zorder=3)
    ax.add_patch(patches.Rectangle((0.25, 1.00), 1.13, 1.13, fill=False, ec="#6D28D9", lw=1.8, zorder=4))
    ax.text(0.82, 0.72, "右图 (3ch)", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#5B21B6")

    # 拼接箭头
    ax.annotate("", xy=(2.05, 2.48), xytext=(1.44, 3.05), arrowprops=dict(arrowstyle="-|>", color="#0D9488", lw=1.8))
    ax.annotate("", xy=(2.05, 2.22), xytext=(1.44, 1.62), arrowprops=dict(arrowstyle="-|>", color="#6D28D9", lw=1.8))
    ax.text(1.75, 2.35, "拼接", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0F2942",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#94A3B8", lw=0.9), zorder=6)

    # 6 通道输入块 + 3 个 3D 卷积块
    blocks = [
        (2.12, 1.05, 0.34, 2.55, 0.16, 0.22, "#CCFBF1", "#99F6E4", "#5EEAD4", "#0D9488", "6×128×128", "输入拼接\n(双目)"),
        (3.52, 1.28, 0.48, 2.08, 0.20, 0.24, "#DDD6FE", "#EDE9FE", "#C4B5FD", "#6D28D9", "16×64×64", "Conv1\n+BN+ReLU"),
        (5.12, 1.54, 0.62, 1.56, 0.25, 0.25, "#BAE6FD", "#E0F2FE", "#7DD3FC", "#0284C7", "32×32×32", "Conv2\n+BN+ReLU"),
        (6.88, 1.78, 0.78, 1.08, 0.32, 0.26, "#A5F3FC", "#CFFAFE", "#67E8F9", "#0E7490", "64×16×16", "Conv3\n+BN+ReLU"),
    ]
    for i, (bx, by, bw, bh, dx, dy, f1, f2, f3, ec, dim, name) in enumerate(blocks):
        draw_cube(bx, by, bw, bh, dx, dy, f1, f2, f3, ec)
        ax.text(bx + bw / 2 + dx * 0.4, by + bh + dy + 0.33, dim, ha="center", va="center",
                fontsize=10.6, fontweight="bold", color="#0F2942")
        ax.text(bx + bw / 2 + dx * 0.4, 0.56, name, ha="center", va="center",
                fontsize=9.8, fontweight="bold", color=ec, linespacing=1.18)
        if i < len(blocks) - 1:
            nx = blocks[i + 1][0]
            ax.annotate("", xy=(nx - 0.06, 2.34), xytext=(bx + bw + dx + 0.06, 2.34),
                        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.8))
            ax.text((bx + bw + dx + nx) / 2, 2.72, "s=2", ha="center", va="center", fontsize=9.2, color="#475569", fontweight="bold")

    # GAP + Dropout + FC + Sigmoid
    ax.annotate("", xy=(8.62, 2.34), xytext=(8.04, 2.34), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.8))
    tails = [
        (8.66, 1.72, 0.88, 1.24, "#FEF3C7", "#D97706", "GAP\n(64 维)"),
        (9.80, 1.72, 0.96, 1.24, "#F1F5F9", "#475569", "Dropout\n(0.2)"),
        (11.02, 1.72, 1.06, 1.24, "#FFE4E6", "#BE123C", "FC(1)\nSigmoid"),
    ]
    for i, (tx, ty, tw, th, fc, ec, txt) in enumerate(tails):
        ax.add_patch(FancyBboxPatch((tx, ty), tw, th, boxstyle="round,pad=0.02,rounding_size=0.10",
                                    fc=fc, ec=ec, lw=1.8, zorder=4))
        ax.text(tx + tw / 2, ty + th / 2, txt, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F2942", zorder=5)
        if i < len(tails) - 1:
            ax.annotate("", xy=(tails[i + 1][0] - 0.04, 2.34), xytext=(tx + tw + 0.04, 2.34),
                        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.7))

    ax.text(6.10, 4.46, "首层卷积即融合双目 6 通道 → 同步捕获曝光失衡、错帧与串扰",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#5B21B6")
    plt.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(PPT_ASSET / "vis_s15_cnn_arch.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_vis_s16_cnn_ablation(cn: dict) -> None:
    """第 16 页左侧：6 类合成退化召回率对比 + 三模型 ROC-AUC 横向条形图。"""
    setup_matplotlib_chinese()
    pd_rec = cn["per_degradation_recall"]
    keys = ["misaligned", "exposure_imbalance", "underexposed", "gaussian_blur", "overexposed", "mixed_crosstalk"]
    labels = [pd_rec[k]["name_cn"] for k in keys]
    v6 = [pd_rec[k]["cnn6_recall_opt"] * 100.0 for k in keys]
    v3 = [pd_rec[k]["cnn3_recall_05"] * 100.0 for k in keys]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.35, 4.75), dpi=300, gridspec_kw={"height_ratios": [1.85, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    y = np.arange(len(keys)) * 1.18
    bh = 0.42
    b6 = ax1.barh(y + bh / 2 + 0.02, v6, height=bh, color="#6D28D9", label="6 通道双目 CNN")
    b3 = ax1.barh(y - bh / 2 - 0.02, v3, height=bh, color="#F59E0B", label="3 通道单目 CNN")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=11.2, fontweight="bold", color="#0F2942")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 128)
    ax1.set_xlabel("异常召回率 (%)", fontsize=11.0, fontweight="bold", color="#334155")
    ax1.set_title("6 类合成退化逐类召回对比（双目 6ch vs 单目 3ch）", fontsize=12.4, fontweight="bold", color="#0F2942", pad=28)
    for bar, val in zip(b6, v6):
        ax1.text(val + 1.8, bar.get_y() + bar.get_height() / 2, f"{val:.0f}%", va="center", fontsize=9.4, fontweight="bold", color="#5B21B6")
    for bar, val in zip(b3, v3):
        ax1.text(val + 1.8, bar.get_y() + bar.get_height() / 2, f"{val:.0f}%", va="center", fontsize=9.4, fontweight="bold", color="#B45309")
    # 高亮错帧差距
    diff_mis = v6[0] - v3[0]
    ax1.text(105, 0.0, f"+{diff_mis:.0f}%", ha="center", va="center", fontsize=10.2, fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.22", fc="#BE123C", ec="none"))
    leg1 = ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=10.6,
                      frameon=False, handlelength=1.8, columnspacing=1.8)
    for t in leg1.get_texts():
        t.set_fontweight("bold")
    ax1.tick_params(axis="x", labelsize=10.0)
    for lbl in ax1.get_xticklabels():
        lbl.set_fontweight("bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", ls="--", alpha=0.40)

    # 下：ROC-AUC 对比
    s6, s3, sr = cn["summary_table"][0], cn["summary_table"][1], cn["summary_table"][2]
    m_names = ["6 通道双目 CNN", "3 通道单目 CNN", "SGBM 有效率规则"]
    m_aucs = [s6["roc_auc_mean"], s3["roc_auc_mean"], sr["roc_auc_mean"]]
    m_cols = ["#0D9488", "#F59E0B", "#94A3B8"]
    yy = np.arange(3)
    bm = ax2.barh(yy, m_aucs, height=0.54, color=m_cols)
    ax2.set_yticks(yy)
    ax2.set_yticklabels(m_names, fontsize=11.0, fontweight="bold", color="#0F2942")
    ax2.invert_yaxis()
    ax2.set_xlim(0.45, 1.12)
    ax2.set_xlabel("5 折分组 CV · ROC-AUC 均值", fontsize=10.8, fontweight="bold", color="#334155")
    ax2.set_title("整体判别能力 (ROC-AUC) 消融对比", fontsize=12.2, fontweight="bold", color="#0F2942", pad=6)
    for bar, val, col in zip(bm, m_aucs, ["#0F766E", "#B45309", "#475569"]):
        ax2.text(val + 0.012, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=11.0, fontweight="bold", color=col)
    ax2.tick_params(axis="x", labelsize=10.0)
    for lbl in ax2.get_xticklabels():
        lbl.set_fontweight("bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", ls="--", alpha=0.40)

    plt.tight_layout(pad=0.70, h_pad=1.0)
    fig.savefig(PPT_ASSET / "vis_s16_cnn_ablation.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def make_vis_s17_gate_examples(pi: dict, jt: dict) -> None:
    """第 17 页（深色门控高潮）：Pipes 四联真实门控实证图（透明底亮字）。"""
    setup_matplotlib_chinese()
    cases = {c["condition"]: c for c in jt["middlebury_test_cases"] if c["scene_id"] == "Pipes"}
    cfg = SGBMConfig(num_disparities=pi["ndisp"], block_size=5, use_lrc_median=False)
    rng = np.random.default_rng(19)

    items = [
        ("normal", "正常可用", "#10B981", "合格放行"),
        ("underexposed", "欠曝 / 暗帧", "#F43F5E", "CNN 拦截"),
        ("gaussian_blur", "高斯模糊", "#F43F5E", "CNN 拦截"),
        ("misaligned", "图像错帧", "#F59E0B", "双门拦截"),
    ]
    fig = plt.figure(figsize=(12.15, 2.75), dpi=300)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12.15)
    ax.set_ylim(0, 2.75)
    ax.axis("off")

    cw, gap, x0 = 2.86, 0.19, 0.08
    for i, (cond, name, col, badge) in enumerate(items):
        if cond == "normal":
            il, ir = pi["l_bgr"], pi["r_bgr"]
        else:
            il, ir = apply_synthetic_degradation(pi["l_bgr"], pi["r_bgr"], cond, rng)
        res = compute_sgbm_disparity(il, ir, cfg)
        disp = _bgr2rgb(colorize_disparity(res["disparity"], res["valid_mask"], vmin=0, vmax=pi["ndisp"]))
        rec = cases[cond]

        cx = x0 + i * (cw + gap)
        ax.add_patch(FancyBboxPatch((cx, 0.08), cw, 2.58, boxstyle="round,pad=0.02,rounding_size=0.10",
                                    fc=(0.06, 0.12, 0.24, 0.88), ec=col, lw=1.7, zorder=1))
        ax.text(cx + cw / 2, 2.42, f"{name} | {badge}", ha="center", va="center",
                fontsize=10.8, fontweight="bold", color=col, zorder=3)
        ax.imshow(_bgr2rgb(il), extent=(cx + 0.12, cx + cw / 2 - 0.04, 0.58, 2.18), aspect="auto", zorder=2)
        ax.imshow(disp, extent=(cx + cw / 2 + 0.04, cx + cw - 0.12, 0.58, 2.18), aspect="auto", zorder=2)
        ax.text(cx + cw * 0.27, 0.74, "输入", ha="center", va="center", fontsize=9.0, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.14", fc="#0F172A", ec="none", alpha=0.80), zorder=4)
        ax.text(cx + cw * 0.73, 0.74, "SGBM", ha="center", va="center", fontsize=9.0, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.14", fc="#0F172A", ec="none", alpha=0.80), zorder=4)
        ax.text(cx + cw / 2, 0.32,
                f"p={rec['cnn_probability']:.3f}  ·  有效 r={rec['sgbm_valid_ratio_pct']:.1f}%",
                ha="center", va="center", fontsize=10.2, fontweight="bold", color="#F8FAFC", zorder=3)

    fig.savefig(PPT_ASSET / "vis_s17_gate_examples.png", transparent=True, dpi=300)
    plt.close(fig)


def generate_all() -> None:
    generate_backgrounds_and_banner()
    cn = json.loads((MET_DIR / "cnn_quality_cv.json").read_text(encoding="utf-8"))
    jt = json.loads((MET_DIR / "joint_pipeline_eval.json").read_text(encoding="utf-8"))

    ad = _load_scene_data("Adirondack")
    pi = _load_scene_data("Pipes")

    make_vis_s01_hero_3d(ad)
    make_vis_s02_gate_strip(pi, jt)
    make_vis_s03_lcpg_optics()
    make_vis_s03_silent_fail(pi)
    make_vis_s04_inverse_curve()
    make_vis_s05_triangulation()
    make_vis_s06_pinhole_vs_telecentric()
    make_vis_s09_sgbm_flow(ad)
    make_vis_s10_sgbm_params()
    make_vis_s11_valid_mask(ad)
    make_vis_s12_lrc_compare(ad)
    make_vis_s13_depth_preview(ad)
    make_vis_s15_cnn_arch(ad)
    make_vis_s16_cnn_ablation(cn)
    make_vis_s17_gate_examples(pi, jt)
    print("[插图完成] 已生成全部 15 张 300-DPI 科研可视化图至 outputs/ppt_assets/")


if __name__ == "__main__":
    generate_all()
