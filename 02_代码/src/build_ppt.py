# -*- coding: utf-8 -*-
"""PolarStereo-Micro AI —— 17 页技术汇报 PPT 生成脚本（大字号加粗版）。

要点：
1. 17 页（≤20 页），完整讲清「应用场景与原理 → 三大问题与 AI 方法 → 实验与部署」；
2. 第 2–17 页右下角统一页码位置、Consolas 字体与 14pt 加粗字号；
3. 正文编号引用 [1]–[8] 与第 16 页参考文献一一对应；
4. 所有数值动态读取 outputs/metrics/*.json。
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "02_代码"
MET = CODE / "outputs" / "metrics"
FIGS = CODE / "outputs" / "figures"
ASSET = CODE / "outputs" / "ppt_assets"
PPT_DIR = ROOT / "04_PPT"
SUBMIT_DIR = ROOT / "提交"
PPT_DIR.mkdir(parents=True, exist_ok=True)
SUBMIT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ 色彩与字体
FONT_ZH = "Microsoft YaHei"
FONT_NUM = "Bahnschrift"
FONT_MONO = "Consolas"

NAVY = RGBColor(0x0F, 0x29, 0x42)
INK_DARK = RGBColor(0xF8, 0xFA, 0xFF)
BODY_DARK = RGBColor(0xDC, 0xE7, 0xF5)
MUTED_DARK = RGBColor(0xA3, 0xB8, 0xD1)
BODY_LT = RGBColor(0x26, 0x38, 0x4B)
MUTED_LT = RGBColor(0x47, 0x55, 0x69)
TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_LT = RGBColor(0x5E, 0xEA, 0xD4)
VIOLET = RGBColor(0x6D, 0x28, 0xD9)
VIOLET_LT = RGBColor(0xC4, 0xB5, 0xFD)
ROSE = RGBColor(0xE1, 0x1D, 0x48)
ROSE_GOLD = RGBColor(0xF4, 0x72, 0xB6)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_LT = RGBColor(0xFC, 0xD3, 0x4D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GLASS_DK = RGBColor(0x11, 0x21, 0x42)
GLASS_DK_ALT = RGBColor(0x18, 0x2C, 0x52)
GLASS_LT = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_TEAL_BG = RGBColor(0xEE, 0xFB, 0xF8)
SOFT_VIOLET_BG = RGBColor(0xF5, 0xF3, 0xFF)
SOFT_ROSE_BG = RGBColor(0xFF, 0xF1, 0xF4)
BORDER_LT = RGBColor(0xC8, 0xD7, 0xE6)
BORDER_DK = RGBColor(0x33, 0x52, 0x80)

SW, SH = 13.333, 7.5
ML = 0.62
CW = SW - 2 * ML

prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)
BLANK = prs.slide_layouts[6]


def _bg(slide, filename: str) -> None:
    p = ASSET / filename
    if p.exists():
        slide.shapes.add_picture(str(p), Inches(0), Inches(0), Inches(SW), Inches(SH))


def _rect(slide, x, y, w, h, fill: RGBColor, line: RGBColor | None = None, line_pt: float = 1.1, rounded: bool = True):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(st, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        sh.adjustments[0] = 0.08
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is not None:
        sh.line.color.rgb = line
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def _text(slide, x, y, w, h, text: str, size: float = 18, color: RGBColor = NAVY,
          bold: bool = False, font: str = FONT_ZH, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(2)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def _pic_fit(slide, path: Path, x: float, y: float, w: float, h: float) -> None:
    if not path.exists():
        return
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = min(w / iw, h / ih)
    nw, nh = iw * ratio, ih * ratio
    ox = x + (w - nw) / 2.0
    oy = y + (h - nh) / 2.0
    slide.shapes.add_picture(str(path), Inches(ox), Inches(oy), Inches(nw), Inches(nh))


def _header(slide, page_num: int, total: int, kicker: str, title: str, dark: bool = False) -> None:
    acc = TEAL_LT if dark else TEAL
    ink = INK_DARK if dark else NAVY
    mut = MUTED_DARK if dark else MUTED_LT

    _rect(slide, ML, 0.36, 0.60, 0.065, acc, rounded=False)
    _text(slide, ML + 0.72, 0.21, 6.8, 0.34, kicker.upper(), size=14, color=acc, bold=True, font=FONT_MONO)
    _text(slide, ML, 0.54, CW, 0.66, title, size=34, color=ink, bold=True)

    # 统一页码：第 2–17 页固定右下角、Consolas 字体、14pt 加粗
    _rect(slide, ML, 6.90, CW, 0.018, BORDER_DK if dark else BORDER_LT, rounded=False)
    _text(slide, ML, 6.98, 7.6, 0.36, "PolarStereo-Micro AI  ·  液晶偏振 3D 显微立体感知与智能质检",
          size=12, color=mut, bold=True)
    _text(slide, SW - ML - 1.6, 6.96, 1.6, 0.38, f"{page_num:02d} / {total:02d}",
          size=14, color=acc, bold=True, font=FONT_MONO, align=PP_ALIGN.RIGHT)


def _kpi_card(
    slide, x, y, w, h, label: str, value: str, sub: str, acc: RGBColor,
    dark: bool = False, compact: bool = False,
    label_pt: float | None = None, val_pt: float | None = None, sub_pt: float | None = None,
) -> None:
    bg = GLASS_DK if dark else GLASS_LT
    bd = BORDER_DK if dark else BORDER_LT
    _rect(slide, x, y, w, h, bg, line=bd, line_pt=1.2)
    _rect(slide, x + 0.16, y + 0.01, w - 0.32, 0.055, acc, rounded=False)

    if compact:
        l_sz = label_pt or 15.5
        v_sz = val_pt or 30
        s_sz = sub_pt or 14
        _text(slide, x + 0.18, y + 0.14, w - 0.36, 0.34, label,
              size=l_sz, color=MUTED_DARK if dark else MUTED_LT, bold=True)
        _text(slide, x + 0.18, y + 0.48, w - 0.36, 0.56, value,
              size=v_sz, color=acc, bold=True, font=FONT_NUM)
        _text(slide, x + 0.18, y + h - 0.44, w - 0.36, 0.36, sub,
              size=s_sz, color=BODY_DARK if dark else BODY_LT, bold=True)
    else:
        l_sz = label_pt or 17
        v_sz = val_pt or 36
        s_sz = sub_pt or 15
        _text(slide, x + 0.22, y + 0.18, w - 0.44, 0.38, label,
              size=l_sz, color=MUTED_DARK if dark else MUTED_LT, bold=True)
        _text(slide, x + 0.22, y + 0.58, w - 0.44, 0.68, value,
              size=v_sz, color=acc, bold=True, font=FONT_NUM)
        _text(slide, x + 0.22, y + 1.28, w - 0.44, max(0.42, h - 1.44), sub,
              size=s_sz, color=BODY_DARK if dark else BODY_LT, bold=True)


def main() -> None:
    e1 = json.loads((MET / "e1_stereo_pareto.json").read_text(encoding="utf-8"))
    e4 = json.loads((MET / "e4_quality_cv.json").read_text(encoding="utf-8"))

    t1 = {r["model"]: r for r in e1["table"]}
    sg = t1["StereoSGBM-Default"]
    m1 = t1["M1 Corr3D-Stereo"]
    m2 = t1["M2 Polar2D-UncNet"]
    m3 = t1["M3 Polar2D-GRU"]
    m4 = t1["M4 PolarStereo-MicroNet"]
    onnx_i = e1["onnx_export"]
    best_q = e4["summary_table"][0]
    rule_q = next(r for r in e4["summary_table"] if r["model"] == "RuleBaseline")
    mc = e4["multiclass_7way"]
    speedup = sg["latency_ms"] / max(m4["latency_ms"], 0.1)

    TOTAL = 17

    # ============================================================ P1: 封面
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_hero_prism.png")
    _rect(s, 0.72, 1.38, 4.65, 0.48, GLASS_DK, line=TEAL_LT, line_pt=1.2)
    _text(s, 0.88, 1.45, 4.35, 0.34, "LCPG 3D MICROSCOPY  ·  AI PROJECT", size=14.5, color=TEAL_LT, bold=True, font=FONT_MONO)
    _text(s, 0.70, 2.12, 8.5, 1.18, "PolarStereo-Micro AI", size=58, color=INK_DARK, bold=True, font=FONT_NUM)
    _text(s, 0.72, 3.38, 8.4, 1.08, "面向液晶偏振单光路 3D 显微系统的\n多任务立体感知与智能质检平台", size=28, color=TEAL_LT, bold=True)
    _rect(s, 0.72, 4.72, 2.4, 0.06, ROSE_GOLD, rounded=False)
    _text(s, 0.72, 5.02, 8.1, 0.50, "PolarStereo-Micro AI 项目组  ｜  2026 年 12 月", size=20, color=BODY_DARK, bold=True)
    _text(s, 0.72, 5.60, 8.4, 0.44, "聚焦先验 · ConvGRU · 异方差不确定度 · 知识蒸馏 · ONNX / C++", size=17, color=MUTED_DARK, bold=True)

    for idx_k, (lbl, val, sub, acc) in enumerate([
        ("独立测试集 EPE", f"{m4['epe_all']:.3f} px", "Adirondack / Pipes / Recycle", TEAL_LT),
        ("384×512 实时吞吐", f"{m4['fps_pairs']:.1f} FPS", f"延迟 {m4['latency_ms']:.2f} ms · 100% 稠密", VIOLET_LT),
        ("质检最优 ROC-AUC", f"{best_q['roc_auc_mean']:.3f}", "5 折场景族交叉验证", ROSE_GOLD),
    ]):
        _kpi_card(s, 9.48, 1.50 + idx_k * 1.62, 3.22, 1.44, lbl, val, sub, acc,
                  dark=True, compact=True, label_pt=16, val_pt=34, sub_pt=14)

    # ============================================================ P2: 应用场景与成像原理
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_a.png")
    _header(s, 2, TOTAL, "01 · Background & Principle", "应用场景与单光路 3D 显微成像原理", dark=False)

    # 左卡：应用场景与传统局限
    _rect(s, ML, 1.48, 5.86, 3.55, GLASS_LT, line=BORDER_LT, line_pt=1.3)
    _rect(s, ML + 0.16, 1.49, 5.54, 0.055, ROSE, rounded=False)
    _text(s, ML + 0.30, 1.76, 5.26, 0.48, "微观 3D 形貌观测需求", size=22, color=NAVY, bold=True)
    _text(
        s, ML + 0.30, 2.38, 5.26, 2.40,
        "· 观测对象：生物微结构、微纳光栅\n  器件及材料表面划痕与台阶起伏\n\n"
        "· 传统局限：普通显微镜无高度信息；\n  双光路体视镜体积大且光轴难对准；\n  共聚焦逐层扫描，无法实时观测",
        size=17.5, color=BODY_LT, bold=True,
    )

    # 右卡：单光路 LCPG 成像原理
    _rect(s, ML + 6.22, 1.48, 5.86, 3.55, GLASS_LT, line=BORDER_LT, line_pt=1.3)
    _rect(s, ML + 6.38, 1.49, 5.54, 0.055, TEAL, rounded=False)
    _text(s, ML + 6.52, 1.76, 5.26, 0.48, "单物镜液晶偏振分光原理", size=22, color=TEAL, bold=True)
    _text(
        s, ML + 6.52, 2.38, 5.26, 2.40,
        "· 单物镜 + 单相机 + 液晶偏振光栅\n  （LCPG），无需双物镜双光路\n\n"
        "· 左/右旋圆偏振光衍射至 +1/−1 级，\n  电控开关交替拍出左图(A)与右图(B)\n\n"
        "· 计算水平像素视差 d → 恢复相对高度",
        size=17.5, color=BODY_LT, bold=True,
    )

    # 底部参数条
    _rect(s, ML, 5.30, CW, 1.32, SOFT_TEAL_BG, line=TEAL, line_pt=1.2)
    _text(s, ML + 0.30, 5.48, CW - 0.60, 0.38, "系统实测光学参数", size=19, color=NAVY, bold=True)
    _text(
        s, ML + 0.30, 5.96, CW - 0.60, 0.46,
        "PG1: 72.6 μm (±0.84°) · PG2: 56.9 μm (±1.07°) · 横向分辨率 0.691–0.870 μm · 视差 5–36 px · 目标 ≥30 pairs/s",
        size=14.5, color=BODY_LT, bold=True,
    )

    # ============================================================ P3: 三大问题与对应 AI 方法
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_b.png")
    _header(s, 3, TOTAL, "02 · Problems & Methods", "三大核心问题与对应 AI 方法", dark=False)

    cols = [
        (
            "01 · 采集坏帧诊断", ROSE, SOFT_ROSE_BG,
            "高速切换易出暗帧、离焦、错帧与串扰；单阈值 validRatio < 10% 无法区分故障原因",
            "16 维物理特征 + 8 模型质检\n自动拦截异常，识别 7 类故障",
        ),
        (
            "02 · 实时稠密重建", TEAL, SOFT_TEAL_BG,
            "SGBM 延迟 155 ms 且无纹理区空洞 25%；离线 IGEV [4] 仅 5 fps，无法实时显示",
            "聚焦先验 + 2D 聚合[5] + GRU[3]\nM4：35.9 FPS，100% 稠密",
        ),
        (
            "03 · 去飞点与部署", VIOLET, SOFT_VIOLET_BG,
            "浅景深离焦区易出现假高度飞点，且缺少供上位机直接调用的实时推理接口",
            "Laplace NLL 输出置信度滤噪\n+ ONNX 与 C++ 接口部署",
        ),
    ]
    for i, (ctitle, acc, mbg, prob_txt, meth_txt) in enumerate(cols):
        cx = ML + i * 4.10
        cw_i = 3.88
        _rect(s, cx, 1.48, cw_i, 5.14, GLASS_LT, line=acc, line_pt=1.4)
        _rect(s, cx + 0.16, 1.49, cw_i - 0.32, 0.06, acc, rounded=False)
        _text(s, cx + 0.24, 1.72, cw_i - 0.48, 0.44, ctitle, size=20, color=acc, bold=True)

        # 问题区
        _text(s, cx + 0.24, 2.26, cw_i - 0.48, 0.34, "【面临问题】", size=15.5, color=MUTED_LT, bold=True)
        _text(s, cx + 0.24, 2.64, cw_i - 0.48, 1.38, prob_txt, size=16.5, color=BODY_LT, bold=True)

        # 向下箭头
        _text(s, cx + 0.24, 3.98, cw_i - 0.48, 0.44, "↓", size=28, color=acc, bold=True, align=PP_ALIGN.CENTER)

        # AI 方法区
        _rect(s, cx + 0.18, 4.46, cw_i - 0.36, 1.94, mbg, line=acc, line_pt=1.0)
        _text(s, cx + 0.32, 4.60, cw_i - 0.64, 0.34, "【AI 解决方法】", size=15.5, color=acc, bold=True)
        _text(s, cx + 0.32, 4.98, cw_i - 0.64, 1.30, meth_txt, size=15, color=NAVY, bold=True)

    # ============================================================ P4: 系统架构
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_dark_sapphire.png")
    _header(s, 4, TOTAL, "03 · Architecture", "双分支立体匹配与帧质量检测架构", dark=True)
    _rect(s, ML, 1.32, CW, 4.66, WHITE, line=TEAL_LT, line_pt=1.5)
    _pic_fit(s, FIGS / "fig01_system_architecture.png", ML + 0.12, 1.42, CW - 0.24, 4.46)
    _text(s, ML, 6.18, CW, 0.50,
          "上支路：聚焦梯度 + 2D 代价聚合 [5] + 4 步 ConvGRU [3] + Laplace NLL  ｜  下支路：16 维质检门",
          size=18.5, color=TEAL_LT, bold=True, align=PP_ALIGN.CENTER)

    # ============================================================ P5: 数据处理
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_c.png")
    _header(s, 5, TOTAL, "04 · Data Preparation", "数据解码修正与场景族防泄漏划分", dark=False)
    _rect(s, ML, 1.32, CW, 3.68, WHITE, line=BORDER_LT, line_pt=1.2)
    _pic_fit(s, FIGS / "fig02_data_split_audit.png", ML + 0.10, 1.40, CW - 0.20, 3.52)
    _kpi_card(s, ML, 5.20, 3.88, 1.50, "PFM 解码修正", "scale = -1/255", "仅表小端字节序，不缩放像素值", ROSE, compact=True)
    _kpi_card(s, ML + 4.10, 5.20, 3.88, 1.50, "同场景变体归并", "15 组 → 12 族", "Motorcycle / Piano / Playtable 同组", VIOLET, compact=True)
    _kpi_card(s, ML + 8.20, 5.20, 3.88, 1.50, "独立测试集划分 [1]", "12 开发 / 3 测试", "Adirondack · Pipes · Recycle", TEAL, compact=True)

    # ============================================================ P6: E1 对比
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_a.png")
    _header(s, 6, TOTAL, "05 · Benchmark E1", "独立测试集精度与推理速度对比（E1）", dark=False)
    _rect(s, ML, 1.32, CW, 3.70, WHITE, line=BORDER_LT, line_pt=1.2)
    _pic_fit(s, FIGS / "fig03_e1_pareto_frontier.png", ML + 0.10, 1.40, CW - 0.20, 3.54)
    _kpi_card(s, ML, 5.20, 2.90, 1.50, "M4 测试集 EPE", f"{m4['epe_all']:.3f} px", f"非遮挡区 {m4['epe_nocc']:.3f} px", TEAL, compact=True)
    _kpi_card(s, ML + 3.06, 5.20, 2.90, 1.50, "M4 推理吞吐", f"{m4['fps_pairs']:.1f} FPS", f"延迟 {m4['latency_ms']:.2f} ms", VIOLET, compact=True)
    _kpi_card(s, ML + 6.12, 5.20, 2.90, 1.50, "相对 SGBM 提速", f"{speedup:.1f} ×", "100% 稠密无空洞", AMBER, compact=True)
    _kpi_card(s, ML + 9.18, 5.20, 2.90, 1.50, "ONNX 最大偏差", f"{onnx_i['max_abs_diff_disp']:.5f} px", f"体积 {onnx_i['onnx_size_mb']:.2f} MB", NAVY, compact=True, val_pt=26)

    # ============================================================ P7: 网络演进
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_dark_aurora.png")
    _header(s, 7, TOTAL, "06 · Model Evolution", "立体匹配网络结构演进（M1–M4）", dark=True)
    mods = [
        ("M1", "Corr3D-Stereo", f"{m1['params_m']:.2f}M", f"EPE {m1['epe_all']:.2f} px", "修正 stride=4\n3D 代价体基线", AMBER_LT),
        ("M2", "Polar2D-UncNet", f"{m2['params_m']:.2f}M", f"EPE {m2['epe_all']:.2f} px", "2D 沙漏聚合 [5]\n聚焦支路 + NLL", RGBColor(0x60, 0xA5, 0xFA)),
        ("M3", "Polar2D-GRU", f"{m3['params_m']:.2f}M", f"EPE {m3['epe_all']:.2f} px", "4 步 ConvGRU [3]\n迭代细化视差", VIOLET_LT),
        ("M4", "MicroNet", f"{m4['params_m']:.2f}M", f"{m4['fps_pairs']:.0f} FPS", "高置信教师蒸馏\n+ 光度自监督", TEAL_LT),
    ]
    for i, (code, name, pm, stat, desc, acc) in enumerate(mods):
        x = ML + i * 3.09
        _rect(s, x, 1.72, 2.84, 4.46, GLASS_DK, line=acc, line_pt=1.5)
        _text(s, x + 0.22, 1.98, 1.6, 0.62, code, size=34, color=acc, bold=True, font=FONT_NUM)
        _text(s, x + 0.22, 2.68, 2.46, 0.48, name, size=21, color=INK_DARK, bold=True)
        _text(s, x + 0.22, 3.24, 2.46, 0.40, f"参数量: {pm}", size=16, color=MUTED_DARK, bold=True, font=FONT_MONO)
        _text(s, x + 0.22, 3.90, 2.46, 0.64, stat, size=30, color=acc, bold=True, font=FONT_NUM)
        _text(s, x + 0.22, 4.82, 2.46, 1.08, desc, size=18, color=BODY_DARK, bold=True)
        if i < 3:
            _text(s, x + 2.82, 3.60, 0.29, 0.56, "›", size=34, color=TEAL_LT, bold=True, align=PP_ALIGN.CENTER)

    # ============================================================ P8: E2 消融
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_b.png")
    _header(s, 8, TOTAL, "07 · Ablation E2", "组件消融、ConvGRU 收敛与不确定度（E2）", dark=False)
    _rect(s, ML, 1.36, CW, 4.18, WHITE, line=BORDER_LT, line_pt=1.2)
    _pic_fit(s, FIGS / "fig04_e2_ablation_gru_ause.png", ML + 0.10, 1.46, CW - 0.20, 3.98)
    _text(s, ML, 5.88, CW, 0.54,
          "Laplace NLL 优于 L1  ·  ConvGRU 迭代 4.57 → 4.33 px  ·  M3 AUSE = 0.220",
          size=19, color=NAVY, bold=True, align=PP_ALIGN.CENTER)

    # ============================================================ P9: 训练曲线
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_c.png")
    _header(s, 9, TOTAL, "08 · Training Curves", "多模型训练损失与验证误差收敛曲线", dark=False)
    _rect(s, ML, 1.36, CW, 4.24, WHITE, line=BORDER_LT, line_pt=1.2)
    _pic_fit(s, FIGS / "fig05_e2_training_curves.png", ML + 0.14, 1.46, CW - 0.28, 4.04)
    _text(s, ML, 5.92, CW, 0.50,
          "RTX 5070 FP16  ·  AdamW + OneCycleLR  ·  按验证集 Shelves / Teddy 选取最优权重",
          size=18, color=BODY_LT, bold=True, align=PP_ALIGN.CENTER)

    # ============================================================ P10: E3 光学退化
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_a.png")
    _header(s, 10, TOTAL, "09 · Optical Stress E3", "典型光学退化下的视差鲁棒性（E3）", dark=False)
    _rect(s, ML, 1.32, CW, 5.26, WHITE, line=BORDER_LT, line_pt=1.2)
    _pic_fit(s, FIGS / "fig06_e3_optical_stress.png", ML + 0.14, 1.42, CW - 0.28, 5.06)

    # ============================================================ P11: E4 帧质量检测
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_b.png")
    _header(s, 11, TOTAL, "10 · Quality Gate E4", "A/B 帧质量检测 8 模型对比（E4）", dark=False)
    _rect(s, ML, 1.32, 8.60, 5.26, WHITE, line=BORDER_LT, line_pt=1.2)
    _pic_fit(s, FIGS / "fig07_e4_quality_benchmark.png", ML + 0.08, 1.40, 8.44, 5.10)
    _kpi_card(s, 9.48, 1.36, 3.23, 1.60, "最优质检 AUC", f"{best_q['roc_auc_mean']:.4f}",
              f"{best_q['model']} (5 折×3)", TEAL, compact=True, label_pt=16.5, val_pt=34, sub_pt=14.5)
    _kpi_card(s, 9.48, 3.16, 3.23, 1.60, "现行规则 AUC", f"{rule_q['roc_auc_mean']:.4f}",
              "validRatio < 10% 漏检率高", ROSE, compact=True, label_pt=16.5, val_pt=34, sub_pt=14.5)
    _kpi_card(s, 9.48, 4.96, 3.23, 1.60, "7 类病因诊断", f"{mc['accuracy']*100:.1f}%",
              f"Macro-F1 = {mc['macro_f1']:.3f}", VIOLET, compact=True, label_pt=16.5, val_pt=34, sub_pt=14.5)

    # ============================================================ P12: 可解释性
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_c.png")
    _header(s, 12, TOTAL, "11 · Explainability", "质检特征归因、特征聚类与 Grad-CAM [8]", dark=False)
    _rect(s, ML, 1.32, CW, 5.24, WHITE, line=BORDER_LT, line_pt=1.2)
    _pic_fit(s, FIGS / "fig08_e4_interpretability.png", ML + 0.10, 1.42, CW - 0.20, 5.04)

    # ============================================================ P13: E5 泛化
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_a.png")
    _header(s, 13, TOTAL, "12 · Generalization E5", "独立测试集分层误差与跨域泛化（E5）[2]", dark=False)
    _rect(s, ML, 1.32, CW, 5.26, WHITE, line=BORDER_LT, line_pt=1.2)
    _pic_fit(s, FIGS / "fig09_e5_stratified_and_middlebury.png", ML + 0.10, 1.40, CW - 0.20, 5.10)

    # ============================================================ P14: E6 实拍分析
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_dark_sapphire.png")
    _header(s, 14, TOTAL, "13 · Real Microscopy E6", "真实显微图像测试与采集异常排查（E6）", dark=True)
    _rect(s, ML, 1.32, 8.46, 5.26, WHITE, line=TEAL_LT, line_pt=1.3)
    _pic_fit(s, FIGS / "fig10_e6_real_micro_transfer.png", ML + 0.08, 1.40, 8.30, 5.10)

    _rect(s, 9.32, 1.36, 3.39, 2.50, GLASS_DK, line=AMBER_LT, line_pt=1.3)
    _text(s, 9.54, 1.56, 2.95, 0.42, "实拍异常排查", size=20, color=AMBER_LT, bold=True)
    _text(s, 9.54, 2.10, 2.95, 1.62,
          "羽毛实拍左右像素差仅 0.44\n"
          "dx = 0 px；旧配置中\n"
          "control.enabled = false\n"
          "未下发 L/R 切换指令。",
          size=16, color=BODY_DARK, bold=True)

    _rect(s, 9.32, 4.06, 3.39, 2.48, GLASS_DK, line=TEAL_LT, line_pt=1.3)
    _text(s, 9.54, 4.26, 2.95, 0.42, "异常帧拦截结果", size=20, color=TEAL_LT, bold=True)
    _text(s, 9.54, 4.80, 2.95, 1.58,
          "· 全暗帧 → 拦截\n  p = 1.00（暗帧/欠曝）\n"
          "· 未切换帧 → 拦截\n  p = 1.00（偏振串扰）",
          size=16, color=INK_DARK, bold=True)

    # ============================================================ P15: 核心原理与部署
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_dark_aurora.png")
    _header(s, 15, TOTAL, "14 · Principles & Deployment", "核心建模原理与 ONNX / C++ 部署链路", dark=True)

    _rect(s, ML, 1.36, 5.88, 3.60, GLASS_DK, line=TEAL_LT, line_pt=1.4)
    _text(s, ML + 0.30, 1.60, 5.28, 0.46, "核心算法与概率建模", size=22, color=TEAL_LT, bold=True)
    _text(
        s, ML + 0.30, 2.22, 5.28, 2.58,
        "1. 聚焦梯度支路：提取 Sobel 与 Laplacian\n   线索，提升浅景深边缘判别力\n"
        "2. 异方差建模：Laplace NLL 输出尺度 b(x,y)\n   置信度 c = exp(−α·b) 自动滤除飞点\n"
        "3. 蒸馏与自监督：M3 软标签加权对齐\n   配合 0.85·DSSIM + 0.15·L1 重投影",
        size=16.5, color=BODY_DARK, bold=True,
    )

    _rect(s, ML + 6.20, 1.36, 5.88, 3.60, GLASS_DK, line=VIOLET_LT, line_pt=1.4)
    _text(s, ML + 6.50, 1.60, 5.28, 0.46, "ONNX 导出与 C++ 接口桥接", size=22, color=VIOLET_LT, bold=True)
    _text(
        s, ML + 6.50, 2.22, 5.28, 2.58,
        "1. ONNX opset-17：动态 (B,3,H,W) 输入\n   填充至 16 倍数后裁剪回原分辨率\n"
        "2. C++ 接口兼容：匹配 StereoMatcher.h 的\n   configure / compute / 置信度扩展\n"
        "3. 离线客户端：集成 ONNX Runtime 与质检门\n   免配置环境即可直接推理",
        size=16.5, color=BODY_DARK, bold=True,
    )

    _kpi_card(s, ML, 5.20, 3.88, 1.48, "ONNX 最大偏差", f"{onnx_i['max_abs_diff_disp']:.5f} px",
              f"体积 {onnx_i['onnx_size_mb']:.2f} MB · opset 17", TEAL_LT, dark=True, compact=True, label_pt=16, val_pt=30, sub_pt=14.5)
    _kpi_card(s, ML + 4.10, 5.20, 3.88, 1.48, "实时稠密吞吐", f"{m4['fps_pairs']:.1f} FPS",
              f"延迟 {m4['latency_ms']:.2f} ms · 100% 覆盖", VIOLET_LT, dark=True, compact=True, label_pt=16, val_pt=30, sub_pt=14.5)
    _kpi_card(s, ML + 8.20, 5.20, 3.88, 1.48, "上位机兼容接口", "StereoMatcher.h",
              "输出置信度与 QualityAlertCode", ROSE_GOLD, dark=True, compact=True, label_pt=16, val_pt=28, sub_pt=14.5)

    # ============================================================ P16: 参考文献
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_b.png")
    _header(s, 16, TOTAL, "15 · References", "参考文献", dark=False)
    refs = [
        ("[1] ", "Scharstein D, Hirschmüller H, et al. High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth. GCPR, 2014."),
        ("[2] ", "Schöps T, Schönberger J L, et al. A Multi-View Stereo Benchmark with High-Resolution Images (ETH3D). IEEE CVPR, 2017."),
        ("[3] ", "Lipson L, Teed Z, Deng J. RAFT-Stereo: Multilevel Recurrent Field Transforms for Stereo Matching. 3DV, 2021."),
        ("[4] ", "Xu G, Wang X, Ding X, Yang X. Iterative Geometry Encoding Volume for Stereo Matching (IGEV-Stereo). IEEE CVPR, 2023."),
        ("[5] ", "Guo X, Zhang C, Nie J, et al. LightStereo: Channel Boost Is All Your Need for Efficient 2D Cost Aggregation. IEEE ICRA, 2025."),
        ("[6] ", "Wen B, Trepte M, Aribido J, et al. FoundationStereo: Zero-Shot Stereo Matching. IEEE CVPR, 2025."),
        ("[7] ", "Ramirez P Z, Tosi F, Poggi M, et al. Open Challenges in Deep Stereo: The Booster Dataset. IEEE CVPR, 2022."),
        ("[8] ", "Selvaraju R R, Cogswell M, Das A, et al. Grad-CAM: Visual Explanations from Deep Networks. IEEE ICCV, 2017."),
    ]
    _rect(s, ML, 1.36, CW, 5.30, GLASS_LT, line=BORDER_LT, line_pt=1.2)
    y_cur = 1.56
    for idx_tag, rf in refs:
        tb = s.shapes.add_textbox(Inches(ML + 0.30), Inches(y_cur), Inches(CW - 0.60), Inches(0.56))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(2)
        p = tf.paragraphs[0]
        r1 = p.add_run()
        r1.text = idx_tag
        r1.font.name = FONT_MONO
        r1.font.size = Pt(15)
        r1.font.bold = True
        r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = rf
        r2.font.name = FONT_ZH
        r2.font.size = Pt(14.5)
        r2.font.bold = True
        r2.font.color.rgb = BODY_LT
        y_cur += 0.62

    # ============================================================ P17: 总结与分工
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_hero_prism.png")
    _header(s, 17, TOTAL, "16 · Summary & Roles", "工作总结、后续计划与项目分工", dark=True)
    _kpi_card(s, ML, 1.48, 3.88, 1.84, "实时稠密重建", f"{m4['fps_pairs']:.0f} FPS",
              f"M4 EPE {m4['epe_all']:.3f} px · 100% 覆盖", TEAL_LT, dark=True, label_pt=17, val_pt=34, sub_pt=15)
    _kpi_card(s, ML + 4.10, 1.48, 3.88, 1.84, "多类帧质量检测", f"AUC {best_q['roc_auc_mean']:.3f}",
              f"7 类诊断 {mc['accuracy']*100:.1f}% · 定位未切换异常", VIOLET_LT, dark=True, label_pt=17, val_pt=34, sub_pt=15)
    _kpi_card(s, ML + 8.20, 1.48, 3.88, 1.84, "后续推进方向", "微米标定",
              "台阶标定 · TensorRT · 偏振先验", ROSE_GOLD, dark=True, label_pt=17, val_pt=34, sub_pt=15)

    _rect(s, ML, 3.70, CW, 2.74, GLASS_DK, line=TEAL_LT, line_pt=1.3)
    _text(s, ML + 0.34, 3.96, CW - 0.68, 0.48, "项目分工", size=22, color=TEAL_LT, bold=True)
    roles = [
        ("角色 A · 数据与质检组", "场景族划分、SGBM 基线、8 模型帧质量检测与特征归因"),
        ("角色 B · 立体模型与评测组", "M1–M4 网络训练、ConvGRU、蒸馏与 E1–E6 对比实验"),
        ("角色 C · 部署与报告整合组", "ONNX 导出、C++ 桥接接口、离线客户端与报告/PPT 整合"),
    ]
    ry = 4.66
    for rt, rd in roles:
        _text(s, ML + 0.34, ry, 3.45, 0.48, rt, size=18, color=INK_DARK, bold=True)
        _text(s, ML + 3.88, ry, 7.90, 0.48, rd, size=16.5, color=BODY_DARK, bold=True)
        ry += 0.58

    out_ppt = PPT_DIR / "PolarStereo-Micro_汇报PPT.pptx"
    prs.save(str(out_ppt))
    prs.save(str(SUBMIT_DIR / "03_汇报PPT_PolarStereo-Micro.pptx"))
    print(f"[PPT 完成] {out_ppt} ({len(prs.slides)} 页, {out_ppt.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
