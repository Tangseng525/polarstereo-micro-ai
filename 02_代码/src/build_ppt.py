# -*- coding: utf-8 -*-
"""PolarStereo-Micro —— 12 页精简双模块技术汇报 PPT 生成脚本（大字号加粗版）。

特点：
- 严格 12 页（≤20 页），完整覆盖文档流程：背景原理 → 总体流程 → 数据 → SGBM → 最小 CNN → 联合门控 → 三组实验 → 结论/文献 → 角色分工；
- 第 2–12 页统一右下角页码（Consolas 14pt Bold），每页背景不重复交替轮换；
- 编号引用 [1]–[5] 与第 11 页参考文献一一对应；
- 全篇无个人信息，第 12 页仅列角色与职责，不介绍 UI 样式。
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

FONT_ZH = "Microsoft YaHei"
FONT_NUM = "Bahnschrift"
FONT_MONO = "Consolas"

NAVY = RGBColor(0x0F, 0x29, 0x42)
INK_DARK = RGBColor(0xF8, 0xFA, 0xFF)
BODY_DARK = RGBColor(0xDC, 0xE7, 0xF5)
BODY_LT = RGBColor(0x1E, 0x29, 0x3B)
MUTED_LT = RGBColor(0x47, 0x55, 0x69)
TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_LT = RGBColor(0x5E, 0xEA, 0xD4)
VIOLET = RGBColor(0x6D, 0x28, 0xD9)
VIOLET_LT = RGBColor(0xC4, 0xB5, 0xFD)
ROSE = RGBColor(0xBE, 0x12, 0x3C)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_LT = RGBColor(0xFC, 0xD3, 0x4D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GLASS_DK = RGBColor(0x11, 0x22, 0x42)
SOFT_TEAL = RGBColor(0xEC, 0xFD, 0xF5)
SOFT_VIOLET = RGBColor(0xF5, 0xF3, 0xFF)
SOFT_AMBER = RGBColor(0xFF, 0xFB, 0xEB)
SOFT_ROSE = RGBColor(0xFF, 0xF1, 0xF2)
BORDER_LT = RGBColor(0xCB, 0xD5, 0xE1)
BORDER_DK = RGBColor(0x33, 0x52, 0x80)

SW, SH = 13.333, 7.5
ML = 0.58
CW = SW - 2 * ML

prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)
BLANK = prs.slide_layouts[6]


def _bg(slide, filename: str) -> None:
    p = ASSET / filename
    if p.exists():
        slide.shapes.add_picture(str(p), Inches(0), Inches(0), Inches(SW), Inches(SH))


def _rect(slide, x, y, w, h, fill: RGBColor, line: RGBColor | None = None, line_pt: float = 1.2, rounded: bool = True):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(st, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        sh.adjustments[0] = 0.07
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
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(3)
        r = p.add_run()
        r.text = line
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


def _header(slide, kicker: str, title: str, page_num: int, total: int = 12, dark: bool = False) -> None:
    kc = TEAL_LT if dark else TEAL
    tc = INK_DARK if dark else NAVY
    lc = BORDER_DK if dark else BORDER_LT
    pc = BODY_DARK if dark else MUTED_LT
    _text(slide, ML, 0.28, CW - 1.5, 0.32, kicker, size=14, color=kc, bold=True, font=FONT_MONO)
    _text(slide, ML, 0.58, CW - 0.2, 0.60, title, size=29, color=tc, bold=True)
    _rect(slide, ML, 1.24, CW, 0.025, lc, rounded=False)
    # 统一右下角页码：位置、Consolas 字体、14pt 加粗
    _text(slide, SW - 1.55, SH - 0.52, 0.98, 0.35, f"{page_num:02d} / {total:02d}",
          size=14, color=pc, bold=True, font=FONT_MONO, align=PP_ALIGN.RIGHT)


def _badge(slide, x, y, w, h, value: str, label: str, accent: RGBColor, dark: bool = True) -> None:
    bg = GLASS_DK if dark else WHITE
    bd = accent
    _rect(slide, x, y, w, h, bg, bd, line_pt=1.8)
    _text(slide, x + 0.1, y + 0.18, w - 0.2, 0.58, value, size=31, color=accent, bold=True, font=FONT_NUM, align=PP_ALIGN.CENTER)
    _text(slide, x + 0.1, y + 0.80, w - 0.2, 0.36, label, size=14.5, color=BODY_DARK if dark else BODY_LT, bold=True, align=PP_ALIGN.CENTER)


def _table(slide, x, y, w, h, rows: list[list[str]], col_widths: list[float], font_sz: float = 15, hdr_bg: RGBColor = NAVY):
    tbl = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = hdr_bg
            elif ri % 2 == 1:
                cell.fill.fore_color.rgb = WHITE
            else:
                cell.fill.fore_color.rgb = RGBColor(0xF1, 0xF5, 0xF9)
            tf = cell.text_frame
            tf.word_wrap = True
            tf.margin_left = tf.margin_right = Pt(6)
            tf.margin_top = tf.margin_bottom = Pt(3)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 and ri > 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_ZH
            r.font.size = Pt(font_sz if ri > 0 else font_sz + 0.5)
            r.font.bold = (ri == 0 or ci == 0)
            r.font.color.rgb = WHITE if ri == 0 else BODY_LT


def main() -> None:
    sg = json.loads((MET / "sgbm_benchmark.json").read_text(encoding="utf-8"))
    cn = json.loads((MET / "cnn_quality_cv.json").read_text(encoding="utf-8"))
    jt = json.loads((MET / "joint_pipeline_eval.json").read_text(encoding="utf-8"))

    s0, s7, sf = sg["summary_table"][0], sg["summary_table"][1], sg["summary_table"][2]
    c6, c3, cr = cn["summary_table"][0], cn["summary_table"][1], cn["summary_table"][2]
    ts = jt["test_summary"]

    # ==================== 01 封面 ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_hero_prism.png")
    _rect(sl, ML, 1.32, 4.35, 0.44, RGBColor(0x0D, 0x4E, 0x4F), TEAL_LT, line_pt=1.3)
    _text(sl, ML + 0.14, 1.36, 4.1, 0.36, "LCPG 3D MICROSCOPY · AI COURSE PROJECT", size=12.5, color=TEAL_LT, bold=True, font=FONT_MONO)
    _text(sl, ML, 2.02, 9.2, 1.05, "PolarStereo-Micro", size=58, color=INK_DARK, bold=True, font=FONT_NUM)
    _text(sl, ML, 3.12, 9.6, 0.95, "SGBM 双目立体匹配与最小 CNN\n帧质量分类联合门控系统", size=31, color=TEAL_LT, bold=True)
    _text(sl, ML, 4.38, 8.8, 0.45, "职责解耦 · 轻量化可解释 · 端到端闭环验证", size=20, color=BODY_DARK, bold=True)

    bw = 2.82
    gap = 0.25
    by = 5.42
    _badge(sl, ML, by, bw, 1.30, f"{s0['all15_epe']:.3f} px", "SGBM 默认 15 景 EPE", TEAL_LT)
    _badge(sl, ML + bw + gap, by, bw, 1.30, f"{c6['roc_auc_mean']:.4f}", "最小 CNN 分组 CV AUC", VIOLET_LT)
    _badge(sl, ML + 2 * (bw + gap), by, bw, 1.30, f"{cn['params_6ch']:,}", "CNN 可训练参数量", AMBER_LT)
    _badge(sl, ML + 3 * (bw + gap), by, bw, 1.30, f"{ts['abnormal_rejected']}/{ts['abnormal_total']}", "独立测试异常拦截", RGBColor(0xFB, 0x71, 0x85))

    # ==================== 02 应用场景与成像原理 ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_porcelain_a.png")
    _header(sl, "01 / BACKGROUND", "应用场景与单光路 3D 显微成像原理", 2)

    _rect(sl, ML, 1.58, 5.85, 4.10, WHITE, TEAL, line_pt=1.8)
    _text(sl, ML + 0.28, 1.78, 5.3, 0.46, "观测场景与传统显微局限", size=22, color=TEAL, bold=True)
    _text(sl, ML + 0.28, 2.38, 5.3, 3.0,
          "• 适用：生物微结构、微纳光栅、材料表面。\n"
          "• 普通二维镜：仅记录强度，丢失深度信息。\n"
          "• 双光路体视镜：体积大，视场易不重合。\n"
          "• 共聚焦扫描仪：成本高，难实时动态观测。",
          size=17.5, color=BODY_LT, bold=True)

    _rect(sl, ML + 6.32, 1.58, 5.85, 4.10, WHITE, VIOLET, line_pt=1.8)
    _text(sl, ML + 6.60, 1.78, 5.3, 0.46, "LCPG 单光路分时双视角原理", size=22, color=VIOLET, bold=True)
    _text(sl, ML + 6.60, 2.38, 5.3, 3.0,
          "• 单物镜 + 偏振光栅正交分光（±1 级）。\n"
          "• 电控液晶交替拍摄左（A）右（B）两帧。\n"
          "• 由水平像素位移（视差 d）恢复相对高度。\n"
          "• 针孔近似：z = f · b / (d + doffs)。",
          size=17.5, color=BODY_LT, bold=True)

    _rect(sl, ML, 5.95, CW, 0.86, SOFT_TEAL, TEAL, line_pt=1.4)
    _text(sl, ML + 0.25, 6.08, CW - 0.5, 0.60,
          "核心问题：若 A/B 帧存在欠曝、过曝、离焦、错帧或串扰，直接匹配将输出大面积错误深度。",
          size=17.5, color=NAVY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # ==================== 03 总体流程 ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_porcelain_b.png")
    _header(sl, "02 / PIPELINE", "最简双模块串联流程与职责解耦", 3)
    _rect(sl, ML, 1.50, CW, 4.55, WHITE, BORDER_LT, line_pt=1.4)
    _pic_fit(sl, FIGS / "fig01_pipeline_architecture.png", ML + 0.14, 1.62, CW - 0.28, 4.30)
    _rect(sl, ML, 6.20, CW, 0.64, SOFT_VIOLET, VIOLET, line_pt=1.3)
    _text(sl, ML + 0.2, 6.26, CW - 0.4, 0.52,
          "CNN 仅判“能否匹配”不预测深度；SGBM 仅算“像素视差”不解释故障，接口清晰可独立替换。",
          size=17, color=NAVY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # ==================== 04 数据与退化 ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_porcelain_c.png")
    _header(sl, "03 / DATA & DEGRADATIONS", "数据来源、PFM 修正与 6 类合成退化 [1]", 4)
    _rect(sl, ML, 1.48, CW, 4.42, WHITE, BORDER_LT, line_pt=1.3)
    _pic_fit(sl, FIGS / "fig02_data_and_degradations.png", ML + 0.12, 1.56, CW - 0.24, 4.24)
    _rect(sl, ML, 6.06, CW, 0.76, SOFT_AMBER, AMBER, line_pt=1.3)
    _text(sl, ML + 0.2, 6.14, CW - 0.4, 0.60,
          "修正 PFM scale=-1/255 字节序陷阱；变体同组归并为 12 物理场景族防泄漏。\n"
          "注：450 对退化标签由程序合成，仅验证人工扰动识别能力，真实故障仍需实采标注。",
          size=16.5, color=NAVY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # ==================== 05 模块一：SGBM ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_dark_sapphire.png")
    _header(sl, "04 / MODULE 1 · SGBM", "SGBM 双目立体匹配原理与关键参数 [2][5]", 5, dark=True)

    _table(sl, ML, 1.58, 7.65, 4.30, [
        ["参数", "默认配置", "核心含义"],
        ["blockSize", "5 (奇数)", "匹配窗口；越大越稳但边缘变粗"],
        ["P1 / P2", "200 / 800", "小/大视差跳变平滑惩罚"],
        ["disp12MaxDiff", "1 px", "左右视差一致性最大容差"],
        ["uniquenessRatio", "10", "最优相对次优代价优势比例"],
        ["speckleWin / Range", "100 / 2", "斑点噪声滤波窗口与容差"],
        ["mode", "HH4", "四方向半全局动态规划聚合"],
    ], [2.25, 1.70, 3.70], font_sz=16, hdr_bg=TEAL)

    _rect(sl, ML + 8.0, 1.58, 4.17, 4.30, GLASS_DK, TEAL_LT, line_pt=1.6)
    _text(sl, ML + 8.26, 1.82, 3.65, 0.44, "实现要点与深度公式", size=21, color=TEAL_LT, bold=True)
    _text(sl, ML + 8.26, 2.40, 3.65, 3.25,
          "• 整数视差除以 16 转浮点。\n"
          "• 有效掩膜过滤 Inf / NaN /\n  ≤0 及越界值，置 NaN。\n"
          "• 可选 LRC + 3×3 中值滤波。\n"
          "• 针孔近似公式：\n  z = f · b / (d + doffs)\n"
          "• 远心光路绝对高度需标定。",
          size=17.5, color=BODY_DARK, bold=True)

    _rect(sl, ML, 6.14, CW, 0.66, GLASS_DK, BORDER_DK, line_pt=1.2)
    _text(sl, ML + 0.25, 6.22, CW - 0.5, 0.50,
          "不依赖训练数据 · 运行可解释 · 适合作为课程作业的传统视觉基线",
          size=19, color=TEAL_LT, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # ==================== 06 模块二：最小 CNN ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_dark_aurora.png")
    _header(sl, "05 / MODULE 2 · MINIMAL CNN", "MinimalQualityCNN 结构与训练设置 [3][4]", 6, dark=True)

    _table(sl, ML, 1.58, 7.65, 4.30, [
        ["网络层", "输出尺寸", "作用"],
        ["输入层（双图拼接）", "6×128×128", "联合观察曝光差/错帧/串扰"],
        ["Conv1 + BN + ReLU", "16×64×64", "颜色、亮度与基础边缘"],
        ["Conv2 + BN + ReLU", "32×32×32", "模糊、错位与局部纹理"],
        ["Conv3 + BN + ReLU", "64×16×16", "大感受野空间退化组合"],
        ["AdaptiveAvgPool2d(1)", "64×1×1", "全局特征汇总并压缩参数"],
        ["Dropout(0.2)+Linear", "1 (logit)", "Sigmoid 输出异常概率"],
    ], [2.95, 1.75, 2.95], font_sz=15.5, hdr_bg=VIOLET)

    _rect(sl, ML + 8.0, 1.58, 4.17, 4.30, GLASS_DK, VIOLET_LT, line_pt=1.6)
    _text(sl, ML + 8.26, 1.82, 3.65, 0.44, "训练与轻量化部署", size=21, color=VIOLET_LT, bold=True)
    _text(sl, ML + 8.26, 2.40, 3.65, 3.25,
          f"• 参数量：{cn['params_6ch']:,} 个\n"
          "• 损失：带正类权重 BCE\n  (pos_weight = 1.5)\n"
          "• 优化：Adam lr=1e-3,\n  weight_decay=1e-4\n"
          "• 5 折分组 CV × 3 种子\n"
          "• 融合 NumPy 推理导出：\n"
          f"  最大概率差 {cn['numpy_export_max_prob_diff']:.2e}",
          size=17.5, color=BODY_DARK, bold=True)

    _rect(sl, ML, 6.14, CW, 0.66, GLASS_DK, BORDER_DK, line_pt=1.2)
    _text(sl, ML + 0.25, 6.22, CW - 0.5, 0.50,
          "仅 2.4 万参数即可在 CPU 快速运行，无需深度视差网、蒸馏或模型集成",
          size=19, color=VIOLET_LT, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # ==================== 07 联合质量门控 ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_porcelain_a.png")
    _header(sl, "06 / JOINT GATE", "双模块三态联合质量门控决策逻辑", 7)

    cw3 = 3.82
    gap3 = 0.34
    cards = [
        ("状态 A · CNN 拦截", f"p > {cn['selected_threshold']:.2f}", "CNN 判定为异常\n建议重新采集\n\ndepth = None\n（跳过深度输出）", ROSE, SOFT_ROSE),
        ("状态 B · 有效视差过少", f"r < {cn['min_valid_ratio']:.2f}", "视差有效区域过少\n结果不可信\n\ndepth = None\n（拦截低覆盖误算）", AMBER, SOFT_AMBER),
        ("状态 C · 合格放行", "p ≤ 0.50 且 r ≥ 0.25", "允许进行视差或深度分析\n\n输出视差图与有效率\n可选针孔近似深度 z", TEAL, SOFT_TEAL),
    ]
    for i, (ttl, cond, body, col, bg) in enumerate(cards):
        cx = ML + i * (cw3 + gap3)
        _rect(sl, cx, 1.66, cw3, 3.85, bg, col, line_pt=2.0)
        _text(sl, cx + 0.22, 1.88, cw3 - 0.44, 0.45, ttl, size=21, color=col, bold=True, align=PP_ALIGN.CENTER)
        _rect(sl, cx + 0.45, 2.44, cw3 - 0.90, 0.52, WHITE, col, line_pt=1.2)
        _text(sl, cx + 0.48, 2.50, cw3 - 0.96, 0.40, cond, size=17.5, color=NAVY, bold=True, font=FONT_MONO, align=PP_ALIGN.CENTER)
        _text(sl, cx + 0.24, 3.16, cw3 - 0.48, 2.1, body, size=18.5, color=BODY_LT, bold=True, align=PP_ALIGN.CENTER)

    _rect(sl, ML, 5.88, CW, 0.88, WHITE, NAVY, line_pt=1.5)
    _text(sl, ML + 0.25, 5.96, CW - 0.5, 0.72,
          f"阈值说明：quality_threshold = {cn['selected_threshold']:.2f} 来自 5 折合成验证集（精密约束 ≥0.88 下最大化 F2）；\n"
          f"min_valid_ratio = {cn['min_valid_ratio']:.2f} 为演示经验初值。均非真实显微光路标定最优值。",
          size=17, color=NAVY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # ==================== 08 实验一：SGBM 评测 ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_porcelain_b.png")
    _header(sl, "07 / EXPERIMENT 1 · SGBM", "SGBM 参数与后处理定量对比（Middlebury v3）", 8)
    _rect(sl, ML, 1.48, CW, 4.46, WHITE, BORDER_LT, line_pt=1.3)
    _pic_fit(sl, FIGS / "fig03_sgbm_benchmark.png", ML + 0.12, 1.56, CW - 0.24, 4.28)
    _rect(sl, ML, 6.10, CW, 0.72, SOFT_TEAL, TEAL, line_pt=1.3)
    _text(sl, ML + 0.2, 6.16, CW - 0.4, 0.60,
          f"LRC + 中值滤波将全 15 景 EPE 从 {s0['all15_epe']:.3f} px 降至 {sf['all15_epe']:.3f} px（Bad-3 降至 {sf['all15_bad3']:.2f}%）；\n"
          f"window=7（{s7['all15_epe']:.3f} px）边缘变粗，印证文档窗口权衡规律。",
          size=17, color=NAVY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # ==================== 09 实验二：最小 CNN ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_porcelain_c.png")
    _header(sl, "08 / EXPERIMENT 2 · MINIMAL CNN", "5 折分组交叉验证：6 通道 vs 3 通道 vs 单阈值规则", 9)
    _rect(sl, ML, 1.46, 8.20, 5.42, WHITE, BORDER_LT, line_pt=1.3)
    _pic_fit(sl, FIGS / "fig04_cnn_evaluation.png", ML + 0.08, 1.54, 8.04, 5.26)

    _table(sl, ML + 8.44, 1.54, 3.73, 2.52, [
        ["模型", "AUC", "召回率"],
        ["6 通道 CNN", f"{c6['roc_auc_mean']:.4f}", f"{c6['recall_mean']*100:.1f}%"],
        ["3 通道单目", f"{c3['roc_auc_mean']:.4f}", f"{c3['recall_mean']*100:.1f}%"],
        ["SGBM 规则", f"{cr['roc_auc_mean']:.4f}", f"{cr['recall_mean']*100:.1f}%"],
    ], [1.55, 1.12, 1.06], font_sz=15, hdr_bg=VIOLET)

    _rect(sl, ML + 8.44, 4.30, 3.73, 2.56, SOFT_VIOLET, VIOLET, line_pt=1.5)
    _text(sl, ML + 8.66, 4.48, 3.30, 0.42, "关键实验发现", size=20, color=VIOLET, bold=True)
    _text(sl, ML + 8.66, 4.98, 3.30, 1.78,
          "• 错帧召回：6ch 73% vs 3ch 20%\n"
          "• 曝光失衡：6ch 100% vs 3ch 80%\n"
          "• 欠曝/暗帧：6ch 100% 召回\n"
          f"• 准确率 {c6['accuracy_mean']*100:.1f}% · F1 {c6['f1_mean']:.4f}",
          size=16.5, color=BODY_LT, bold=True)

    # ==================== 10 实验三：门控与真实显微 ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_porcelain_a.png")
    _header(sl, "09 / EXPERIMENT 3 · GATE & REAL MICRO", "正常/异常视差对比与真实显微定性告警", 10)
    _rect(sl, ML, 1.46, CW, 2.86, WHITE, BORDER_LT, line_pt=1.3)
    _pic_fit(sl, FIGS / "fig05_normal_vs_abnormal_gate.png", ML + 0.10, 1.54, CW - 0.20, 2.70)

    _rect(sl, ML, 4.46, 6.20, 2.40, WHITE, BORDER_LT, line_pt=1.3)
    _pic_fit(sl, FIGS / "fig06_real_micro_demo.png", ML + 0.10, 4.52, 6.00, 2.28)

    _rect(sl, ML + 6.46, 4.46, 5.71, 2.40, SOFT_ROSE, ROSE, line_pt=1.5)
    _text(sl, ML + 6.72, 4.64, 5.20, 0.42, "联合门控实测汇总", size=20.5, color=ROSE, bold=True)
    _text(sl, ML + 6.72, 5.14, 5.20, 1.62,
          f"• 独立测试集：正常放行 {ts['normal_accepted']}/{ts['normal_total']}，异常拦截 {ts['abnormal_rejected']}/{ts['abnormal_total']}。\n"
          "• 唯一漏检：Recycle 模糊帧（p = 0.484）。\n"
          "• 真实显微 3 组：左右均差 0.78–0.89，CNN\n"
          "  概率 >0.989 全部拦截（有效率 0–3.6%）。",
          size=15.5, color=BODY_LT, bold=True)

    # ==================== 11 结论、局限与参考文献 ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_porcelain_b.png")
    _header(sl, "10 / CONCLUSION & REFERENCES", "总结、改进方向与参考文献", 11)

    _rect(sl, ML, 1.50, 5.85, 2.52, SOFT_TEAL, TEAL, line_pt=1.5)
    _text(sl, ML + 0.24, 1.66, 5.37, 0.40, "核心结论", size=20.5, color=TEAL, bold=True)
    _text(sl, ML + 0.24, 2.12, 5.37, 1.78,
          "• 双模块闭环实现质检门控与视差计算。\n"
          f"• 6 通道 CNN 达 AUC {c6['roc_auc_mean']:.4f}（2.4 万参数）。\n"
          f"• SGBM 默认 {s0['all15_epe']:.3f} px，LRC 后 {sf['all15_epe']:.3f} px。",
          size=16.5, color=BODY_LT, bold=True)

    _rect(sl, ML + 6.32, 1.50, 5.85, 2.52, SOFT_AMBER, AMBER, line_pt=1.5)
    _text(sl, ML + 6.56, 1.66, 5.37, 0.40, "局限与后续改进", size=20.5, color=AMBER, bold=True)
    _text(sl, ML + 6.56, 2.12, 5.37, 1.78,
          "• 补充真实显微故障采集与人工复核标注。\n"
          "• 提升输入分辨率以改善小位移错帧检出。\n"
          "• 结合标准台阶标定建立微米级高度映射。",
          size=17.5, color=BODY_LT, bold=True)

    _rect(sl, ML, 4.24, CW, 2.58, WHITE, BORDER_LT, line_pt=1.4)
    _text(sl, ML + 0.26, 4.38, CW - 0.52, 0.36, "参考文献", size=19, color=NAVY, bold=True)
    _text(sl, ML + 0.26, 4.78, CW - 0.52, 1.94,
          "[1] Scharstein D, et al. High-resolution stereo datasets with subpixel-accurate ground truth. GCPR, 2014.\n"
          "[2] Hirschmüller H. Stereo processing by semiglobal matching and mutual information. IEEE TPAMI, 2008.\n"
          "[3] He K, et al. Deep residual learning for image recognition. CVPR, 2016.\n"
          "[4] Ioffe S, Szegedy C. Batch normalization: Accelerating deep network training. ICML, 2015.\n"
          "[5] Bradski G. The OpenCV library. Dr. Dobb's Journal, 2000.",
          size=14.5, color=BODY_LT, bold=False)

    # ==================== 12 项目分工 ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_dark_sapphire.png")
    _header(sl, "11 / TEAM ROLES", "项目角色分工（仅列职责）", 12, dark=True)

    roles = [
        ("角色 A · 数据与 SGBM", TEAL_LT,
         "• PFM 修正与 12 场景族划分\n• 6 类合成退化数据集构建\n• SGBM 参数与 LRC 后处理\n• 针孔深度估算与指标统计"),
        ("角色 B · CNN 与门控", VIOLET_LT,
         "• MinimalQualityCNN 训练\n• 5 折分组 CV 与单目消融\n• 阈值选择与三态门控串联\n• 融合 NumPy 导出与校验"),
        ("角色 C · 集成与交付", AMBER_LT,
         "• 离线桌面客户端与截图\n• 6 张图表与 LaTeX 报告\n• 12 页 PPT 与视频合成\n• 单测、打包与隐私审计"),
    ]
    rw = 3.82
    for i, (ttl, col, txt) in enumerate(roles):
        rx = ML + i * (rw + 0.34)
        _rect(sl, rx, 1.88, rw, 3.88, GLASS_DK, col, line_pt=1.8)
        _text(sl, rx + 0.24, 2.26, rw - 0.48, 0.48, ttl, size=20.5, color=col, bold=True)
        _text(sl, rx + 0.24, 3.04, rw - 0.48, 2.38, txt, size=17.5, color=BODY_DARK, bold=True)

    _rect(sl, ML, 6.08, CW, 0.68, GLASS_DK, BORDER_DK, line_pt=1.2)
    _text(sl, ML + 0.25, 6.16, CW - 0.5, 0.52,
          "感谢审阅 · 全部指标源自同一批实测运行日志，可按附录命令完整复现",
          size=19, color=INK_DARK, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    out_ppt = PPT_DIR / "PolarStereo-Micro_汇报PPT.pptx"
    prs.save(str(out_ppt))
    dst_ppt = SUBMIT_DIR / "03_汇报PPT_PolarStereo-Micro.pptx"
    dst_ppt.write_bytes(out_ppt.read_bytes())
    print(f"[PPT 完成] {out_ppt} ({len(prs.slides)} 页, {out_ppt.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
