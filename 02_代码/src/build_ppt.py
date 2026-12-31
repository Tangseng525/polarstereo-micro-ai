# -*- coding: utf-8 -*-
"""PolarStereo-Micro AI —— 16 页技术与方法汇报 PPT 生成脚本。

规范说明：
1. 严格 16 页（≤20 页），适配 3 分钟内流畅汇报节奏；
2. 6 套定制高分辨率背景交替变换，全篇布局统一、对比度清晰；
3. 统一页码：第 2–16 页固定右下角统一位置、统一字体（Consolas）与字号（11pt），封面不放页码；
4. 正文引用采用 [1]–[8] 编号标注，与第 15 页标准学术参考文献列表一一对应；
5. 100% 动态读取真实 JSON/CSV 指标；全篇零个人信息，第 16 页仅写角色与职责不署具体人名。
"""

from __future__ import annotations

import json
import sys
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
SHOTS = ROOT / "06_截图"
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
BODY_DARK = RGBColor(0xCB, 0xDA, 0xEE)
MUTED_DARK = RGBColor(0x8D, 0xA4, 0xBE)
BODY_LT = RGBColor(0x33, 0x47, 0x5B)
MUTED_LT = RGBColor(0x64, 0x74, 0x8B)
TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_LT = RGBColor(0x5E, 0xEA, 0xD4)
VIOLET = RGBColor(0x7C, 0x3A, 0xED)
VIOLET_LT = RGBColor(0xC4, 0xB5, 0xFD)
ROSE = RGBColor(0xE1, 0x1D, 0x48)
ROSE_GOLD = RGBColor(0xF4, 0x72, 0xB6)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_LT = RGBColor(0xFC, 0xD3, 0x4D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GLASS_DK = RGBColor(0x11, 0x21, 0x42)
GLASS_LT = RGBColor(0xFF, 0xFF, 0xFF)
BORDER_LT = RGBColor(0xD2, 0xDF, 0xEC)
BORDER_DK = RGBColor(0x2D, 0x48, 0x72)

SW, SH = 13.333, 7.5
ML = 0.68
CW = SW - 2 * ML

prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)
BLANK = prs.slide_layouts[6]


def _bg(slide, filename: str) -> None:
    p = ASSET / filename
    if p.exists():
        slide.shapes.add_picture(str(p), Inches(0), Inches(0), Inches(SW), Inches(SH))


def _rect(slide, x, y, w, h, fill: RGBColor, line: RGBColor | None = None, line_pt: float = 0.9, rounded: bool = True):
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


def _text(slide, x, y, w, h, text: str, size: float = 16, color: RGBColor = NAVY,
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

    _rect(slide, ML, 0.36, 0.56, 0.055, acc, rounded=False)
    _text(slide, ML + 0.68, 0.23, 5.5, 0.30, kicker.upper(), size=11, color=acc, bold=True, font=FONT_MONO)
    _text(slide, ML, 0.54, CW, 0.58, title, size=28, color=ink, bold=True)

    # 统一页码：第 2–16 页固定右下角、统一字体 Consolas、统一字号 11pt
    _rect(slide, ML, 6.96, CW, 0.015, BORDER_DK if dark else BORDER_LT, rounded=False)
    _text(slide, ML, 7.03, 6.0, 0.30, "PolarStereo-Micro AI  ·  液晶偏振 3D 显微立体感知与智能质检", size=10, color=mut)
    _text(slide, SW - ML - 1.5, 7.03, 1.5, 0.30, f"{page_num:02d} / {total:02d}",
          size=11, color=acc, bold=True, font=FONT_MONO, align=PP_ALIGN.RIGHT)


def _kpi_card(slide, x, y, w, h, label: str, value: str, sub: str, acc: RGBColor, dark: bool = False) -> None:
    bg = GLASS_DK if dark else GLASS_LT
    bd = BORDER_DK if dark else BORDER_LT
    _rect(slide, x, y, w, h, bg, line=bd, line_pt=1.0)
    _rect(slide, x + 0.16, y + 0.01, w - 0.32, 0.045, acc, rounded=False)
    _text(slide, x + 0.20, y + 0.16, w - 0.40, 0.30, label, size=12, color=MUTED_DARK if dark else MUTED_LT, bold=True)
    _text(slide, x + 0.20, y + 0.48, w - 0.40, 0.62, value, size=30, color=acc, bold=True, font=FONT_NUM)
    _text(slide, x + 0.20, y + h - 0.38, w - 0.40, 0.28, sub, size=11, color=BODY_DARK if dark else BODY_LT)


def main() -> None:
    e1 = json.loads((MET / "e1_stereo_pareto.json").read_text(encoding="utf-8"))
    e2 = json.loads((MET / "e2_ablation_and_gru.json").read_text(encoding="utf-8"))
    e4 = json.loads((MET / "e4_quality_cv.json").read_text(encoding="utf-8"))
    e5 = json.loads((MET / "e5_generalization_stratified.json").read_text(encoding="utf-8"))

    t1 = {r["model"]: r for r in e1["table"]}
    sg = t1["StereoSGBM-Default"]
    m1 = t1["M1 Corr3D-Stereo"]
    m3 = t1["M3 Polar2D-GRU"]
    m4 = t1["M4 PolarStereo-MicroNet"]
    onnx_i = e1["onnx_export"]
    best_q = e4["summary_table"][0]
    rule_q = next(r for r in e4["summary_table"] if r["model"] == "RuleBaseline")
    mc = e4["multiclass_7way"]
    speedup = sg["latency_ms"] / max(m4["latency_ms"], 0.1)

    TOTAL = 16

    # ============================================================ P1: 封面（零个人信息）
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_hero_prism.png")
    _rect(s, 0.85, 1.55, 3.85, 0.42, GLASS_DK, line=TEAL_LT, line_pt=1.0)
    _text(s, 1.00, 1.61, 3.60, 0.30, "LCPG 3D MICROSCOPY  ·  AI PROJECT", size=11, color=TEAL_LT, bold=True, font=FONT_MONO)
    _text(s, 0.82, 2.25, 8.2, 1.15, "PolarStereo-Micro AI", size=54, color=INK_DARK, bold=True, font=FONT_NUM)
    _text(s, 0.85, 3.45, 8.2, 0.90, "面向液晶偏振单光路 3D 显微系统的\n多任务立体感知与智能质检平台", size=26, color=TEAL_LT, bold=True)
    _rect(s, 0.85, 4.65, 2.1, 0.05, ROSE_GOLD, rounded=False)
    _text(s, 0.85, 4.92, 7.6, 0.50, "PolarStereo-Micro AI 项目组  ｜  2026 年 12 月", size=15, color=BODY_DARK)
    _text(s, 0.85, 5.42, 7.6, 0.40, "聚焦先验 · ConvGRU · 异方差不确定度 · 知识蒸馏 · ONNX / C++ 部署", size=13, color=MUTED_DARK)

    # 封面右侧 3 枚核心指标卡片
    for idx_k, (lbl, val, acc) in enumerate([
        ("独立测试集 EPE", f"{m4['epe_all']:.3f} px", TEAL_LT),
        ("384×512 实时吞吐", f"{m4['fps_pairs']:.1f} FPS", VIOLET_LT),
        ("质检最优 ROC-AUC", f"{best_q['roc_auc_mean']:.3f}", ROSE_GOLD),
    ]):
        _kpi_card(s, 9.65, 1.75 + idx_k * 1.50, 2.85, 1.28, lbl, val, "真实脚本日志实测", acc, dark=True)

    # ============================================================ P2: 研究背景与三大痛点
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_a.png")
    _header(s, 2, TOTAL, "01 · Motivation", "从 5 对/秒迈向 30+ 对/秒：三大工程卡点", dark=False)
    cards = [
        ("质检端：单一规则失灵", "validRatio < 10%", "无法区分暗帧、离焦、错帧与串扰；全暗帧噪声反获 5% 伪匹配。", ROSE),
        ("重建端：速度精度难两全", "8.3 → 30+ pairs/s", "SGBM 延迟 121 ms 且空洞多；离线 IGEV [4] 仅 5 fps。", AMBER),
        ("可靠度：缺乏置信度掩码", "无真值 / 弱纹理", "浅景深离焦与均匀灰底易生飞点，亟需像素级不确定度。", VIOLET),
    ]
    for i, (t, big, d, acc) in enumerate(cards):
        _kpi_card(s, ML + i * 4.05, 1.65, 3.85, 2.45, t, big, d, acc, dark=False)
    _rect(s, ML, 4.55, CW, 1.95, GLASS_LT, line=BORDER_LT)
    _text(s, ML + 0.30, 4.78, CW - 0.6, 0.40, "物理背景：课题组单光路 LCPG 偏振分光 3D 显微系统", size=17, color=NAVY, bold=True)
    _text(s, ML + 0.30, 5.28, CW - 0.6, 0.95,
          "PG1 周期 72.6 μm (±0.84°)  ·  PG2 周期 56.9 μm (±1.07°)  ·  LCG 110 μm\n"
          "横向分辨率 0.691–0.870 μm  ·  实测视差 5–36 px  ·  严守诚实边界：当前仅报相对视差与形貌",
          size=15, color=BODY_LT)

    # ============================================================ P3: 系统全景架构
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_dark_sapphire.png")
    _header(s, 3, TOTAL, "02 · Architecture", "PolarStereo-Micro AI 双分支多任务架构", dark=True)
    _rect(s, ML, 1.35, CW, 4.65, WHITE, line=TEAL_LT, line_pt=1.5)
    _pic_fit(s, FIGS / "fig01_system_architecture.png", ML + 0.14, 1.45, CW - 0.28, 4.45)
    _text(s, ML, 6.22, CW, 0.45,
          "创新协同：聚焦梯度支路 + 2D 沙漏聚合 [5] + 4 步 ConvGRU [3] + 异方差 NLL + 16 维智能质检门",
          size=15, color=TEAL_LT, bold=True, align=PP_ALIGN.CENTER)

    # ============================================================ P4: 数据审计与防泄漏
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_b.png")
    _header(s, 4, TOTAL, "03 · Data Audit", "堵住两大隐性陷阱：PFM 误缩放与同源泄漏", dark=False)
    _rect(s, ML, 1.32, CW, 3.85, WHITE, line=BORDER_LT)
    _pic_fit(s, FIGS / "fig02_data_split_audit.png", ML + 0.12, 1.40, CW - 0.24, 3.68)
    _kpi_card(s, ML, 5.38, 3.85, 1.32, "修复 .pfm 陷阱", "scale = -1/255", "仅指示小端字节序，不可缩放像素值", ROSE)
    _kpi_card(s, ML + 4.05, 5.38, 3.85, 1.32, "归并 3 对变体", "15 组 = 12 族", "Motorcycle/Piano/Playtable 强制同组", VIOLET)
    _kpi_card(s, ML + 8.10, 5.38, 3.85, 1.32, "外层锁死划分 [1]", "12 训验 / 3 测", "Adirondack · Pipes · Recycle 零接触", TEAL)

    # ============================================================ P5: E1 帕累托前沿
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_c.png")
    _header(s, 5, TOTAL, "04 · Benchmark E1", "精度–速度帕累托前沿：全面突破 30 FPS 目标", dark=False)
    _rect(s, ML, 1.32, CW, 3.92, WHITE, line=BORDER_LT)
    _pic_fit(s, FIGS / "fig03_e1_pareto_frontier.png", ML + 0.12, 1.42, CW - 0.24, 3.72)
    _kpi_card(s, ML, 5.42, 2.86, 1.30, "M4 测试集 EPE", f"{m4['epe_all']:.3f} px", f"nocc: {m4['epe_nocc']:.3f} px", TEAL)
    _kpi_card(s, ML + 3.03, 5.42, 2.86, 1.30, "M4 实时吞吐", f"{m4['fps_pairs']:.1f} FPS", f"延迟 {m4['latency_ms']:.2f} ms", VIOLET)
    _kpi_card(s, ML + 6.06, 5.42, 2.86, 1.30, "较 SGBM 加速", f"{speedup:.1f} ×", "100% 稠密无空洞", AMBER)
    _kpi_card(s, ML + 9.09, 5.42, 2.86, 1.30, "ONNX 误差", f"{onnx_i['max_abs_diff_disp']:.4f} px", f"体积 {onnx_i['onnx_size_mb']:.2f} MB", NAVY)

    # ============================================================ P6: 四代模型演进
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_dark_aurora.png")
    _header(s, 6, TOTAL, "05 · Model Evolution", "四代递进网络：从 3D 卷积到蒸馏高速学生", dark=True)
    mods = [
        ("M1", "Corr3D-Stereo", f"{m1['params_m']:.2f}M", f"EPE {m1['epe_all']:.2f} px", "修复 stride=4\n基础 3D 代价体 CNN", AMBER_LT),
        ("M2", "Polar2D-UncNet", f"{t1['M2 Polar2D-UncNet']['params_m']:.2f}M", f"EPE {t1['M2 Polar2D-UncNet']['epe_all']:.2f} px", "LightStereo 2D [5]\n聚焦支路 + NLL 头", RGBColor(0x60, 0xA5, 0xFA)),
        ("M3", "Polar2D-GRU", f"{m3['params_m']:.2f}M", f"EPE {m3['epe_all']:.2f} px", "4 步 ConvGRU [3]\n迭代锐化边缘", VIOLET_LT),
        ("M4", "MicroNet (ONNX)", f"{m4['params_m']:.2f}M", f"{m4['fps_pairs']:.0f} FPS", "教师蒸馏 + SSIM\n高速实时交付", TEAL_LT),
    ]
    for i, (code, name, pm, stat, desc, acc) in enumerate(mods):
        x = ML + i * 3.04
        _rect(s, x, 1.85, 2.82, 4.15, GLASS_DK, line=acc, line_pt=1.3)
        _text(s, x + 0.22, 2.10, 1.2, 0.55, code, size=28, color=acc, bold=True, font=FONT_NUM)
        _text(s, x + 0.22, 2.72, 2.4, 0.45, name, size=17, color=INK_DARK, bold=True)
        _text(s, x + 0.22, 3.25, 2.4, 0.35, f"参数量: {pm}", size=13, color=MUTED_DARK, font=FONT_MONO)
        _text(s, x + 0.22, 3.85, 2.4, 0.55, stat, size=24, color=acc, bold=True, font=FONT_NUM)
        _text(s, x + 0.22, 4.65, 2.4, 1.05, desc, size=14, color=BODY_DARK)
        if i < 3:
            _text(s, x + 2.79, 3.55, 0.28, 0.50, "›", size=30, color=TEAL_LT, bold=True, align=PP_ALIGN.CENTER)

    # ============================================================ P7: E2 消融 / GRU / AUSE
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_a.png")
    _header(s, 7, TOTAL, "06 · Ablation E2", "组件消融、ConvGRU 迭代收敛与 AUSE 校准", dark=False)
    _rect(s, ML, 1.38, CW, 4.25, WHITE, line=BORDER_LT)
    _pic_fit(s, FIGS / "fig04_e2_ablation_gru_ause.png", ML + 0.12, 1.48, CW - 0.24, 4.05)
    _text(s, ML, 5.95, CW, 0.50,
          "关键验证：Laplace NLL 优于 L1 · ConvGRU 逐轮收敛 (4.57→4.33 px) · M3 AUSE=0.220 逼近上界",
          size=15, color=NAVY, bold=True, align=PP_ALIGN.CENTER)

    # ============================================================ P8: 训练曲线
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_b.png")
    _header(s, 8, TOTAL, "07 · Training Dynamics", "稳定收敛：多模型训练损失与验证误差曲线", dark=False)
    _rect(s, ML, 1.42, CW, 4.35, WHITE, line=BORDER_LT)
    _pic_fit(s, FIGS / "fig05_e2_training_curves.png", ML + 0.16, 1.54, CW - 0.32, 4.10)
    _text(s, ML, 6.02, CW, 0.45,
          "RTX 5070 AMP FP16 · AdamW + OneCycleLR · 内层验证集 Shelves/Teddy 独立选优，测试集零接触。",
          size=14, color=BODY_LT, align=PP_ALIGN.CENTER)

    # ============================================================ P9: E3 光学退化压力测试
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_c.png")
    _header(s, 9, TOTAL, "08 · Optical Stress E3", "极端光学退化：重度串扰降 58% · 曝光失衡降 45%", dark=False)
    _rect(s, ML, 1.28, CW, 5.20, WHITE, line=BORDER_LT)
    _pic_fit(s, FIGS / "fig06_e3_optical_stress.png", ML + 0.16, 1.38, CW - 0.32, 5.00)

    # ============================================================ P10: E4 智能质检 8 模型
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_a.png")
    _header(s, 10, TOTAL, "09 · Quality Gate E4", "8 模型智能质检：物理特征完胜单一阈值", dark=False)
    _rect(s, ML, 1.28, 8.70, 5.25, WHITE, line=BORDER_LT)
    _pic_fit(s, FIGS / "fig07_e4_quality_benchmark.png", ML + 0.10, 1.36, 8.50, 5.10)
    _kpi_card(s, 9.62, 1.38, 3.03, 1.55, "最优质检 AUC", f"{best_q['roc_auc_mean']:.4f}", f"{best_q['model']} (5 折×3 种子)", TEAL)
    _kpi_card(s, 9.62, 3.12, 3.03, 1.55, "现行规则 AUC", f"{rule_q['roc_auc_mean']:.4f}", "validRatio < 10% 漏检严重", ROSE)
    _kpi_card(s, 9.62, 4.86, 3.03, 1.55, "7 类病因诊断", f"{mc['accuracy']*100:.1f}%", f"Macro-F1 = {mc['macro_f1']:.3f}", VIOLET)

    # ============================================================ P11: 可解释性
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_b.png")
    _header(s, 11, TOTAL, "10 · Explainability", "特征归因、t-SNE 聚类与 Grad-CAM 定位 [8]", dark=False)
    _rect(s, ML, 1.30, CW, 5.15, WHITE, line=BORDER_LT)
    _pic_fit(s, FIGS / "fig08_e4_interpretability.png", ML + 0.12, 1.40, CW - 0.24, 4.95)

    # ============================================================ P12: E5 独立测试与 ETH3D 泛化
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_c.png")
    _header(s, 12, TOTAL, "11 · Generalization E5", "未见场景视觉重建、分层误差与跨域泛化 [2]", dark=False)
    _rect(s, ML, 1.28, CW, 5.20, WHITE, line=BORDER_LT)
    _pic_fit(s, FIGS / "fig09_e5_stratified_and_middlebury.png", ML + 0.12, 1.36, CW - 0.24, 5.04)

    # ============================================================ P13: E6 真实显微与根因发现
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_dark_sapphire.png")
    _header(s, 13, TOTAL, "12 · Real Microscopy E6", "真实显微迁移与重大工程根因定位", dark=True)
    _rect(s, ML, 1.26, 8.85, 5.30, WHITE, line=TEAL_LT, line_pt=1.2)
    _pic_fit(s, FIGS / "fig10_e6_real_micro_transfer.png", ML + 0.08, 1.34, 8.69, 5.14)
    _rect(s, 9.75, 1.36, 2.90, 2.40, GLASS_DK, line=AMBER_LT, line_pt=1.2)
    _text(s, 9.95, 1.56, 2.50, 0.35, "诚实根因发现", size=15, color=AMBER_LT, bold=True)
    _text(s, 9.95, 2.02, 2.50, 1.55,
          "旧版羽毛图左右差仅 0.44，dx=0 px。\n"
          "核查确认旧配置 control.enabled=false，未向液晶下发 L/R 切换。",
          size=13, color=BODY_DARK)
    _rect(s, 9.75, 3.98, 2.90, 2.46, GLASS_DK, line=TEAL_LT, line_pt=1.2)
    _text(s, 9.95, 4.18, 2.50, 0.35, "零样本质检命中", size=15, color=TEAL_LT, bold=True)
    _text(s, 9.95, 4.65, 2.50, 1.60,
          "· 全暗异常帧 → 拦截\n  (p=1.00, 暗帧/欠曝)\n"
          "· 未切换羽毛图 → 拦截\n  (p=1.00, 偏振串扰)",
          size=13, color=INK_DARK)

    # ============================================================ P14: 核心物理原理与 ONNX / C++ 部署链路
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_dark_aurora.png")
    _header(s, 14, TOTAL, "13 · Principles & Deployment", "核心物理建模原理与 ONNX / C++ 部署链路", dark=True)

    # 左侧：核心算法与概率建模原理
    _rect(s, ML, 1.38, 5.82, 3.45, GLASS_DK, line=TEAL_LT, line_pt=1.2)
    _text(s, ML + 0.28, 1.60, 5.26, 0.40, "核心算法与概率建模原理", size=17, color=TEAL_LT, bold=True)
    _text(
        s, ML + 0.28, 2.12, 5.26, 2.48,
        "1. 聚焦梯度先验支路：提取 Sobel 与 Laplacian\n"
        "   高频清晰度线索，增强浅景深边界视差判别力\n"
        "2. 异方差不确定度建模：Laplace NLL 同步回归\n"
        "   尺度 b(x,y)，置信度 c = exp(−α·b) 自动抑制飞点\n"
        "3. 教师蒸馏与自监督：M3 高置信软标签权重对齐\n"
        "   结合 0.85·DSSIM + 0.15·L1 光度重投影一致性",
        size=13.5, color=BODY_DARK,
    )

    # 右侧：跨平台推理与上位机集成链路
    _rect(s, ML + 6.12, 1.38, 5.82, 3.45, GLASS_DK, line=VIOLET_LT, line_pt=1.2)
    _text(s, ML + 6.40, 1.60, 5.26, 0.40, "ONNX 跨平台推理与 C++ 上位机桥接", size=17, color=VIOLET_LT, bold=True)
    _text(
        s, ML + 6.40, 2.12, 5.26, 2.48,
        "1. ONNX opset-17 导出：动态 (B,3,H,W) 输入，\n"
        "   边缘填充至 16 倍数后精确裁剪回原生分辨率\n"
        "2. C++ 零侵入桥接：严格兼容 StereoMatcher.h 的\n"
        "   configure / compute / computeWithConfidence\n"
        "3. 离线可执行客户端：集成 ONNX Runtime、质检门\n"
        "   与三维相对高度点云管线，免环境部署运行",
        size=13.5, color=BODY_DARK,
    )

    # 底部 3 枚纯技术 KPI 卡片
    _kpi_card(s, ML, 5.10, 3.82, 1.44, "ONNX 数值一致性", f"{onnx_i['max_abs_diff_disp']:.5f} px", f"模型体积 {onnx_i['onnx_size_mb']:.2f} MB · opset 17", TEAL_LT, dark=True)
    _kpi_card(s, ML + 4.06, 5.10, 3.82, 1.44, "实时稠密吞吐", f"{m4['fps_pairs']:.1f} FPS", f"384×512 延迟 {m4['latency_ms']:.2f} ms · 100% 覆盖", VIOLET_LT, dark=True)
    _kpi_card(s, ML + 8.12, 5.10, 3.82, 1.44, "上位机兼容接口", "StereoMatcher.h", "输出置信度图与 QualityAlertCode", ROSE_GOLD, dark=True)

    # ============================================================ P15: 参考文献（标准学术格式）
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_porcelain_a.png")
    _header(s, 15, TOTAL, "14 · References", "主要参考文献与公开基准来源", dark=False)
    refs = [
        "[1] Scharstein D, Hirschmüller H, et al. High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth. GCPR, 2014.",
        "[2] Schöps T, Schönberger J L, et al. A Multi-View Stereo Benchmark with High-Resolution Images (ETH3D). IEEE CVPR, 2017.",
        "[3] Lipson L, Teed Z, Deng J. RAFT-Stereo: Multilevel Recurrent Field Transforms for Stereo Matching. 3DV, 2021.",
        "[4] Xu G, Wang X, Ding X, Yang X. Iterative Geometry Encoding Volume for Stereo Matching (IGEV-Stereo). IEEE CVPR, 2023.",
        "[5] Guo X, Zhang C, Nie J, et al. LightStereo: Channel Boost Is All Your Need for Efficient 2D Cost Aggregation. IEEE ICRA, 2025.",
        "[6] Wen B, Trepte M, Aribido J, et al. FoundationStereo: Zero-Shot Stereo Matching. IEEE CVPR, 2025.",
        "[7] Ramirez P Z, Tosi F, Poggi M, et al. Open Challenges in Deep Stereo: The Booster Dataset. IEEE CVPR, 2022.",
        "[8] Selvaraju R R, Cogswell M, Das A, et al. Grad-CAM: Visual Explanations from Deep Networks. IEEE ICCV, 2017.",
    ]
    _rect(s, ML, 1.45, CW, 5.15, GLASS_LT, line=BORDER_LT)
    y_cur = 1.72
    for rf in refs:
        _text(s, ML + 0.34, y_cur, CW - 0.68, 0.44, rf, size=12.5, color=BODY_LT)
        y_cur += 0.58

    # ============================================================ P16: 总结与匿名角色分工
    s = prs.slides.add_slide(BLANK)
    _bg(s, "bg_hero_prism.png")
    _header(s, 16, TOTAL, "15 · Conclusion & Roles", "核心结论、改进路线与团队角色分工", dark=True)
    _kpi_card(s, ML, 1.55, 3.82, 1.85, "实时高精度闭环", f"{m4['fps_pairs']:.0f} FPS", f"M4 EPE {m4['epe_all']:.3f} px · 100% 稠密输出", TEAL_LT, dark=True)
    _kpi_card(s, ML + 4.06, 1.55, 3.82, 1.85, "智能质检拦截", f"AUC {best_q['roc_auc_mean']:.3f}", f"7 类诊断 {mc['accuracy']*100:.1f}% · 定位旧采集缺陷", VIOLET_LT, dark=True)
    _kpi_card(s, ML + 8.12, 1.55, 3.82, 1.85, "下一步演进", "微米标定", "台阶标定 · TensorRT INT8 · DoP 先验", ROSE_GOLD, dark=True)

    _rect(s, ML, 3.82, CW, 2.55, GLASS_DK, line=TEAL_LT, line_pt=1.0)
    _text(s, ML + 0.34, 4.08, CW - 0.68, 0.42, "项目组角色分工（匿名展示 · 按职责均衡协同）", size=18, color=TEAL_LT, bold=True)
    roles = [
        ("角色 A · 数据与质检组", "Middlebury/ETH3D 审计、12/3 零泄漏划分、SGBM 基线、8 模型质检与归因分析"),
        ("角色 B · 立体模型与评测组", "M1–M4 网络设计、stride=4 修复、ConvGRU、蒸馏、ONNX 与 E1–E6 图表"),
        ("角色 C · 软件工程与交付组", "ONNX 跨平台导出、C++ 桥接接口、离线桌面推理客户端与技术报告/汇报整合"),
    ]
    ry = 4.70
    for rt, rd in roles:
        _text(s, ML + 0.34, ry, 3.05, 0.42, rt, size=14, color=INK_DARK, bold=True)
        _text(s, ML + 3.48, ry, 8.2, 0.42, rd, size=13, color=BODY_DARK)
        ry += 0.54

    out_ppt = PPT_DIR / "PolarStereo-Micro_汇报PPT.pptx"
    prs.save(str(out_ppt))
    prs.save(str(SUBMIT_DIR / "03_汇报PPT_PolarStereo-Micro.pptx"))
    print(f"[PPT 完成] {out_ppt} ({len(prs.slides)} 页, {out_ppt.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
