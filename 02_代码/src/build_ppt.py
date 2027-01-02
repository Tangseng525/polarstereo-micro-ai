# -*- coding: utf-8 -*-
"""PolarStereo-Micro —— 20 页大字号加粗高视觉冲击力汇报 PPT 生成脚本。

严格守恒规范：
- 共 20 页（严格 ≤20 页），完全对齐用户草稿逐页叙事逻辑与答辩口径；
- 全局大幅扩大并加粗字号：正文 ≥15.5–17.5pt Bold，小标题 19–22pt Bold，主标题 33pt Bold，代码 12.6–13.8pt Bold；
- 明暗节奏：4 张深蓝宝石光学暗场锚点页（01, 09, 17, 20）+ 16 张建筑珠光冷瓷浅场页；
- 每页使用独立背景图（bg_slide_01.jpg .. bg_slide_20.jpg），绝不重复；
- 统一右下角页码：x=SW-1.68, y=SH-0.48, w=1.12, h=0.36, Consolas 15pt Bold 右对齐；
- 所有指标动态读取 outputs/metrics/*.json；正文引用 [1]–[4] 与第 20 页一一对应；
- 全篇零个人信息，角色分工仅列职责不署人名；可编辑文本仅使用 Windows 通用字体。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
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

# 仅使用 Windows 通用字体，确保换机渲染零错位
FONT_ZH = "Microsoft YaHei"
FONT_NUM = "Bahnschrift"
FONT_MONO = "Consolas"

# 色彩体系
NAVY = RGBColor(0x0B, 0x1F, 0x3A)
INK_DARK = RGBColor(0xF8, 0xFA, 0xFF)
BODY_DARK = RGBColor(0xE2, 0xEC, 0xF8)
MUTED_DARK = RGBColor(0xA3, 0xB3, 0xC6)
BODY_LT = RGBColor(0x16, 0x22, 0x35)
MUTED_LT = RGBColor(0x3B, 0x49, 0x5C)

TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_DK = RGBColor(0x0F, 0x76, 0x6E)
TEAL_LT = RGBColor(0x5E, 0xEA, 0xD4)
SKY = RGBColor(0x02, 0x84, 0xC7)
SKY_LT = RGBColor(0x38, 0xBD, 0xF8)
VIOLET = RGBColor(0x6D, 0x28, 0xD9)
VIOLET_LT = RGBColor(0xC4, 0xB5, 0xFD)
CRIMSON = RGBColor(0xBE, 0x12, 0x3C)
ROSE_LT = RGBColor(0xFB, 0x71, 0x85)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_LT = RGBColor(0xFB, 0xBF, 0x24)
EMERALD = RGBColor(0x05, 0x96, 0x69)
EMERALD_LT = RGBColor(0x34, 0xD3, 0x99)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

CODE_BG = RGBColor(0x0B, 0x14, 0x26)
CODE_BAR = RGBColor(0x13, 0x20, 0x38)
CODE_LINE_HL = RGBColor(0x16, 0x32, 0x4A)
DARK_GLASS = RGBColor(0x0E, 0x1B, 0x34)
DARK_GLASS_ALT = RGBColor(0x12, 0x22, 0x3E)

SOFT_TEAL = RGBColor(0xEC, 0xFD, 0xF5)
SOFT_VIOLET = RGBColor(0xF5, 0xF3, 0xFF)
SOFT_ROSE = RGBColor(0xFF, 0xEE, 0xF2)
BORDER_LT = RGBColor(0xCB, 0xD5, 0xE1)

# 语法高亮颜色
SYN_KW = RGBColor(0xC4, 0xB5, 0xFD)
SYN_CMT = RGBColor(0x6E, 0xE7, 0xB7)
SYN_NUM = RGBColor(0xF9, 0xA8, 0xD4)
SYN_STR = RGBColor(0xFD, 0xE6, 0x8A)
SYN_FN = RGBColor(0x7D, 0xD3, 0xFC)
SYN_PLAIN = RGBColor(0xE8, 0xEE, 0xF5)

SW, SH = 13.333, 7.5
ML = 0.50
CW = SW - 2 * ML
TOTAL_PAGES = 20

prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)
BLANK = prs.slide_layouts[6]


# ==================== ECMA-376 规范 OOXML 辅助函数 ====================

_SPPR_AFTER_FILL = (
    qn("a:ln"), qn("a:effectLst"), qn("a:effectDag"),
    qn("a:scene3d"), qn("a:sp3d"), qn("a:extLst"),
)
_SPPR_AFTER_EFFECT = (qn("a:scene3d"), qn("a:sp3d"), qn("a:extLst"))
_FILL_TAGS = (
    qn("a:noFill"), qn("a:solidFill"), qn("a:gradFill"),
    qn("a:blipFill"), qn("a:pattFill"), qn("a:grpFill"),
)


def _insert_before_tags(spPr, elem, after_tags: tuple) -> None:
    for idx, child in enumerate(list(spPr)):
        if child.tag in after_tags:
            spPr.insert(idx, elem)
            return
    spPr.append(elem)


def _fill_gradient(shape, hex1: str, hex2: str, angle_deg: float = 0.0) -> None:
    spPr = shape._element.spPr
    for tag in _FILL_TAGS:
        old = spPr.find(tag)
        if old is not None:
            spPr.remove(old)
    ang = int(round(angle_deg * 60000))
    grad = parse_xml(
        f'<a:gradFill {nsdecls("a")} flip="none" rotWithShape="1">'
        f'  <a:gsLst>'
        f'    <a:gs pos="0"><a:srgbClr val="{hex1}"/></a:gs>'
        f'    <a:gs pos="100000"><a:srgbClr val="{hex2}"/></a:gs>'
        f'  </a:gsLst>'
        f'  <a:lin ang="{ang}" scaled="1"/>'
        f'</a:gradFill>'
    )
    _insert_before_tags(spPr, grad, _SPPR_AFTER_FILL)


def _set_fill_alpha(shape, alpha_pct: int) -> None:
    spPr = shape._element.spPr
    sf = spPr.find(qn("a:solidFill"))
    if sf is None:
        return
    clr = sf.find(qn("a:srgbClr"))
    if clr is None:
        return
    old_a = clr.find(qn("a:alpha"))
    if old_a is not None:
        clr.remove(old_a)
    clr.append(parse_xml(f'<a:alpha {nsdecls("a")} val="{int(alpha_pct * 1000)}"/>'))


def _add_soft_shadow(shape, blur_pt: float = 10.0, dist_pt: float = 3.2,
                     alpha_pct: int = 15, color_hex: str = "0B1F3A", dir_deg: float = 90.0) -> None:
    spPr = shape._element.spPr
    old = spPr.find(qn("a:effectLst"))
    if old is not None:
        spPr.remove(old)
    blur = int(round(blur_pt * 12700))
    dist = int(round(dist_pt * 12700))
    direction = int(round(dir_deg * 60000))
    alpha = int(round(alpha_pct * 1000))
    eff = parse_xml(
        f'<a:effectLst {nsdecls("a")}>'
        f'  <a:outerShdw blurRad="{blur}" dist="{dist}" dir="{direction}" algn="t" rotWithShape="0">'
        f'    <a:srgbClr val="{color_hex}"><a:alpha val="{alpha}"/></a:srgbClr>'
        f'  </a:outerShdw>'
        f'</a:effectLst>'
    )
    _insert_before_tags(spPr, eff, _SPPR_AFTER_EFFECT)


# ==================== 基础组件库 ====================

def _bg(slide, filename: str) -> None:
    p = ASSET / filename
    if p.exists():
        slide.shapes.add_picture(str(p), Inches(0), Inches(0), Inches(SW), Inches(SH))


def _rect(slide, x, y, w, h, fill: RGBColor, line: RGBColor | None = None,
          line_pt: float = 1.2, rounded: bool = True, adj: float = 0.06,
          fill_alpha: int | None = None, shadow: bool = False,
          shadow_alpha: int = 14, shadow_color: str = "0B1F3A"):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(st, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        sh.adjustments[0] = adj
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if fill_alpha is not None:
        _set_fill_alpha(sh, fill_alpha)
    if line is not None:
        sh.line.color.rgb = line
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    if shadow:
        _add_soft_shadow(sh, blur_pt=10.0, dist_pt=3.2, alpha_pct=shadow_alpha, color_hex=shadow_color)
    return sh


def _card(slide, x, y, w, h, fill: RGBColor = WHITE, border: RGBColor | None = BORDER_LT,
          line_pt: float = 1.1, adj: float = 0.055, shadow: bool = True,
          accent_top: RGBColor | None = None, accent_left: RGBColor | None = None,
          dark: bool = False, fill_alpha: int | None = None):
    c = _rect(
        slide, x, y, w, h, fill, border, line_pt=line_pt, rounded=True, adj=adj,
        fill_alpha=fill_alpha if fill_alpha is not None else (84 if dark else None),
        shadow=shadow, shadow_alpha=(32 if dark else 14),
        shadow_color=("000000" if dark else "0F2942"),
    )
    if accent_top is not None:
        _rect(slide, x + 0.14, y, w - 0.28, 0.08, accent_top, rounded=False)
    if accent_left is not None:
        _rect(slide, x, y + 0.14, 0.095, h - 0.28, accent_left, rounded=False)
    return c


def _pill(slide, x, y, w, h, text: str, bg: RGBColor, fg: RGBColor = WHITE,
          size: float = 13.5, bold: bool = True, font: str = FONT_ZH,
          border: RGBColor | None = None, grad: tuple[str, str] | None = None,
          fill_alpha: int | None = None, adj: float = 0.48, align=PP_ALIGN.CENTER):
    sh = _rect(slide, x, y, w, h, bg, border, line_pt=1.2, rounded=True, adj=adj, fill_alpha=fill_alpha)
    if grad is not None:
        _fill_gradient(sh, grad[0], grad[1], angle_deg=0.0)
    tf = sh.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Pt(6)
    tf.margin_top = tf.margin_bottom = Pt(1)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = fg
    return sh


def _text(slide, x, y, w, h, text: str, size: float = 18, color: RGBColor = NAVY,
          bold: bool = True, font: str = FONT_ZH, align=PP_ALIGN.LEFT,
          valign=MSO_ANCHOR.TOP, line_spacing: float = 1.20, space_after: float = 3):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(1)
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = line
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def _rich_text(slide, x, y, w, h, segments: list[tuple[str, float, RGBColor, bool, str]],
               align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, line_spacing: float = 1.20):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(1)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    for txt, sz, col, bld, fnt in segments:
        r = p.add_run()
        r.text = txt
        r.font.name = fnt
        r.font.size = Pt(sz)
        r.font.bold = bld
        r.font.color.rgb = col
    return tb


def _arrow_right(slide, x, y, w, h, fill: RGBColor) -> None:
    sh = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False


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


def _page_number(slide, page_num: int, dark: bool = False) -> None:
    # 全部 20 页严格统一位置、字体（Consolas）、字号（15pt Bold）与右对齐
    _text(
        slide, SW - 1.68, SH - 0.48, 1.12, 0.36,
        f"{page_num:02d} / {TOTAL_PAGES:02d}",
        size=15, color=(MUTED_DARK if dark else MUTED_LT),
        bold=True, font=FONT_MONO, align=PP_ALIGN.RIGHT,
        valign=MSO_ANCHOR.MIDDLE, space_after=0,
    )


def _header(slide, kicker: str, title: str, page_num: int, dark: bool = False, chapter_idx: int = 0) -> None:
    _bg(slide, f"bg_slide_{page_num:02d}.jpg")

    # 左侧放大渐变章节胶囊
    cjk_len = sum(1.0 if '\u4e00' <= ch <= '\u9fff' else 0.58 for ch in kicker)
    kw = max(2.2, min(4.2, cjk_len * 0.21 + 0.54))
    if dark:
        _pill(slide, ML, 0.20, kw, 0.38, kicker, TEAL, WHITE, size=14.0, bold=True,
              grad=("0D9488", "7C3AED"))
    else:
        _pill(slide, ML, 0.20, kw, 0.38, kicker, NAVY, WHITE, size=14.0, bold=True,
              grad=("0F2942", "0D9488"))

    # 右上 5 段式章节进度指示条（严格对齐评分标准顺序）
    chapters = ["目标需求", "数据准备", "模型设计", "实验对比", "总结建议"]
    px_end = SW - ML
    seg_w, seg_gap = 0.84, 0.07
    total_pw = len(chapters) * seg_w + (len(chapters) - 1) * seg_gap
    px0 = px_end - total_pw
    for ci, cname in enumerate(chapters):
        sx = px0 + ci * (seg_w + seg_gap)
        active = (ci == chapter_idx)
        passed = (ci < chapter_idx)
        bar_col = (SKY_LT if dark else TEAL) if active else (
            (RGBColor(0x33, 0x55, 0x77) if dark else RGBColor(0x99, 0xD5, 0xCF)) if passed else
            (RGBColor(0x1E, 0x2F, 0x4A) if dark else RGBColor(0xCF, 0xD8, 0xE3))
        )
        _rect(slide, sx, 0.25, seg_w, 0.08, bar_col, rounded=True, adj=0.45)
        lbl_col = (INK_DARK if dark else NAVY) if active else (MUTED_DARK if dark else RGBColor(0x47, 0x55, 0x69))
        _text(slide, sx - 0.04, 0.35, seg_w + 0.08, 0.24, cname, size=11.0, color=lbl_col,
              bold=True, align=PP_ALIGN.CENTER, space_after=0)

    # 大号粗体主标题
    _text(slide, ML, 0.62, CW, 0.62, title, size=33,
          color=(INK_DARK if dark else NAVY), bold=True, space_after=0)

    # 双色渐变强调分隔线
    line_hl = _rect(slide, ML, 1.29, 2.35, 0.06, TEAL, rounded=False)
    _fill_gradient(line_hl, "14B8A6" if dark else "0D9488", "8B5CF6" if dark else "6D28D9", angle_deg=0.0)
    _rect(slide, ML + 2.35, 1.31, CW - 2.35, 0.02,
          RGBColor(0x33, 0x4B, 0x6E) if dark else BORDER_LT, rounded=False)

    _page_number(slide, page_num, dark=dark)


def _exec_table(slide, x, y, w, h, rows: list[list[str]], col_widths: list[float],
                font_sz: float = 16.5, hdr_bg: RGBColor = NAVY,
                highlight_row: int | None = None, highlight_bg: RGBColor = SOFT_TEAL,
                highlight_fg: RGBColor = TEAL_DK):
    _rect(slide, x - 0.03, y - 0.03, w + 0.06, h + 0.06, WHITE, BORDER_LT, line_pt=0.9,
          rounded=True, adj=0.03, shadow=True, shadow_alpha=13)
    tbl = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    for ri, row in enumerate(rows):
        is_hl = (highlight_row is not None and ri == highlight_row)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = hdr_bg
            elif is_hl:
                cell.fill.fore_color.rgb = highlight_bg
            elif ri % 2 == 1:
                cell.fill.fore_color.rgb = WHITE
            else:
                cell.fill.fore_color.rgb = RGBColor(0xF1, 0xF5, 0xF9)
            tf = cell.text_frame
            tf.word_wrap = True
            tf.margin_left = tf.margin_right = Pt(7)
            tf.margin_top = tf.margin_bottom = Pt(3)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_ZH if (ri == 0 or ci == 0 or any('\u4e00' <= ch <= '\u9fff' for ch in val)) else FONT_NUM
            r.font.size = Pt(font_sz if ri > 0 else font_sz + 0.5)
            r.font.bold = True
            r.font.color.rgb = WHITE if ri == 0 else (highlight_fg if is_hl else BODY_LT)


# VS Code 风格 IDE 代码卡片（放大加粗 Consolas Bold）
_TOKEN_RE = re.compile(
    r'(#.*$|"[^"]*"|\'[^\']*\'|\b(?:class|def|return|if|else|elif|not|or|and|True|False|None|dataclass)\b|\b\d+(?:\.\d+)?\b|\b[a-zA-Z_]\w*(?=\())'
)
_KW_SET = {"class", "def", "return", "if", "else", "elif", "not", "or", "and", "True", "False", "None", "dataclass"}


def _ide_code_card(slide, x: float, y: float, w: float, h: float,
                   filename: str, badge: str, code: str,
                   highlight_lines: set[int] | None = None,
                   accent_col: RGBColor = TEAL, font_sz: float = 13.0) -> None:
    lines = code.split("\n")
    highlight_lines = highlight_lines or set()

    _rect(slide, x, y, w, h, CODE_BG, RGBColor(0x33, 0x41, 0x55), line_pt=1.3,
          rounded=True, adj=0.030, shadow=True, shadow_alpha=24, shadow_color="060E20")
    _rect(slide, x, y, w, 0.48, CODE_BAR, None, rounded=True, adj=0.14)
    _rect(slide, x, y + 0.25, w, 0.23, CODE_BAR, None, rounded=False)
    for di, dcol in enumerate([RGBColor(0xFF, 0x5F, 0x56), RGBColor(0xFF, 0xBD, 0x2E), RGBColor(0x27, 0xC9, 0x3F)]):
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.18 + di * 0.22), Inches(y + 0.17), Inches(0.13), Inches(0.13))
        dot.fill.solid()
        dot.fill.fore_color.rgb = dcol
        dot.line.fill.background()
    tab_w = min(3.75, max(2.4, len(filename) * 0.105 + 0.50))
    _rect(slide, x + 0.94, y + 0.06, tab_w, 0.42, CODE_BG, None, rounded=True, adj=0.14)
    _rect(slide, x + 0.94, y + 0.30, tab_w, 0.18, CODE_BG, None, rounded=False)
    _rect(slide, x + 0.94, y + 0.06, tab_w, 0.045, accent_col, rounded=False)
    _text(slide, x + 1.04, y + 0.11, tab_w - 0.14, 0.32, filename, size=12.2,
          color=INK_DARK, bold=True, font=FONT_MONO, valign=MSO_ANCHOR.MIDDLE, space_after=0)
    bw = min(2.05, len(badge) * 0.19 + 0.42)
    _pill(slide, x + w - bw - 0.14, y + 0.09, bw, 0.30, badge,
          RGBColor(0x1E, 0x3A, 0x5F), TEAL_LT, size=12.0, bold=True)

    top_y = y + 0.58
    avail_h = h - 0.70
    row_h = min(0.325, avail_h / max(len(lines), 1))

    for li in range(1, len(lines) + 1):
        if li in highlight_lines:
            ly = top_y + (li - 1) * row_h - 0.015
            _rect(slide, x + 0.06, ly, w - 0.12, row_h, CODE_LINE_HL, None, rounded=False)
            _rect(slide, x + 0.06, ly, 0.06, row_h, accent_col, None, rounded=False)

    _rect(slide, x + 0.54, y + 0.52, 0.014, h - 0.60, RGBColor(0x1E, 0x29, 0x3B), rounded=False)

    tb_ln = slide.shapes.add_textbox(Inches(x + 0.08), Inches(top_y), Inches(0.40), Inches(avail_h))
    tf_ln = tb_ln.text_frame
    tf_ln.word_wrap = False
    tf_ln.margin_left = tf_ln.margin_right = tf_ln.margin_top = tf_ln.margin_bottom = Pt(0)
    tb = slide.shapes.add_textbox(Inches(x + 0.64), Inches(top_y), Inches(w - 0.76), Inches(avail_h))
    tf = tb.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(0)

    exact_pt = Pt(row_h * 72.0)
    for li, line in enumerate(lines, 1):
        pl = tf_ln.paragraphs[0] if li == 1 else tf_ln.add_paragraph()
        pl.alignment = PP_ALIGN.RIGHT
        pl.line_spacing = exact_pt
        pl.space_after = Pt(0)
        rl = pl.add_run()
        rl.text = f"{li:02d}"
        rl.font.name = FONT_MONO
        rl.font.size = Pt(max(10.0, font_sz - 1.8))
        rl.font.bold = True
        rl.font.color.rgb = TEAL_LT if li in highlight_lines else RGBColor(0x64, 0x74, 0x8B)

        p = tf.paragraphs[0] if li == 1 else tf.add_paragraph()
        p.line_spacing = exact_pt
        p.space_after = Pt(0)
        if not line:
            r = p.add_run()
            r.text = " "
            r.font.name = FONT_MONO
            r.font.size = Pt(font_sz)
            r.font.bold = True
            continue
        pos = 0
        for m in _TOKEN_RE.finditer(line):
            if m.start() > pos:
                r = p.add_run()
                r.text = line[pos : m.start()]
                r.font.name = FONT_MONO
                r.font.size = Pt(font_sz)
                r.font.bold = True
                r.font.color.rgb = SYN_PLAIN
            tok = m.group(0)
            r = p.add_run()
            r.text = tok
            r.font.name = FONT_MONO
            r.font.size = Pt(font_sz)
            r.font.bold = True
            if tok.startswith("#"):
                r.font.color.rgb = SYN_CMT
            elif tok.startswith(('"', "'")):
                r.font.color.rgb = SYN_STR
            elif tok in _KW_SET:
                r.font.color.rgb = SYN_KW
            elif tok[0].isdigit():
                r.font.color.rgb = SYN_NUM
            else:
                r.font.color.rgb = SYN_FN
            pos = m.end()
        if pos < len(line):
            r = p.add_run()
            r.text = line[pos:]
            r.font.name = FONT_MONO
            r.font.size = Pt(font_sz)
            r.font.bold = True
            r.font.color.rgb = SYN_PLAIN


# ==================== 主流程：生成 20 页评分标准顺序 PPT（CNN 先于 SGBM） ====================

def main() -> None:
    sg = json.loads((MET / "sgbm_benchmark.json").read_text(encoding="utf-8"))
    cn = json.loads((MET / "cnn_quality_cv.json").read_text(encoding="utf-8"))
    jt = json.loads((MET / "joint_pipeline_eval.json").read_text(encoding="utf-8"))

    s0, s7, sf = sg["summary_table"][0], sg["summary_table"][1], sg["summary_table"][2]
    c6, c3, cr = cn["summary_table"][0], cn["summary_table"][1], cn["summary_table"][2]
    ts = jt["test_summary"]
    rc = jt["real_micro_cases"]
    r0, r1, r2 = rc[0], rc[1], rc[2]
    pd_rec = cn["per_degradation_recall"]
    epe_drop_pct = (s0["all15_epe"] - sf["all15_epe"]) / s0["all15_epe"] * 100.0
    fn_cases = [c for c in jt["middlebury_test_cases"] if c["accepted"] and c["condition"] != "normal"]
    fn_note = f"p={fn_cases[0]['cnn_probability']:.3f}" if fn_cases else "无漏检"

    # ==================== 01 封面（深蓝宝石暗场 · CNN 先于 SGBM） ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_slide_01.jpg")
    _pill(sl, ML, 1.24, 5.15, 0.44, "LCPG 3D MICROSCOPY · AI COURSE PROJECT",
          TEAL, WHITE, size=13.5, bold=True, font=FONT_MONO, grad=("0D9488", "6D28D9"))
    _text(sl, ML, 1.90, 7.26, 1.84, "给液晶 3D 显微系统\n配一个“图像安检员”",
          size=44, color=INK_DARK, bold=True, line_spacing=1.18, space_after=0)
    bar1 = _rect(sl, ML, 3.86, 2.30, 0.08, TEAL_LT, rounded=True, adj=0.45)
    _fill_gradient(bar1, "2DD4BF", "A78BFA", angle_deg=0.0)
    _text(sl, ML, 4.16, 7.24, 0.50, "最小 CNN 质检 + SGBM 视差的联合门控方案",
          size=21.0, color=BODY_DARK, bold=True, space_after=0)
    _text(sl, ML, 4.74, 7.10, 0.44, "按评分标准五部分展开 · 先 CNN 质检拦截，再 SGBM 视差计算",
          size=17.0, color=MUTED_DARK, bold=True, space_after=0)

    _pill(sl, ML, 5.44, 3.65, 0.46, f"MinimalQualityCNN · {cn['params_6ch']:,} 参数",
          DARK_GLASS, TEAL_LT, size=13.2, bold=True, border=TEAL_LT, fill_alpha=76)
    _pill(sl, ML + 3.80, 5.44, 2.75, 0.46, "StereoSGBM HH4 + LRC",
          DARK_GLASS, SKY_LT, size=13.2, bold=True, border=SKY_LT, fill_alpha=76)
    _pill(sl, ML, 6.02, 2.45, 0.46, "三态联合质量门控",
          DARK_GLASS, VIOLET_LT, size=13.2, bold=True, border=VIOLET_LT, fill_alpha=76)

    _card(sl, 7.82, 1.24, 5.01, 4.98, fill=DARK_GLASS, border=RGBColor(0x38, 0xBD, 0xF8),
          line_pt=1.2, adj=0.05, dark=True, fill_alpha=42)
    _pic_fit(sl, ASSET / "vis_s01_hero_3d.png", 7.88, 1.32, 4.89, 4.24)
    _text(sl, 7.96, 5.66, 4.73, 0.40, "Adirondack 真实 3D 视差地形渲染",
          size=14.2, color=TEAL_LT, bold=True, font=FONT_ZH, align=PP_ALIGN.CENTER, space_after=0)
    _page_number(sl, 1, dark=True)

    # ==================== 02 项目目标与需求分析（10 分） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "01 / 项目目标与需求分析", "项目背景、核心任务与可衡量目标", 2, dark=False, chapter_idx=0)

    b2 = _rect(sl, ML, 1.44, CW, 0.90, NAVY, rounded=True, adj=0.14, shadow=True, shadow_alpha=18)
    _fill_gradient(b2, "0F2942", "0D9488", angle_deg=0.0)
    _rich_text(sl, ML + 0.24, 1.48, CW - 0.48, 0.82, [
        ("核心目标：", 19.5, TEAL_LT, True, FONT_ZH),
        ("面向 LCPG 单光路 3D 显微系统，在视差重建前拦截退化图像、阻断错误深度输出。", 18.8, WHITE, True, FONT_ZH),
    ], align=PP_ALIGN.CENTER)

    req_cards = [
        ("01", "任务类型", "二分类质检\n+ 立体匹配", "CNN 判图像对可用性；SGBM 估像素视差与掩膜。", VIOLET),
        ("02", "输入输出", "左右双图 →\n门控 + 视差", "合格输出视差与近似深度；异常阻断并提示重采。", TEAL),
        ("03", "可衡量指标", "AUC · 召回\nEPE · 耗时", "CNN 看 AUC / 召回率；\nSGBM 看 EPE / 耗时。", SKY),
        ("04", "基本约束", "轻量离线\n诚实边界", "CPU 离线免 PyTorch；缺标定不编造微米绝对深度。", CRIMSON),
    ]
    cw4, gap4 = 2.90, 0.244
    for i, (num, tag, ttl, body, col) in enumerate(req_cards):
        cx = ML + i * (cw4 + gap4)
        _card(sl, cx, 2.52, cw4, 2.42, accent_top=col)
        _pill(sl, cx + 0.18, 2.74, 1.32, 0.36, tag, col, WHITE, size=13.0)
        _text(sl, cx + cw4 - 0.90, 2.66, 0.72, 0.50, num, size=30, color=RGBColor(0xE2, 0xE8, 0xF0),
              bold=True, font=FONT_NUM, align=PP_ALIGN.RIGHT, space_after=0)
        _text(sl, cx + 0.18, 3.22, cw4 - 0.36, 0.76, ttl, size=19.2, color=NAVY, bold=True, line_spacing=1.18, space_after=0)
        _text(sl, cx + 0.18, 4.06, cw4 - 0.36, 0.78, body, size=14.6, color=BODY_LT, bold=True, line_spacing=1.24, space_after=0)

    _card(sl, ML, 5.12, CW, 1.72, fill=WHITE, border=TEAL, line_pt=1.4, accent_left=TEAL)
    _text(sl, ML + 0.24, 5.28, 4.18, 0.40, "形象类比：深度重建前“安检员”", size=18.5, color=TEAL_DK, bold=True)
    _text(sl, ML + 0.24, 5.74, 4.18, 0.96,
          "坏图不进入后续计算，避免把错误纹理算成“看似正常”的假深度图。",
          size=16.5, color=BODY_LT, bold=True, line_spacing=1.28)
    _pic_fit(sl, ASSET / "vis_s02_gate_strip.png", ML + 4.46, 5.20, 7.72, 1.56)

    # ==================== 03 成像原理与工程痛点 ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "02 / 成像原理与工程痛点", "显微镜为何拍出两张图，又为何需要安检？", 3, dark=False, chapter_idx=0)

    _card(sl, ML, 1.44, 6.80, 2.98, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s03_lcpg_optics.png", ML + 0.08, 1.50, 6.64, 2.86)

    steps3 = [
        ("1", "偏振分光", "光栅切换偏振态，\n±1 级衍射光\n交替入镜。", TEAL),
        ("2", "视差形成", "同一物点在 A、B\n两帧的横向像素差\n即为视差 d。", VIOLET),
        ("3", "几何换算", "视差经标定换算，\n还原表面相对\n高度轮廓。", NAVY),
    ]
    sw3, sg3 = 2.16, 0.16
    for i, (n, t, d, col) in enumerate(steps3):
        sx = ML + i * (sw3 + sg3)
        _card(sl, sx, 4.58, sw3, 2.24, accent_top=col)
        _pill(sl, sx + 0.14, 4.78, 0.44, 0.36, n, col, WHITE, size=14.0, font=FONT_NUM)
        _text(sl, sx + 0.64, 4.77, sw3 - 0.72, 0.38, t, size=17.8, color=NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE)
        _text(sl, sx + 0.16, 5.28, sw3 - 0.30, 1.38, d, size=15.8, color=BODY_LT, bold=True, line_spacing=1.28)

    rx, rw = ML + 7.04, CW - 7.04
    _card(sl, rx, 1.44, rw, 5.38, fill=CODE_BG, border=TEAL, line_pt=1.6, dark=True, fill_alpha=96)
    _pill(sl, rx + 0.24, 1.66, 2.02, 0.36, "!  关键工程风险", CRIMSON, WHITE, size=13.5)
    _text(sl, rx + 0.24, 2.14, rw - 0.48, 0.56, "SGBM 会“静默出错”", size=27, color=INK_DARK, bold=True)
    _text(sl, rx + 0.24, 2.76, rw - 0.48, 0.94,
          "欠曝、过曝、离焦、错帧和串扰会让算法在错误纹理上匹配。",
          size=17.5, color=BODY_DARK, bold=True, line_spacing=1.28)
    _text(sl, rx + 0.24, 3.74, rw - 0.48, 0.80,
          "它通常不报错，仍吐出颜色连续但数值失真的假视差图！",
          size=17.8, color=TEAL_LT, bold=True, line_spacing=1.26)
    _rect(sl, rx + 0.20, 4.66, rw - 0.40, 2.00, RGBColor(0x0C, 0x19, 0x30),
          RGBColor(0x33, 0x4B, 0x6E), line_pt=1.1, rounded=True, adj=0.05)
    _pic_fit(sl, ASSET / "vis_s03_silent_fail.png", rx + 0.24, 4.72, rw - 0.48, 1.88)

    # ==================== 04 物理输出与换算 ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "03 / 物理输出与换算", "视差为什么不能直接当作高度？", 4, dark=False, chapter_idx=0)

    pts4 = [
        ("px", "视差单位是像素", "仅描述同一物点在左右图中横向错开的像素数。", SKY),
        ("≠", "不同光路尺度不同", "同样 10 px 在不同焦距与基线下高度完全不同。", VIOLET),
        ("μm", "工程指标需物理单位", "槽深、台阶高度和粗糙度均需微米或纳米量纲。", AMBER),
        ("★", "标定参数是换算尺子", "视差是原料、高度是产品，需标定桥接二者。", TEAL),
    ]
    for i, (ico, ttl, desc, col) in enumerate(pts4):
        py = 1.46 + i * 1.38
        _card(sl, ML, py, 6.26, 1.22, accent_left=col)
        _pill(sl, ML + 0.22, py + 0.30, 0.64, 0.60, ico, col, WHITE, size=17.5, font=FONT_NUM, adj=0.28)
        _text(sl, ML + 1.00, py + 0.14, 5.06, 0.40, ttl, size=19.5, color=NAVY, bold=True)
        _text(sl, ML + 1.00, py + 0.56, 5.06, 0.52, desc, size=15.6, color=BODY_LT, bold=True, line_spacing=1.18)

    rx4, rw4 = ML + 6.52, CW - 6.52
    fc4 = _card(sl, rx4, 1.46, rw4, 2.38, fill=NAVY, border=TEAL_LT, line_pt=1.4, dark=True, fill_alpha=96)
    _fill_gradient(fc4, "0B1F3A", "134E4A", angle_deg=35.0)
    _text(sl, rx4 + 0.28, 1.66, rw4 - 0.56, 0.36, "理想针孔双目深度模型", size=17.0, color=TEAL_LT, bold=True)
    _text(sl, rx4 + 0.20, 2.14, rw4 - 0.40, 0.72, "z = f · b / (d + doffs)",
          size=28, color=WHITE, bold=True, font=FONT_MONO, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    param_pills = [("f 焦距", SKY_LT, 1.20), ("b 基线", VIOLET_LT, 1.20), ("d 视差", TEAL_LT, 1.20), ("doffs 偏移", AMBER_LT, 1.54)]
    ppx = rx4 + 0.22
    for txt, col, pw in param_pills:
        _pill(sl, ppx, 3.16, pw, 0.40, txt, RGBColor(0x0B, 0x19, 0x2F), col, size=13.0, border=col)
        ppx += pw + 0.08

    _card(sl, rx4, 4.04, rw4, 2.78, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s04_inverse_curve.png", rx4 + 0.08, 4.10, rw4 - 0.16, 2.66)

    # ==================== 05 几何推导与基本约束 ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "04 / 几何推导与基本约束", "双目三角推导与远心光路适用前提", 5, dark=False, chapter_idx=0)

    _card(sl, ML, 1.44, 5.96, 2.70, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s05_triangulation.png", ML + 0.08, 1.50, 5.80, 2.58)
    _card(sl, ML, 4.28, 5.96, 2.54, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s06_pinhole_vs_telecentric.png", ML + 0.08, 4.34, 5.80, 2.42)

    rx5, rw5 = ML + 6.20, CW - 6.20
    _card(sl, rx5, 1.44, rw5, 2.12, accent_top=TEAL)
    _text(sl, rx5 + 0.22, 1.60, rw5 - 0.44, 0.36, "三步推导：横向 X 消去，深度由视差决定", size=17.4, color=TEAL_DK, bold=True)
    deriv = [
        ("1 建系", "OL(0,0)、OR(b,0)，物点 P=(X,Z)", SKY),
        ("2 投影", "xL/f = X/Z ， xR/f = (X−b)/Z", VIOLET),
        ("3 相减", "d = f·b/Z  →  Z = f·b/d", NAVY),
    ]
    for i, (k, eq, col) in enumerate(deriv):
        yy = 2.04 + i * 0.48
        _pill(sl, rx5 + 0.22, yy + 0.04, 1.06, 0.34, k, col, WHITE, size=12.6)
        _text(sl, rx5 + 1.40, yy, rw5 - 1.58, 0.42, eq, size=14.6, color=NAVY, bold=True, font=FONT_MONO, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    _card(sl, rx5, 3.68, rw5, 2.04, accent_top=AMBER)
    _text(sl, rx5 + 0.22, 3.84, rw5 - 0.44, 0.34, "不可忽略的四项工程前提", size=17.0, color=AMBER, bold=True)
    cons5 = [
        ("装配偏移", "光轴不平行引入 doffs。", AMBER),
        ("缩放同步", "下采样时 f 与 doffs 同乘比例。", SKY),
        ("远心差异", "近平行投影非针孔反比关系。", VIOLET),
        ("缺真值界", "无标准台阶仅得相对高度。", CRIMSON),
    ]
    for i, (k, v, col) in enumerate(cons5):
        yy = 4.24 + i * 0.35
        _pill(sl, rx5 + 0.22, yy + 0.02, 1.12, 0.28, k, col, WHITE, size=11.4)
        _text(sl, rx5 + 1.46, yy, rw5 - 1.64, 0.32, v, size=13.8, color=BODY_LT, bold=True, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    bc5 = _rect(sl, rx5, 5.84, rw5, 0.98, CRIMSON, rounded=True, adj=0.14, shadow=True, shadow_alpha=18)
    _fill_gradient(bc5, "9F1239", "BE123C", angle_deg=0.0)
    _text(sl, rx5 + 0.22, 5.92, rw5 - 0.44, 0.82,
          "项目准确定位：可运行、逻辑自洽、可复现的\n算法原型与流程验证，不虚报微米绝对误差。",
          size=16.0, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.24, space_after=0)

    # ==================== 06 数据来源与划分（5 分） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "05 / 数据来源与划分", "公开基准、场景族防泄漏与样本分布 [1]", 6, dark=False, chapter_idx=1)

    _card(sl, ML, 1.46, 6.80, 5.36, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, FIGS / "fig02_data_and_degradations.png", ML + 0.08, 1.54, 6.64, 5.20)

    rx6, rw6 = ML + 7.04, CW - 7.04
    kpis6 = [("12", "物理场景族", TEAL), ("450", "对质检样本", VIOLET), ("6", "类合成退化", SKY)]
    kw6, kg6 = 1.65, 0.17
    for i, (val, lbl, col) in enumerate(kpis6):
        kx = rx6 + i * (kw6 + kg6)
        _card(sl, kx, 1.46, kw6, 1.14, accent_top=col)
        _text(sl, kx + 0.04, 1.58, kw6 - 0.08, 0.56, val, size=31, color=col, bold=True,
              font=FONT_NUM, align=PP_ALIGN.CENTER, space_after=0)
        _text(sl, kx + 0.04, 2.16, kw6 - 0.08, 0.34, lbl, size=14.5, color=MUTED_LT,
              bold=True, align=PP_ALIGN.CENTER, space_after=0)

    details6 = [
        ("数据来源", "Middlebury v3 15 景高分辨率。", SKY),
        ("划分比例", "10 训 / 2 验 / 3 独立测 (5 折 CV)。", TEAL),
        ("类别分布", "270 正常 / 180 异常 (1.5:1)。", VIOLET),
        ("实拍验证", "3 组无真值真实显微双视图。", AMBER),
    ]
    for i, (ttl, desc, col) in enumerate(details6):
        dy = 2.76 + i * 0.80
        _card(sl, rx6, dy, rw6, 0.70, accent_left=col, shadow=False)
        _rich_text(sl, rx6 + 0.20, dy + 0.04, rw6 - 0.30, 0.62, [
            (ttl + "：", 15.0, NAVY, True, FONT_ZH),
            (desc, 14.6, BODY_LT, True, FONT_ZH),
        ])

    _card(sl, rx6, 5.98, rw6, 0.84, fill=SOFT_ROSE, border=CRIMSON, line_pt=1.4, shadow=False, accent_left=CRIMSON)
    _text(sl, rx6 + 0.20, 6.04, rw6 - 0.30, 0.72,
          "数据边界：450 对为程序合成标签，\n不等同真实显微故障人工标注。",
          size=15.0, color=CRIMSON, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.20)

    # ==================== 07 预处理与技术细节（5 分） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "06 / 预处理与技术细节", "清洗、缺失值、归一化与类别不平衡处理", 7, dark=False, chapter_idx=1)

    prep_cards = [
        ("CLEANING", "数据清洗与解码修正", SKY,
         "•  修正 .pfm 头 scale=-1/255 字节序，严禁误乘缩放。\n"
         "•  实拍双视图经 phaseCorrelate 整数行极线对齐。\n"
         "•  统一正视差方向，不改动原图亮度、色彩与对比度。"),
        ("NAN MASK", "缺失值与无效值处理", TEAL,
         "•  无效、无穷、负值与越界视差统一置 NaN 并掩膜隔离。\n"
         "•  门控在可匹配重叠区 x ≥ numDisparities 统计有效率。\n"
         "•  消除窄视场左边界不可匹配死区造成的误拦截偏差。"),
        ("NORMALIZE", "归一化与尺寸统一", VIOLET,
         "•  CNN 缩至 128² RGB 并除 255 归至 [0,1]。\n"
         "•  左右图沿通道拼接为 6×128×128 float32 张量。\n"
         "•  SGBM 检查通道/尺寸，等比缩放转 8-bit 灰度。"),
        ("BALANCE", "类别不平衡与防泄漏", AMBER,
         "•  正常:异常 = 270:180 (1.5:1)，六类各 30 对。\n"
         "•  训练损失设 pos_weight = 1.5 补偿少数异常类。\n"
         "•  变体归同物理族，StratifiedGroupKFold 零泄漏。"),
    ]
    pw7, ph7, gx7, gy7 = 6.04, 2.22, 0.25, 0.22
    for i, (tag, ttl, col, body) in enumerate(prep_cards):
        cx = ML + (i % 2) * (pw7 + gx7)
        cy = 1.46 + (i // 2) * (ph7 + gy7)
        _card(sl, cx, cy, pw7, ph7, accent_top=col)
        _pill(sl, cx + 0.22, cy + 0.22, 1.46, 0.36, tag, col, WHITE, size=12.6, font=FONT_MONO)
        _text(sl, cx + 1.80, cy + 0.19, pw7 - 2.02, 0.42, ttl, size=20.2, color=NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE, space_after=0)
        _text(sl, cx + 0.24, cy + 0.72, pw7 - 0.48, 1.32, body, size=15.0, color=BODY_LT, bold=True, line_spacing=1.34, space_after=4)

    b7 = _rect(sl, ML, 6.14, CW, 0.70, NAVY, rounded=True, adj=0.16, shadow=True, shadow_alpha=16)
    _fill_gradient(b7, "0F2942", "6D28D9", angle_deg=0.0)
    _rich_text(sl, ML + 0.24, 6.18, CW - 0.48, 0.62, [
        ("数据完整性规范：", 17.5, TEAL_LT, True, FONT_ZH),
        ("无伪造标注  ·  无跨物理场景族泄漏  ·  无隐式亮度/尺度篡改  ·  全部统计可一键复现", 17.0, WHITE, True, FONT_ZH),
    ], align=PP_ALIGN.CENTER)

    # ==================== 08 模型总体流程（20 分 · 先 CNN 后 SGBM） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "07 / 模型总体流程", "先 CNN 质检、再 SGBM 匹配的双模块闭环", 8, dark=False, chapter_idx=2)

    _card(sl, ML, 1.46, 7.82, 5.36, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, FIGS / "fig01_pipeline_architecture.png", ML + 0.08, 1.54, 7.66, 5.20)

    rx8, rw8 = ML + 8.06, CW - 8.06
    _card(sl, rx8, 1.46, rw8, 5.36, fill=WHITE, border=VIOLET, line_pt=1.3, accent_top=VIOLET)
    _text(sl, rx8 + 0.24, 1.66, rw8 - 0.48, 0.44, "五步端到端执行", size=22.0, color=VIOLET, bold=True)
    _rect(sl, rx8 + 0.43, 2.46, 0.04, 3.74, BORDER_LT, rounded=False)
    tl8 = [
        ("1", "图像预处理", "对齐尺寸、检查通道与归一化", SKY),
        ("2", "模块一 · CNN", "拼接 6 通道输出异常概率 p", VIOLET),
        ("3", "异常先拦截", "p > 0.50 拒算并提示重采", CRIMSON),
        ("4", "模块二 · SGBM", "合格帧算视差与重叠有效率", TEAL),
        ("5", "门控再输出", "达标输出视差与近似深度", EMERALD),
    ]
    for i, (num, ttl, sub, col) in enumerate(tl8):
        ty = 2.26 + i * 0.88
        circ = sl.shapes.add_shape(MSO_SHAPE.OVAL, Inches(rx8 + 0.23), Inches(ty + 0.08), Inches(0.44), Inches(0.44))
        circ.fill.solid()
        circ.fill.fore_color.rgb = col
        circ.line.color.rgb = WHITE
        circ.line.width = Pt(1.5)
        tfc = circ.text_frame
        tfc.vertical_anchor = MSO_ANCHOR.MIDDLE
        tfc.margin_left = tfc.margin_right = tfc.margin_top = tfc.margin_bottom = Pt(0)
        pc = tfc.paragraphs[0]
        pc.alignment = PP_ALIGN.CENTER
        rc_t = pc.add_run()
        rc_t.text = num
        rc_t.font.name = FONT_NUM
        rc_t.font.size = Pt(16)
        rc_t.font.bold = True
        rc_t.font.color.rgb = WHITE
        _text(sl, rx8 + 0.78, ty - 0.01, rw8 - 0.92, 0.34, ttl, size=18.0, color=NAVY, bold=True, space_after=0)
        _text(sl, rx8 + 0.78, ty + 0.34, rw8 - 0.92, 0.32, sub, size=14.6, color=MUTED_LT, bold=True, space_after=0)

    # ==================== 09 模型一 · 最小 CNN 结构（深色锚点页） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "08 / 模型一 · 最小 CNN", "MinimalQualityCNN 网络结构与设计理由 [3]", 9, dark=True, chapter_idx=2)

    _card(sl, ML, 1.46, 7.62, 3.30, fill=WHITE, border=VIOLET_LT, line_pt=1.3, shadow=True)
    _pic_fit(sl, ASSET / "vis_s15_cnn_arch.png", ML + 0.08, 1.54, 7.46, 3.14)

    layers9 = [
        ("输入拼接", "6×128×128", SKY_LT),
        ("Conv1+BN+ReLU", "16×64×64", TEAL_LT),
        ("Conv2+BN+ReLU", "32×32×32", VIOLET_LT),
        ("Conv3+BN+ReLU", "64×16×16", ROSE_LT),
        ("GAP+Drop+FC", "1 (Sigmoid)", EMERALD_LT),
    ]
    lw9, lg9 = 1.44, 0.105
    for i, (lname, ldim, col) in enumerate(layers9):
        lx = ML + i * (lw9 + lg9)
        _card(sl, lx, 4.94, lw9, 1.06, fill=DARK_GLASS, border=col, line_pt=1.2, accent_top=col, dark=True, fill_alpha=84)
        _text(sl, lx + 0.03, 5.10, lw9 - 0.06, 0.34, lname, size=10.2, color=col, bold=True, align=PP_ALIGN.CENTER, space_after=0)
        _text(sl, lx + 0.03, 5.48, lw9 - 0.06, 0.38, ldim, size=12.4, color=INK_DARK, bold=True, font=FONT_MONO, align=PP_ALIGN.CENTER, space_after=0)

    rx9, rw9 = ML + 7.86, CW - 7.86
    p9 = _rect(sl, rx9, 1.46, rw9, 1.24, VIOLET, rounded=True, adj=0.14, shadow=True, shadow_alpha=24, shadow_color="000000")
    _fill_gradient(p9, "6D28D9", "0D9488", angle_deg=0.0)
    _text(sl, rx9 + 0.16, 1.56, rw9 - 0.32, 0.62, f"{cn['params_6ch']:,}", size=38,
          color=WHITE, bold=True, font=FONT_NUM, align=PP_ALIGN.CENTER, space_after=0)
    _text(sl, rx9 + 0.16, 2.20, rw9 - 0.32, 0.34, "可训练总参数（极轻量 CNN）",
          size=14.4, color=RGBColor(0xE9, 0xD5, 0xFF), bold=True, align=PP_ALIGN.CENTER, space_after=0)

    reasons9 = [
        ("双目通道拼接", "首层直接比对左右图，感知错帧与失衡。", TEAL_LT),
        ("3 层 + GAP 池化", "避免参数爆炸，降低小样本过拟合。", VIOLET_LT),
        ("职责彻底解耦", "不做深度只做安检，保持毫秒级推理。", SKY_LT),
    ]
    for i, (ttl, desc, col) in enumerate(reasons9):
        yy = 2.86 + i * 1.08
        _card(sl, rx9, yy, rw9, 0.96, fill=DARK_GLASS, border=col, line_pt=1.2, accent_left=col, dark=True, fill_alpha=82)
        _text(sl, rx9 + 0.22, yy + 0.12, rw9 - 0.36, 0.32, ttl, size=16.5, color=col, bold=True, space_after=0)
        _text(sl, rx9 + 0.22, yy + 0.44, rw9 - 0.36, 0.44, desc, size=13.5, color=BODY_DARK, bold=True, line_spacing=1.18, space_after=0)

    _rect(sl, ML, 6.14, CW, 0.68, DARK_GLASS_ALT, TEAL_LT, line_pt=1.4, rounded=True, adj=0.16, fill_alpha=88)
    _text(sl, ML + 0.22, 6.18, CW - 0.44, 0.60,
          "设计核心：把“双目关系异常检测”压入 3 层轻量卷积，兼顾极高 AUC 与离线实时推理。",
          size=17.4, color=TEAL_LT, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # ==================== 10 CNN 关键超参数与训练依据 ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "09 / CNN 超参数与训练依据", "CNN 关键超参数表、正则化与部署融合导出", 10, dark=False, chapter_idx=2)

    _exec_table(sl, ML, 1.46, 7.68, 4.46, [
        ["超参数项", "取值设置", "作用说明"],
        ["激活函数", "ReLU / Sigmoid", "隐层非线性与异常概率输出"],
        ["损失函数", "BCEWithLogits (1.5)", "加权补偿少数异常样本类"],
        ["优化器与调度", "Adam · CosineAnnealing", "lr=1e-3，平滑收敛防震荡"],
        ["批大小与轮次", "batch=32 · epoch=50", "终模 55 轮；CPU 分钟级完成"],
        ["正则化策略", "BN + Drop(0.2) + L2", "weight_decay=1e-4 防过拟合"],
        ["验证与选阈", "5 折分组 CV × 3 种子", "精确率≥0.88 下 F2 选阈 0.50"],
    ], [1.92, 2.58, 3.18], font_sz=14.6, hdr_bg=VIOLET)

    _card(sl, ML, 6.08, 7.68, 0.74, fill=SOFT_VIOLET, border=VIOLET, line_pt=1.3, shadow=False, accent_left=VIOLET)
    _text(sl, ML + 0.20, 6.14, 7.28, 0.62,
          "训练策略说明：因样本量精简且 5 折交叉验证稳定收敛，未启用早停截断，终模固定 55 轮 Cosine 退火至低学习率。",
          size=14.2, color=VIOLET, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.20)

    rx10, rw10 = ML + 7.90, CW - 7.90
    why10 = [
        ("为何加权 BCE + F2？", "漏拦坏图会污染后续深度图，优先保证异常召回率并约束误杀。", VIOLET),
        ("为何 BN + Dropout？", "450 对合成样本有限，批归一化稳定梯度、Dropout 抑制记忆。", SKY),
        ("Conv+BN 融合导出", f"合并 BN 参数导出 NumPy，最大概率差仅 {cn['numpy_export_max_prob_diff']:.2e}，免 PyTorch 离线运行。", EMERALD),
    ]
    for i, (ttl, desc, col) in enumerate(why10):
        yy = 1.46 + i * 1.82
        _card(sl, rx10, yy, rw10, 1.66, accent_top=col)
        _pill(sl, rx10 + 0.20, yy + 0.20, rw10 - 0.40, 0.36, ttl, col, WHITE, size=13.5, align=PP_ALIGN.LEFT)
        _text(sl, rx10 + 0.22, yy + 0.68, rw10 - 0.44, 0.86, desc, size=14.8, color=BODY_LT, bold=True, line_spacing=1.28)

    # ==================== 11 模型二 · SGBM 原理与超参数 ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "10 / 模型二 · SGBM 原理", "SGBM 半全局立体匹配原理与超参数依据 [2][4]", 11, dark=False, chapter_idx=2)

    _card(sl, ML, 1.44, CW, 2.38, fill=CODE_BG, border=TEAL, line_pt=1.5, dark=True, fill_alpha=98)
    _pic_fit(sl, ASSET / "vis_s09_sgbm_flow.png", ML + 0.10, 1.48, CW - 0.20, 2.30)

    _exec_table(sl, ML, 3.98, 7.36, 2.86, [
        ["关键参数", "默认设置", "选择依据"],
        ["匹配窗口 blockSize", "5 × 5（奇数）", "过小易噪，过大边缘变粗"],
        ["平滑惩罚 P1 / P2", "200 / 800", "8·bs² / 32·bs² 控视差跳变"],
        ["聚合模式 mode", "SGBM_MODE_HH4", "4 方向全局代价聚合较均衡"],
        ["唯一性 / 双向差", "10 / disp12=1", "剔除弱纹理歧义与遮挡错配"],
        ["后处理可选开关", "LRC≤1.5 + 3×3 中值", "清除孤立斑点显著降 Bad-3"],
    ], [2.24, 2.30, 2.82], font_sz=14.2, hdr_bg=NAVY)

    rx11, rw11 = ML + 7.58, CW - 7.58
    _card(sl, rx11, 3.98, rw11, 2.16, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s10_sgbm_params.png", rx11 + 0.08, 4.04, rw11 - 0.16, 2.04)

    _card(sl, rx11, 6.24, rw11, 0.60, fill=SOFT_TEAL, border=TEAL, line_pt=1.3, shadow=False, accent_left=TEAL)
    _text(sl, rx11 + 0.18, 6.28, rw11 - 0.28, 0.52,
          "免训练基线：只回答当前纹理下像素对应关系。",
          size=14.2, color=TEAL_DK, bold=True, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # ==================== 12 SGBM 核心代码 (1/3) ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "11 / SGBM 核心代码（1/3）", "参数配置、匹配计算与有效掩膜", 12, dark=False, chapter_idx=2)
    code12 = """@dataclass
class SGBMConfig:
    block_size: int = 5        # >=3 奇数
    num_disparities: int = 128 # 16 的倍数
    mode = cv2.STEREO_SGBM_MODE_HH4

matcher = cv2.StereoSGBM_create(
    minDisparity=0, numDisparities=num_disp,
    blockSize=bs, P1=8*bs*bs, P2=32*bs*bs,
    disp12MaxDiff=1, uniquenessRatio=10,
    speckleWindowSize=100, speckleRange=2,
    mode=cfg.mode,
)
# 定点视差除 16 转浮点，剔除无效与越界
raw = matcher.compute(gray_l, gray_r)
disparity = raw.astype(np.float32) / 16.0
valid = np.isfinite(disparity) & (disparity > 0) & (disparity < num_disp)
# 可匹配重叠区统计有效率（消除左死区偏差）
overlap_vr = float(np.mean(valid[:, num_disp:]))"""
    _ide_code_card(sl, ML, 1.44, 7.46, 5.36, "stereo_matching_demo.py", "匹配与重叠率", code12,
                   highlight_lines={3, 4, 9, 16, 17, 19}, accent_col=TEAL, font_sz=12.0)

    rx12, rw12 = ML + 7.68, CW - 7.68
    _card(sl, rx12, 1.44, rw12, 2.08, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s11_valid_mask.png", rx12 + 0.08, 1.50, rw12 - 0.16, 1.96)

    _card(sl, rx12, 3.66, rw12, 3.14, accent_top=TEAL)
    _text(sl, rx12 + 0.22, 3.84, rw12 - 0.44, 0.40, "这一步输出什么？", size=20.0, color=NAVY, bold=True)
    pts12 = [
        ("disparity", "浮点视差，无效置 NaN。", VIOLET),
        ("valid_mask", "布尔掩膜隔离越界点。", TEAL),
        ("overlap_vr", "重叠区有效率送门控。", AMBER),
        ("统计诊断", "记录均值、中位与耗时。", SKY),
    ]
    for i, (k, v, col) in enumerate(pts12):
        yy = 4.38 + i * 0.58
        _pill(sl, rx12 + 0.18, yy + 0.06, 1.44, 0.36, k, col, WHITE, size=12.0, font=FONT_MONO)
        _text(sl, rx12 + 1.72, yy + 0.01, rw12 - 1.88, 0.46, v, size=14.8, color=BODY_LT, bold=True, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # ==================== 13 SGBM 核心代码 (2/3) ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "12 / SGBM 核心代码（2/3）", "左右一致性（LRC）与中值滤波清洗", 13, dark=False, chapter_idx=2)
    code13 = """# 交换左右并水平翻转，计算反向视差
flip_l = np.ascontiguousarray(gray_l[:, ::-1])
flip_r = np.ascontiguousarray(gray_r[:, ::-1])
disp_r = matcher.compute(flip_r, flip_l)[:, ::-1] / 16
# 左图坐标 x 按 x-d 映射到右图位置
x = np.arange(w)[None, :]
tx = np.clip(np.rint(x - disparity), 0, w - 1)
sampled_r = disp_r[ys, tx]
# 双向视差差 <= 1.5 px 才认作一致
lrc_ok = (valid & np.isfinite(sampled_r)
          & (np.abs(disparity - sampled_r) <= 1.5))
# 不一致置 0，3x3 中值滤波去孤立噪声
clean = np.where(lrc_ok, disparity, 0).astype(np.float32)
median = cv2.medianBlur(clean, 3)
valid = lrc_ok & (median > 0)
disparity = np.where(valid, median, np.nan)"""
    _ide_code_card(sl, ML, 1.44, 7.46, 5.36, "stereo_matching_demo.py", "LRC 与中值", code13,
                   highlight_lines={4, 10, 11, 14, 16}, accent_col=EMERALD, font_sz=12.4)

    rx13, rw13 = ML + 7.68, CW - 7.68
    _card(sl, rx13, 1.44, rw13, 2.08, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s12_lrc_compare.png", rx13 + 0.08, 1.50, rw13 - 0.16, 1.96)

    _card(sl, rx13, 3.66, rw13, 3.14, accent_top=EMERALD)
    _text(sl, rx13 + 0.22, 3.82, 2.50, 0.40, "清洗收益与代价", size=20.0, color=NAVY, bold=True)
    _pill(sl, rx13 + rw13 - 1.56, 3.84, 1.36, 0.36, f"EPE -{epe_drop_pct:.0f}%", EMERALD, WHITE, size=13.0, font=FONT_NUM)
    pts13 = [
        ("双向核验", "遮挡与低纹最易失配。", SKY),
        ("孤立去噪", "3×3 中值滤除斑点。", VIOLET),
        ("实测提升", f"EPE 降至 {sf['all15_epe']:.3f} px。", EMERALD),
        ("工程权衡", "耗时翻倍，有效率略降。", AMBER),
    ]
    for i, (k, v, col) in enumerate(pts13):
        yy = 4.38 + i * 0.58
        _pill(sl, rx13 + 0.20, yy + 0.06, 1.24, 0.36, k, col, WHITE, size=12.6)
        _text(sl, rx13 + 1.54, yy + 0.01, rw13 - 1.70, 0.46, v, size=15.4, color=BODY_LT, bold=True, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # ==================== 14 SGBM 核心代码 (3/3) ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "13 / SGBM 核心代码（3/3）", "把有效视差换算成近似深度与边界保护", 14, dark=False, chapter_idx=2)
    code14 = """def estimate_pinhole_depth(disp, calib, scale=1.0):
    if not calib or baseline <= 0:
        return None, "缺可靠标定，仅输出视差"

    # 图像缩放后，fx 与 doffs 同步换算
    fx = float(calib["cam0"][0, 0]) * scale
    doffs = float(calib.get("doffs", 0.0)) * scale

    depth = np.full(disp.shape, np.nan, np.float32)
    valid = np.isfinite(disp) & (disp > 0.0)
    eff_d = disp[valid] + doffs

    # 仅向有效位置写入深度，其余保留 NaN
    ys, xs = np.where(valid)
    depth[ys, xs] = fx * baseline / eff_d
    return depth, "针孔近似；远心需台阶标定\""""
    _ide_code_card(sl, ML, 1.44, 7.46, 5.36, "stereo_matching_demo.py", "深度换算", code14,
                   highlight_lines={2, 3, 6, 7, 15}, accent_col=CRIMSON, font_sz=13.0)

    rx14, rw14 = ML + 7.68, CW - 7.68
    _card(sl, rx14, 1.44, rw14, 2.08, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s13_depth_preview.png", rx14 + 0.08, 1.50, rw14 - 0.16, 1.96)

    _card(sl, rx14, 3.66, rw14, 3.14, accent_top=CRIMSON)
    _text(sl, rx14 + 0.22, 3.84, rw14 - 0.44, 0.40, "输出形式与安全边界", size=20.0, color=NAVY, bold=True)
    pts14 = [
        ("NaN 保护", "无效处严格保持留空。", NAVY),
        ("缺失拒绝", "无标定返回 None 不编造。", CRIMSON),
        ("缩放对齐", "f 与 doffs 乘 scale。", SKY),
        ("远心提示", "远心需台阶实测标定。", AMBER),
    ]
    for i, (k, v, col) in enumerate(pts14):
        yy = 4.38 + i * 0.58
        _pill(sl, rx14 + 0.20, yy + 0.06, 1.24, 0.36, k, col, WHITE, size=12.6)
        _text(sl, rx14 + 1.54, yy + 0.01, rw14 - 1.70, 0.46, v, size=15.0, color=BODY_LT, bold=True, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # ==================== 15 实验一 · CNN 消融对比（25 分 · 先 CNN） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "14 / 实验一 · CNN 消融对比", "CNN 5 折交叉验证与双目消融对比", 15, dark=False, chapter_idx=3)

    _card(sl, ML, 1.46, 6.72, 5.36, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s16_cnn_ablation.png", ML + 0.08, 1.54, 6.56, 5.20)

    rx15, rw15 = ML + 6.96, CW - 6.96
    _exec_table(sl, rx15, 1.46, rw15, 2.08, [
        ["模型", "AUC", "召回率", "F1"],
        ["6ch 双目 ★", f"{c6['roc_auc_mean']:.4f}", f"{c6['recall_mean']*100:.1f}%", f"{c6['f1_mean']:.4f}"],
        ["3ch 单目", f"{c3['roc_auc_mean']:.4f}", f"{c3['recall_mean']*100:.1f}%", f"{c3['f1_mean']:.4f}"],
        ["SGBM 规则", f"{cr['roc_auc_mean']:.4f}", f"{cr['recall_mean']*100:.1f}%", f"{cr['f1_mean']:.4f}"],
    ], [1.80, 1.24, 1.22, 1.11], font_sz=16.0, hdr_bg=NAVY, highlight_row=1, highlight_bg=SOFT_VIOLET, highlight_fg=VIOLET)

    mis_gain = (pd_rec["misaligned"]["cnn6_recall_opt"] - pd_rec["misaligned"]["cnn3_recall_05"]) * 100.0
    exp_gain = (pd_rec["exposure_imbalance"]["cnn6_recall_opt"] - pd_rec["exposure_imbalance"]["cnn3_recall_05"]) * 100.0
    kp15 = [
        (f"+{mis_gain:.0f}%", f"错帧召回 ({pd_rec['misaligned']['cnn3_recall_05']*100:.0f}%→{pd_rec['misaligned']['cnn6_recall_opt']*100:.0f}%)", VIOLET),
        (f"+{exp_gain:.0f}%", f"曝光失衡 ({pd_rec['exposure_imbalance']['cnn3_recall_05']*100:.0f}%→{pd_rec['exposure_imbalance']['cnn6_recall_opt']*100:.0f}%)", TEAL),
    ]
    kw15 = (rw15 - 0.20) / 2.0
    for i, (big, sub, col) in enumerate(kp15):
        kx = rx15 + i * (kw15 + 0.20)
        _card(sl, kx, 3.74, kw15, 1.26, accent_top=col)
        _text(sl, kx + 0.08, 3.90, kw15 - 0.16, 0.56, big, size=32, color=col, bold=True,
              font=FONT_NUM, align=PP_ALIGN.CENTER, space_after=0)
        _text(sl, kx + 0.08, 4.48, kw15 - 0.16, 0.36, sub, size=13.5, color=BODY_LT,
              bold=True, align=PP_ALIGN.CENTER, space_after=0)

    _card(sl, rx15, 5.18, rw15, 1.64, fill=SOFT_TEAL, border=TEAL, line_pt=1.4, accent_left=TEAL)
    _text(sl, rx15 + 0.22, 5.32, rw15 - 0.38, 0.36, "差异原因与局限", size=18.2, color=TEAL_DK, bold=True)
    _text(sl, rx15 + 0.22, 5.72, rw15 - 0.38, 0.96,
          f"错帧与失衡属双目关系异常，单图难判；128² 下小错帧召回最低（{pd_rec['misaligned']['cnn6_recall_opt']*100:.1f}%）。",
          size=15.4, color=BODY_LT, bold=True, line_spacing=1.28)

    # ==================== 16 实验二 · SGBM 基准对比（25 分 · 后 SGBM） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "15 / 实验二 · SGBM 基准对比", "SGBM 窗口大小与 LRC 后处理对比", 16, dark=False, chapter_idx=3)

    _card(sl, ML, 1.46, 7.06, 5.36, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, FIGS / "fig03_sgbm_benchmark.png", ML + 0.08, 1.54, 6.90, 5.20)

    rx16, rw16 = ML + 7.30, CW - 7.30
    kpis16 = [
        (f"{sf['all15_epe']:.3f}", "最优 EPE", TEAL),
        (f"-{epe_drop_pct:.0f}%", "误差降幅", EMERALD),
        (f"{sf['all15_bad3']:.2f}%", "Bad-3 率", VIOLET),
    ]
    kw16, kg16 = 1.56, 0.175
    for i, (val, lbl, col) in enumerate(kpis16):
        kx = rx16 + i * (kw16 + kg16)
        _card(sl, kx, 1.46, kw16, 1.14, accent_top=col)
        _text(sl, kx + 0.04, 1.60, kw16 - 0.08, 0.54, val, size=28, color=col, bold=True,
              font=FONT_NUM, align=PP_ALIGN.CENTER, space_after=0)
        _text(sl, kx + 0.04, 2.16, kw16 - 0.08, 0.32, lbl, size=14.0, color=MUTED_LT,
              bold=True, align=PP_ALIGN.CENTER, space_after=0)

    _exec_table(sl, rx16, 2.80, rw16, 2.12, [
        ["配置", "EPE", "有效率"],
        ["默认 bs=5", f"{s0['all15_epe']:.3f} px", f"{s0['all15_valid_pct']:.1f}%"],
        ["LRC+中值 ★", f"{sf['all15_epe']:.3f} px", f"{sf['all15_valid_pct']:.1f}%"],
        ["bs=7 大窗", f"{s7['all15_epe']:.3f} px", f"{s7['all15_valid_pct']:.1f}%"],
    ], [2.10, 1.50, 1.43], font_sz=16.8, hdr_bg=NAVY, highlight_row=2, highlight_bg=SOFT_TEAL, highlight_fg=TEAL_DK)

    _card(sl, rx16, 5.10, rw16, 1.72, fill=SOFT_TEAL, border=TEAL, line_pt=1.4, accent_left=TEAL)
    _text(sl, rx16 + 0.22, 5.26, rw16 - 0.38, 0.38, "差异原因与代价", size=18.5, color=TEAL_DK, bold=True)
    _text(sl, rx16 + 0.22, 5.68, rw16 - 0.38, 1.00,
          f"LRC+中值滤除错配但耗时约翻倍；bs=7 边缘变粗，EPE 升至 {s7['all15_epe']:.3f} px。",
          size=15.4, color=BODY_LT, bold=True, line_spacing=1.28)

    # ==================== 17 实验三 · 联合质量门控（深色高潮页） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "16 / 实验三 · 联合质量门控", "CNN 与 SGBM 串联的三态门控实测", 17, dark=True, chapter_idx=3)

    gates = [
        ("状态 A · CNN 拦截", f"p > {cn['selected_threshold']:.2f}", "明显质量异常，阻断深度。", ROSE_LT, "拦截重采"),
        ("状态 B · 覆盖不足", f"重叠 r < {cn['min_valid_ratio']:.2f}", "可匹配区有效点过少。", AMBER_LT, "稀疏拒算"),
        ("状态 C · 合格放行", f"p ≤ {cn['selected_threshold']:.2f} & r ≥ {cn['min_valid_ratio']:.2f}", "输出视差与近似深度。", EMERALD_LT, "允许输出"),
    ]
    cw17, cg17 = 3.92, 0.285
    for i, (ttl, cond, desc, col, btxt) in enumerate(gates):
        cx = ML + i * (cw17 + cg17)
        _card(sl, cx, 1.44, cw17, 1.62, fill=DARK_GLASS, border=col, line_pt=1.5,
              accent_top=col, dark=True, fill_alpha=82)
        _text(sl, cx + 0.18, 1.58, 2.50, 0.36, ttl, size=17.0, color=col, bold=True, space_after=0)
        _pill(sl, cx + cw17 - 1.24, 1.58, 1.06, 0.34, btxt, col, NAVY, size=12.4)
        _text(sl, cx + 0.18, 2.02, cw17 - 0.36, 0.44, cond,
              size=(22.0 if i < 2 else 19.2), color=INK_DARK, bold=True, font=FONT_MONO, space_after=0)
        _text(sl, cx + 0.18, 2.54, cw17 - 0.36, 0.40, desc, size=15.0, color=BODY_DARK, bold=True, space_after=0)

    _pic_fit(sl, ASSET / "vis_s17_gate_examples.png", ML, 3.18, CW, 2.74)

    _card(sl, ML, 6.04, CW, 0.80, fill=RGBColor(0x28, 0x1E, 0x0C), border=AMBER_LT, line_pt=1.4,
          dark=True, fill_alpha=88, accent_left=AMBER_LT)
    _rich_text(sl, ML + 0.22, 6.08, CW - 0.44, 0.72, [
        ("阈值口径：", 15.2, AMBER_LT, True, FONT_ZH),
        (f"CNN {cn['selected_threshold']:.2f} 来自合成验证集（精确率≥0.88 下最大 F2）；SGBM {cn['min_valid_ratio']:.2f} 为演示初值，\n均非真实显微标定最优值。", 14.8, INK_DARK, True, FONT_ZH),
    ], align=PP_ALIGN.CENTER, line_spacing=1.20)

    # ==================== 18 核心指标大白话解读（CNN 先于 SGBM） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "17 / 核心指标大白话解读", "这些实验数字到底代表什么？", 18, dark=False, chapter_idx=3)

    dash_rows = [
        (f"AUC {c6['roc_auc_mean']:.4f}", "CNN 双目排序力", ("6D28D9", "7C3AED"),
         "区分异常与正常对的排序力强，不等同真实准确率。"),
        (f"召回率 {c6['recall_mean']*100:.1f}%", "CNN 异常拦截率", ("0284C7", "0D9488"),
         f"合成异常样本中，约每 100 对能拦住 {c6['recall_mean']*100:.0f} 对。"),
        (f"{s0['all15_epe']:.3f} → {sf['all15_epe']:.3f} px", "SGBM 后处理", ("0D9488", "059669"),
         f"公开数据平均误差下降，LRC+中值滤波后约降 {epe_drop_pct:.0f}%。"),
        (f"{ts['normal_accepted']}/{ts['normal_total']} 放行 · {ts['abnormal_rejected']}/{ts['abnormal_total']} 拦截", "联合门控测试集", ("4F46E5", "6D28D9"),
         f"正常零误杀，仅 1 例近阈值模糊漏检（{fn_note}）。"),
        ("真实显微 3 组", "实拍定性验证", ("9F1239", "BE123C"),
         "透射曲霉与草履虫放行，反射铁板暗场触发域偏移告警（定性）。"),
    ]
    for i, (metric, sub, (g1, g2), plain) in enumerate(dash_rows):
        ry = 1.48 + i * 1.07
        mp = _rect(sl, ML, ry, 4.02, 0.90, NAVY, rounded=True, adj=0.16, shadow=True, shadow_alpha=15)
        _fill_gradient(mp, g1, g2, angle_deg=0.0)
        _text(sl, ML + 0.12, ry + 0.08, 3.78, 0.44, metric, size=(22.0 if len(metric) < 15 else 18.2),
              color=WHITE, bold=True, font=FONT_NUM, align=PP_ALIGN.CENTER, space_after=0)
        _text(sl, ML + 0.12, ry + 0.52, 3.78, 0.28, sub, size=13.5,
              color=RGBColor(0xE2, 0xE8, 0xF0), bold=True, align=PP_ALIGN.CENTER, space_after=0)
        _arrow_right(sl, ML + 4.16, ry + 0.29, 0.34, 0.32, RGBColor.from_string(g1))
        _card(sl, ML + 4.64, ry, CW - 4.64, 0.90, accent_left=RGBColor.from_string(g2))
        _text(sl, ML + 4.90, ry + 0.06, CW - 5.10, 0.78, plain, size=17.0, color=BODY_LT,
              bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.20, space_after=0)

    # ==================== 19 实验四 · 真实显微验证 ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "18 / 实验四 · 真实显微验证", "真实显微数据：已验证与局限边界", 19, dark=False, chapter_idx=3)

    _card(sl, ML, 1.46, 6.24, 5.36, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, FIGS / "fig06_real_micro_demo.png", ML + 0.08, 1.54, 6.08, 5.20)

    rx19, rw19 = ML + 6.50, CW - 6.50
    _card(sl, rx19, 1.46, rw19, 2.58, fill=SOFT_TEAL, border=EMERALD, line_pt=1.5, accent_top=EMERALD)
    _pill(sl, rx19 + 0.22, 1.66, 3.04, 0.40, "√  已验证 · 实拍端到端闭环", EMERALD, WHITE, size=14.0)
    ok_items = [
        f"透射曲霉：CNN={r0['cnn_probability']:.2f} · 有效 {r0['sgbm_valid_ratio_pct']:.1f}%，放行。",
        f"透射草履虫：CNN={r1['cnn_probability']:.2f} · 有效 {r1['sgbm_valid_ratio_pct']:.1f}%，放行。",
        f"反射铁板：有效 {r2['sgbm_valid_ratio_pct']:.1f}%，暗场触发域偏移告警。",
    ]
    for i, t in enumerate(ok_items):
        _text(sl, rx19 + 0.24, 2.22 + i * 0.56, rw19 - 0.42, 0.46, f"•  {t}",
              size=15.4, color=RGBColor(0x06, 0x4E, 0x3B), bold=True, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    _card(sl, rx19, 4.24, rw19, 2.58, fill=SOFT_ROSE, border=CRIMSON, line_pt=1.5, accent_top=CRIMSON)
    _pill(sl, rx19 + 0.22, 4.44, 3.24, 0.40, "×  尚不能声称 · 结论边界", CRIMSON, WHITE, size=14.0)
    no_items = [
        "反射暗场域偏移，缺真实标注日志。",
        "缺标准台阶与独立微米高度真值。",
        "不可宣称真实准确率或微米误差。",
    ]
    for i, t in enumerate(no_items):
        _text(sl, rx19 + 0.24, 5.00 + i * 0.56, rw19 - 0.42, 0.46, f"•  {t}",
              size=16.2, color=RGBColor(0x88, 0x13, 0x37), bold=True, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # ==================== 20 项目总结与改进建议（10 分 · 深色收官页） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "19 / 项目总结与改进建议", "工作总结、局限剖析与可执行改进方向", 20, dark=True, chapter_idx=4)

    hw20 = (CW - 0.24) / 2.0
    _card(sl, ML, 1.46, hw20, 3.28, fill=DARK_GLASS, border=TEAL_LT, line_pt=1.3,
          accent_top=TEAL_LT, dark=True, fill_alpha=84)
    _pill(sl, ML + 0.22, 1.66, 2.58, 0.36, "完成情况与当前局限", TEAL, WHITE, size=13.5)
    _text(sl, ML + 0.22, 2.18, hw20 - 0.44, 2.40,
          "✓  完成：双模块闭环、无泄漏 CV 与桌面端验证。\n"
          "•  数据局限：450 对为合成标签，实拍缺标注日志。\n"
          "•  模型局限：128² 下小错帧召回最低；二分类。\n"
          "•  实验局限：针孔近似非远心；阈值非标定最优。",
          size=15.0, color=INK_DARK, bold=True, line_spacing=1.52, space_after=5)

    rx20 = ML + hw20 + 0.24
    _card(sl, rx20, 1.46, hw20, 3.28, fill=DARK_GLASS, border=AMBER_LT, line_pt=1.3,
          accent_top=AMBER_LT, dark=True, fill_alpha=84)
    _pill(sl, rx20 + 0.22, 1.66, 2.86, 0.36, "三条可执行改进建议", AMBER, WHITE, size=13.5)
    imps = [
        ("01", "建实拍标注集并微调", "缩小合成与显微域差，缓解反射暗场误报。", TEAL_LT),
        ("02", "提分辨率或加相位特征", "升至 192² 或拼偏移峰，错帧召回目标 >90%。", SKY_LT),
        ("03", "标准台阶绝对高度标定", "拟合高度曲线含畸变校正，输出微米误差。", ROSE_LT),
    ]
    for i, (num, ttl, exp, col) in enumerate(imps):
        yy = 2.18 + i * 0.82
        _pill(sl, rx20 + 0.22, yy + 0.04, 0.50, 0.38, num, col, NAVY, size=13.0, font=FONT_NUM)
        _text(sl, rx20 + 0.84, yy - 0.02, hw20 - 1.06, 0.32, ttl, size=16.0, color=col, bold=True, space_after=0)
        _text(sl, rx20 + 0.84, yy + 0.30, hw20 - 1.06, 0.36, f"预期：{exp}", size=13.8, color=BODY_DARK, bold=True, space_after=0)

    _card(sl, ML, 4.92, hw20, 1.90, fill=DARK_GLASS_ALT, border=TEAL_LT, line_pt=1.2,
          accent_top=TEAL_LT, dark=True, fill_alpha=80)
    _text(sl, ML + 0.24, 5.08, hw20 - 0.48, 0.36, "项目角色分工（仅列职责 · 不署人名）", size=16.2, color=TEAL_LT, bold=True)
    _text(sl, ML + 0.24, 5.52, hw20 - 0.48, 1.20,
          "角色 A · 数据与 SGBM：PFM 修正、场景族与 LRC\n"
          "角色 B · CNN 与门控：训练、消融、阈值与导出\n"
          "角色 C · 集成与交付：桌面端、报告、PPT 与视频",
          size=14.2, color=BODY_DARK, bold=True, line_spacing=1.32, space_after=4)

    _card(sl, rx20, 4.92, hw20, 1.90, fill=DARK_GLASS_ALT, border=VIOLET_LT, line_pt=1.2,
          accent_top=VIOLET_LT, dark=True, fill_alpha=80)
    _text(sl, rx20 + 0.24, 5.08, hw20 - 0.48, 0.36, "参考文献", size=16.2, color=VIOLET_LT, bold=True)
    _text(sl, rx20 + 0.24, 5.52, hw20 - 0.48, 1.20,
          "[1] Scharstein D, et al. High-res stereo. GCPR, 2014.\n"
          "[2] Hirschmüller H. Semiglobal matching. TPAMI, 2008.\n"
          "[3] Ioffe S, Szegedy C. Batch norm. ICML, 2015.\n"
          "[4] Bradski G. The OpenCV library. DDJ, 2000.",
          size=13.2, color=BODY_DARK, bold=True, line_spacing=1.24, space_after=3)

    out_ppt = PPT_DIR / "PolarStereo-Micro_汇报PPT.pptx"
    prs.save(str(out_ppt))
    dst_ppt = SUBMIT_DIR / "03_汇报PPT_PolarStereo-Micro.pptx"
    dst_ppt.write_bytes(out_ppt.read_bytes())
    print(f"[PPT 完成] {out_ppt} ({len(prs.slides)} 页, {out_ppt.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
