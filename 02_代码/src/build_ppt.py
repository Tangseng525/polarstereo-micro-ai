# -*- coding: utf-8 -*-
"""PolarStereo-Micro —— 20 页高视觉冲击力 Keynote 级汇报 PPT 生成脚本。

严格守恒规范：
- 共 20 页（严格 ≤20 页），完全对齐用户草稿逐页叙事逻辑与答辩口径；
- 明暗节奏：4 张深蓝宝石光学暗场锚点页（01, 09, 17, 20）+ 16 张建筑珠光冷瓷浅场页；
- 每页使用独立背景图（bg_slide_01.jpg .. bg_slide_20.jpg），绝不重复；
- 嵌入 15 张基于真实数据与算法计算的 300-DPI 专属可视化图 + 3 张核心科研大图；
- 统一右下角页码：x=SW-1.60, y=SH-0.50, w=1.02, h=0.34, Consolas 14pt Bold 右对齐；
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
BODY_DARK = RGBColor(0xDC, 0xE7, 0xF5)
MUTED_DARK = RGBColor(0x94, 0xA3, 0xB8)
BODY_LT = RGBColor(0x1E, 0x29, 0x3B)
MUTED_LT = RGBColor(0x47, 0x55, 0x69)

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
SOFT_SKY = RGBColor(0xF0, 0xF9, 0xFF)
SOFT_VIOLET = RGBColor(0xF5, 0xF3, 0xFF)
SOFT_AMBER = RGBColor(0xFF, 0xF7, 0xE6)
SOFT_ROSE = RGBColor(0xFF, 0xEE, 0xF2)
BORDER_LT = RGBColor(0xCB, 0xD5, 0xE1)

# 语法高亮颜色（One Dark / Tokyo Night 融合科研配色）
SYN_KW = RGBColor(0xC4, 0xB5, 0xFD)
SYN_CMT = RGBColor(0x6E, 0xE7, 0xB7)
SYN_NUM = RGBColor(0xF9, 0xA8, 0xD4)
SYN_STR = RGBColor(0xFD, 0xE6, 0x8A)
SYN_FN = RGBColor(0x7D, 0xD3, 0xFC)
SYN_PLAIN = RGBColor(0xE2, 0xE8, 0xF0)

SW, SH = 13.333, 7.5
ML = 0.56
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
    """设置纯色填充透明度（0-100，100 表示完全不透明）。"""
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
    """向形状追加合法的 ECMA-376 外阴影效果。"""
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
          line_pt: float = 1.1, rounded: bool = True, adj: float = 0.06,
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
          line_pt: float = 1.0, adj: float = 0.055, shadow: bool = True,
          accent_top: RGBColor | None = None, accent_left: RGBColor | None = None,
          dark: bool = False, fill_alpha: int | None = None):
    c = _rect(
        slide, x, y, w, h, fill, border, line_pt=line_pt, rounded=True, adj=adj,
        fill_alpha=fill_alpha if fill_alpha is not None else (84 if dark else None),
        shadow=shadow, shadow_alpha=(32 if dark else 14),
        shadow_color=("000000" if dark else "0F2942"),
    )
    if accent_top is not None:
        _rect(slide, x + 0.14, y, w - 0.28, 0.075, accent_top, rounded=False)
    if accent_left is not None:
        _rect(slide, x, y + 0.14, 0.09, h - 0.28, accent_left, rounded=False)
    return c


def _pill(slide, x, y, w, h, text: str, bg: RGBColor, fg: RGBColor = WHITE,
          size: float = 12.5, bold: bool = True, font: str = FONT_ZH,
          border: RGBColor | None = None, grad: tuple[str, str] | None = None,
          fill_alpha: int | None = None, adj: float = 0.48, align=PP_ALIGN.CENTER):
    sh = _rect(slide, x, y, w, h, bg, border, line_pt=1.0, rounded=True, adj=adj, fill_alpha=fill_alpha)
    if grad is not None:
        _fill_gradient(sh, grad[0], grad[1], angle_deg=0.0)
    tf = sh.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Pt(8)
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
          bold: bool = False, font: str = FONT_ZH, align=PP_ALIGN.LEFT,
          valign=MSO_ANCHOR.TOP, line_spacing: float = 1.22, space_after: float = 4):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(1.5)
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
               align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, line_spacing: float = 1.25):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(1.5)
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
    # 严格统一位置、字体、字号与对齐
    _text(
        slide, SW - 1.60, SH - 0.50, 1.02, 0.34,
        f"{page_num:02d} / {TOTAL_PAGES:02d}",
        size=14, color=(MUTED_DARK if dark else MUTED_LT),
        bold=True, font=FONT_MONO, align=PP_ALIGN.RIGHT,
        valign=MSO_ANCHOR.MIDDLE, space_after=0,
    )


def _header(slide, kicker: str, title: str, page_num: int, dark: bool = False, chapter_idx: int = 0) -> None:
    _bg(slide, f"bg_slide_{page_num:02d}.jpg")

    # 左侧渐变章节胶囊
    kw = max(2.0, min(3.8, len(kicker) * 0.145 + 0.58))
    if dark:
        _pill(slide, ML, 0.25, kw, 0.34, kicker, TEAL, WHITE, size=11.5, bold=True,
              grad=("0D9488", "7C3AED"))
    else:
        _pill(slide, ML, 0.25, kw, 0.34, kicker, NAVY, WHITE, size=11.5, bold=True,
              grad=("0F2942", "0D9488"))

    # 右上 5 段式章节进度指示条
    chapters = ["原理", "架构", "SGBM", "CNN", "结论"]
    px_end = SW - ML
    seg_w, seg_gap = 0.64, 0.08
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
        _rect(slide, sx, 0.31, seg_w, 0.07, bar_col, rounded=True, adj=0.45)
        lbl_col = (INK_DARK if dark else NAVY) if active else (MUTED_DARK if dark else RGBColor(0x64, 0x74, 0x8B))
        _text(slide, sx - 0.04, 0.40, seg_w + 0.08, 0.22, cname, size=9.2, color=lbl_col,
              bold=active, align=PP_ALIGN.CENTER, space_after=0)

    # 主标题
    _text(slide, ML, 0.62, CW, 0.58, title, size=29.5,
          color=(INK_DARK if dark else NAVY), bold=True, space_after=0)

    # 双色渐变强调分隔线
    line_hl = _rect(slide, ML, 1.27, 2.25, 0.055, TEAL, rounded=False)
    _fill_gradient(line_hl, "14B8A6" if dark else "0D9488", "8B5CF6" if dark else "6D28D9", angle_deg=0.0)
    _rect(slide, ML + 2.25, 1.29, CW - 2.25, 0.018,
          RGBColor(0x33, 0x4B, 0x6E) if dark else BORDER_LT, rounded=False)

    _page_number(slide, page_num, dark=dark)


def _exec_table(slide, x, y, w, h, rows: list[list[str]], col_widths: list[float],
                font_sz: float = 15.5, hdr_bg: RGBColor = NAVY,
                highlight_row: int | None = None, highlight_bg: RGBColor = SOFT_TEAL,
                highlight_fg: RGBColor = TEAL_DK, left_bold: bool = True):
    # 外层阴影托底框
    _rect(slide, x - 0.03, y - 0.03, w + 0.06, h + 0.06, WHITE, BORDER_LT, line_pt=0.8,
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
            tf.margin_left = tf.margin_right = Pt(9)
            tf.margin_top = tf.margin_bottom = Pt(4)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_ZH if (ri == 0 or ci == 0 or any('\u4e00' <= ch <= '\u9fff' for ch in val)) else FONT_NUM
            r.font.size = Pt(font_sz if ri > 0 else font_sz + 0.5)
            r.font.bold = (ri == 0) or is_hl or (ci == 0 and left_bold)
            r.font.color.rgb = WHITE if ri == 0 else (highlight_fg if is_hl else BODY_LT)


# VS Code 风格 IDE 代码卡片
_TOKEN_RE = re.compile(
    r'(#.*$|"[^"]*"|\'[^\']*\'|\b(?:class|def|return|if|else|elif|not|or|and|True|False|None|dataclass)\b|\b\d+(?:\.\d+)?\b|\b[a-zA-Z_]\w*(?=\())'
)
_KW_SET = {"class", "def", "return", "if", "else", "elif", "not", "or", "and", "True", "False", "None", "dataclass"}


def _ide_code_card(slide, x: float, y: float, w: float, h: float,
                   filename: str, badge: str, code: str,
                   highlight_lines: set[int] | None = None,
                   accent_col: RGBColor = TEAL, font_sz: float = 11.4) -> None:
    lines = code.split("\n")
    highlight_lines = highlight_lines or set()

    # 外壳带深阴影
    _rect(slide, x, y, w, h, CODE_BG, RGBColor(0x33, 0x41, 0x55), line_pt=1.2,
          rounded=True, adj=0.032, shadow=True, shadow_alpha=24, shadow_color="060E20")
    # 顶栏标题条
    _rect(slide, x, y, w, 0.46, CODE_BAR, None, rounded=True, adj=0.14)
    _rect(slide, x, y + 0.24, w, 0.22, CODE_BAR, None, rounded=False)
    # macOS 三色窗口圆点
    for di, dcol in enumerate([RGBColor(0xFF, 0x5F, 0x56), RGBColor(0xFF, 0xBD, 0x2E), RGBColor(0x27, 0xC9, 0x3F)]):
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.18 + di * 0.22), Inches(y + 0.16), Inches(0.125), Inches(0.125))
        dot.fill.solid()
        dot.fill.fore_color.rgb = dcol
        dot.line.fill.background()
    # 文件活动标签页 + 底部主题色高光边
    tab_w = min(3.45, max(2.2, len(filename) * 0.088 + 0.42))
    _rect(slide, x + 0.96, y + 0.07, tab_w, 0.39, CODE_BG, None, rounded=True, adj=0.14)
    _rect(slide, x + 0.96, y + 0.30, tab_w, 0.16, CODE_BG, None, rounded=False)
    _rect(slide, x + 0.96, y + 0.07, tab_w, 0.04, accent_col, rounded=False)
    _text(slide, x + 1.06, y + 0.12, tab_w - 0.16, 0.28, filename, size=10.5,
          color=INK_DARK, bold=True, font=FONT_MONO, valign=MSO_ANCHOR.MIDDLE, space_after=0)
    # 右侧模块胶囊
    bw = min(2.2, len(badge) * 0.14 + 0.38)
    _pill(slide, x + w - bw - 0.16, y + 0.10, bw, 0.26, badge,
          RGBColor(0x1E, 0x3A, 0x5F), TEAL_LT, size=9.8, bold=True)

    # 代码区行高精确匹配容器高度
    top_y = y + 0.58
    avail_h = h - 0.72
    row_h = min(0.275, avail_h / max(len(lines), 1))

    # 高亮重点代码行底色条
    for li in range(1, len(lines) + 1):
        if li in highlight_lines:
            ly = top_y + (li - 1) * row_h - 0.015
            _rect(slide, x + 0.06, ly, w - 0.12, row_h, CODE_LINE_HL, None, rounded=False)
            _rect(slide, x + 0.06, ly, 0.055, row_h, accent_col, None, rounded=False)

    # 左侧行号列分隔线
    _rect(slide, x + 0.56, y + 0.52, 0.012, h - 0.62, RGBColor(0x1E, 0x29, 0x3B), rounded=False)

    # 行号文本框
    tb_ln = slide.shapes.add_textbox(Inches(x + 0.10), Inches(top_y), Inches(0.40), Inches(avail_h))
    tf_ln = tb_ln.text_frame
    tf_ln.word_wrap = False
    tf_ln.margin_left = tf_ln.margin_right = tf_ln.margin_top = tf_ln.margin_bottom = Pt(0)
    # 代码正文文本框
    tb = slide.shapes.add_textbox(Inches(x + 0.68), Inches(top_y), Inches(w - 0.80), Inches(avail_h))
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
        rl.font.size = Pt(max(8.5, font_sz - 1.2))
        rl.font.color.rgb = TEAL_LT if li in highlight_lines else RGBColor(0x47, 0x55, 0x69)

        p = tf.paragraphs[0] if li == 1 else tf.add_paragraph()
        p.line_spacing = exact_pt
        p.space_after = Pt(0)
        if not line:
            r = p.add_run()
            r.text = " "
            r.font.name = FONT_MONO
            r.font.size = Pt(font_sz)
            continue
        pos = 0
        for m in _TOKEN_RE.finditer(line):
            if m.start() > pos:
                r = p.add_run()
                r.text = line[pos : m.start()]
                r.font.name = FONT_MONO
                r.font.size = Pt(font_sz)
                r.font.color.rgb = SYN_PLAIN
            tok = m.group(0)
            r = p.add_run()
            r.text = tok
            r.font.name = FONT_MONO
            r.font.size = Pt(font_sz)
            if tok.startswith("#"):
                r.font.color.rgb = SYN_CMT
            elif tok.startswith(('"', "'")):
                r.font.color.rgb = SYN_STR
            elif tok in _KW_SET:
                r.font.color.rgb = SYN_KW
                r.font.bold = True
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
            r.font.color.rgb = SYN_PLAIN


# ==================== 主流程：生成 20 页 PPT ====================

def main() -> None:
    sg = json.loads((MET / "sgbm_benchmark.json").read_text(encoding="utf-8"))
    cn = json.loads((MET / "cnn_quality_cv.json").read_text(encoding="utf-8"))
    jt = json.loads((MET / "joint_pipeline_eval.json").read_text(encoding="utf-8"))

    s0, s7, sf = sg["summary_table"][0], sg["summary_table"][1], sg["summary_table"][2]
    c6, c3, cr = cn["summary_table"][0], cn["summary_table"][1], cn["summary_table"][2]
    ts = jt["test_summary"]
    pd_rec = cn["per_degradation_recall"]
    epe_drop_pct = (s0["all15_epe"] - sf["all15_epe"]) / s0["all15_epe"] * 100.0
    fn_cases = [c for c in jt["middlebury_test_cases"] if c["accepted"] and c["condition"] != "normal"]
    fn_note = f"p = {fn_cases[0]['cnn_probability']:.3f}" if fn_cases else "无漏检"

    # ==================== 01 封面（深蓝宝石暗场 + 3D 视差地形浮雕） ====================
    sl = prs.slides.add_slide(BLANK)
    _bg(sl, "bg_slide_01.jpg")
    _pill(sl, ML, 1.48, 4.45, 0.40, "LCPG 3D MICROSCOPY · AI COURSE PROJECT",
          TEAL, WHITE, size=11.5, bold=True, font=FONT_MONO, grad=("0D9488", "6D28D9"))
    _text(sl, ML, 2.08, 7.20, 1.65, "给液晶 3D 显微系统\n配一个“图像安检员”",
          size=40, color=INK_DARK, bold=True, line_spacing=1.18, space_after=0)
    bar1 = _rect(sl, ML, 3.88, 2.10, 0.07, TEAL_LT, rounded=True, adj=0.45)
    _fill_gradient(bar1, "2DD4BF", "A78BFA", angle_deg=0.0)
    _text(sl, ML, 4.18, 6.96, 0.46, "CNN 帧质量分类 + SGBM 双目视差的联合门控方案",
          size=19.0, color=BODY_DARK, bold=True, space_after=0)
    _text(sl, ML, 4.74, 6.90, 0.42, "从“为什么要质检”讲到“代码怎么算、结果能证明什么”",
          size=15.5, color=MUTED_DARK, space_after=0)

    # 3 枚半透明深蓝玻璃技术亮点胶囊
    hero_pills = [
        (f"MinimalQualityCNN · {cn['params_6ch']:,} 参数", TEAL_LT, 2.86),
        ("StereoSGBM HH4 + LRC", SKY_LT, 2.22),
        ("三态联合质量门控", VIOLET_LT, 1.62),
    ]
    px = ML
    for ptxt, pcol, pw in hero_pills:
        _pill(sl, px, 5.56, pw, 0.40, ptxt, DARK_GLASS, pcol, size=10.8,
              bold=True, border=pcol, fill_alpha=72)
        px += pw + 0.12

    # 右侧：真实 Adirondack 视差 3D 地形浮雕（悬浮发光边框卡）
    _card(sl, 7.62, 1.24, 5.18, 4.86, fill=DARK_GLASS, border=RGBColor(0x38, 0xBD, 0xF8),
          line_pt=1.0, adj=0.05, dark=True, fill_alpha=40)
    _pic_fit(sl, ASSET / "vis_s01_hero_3d.png", 7.68, 1.32, 5.06, 4.24)
    _text(sl, 7.82, 5.62, 4.78, 0.34, "Middlebury · Adirondack 真实 3D 视差地形渲染",
          size=11.5, color=TEAL_LT, bold=True, font=FONT_ZH, align=PP_ALIGN.CENTER, space_after=0)
    _page_number(sl, 1, dark=True)

    # ==================== 02 一句话理解 ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "01 / 一句话理解", "这个系统到底干了什么？", 2, dark=False, chapter_idx=0)

    # 顶部渐变核心定义横幅
    b2 = _rect(sl, ML, 1.54, CW, 0.82, NAVY, rounded=True, adj=0.14, shadow=True, shadow_alpha=18)
    _fill_gradient(b2, "0F2942", "0D9488", angle_deg=0.0)
    _rich_text(sl, ML + 0.24, 1.58, CW - 0.48, 0.74, [
        ("一句话核心：", 17.5, TEAL_LT, True, FONT_ZH),
        ("在把左右两张显微图变成高度之前，先判断它们能不能用；不能用就拦住，能用才算视差。", 17.2, WHITE, True, FONT_ZH),
    ], align=PP_ALIGN.CENTER)

    # 中部 3 张立体流程卡（大水印 + 箭头串联）
    cards2 = [
        ("01", "先看“有没有毛病”", "CNN 对比左右图，识别欠曝、过曝、模糊、错帧、曝光失衡与串扰。", TEAL, "双目质检"),
        ("02", "再算“像素错开多少”", "SGBM 对合格图像计算视差图，并统计有效匹配像素比例。", VIOLET, "立体匹配"),
        ("03", "最后决定“能不能出深度”", "异常概率与有效视差率任一不达标，立即阻断深度输出。", CRIMSON, "联合门控"),
    ]
    cw3, gap3 = 3.74, 0.495
    for i, (num, ttl, body, col, tag) in enumerate(cards2):
        cx = ML + i * (cw3 + gap3)
        _card(sl, cx, 2.66, cw3, 2.18, accent_top=col)
        _text(sl, cx + cw3 - 1.15, 2.82, 0.94, 0.68, num, size=36, color=RGBColor(0xE2, 0xE8, 0xF0),
              bold=True, font=FONT_NUM, align=PP_ALIGN.RIGHT, space_after=0)
        _pill(sl, cx + 0.24, 2.90, 1.12, 0.30, tag, col, WHITE, size=10.5)
        _text(sl, cx + 0.24, 3.34, cw3 - 0.48, 0.42, ttl, size=18.5, color=NAVY, bold=True)
        _text(sl, cx + 0.24, 3.84, cw3 - 0.48, 0.86, body, size=13.8, color=BODY_LT, line_spacing=1.34)
        if i < 2:
            _arrow_right(sl, cx + cw3 + 0.085, 3.58, 0.325, 0.34, col)

    # 底部左文右图组合框（放行 / 拦截真实对比微条）
    _card(sl, ML, 5.10, CW, 1.66, fill=WHITE, border=TEAL, line_pt=1.3, accent_left=TEAL)
    _text(sl, ML + 0.26, 5.28, 3.92, 0.36, "形象类比：深度重建前的“安检员”", size=16.5, color=TEAL_DK, bold=True)
    _text(sl, ML + 0.26, 5.70, 3.92, 0.92,
          "坏图不进入后续深度计算，避免匹配算法把错误纹理算成“看起来正常”的假深度图。",
          size=14.5, color=BODY_LT, line_spacing=1.32)
    _pic_fit(sl, ASSET / "vis_s02_gate_strip.png", ML + 4.30, 5.20, 7.72, 1.46)

    # ==================== 03 为什么需要（光路图 + 静默出错实证） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "02 / 为什么需要", "显微镜为什么会拍出“左右眼”两张图？", 3, dark=False, chapter_idx=0)

    # 左上：LCPG 单物镜分时双视角光学原理图
    _card(sl, ML, 1.54, 6.72, 3.22, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s03_lcpg_optics.png", ML + 0.12, 1.62, 6.48, 3.06)

    # 左下：3 条紧凑编号步骤卡
    steps3 = [
        ("1", "偏振分光", "液晶偏振光栅通电切换偏振态，±1 级衍射光交替入镜。", TEAL),
        ("2", "视差形成", "同一物点在 A、B 两帧中的横向像素位置差即为视差 d。", VIOLET),
        ("3", "几何换算", "视差经标定与几何关系换算，才能还原表面相对高度。", NAVY),
    ]
    sw3, sg3 = 2.12, 0.18
    for i, (n, t, d, col) in enumerate(steps3):
        sx = ML + i * (sw3 + sg3)
        _card(sl, sx, 4.94, sw3, 1.80, accent_top=col)
        _pill(sl, sx + 0.16, 5.10, 0.44, 0.30, n, col, WHITE, size=12, font=FONT_NUM)
        _text(sl, sx + 0.68, 5.10, sw3 - 0.80, 0.30, t, size=15.0, color=NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE)
        _text(sl, sx + 0.16, 5.50, sw3 - 0.32, 1.12, d, size=13.2, color=BODY_LT, line_spacing=1.30)

    # 右栏：深海蓝渐变立体风险卡 + 真实模糊静默出错实证图
    rx, rw = ML + 6.98, CW - 6.98
    rc = _card(sl, rx, 1.54, rw, 5.20, fill=CODE_BG, border=TEAL, line_pt=1.5, dark=True, fill_alpha=96)
    _pill(sl, rx + 0.28, 1.82, 1.72, 0.32, "!  关键工程风险", CRIMSON, WHITE, size=11.5)
    _text(sl, rx + 0.28, 2.26, rw - 0.56, 0.52, "SGBM 会“静默出错”", size=24, color=INK_DARK, bold=True)
    _text(sl, rx + 0.28, 2.86, rw - 0.56, 0.92,
          "欠曝、过曝、离焦、错帧和偏振串扰会让匹配算法在错误纹理上寻找对应点。",
          size=15.0, color=BODY_DARK, line_spacing=1.34)
    _text(sl, rx + 0.28, 3.74, rw - 0.56, 0.72,
          "它通常不报错，仍吐出一张颜色连续、但数值失真的假视差图！",
          size=15.5, color=TEAL_LT, bold=True, line_spacing=1.30)
    _rect(sl, rx + 0.22, 4.54, rw - 0.44, 1.98, RGBColor(0x0C, 0x19, 0x30),
          RGBColor(0x33, 0x4B, 0x6E), line_pt=1.0, rounded=True, adj=0.05)
    _pic_fit(sl, ASSET / "vis_s03_silent_fail.png", rx + 0.28, 4.60, rw - 0.56, 1.86)

    # ==================== 04 从像素到微米（卡片 + 反比曲线） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "03 / 从像素到微米", "视差为什么不能直接当作高度？", 4, dark=False, chapter_idx=0)

    pts4 = [
        ("px", "视差单位是像素", "它仅描述同一物点在左右图中横向错开了多少像素。", SKY),
        ("≠", "不同光路尺度不同", "相同 10 px 视差在不同焦距、基线下高度完全不同。", VIOLET),
        ("μm", "工程指标需要物理单位", "槽深、台阶高度和粗糙度均要求微米或纳米量纲。", AMBER),
        ("★", "标定参数是换算尺子", "视差是原料、高度是产品，需标定参数桥接二者。", TEAL),
    ]
    for i, (ico, ttl, desc, col) in enumerate(pts4):
        py = 1.56 + i * 1.32
        _card(sl, ML, py, 6.18, 1.14, accent_left=col)
        _pill(sl, ML + 0.24, py + 0.30, 0.58, 0.54, ico, col, WHITE, size=15.5, font=FONT_NUM, adj=0.28)
        _text(sl, ML + 0.98, py + 0.16, 4.98, 0.36, ttl, size=17.0, color=NAVY, bold=True)
        _text(sl, ML + 0.98, py + 0.56, 4.98, 0.42, desc, size=13.2, color=BODY_LT, line_spacing=1.20)

    # 右上：深海蓝发光公式展示卡
    rx4, rw4 = ML + 6.48, CW - 6.48
    fc4 = _card(sl, rx4, 1.56, rw4, 2.26, fill=NAVY, border=TEAL_LT, line_pt=1.3, dark=True, fill_alpha=96)
    _fill_gradient(fc4, "0B1F3A", "134E4A", angle_deg=35.0)
    _text(sl, rx4 + 0.30, 1.76, rw4 - 0.60, 0.34, "理想针孔双目深度模型", size=14.5, color=TEAL_LT, bold=True)
    _text(sl, rx4 + 0.28, 2.22, rw4 - 0.56, 0.66, "z = f · b / (d + doffs)",
          size=25, color=WHITE, bold=True, font=FONT_MONO, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    param_pills = [("f 焦距", SKY_LT, 1.12), ("b 基线", VIOLET_LT, 1.12), ("d 视差", TEAL_LT, 1.12), ("doffs 零点偏移", AMBER_LT, 1.58)]
    ppx = rx4 + 0.26
    for txt, col, pw in param_pills:
        _pill(sl, ppx, 3.16, pw, 0.34, txt, RGBColor(0x0B, 0x19, 0x2F), col, size=11.0, border=col)
        ppx += pw + 0.11

    # 右下：反比曲线 300-DPI 科研图
    _card(sl, rx4, 4.02, rw4, 2.72, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s04_inverse_curve.png", rx4 + 0.12, 4.10, rw4 - 0.24, 2.56)

    # ==================== 05 公式怎么来（相似三角形几何图 + 三步推导） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "04 / 公式怎么来", "三步推导：为什么深度只由视差决定？", 5, dark=False, chapter_idx=0)

    _card(sl, ML, 1.56, 6.26, 4.24, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s05_triangulation.png", ML + 0.12, 1.64, 6.02, 4.08)

    # 右侧：竖线串联三步推导卡
    rx5, rw5 = ML + 6.56, CW - 6.56
    _rect(sl, rx5 + 0.44, 2.02, 0.04, 3.30, BORDER_LT, rounded=False)
    steps5 = [
        ("1", "建立坐标", "左光心在 (0, 0)，右光心在 (b, 0)；空间物点为 P = (X, Z)。", TEAL, "OL(0,0) · OR(b,0)"),
        ("2", "写出投影", "左图横坐标正比于 X/Z；右图相对右光心为 (X−b)/Z。", VIOLET, "xL/f = X/Z ,  xR/f = (X−b)/Z"),
        ("3", "左右相减", "两投影位置相减得到 d，横向坐标 X 被完全消去。", NAVY, "d = f·b/Z  →  Z = f·b/d"),
    ]
    for i, (num, name, desc, col, eq) in enumerate(steps5):
        sy = 1.56 + i * 1.46
        _card(sl, rx5, sy, rw5, 1.30, accent_left=col)
        _pill(sl, rx5 + 0.20, sy + 0.18, 0.48, 0.42, num, col, WHITE, size=18, font=FONT_NUM, adj=0.35)
        _text(sl, rx5 + 0.80, sy + 0.14, 1.85, 0.36, name, size=17.5, color=col, bold=True)
        _text(sl, rx5 + 0.80, sy + 0.50, rw5 - 1.00, 0.36, desc, size=13.2, color=BODY_LT)
        _pill(sl, rx5 + 0.80, sy + 0.88, rw5 - 1.06, 0.30, eq,
              RGBColor(0xF1, 0xF5, 0xF9), NAVY, size=11.8, font=FONT_MONO, border=col, align=PP_ALIGN.CENTER)

    # 底部玫瑰红渐变“关键结论”通栏
    bc5 = _rect(sl, ML, 6.02, CW, 0.74, CRIMSON, rounded=True, adj=0.14, shadow=True, shadow_alpha=18)
    _fill_gradient(bc5, "9F1239", "BE123C", angle_deg=0.0)
    _rich_text(sl, ML + 0.30, 6.06, CW - 0.60, 0.66, [
        ("关键结论：", 17.5, RGBColor(0xFE, 0xCD, 0xD3), True, FONT_ZH),
        ("X 在相减时消失，因此视差主要由深度 Z 决定，而不是由物点在画面中的左右位置决定。", 17.0, WHITE, True, FONT_ZH),
    ], align=PP_ALIGN.CENTER)

    # ==================== 06 不能忽略的前提（对比光路图 + 项目定位） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "05 / 不能忽略的前提", "公式成立，不等于微米精度已经成立", 6, dark=False, chapter_idx=0)

    warns6 = [
        ("01", "装配误差 doffs", "来自光轴不平行与主点偏移；忽略它会导致整张深度图系统性偏移。", AMBER),
        ("02", "缩放比例同步", "若输入图像做过下采样，像素焦距 f 与 doffs 必须按缩放系数同步换算。", SKY),
        ("03", "远心光路差异", "远心显微接近平行投影，深度关系接近线性，并非针孔反比模型。", VIOLET),
        ("04", "标定与独立真值", "缺少标准台阶与已知高度件时，只能获得相对轮廓而非绝对微米误差。", CRIMSON),
    ]
    for i, (num, ttl, desc, col) in enumerate(warns6):
        wy = 1.56 + i * 1.32
        _card(sl, ML, wy, 6.26, 1.14, accent_left=col)
        _pill(sl, ML + 0.22, wy + 0.31, 0.56, 0.50, num, col, WHITE, size=14.5, font=FONT_NUM, adj=0.30)
        _text(sl, ML + 0.94, wy + 0.16, 5.06, 0.36, ttl, size=17.0, color=NAVY, bold=True)
        _text(sl, ML + 0.94, wy + 0.54, 5.06, 0.48, desc, size=13.5, color=BODY_LT, line_spacing=1.22)

    rx6, rw6 = ML + 6.56, CW - 6.56
    _card(sl, rx6, 1.56, rw6, 2.54, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s06_pinhole_vs_telecentric.png", rx6 + 0.12, 1.64, rw6 - 0.24, 2.38)

    _card(sl, rx6, 4.30, rw6, 2.44, fill=SOFT_ROSE, border=CRIMSON, line_pt=1.5, accent_top=CRIMSON)
    _pill(sl, rx6 + 0.28, 4.54, 2.24, 0.32, "当前项目的准确定位", CRIMSON, WHITE, size=11.5)
    _text(sl, rx6 + 0.28, 5.00, rw6 - 0.56, 0.78,
          "可运行、逻辑自洽、可复现的\n算法原型和流程验证。",
          size=19.0, color=RGBColor(0x88, 0x13, 0x37), bold=True, line_spacing=1.28)
    _text(sl, rx6 + 0.28, 5.92, rw6 - 0.56, 0.62,
          "真实显微绝对高度仍需标准台阶标定与独立真值验证。",
          size=14.0, color=CRIMSON, bold=True, line_spacing=1.28)

    # ==================== 07 系统全景（时间轴彻底修复孤立句号） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "06 / 系统全景", "从左右图像到“放行 / 拦截”", 7, dark=False, chapter_idx=1)

    _card(sl, ML, 1.56, 8.02, 5.18, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, FIGS / "fig01_pipeline_architecture.png", ML + 0.12, 1.66, 7.78, 4.98)

    rx7, rw7 = ML + 8.30, CW - 8.30
    _card(sl, rx7, 1.56, rw7, 5.18, fill=WHITE, border=TEAL, line_pt=1.2, accent_top=TEAL)
    _text(sl, rx7 + 0.26, 1.78, rw7 - 0.52, 0.40, "五步端到端执行", size=19.5, color=TEAL_DK, bold=True)
    # 竖向时间轴连接线
    _rect(sl, rx7 + 0.44, 2.50, 0.036, 3.60, BORDER_LT, rounded=False)
    tl7 = [
        ("1", "图像预处理", "读取双图、查尺寸并转灰度", SKY),
        ("2", "CNN 帧质检", "计算双目异常概率 p", VIOLET),
        ("3", "异常先拦截", "超阈值直接拒算并提示重采", CRIMSON),
        ("4", "SGBM 匹配", "合格帧算视差与有效率 r", AMBER),
        ("5", "合格再输出", "给出视差图、统计量与深度", TEAL),
    ]
    for i, (num, ttl, sub, col) in enumerate(tl7):
        ty = 2.34 + i * 0.84
        circ = slide_circ = sl.shapes.add_shape(MSO_SHAPE.OVAL, Inches(rx7 + 0.26), Inches(ty + 0.08), Inches(0.40), Inches(0.40))
        circ.fill.solid()
        circ.fill.fore_color.rgb = col
        circ.line.color.rgb = WHITE
        circ.line.width = Pt(1.5)
        tfc = circ.text_frame
        tfc.vertical_anchor = MSO_ANCHOR.MIDDLE
        tfc.margin_left = tfc.margin_right = tfc.margin_top = tfc.margin_bottom = Pt(0)
        pc = tfc.paragraphs[0]
        pc.alignment = PP_ALIGN.CENTER
        rc = pc.add_run()
        rc.text = num
        rc.font.name = FONT_NUM
        rc.font.size = Pt(14)
        rc.font.bold = True
        rc.font.color.rgb = WHITE
        _text(sl, rx7 + 0.80, ty + 0.01, rw7 - 0.98, 0.28, ttl, size=15.0, color=NAVY, bold=True, space_after=0)
        _text(sl, rx7 + 0.80, ty + 0.30, rw7 - 0.98, 0.28, sub, size=12.6, color=MUTED_LT, space_after=0)

    # ==================== 08 数据准备 [1]（KPI 小卡 + 细节卡片） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "07 / 数据准备", "公开数据、场景族和合成退化 [1]", 8, dark=False, chapter_idx=1)

    _card(sl, ML, 1.56, 6.94, 5.18, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, FIGS / "fig02_data_and_degradations.png", ML + 0.10, 1.64, 6.74, 5.02)

    rx8, rw8 = ML + 7.22, CW - 7.22
    # 顶部 3 枚醒目数据 KPI 瓷砖
    kpis8 = [("12", "物理场景族", TEAL), ("450", "对质检样本", VIOLET), ("6", "类合成退化", SKY)]
    kw8, kg8 = 1.54, 0.185
    for i, (val, lbl, col) in enumerate(kpis8):
        kx = rx8 + i * (kw8 + kg8)
        _card(sl, kx, 1.56, kw8, 1.06, accent_top=col)
        _text(sl, kx + 0.08, 1.70, kw8 - 0.16, 0.50, val, size=27, color=col, bold=True,
              font=FONT_NUM, align=PP_ALIGN.CENTER, space_after=0)
        _text(sl, kx + 0.08, 2.22, kw8 - 0.16, 0.30, lbl, size=12.2, color=MUTED_LT,
              bold=True, align=PP_ALIGN.CENTER, space_after=0)

    details8 = [
        ("Middlebury v3", "15 景高分辨率基准，用于定量评测。", SKY),
        ("PFM 字节序", "负 scale 示小端序，浮点禁乘 1/255。", TEAL),
        ("防泄漏划分", "同景曝光变体归同族，5 折分组 CV。", VIOLET),
        ("样本分布", "270 正常 + 180 异常（比例 1.5:1）。", AMBER),
    ]
    for i, (ttl, desc, col) in enumerate(details8):
        dy = 2.80 + i * 0.78
        _card(sl, rx8, dy, rw8, 0.66, accent_left=col, shadow=False)
        _rich_text(sl, rx8 + 0.22, dy + 0.04, rw8 - 0.32, 0.58, [
            (ttl + "：", 12.8, NAVY, True, FONT_ZH),
            (desc, 12.4, BODY_LT, False, FONT_ZH),
        ])

    _card(sl, rx8, 5.96, rw8, 0.78, fill=SOFT_ROSE, border=CRIMSON, line_pt=1.3, shadow=False, accent_left=CRIMSON)
    _text(sl, rx8 + 0.22, 6.04, rw8 - 0.36, 0.62,
          "数据边界：450 对异常标签为程序合成，不等同真实显微故障的人工标注。",
          size=13.0, color=CRIMSON, bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22)

    # ==================== 09 SGBM 模块开篇 [2][4]（深色锚点页） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "08 / SGBM 第一步", "SGBM 到底在做什么？ [2][4]", 9, dark=True, chapter_idx=2)

    pillars9 = [
        ("INPUT · 输入", "校正左右灰度图", "同一视野、尺寸一致、已完成极线校正。", SKY_LT),
        ("PROCESS · 做法", "代价聚合与平滑", "比较邻域匹配代价，4 方向动态规划约束。", VIOLET_LT),
        ("OUTPUT · 输出", "视差与有效掩膜", "不可靠位置统一置为 NaN，防止污染统计。", TEAL_LT),
        ("ADVANTAGE · 优势", "免训练且可解释", "无需标注数据，参数物理含义清晰。", EMERALD_LT),
    ]
    pw9, pg9 = 2.86, 0.258
    for i, (tag, ttl, desc, col) in enumerate(pillars9):
        px = ML + i * (pw9 + pg9)
        _card(sl, px, 1.56, pw9, 1.48, fill=DARK_GLASS, border=col, line_pt=1.1,
              accent_top=col, dark=True, fill_alpha=78)
        _text(sl, px + 0.20, 1.72, pw9 - 0.40, 0.26, tag, size=10.5, color=col, bold=True, font=FONT_MONO, space_after=0)
        _text(sl, px + 0.20, 2.02, pw9 - 0.40, 0.36, ttl, size=17.0, color=INK_DARK, bold=True, space_after=0)
        _text(sl, px + 0.20, 2.42, pw9 - 0.40, 0.54, desc, size=12.6, color=BODY_DARK, line_spacing=1.24)

    # 中部：全宽真实 5 阶段 SGBM 数据流水线可视化
    _pic_fit(sl, ASSET / "vis_s09_sgbm_flow.png", ML, 3.24, CW, 2.38)

    # 底部亮青洞察横幅
    b9 = _rect(sl, ML, 5.82, CW, 0.90, DARK_GLASS_ALT, TEAL_LT, line_pt=1.5,
               rounded=True, adj=0.14, fill_alpha=86, shadow=True, shadow_alpha=28, shadow_color="000000")
    _rich_text(sl, ML + 0.32, 5.88, CW - 0.64, 0.78, [
        ("核心定位：", 17.5, TEAL_LT, True, FONT_ZH),
        ("SGBM 不判断图像为什么坏；它只回答“在当前纹理与噪声条件下，像素对应关系是什么”。", 17.0, INK_DARK, True, FONT_ZH),
    ], align=PP_ALIGN.CENTER)

    # ==================== 10 SGBM 代码讲解 (1/4) ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "09 / SGBM 代码讲解（1/4）", "参数、图像预处理和视差搜索范围", 10, dark=False, chapter_idx=2)
    code1 = """@dataclass
class SGBMConfig:
    # 5x5 邻域；必须是不小于 3 的奇数
    block_size: int = 5
    # 最大搜索视差；必须为 16 的倍数
    num_disparities: int = 128
    disp12_max_diff: int = 1
    uniqueness_ratio: int = 10
    speckle_window_size: int = 100
    speckle_range: int = 2
    mode = cv2.STEREO_SGBM_MODE_HH4

def round_num_disparities(ndisp, width):
    val = ceil(max(ndisp, 16) / 16) * 16
    # 限制上限与图宽，避免搜索范围越界
    return max(16, min(val, 256, width - 16))"""
    _ide_code_card(sl, ML, 1.56, 7.38, 5.18, "stereo_matching_demo.py", "配置与边界", code1,
                   highlight_lines={4, 6, 11, 14, 16}, accent_col=TEAL, font_sz=11.8)

    rx10, rw10 = ML + 7.64, CW - 7.64
    _card(sl, rx10, 1.56, rw10, 2.26, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s10_sgbm_params.png", rx10 + 0.10, 1.64, rw10 - 0.20, 2.10)

    _card(sl, rx10, 4.00, rw10, 2.74, accent_top=TEAL)
    _text(sl, rx10 + 0.24, 4.18, rw10 - 0.48, 0.36, "为什么这样设参数？", size=17.5, color=NAVY, bold=True)
    pts10 = [
        ("窗口 5×5", "太小易噪，太大则边缘变粗。", TEAL),
        ("P1 / P2", "P1 管小跳变，P2 强约束大跳变。", CRIMSON),
        ("HH4 模式", "四方向半全局聚合，兼顾精与速。", VIOLET),
        ("预处理", "统一 BGR、查尺寸并转灰度。", SKY),
    ]
    for i, (k, v, col) in enumerate(pts10):
        yy = 4.62 + i * 0.50
        _pill(sl, rx10 + 0.24, yy + 0.05, 1.08, 0.28, k, col, WHITE, size=10.5)
        _text(sl, rx10 + 1.42, yy + 0.01, rw10 - 1.56, 0.38, v, size=12.6, color=BODY_LT, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # ==================== 11 SGBM 代码讲解 (2/4) ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "10 / SGBM 代码讲解（2/4）", "创建匹配器、计算视差并标记无效值", 11, dark=False, chapter_idx=2)
    code2 = """gray_l = cv2.cvtColor(l_bgr, cv2.COLOR_BGR2GRAY)
gray_r = cv2.cvtColor(r_bgr, cv2.COLOR_BGR2GRAY)

matcher = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=num_disp,
    blockSize=bs,
    P1=8 * bs * bs,
    P2=32 * bs * bs,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2,
    mode=cv2.STEREO_SGBM_MODE_HH4,
)
# OpenCV 返回定点视差，除以 16 转成浮点像素
raw = matcher.compute(gray_l, gray_r)
disparity = raw.astype(np.float32) / 16.0

# NaN、负值、越界值不参与统计与深度换算
valid = (np.isfinite(disparity)
         & (disparity > 0.0)
         & (disparity < num_disp))"""
    _ide_code_card(sl, ML, 1.56, 7.38, 5.18, "stereo_matching_demo.py", "匹配与掩膜", code2,
                   highlight_lines={8, 9, 18, 21, 22, 23}, accent_col=VIOLET, font_sz=10.5)

    rx11, rw11 = ML + 7.64, CW - 7.64
    _card(sl, rx11, 1.56, rw11, 2.26, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s11_valid_mask.png", rx11 + 0.10, 1.64, rw11 - 0.20, 2.10)

    _card(sl, rx11, 4.00, rw11, 2.74, accent_top=VIOLET)
    _text(sl, rx11 + 0.24, 4.18, rw11 - 0.48, 0.36, "这一步输出什么？", size=17.5, color=NAVY, bold=True)
    pts11 = [
        ("disparity", "浮点视差图，无效像素置 NaN。", VIOLET),
        ("valid_mask", "逐像素布尔掩膜，隔离越界点。", TEAL),
        ("valid_ratio", "有效像素占比，输入联合门控。", AMBER),
        ("统计诊断", "同步记录均值、中位数与耗时。", SKY),
    ]
    for i, (k, v, col) in enumerate(pts11):
        yy = 4.62 + i * 0.50
        _pill(sl, rx11 + 0.24, yy + 0.05, 1.24, 0.28, k, col, WHITE, size=10.2, font=FONT_MONO)
        _text(sl, rx11 + 1.58, yy + 0.01, rw11 - 1.72, 0.38, v, size=12.4, color=BODY_LT, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # ==================== 12 SGBM 代码讲解 (3/4) ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "11 / SGBM 代码讲解（3/4）", "用左右一致性和中值滤波清洗错误视差", 12, dark=False, chapter_idx=2)
    code3 = """# 交换左右图并水平翻转，计算反向视差
flip_l = np.ascontiguousarray(gray_l[:, ::-1])
flip_r = np.ascontiguousarray(gray_r[:, ::-1])
disp_r = matcher.compute(flip_r, flip_l)[:, ::-1] / 16

# 左图坐标 x 按 x - d 映射到右图采样位置
x = np.arange(w)[None, :]
tx = np.clip(np.rint(x - disparity), 0, w - 1)
sampled_r = disp_r[ys, tx]

# 双向视差差不超过 1.5 像素，才认为一致
lrc_ok = (valid & np.isfinite(sampled_r)
          & (np.abs(disparity - sampled_r) <= 1.5))

# 不一致位置置 0，再做 3x3 中值滤波去孤立噪声
clean = np.where(lrc_ok, disparity, 0).astype(np.float32)
median = cv2.medianBlur(clean, 3)
valid = lrc_ok & (median > 0)
disparity = np.where(valid, median, np.nan)"""
    _ide_code_card(sl, ML, 1.56, 7.38, 5.18, "stereo_matching_demo.py", "LRC 与中值", code3,
                   highlight_lines={4, 12, 13, 17, 19}, accent_col=EMERALD, font_sz=10.6)

    rx12, rw12 = ML + 7.64, CW - 7.64
    _card(sl, rx12, 1.56, rw12, 2.26, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s12_lrc_compare.png", rx12 + 0.10, 1.64, rw12 - 0.20, 2.10)

    _card(sl, rx12, 4.00, rw12, 2.74, accent_top=EMERALD)
    _text(sl, rx12 + 0.24, 4.16, 2.50, 0.36, "清洗收益与代价", size=17.5, color=NAVY, bold=True)
    _pill(sl, rx12 + rw12 - 1.52, 4.18, 1.28, 0.32, f"EPE -{epe_drop_pct:.0f}%", EMERALD, WHITE, size=11.5, font=FONT_NUM)
    pts12 = [
        ("双向核验", "遮挡与低纹理区最易左右失配。", SKY),
        ("孤立去噪", "3×3 中值滤波消除孤立噪点。", VIOLET),
        ("实测提升", f"EPE 由 {s0['all15_epe']:.3f} 降至 {sf['all15_epe']:.3f} px。", EMERALD),
        ("工程权衡", "双向耗时约翻倍，有效率略降。", AMBER),
    ]
    for i, (k, v, col) in enumerate(pts12):
        yy = 4.62 + i * 0.50
        _pill(sl, rx12 + 0.24, yy + 0.05, 1.08, 0.28, k, col, WHITE, size=10.5)
        _text(sl, rx12 + 1.42, yy + 0.01, rw12 - 1.56, 0.38, v, size=12.4, color=BODY_LT, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # ==================== 13 SGBM 代码讲解 (4/4) ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "12 / SGBM 代码讲解（4/4）", "把有效视差换算成深度或相对高度", 13, dark=False, chapter_idx=2)
    code4 = """def estimate_pinhole_depth(disparity, calib, scale=1.0):
    if not calib or baseline <= 0:
        return None, "缺少可靠标定参数，仅输出像素视差"

    # 图像缩放后，焦距和零点偏移按比例同步换算
    fx = float(calib["cam0"][0, 0]) * scale
    doffs = float(calib.get("doffs", 0.0)) * scale

    depth = np.full(disparity.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(disparity) & (disparity > 0.0)
    eff_d = disparity[valid] + doffs

    # 仅对有效视差位置写入深度，其余保留 NaN
    ys, xs = np.where(valid)
    depth[ys, xs] = fx * baseline / eff_d
    return depth, "针孔近似；远心绝对高度需台阶标定\""""
    _ide_code_card(sl, ML, 1.56, 7.38, 5.18, "stereo_matching_demo.py", "深度换算", code4,
                   highlight_lines={2, 3, 6, 7, 15}, accent_col=CRIMSON, font_sz=11.4)

    rx13, rw13 = ML + 7.64, CW - 7.64
    _card(sl, rx13, 1.56, rw13, 2.26, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s13_depth_preview.png", rx13 + 0.10, 1.64, rw13 - 0.20, 2.10)

    _card(sl, rx13, 4.00, rw13, 2.74, accent_top=CRIMSON)
    _text(sl, rx13 + 0.24, 4.18, rw13 - 0.48, 0.36, "输出形式与安全边界", size=17.5, color=NAVY, bold=True)
    pts13 = [
        ("NaN 保护", "与原图同尺寸，无效处严留空。", NAVY),
        ("缺失拒绝", "无标定时返回 None，禁编微米值。", CRIMSON),
        ("缩放对齐", "f 与 doffs 同步乘 scale 换算。", SKY),
        ("远心提示", "远心显微需标准台阶实测标定。", AMBER),
    ]
    for i, (k, v, col) in enumerate(pts13):
        yy = 4.62 + i * 0.50
        _pill(sl, rx13 + 0.24, yy + 0.05, 1.08, 0.28, k, col, WHITE, size=10.5)
        _text(sl, rx13 + 1.42, yy + 0.01, rw13 - 1.56, 0.38, v, size=12.4, color=BODY_LT, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # ==================== 14 SGBM 实验结果（KPI 瓷砖 + 高亮表） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "13 / SGBM 实验结果", "后处理和窗口大小分别说明什么？", 14, dark=False, chapter_idx=2)

    _card(sl, ML, 1.56, 7.18, 5.18, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, FIGS / "fig03_sgbm_benchmark.png", ML + 0.10, 1.66, 6.98, 4.98)

    rx14, rw14 = ML + 7.46, CW - 7.46
    kpis14 = [
        (f"{sf['all15_epe']:.3f}", "最优 EPE (px)", TEAL),
        (f"-{epe_drop_pct:.0f}%", "后处理降幅", EMERALD),
        (f"{sf['all15_bad3']:.2f}%", "Bad-3 坏点率", VIOLET),
    ]
    kw14, kg14 = 1.47, 0.17
    for i, (val, lbl, col) in enumerate(kpis14):
        kx = rx14 + i * (kw14 + kg14)
        _card(sl, kx, 1.56, kw14, 1.08, accent_top=col)
        _text(sl, kx + 0.06, 1.70, kw14 - 0.12, 0.50, val, size=24, color=col, bold=True,
              font=FONT_NUM, align=PP_ALIGN.CENTER, space_after=0)
        _text(sl, kx + 0.06, 2.22, kw14 - 0.12, 0.30, lbl, size=11.5, color=MUTED_LT,
              bold=True, align=PP_ALIGN.CENTER, space_after=0)

    _exec_table(sl, rx14, 2.86, rw14, 2.08, [
        ["配置", "EPE", "有效率"],
        ["默认 bs=5", f"{s0['all15_epe']:.3f} px", f"{s0['all15_valid_pct']:.1f}%"],
        ["LRC + 中值 ★", f"{sf['all15_epe']:.3f} px", f"{sf['all15_valid_pct']:.1f}%"],
        ["bs=7 大窗口", f"{s7['all15_epe']:.3f} px", f"{s7['all15_valid_pct']:.1f}%"],
    ], [2.06, 1.38, 1.31], font_sz=14.8, hdr_bg=NAVY, highlight_row=2, highlight_bg=SOFT_TEAL, highlight_fg=TEAL_DK)

    _card(sl, rx14, 5.14, rw14, 1.60, fill=SOFT_TEAL, border=TEAL, line_pt=1.3, accent_left=TEAL)
    _text(sl, rx14 + 0.24, 5.28, rw14 - 0.40, 0.34, "实验结论：窗口不是越大越好", size=16.0, color=TEAL_DK, bold=True)
    _text(sl, rx14 + 0.24, 5.66, rw14 - 0.40, 0.96,
          f"LRC+中值显著剔除错配（Bad-3 降至 {sf['all15_bad3']:.2f}%）；而 bs 从 5 增至 7 后边缘变粗、EPE 反而升至 {s7['all15_epe']:.3f} px。",
          size=13.5, color=BODY_LT, bold=True, line_spacing=1.30)

    # ==================== 15 最小 CNN [3]（3D 张量架构图 + 速览条） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "14 / 最小 CNN", "为什么必须把左右图拼在一起？ [3]", 15, dark=False, chapter_idx=3)

    _card(sl, ML, 1.56, 7.64, 3.16, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s15_cnn_arch.png", ML + 0.10, 1.64, 7.44, 3.00)

    # 左下：紧凑 5 节点层维度速览表
    _exec_table(sl, ML, 4.86, 7.64, 1.14, [
        ["输入拼接", "Conv1+BN", "Conv2+BN", "Conv3+BN", "GAP+FC"],
        ["6×128×128", "16×64×64", "32×32×32", "64×16×16", "1 (Sigmoid)"],
    ], [1.56, 1.52, 1.52, 1.52, 1.52], font_sz=12.6, hdr_bg=VIOLET)

    # 右栏：紫韵立体训练与轻量化卡
    rx15, rw15 = ML + 7.90, CW - 7.90
    _card(sl, rx15, 1.56, rw15, 4.44, accent_top=VIOLET)
    p15 = _rect(sl, rx15 + 0.24, 1.80, rw15 - 0.48, 1.00, VIOLET, rounded=True, adj=0.14)
    _fill_gradient(p15, "6D28D9", "0D9488", angle_deg=0.0)
    _text(sl, rx15 + 0.36, 1.86, rw15 - 0.72, 0.50, f"{cn['params_6ch']:,}", size=30,
          color=WHITE, bold=True, font=FONT_NUM, align=PP_ALIGN.CENTER, space_after=0)
    _text(sl, rx15 + 0.36, 2.38, rw15 - 0.72, 0.32, "可训练总参数（极轻量 CNN）",
          size=12.5, color=VIOLET_LT, bold=True, align=PP_ALIGN.CENTER, space_after=0)

    cfgs15 = [
        ("类别平衡", "pos_weight=1.5 缓解不平衡", VIOLET),
        ("优化设置", "Adam · lr=1e-3 · WD=1e-4", SKY),
        ("交叉验证", "5 折分组 CV × 3 个随机种子", TEAL),
        ("免依赖导出", f"NumPy 融合误差 {cn['numpy_export_max_prob_diff']:.2e}", EMERALD),
    ]
    for i, (k, v, col) in enumerate(cfgs15):
        cy = 3.04 + i * 0.72
        _rect(sl, rx15 + 0.24, cy, rw15 - 0.48, 0.58, RGBColor(0xF8, 0xFA, 0xFC), BORDER_LT, line_pt=0.8, rounded=True, adj=0.14)
        _rect(sl, rx15 + 0.24, cy + 0.12, 0.07, 0.34, col, rounded=False)
        _text(sl, rx15 + 0.42, cy + 0.05, 1.24, 0.48, k, size=12.8, color=NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE, space_after=0)
        _text(sl, rx15 + 1.62, cy + 0.05, rw15 - 1.98, 0.48, v, size=12.0, color=BODY_LT, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # 底部紫青渐变横幅
    b15 = _rect(sl, ML, 6.18, CW, 0.60, VIOLET, rounded=True, adj=0.16, shadow=True, shadow_alpha=16)
    _fill_gradient(b15, "5B21B6", "0D9488", angle_deg=0.0)
    _text(sl, ML + 0.24, 6.22, CW - 0.48, 0.52,
          "左右图沿通道拼接后，第一层卷积即可同步感知曝光失衡、极线错位与偏振串扰等双目关系异常。",
          size=16.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # ==================== 16 CNN 消融结果（双子图 + 亮眼胶囊 + 无孤立逗号） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "15 / CNN 消融结果", "单张图和只看视差有效率为什么不够？", 16, dark=False, chapter_idx=3)

    _card(sl, ML, 1.56, 6.72, 5.18, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, ASSET / "vis_s16_cnn_ablation.png", ML + 0.10, 1.66, 6.52, 4.98)

    rx16, rw16 = ML + 6.98, CW - 6.98
    _exec_table(sl, rx16, 1.56, rw16, 2.08, [
        ["模型", "AUC", "召回率", "F1"],
        ["6 通道双目 ★", f"{c6['roc_auc_mean']:.4f}", f"{c6['recall_mean']*100:.1f}%", f"{c6['f1_mean']:.4f}"],
        ["3 通道单目", f"{c3['roc_auc_mean']:.4f}", f"{c3['recall_mean']*100:.1f}%", f"{c3['f1_mean']:.4f}"],
        ["SGBM 有效率", f"{cr['roc_auc_mean']:.4f}", f"{cr['recall_mean']*100:.1f}%", f"{cr['f1_mean']:.4f}"],
    ], [1.98, 1.12, 1.10, 1.03], font_sz=14.0, hdr_bg=NAVY, highlight_row=1, highlight_bg=SOFT_VIOLET, highlight_fg=VIOLET)

    # 2 枚大字亮眼指标胶囊
    mis_gain = (pd_rec["misaligned"]["cnn6_recall_opt"] - pd_rec["misaligned"]["cnn3_recall_05"]) * 100.0
    exp_gain = (pd_rec["exposure_imbalance"]["cnn6_recall_opt"] - pd_rec["exposure_imbalance"]["cnn3_recall_05"]) * 100.0
    kp16 = [
        (f"+{mis_gain:.0f}%", f"错帧召回提升\n({pd_rec['misaligned']['cnn3_recall_05']*100:.0f}% → {pd_rec['misaligned']['cnn6_recall_opt']*100:.0f}%)", VIOLET),
        (f"+{exp_gain:.0f}%", f"曝光失衡提升\n({pd_rec['exposure_imbalance']['cnn3_recall_05']*100:.0f}% → {pd_rec['exposure_imbalance']['cnn6_recall_opt']*100:.0f}%)", TEAL),
    ]
    kw16 = (rw16 - 0.22) / 2.0
    for i, (big, sub, col) in enumerate(kp16):
        kx = rx16 + i * (kw16 + 0.22)
        _card(sl, kx, 3.84, kw16, 1.18, accent_top=col)
        _text(sl, kx + 0.12, 3.98, kw16 - 0.24, 0.50, big, size=27, color=col, bold=True,
              font=FONT_NUM, align=PP_ALIGN.CENTER, space_after=0)
        _text(sl, kx + 0.12, 4.46, kw16 - 0.24, 0.48, sub, size=11.5, color=BODY_LT,
              bold=True, align=PP_ALIGN.CENTER, line_spacing=1.18, space_after=0)

    _card(sl, rx16, 5.20, rw16, 1.54, fill=SOFT_TEAL, border=TEAL, line_pt=1.3, accent_left=TEAL)
    _text(sl, rx16 + 0.24, 5.34, rw16 - 0.40, 0.32, "消融核心发现", size=15.5, color=TEAL_DK, bold=True)
    _text(sl, rx16 + 0.24, 5.70, rw16 - 0.40, 0.90,
          f"错帧与曝光失衡属于“双目关系异常”，单图难以判断；总体准确率达 {c6['accuracy_mean']*100:.1f}%，显著领先单目与规则基线。",
          size=13.5, color=BODY_LT, bold=True, line_spacing=1.30)

    # ==================== 17 联合门控（深色高潮页 + 四联实证） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "16 / 联合门控", "CNN 和 SGBM 怎样共同决定是否放行？", 17, dark=True, chapter_idx=4)

    gates = [
        ("状态 A · CNN 拦截", f"p > {cn['selected_threshold']:.2f}", "存在明显质量异常，阻断深度。", ROSE_LT, "拦截重采"),
        ("状态 B · 覆盖不足", f"r < {cn['min_valid_ratio']:.2f}", "可靠匹配点过少，结果不可信。", AMBER_LT, "稀疏拒算"),
        ("状态 C · 合格放行", f"p ≤ {cn['selected_threshold']:.2f} & r ≥ {cn['min_valid_ratio']:.2f}", "输出视差图与有效率及近似深度。", EMERALD_LT, "允许输出"),
    ]
    cw17, cg17 = 3.84, 0.346
    for i, (ttl, cond, desc, col, btxt) in enumerate(gates):
        cx = ML + i * (cw17 + cg17)
        _card(sl, cx, 1.54, cw17, 1.54, fill=DARK_GLASS, border=col, line_pt=1.4,
              accent_top=col, dark=True, fill_alpha=82)
        _text(sl, cx + 0.22, 1.68, 2.38, 0.32, ttl, size=14.5, color=col, bold=True, space_after=0)
        _pill(sl, cx + cw17 - 1.12, 1.68, 0.92, 0.28, btxt, col, NAVY, size=10.2)
        _text(sl, cx + 0.22, 2.08, cw17 - 0.44, 0.42, cond,
              size=(21.5 if i < 2 else 17.5), color=INK_DARK, bold=True, font=FONT_MONO, space_after=0)
        _text(sl, cx + 0.22, 2.58, cw17 - 0.44, 0.36, desc, size=12.6, color=BODY_DARK, line_spacing=1.18)

    # 中部：真实 Pipes 四联门控实证图
    _pic_fit(sl, ASSET / "vis_s17_gate_examples.png", ML, 3.24, CW, 2.74)

    # 底部：暗琥珀阈值口径边界提示条
    _card(sl, ML, 6.12, CW, 0.68, fill=RGBColor(0x28, 0x1E, 0x0C), border=AMBER_LT, line_pt=1.3,
          dark=True, fill_alpha=88, accent_left=AMBER_LT)
    _rich_text(sl, ML + 0.22, 6.16, CW - 0.44, 0.60, [
        ("阈值口径：", 13.0, AMBER_LT, True, FONT_ZH),
        (f"CNN {cn['selected_threshold']:.2f} 来自合成验证集（精确率 ≥ 0.88 下最大 F2）；SGBM {cn['min_valid_ratio']:.2f} 为演示初值，均非真实显微标定最优值。", 12.6, INK_DARK, True, FONT_ZH),
    ], align=PP_ALIGN.CENTER)

    # ==================== 18 指标翻译成大白话（5 行视觉 KPI 仪表盘） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "17 / 指标翻译成大白话", "这些数字到底代表什么？", 18, dark=False, chapter_idx=4)

    dash_rows = [
        (f"{s0['all15_epe']:.3f} → {sf['all15_epe']:.3f} px", "SGBM 后处理", ("0D9488", "059669"),
         f"公开数据平均视差误差下降；加 LRC 与中值滤波后约降低 {epe_drop_pct:.0f}%。"),
        (f"AUC {c6['roc_auc_mean']:.4f}", "双目排序能力", ("6D28D9", "7C3AED"),
         "区分异常与正常图像对的排序能力强；不等同真实显微准确率。"),
        (f"召回率 {c6['recall_mean']*100:.1f}%", "异常拦截率", ("0284C7", "0D9488"),
         f"在合成异常样本中，大约每 100 对异常能拦住 {c6['recall_mean']*100:.0f} 对。"),
        (f"{ts['normal_accepted']}/{ts['normal_total']} 放行 · {ts['abnormal_rejected']}/{ts['abnormal_total']} 拦截", "独立测试集", ("4F46E5", "6D28D9"),
         f"正常样本零误杀，仅 1 例近阈值模糊帧漏检（{fn_note}）。"),
        ("真实显微 3 组", "实拍定性告警", ("9F1239", "BE123C"),
         "CNN 概率 >0.989、有效率 0–3.6%，全部告警重采（定性）。"),
    ]
    for i, (metric, sub, (g1, g2), plain) in enumerate(dash_rows):
        ry = 1.62 + i * 1.04
        # 左侧渐变指标胶囊
        mp = _rect(sl, ML, ry, 3.68, 0.84, NAVY, rounded=True, adj=0.16, shadow=True, shadow_alpha=15)
        _fill_gradient(mp, g1, g2, angle_deg=0.0)
        _text(sl, ML + 0.14, ry + 0.10, 3.40, 0.40, metric, size=(19.5 if len(metric) < 16 else 16.0),
              color=WHITE, bold=True, font=FONT_NUM, align=PP_ALIGN.CENTER, space_after=0)
        _text(sl, ML + 0.14, ry + 0.50, 3.40, 0.24, sub, size=11.0,
              color=RGBColor(0xE2, 0xE8, 0xF0), bold=True, align=PP_ALIGN.CENTER, space_after=0)
        # 连接箭头
        _arrow_right(sl, ML + 3.84, ry + 0.27, 0.34, 0.30, RGBColor.from_string(g1))
        # 右侧纯白阴影解读卡
        _card(sl, ML + 4.34, ry, CW - 4.34, 0.84, accent_left=RGBColor.from_string(g2))
        _text(sl, ML + 4.60, ry + 0.08, CW - 4.82, 0.68, plain, size=14.6, color=BODY_LT,
              bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22, space_after=0)

    # ==================== 19 真实显微数据（上下双色对照判定卡） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "18 / 真实显微数据", "已经验证了什么，还不能声称什么？", 19, dark=False, chapter_idx=4)

    _card(sl, ML, 1.56, 6.26, 5.18, fill=WHITE, border=BORDER_LT)
    _pic_fit(sl, FIGS / "fig06_real_micro_demo.png", ML + 0.10, 1.66, 6.06, 4.98)

    rx19, rw19 = ML + 6.56, CW - 6.56
    # 上卡：已验证（翠青）
    _card(sl, rx19, 1.56, rw19, 2.48, fill=SOFT_TEAL, border=EMERALD, line_pt=1.4, accent_top=EMERALD)
    _pill(sl, rx19 + 0.24, 1.76, 2.50, 0.34, "√  已验证 · 端到端可运行", EMERALD, WHITE, size=11.5)
    ok_items = [
        "3 组实拍样例左右帧平均像素差仅 0.78–0.89。",
        "CNN 异常概率均高于 0.989，有效率仅 0–3.6%。",
        "联合门控自动触发重采告警，验证工程链路闭环。",
    ]
    for i, t in enumerate(ok_items):
        _text(sl, rx19 + 0.28, 2.26 + i * 0.54, rw19 - 0.52, 0.44, f"•  {t}",
              size=14.4, color=RGBColor(0x06, 0x4E, 0x3B), bold=True, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # 下卡：尚不能声称（玫红）
    _card(sl, rx19, 4.26, rw19, 2.48, fill=SOFT_ROSE, border=CRIMSON, line_pt=1.4, accent_top=CRIMSON)
    _pill(sl, rx19 + 0.24, 4.46, 2.74, 0.34, "×  尚不能声称 · 结论边界", CRIMSON, WHITE, size=11.5)
    no_items = [
        "缺少人工故障标注与硬件同步采集日志。",
        "缺少标准台阶件与独立激光/干涉高度真值。",
        "当前不得宣称真实故障准确率或微米级绝对误差。",
    ]
    for i, t in enumerate(no_items):
        _text(sl, rx19 + 0.28, 4.96 + i * 0.54, rw19 - 0.52, 0.44, f"•  {t}",
              size=14.4, color=RGBColor(0x88, 0x13, 0x37), bold=True, valign=MSO_ANCHOR.MIDDLE, space_after=0)

    # ==================== 20 结论与答辩口径（深色收官页） ====================
    sl = prs.slides.add_slide(BLANK)
    _header(sl, "19 / 结论与答辩口径", "最后记住三句话", 20, dark=True, chapter_idx=4)

    concl = [
        ("01", "算法分工", "CNN 判断图像对有无明显质量异常；SGBM 在图像可用时算视差；任一环节不达标就不输出可信深度。", TEAL_LT),
        ("02", "证据边界", "公开基准与合成退化数据的指标，不能替代真实显微故障标注、光路标定和独立高度真值验证。", AMBER_LT),
        ("03", "阈值性质", f"{cn['selected_threshold']:.2f} 与 {cn['min_valid_ratio']:.2f} 分别是合成验证集选出阈值与演示初值；真实最优值须由标定数据确定。", ROSE_LT),
    ]
    for i, (num, ttl, body, col) in enumerate(concl):
        cy = 1.56 + i * 1.12
        _card(sl, ML, cy, CW, 0.94, fill=DARK_GLASS, border=col, line_pt=1.2,
              accent_left=col, dark=True, fill_alpha=82)
        _text(sl, ML + 0.28, cy + 0.14, 0.68, 0.66, num, size=26, color=col, bold=True,
              font=FONT_NUM, valign=MSO_ANCHOR.MIDDLE, space_after=0)
        _text(sl, ML + 0.98, cy + 0.14, 1.48, 0.66, ttl, size=18.5, color=col, bold=True,
              valign=MSO_ANCHOR.MIDDLE, space_after=0)
        _text(sl, ML + 2.48, cy + 0.14, CW - 2.74, 0.66, body, size=14.5, color=INK_DARK,
              bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22, space_after=0)

    # 底部双暗玻璃卡：左匿名角色分工，右参考文献 [1]-[4]
    _card(sl, ML, 5.08, 6.02, 1.72, fill=DARK_GLASS_ALT, border=TEAL_LT, line_pt=1.1,
          accent_top=TEAL_LT, dark=True, fill_alpha=80)
    _text(sl, ML + 0.26, 5.22, 5.50, 0.34, "项目角色分工（仅列职责 · 不署人名）", size=14.2, color=TEAL_LT, bold=True)
    _text(sl, ML + 0.26, 5.62, 5.50, 1.06,
          "角色 A · 数据与 SGBM：PFM 修正、12 场景族、SGBM 与 LRC\n"
          "角色 B · CNN 与门控：训练验证、消融、阈值与 NumPy 导出\n"
          "角色 C · 集成与交付：桌面端、报告、PPT、视频与隐私审计",
          size=12.4, color=BODY_DARK, bold=True, line_spacing=1.28, space_after=3)

    rx20 = ML + 6.24
    _card(sl, rx20, 5.08, CW - 6.24, 1.72, fill=DARK_GLASS_ALT, border=VIOLET_LT, line_pt=1.1,
          accent_top=VIOLET_LT, dark=True, fill_alpha=80)
    _text(sl, rx20 + 0.26, 5.22, 5.45, 0.34, "参考文献", size=14.2, color=VIOLET_LT, bold=True)
    _text(sl, rx20 + 0.26, 5.60, 5.45, 1.08,
          "[1] Scharstein D, et al. High-resolution stereo datasets. GCPR, 2014.\n"
          "[2] Hirschmüller H. Semiglobal matching. IEEE TPAMI, 2008.\n"
          "[3] Ioffe S, Szegedy C. Batch normalization. ICML, 2015.\n"
          "[4] Bradski G. The OpenCV library. Dr. Dobb's Journal, 2000.",
          size=11.6, color=BODY_DARK, line_spacing=1.20, space_after=2)

    out_ppt = PPT_DIR / "PolarStereo-Micro_汇报PPT.pptx"
    prs.save(str(out_ppt))
    dst_ppt = SUBMIT_DIR / "03_汇报PPT_PolarStereo-Micro.pptx"
    dst_ppt.write_bytes(out_ppt.read_bytes())
    print(f"[PPT 完成] {out_ppt} ({len(prs.slides)} 页, {out_ppt.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
