# -*- coding: utf-8 -*-
"""PolarStereo-Micro Studio —— 「LCPG OPTICAL BENCH · 偏振光谱精密仪器工作台」视觉主题与自绘组件。

设计语言：
- 深蓝黑光学暗室画布（#040915 -> #09142B -> #110D2B）+ 顶部 3px 棱镜连续光谱灯带 + 四象限偏振散射辉光 + 精密坐标微点阵与角落校准准星；
- 多层光学磨砂玻璃面板（FrostedGlassCard）：渐变透光主体 + 顶部斜向折射高光 + 渐变描边 + 顶部霓虹能量条，支持动态切换主题光晕色；
- 精密自绘科学仪器控件：
  - `ChevronComboBox`：矢量锐利下拉箭头组合框，杜绝高分屏模糊与“像输入框”的观感；
  - `OpticalGaugeArc`：双层霓虹发光弧形表盘，内置白色发光阈值刻度标线与指针；
  - `TelemetryChip`：高对比度微指标胶囊块（数值 + 单位 + 语义状态灯）；
  - `DecisionBanner`：三态发光裁决横幅（翡翠放行 / 琥珀覆盖不足 / 绯红异常拦截）；
  - `DegradationChip`：Tab 2 彩色触控退化快选芯片；
  - `ImageViewport`：带四角激光取景框线、自适应标题徽章、内嵌 Turbo/Inferno 色标尺与扫描线指示的光学视窗；
  - `ProfileCurveWidget`：带峰值/谷值圆点标尺的平滑高度剖面曲线仪；
  - `PointCloud3DCanvas`：纯 PyQt5 + NumPy 实时交互式 3D 相对高度点云视窗（无 OpenGL 崩溃风险）；
  - `ResponsivePixmapView`：随窗口最大化自适应等比平滑渲染高清科研图表的画廊容器。
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QWidget,
)

# ----------------------------------------------------------------------------- 光谱精密仪器配色
BG_DEEP = QColor(4, 9, 21)             # #040915 光学暗室深渊
BG_MID = QColor(10, 21, 46)            # #0A152E 蓝宝石中层
BG_END = QColor(18, 13, 46)            # #120D2E 暗紫尾调

INK = QColor(248, 251, 255)            # 瓷白主字
INK2 = QColor(216, 229, 248, 240)      # 正文清晰
INK3 = QColor(152, 176, 212, 220)      # 次级标注
INK4 = QColor(108, 134, 172, 190)      # 微弱辅助

CYAN = QColor(6, 182, 212)             # #06B6D4 激光青
TEAL = QColor(20, 184, 166)            # #14B8A6 光学青（主强调）
TEAL_SOFT = QColor(94, 234, 212)       # #5EEAD4 冰透青
SKY = QColor(56, 189, 248)             # #38BDF8 天青
VIOLET = QColor(139, 92, 246)          # #8B5CF6 偏振紫
VIOLET_SOFT = QColor(196, 181, 253)    # #C4B5FD
MAGENTA = QColor(236, 72, 153)         # #EC4899 偏振玫红
ROSE_GOLD = QColor(244, 114, 182)      # #F472B6 折射玫瑰
AMBER = QColor(245, 158, 11)           # #F59E0B 警告琥珀
AMBER_SOFT = QColor(253, 224, 71)      # #FDE047 亮琥珀
EMERALD = QColor(52, 211, 153)         # #34D399 翡翠放行
CRIMSON = QColor(251, 113, 133)        # #FB7185 异常拦截
CRIMSON_DEEP = QColor(244, 63, 94)     # #F43F5E


def _rgba(c: QColor, alpha: Optional[int] = None) -> str:
    a = c.alpha() if alpha is None else alpha
    return f"rgba({c.red()},{c.green()},{c.blue()},{a})"


def ui_font(px: int, weight: int = QFont.Normal, mono: bool = False) -> QFont:
    fams = (
        ["Cascadia Mono", "Consolas", "DejaVu Sans Mono"]
        if mono
        else ["Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI"]
    )
    f = QFont()
    f.setFamilies(fams)
    f.setPixelSize(max(10, int(px)))
    f.setWeight(weight)
    return f


def prism_logo_pixmap(size: int = 44) -> QPixmap:
    """矢量双折射光学棱镜徽标：圆角玻璃框 + 光束分色折射路径。"""
    dpr = 1.0
    try:
        app = QApplication.instance()
        if app and app.primaryScreen():
            dpr = max(1.0, float(app.primaryScreen().devicePixelRatio()))
    except Exception:
        pass
    px = max(28, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)

    rect = QRectF(px * 0.06, px * 0.06, px * 0.88, px * 0.88)
    bg = QLinearGradient(0, 0, px, px)
    bg.setColorAt(0.0, QColor(14, 34, 72, 245))
    bg.setColorAt(0.55, QColor(24, 24, 68, 245))
    bg.setColorAt(1.0, QColor(48, 16, 72, 245))
    p.setBrush(bg)
    edge = QLinearGradient(0, 0, px, px)
    edge.setColorAt(0.0, TEAL_SOFT)
    edge.setColorAt(0.5, VIOLET_SOFT)
    edge.setColorAt(1.0, ROSE_GOLD)
    p.setPen(QPen(QBrush(edge), max(1.8, px * 0.05)))
    p.drawRoundedRect(rect, px * 0.26, px * 0.26)

    cx, cy = px * 0.50, px * 0.53
    r = px * 0.28
    tri = QPainterPath()
    tri.moveTo(cx, cy - r * 1.02)
    tri.lineTo(cx - r * 0.96, cy + r * 0.72)
    tri.lineTo(cx + r * 0.96, cy + r * 0.72)
    tri.closeSubpath()
    tri_fill = QLinearGradient(cx - r, cy - r, cx + r, cy + r)
    tri_fill.setColorAt(0.0, QColor(94, 234, 212, 105))
    tri_fill.setColorAt(1.0, QColor(139, 92, 246, 105))
    p.fillPath(tri, tri_fill)
    p.setPen(QPen(QColor(250, 252, 255, 235), max(1.4, px * 0.036), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawPath(tri)

    p.setPen(QPen(QColor(255, 255, 255, 245), max(1.4, px * 0.036), Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(px * 0.13, cy + r * 0.14), QPointF(cx - r * 0.42, cy - r * 0.08))
    p.setPen(QPen(TEAL_SOFT, max(1.6, px * 0.038), Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(cx + r * 0.42, cy - r * 0.05), QPointF(px * 0.87, cy - r * 0.34))
    p.setPen(QPen(SKY, max(1.4, px * 0.034), Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(cx + r * 0.46, cy + r * 0.03), QPointF(px * 0.88, cy + r * 0.00))
    p.setPen(QPen(ROSE_GOLD, max(1.6, px * 0.038), Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(cx + r * 0.48, cy + r * 0.12), QPointF(px * 0.87, cy + r * 0.36))
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def build_global_qss() -> str:
    return """
    QWidget {
        color: #E8F1FD;
        font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", sans-serif;
        font-size: 13px;
    }
    QScrollArea {
        background: transparent;
        border: none;
    }
    QScrollArea > QWidget > QWidget {
        background: transparent;
    }
    QComboBox {
        background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 rgba(22,38,76,225), stop:1 rgba(11,22,48,232));
        border: 1px solid rgba(125, 211, 252, 74);
        border-radius: 10px;
        padding: 6px 32px 6px 12px;
        color: #F4F9FF;
        font-size: 13px;
        font-weight: 600;
    }
    QComboBox:hover {
        border: 1px solid rgba(94, 234, 212, 195);
        background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 rgba(28,50,96,238), stop:1 rgba(15,28,60,240));
    }
    QComboBox:focus {
        border: 1px solid rgba(196, 181, 253, 215);
    }
    QComboBox::drop-down {
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 28px;
        border: none;
        background: transparent;
    }
    QComboBox::down-arrow {
        image: none;
        border: none;
        width: 0px;
        height: 0px;
    }
    QComboBox QAbstractItemView {
        background: #0C1A36;
        border: 1px solid rgba(94, 234, 212, 145);
        border-radius: 8px;
        selection-background-color: rgba(20, 184, 166, 155);
        selection-color: #FFFFFF;
        color: #F2F7FF;
        font-size: 13px;
        padding: 5px;
        outline: none;
    }
    QSlider {
        background: transparent;
        height: 28px;
    }
    QSlider::groove:horizontal {
        height: 6px;
        background: rgba(255, 255, 255, 26);
        border-radius: 3px;
    }
    QSlider::sub-page:horizontal {
        background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #06B6D4, stop:0.5 #8B5CF6, stop:1 #EC4899);
        border-radius: 3px;
    }
    QSlider::handle:horizontal {
        background: qradialgradient(cx:0.45,cy:0.4,radius:0.65, stop:0 #FFFFFF, stop:0.75 #CFFAFE, stop:1 #2DD4BF);
        border: 2px solid #0F172A;
        width: 16px;
        height: 16px;
        margin: -6px 0;
        border-radius: 9px;
    }
    QSlider::handle:horizontal:hover {
        border: 2px solid #FFFFFF;
    }
    QScrollBar:vertical {
        width: 7px;
        background: transparent;
        margin: 2px 0;
    }
    QScrollBar::handle:vertical {
        background: rgba(94, 234, 212, 85);
        border-radius: 3px;
        min-height: 28px;
    }
    QScrollBar::handle:vertical:hover {
        background: rgba(94, 234, 212, 165);
    }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
    """


class ChevronComboBox(QComboBox):
    """矢量自绘下拉箭头组合框（高分屏锐利无模糊，杜绝默认无箭头问题）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedHeight(38)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(10)
        self.setCursor(Qt.PointingHandCursor)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        cx = self.width() - 16.0
        cy = self.height() / 2.0
        # 细微分隔线
        p.setPen(QPen(QColor(255, 255, 255, 34), 1.0))
        p.drawLine(QPointF(cx - 12.0, cy - 8.0), QPointF(cx - 12.0, cy + 8.0))
        # 矢量 V 形箭头
        pen = QPen(TEAL_SOFT if self.underMouse() else QColor(186, 230, 253, 215), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(pen)
        p.drawLine(QPointF(cx - 4.5, cy - 2.0), QPointF(cx, cy + 2.8))
        p.drawLine(QPointF(cx, cy + 2.8), QPointF(cx + 4.5, cy - 2.0))


class AuroraGlassCanvas(QWidget):
    """主背景画布：深蓝黑光学暗室 + 顶部连续棱镜光谱灯带 + 四象限辉光 + 干涉弧线与坐标点阵。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())

        # 深邃蓝黑暗室底色
        base = QLinearGradient(0, 0, w, h)
        base.setColorAt(0.0, BG_DEEP)
        base.setColorAt(0.48, BG_MID)
        base.setColorAt(1.0, BG_END)
        p.fillRect(self.rect(), base)

        # 四象限偏振散射辉光
        orbs = [
            (w * 0.12, h * 0.10, max(w, h) * 0.44, QColor(6, 182, 212, 54)),
            (w * 0.88, h * 0.08, max(w, h) * 0.42, QColor(139, 92, 246, 68)),
            (w * 0.72, h * 0.92, max(w, h) * 0.46, QColor(236, 72, 153, 40)),
            (w * 0.16, h * 0.86, max(w, h) * 0.36, QColor(20, 184, 166, 42)),
        ]
        for cx, cy, rad, col in orbs:
            rg = QRadialGradient(cx, cy, rad)
            rg.setColorAt(0.0, col)
            c2 = QColor(col)
            c2.setAlpha(0)
            rg.setColorAt(1.0, c2)
            p.setBrush(rg)
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(cx, cy), rad, rad)

        # 极细偏振干涉同心光弧
        p.setBrush(Qt.NoBrush)
        for idx, rr in enumerate((0.46, 0.62, 0.78)):
            rad = min(w, h) * rr
            p.setPen(QPen(QColor(94, 234, 212, 14 - idx * 3), 1.0))
            p.drawEllipse(QPointF(w * 0.86, h * 0.18), rad, rad)

        # 精密毫米坐标点阵
        p.setPen(QPen(QColor(186, 230, 253, 18), 1.2))
        step = 38
        for x in range(19, int(w), step):
            for y in range(22, int(h), step):
                p.drawPoint(x, y)

        # 四角极微弱光学基准十字准星
        p.setPen(QPen(QColor(94, 234, 212, 42), 1.0))
        for cx, cy in ((26, 26), (w - 26, 26), (26, h - 26), (w - 26, h - 26)):
            p.drawLine(QPointF(cx - 8, cy), QPointF(cx + 8, cy))
            p.drawLine(QPointF(cx, cy - 8), QPointF(cx, cy + 8))

        # 顶部 3px 连续光谱色散灯带
        spec = QLinearGradient(0, 0, w, 0)
        spec.setColorAt(0.00, CYAN)
        spec.setColorAt(0.36, VIOLET)
        spec.setColorAt(0.70, MAGENTA)
        spec.setColorAt(1.00, AMBER)
        p.fillRect(QRectF(0, 0, w, 3.0), spec)


class FrostedGlassCard(QFrame):
    """多层光学毛玻璃面板：折射渐变本体 + 斜向镜面高光 + 渐变发光描边 + 顶部能量灯条。"""

    def __init__(
        self,
        accent: QColor = TEAL,
        radius: int = 16,
        alpha_body: int = 166,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.accent = QColor(accent)
        self.radius = radius
        self.alpha_body = alpha_body
        self.setAttribute(Qt.WA_TranslucentBackground, True)

    def set_accent(self, accent: QColor) -> None:
        self.accent = QColor(accent)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.8, 0.8, -0.8, -0.8)
        path = QPainterPath()
        path.addRoundedRect(r, self.radius, self.radius)

        # 玻璃主体
        body = QLinearGradient(r.left(), r.top(), r.right(), r.bottom())
        body.setColorAt(0.00, QColor(24, 39, 76, min(228, self.alpha_body + 26)))
        body.setColorAt(0.45, QColor(12, 22, 48, self.alpha_body))
        body.setColorAt(1.00, QColor(8, 15, 36, min(236, self.alpha_body + 36)))
        p.fillPath(path, body)

        # 右上角柔和主题折射辉光
        glow = QRadialGradient(r.left() + r.width() * 0.16, r.top() + 8.0, min(r.width() * 0.72, 320.0))
        gc = QColor(self.accent)
        gc.setAlpha(34)
        glow.setColorAt(0.0, gc)
        gc0 = QColor(self.accent)
        gc0.setAlpha(0)
        glow.setColorAt(1.0, gc0)
        p.fillPath(path, glow)

        # 顶部镜面斜高光带
        sheen = QLinearGradient(r.left(), r.top(), r.left(), r.top() + min(44.0, r.height() * 0.32))
        sheen.setColorAt(0.0, QColor(255, 255, 255, 32))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.fillPath(path, sheen)

        # 渐变玻璃描边
        border_grad = QLinearGradient(r.left(), r.top(), r.right(), r.bottom())
        border_grad.setColorAt(0.0, QColor(255, 255, 255, 86))
        border_grad.setColorAt(0.45, QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 110))
        border_grad.setColorAt(1.0, QColor(255, 255, 255, 28))
        p.setPen(QPen(QBrush(border_grad), 1.2))
        p.drawPath(path)

        # 顶部高光能量线
        line_w = min(220.0, max(64.0, r.width() * 0.56))
        glow_pen = QLinearGradient(r.left() + 18, r.top(), r.left() + 18 + line_w, r.top())
        glow_pen.setColorAt(0.0, QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 0))
        glow_pen.setColorAt(0.32, QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 245))
        glow_pen.setColorAt(0.70, QColor(255, 255, 255, 190))
        glow_pen.setColorAt(1.0, QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 0))
        p.setPen(QPen(QBrush(glow_pen), 2.3))
        p.drawLine(QPointF(r.left() + 18, r.top() + 0.8), QPointF(r.left() + 18 + line_w, r.top() + 0.8))


class SectionHeading(QWidget):
    """精密仪器卡片小标题：发光竖条 + 粗体中文标题 + 可选右侧等宽英文标签。"""

    def __init__(self, title: str, tag: str = "", accent: QColor = TEAL_SOFT, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.title = title
        self.tag = tag
        self.accent = QColor(accent)
        self.setFixedHeight(24)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        # 左侧竖条
        bar = QLinearGradient(0, 3, 0, h - 3)
        bar.setColorAt(0.0, self.accent)
        bar.setColorAt(1.0, VIOLET_SOFT)
        p.setBrush(bar)
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(0, 4, 4.0, h - 8), 2.0, 2.0)

        p.setPen(INK)
        p.setFont(ui_font(15, QFont.Bold))
        p.drawText(QRectF(11, 0, w - 110, h), Qt.AlignVCenter | Qt.AlignLeft, self.title)

        if self.tag:
            p.setPen(QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 220))
            p.setFont(ui_font(10, QFont.Bold, mono=True))
            p.drawText(QRectF(0, 0, w, h), Qt.AlignVCenter | Qt.AlignRight, self.tag)


class GlassButton(QPushButton):
    def __init__(self, text: str, accent: QColor = TEAL, primary: bool = False, checkable: bool = False, parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self._accent = QColor(accent)
        self._primary = primary
        self.setCursor(Qt.PointingHandCursor)
        self.setCheckable(checkable)
        self.setFixedHeight(44 if primary else 38)
        self.setFont(ui_font(14 if primary else 13, QFont.Bold if primary else QFont.DemiBold))
        self._apply_style()

    def _apply_style(self) -> None:
        ac = self._accent
        if self._primary:
            self.setStyleSheet(
                f"QPushButton {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, "
                f"stop:0 rgba({ac.red()},{ac.green()},{ac.blue()},240), stop:0.55 rgba(139,92,246,235), stop:1 rgba(236,72,153,220)); "
                "border: 1px solid rgba(255,255,255,145); border-radius: 11px; padding: 6px 14px; color: #FFFFFF; font-size: 14px; font-weight: bold; }"
                "QPushButton:hover { border: 1.5px solid #FFFFFF; background: qlineargradient(x1:0,y1:0,x2:1,y2:0, "
                "stop:0 #22D3EE, stop:0.52 #A78BFA, stop:1 #F472B6); }"
                "QPushButton:pressed { padding-top: 8px; }"
            )
        else:
            self.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,18); border: 1px solid rgba(186,230,253,58); "
                "border-radius: 10px; padding: 5px 12px; color: #EAF2FF; font-size: 13px; font-weight: 600; }"
                f"QPushButton:hover {{ background: rgba({ac.red()},{ac.green()},{ac.blue()},56); border: 1px solid rgba({ac.red()},{ac.green()},{ac.blue()},210); color: #FFFFFF; }}"
                f"QPushButton:checked {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba({ac.red()},{ac.green()},{ac.blue()},185), stop:1 rgba(139,92,246,165)); "
                "border: 1px solid rgba(255,255,255,155); color: #FFFFFF; font-weight: bold; }"
            )


class DegradationChip(QPushButton):
    """Tab 2 专用彩色触控退化快选芯片。"""

    def __init__(self, title_cn: str, code_en: str, accent: QColor, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.title_cn = title_cn
        self.code_en = code_en
        self.accent = QColor(accent)
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(52)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        checked = self.isChecked()
        hover = self.underMouse()
        ac = self.accent

        if checked:
            bg = QLinearGradient(r.left(), r.top(), r.right(), r.bottom())
            bg.setColorAt(0.0, QColor(ac.red(), ac.green(), ac.blue(), 145))
            bg.setColorAt(1.0, QColor(24, 24, 62, 235))
            p.setBrush(bg)
            p.setPen(QPen(QColor(min(255, ac.red() + 40), min(255, ac.green() + 40), min(255, ac.blue() + 40), 235), 1.6))
        else:
            p.setBrush(QColor(18, 30, 58, 195 if hover else 155))
            p.setPen(QPen(QColor(ac.red(), ac.green(), ac.blue(), 130 if hover else 52), 1.0))
        p.drawRoundedRect(r, 11, 11)

        # 状态发光圆点
        p.setPen(Qt.NoPen)
        p.setBrush(ac if checked else QColor(ac.red(), ac.green(), ac.blue(), 185))
        p.drawEllipse(QPointF(r.left() + 14, r.top() + 18), 4.5, 4.5)

        p.setPen(INK if (checked or hover) else INK2)
        p.setFont(ui_font(13, QFont.Bold))
        p.drawText(QRectF(r.left() + 24, r.top() + 5, r.width() - 30, 24), Qt.AlignVCenter | Qt.AlignLeft, self.title_cn)

        p.setPen(QColor(255, 255, 255, 210) if checked else INK3)
        p.setFont(ui_font(10, QFont.Normal, mono=True))
        p.drawText(QRectF(r.left() + 24, r.top() + 27, r.width() - 30, 18), Qt.AlignVCenter | Qt.AlignLeft, self.code_en)


class GlassSegmentedNav(QFrame):
    """悬浮流光分段导航舱（紧凑固定高度，避免高分屏拥挤与重叠）。"""

    tabChanged = pyqtSignal(int)

    def __init__(self, items: List[str], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._btns: List[QPushButton] = []
        lay = QHBoxLayout(self)
        lay.setContentsMargins(5, 4, 5, 4)
        lay.setSpacing(5)
        for i, label in enumerate(items):
            b = QPushButton(label)
            b.setCursor(Qt.PointingHandCursor)
            b.setCheckable(True)
            b.setFixedHeight(36)
            b.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            b.setFont(ui_font(13, QFont.Bold))
            b.clicked.connect(lambda _=False, idx=i: self.set_active(idx))
            lay.addWidget(b)
            self._btns.append(b)
        self.set_active(0, emit=False)

    def set_active(self, idx: int, emit: bool = True) -> None:
        for i, b in enumerate(self._btns):
            active = i == idx
            b.setChecked(active)
            if active:
                b.setStyleSheet(
                    "QPushButton { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, "
                    "stop:0 rgba(6,182,212,235), stop:0.55 rgba(139,92,246,225), stop:1 rgba(236,72,153,195)); "
                    "border: 1px solid rgba(255,255,255,155); border-radius: 9px; padding: 0px 18px; color: #FFFFFF; font-size: 13px; font-weight: bold; }"
                )
            else:
                b.setStyleSheet(
                    "QPushButton { background: transparent; border: 1px solid transparent; border-radius: 9px; padding: 0px 18px; color: rgba(216,229,248,220); font-size: 13px; font-weight: 600; }"
                    "QPushButton:hover { background: rgba(255,255,255,20); color: #FFFFFF; }"
                )
        if emit:
            self.tabChanged.emit(idx)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.6, 0.6, -0.6, -0.6)
        p.setBrush(QColor(8, 16, 38, 195))
        p.setPen(QPen(QColor(186, 230, 253, 56), 1.0))
        p.drawRoundedRect(r, 13, 13)


class DecisionBanner(QWidget):
    """三态发光门控裁决横幅（翡翠放行 / 琥珀覆盖不足 / 绯红异常拦截）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._status = "等待运行…"
        self._sub = "请选择样本并运行联合质量门控"
        self._code = "idle"
        self._accent = TEAL
        self.setFixedHeight(62)

    def set_decision(self, code: str, status: str, sub: str) -> None:
        self._code = code
        self._status = status
        self._sub = sub
        if code == "accepted":
            self._accent = EMERALD
        elif code == "sgbm_low_valid":
            self._accent = AMBER
        else:
            self._accent = CRIMSON_DEEP
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        ac = self._accent

        bg = QLinearGradient(r.left(), r.top(), r.right(), r.bottom())
        bg.setColorAt(0.0, QColor(ac.red(), ac.green(), ac.blue(), 86))
        bg.setColorAt(0.6, QColor(ac.red(), ac.green(), ac.blue(), 34))
        bg.setColorAt(1.0, QColor(12, 20, 44, 185))
        p.setBrush(bg)
        p.setPen(QPen(QColor(ac.red(), ac.green(), ac.blue(), 215), 1.4))
        p.drawRoundedRect(r, 12, 12)

        # 左侧发光图标圆盘
        cx, cy = r.left() + 26, r.center().y()
        halo = QRadialGradient(cx, cy, 20)
        hc = QColor(ac)
        hc.setAlpha(120)
        halo.setColorAt(0.0, hc)
        hc0 = QColor(ac)
        hc0.setAlpha(0)
        halo.setColorAt(1.0, hc0)
        p.setBrush(halo)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(cx, cy), 20, 20)

        # 矢量绘制 ✓ / ! / ✕（零字体缺字风险，高分屏锐利）
        p.setBrush(ac)
        p.drawEllipse(QPointF(cx, cy), 13.5, 13.5)
        icon_pen = QPen(QColor(6, 12, 26), 2.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(icon_pen)
        p.setBrush(Qt.NoBrush)
        if self._code == "accepted":
            path_ok = QPainterPath()
            path_ok.moveTo(cx - 6.0, cy + 0.5)
            path_ok.lineTo(cx - 1.5, cy + 5.0)
            path_ok.lineTo(cx + 6.5, cy - 4.5)
            p.drawPath(path_ok)
        elif self._code == "sgbm_low_valid":
            p.drawLine(QPointF(cx, cy - 6.0), QPointF(cx, cy + 1.6))
            p.setBrush(QColor(6, 12, 26))
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(cx, cy + 5.6), 1.6, 1.6)
        else:
            p.drawLine(QPointF(cx - 4.8, cy - 4.8), QPointF(cx + 4.8, cy + 4.8))
            p.drawLine(QPointF(cx + 4.8, cy - 4.8), QPointF(cx - 4.8, cy + 4.8))

        p.setPen(INK)
        p.setFont(ui_font(14, QFont.Bold))
        p.drawText(QRectF(r.left() + 48, r.top() + 8, r.width() - 56, 24), Qt.AlignVCenter | Qt.AlignLeft, self._status)

        p.setPen(QColor(226, 238, 255, 225))
        p.setFont(ui_font(11))
        fm = QFontMetrics(p.font())
        elided = fm.elidedText(self._sub, Qt.ElideRight, max(40, int(r.width() - 56)))
        p.drawText(QRectF(r.left() + 48, r.top() + 33, r.width() - 56, 20), Qt.AlignVCenter | Qt.AlignLeft, elided)


class OpticalGaugeArc(QWidget):
    """双层发光弧形表盘（内置白色发光阈值刻度标线与精确读数）。"""

    def __init__(
        self,
        label: str,
        unit: str,
        vmin: float = 0.0,
        vmax: float = 100.0,
        accent: QColor = TEAL,
        threshold: Optional[float] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.label = label
        self.unit = unit
        self.vmin = vmin
        self.vmax = vmax
        self.value = 0.0
        self.threshold = threshold
        self.accent = QColor(accent)
        self.setMinimumSize(136, 124)
        self.setFixedHeight(124)

    def set_reading(self, val: float, accent: Optional[QColor] = None, threshold: Optional[float] = None) -> None:
        self.value = float(val)
        if accent is not None:
            self.accent = QColor(accent)
        if threshold is not None:
            self.threshold = float(threshold)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        r_box = QRectF(self.rect()).adjusted(0.8, 0.8, -0.8, -0.8)
        p.setBrush(QColor(7, 15, 34, 165))
        p.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
        p.drawRoundedRect(r_box, 12, 12)

        cx, cy = w / 2.0, h * 0.44
        rad = min(w * 0.28, h * 0.30)
        rect = QRectF(cx - rad, cy - rad, 2 * rad, 2 * rad)
        start_deg = 210.0
        span_deg = -240.0

        # 外圈刻度点
        p.setPen(QPen(QColor(255, 255, 255, 38), 1.2))
        for k in range(11):
            ang = math.radians(start_deg + span_deg * k / 10.0)
            r0, r1 = rad + 6.0, rad + (9.8 if k % 5 == 0 else 8.0)
            p.drawLine(
                QPointF(cx + math.cos(ang) * r0, cy - math.sin(ang) * r0),
                QPointF(cx + math.cos(ang) * r1, cy - math.sin(ang) * r1),
            )

        # 底弧
        p.setPen(QPen(QColor(255, 255, 255, 28), 7.0, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, int(start_deg * 16), int(span_deg * 16))

        # 进度弧光晕层 + 主弧
        ratio = max(0.0, min(1.0, (self.value - self.vmin) / max(self.vmax - self.vmin, 1e-6)))
        glow_c = QColor(self.accent)
        glow_c.setAlpha(68)
        p.setPen(QPen(glow_c, 12.0, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, int(start_deg * 16), int(span_deg * 16 * ratio))

        grad = QLinearGradient(rect.left(), rect.bottom(), rect.right(), rect.top())
        grad.setColorAt(0.0, self.accent)
        grad.setColorAt(1.0, self.accent.lighter(135))
        p.setPen(QPen(QBrush(grad), 7.0, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, int(start_deg * 16), int(span_deg * 16 * ratio))

        # 白色发光阈值刻度标线
        if self.threshold is not None:
            tr = max(0.0, min(1.0, (self.threshold - self.vmin) / max(self.vmax - self.vmin, 1e-6)))
            ang = math.radians(start_deg + span_deg * tr)
            p.setPen(QPen(QColor(255, 255, 255, 240), 2.4, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(
                QPointF(cx + math.cos(ang) * (rad - 6.5), cy - math.sin(ang) * (rad - 6.5)),
                QPointF(cx + math.cos(ang) * (rad + 7.0), cy - math.sin(ang) * (rad + 7.0)),
            )

        # 中心数字
        p.setPen(INK)
        p.setFont(ui_font(18, QFont.Bold, mono=True))
        val_txt = f"{self.value:.1f}{self.unit}" if self.unit == "%" else f"{self.value:.3f}"
        p.drawText(QRectF(0, cy - 13, w, 24), Qt.AlignCenter, val_txt)

        # 底部标题与阈值注记（与弧底彻底分离）
        p.setPen(INK2)
        p.setFont(ui_font(11, QFont.Bold))
        p.drawText(QRectF(0, h - 36, w, 16), Qt.AlignCenter, self.label)
        if self.threshold is not None:
            thr_txt = f"阈值 {self.threshold:.0f}%" if self.unit == "%" else f"阈值 {self.threshold:.2f}"
            p.setPen(QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 230))
            p.setFont(ui_font(10, QFont.Bold, mono=True))
            p.drawText(QRectF(0, h - 19, w, 15), Qt.AlignCenter, thr_txt)


class TelemetryChip(QWidget):
    """紧凑高对比度玻璃微指标块。"""

    def __init__(self, title: str, unit: str = "", accent: QColor = TEAL_SOFT, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.title = title
        self.unit = unit
        self.value = "--"
        self.accent = QColor(accent)
        self.setFixedHeight(54)

    def set_value(self, text: str, accent: Optional[QColor] = None) -> None:
        self.value = text
        if accent is not None:
            self.accent = QColor(accent)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.8, 0.8, -0.8, -0.8)
        p.setBrush(QColor(8, 17, 38, 175))
        p.setPen(QPen(QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 74), 1.0))
        p.drawRoundedRect(r, 10, 10)

        p.setBrush(self.accent)
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(r.left() + 8, r.top() + 8, 3.0, r.height() - 16), 1.5, 1.5)

        p.setPen(INK3)
        p.setFont(ui_font(10, QFont.Bold))
        p.drawText(QRectF(r.left() + 16, r.top() + 6, r.width() - 20, 15), Qt.AlignVCenter | Qt.AlignLeft, self.title)

        p.setPen(INK)
        p.setFont(ui_font(15, QFont.Bold, mono=True))
        disp = f"{self.value} {self.unit}".strip()
        p.drawText(QRectF(r.left() + 16, r.top() + 23, r.width() - 20, 24), Qt.AlignVCenter | Qt.AlignLeft, disp)


class ImageViewport(QWidget):
    """光学级图像视窗：四角激光取景框 + 毛玻璃标题胶囊 + 可选内嵌 Turbo/Inferno 色标尺 + 扫描线。"""

    def __init__(self, title: str, accent: QColor = TEAL, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.title = title
        self.accent = QColor(accent)
        self._pixmap: Optional[QPixmap] = None
        self._badge: str = ""
        self._badge_color: QColor = QColor(accent)
        self._scan_y_frac: Optional[float] = None
        self._colorbar: Optional[Tuple[float, float, str, str]] = None  # (lo, hi, unit, cmap)
        self.setMinimumSize(210, 155)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_title(self, title: str, accent: Optional[QColor] = None) -> None:
        self.title = title
        if accent is not None:
            self.accent = QColor(accent)
        self.update()

    def set_bgr(
        self,
        img_bgr: np.ndarray,
        badge: str = "",
        badge_color: Optional[QColor] = None,
        scan_y_frac: Optional[float] = None,
        colorbar: Optional[Tuple[float, float, str, str]] = None,
    ) -> None:
        self._badge = badge
        if badge_color is not None:
            self._badge_color = QColor(badge_color)
        else:
            self._badge_color = QColor(self.accent)
        self._scan_y_frac = scan_y_frac
        self._colorbar = colorbar
        rgb = cv2.cvtColor(np.ascontiguousarray(img_bgr), cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def _draw_colorbar(self, p: QPainter, r: QRectF, lo: float, hi: float, unit: str, cmap_name: str) -> None:
        bar_h = min(r.height() - 84.0, 200.0)
        if bar_h < 68.0:
            return
        mid = (lo + hi) * 0.5
        def _fmt(v: float) -> str:
            return f"{v:.0f}" if max(abs(lo), abs(hi)) >= 100.0 else f"{v:.1f}"
        s_hi, s_mid, s_lo = _fmt(hi), _fmt(mid), _fmt(lo)

        p.setFont(ui_font(9, QFont.Bold, mono=True))
        fm = QFontMetrics(p.font())
        num_w = max(fm.horizontalAdvance(s_hi), fm.horizontalAdvance(s_mid), fm.horizontalAdvance(s_lo), 26)
        panel_w = max(56.0, float(num_w) + 27.0)
        panel = QRectF(r.right() - panel_w - 9.0, r.top() + (r.height() - bar_h) / 2.0 + 10.0, panel_w, bar_h + 30.0)
        p.setBrush(QColor(6, 13, 30, 204))
        p.setPen(QPen(QColor(255, 255, 255, 56), 0.9))
        p.drawRoundedRect(panel, 8, 8)

        grad_rect = QRectF(panel.left() + 8.0, panel.top() + 10.0, 9.0, bar_h)
        cv_cmap = cv2.COLORMAP_INFERNO if cmap_name == "inferno" else cv2.COLORMAP_TURBO
        ramp = np.linspace(255, 0, 128, dtype=np.uint8).reshape(128, 1)
        lut_rgb = cv2.cvtColor(cv2.applyColorMap(ramp, cv_cmap), cv2.COLOR_BGR2RGB)
        qi = QImage(lut_rgb.data, 1, 128, 3, QImage.Format_RGB888)
        p.drawImage(grad_rect, qi)
        p.setPen(QPen(QColor(255, 255, 255, 96), 0.7))
        p.setBrush(Qt.NoBrush)
        p.drawRect(grad_rect)

        p.setPen(INK)
        tx = grad_rect.right() + 5.0
        tw = panel.right() - tx - 4.0
        p.drawText(QRectF(tx, grad_rect.top() - 6, tw, 13), Qt.AlignLeft | Qt.AlignVCenter, s_hi)
        p.drawText(QRectF(tx, grad_rect.center().y() - 6, tw, 13), Qt.AlignLeft | Qt.AlignVCenter, s_mid)
        p.drawText(QRectF(tx, grad_rect.bottom() - 7, tw, 13), Qt.AlignLeft | Qt.AlignVCenter, s_lo)
        if unit:
            p.setPen(TEAL_SOFT)
            p.drawText(QRectF(panel.left(), grad_rect.bottom() + 4, panel.width(), 14), Qt.AlignCenter, unit)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)

        clip = QPainterPath()
        clip.addRoundedRect(r, 12, 12)
        p.setClipPath(clip)
        p.fillRect(r, QColor(5, 11, 25, 232))

        if self._pixmap is not None:
            scaled = self._pixmap.scaled(int(r.width()), int(r.height()), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            ox = r.left() + (r.width() - scaled.width()) / 2.0
            oy = r.top() + (r.height() - scaled.height()) / 2.0
            p.drawPixmap(int(ox), int(oy), scaled)

            # 扫描线叠层
            if self._scan_y_frac is not None:
                sy = oy + scaled.height() * max(0.0, min(1.0, self._scan_y_frac))
                p.setPen(QPen(ROSE_GOLD, 1.8, Qt.DashLine))
                p.drawLine(QPointF(ox, sy), QPointF(ox + scaled.width(), sy))
                p.setBrush(ROSE_GOLD)
                p.setPen(Qt.NoPen)
                p.drawEllipse(QPointF(ox + 6, sy), 3.5, 3.5)
                p.drawEllipse(QPointF(ox + scaled.width() - 6, sy), 3.5, 3.5)

        # 内嵌色标尺
        if self._colorbar is not None:
            self._draw_colorbar(p, r, *self._colorbar)

        # 顶部毛玻璃标题条（宽度自适应文字）
        p.setFont(ui_font(12, QFont.Bold))
        fm_t = QFontMetrics(p.font())
        tw = min(r.width() - 24, fm_t.horizontalAdvance(self.title) + 34)
        bar = QRectF(r.left() + 9, r.top() + 9, max(96.0, tw), 28)
        p.setBrush(QColor(6, 14, 32, 208))
        p.setPen(QPen(QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 135), 1.0))
        p.drawRoundedRect(bar, 8, 8)
        p.setBrush(self.accent)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(bar.left() + 12, bar.center().y()), 4.0, 4.0)
        p.setPen(INK)
        p.drawText(QRectF(bar.left() + 22, bar.top(), bar.width() - 26, bar.height()), Qt.AlignVCenter | Qt.AlignLeft, self.title)

        # 右上语义状态角标
        if self._badge:
            p.setFont(ui_font(11, QFont.Bold, mono=True))
            fm_b = QFontMetrics(p.font())
            bw = min(r.width() - bar.width() - 26, fm_b.horizontalAdvance(self._badge) + 20)
            if bw > 44:
                bc = self._badge_color
                br = QRectF(r.right() - bw - 9, r.top() + 9, bw, 28)
                p.setBrush(QColor(8, 17, 38, 212))
                p.setPen(QPen(QColor(bc.red(), bc.green(), bc.blue(), 195), 1.1))
                p.drawRoundedRect(br, 8, 8)
                p.setPen(bc.lighter(135))
                p.drawText(br, Qt.AlignCenter, self._badge)

        # 四角激光取景框线
        p.setPen(QPen(QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 165), 1.8, Qt.SolidLine, Qt.RoundCap))
        L = 13.0
        for (px, py, sx, sy) in (
            (r.left() + 3, r.top() + 3, 1, 1),
            (r.right() - 3, r.top() + 3, -1, 1),
            (r.left() + 3, r.bottom() - 3, 1, -1),
            (r.right() - 3, r.bottom() - 3, -1, -1),
        ):
            p.drawLine(QPointF(px, py), QPointF(px + sx * L, py))
            p.drawLine(QPointF(px, py), QPointF(px, py + sy * L))

        p.setClipping(False)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 44), 1.0))
        p.drawRoundedRect(r, 12, 12)


class ResponsivePixmapView(QWidget):
    """Tab 3 专用响应式高清图表容器（最大化自动放大，绝不横向溢出）。"""

    def __init__(self, pixmap: Optional[QPixmap] = None, accent: QColor = TEAL, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._pixmap = pixmap
        self.accent = QColor(accent)
        self.setMinimumHeight(290)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setBrush(QColor(248, 250, 252, 248))
        p.setPen(QPen(QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 110), 1.1))
        p.drawRoundedRect(r, 10, 10)
        if self._pixmap is None or self._pixmap.isNull():
            p.setPen(QColor(100, 116, 139))
            p.setFont(ui_font(13, QFont.Bold))
            p.drawText(r, Qt.AlignCenter, "图表尚未生成")
            return
        inner = r.adjusted(8, 8, -8, -8)
        scaled = self._pixmap.scaled(int(inner.width()), int(inner.height()), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        ox = inner.left() + (inner.width() - scaled.width()) / 2.0
        oy = inner.top() + (inner.height() - scaled.height()) / 2.0
        p.drawPixmap(int(ox), int(oy), scaled)


class ProfileCurveWidget(QWidget):
    """交互式平滑相对高度剖面曲线仪（带峰谷圆点标尺与发光曲线）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.profile: Optional[np.ndarray] = None
        self.title = "水平扫描剖面相对视差曲线"
        self.setMinimumHeight(170)

    def set_profile(self, vals: np.ndarray, title: Optional[str] = None) -> None:
        if title:
            self.title = title
        arr = np.asarray(vals, dtype=np.float32)
        if arr.size == 0 or not np.any(np.isfinite(arr)):
            self.profile = None
            self.update()
            return
        med = float(np.nanmedian(arr))
        arr = np.nan_to_num(arr, nan=med)
        if arr.size >= 9:
            arr = cv2.GaussianBlur(arr.reshape(1, -1), (1, 11), 2.2).ravel()
        self.profile = arr
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        ml, mr, mt, mb = 48.0, 18.0, 30.0, 26.0
        plot = QRectF(ml, mt, max(10.0, w - ml - mr), max(10.0, h - mt - mb))

        p.setPen(INK)
        p.setFont(ui_font(12, QFont.Bold))
        p.drawText(QRectF(ml, 6, w - ml - mr, 20), Qt.AlignVCenter | Qt.AlignLeft, self.title)

        p.setBrush(QColor(5, 12, 28, 185))
        p.setPen(QPen(QColor(94, 234, 212, 46), 1.0))
        p.drawRoundedRect(plot, 9, 9)

        if self.profile is None or self.profile.size < 2:
            p.setPen(INK3)
            p.setFont(ui_font(12))
            p.drawText(plot, Qt.AlignCenter, "当前扫描行无有效视差像素")
            return

        lo = float(np.min(self.profile))
        hi = float(np.max(self.profile))
        i_lo = int(np.argmin(self.profile))
        i_hi = int(np.argmax(self.profile))
        delta = hi - lo
        span = max(delta, 1.0)
        y_lo = lo - span * 0.16
        y_hi = hi + span * 0.20

        p.setFont(ui_font(10, mono=True))
        for k in range(5):
            fy = plot.top() + plot.height() * k / 4.0
            p.setPen(QPen(QColor(255, 255, 255, 22), 0.8, Qt.DashLine))
            p.drawLine(QPointF(plot.left(), fy), QPointF(plot.right(), fy))
            v = y_hi - (y_hi - y_lo) * k / 4.0
            p.setPen(INK3)
            p.drawText(QRectF(2, fy - 8, ml - 8, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:.1f}")

        n = self.profile.size
        line_path = QPainterPath()
        fill_path = QPainterPath()
        for i, val in enumerate(self.profile):
            px = plot.left() + plot.width() * i / (n - 1)
            py = plot.bottom() - plot.height() * (val - y_lo) / (y_hi - y_lo)
            if i == 0:
                line_path.moveTo(px, py)
                fill_path.moveTo(px, plot.bottom())
                fill_path.lineTo(px, py)
            else:
                line_path.lineTo(px, py)
                fill_path.lineTo(px, py)
        fill_path.lineTo(plot.right(), plot.bottom())
        fill_path.closeSubpath()

        fg = QLinearGradient(0, plot.top(), 0, plot.bottom())
        fg.setColorAt(0.0, QColor(6, 182, 212, 118))
        fg.setColorAt(0.6, QColor(139, 92, 246, 38))
        fg.setColorAt(1.0, QColor(236, 72, 153, 8))
        p.fillPath(fill_path, fg)

        lg = QLinearGradient(plot.left(), 0, plot.right(), 0)
        lg.setColorAt(0.0, TEAL_SOFT)
        lg.setColorAt(0.5, SKY)
        lg.setColorAt(1.0, ROSE_GOLD)
        p.setPen(QPen(QBrush(lg), 2.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(line_path)

        # 峰/谷标点
        for idx, col in ((i_hi, ROSE_GOLD), (i_lo, TEAL_SOFT)):
            px = plot.left() + plot.width() * idx / (n - 1)
            py = plot.bottom() - plot.height() * (float(self.profile[idx]) - y_lo) / (y_hi - y_lo)
            p.setBrush(col)
            p.setPen(QPen(QColor(5, 12, 28), 1.5))
            p.drawEllipse(QPointF(px, py), 4.5, 4.5)

        badge_txt = f"Δd = {delta:.2f} px  |  Min {lo:.1f}  |  Max {hi:.1f}"
        p.setPen(TEAL_SOFT)
        p.setFont(ui_font(11, QFont.Bold, mono=True))
        p.drawText(QRectF(ml, plot.bottom() + 4, plot.width(), 18), Qt.AlignRight | Qt.AlignVCenter, badge_txt)
        p.setPen(INK3)
        p.setFont(ui_font(10))
        p.drawText(QRectF(ml, plot.bottom() + 4, 180, 18), Qt.AlignLeft | Qt.AlignVCenter, "横向像素位置 (px)")


class PointCloud3DCanvas(QWidget):
    """纯 PyQt5 + NumPy 实时交互 3D 点云视窗（无 OpenGL 依赖，支持拖拽旋转与滚轮缩放）。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.yaw = -0.46
        self.pitch = 0.44
        self.zoom = 1.24
        self.z_scale = 1.45
        self._pts = np.zeros((0, 3), dtype=np.float32)
        self._colors = np.zeros((0, 3), dtype=np.uint8)
        self._last_pos = None
        self.setMinimumSize(400, 290)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.OpenHandCursor)

    def load_disparity_cloud(self, disp: np.ndarray, valid_mask: np.ndarray, stride: int = 4) -> None:
        d_s = disp[::stride, ::stride]
        m_s = valid_mask[::stride, ::stride]
        ys, xs = np.mgrid[0 : d_s.shape[0], 0 : d_s.shape[1]]
        valid = m_s & np.isfinite(d_s) & (d_s > 0.0)
        if not np.any(valid):
            self._pts = np.zeros((0, 3), dtype=np.float32)
            self._colors = np.zeros((0, 3), dtype=np.uint8)
            self.update()
            return

        xn = (xs - d_s.shape[1] / 2.0) / max(d_s.shape[1] / 2.0, 1.0)
        yn = (ys - d_s.shape[0] / 2.0) / max(d_s.shape[0] / 2.0, 1.0)
        lo, hi = np.percentile(d_s[valid], [2, 98])
        span = max(float(hi - lo), 1.0)
        zn = np.clip((d_s - lo) / span, 0.0, 1.0) - 0.5

        pts = np.stack([xn[valid], yn[valid], zn[valid]], axis=1).astype(np.float32)
        d_u8 = (np.clip((d_s[valid] - lo) / span, 0.0, 1.0) * 255).astype(np.uint8)
        col_rgb = cv2.applyColorMap(d_u8.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)[:, ::-1]
        self._pts = pts
        self._colors = col_rgb
        self.update()

    def set_z_scale(self, zs: float) -> None:
        self.z_scale = float(zs)
        self.update()

    def reset_view(self, yaw: float = -0.46, pitch: float = 0.44, zoom: float = 1.24) -> None:
        self.yaw, self.pitch, self.zoom = yaw, pitch, zoom
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._last_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:
        if self._last_pos is not None:
            dx = event.x() - self._last_pos.x()
            dy = event.y() - self._last_pos.y()
            self.yaw += dx * 0.008
            self.pitch = max(-1.35, min(1.35, self.pitch + dy * 0.008))
            self._last_pos = event.pos()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        self._last_pos = None
        self.setCursor(Qt.OpenHandCursor)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        self.zoom = max(0.55, min(2.8, self.zoom * (1.08 if delta > 0 else 0.92)))
        self.update()

    def render_frame_rgb(self, out_w: int, out_h: int) -> np.ndarray:
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        ys, xs = np.mgrid[0:out_h, 0:out_w]
        dist = np.sqrt(((xs - out_w * 0.5) / (out_w * 0.65)) ** 2 + ((ys - out_h * 0.46) / (out_h * 0.65)) ** 2)
        vig = np.clip(1.0 - dist * 0.62, 0.24, 1.0)
        canvas[:, :, 0] = (14 * vig + 5).astype(np.uint8)
        canvas[:, :, 1] = (24 * vig + 9).astype(np.uint8)
        canvas[:, :, 2] = (54 * vig + 18).astype(np.uint8)

        if self._pts.shape[0] == 0:
            return canvas

        pts = self._pts.copy()
        pts[:, 2] *= self.z_scale
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        x1 = pts[:, 0] * cy - pts[:, 2] * sy
        z1 = pts[:, 0] * sy + pts[:, 2] * cy
        y2 = pts[:, 1] * cp - z1 * sp
        z2 = pts[:, 1] * sp + z1 * cp

        cam_dist = 3.2 / self.zoom
        denom = np.maximum(0.45, cam_dist - z2)
        focal = min(out_w, out_h) * 1.18
        sx = (x1 * focal / denom + out_w * 0.50).astype(np.int32)
        sy_p = (y2 * focal / denom + out_h * 0.52).astype(np.int32)

        in_b = (sx >= 2) & (sx < out_w - 2) & (sy_p >= 2) & (sy_p < out_h - 2)
        sx, sy_p, cols, z2 = sx[in_b], sy_p[in_b], self._colors[in_b], z2[in_b]
        order = np.argsort(z2)
        sx, sy_p, cols = sx[order], sy_p[order], cols[order]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                canvas[sy_p + dy, sx + dx] = cols
        return canvas

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        clip = QPainterPath()
        clip.addRoundedRect(r, 14, 14)
        p.setClipPath(clip)

        rgb = self.render_frame_rgb(max(320, w), max(220, h))
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888)
        p.drawImage(self.rect(), qimg)

        # 左上状态胶囊
        txt = f"3D 相对高度点云  |  有效 {self._pts.shape[0]:,} 点  |  Z 拉伸 ×{self.z_scale:.2f}"
        p.setFont(ui_font(12, QFont.Bold, mono=True))
        bw = min(w - 28, QFontMetrics(p.font()).horizontalAdvance(txt) + 28)
        bar = QRectF(12, 12, max(180, bw), 28)
        p.setBrush(QColor(6, 14, 32, 200))
        p.setPen(QPen(QColor(94, 234, 212, 130), 1.0))
        p.drawRoundedRect(bar, 8, 8)
        p.setPen(INK)
        p.drawText(bar, Qt.AlignCenter, txt)

        # 右下操作提示
        p.setPen(INK2)
        p.setFont(ui_font(11))
        p.drawText(QRectF(w - 260, h - 28, 246, 20), Qt.AlignRight | Qt.AlignVCenter, "拖拽旋转 · 滚轮缩放 · 仅表征相对形貌")

        # 简易 XYZ 三轴指示
        ax_x, ax_y = 42.0, h - 38.0
        for vec, col, lbl in (
            ((22, 0), CRIMSON, "X"),
            ((0, -22), EMERALD, "Y"),
            ((-13, 13), SKY, "Z"),
        ):
            p.setPen(QPen(col, 2.0, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(ax_x, ax_y), QPointF(ax_x + vec[0], ax_y + vec[1]))
            p.setFont(ui_font(9, QFont.Bold, mono=True))
            p.drawText(QRectF(ax_x + vec[0] - 6, ax_y + vec[1] - 10, 14, 14), Qt.AlignCenter, lbl)

        p.setClipping(False)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 48), 1.1))
        p.drawRoundedRect(r, 14, 14)


def register_system_fonts() -> None:
    """显式注册 Windows 常用中文字体与等宽字体，确保离屏截图与跨环境文本清晰渲染。"""
    from pathlib import Path
    from PyQt5.QtGui import QFontDatabase
    for fp in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    ):
        if Path(fp).exists():
            QFontDatabase.addApplicationFont(fp)
