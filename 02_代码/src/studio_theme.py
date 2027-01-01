# -*- coding: utf-8 -*-
"""PolarStereo-Micro Studio —— 「PRISM FROST · 偏振光学毛玻璃工作台」视觉主题与精密仪器组件。

原创美学语言（区别于常规暗黑仪表盘）：
- 深午夜蓝宝石光学暗室画布（#071022 -> #0C1832）叠加动态双折射光斑（偏振紫 / 光学青 / 折射玫瑰金）；
- 真实光学磨砂玻璃面板（FrostedGlassCard）：半透明多层渐变填充 + 1px 棱镜高光顶边 + 内发光折边 + 柔光投影；
- 矢量双折射棱镜六边形徽标（prism_logo_pixmap）与悬浮毛玻璃分段导航舱（GlassSegmentedNav）；
- 精密自绘科学仪器控件：
  - `OpticalGaugeArc`：双层发光弧形表盘（实时延迟 / 帧率 / 置信度）
  - `SpectrumBarChart`：7 类故障诊断光谱概率条
  - `ProfileCurveWidget`：交互式高度剖面测量曲线仪（支持平滑滤波与 Δd 峰谷标尺）
  - `ImageViewport`：高清光学视窗（支持等比缩放、圆角裁切、悬停微光边框与标题角标）
  - `PointCloud3DCanvas`：纯 PyQt5 + NumPy 60 FPS 交互式 3D 着色点云视窗（鼠标拖拽旋转/滚轮缩放/置信度过滤，零 OpenGL 崩溃风险）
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
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)

# ----------------------------------------------------------------------------- PRISM FROST 光谱配色
BG_DEEP = QColor(7, 15, 34)           # #070F22 午夜蓝宝石
BG_MID = QColor(12, 24, 52)           # #0C1834
GLASS_TOP = QColor(255, 255, 255, 22) # 毛玻璃顶面反光层
GLASS_BOT = QColor(18, 32, 62, 168)   # 毛玻璃底面透光层
GLASS_BORDER = QColor(255, 255, 255, 36)
GLASS_HILITE = QColor(186, 230, 253, 88)

INK = QColor(248, 250, 255)           # 瓷白主字
INK2 = QColor(214, 226, 244, 235)     # 正文清晰
INK3 = QColor(148, 172, 206, 215)     # 次级标注
INK4 = QColor(108, 132, 168, 185)     # 微弱辅助

TEAL = QColor(20, 184, 166)           # #14B8A6 光学青（主强调）
TEAL_SOFT = QColor(94, 234, 212)      # #5EEAD4 冰透青
VIOLET = QColor(139, 92, 246)         # #8B5CF6 偏振紫
VIOLET_SOFT = QColor(196, 181, 253)   # #C4B5FD
ROSE_GOLD = QColor(244, 114, 182)     # #F472B6 折射玫瑰
AMBER = QColor(245, 158, 11)          # #F59E0B 警告琥珀
EMERALD = QColor(52, 211, 153)        # #34D399 翡翠放行
CRIMSON = QColor(251, 113, 133)       # #FB7185 异常拦截
SKY = QColor(56, 189, 248)            # #38BDF8 天青


def ui_font(px: int, weight: int = QFont.Normal, mono: bool = False) -> QFont:
    fams = (
        ["Cascadia Mono", "Consolas", "DejaVu Sans Mono"]
        if mono
        else ["Microsoft YaHei UI", "Microsoft YaHei", "Inter", "Segoe UI"]
    )
    f = QFont()
    f.setFamilies(fams)
    f.setPixelSize(max(9, int(px)))
    f.setWeight(weight)
    return f


def prism_logo_pixmap(size: int = 40) -> QPixmap:
    """矢量双折射光学棱镜徽标：圆角玻璃框 + 光束分色折射路径。"""
    dpr = 1.0
    try:
        app = QApplication.instance()
        if app and app.primaryScreen():
            dpr = max(1.0, float(app.primaryScreen().devicePixelRatio()))
    except Exception:
        pass
    px = max(24, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)

    rect = QRectF(px * 0.06, px * 0.06, px * 0.88, px * 0.88)
    bg = QLinearGradient(0, 0, px, px)
    bg.setColorAt(0.0, QColor(22, 42, 82, 240))
    bg.setColorAt(1.0, QColor(36, 20, 74, 240))
    p.setBrush(bg)
    edge = QLinearGradient(0, 0, px, px)
    edge.setColorAt(0.0, TEAL_SOFT)
    edge.setColorAt(0.5, VIOLET_SOFT)
    edge.setColorAt(1.0, ROSE_GOLD)
    p.setPen(QPen(QBrush(edge), max(1.6, px * 0.048)))
    p.drawRoundedRect(rect, px * 0.24, px * 0.24)

    # 内部等边棱镜三角形
    cx, cy = px * 0.50, px * 0.52
    r = px * 0.28
    tri = QPainterPath()
    tri.moveTo(cx, cy - r * 1.02)
    tri.lineTo(cx - r * 0.96, cy + r * 0.72)
    tri.lineTo(cx + r * 0.96, cy + r * 0.72)
    tri.closeSubpath()
    tri_fill = QLinearGradient(cx - r, cy - r, cx + r, cy + r)
    tri_fill.setColorAt(0.0, QColor(94, 234, 212, 85))
    tri_fill.setColorAt(1.0, QColor(139, 92, 246, 85))
    p.fillPath(tri, tri_fill)
    p.setPen(QPen(QColor(248, 250, 255, 225), max(1.4, px * 0.036), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawPath(tri)

    # 入射白光 & 正交双折射分光（青 + 玫瑰）
    p.setPen(QPen(QColor(255, 255, 255, 235), max(1.4, px * 0.034), Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(px * 0.14, cy + r * 0.14), QPointF(cx - r * 0.44, cy - r * 0.08))
    p.setPen(QPen(TEAL_SOFT, max(1.5, px * 0.036), Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(cx + r * 0.42, cy - r * 0.05), QPointF(px * 0.87, cy - r * 0.34))
    p.setPen(QPen(ROSE_GOLD, max(1.5, px * 0.036), Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(cx + r * 0.48, cy + r * 0.10), QPointF(px * 0.87, cy + r * 0.34))
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def build_global_qss() -> str:
    return """
    QWidget {
        color: #E6EEF9;
        font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Inter", sans-serif;
        font-size: 15px;
    }
    QComboBox {
        background: rgba(15, 27, 54, 195);
        border: 1px solid rgba(148, 197, 255, 62);
        border-radius: 10px;
        padding: 8px 12px;
        color: #F4F8FF;
        font-size: 15px;
        min-height: 30px;
    }
    QComboBox:hover {
        border: 1px solid rgba(94, 234, 212, 165);
        background: rgba(20, 38, 72, 220);
    }
    QComboBox::drop-down {
        border: none;
        width: 26px;
    }
    QComboBox QAbstractItemView {
        background: #0D1B36;
        border: 1px solid rgba(94, 234, 212, 120);
        selection-background-color: rgba(20, 184, 166, 130);
        color: #F8FAFF;
        font-size: 15px;
        padding: 6px;
        outline: none;
    }
    QSlider::groove:horizontal {
        height: 7px;
        background: rgba(255, 255, 255, 28);
        border-radius: 4px;
    }
    QSlider::sub-page:horizontal {
        background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #14B8A6, stop:1 #8B5CF6);
        border-radius: 4px;
    }
    QSlider::handle:horizontal {
        background: #F8FAFF;
        border: 2px solid #5EEAD4;
        width: 18px;
        height: 18px;
        margin: -6px 0;
        border-radius: 10px;
    }
    QScrollBar:vertical {
        width: 6px;
        background: transparent;
    }
    QScrollBar::handle:vertical {
        background: rgba(148, 197, 255, 70);
        border-radius: 3px;
        min-height: 24px;
    }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
    QTextEdit, QPlainTextEdit {
        background: rgba(6, 14, 30, 190);
        border: 1px solid rgba(255, 255, 255, 28);
        border-radius: 10px;
        color: #CBD5E1;
        font-family: "Cascadia Mono", "Consolas", monospace;
        font-size: 11px;
        padding: 6px;
    }
    """


class AuroraGlassCanvas(QWidget):
    """主背景画布：深蓝宝石光学暗室 + 多色偏振散射辉光 + 极微弱精密网格点阵。"""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())

        base = QLinearGradient(0, 0, w, h)
        base.setColorAt(0.0, QColor(6, 14, 32))
        base.setColorAt(0.45, QColor(11, 20, 46))
        base.setColorAt(1.0, QColor(17, 16, 44))
        p.fillRect(self.rect(), base)

        # 三处柔和偏振光斑（产生通透玻璃折射底色）
        orbs = [
            (w * 0.14, h * 0.18, max(w, h) * 0.42, QColor(20, 184, 166, 56)),
            (w * 0.84, h * 0.12, max(w, h) * 0.38, QColor(139, 92, 246, 62)),
            (w * 0.62, h * 0.88, max(w, h) * 0.46, QColor(244, 114, 182, 34)),
            (w * 0.18, h * 0.84, max(w, h) * 0.32, QColor(56, 189, 248, 36)),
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

        # 极细精密坐标点阵
        p.setPen(QPen(QColor(255, 255, 255, 13), 1.0))
        step = 36
        for x in range(18, int(w), step):
            for y in range(18, int(h), step):
                p.drawPoint(x, y)


class FrostedGlassCard(QFrame):
    """光学毛玻璃卡片：多层半透明镜面渐变 + 顶部 1px 光谱棱镜高光线 + 圆角内折射描边。"""

    def __init__(
        self,
        accent: QColor = TEAL,
        radius: int = 16,
        alpha_body: int = 158,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.accent = QColor(accent)
        self.radius = radius
        self.alpha_body = alpha_body
        self.setAttribute(Qt.WA_TranslucentBackground, True)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.8, 0.8, -0.8, -0.8)

        # 柔和玻璃主体（模拟背景散射后的磨砂渐变）
        body = QLinearGradient(r.left(), r.top(), r.right(), r.bottom())
        body.setColorAt(0.0, QColor(28, 44, 78, min(220, self.alpha_body + 24)))
        body.setColorAt(0.42, QColor(14, 24, 50, self.alpha_body))
        body.setColorAt(1.0, QColor(10, 18, 40, min(230, self.alpha_body + 36)))
        path = QPainterPath()
        path.addRoundedRect(r, self.radius, self.radius)
        p.fillPath(path, body)

        # 内部顶部镜面高光带
        sheen = QLinearGradient(r.left(), r.top(), r.left(), r.top() + min(42.0, r.height() * 0.35))
        sheen.setColorAt(0.0, QColor(255, 255, 255, 28))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.fillPath(path, sheen)

        # 外圈磨砂玻璃描边
        border_grad = QLinearGradient(r.left(), r.top(), r.right(), r.bottom())
        border_grad.setColorAt(0.0, QColor(255, 255, 255, 76))
        border_grad.setColorAt(0.5, QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 66))
        border_grad.setColorAt(1.0, QColor(255, 255, 255, 24))
        p.setPen(QPen(QBrush(border_grad), 1.15))
        p.drawPath(path)

        # 顶部精致强调光线
        glow_pen = QLinearGradient(r.left() + 18, r.top(), r.left() + min(150.0, r.width() * 0.6), r.top())
        glow_pen.setColorAt(0.0, QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 0))
        glow_pen.setColorAt(0.35, QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 220))
        glow_pen.setColorAt(1.0, QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 0))
        p.setPen(QPen(QBrush(glow_pen), 2.1))
        p.drawLine(QPointF(r.left() + 18, r.top() + 0.6), QPointF(r.left() + min(160.0, r.width() * 0.62), r.top() + 0.6))


class GlassButton(QPushButton):
    def __init__(self, text: str, accent: QColor = TEAL, primary: bool = False, parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(40)
        self.setFont(ui_font(15, QFont.Bold if primary else QFont.DemiBold))
        if primary:
            self.setStyleSheet(
                f"QPushButton {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba({accent.red()},{accent.green()},{accent.blue()},225), stop:1 rgba(139,92,246,215)); "
                "border: 1px solid rgba(255,255,255,95); border-radius: 10px; padding: 9px 16px; color: #FFFFFF; font-size: 15px; font-weight: bold; }"
                "QPushButton:hover { border: 1px solid #FFFFFF; }"
            )
        else:
            self.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,16); border: 1px solid rgba(255,255,255,44); "
                "border-radius: 10px; padding: 9px 16px; color: #E2EEFD; font-size: 15px; font-weight: 600; }"
                f"QPushButton:hover {{ background: rgba({accent.red()},{accent.green()},{accent.blue()},48); border: 1px solid rgba({accent.red()},{accent.green()},{accent.blue()},180); }}"
            )


class GlassSegmentedNav(QFrame):
    """悬浮毛玻璃分段式导航舱。"""

    tabChanged = pyqtSignal(int)

    def __init__(self, items: List[str], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._btns: List[QPushButton] = []
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 5, 6, 5)
        lay.setSpacing(6)
        for i, label in enumerate(items):
            b = QPushButton(label)
            b.setCursor(Qt.PointingHandCursor)
            b.setCheckable(True)
            b.setFont(ui_font(15, QFont.Bold))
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
                    "QPushButton { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(20,184,166,195), stop:1 rgba(139,92,246,185));"
                    "border: 1px solid rgba(255,255,255,115); border-radius: 10px; padding: 9px 18px; color: #FFFFFF; font-size: 15px; font-weight: bold; }"
                )
            else:
                b.setStyleSheet(
                    "QPushButton { background: transparent; border: 1px solid transparent; border-radius: 10px; padding: 9px 18px; color: rgba(214,226,244,225); font-size: 15px; font-weight: 600; }"
                    "QPushButton:hover { background: rgba(255,255,255,16); color: #FFFFFF; }"
                )
        if emit:
            self.tabChanged.emit(idx)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.6, 0.6, -0.6, -0.6)
        p.setBrush(QColor(15, 27, 56, 155))
        p.setPen(QPen(QColor(255, 255, 255, 42), 1.0))
        p.drawRoundedRect(r, 14, 14)


class OpticalGaugeArc(QWidget):
    """双层发光弧形表盘（实时延迟 / 吞吐 / 质量风险）。"""

    def __init__(self, label: str, unit: str, vmin: float = 0.0, vmax: float = 100.0, accent: QColor = TEAL, parent=None):
        super().__init__(parent)
        self.label = label
        self.unit = unit
        self.vmin = vmin
        self.vmax = vmax
        self.value = 0.0
        self.accent = QColor(accent)
        self.setMinimumSize(112, 86)
        self.setMaximumHeight(92)

    def set_value(self, val: float, accent: Optional[QColor] = None) -> None:
        self.value = float(val)
        if accent is not None:
            self.accent = QColor(accent)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        sz = min(w - 18, (h - 14) * 1.45)
        cx, cy = w / 2.0, h * 0.66
        r = sz * 0.45
        rect = QRectF(cx - r, cy - r, 2 * r, 2 * r)

        # 底弧
        p.setPen(QPen(QColor(255, 255, 255, 32), 6.0, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, 210 * 16, -240 * 16)

        ratio = max(0.0, min(1.0, (self.value - self.vmin) / max(self.vmax - self.vmin, 1e-6)))
        grad = QLinearGradient(rect.left(), rect.bottom(), rect.right(), rect.top())
        grad.setColorAt(0.0, self.accent)
        grad.setColorAt(1.0, VIOLET_SOFT)
        p.setPen(QPen(QBrush(grad), 6.5, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, 210 * 16, int(-240 * 16 * ratio))

        p.setPen(INK)
        p.setFont(ui_font(17, QFont.Bold, mono=True))
        val_txt = f"{self.value:.1f}" if self.vmax >= 10 else f"{self.value:.2f}"
        p.drawText(QRectF(0, cy - r * 0.56, w, 24), Qt.AlignCenter, val_txt)

        p.setPen(INK3)
        p.setFont(ui_font(10))
        p.drawText(QRectF(0, cy + 4, w, 16), Qt.AlignCenter, f"{self.label} ({self.unit})")


class SpectrumBarChart(QWidget):
    """7 类故障诊断光谱概率水平条。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: List[Tuple[str, float, QColor]] = []
        self.setMinimumHeight(132)

    def set_items(self, items: List[Tuple[str, float, QColor]]) -> None:
        self.items = items
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        if not self.items:
            return
        w, h = self.width(), self.height()
        row_h = max(16.0, (h - 6.0) / len(self.items))
        lbl_w = 66.0
        val_w = 42.0
        bar_max = max(30.0, w - lbl_w - val_w - 10.0)

        for i, (name, prob, col) in enumerate(self.items):
            y = 3.0 + i * row_h
            p.setPen(INK2)
            p.setFont(ui_font(10, QFont.Medium))
            p.drawText(QRectF(0, y, lbl_w - 6, row_h), Qt.AlignVCenter | Qt.AlignRight, name)

            track = QRectF(lbl_w, y + row_h * 0.30, bar_max, max(6.0, row_h * 0.40))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 20))
            p.drawRoundedRect(track, 4, 4)

            bw = max(2.0, bar_max * max(0.0, min(1.0, prob)))
            fill_r = QRectF(lbl_w, track.top(), bw, track.height())
            g = QLinearGradient(fill_r.left(), 0, fill_r.right(), 0)
            g.setColorAt(0.0, col)
            c2 = QColor(col).lighter(128)
            g.setColorAt(1.0, c2)
            p.setBrush(g)
            p.drawRoundedRect(fill_r, 4, 4)

            p.setPen(INK)
            p.setFont(ui_font(10, QFont.Bold, mono=True))
            p.drawText(QRectF(lbl_w + bar_max + 4, y, val_w, row_h), Qt.AlignVCenter | Qt.AlignLeft, f"{prob*100:.0f}%")


class ImageViewport(QWidget):
    """圆角光学图像视窗（支持彩色 BGR / 伪彩图像 + 顶部毛玻璃标题徽章 + 扫描线提示）。"""

    def __init__(self, title: str, accent: QColor = TEAL, parent=None):
        super().__init__(parent)
        self.title = title
        self.accent = QColor(accent)
        self._pixmap: Optional[QPixmap] = None
        self._badge: str = ""
        self._scan_y_frac: Optional[float] = None
        self.setMinimumSize(220, 165)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_bgr(self, img_bgr: np.ndarray, badge: str = "", scan_y_frac: Optional[float] = None) -> None:
        self._badge = badge
        self._scan_y_frac = scan_y_frac
        rgb = cv2.cvtColor(np.ascontiguousarray(img_bgr), cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)

        clip = QPainterPath()
        clip.addRoundedRect(r, 12, 12)
        p.setClipPath(clip)
        p.fillRect(r, QColor(8, 15, 32, 220))

        if self._pixmap is not None:
            scaled = self._pixmap.scaled(int(r.width()), int(r.height()), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            ox = r.left() + (r.width() - scaled.width()) / 2.0
            oy = r.top() + (r.height() - scaled.height()) / 2.0
            p.drawPixmap(int(ox), int(oy), scaled)
            if self._scan_y_frac is not None:
                sy = oy + scaled.height() * max(0.0, min(1.0, self._scan_y_frac))
                p.setPen(QPen(ROSE_GOLD, 2.0, Qt.DashLine))
                p.drawLine(QPointF(ox, sy), QPointF(ox + scaled.width(), sy))

        # 顶部毛玻璃标题条
        bar = QRectF(r.left() + 8, r.top() + 8, min(r.width() - 16, 300), 32)
        p.setBrush(QColor(8, 16, 36, 195))
        p.setPen(QPen(QColor(255, 255, 255, 50), 0.9))
        p.drawRoundedRect(bar, 9, 9)
        p.setBrush(self.accent)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(bar.left() + 13, bar.center().y()), 4.5, 4.5)
        p.setPen(INK)
        p.setFont(ui_font(15, QFont.Bold))
        p.drawText(QRectF(bar.left() + 24, bar.top(), bar.width() - 28, bar.height()), Qt.AlignVCenter | Qt.AlignLeft, self.title)

        if self._badge:
            b_w = max(72.0, len(self._badge) * 7.5 + 16.0)
            br = QRectF(r.right() - b_w - 8, r.top() + 8, b_w, 22)
            p.setBrush(QColor(15, 27, 56, 200))
            p.setPen(QPen(QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 145), 0.9))
            p.drawRoundedRect(br, 7, 7)
            p.setPen(INK)
            p.setFont(ui_font(10, QFont.Bold, mono=True))
            p.drawText(br, Qt.AlignCenter, self._badge)

        p.setClipping(False)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 48), 1.1))
        p.drawRoundedRect(r, 12, 12)


class ProfileCurveWidget(QWidget):
    """交互式平滑相对高度剖面曲线仪。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.profile: Optional[np.ndarray] = None
        self.title = "扫描剖面相对视差 / 高度曲线"
        self.setMinimumHeight(180)

    def set_profile(self, vals: np.ndarray, title: Optional[str] = None) -> None:
        if title:
            self.title = title
        arr = np.asarray(vals, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else 0.0)
        # 轻度高斯平滑降低视觉高频抖动
        if arr.size >= 9:
            arr = cv2.GaussianBlur(arr.reshape(1, -1), (1, 11), 2.2).ravel()
        self.profile = arr
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        ml, mr, mt, mb = 44.0, 18.0, 30.0, 28.0
        plot = QRectF(ml, mt, max(10, w - ml - mr), max(10, h - mt - mb))

        p.setPen(INK)
        p.setFont(ui_font(11, QFont.Bold))
        p.drawText(QRectF(ml, 6, w - ml - mr, 20), Qt.AlignVCenter | Qt.AlignLeft, self.title)

        p.setBrush(QColor(6, 14, 30, 150))
        p.setPen(QPen(QColor(255, 255, 255, 28), 0.9))
        p.drawRoundedRect(plot, 8, 8)

        if self.profile is None or self.profile.size < 2:
            return

        lo = float(np.min(self.profile))
        hi = float(np.max(self.profile))
        delta = hi - lo
        span = max(delta, 1.0)
        y_lo = lo - span * 0.14
        y_hi = hi + span * 0.18

        # 网格线
        p.setPen(QPen(QColor(255, 255, 255, 20), 0.7, Qt.DashLine))
        p.setFont(ui_font(9, mono=True))
        for k in range(5):
            fy = plot.top() + plot.height() * k / 4.0
            p.drawLine(QPointF(plot.left(), fy), QPointF(plot.right(), fy))
            v = y_hi - (y_hi - y_lo) * k / 4.0
            p.setPen(INK3)
            p.drawText(QRectF(2, fy - 8, ml - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:.1f}")
            p.setPen(QPen(QColor(255, 255, 255, 20), 0.7, Qt.DashLine))

        # 曲线与渐变填充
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
        fg.setColorAt(0.0, QColor(20, 184, 166, 108))
        fg.setColorAt(1.0, QColor(139, 92, 246, 8))
        p.fillPath(fill_path, fg)

        lg = QLinearGradient(plot.left(), 0, plot.right(), 0)
        lg.setColorAt(0.0, TEAL_SOFT)
        lg.setColorAt(0.5, SKY)
        lg.setColorAt(1.0, VIOLET_SOFT)
        p.setPen(QPen(QBrush(lg), 2.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(line_path)

        # 峰谷高度差角标
        badge_txt = f"Δd = {delta:.2f} px  |  Min {lo:.1f}  |  Max {hi:.1f}"
        p.setPen(TEAL_SOFT)
        p.setFont(ui_font(10, QFont.Bold, mono=True))
        p.drawText(QRectF(ml, plot.bottom() + 4, plot.width(), 18), Qt.AlignRight | Qt.AlignVCenter, badge_txt)
        p.setPen(INK3)
        p.setFont(ui_font(9))
        p.drawText(QRectF(ml, plot.bottom() + 4, 180, 18), Qt.AlignLeft | Qt.AlignVCenter, "横向像素位置 (px)")


class PointCloud3DCanvas(QWidget):
    """纯 PyQt5 + NumPy 实时交互 3D 点云视窗（无 OpenGL 依赖，支持拖拽旋转/滚轮缩放/置信度过滤）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.yaw = -0.45
        self.pitch = 0.42
        self.zoom = 1.25
        self.z_scale = 1.45
        self.conf_thresh = 0.05
        self._pts = np.zeros((0, 3), dtype=np.float32)
        self._colors = np.zeros((0, 3), dtype=np.uint8)
        self._confs = np.zeros((0,), dtype=np.float32)
        self._last_pos = None
        self.setMinimumSize(460, 360)
        self.setCursor(Qt.OpenHandCursor)

    def load_disparity_cloud(
        self, disp: np.ndarray, conf: np.ndarray, rgb: Optional[np.ndarray] = None, stride: int = 5
    ) -> None:
        h, w = disp.shape
        d_s = disp[::stride, ::stride]
        c_s = conf[::stride, ::stride]
        ys, xs = np.mgrid[0:d_s.shape[0], 0:d_s.shape[1]]
        valid = np.isfinite(d_s) & (d_s > 0.0)
        if not np.any(valid):
            self._pts = np.zeros((0, 3), dtype=np.float32)
            self._colors = np.zeros((0, 3), dtype=np.uint8)
            self._confs = np.zeros((0,), dtype=np.float32)
            self.update()
            return

        xn = (xs - d_s.shape[1] / 2.0) / max(d_s.shape[1] / 2.0, 1.0)
        yn = (ys - d_s.shape[0] / 2.0) / max(d_s.shape[0] / 2.0, 1.0)
        lo, hi = np.percentile(d_s[valid], [2, 98])
        zn = np.clip((d_s - lo) / max(hi - lo, 1.0), 0.0, 1.0) - 0.5

        pts = np.stack([xn[valid], yn[valid], zn[valid]], axis=1).astype(np.float32)
        confs = c_s[valid].astype(np.float32)

        # 使用 TURBO 伪彩表达相对深度高度，视觉极具科研美感
        d_u8 = (np.clip((d_s[valid] - lo) / max(hi - lo, 1.0), 0.0, 1.0) * 255).astype(np.uint8)
        col_bgr = cv2.applyColorMap(d_u8.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
        col_rgb = col_bgr[:, ::-1]

        self._pts = pts
        self._colors = col_rgb
        self._confs = confs
        self.update()

    def set_conf_thresh(self, thr: float) -> None:
        self.conf_thresh = float(thr)
        self.update()

    def set_z_scale(self, zs: float) -> None:
        self.z_scale = float(zs)
        self.update()

    def reset_view(self, yaw: float = -0.45, pitch: float = 0.42, zoom: float = 1.15) -> None:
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
        """离线渲染高质感 3D 点云缓冲帧（供界面显示与 GIF 演示导出共用）。"""
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        # 优雅深蓝宝石径向渐变背景
        ys, xs = np.mgrid[0:out_h, 0:out_w]
        dist = np.sqrt(((xs - out_w * 0.5) / (out_w * 0.65)) ** 2 + ((ys - out_h * 0.45) / (out_h * 0.65)) ** 2)
        vig = np.clip(1.0 - dist * 0.62, 0.25, 1.0)
        canvas[:, :, 0] = (14 * vig + 6).astype(np.uint8)
        canvas[:, :, 1] = (24 * vig + 10).astype(np.uint8)
        canvas[:, :, 2] = (54 * vig + 18).astype(np.uint8)

        if self._pts.shape[0] == 0:
            return canvas

        keep = self._confs >= self.conf_thresh
        if not np.any(keep):
            return canvas
        pts = self._pts[keep].copy()
        cols = self._colors[keep]
        pts[:, 2] *= self.z_scale

        # 旋转矩阵
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        x1 = pts[:, 0] * cy - pts[:, 2] * sy
        z1 = pts[:, 0] * sy + pts[:, 2] * cy
        y2 = pts[:, 1] * cp - z1 * sp
        z2 = pts[:, 1] * sp + z1 * cp

        # 透视投影
        cam_dist = 3.2 / self.zoom
        denom = np.maximum(0.45, cam_dist - z2)
        focal = min(out_w, out_h) * 1.18
        sx = (x1 * focal / denom + out_w * 0.50).astype(np.int32)
        sy_p = (y2 * focal / denom + out_h * 0.52).astype(np.int32)

        in_b = (sx >= 2) & (sx < out_w - 2) & (sy_p >= 2) & (sy_p < out_h - 2)
        sx, sy_p, cols, z2 = sx[in_b], sy_p[in_b], cols[in_b], z2[in_b]

        # 画家算法深度排序（从远到近）
        order = np.argsort(z2)
        sx, sy_p, cols = sx[order], sy_p[order], cols[order]
        # 绘制 3×3 致密发光点增强 3D 立体质感
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                canvas[sy_p + dy, sx + dx] = cols
        return canvas

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 14, 14)
        p.setClipPath(clip)

        rgb = self.render_frame_rgb(max(320, w), max(240, h))
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888)
        p.drawImage(self.rect(), qimg)

        # 左上状态毛玻璃徽章
        n_total = self._pts.shape[0]
        n_kept = int(np.sum(self._confs >= self.conf_thresh)) if n_total else 0
        txt = f"3D 相对高度点云  |  保留 {n_kept:,} / {n_total:,} 点  |  置信度 ≥ {self.conf_thresh:.2f}"
        bar = QRectF(14, 12, min(w - 28, 420), 26)
        p.setBrush(QColor(8, 16, 36, 185))
        p.setPen(QPen(QColor(94, 234, 212, 110), 1.0))
        p.drawRoundedRect(bar, 9, 9)
        p.setPen(INK)
        p.setFont(ui_font(11, QFont.DemiBold, mono=True))
        p.drawText(bar, Qt.AlignCenter, txt)

        # 右下交互提示
        p.setPen(INK3)
        p.setFont(ui_font(10))
        p.drawText(QRectF(w - 220, h - 26, 208, 18), Qt.AlignRight | Qt.AlignVCenter, "拖拽旋转 · 滚轮缩放 · 仅表征相对形貌")

        p.setClipping(False)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 48), 1.1))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 14, 14)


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
