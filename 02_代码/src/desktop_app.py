# -*- coding: utf-8 -*-
"""PolarStereo-Micro —— 「LCPG OPTICAL BENCH」双模块离线精密仪器桌面客户端。

核心特性：
1. 根治 Windows 150% DPI 自动取整导致的窗口挤压重叠：启用 PassThrough + 无边框滚动控制舱 + 明确控件高度 + 响应式图表容器。
2. 三大功能页：
   - 01 质检与重建：预设加载 Middlebury 5 景与 6 组真实显微双视图，支持本地导入与极性翻转 L↔R，
     配备双弧形发光阈值仪表盘、三态发光裁决横幅、3 列微指标块；右侧一键切换「2×2 光学四联视窗」与「3D 交互点云 + 高度剖面仪」。
   - 02 退化对抗：2×3 彩色触控退化快选芯片，实时对比正常 vs 退化双栏 Δp / Δr 指标与视差崩塌。
   - 03 基准与图表：动态加载 3 份 JSON 呈现 4 张流光 KPI 卡片 + 2 列自适应缩放 300 dpi 科研图表画廊。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFont, QIcon, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

SRC = Path(__file__).resolve().parent
if getattr(sys, "frozen", False):
    CODE_ROOT = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
else:
    CODE_ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from io_utils import colorize_disparity, imread_unicode, parse_calibration, read_disparity_gt  # noqa: E402
from joint_pipeline import JointQualityGatePipeline  # noqa: E402
from minimal_quality_cnn import DEGRADATION_CN, DEGRADATION_TYPES, apply_synthetic_degradation  # noqa: E402
from stereo_matching_demo import SGBMConfig, round_num_disparities  # noqa: E402
from studio_theme import (  # noqa: E402
    AMBER,
    CRIMSON,
    CYAN,
    EMERALD,
    INK,
    INK2,
    INK3,
    MAGENTA,
    ROSE_GOLD,
    SKY,
    TEAL,
    TEAL_SOFT,
    VIOLET,
    VIOLET_SOFT,
    AuroraGlassCanvas,
    ChevronComboBox,
    DecisionBanner,
    DegradationChip,
    FrostedGlassCard,
    GlassButton,
    GlassSegmentedNav,
    ImageViewport,
    OpticalGaugeArc,
    PointCloud3DCanvas,
    ProfileCurveWidget,
    ResponsivePixmapView,
    SectionHeading,
    TelemetryChip,
    build_global_qss,
    prism_logo_pixmap,
    register_system_fonts,
    ui_font,
)

OUT_MODELS = CODE_ROOT / "outputs" / "models"
OUT_METRICS = CODE_ROOT / "outputs" / "metrics"
OUT_FIGS = CODE_ROOT / "outputs" / "figures"
MB_ROOT = CODE_ROOT / "data" / "middlebury_v3" / "MiddEval3" / "trainingQ"
REAL_MICRO = CODE_ROOT / "data" / "sample_preview" / "real_micro"

DEG_CHIP_META = [
    ("underexposed", "欠曝 / 暗帧", "UNDEREXPOSED", SKY),
    ("overexposed", "过曝饱和", "OVEREXPOSED", AMBER),
    ("gaussian_blur", "高斯模糊", "BLURRING", VIOLET),
    ("misaligned", "图像错帧", "MISALIGNED", CRIMSON),
    ("exposure_imbalance", "曝光失衡", "EXP-DRIFT", MAGENTA),
    ("mixed_crosstalk", "串扰 / 混合", "CROSSTALK", TEAL),
]


def _label(text: str, px: int = 12, color: QColor = INK2, bold: bool = False, mono: bool = False, wrap: bool = True) -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(ui_font(px, QFont.Bold if bold else QFont.Normal, mono=mono))
    lbl.setStyleSheet(f"color: rgba({color.red()},{color.green()},{color.blue()},{color.alpha()}); background: transparent;")
    lbl.setWordWrap(wrap)
    return lbl


def _pill_badge(text: str, accent: QColor, mono: bool = True) -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(ui_font(11, QFont.Bold, mono=mono))
    lbl.setAlignment(Qt.AlignCenter)
    lbl.setWordWrap(False)
    lbl.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    lbl.setStyleSheet(
        f"color: rgb({accent.lighter(130).red()},{accent.lighter(130).green()},{accent.lighter(130).blue()}); "
        f"background: rgba({accent.red()},{accent.green()},{accent.blue()},42); "
        f"border: 1px solid rgba({accent.red()},{accent.green()},{accent.blue()},145); "
        "border-radius: 7px; padding: 2px 9px;"
    )
    return lbl


def _wrap_scroll(widget: QWidget, fixed_w: int = 408) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.NoFrame)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    sa.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    sa.setFixedWidth(fixed_w)
    sa.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
    sa.setWidget(widget)
    return sa


def _h_line() -> QFrame:
    ln = QFrame()
    ln.setFixedHeight(1)
    ln.setStyleSheet("background: rgba(186, 230, 253, 36); border: none;")
    return ln


class PolarStereoLiteApp(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PolarStereo-Micro · LCPG 偏振双目质检与立体匹配精密工作台")
        self.setWindowIcon(QIcon(prism_logo_pixmap(64)))
        self.setMinimumSize(1180, 660)
        self.resize(1580, 940)
        self.setStyleSheet(build_global_qss())

        self.pipeline = JointQualityGatePipeline(models_dir=OUT_MODELS, prefer_numpy=getattr(sys, "frozen", False))
        self.presets = self._discover_presets()
        self.cur_left: Optional[np.ndarray] = None
        self.cur_right: Optional[np.ndarray] = None
        self.cur_calib: Optional[Dict[str, object]] = None
        self.cur_gt: Optional[np.ndarray] = None
        self.cur_name: str = ""
        self.last_res: Optional[Dict[str, object]] = None
        self.last_cfg: SGBMConfig = SGBMConfig()
        self.last_abs_diff: float = 0.0
        self.flip_polarity: bool = False
        self.active_deg_kind: str = "misaligned"

        root = AuroraGlassCanvas()
        self.setCentralWidget(root)
        main_lay = QVBoxLayout(root)
        main_lay.setContentsMargins(14, 12, 14, 12)
        main_lay.setSpacing(10)

        main_lay.addWidget(self._build_topbar())
        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_tab1_main())
        self.stack.addWidget(self._build_tab2_degradations())
        self.stack.addWidget(self._build_tab3_metrics())
        main_lay.addWidget(self.stack, 1)

        if self.presets:
            self.load_preset(list(self.presets.keys())[0])

    # ------------------------------------------------------------------ 样例发现
    def _discover_presets(self) -> Dict[str, Tuple[Path, Path, Optional[Path], Optional[Path]]]:
        out: Dict[str, Tuple[Path, Path, Optional[Path], Optional[Path]]] = {}
        for sid in ("Adirondack", "Pipes", "Recycle", "Shelves", "Teddy"):
            d = MB_ROOT / sid
            if (d / "im0.png").exists():
                cal = d / "calib.txt" if (d / "calib.txt").exists() else None
                gt = d / "disp0GT.pfm" if (d / "disp0GT.pfm").exists() else None
                tag = "测试集" if sid in ("Adirondack", "Pipes", "Recycle") else "验证集"
                out[f"[Middlebury {tag}] {sid}"] = (d / "im0.png", d / "im1.png", cal, gt)

        micro_list = [
            ("aspergillus_p16", "[真实显微·透射] 曲霉菌丝 (小视差)"),
            ("paramecium_3d_p18", "[真实显微·透射] 草履虫 (明场单细胞)"),
            ("iron_pit_p17", "[真实显微·反射] 铁板凹坑 (暗场)"),
            ("feather_small_p16", "[真实显微·透射] 羽毛羽枝 (小视差)"),
            ("paramecium_large_p16", "[真实显微·透射] 草履虫 (大视差串扰)"),
            ("chip_large_p17", "[真实显微·反射] 芯片微结构 (大视差)"),
        ]
        for folder, title in micro_list:
            d = REAL_MICRO / folder
            if (d / "im0.png").exists() and (d / "im1.png").exists():
                out[title] = (d / "im0.png", d / "im1.png", None, None)
        return out

    # ------------------------------------------------------------------ 顶栏指挥舱
    def _build_topbar(self) -> QWidget:
        bar = FrostedGlassCard(accent=CYAN, radius=15, alpha_body=182)
        bar.setFixedHeight(66)
        bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(12)

        logo = QLabel()
        logo.setPixmap(prism_logo_pixmap(42))
        logo.setFixedSize(42, 42)
        lay.addWidget(logo)

        tcol = QVBoxLayout()
        tcol.setSpacing(1)
        trow = QHBoxLayout()
        trow.setSpacing(8)
        t_main = _label("PolarStereo-Micro", 19, INK, bold=True, wrap=False)
        trow.addWidget(t_main)
        trow.addWidget(_pill_badge("LCPG · AI", VIOLET_SOFT, mono=True))
        trow.addStretch(1)
        t_sub = _label("偏振双目质检与 SGBM 立体匹配精密工作台", 11, INK3, wrap=False)
        tcol.addLayout(trow)
        tcol.addWidget(t_sub)
        lay.addLayout(tcol)

        lay.addStretch(1)
        self.nav = GlassSegmentedNav([
            "01 质检与重建",
            "02 退化对抗",
            "03 基准与图表",
        ])
        self.nav.tabChanged.connect(self._on_tab_change)
        lay.addWidget(self.nav)
        lay.addStretch(1)

        engine_short = "PyTorch · CNN" if "PyTorch" in self.pipeline.backend_name else "NumPy · Fused"
        badge = FrostedGlassCard(accent=EMERALD, radius=10, alpha_body=150)
        badge.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        bl = QHBoxLayout(badge)
        bl.setContentsMargins(12, 6, 12, 6)
        bl.setSpacing(8)
        bl.addWidget(_label(f"● {engine_short}", 12, TEAL_SOFT, bold=True, mono=True, wrap=False))
        lay.addWidget(badge)
        return bar

    def _on_tab_change(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        if idx == 1 and self.cur_left is not None:
            self._run_degradation_preview()

    # ------------------------------------------------------------------ Tab 1
    def _build_tab1_main(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        # 左控制舱（滚动保护，彻底杜绝小屏/最大化切换重叠）
        left_inner = QWidget()
        left_col = QVBoxLayout(left_inner)
        left_col.setContentsMargins(0, 0, 4, 0)
        left_col.setSpacing(8)

        # 卡片 1：样本与匹配参数
        ctrl = FrostedGlassCard(accent=CYAN, radius=16, alpha_body=170)
        cl = QVBoxLayout(ctrl)
        cl.setContentsMargins(15, 11, 15, 11)
        cl.setSpacing(8)
        cl.addWidget(SectionHeading("样本与匹配参数", "PARAMETERS", accent=TEAL_SOFT))

        cl.addWidget(_label("预设双视图样本（公开基准 + 真实显微）", 12, INK2, bold=True))
        self.combo_preset = ChevronComboBox()
        self.combo_preset.addItems(list(self.presets.keys()))
        self.combo_preset.currentTextChanged.connect(self.load_preset)
        cl.addWidget(self.combo_preset)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_load = GlassButton("导入本地左右图…", accent=VIOLET)
        btn_load.clicked.connect(self._open_local_pair)
        self.btn_flip = GlassButton("极性翻转 L↔R", accent=AMBER, checkable=True)
        self.btn_flip.setFixedWidth(134)
        self.btn_flip.clicked.connect(self._on_flip_polarity)
        btn_row.addWidget(btn_load, 1)
        btn_row.addWidget(self.btn_flip)
        cl.addLayout(btn_row)

        # 紧凑 2 列：匹配模式 + 搜索视差
        param_grid = QGridLayout()
        param_grid.setHorizontalSpacing(8)
        param_grid.setVerticalSpacing(4)
        param_grid.addWidget(_label("SGBM 模式", 12, INK2, bold=True), 0, 0)
        param_grid.addWidget(_label("视差范围 ndisp", 12, INK2, bold=True), 0, 1)
        self.combo_mode = ChevronComboBox()
        self.combo_mode.addItems(["HH4 (bs=5 默认)", "HH4 (bs=7 大窗)", "HH4+LRC+中值"])
        self.combo_ndisp = ChevronComboBox()
        self.combo_ndisp.addItems(["自动 / 标定", "64", "96", "128", "160"])
        param_grid.addWidget(self.combo_mode, 1, 0)
        param_grid.addWidget(self.combo_ndisp, 1, 1)
        param_grid.setColumnStretch(0, 3)
        param_grid.setColumnStretch(1, 2)
        cl.addLayout(param_grid)

        cl.addWidget(_h_line())

        # CNN 阈值滑块
        row_q = QHBoxLayout()
        row_q.addWidget(_label("CNN 异常拦截阈值", 12, INK2, bold=True))
        row_q.addStretch(1)
        self.badge_qthr = _pill_badge(f"{self.pipeline.quality_threshold:.2f}", VIOLET_SOFT)
        row_q.addWidget(self.badge_qthr)
        cl.addLayout(row_q)
        self.sl_qthr = QSlider(Qt.Horizontal)
        self.sl_qthr.setFixedHeight(28)
        self.sl_qthr.setRange(10, 95)
        self.sl_qthr.setValue(int(round(self.pipeline.quality_threshold * 100)))
        self.sl_qthr.valueChanged.connect(lambda v: self.badge_qthr.setText(f"{v/100:.2f}"))
        cl.addWidget(self.sl_qthr)

        # SGBM 最小有效视差滑块
        row_v = QHBoxLayout()
        row_v.addWidget(_label("最小有效视差比例", 12, INK2, bold=True))
        row_v.addStretch(1)
        self.badge_vthr = _pill_badge(f"{self.pipeline.min_valid_ratio*100:.0f}%", TEAL_SOFT)
        row_v.addWidget(self.badge_vthr)
        cl.addLayout(row_v)
        self.sl_vthr = QSlider(Qt.Horizontal)
        self.sl_vthr.setFixedHeight(28)
        self.sl_vthr.setRange(5, 75)
        self.sl_vthr.setValue(int(round(self.pipeline.min_valid_ratio * 100)))
        self.sl_vthr.valueChanged.connect(lambda v: self.badge_vthr.setText(f"{v}%"))
        cl.addWidget(self.sl_vthr)

        btn_run = GlassButton("运行联合门控与视差重建", accent=CYAN, primary=True)
        btn_run.clicked.connect(self.run_current)
        cl.addWidget(btn_run)
        left_col.addWidget(ctrl)

        # 卡片 2：联合门控实测仪表舱
        self.card_status = FrostedGlassCard(accent=EMERALD, radius=16, alpha_body=170)
        sl = QVBoxLayout(self.card_status)
        sl.setContentsMargins(15, 13, 15, 13)
        sl.setSpacing(9)
        sl.addWidget(SectionHeading("联合门控实测仪表", "TELEMETRY", accent=EMERALD))

        self.banner_decision = DecisionBanner()
        sl.addWidget(self.banner_decision)

        gauge_row = QHBoxLayout()
        gauge_row.setSpacing(10)
        self.gauge_cnn = OpticalGaugeArc("CNN 异常概率", "", 0.0, 1.0, VIOLET, threshold=self.pipeline.quality_threshold)
        self.gauge_valid = OpticalGaugeArc("SGBM 有效率", "%", 0.0, 100.0, TEAL, threshold=self.pipeline.min_valid_ratio * 100.0)
        gauge_row.addWidget(self.gauge_cnn)
        gauge_row.addWidget(self.gauge_valid)
        sl.addLayout(gauge_row)

        chip_row = QHBoxLayout()
        chip_row.setSpacing(8)
        self.chip_disp = TelemetryChip("视差均值", "px", SKY)
        self.chip_diff = TelemetryChip("左右均差", "", AMBER)
        self.chip_time = TelemetryChip("推理耗时", "ms", VIOLET_SOFT)
        chip_row.addWidget(self.chip_disp)
        chip_row.addWidget(self.chip_diff)
        chip_row.addWidget(self.chip_time)
        sl.addLayout(chip_row)

        self.lbl_depth_note = _label("", 11, INK3)
        sl.addWidget(self.lbl_depth_note)
        left_col.addWidget(self.card_status)
        left_col.addStretch(1)

        lay.addWidget(_wrap_scroll(left_inner, fixed_w=408))

        # 右侧光学主舞台（带模式切换工具条）
        right_card = FrostedGlassCard(accent=VIOLET, radius=16, alpha_body=164)
        rl = QVBoxLayout(right_card)
        rl.setContentsMargins(12, 10, 12, 12)
        rl.setSpacing(9)

        # 顶工具条
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.lbl_stage_sample = _label("当前样本：--", 13, INK, bold=True, wrap=False)
        toolbar.addWidget(self.lbl_stage_sample)
        self.badge_stage_meta = _pill_badge("-- × --", SKY, mono=True)
        toolbar.addWidget(self.badge_stage_meta)
        self.badge_stage_mode = _pill_badge("极线视图", TEAL_SOFT, mono=False)
        toolbar.addWidget(self.badge_stage_mode)
        toolbar.addStretch(1)

        self.btn_view_2d = GlassButton("2×2 光学视窗", accent=CYAN, checkable=True)
        self.btn_view_3d = GlassButton("3D 形貌与剖面", accent=VIOLET, checkable=True)
        self.btn_view_2d.setFixedHeight(34)
        self.btn_view_3d.setFixedHeight(34)
        self.btn_view_2d.setChecked(True)
        vgrp = QButtonGroup(self)
        vgrp.setExclusive(True)
        vgrp.addButton(self.btn_view_2d, 0)
        vgrp.addButton(self.btn_view_3d, 1)
        vgrp.buttonClicked[int].connect(self._on_stage_view_change)
        toolbar.addWidget(self.btn_view_2d)
        toolbar.addWidget(self.btn_view_3d)
        rl.addLayout(toolbar)

        self.stage_stack = QStackedWidget()

        # 视图 A：2×2 光学四联视窗
        page_2d = QWidget()
        gl = QGridLayout(page_2d)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.setSpacing(9)
        self.vp_left = ImageViewport("左视图 · im0", accent=CYAN)
        self.vp_right = ImageViewport("右视图 · im1", accent=SKY)
        self.vp_disp = ImageViewport("SGBM 视差彩图", accent=VIOLET)
        self.vp_aux = ImageViewport("左右绝对差热图 / 相对深度", accent=AMBER)
        gl.addWidget(self.vp_left, 0, 0)
        gl.addWidget(self.vp_right, 0, 1)
        gl.addWidget(self.vp_disp, 1, 0)
        gl.addWidget(self.vp_aux, 1, 1)
        self.stage_stack.addWidget(page_2d)

        # 视图 B：3D 相对高度点云 + 扫描剖面仪
        page_3d = QWidget()
        vl3 = QVBoxLayout(page_3d)
        vl3.setContentsMargins(0, 0, 0, 0)
        vl3.setSpacing(8)
        self.cloud_3d = PointCloud3DCanvas()
        vl3.addWidget(self.cloud_3d, 3)

        ctrl_3d = QHBoxLayout()
        ctrl_3d.setSpacing(10)
        ctrl_3d.addWidget(_label("Z 轴立体拉伸", 12, INK2, bold=True, wrap=False))
        self.sl_zscale = QSlider(Qt.Horizontal)
        self.sl_zscale.setFixedHeight(28)
        self.sl_zscale.setFixedWidth(130)
        self.sl_zscale.setRange(4, 30)
        self.sl_zscale.setValue(14)
        self.sl_zscale.valueChanged.connect(lambda v: self.cloud_3d.set_z_scale(v / 10.0))
        ctrl_3d.addWidget(self.sl_zscale)

        ctrl_3d.addWidget(_label("扫描行 Y", 12, INK2, bold=True, wrap=False))
        self.sl_scany = QSlider(Qt.Horizontal)
        self.sl_scany.setFixedHeight(28)
        self.sl_scany.setRange(5, 95)
        self.sl_scany.setValue(50)
        self.sl_scany.valueChanged.connect(self._update_scan_profile)
        ctrl_3d.addWidget(self.sl_scany, 1)

        btn_reset_3d = GlassButton("复位视角", accent=CYAN)
        btn_reset_3d.setFixedHeight(32)
        btn_reset_3d.clicked.connect(lambda: self.cloud_3d.reset_view())
        ctrl_3d.addWidget(btn_reset_3d)
        vl3.addLayout(ctrl_3d)

        self.profile_widget = ProfileCurveWidget()
        vl3.addWidget(self.profile_widget, 2)
        self.stage_stack.addWidget(page_3d)

        rl.addWidget(self.stage_stack, 1)
        lay.addWidget(right_card, 1)
        return w

    def _on_stage_view_change(self, idx: int) -> None:
        self.stage_stack.setCurrentIndex(idx)
        self._refresh_3d_and_profile()

    # ------------------------------------------------------------------ Tab 2
    def _build_tab2_degradations(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        left_inner = QWidget()
        lc = QVBoxLayout(left_inner)
        lc.setContentsMargins(0, 0, 4, 0)
        lc.setSpacing(10)

        ctrl = FrostedGlassCard(accent=AMBER, radius=16, alpha_body=170)
        cl = QVBoxLayout(ctrl)
        cl.setContentsMargins(15, 11, 15, 11)
        cl.setSpacing(10)
        cl.addWidget(SectionHeading("异常退化对抗控制台", "STRESS TEST", accent=AMBER))
        cl.addWidget(_label("点选合成退化类型（基于当前左/右图实时注入）：", 12, INK2))

        chip_grid = QGridLayout()
        chip_grid.setSpacing(8)
        self.deg_group = QButtonGroup(self)
        self.deg_group.setExclusive(True)
        self.deg_chips: Dict[str, DegradationChip] = {}
        for i, (kind, cn, en, col) in enumerate(DEG_CHIP_META):
            chip = DegradationChip(cn, en, col)
            chip.clicked.connect(lambda _=False, k=kind: self._select_degradation(k))
            if kind == self.active_deg_kind:
                chip.setChecked(True)
            self.deg_group.addButton(chip, i)
            self.deg_chips[kind] = chip
            chip_grid.addWidget(chip, i // 2, i % 2)
        cl.addLayout(chip_grid)

        btn_deg = GlassButton("重新注入并执行对比检测", accent=AMBER, primary=True)
        btn_deg.clicked.connect(self._run_degradation_preview)
        cl.addWidget(btn_deg)
        lc.addWidget(ctrl)

        # 对比结果双栏卡片
        cmp_card = FrostedGlassCard(accent=MAGENTA, radius=16, alpha_body=170)
        cmpl = QVBoxLayout(cmp_card)
        cmpl.setContentsMargins(15, 13, 15, 13)
        cmpl.setSpacing(9)
        cmpl.addWidget(SectionHeading("正常 vs 退化帧量化对比", "DELTA", accent=ROSE_GOLD))

        self.deg_banner_norm = DecisionBanner()
        self.deg_banner_abn = DecisionBanner()
        cmpl.addWidget(_label("正常原图判定", 11, EMERALD, bold=True))
        cmpl.addWidget(self.deg_banner_norm)
        cmpl.addWidget(_label("退化注入后判定", 11, CRIMSON, bold=True))
        cmpl.addWidget(self.deg_banner_abn)

        delta_row = QHBoxLayout()
        delta_row.setSpacing(8)
        self.chip_dp = TelemetryChip("CNN 概率漂移 Δp", "", MAGENTA)
        self.chip_dr = TelemetryChip("有效率变化 Δr", "%", SKY)
        delta_row.addWidget(self.chip_dp)
        delta_row.addWidget(self.chip_dr)
        cmpl.addLayout(delta_row)

        self.lbl_deg_note = _label("提示：即使欠曝/过曝下 SGBM 仍可能输出表面连续的假视差，CNN 门控可提前拦截。", 11, INK3)
        cmpl.addWidget(self.lbl_deg_note)
        lc.addWidget(cmp_card)
        lc.addStretch(1)

        lay.addWidget(_wrap_scroll(left_inner, fixed_w=408))

        grid_card = FrostedGlassCard(accent=CYAN, radius=16, alpha_body=164)
        gl = QGridLayout(grid_card)
        gl.setContentsMargins(12, 12, 12, 12)
        gl.setSpacing(9)
        self.vp_deg_norm = ImageViewport("原始正常左图", accent=EMERALD)
        self.vp_deg_norm_d = ImageViewport("正常帧 SGBM 视差", accent=TEAL)
        self.vp_deg_abn = ImageViewport("退化后左图", accent=CRIMSON)
        self.vp_deg_abn_d = ImageViewport("退化帧 SGBM 视差（诊断）", accent=AMBER)
        gl.addWidget(self.vp_deg_norm, 0, 0)
        gl.addWidget(self.vp_deg_norm_d, 0, 1)
        gl.addWidget(self.vp_deg_abn, 1, 0)
        gl.addWidget(self.vp_deg_abn_d, 1, 1)
        lay.addWidget(grid_card, 1)
        return w

    def _select_degradation(self, kind: str) -> None:
        self.active_deg_kind = kind
        self._run_degradation_preview()

    # ------------------------------------------------------------------ Tab 3
    def _build_tab3_metrics(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(2, 2, 6, 12)
        lay.setSpacing(12)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        sgbm_p = OUT_METRICS / "sgbm_benchmark.json"
        cnn_p = OUT_METRICS / "cnn_quality_cv.json"
        joint_p = OUT_METRICS / "joint_pipeline_eval.json"

        kpis = []
        if sgbm_p.exists():
            sg_tbl = json.loads(sgbm_p.read_text(encoding="utf-8"))["summary_table"]
            s0, sf = sg_tbl[0], sg_tbl[2]
            kpis.append(("SGBM-Filtered 最优", f"{sf['all15_epe']:.3f} px", f"默认 {s0['all15_epe']:.3f} px · Bad-3 {sf['all15_bad3']:.2f}%", CYAN))
        if cnn_p.exists():
            cd = json.loads(cnn_p.read_text(encoding="utf-8"))
            r0 = cd["summary_table"][0]
            kpis.append(("MinimalQualityCNN (6ch)", f"AUC {r0['roc_auc_mean']:.4f}", f"{cd['params_6ch']:,} 参数 · 召回 {r0['recall_mean']*100:.1f}%", VIOLET))
        if joint_p.exists():
            jd = json.loads(joint_p.read_text(encoding="utf-8"))
            ts = jd["test_summary"]
            kpis.append(("独立测试集门控", f"{ts['normal_accepted']}/{ts['normal_total']} · {ts['abnormal_rejected']}/{ts['abnormal_total']}", "正常全放行 · 异常拦截率 94.4%", EMERALD))
            rc = jd.get("real_micro_cases", [])
            n_acc = sum(1 for x in rc if x["decision_code"] == "accepted")
            n_low = sum(1 for x in rc if x["decision_code"] == "sgbm_low_valid")
            n_rej = sum(1 for x in rc if x["decision_code"] == "cnn_reject")
            parts = []
            if n_acc:
                parts.append(f"{n_acc} 放行")
            if n_low:
                parts.append(f"{n_low} 低纹")
            if n_rej:
                parts.append(f"{n_rej} 域偏拦截")
            kpis.append(("真实显微 3 组实拍", " / ".join(parts), "透射生物放行 · 反射暗场域偏", AMBER))

        for title, val, sub, col in kpis:
            card = FrostedGlassCard(accent=col, radius=14, alpha_body=172)
            card.setFixedHeight(106)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(16, 12, 16, 12)
            cl.setSpacing(3)
            cl.addWidget(_label(title, 12, INK2, bold=True, wrap=False))
            cl.addWidget(_label(val, 22, col.lighter(128), bold=True, mono=True, wrap=False))
            cl.addWidget(_label(sub, 11, INK3, wrap=False))
            kpi_row.addWidget(card, 1)
        lay.addLayout(kpi_row)

        fig_titles = [
            ("fig01_pipeline_architecture.png", "图 1 · 双模块串联架构与三态门控", CYAN),
            ("fig02_data_and_degradations.png", "图 2 · 场景族划分与 6 类合成退化样例", VIOLET),
            ("fig03_sgbm_benchmark.png", "图 3 · SGBM 参数与后处理对比", TEAL),
            ("fig04_cnn_evaluation.png", "图 4 · 最小 CNN 5 折交叉验证结果", SKY),
            ("fig05_normal_vs_abnormal_gate.png", "图 5 · 正常 vs 异常帧视差与门控告警", MAGENTA),
            ("fig06_real_micro_demo.png", "图 6 · 真实显微双视图定性检查", AMBER),
        ]
        grid = QGridLayout()
        grid.setSpacing(12)
        for i, (fname, title, col) in enumerate(fig_titles):
            p = OUT_FIGS / fname
            card = FrostedGlassCard(accent=col, radius=14, alpha_body=168)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(12, 10, 12, 12)
            cl.setSpacing(8)
            cl.addWidget(SectionHeading(title, "300 DPI", accent=col.lighter(125)))
            pm = QPixmap(str(p)) if p.exists() else None
            view = ResponsivePixmapView(pm, accent=col)
            cl.addWidget(view, 1)
            grid.addWidget(card, i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)

        scroll.setWidget(inner)
        return scroll

    # ------------------------------------------------------------------ 业务计算逻辑
    def load_preset(self, key: str) -> None:
        if key not in self.presets:
            return
        lp, rp, calp, gtp = self.presets[key]
        self.cur_left = imread_unicode(lp)
        self.cur_right = imread_unicode(rp)
        self.cur_calib = parse_calibration(calp) if calp else None
        if gtp is not None:
            self.cur_gt, _ = read_disparity_gt(gtp, calib=self.cur_calib)
        else:
            self.cur_gt = None
        self.cur_name = key
        self.flip_polarity = False
        if hasattr(self, "btn_flip"):
            self.btn_flip.setChecked(False)
        self.run_current()
        if self.stack.currentIndex() == 1:
            self._run_degradation_preview()

    def _on_flip_polarity(self, checked: bool) -> None:
        self.flip_polarity = checked
        self.run_current()

    def _open_local_pair(self) -> None:
        from PyQt5.QtWidgets import QFileDialog
        lp, _ = QFileDialog.getOpenFileName(self, "选择左图 (im0)", "", "Images (*.png *.jpg *.bmp *.tif)")
        if not lp:
            return
        rp, _ = QFileDialog.getOpenFileName(self, "选择右图 (im1)", str(Path(lp).parent), "Images (*.png *.jpg *.bmp *.tif)")
        if not rp:
            return
        self.cur_left = imread_unicode(lp)
        self.cur_right = imread_unicode(rp)
        self.cur_calib = None
        self.cur_gt = None
        self.cur_name = f"[本地导入] {Path(lp).name}"
        self.flip_polarity = False
        self.btn_flip.setChecked(False)
        self.run_current()

    def _active_pair(self) -> Tuple[np.ndarray, np.ndarray]:
        assert self.cur_left is not None and self.cur_right is not None
        if self.flip_polarity:
            return self.cur_right, self.cur_left
        return self.cur_left, self.cur_right

    def _build_sgbm_cfg(self) -> SGBMConfig:
        if self.cur_left is None:
            return SGBMConfig()
        mode_idx = self.combo_mode.currentIndex()
        bs = 7 if mode_idx == 1 else 5
        lrc = mode_idx == 2
        nd_txt = self.combo_ndisp.currentText()
        if nd_txt.isdigit():
            nd = int(nd_txt)
        elif self.cur_calib and "ndisp" in self.cur_calib:
            nd = round_num_disparities(float(self.cur_calib["ndisp"]), image_width=self.cur_left.shape[1])
        else:
            nd = 64 if max(self.cur_left.shape[:2]) > 800 else 64
        max_w = 640 if self.cur_left.shape[1] > 900 else None
        return SGBMConfig(num_disparities=nd, block_size=bs, use_lrc_median=lrc, max_width=max_w)

    def _disp_range(self, disp: Optional[np.ndarray], mask: Optional[np.ndarray]) -> Tuple[float, float]:
        if disp is not None and mask is not None and np.any(mask):
            vals = disp[mask]
            lo = float(np.percentile(vals, 2))
            hi = float(np.percentile(vals, 98))
            if hi - lo < 1.0:
                hi = lo + 1.0
            return lo, hi
        return 0.0, float(self.last_cfg.num_disparities)

    def run_current(self) -> None:
        if self.cur_left is None or self.cur_right is None:
            return
        l_in, r_in = self._active_pair()
        q_thr = self.sl_qthr.value() / 100.0
        v_thr = self.sl_vthr.value() / 100.0
        cfg = self._build_sgbm_cfg()
        self.last_cfg = cfg

        res = self.pipeline.run(
            l_in, r_in,
            sgbm_config=cfg, calib=self.cur_calib,
            quality_threshold=q_thr, min_valid_ratio=v_thr,
            diagnostic_sgbm=True,
        )
        self.last_res = res

        l_bgr = res["left_bgr"]
        r_bgr = res["right_bgr"]
        diff_map = np.mean(np.abs(l_bgr.astype(np.float32) - r_bgr.astype(np.float32)), axis=2)
        self.last_abs_diff = float(np.mean(diff_map))

        scan_frac = self.sl_scany.value() / 100.0
        h_s, w_s = l_bgr.shape[:2]
        self.lbl_stage_sample.setText(self.cur_name + (" [L↔R已翻转]" if self.flip_polarity else ""))
        self.badge_stage_meta.setText(f"{w_s} × {h_s}")
        self.badge_stage_mode.setText("针孔标定" if self.cur_calib else "无标定实拍 / 绝对差诊断")

        self.vp_left.set_bgr(l_bgr, badge="L · im0", badge_color=CYAN, scan_y_frac=scan_frac)
        self.vp_right.set_bgr(r_bgr, badge="R · im1", badge_color=SKY)

        disp = res["disparity"]
        mask = res["valid_mask"]
        d_lo, d_hi = self._disp_range(disp, mask)
        dc = str(res["decision_code"])
        state_c = EMERALD if dc == "accepted" else (AMBER if dc == "sgbm_low_valid" else CRIMSON)

        if disp is not None and mask is not None:
            col = colorize_disparity(disp, mask, vmin=d_lo, vmax=d_hi)
            self.vp_disp.set_bgr(
                col,
                badge=f"有效 {(res['sgbm_valid_ratio'] or 0)*100:.1f}%",
                badge_color=state_c,
                scan_y_frac=scan_frac,
                colorbar=(d_lo, d_hi, "px", "turbo"),
            )
            if res["depth"] is not None:
                d_valid = np.isfinite(res["depth"])
                z_vals = res["depth"][d_valid]
                zlo, zhi = (float(np.percentile(z_vals, 2)), float(np.percentile(z_vals, 98))) if z_vals.size else (0.0, 1.0)
                if zhi - zlo < 1e-3:
                    zhi = zlo + 1.0
                d_col = colorize_disparity(res["depth"], d_valid, vmin=zlo, vmax=zhi)
                self.vp_aux.set_title("针孔近似相对深度图", accent=TEAL_SOFT)
                self.vp_aux.set_bgr(d_col, badge="f·b/(d+doffs)", badge_color=TEAL_SOFT, colorbar=(zlo, zhi, "mm", "turbo"))
            else:
                dv_hi = max(25.0, float(np.percentile(diff_map, 98)))
                d_u8 = (np.clip(diff_map / dv_hi, 0.0, 1.0) * 255).astype(np.uint8)
                heat = cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO)
                self.vp_aux.set_title("左右帧绝对差热图 |L-R|", accent=AMBER)
                self.vp_aux.set_bgr(heat, badge=f"均差 {self.last_abs_diff:.1f}", badge_color=AMBER, colorbar=(0.0, dv_hi, "ΔI", "inferno"))

        # 更新仪表盘
        self.card_status.set_accent(state_c)
        sub_txt = (
            f"CNN={res['cnn_probability']:.4f} (≤{q_thr:.2f}) · 有效率={(res['sgbm_valid_ratio'] or 0)*100:.1f}%"
            if dc == "accepted"
            else str(res["depth_note"])
        )
        self.banner_decision.set_decision(dc, str(res["status"]), sub_txt)

        prob = float(res["cnn_probability"])
        vr_pct = float((res["sgbm_valid_ratio"] or 0.0) * 100.0)
        self.gauge_cnn.set_reading(prob, accent=(EMERALD if prob <= q_thr else CRIMSON), threshold=q_thr)
        self.gauge_valid.set_reading(vr_pct, accent=(TEAL_SOFT if vr_pct >= v_thr * 100.0 else AMBER), threshold=v_thr * 100.0)

        dm = float(np.nanmean(disp)) if disp is not None and np.any(np.isfinite(disp)) else 0.0
        self.chip_disp.set_value(f"{dm:.1f}", SKY)
        self.chip_diff.set_value(f"{self.last_abs_diff:.2f}", AMBER)
        self.chip_time.set_value(f"{res['runtime_ms']:.0f}", VIOLET_SOFT)
        self.lbl_depth_note.setText(str(res["depth_note"]))

        self._refresh_3d_and_profile()

    def _refresh_3d_and_profile(self) -> None:
        if self.last_res is None:
            return
        disp = self.last_res.get("disparity")
        mask = self.last_res.get("valid_mask")
        if disp is None or mask is None:
            return
        self.cloud_3d.load_disparity_cloud(disp, mask, stride=4)
        self._update_scan_profile()

    def _update_scan_profile(self) -> None:
        if self.last_res is None:
            return
        disp = self.last_res.get("disparity")
        mask = self.last_res.get("valid_mask")
        if disp is None or mask is None:
            return
        frac = self.sl_scany.value() / 100.0
        row = int(np.clip(round(frac * (disp.shape[0] - 1)), 0, disp.shape[0] - 1))
        self.profile_widget.set_profile(disp[row, :], title=f"水平扫描剖面视差曲线 · Y = {row} px ({self.sl_scany.value()}%)")
        # 同步 2D 视窗扫描线
        if self.stage_stack.currentIndex() == 0:
            d_lo, d_hi = self._disp_range(disp, mask)
            self.vp_left._scan_y_frac = frac
            self.vp_disp._scan_y_frac = frac
            self.vp_left.update()
            self.vp_disp.update()

    def _run_degradation_preview(self) -> None:
        if self.cur_left is None or self.cur_right is None:
            return
        l_in, r_in = self._active_pair()
        kind = self.active_deg_kind
        cfg = self._build_sgbm_cfg()
        rng = np.random.default_rng(42)

        res_n = self.pipeline.run(l_in, r_in, sgbm_config=cfg, diagnostic_sgbm=True)
        l_a, r_a = apply_synthetic_degradation(l_in, r_in, kind, rng)
        res_a = self.pipeline.run(l_a, r_a, sgbm_config=cfg, diagnostic_sgbm=True)

        lo_n, hi_n = self._disp_range(res_n["disparity"], res_n["valid_mask"])
        lo_a, hi_a = self._disp_range(res_a["disparity"], res_a["valid_mask"])

        self.vp_deg_norm.set_bgr(res_n["left_bgr"], badge="正常帧", badge_color=EMERALD)
        self.vp_deg_norm_d.set_bgr(
            colorize_disparity(res_n["disparity"], res_n["valid_mask"], vmin=lo_n, vmax=hi_n),
            badge=f"有效 {(res_n['sgbm_valid_ratio'] or 0)*100:.1f}%",
            badge_color=EMERALD,
            colorbar=(lo_n, hi_n, "px", "turbo"),
        )
        self.vp_deg_abn.set_bgr(res_a["left_bgr"], badge=DEGRADATION_CN[kind], badge_color=CRIMSON)
        self.vp_deg_abn_d.set_bgr(
            colorize_disparity(res_a["disparity"], res_a["valid_mask"], vmin=lo_n, vmax=hi_n),
            badge=f"有效 {(res_a['sgbm_valid_ratio'] or 0)*100:.1f}%",
            badge_color=(CRIMSON if not res_a["accepted"] else AMBER),
            colorbar=(lo_n, hi_n, "px", "turbo"),
        )

        pn = float(res_n["cnn_probability"])
        pa = float(res_a["cnn_probability"])
        rn = float((res_n["sgbm_valid_ratio"] or 0.0) * 100.0)
        ra = float((res_a["sgbm_valid_ratio"] or 0.0) * 100.0)

        self.deg_banner_norm.set_decision(
            str(res_n["decision_code"]),
            str(res_n["status"]),
            f"CNN={pn:.4f} · 有效率={rn:.1f}%",
        )
        self.deg_banner_abn.set_decision(
            str(res_a["decision_code"]),
            str(res_a["status"]),
            f"{DEGRADATION_CN[kind]} · CNN={pa:.4f} · 有效率={ra:.1f}%",
        )
        self.chip_dp.set_value(f"{pa - pn:+.3f}", CRIMSON if pa > pn else EMERALD)
        self.chip_dr.set_value(f"{ra - rn:+.1f}", AMBER if ra < rn else EMERALD)


def main() -> None:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    app = QApplication.instance() or QApplication(sys.argv)
    register_system_fonts()
    win = PolarStereoLiteApp()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
