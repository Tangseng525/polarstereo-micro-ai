# -*- coding: utf-8 -*-
"""PolarStereo-Micro —— 精简版双模块离线桌面客户端（MinimalQualityCNN + SGBM）。

三大功能页：
1. CNN 质检与 SGBM 重建：支持预设样例与本地左右图导入，调节阈值与 SGBM 参数，实时输出联合门控三态结论与 2×2 视窗。
2. 异常退化对比与告警测试：实时施加 6 类合成退化，直观对比正常帧与异常帧的视差退化及 CNN 拦截告警。
3. 实验指标与图表：动态加载 sgbm_benchmark.json、cnn_quality_cv.json、joint_pipeline_eval.json 与 6 张 300 dpi 图表。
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
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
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
from stereo_matching_demo import SGBMConfig, compute_sgbm_disparity, round_num_disparities  # noqa: E402
from studio_theme import (  # noqa: E402
    AMBER,
    CRIMSON,
    EMERALD,
    INK,
    INK2,
    INK3,
    TEAL,
    TEAL_SOFT,
    VIOLET,
    AuroraGlassCanvas,
    FrostedGlassCard,
    GlassButton,
    GlassSegmentedNav,
    ImageViewport,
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


def _label(text: str, px: int = 12, color: QColor = INK, bold: bool = False, mono: bool = False) -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(ui_font(px, QFont.Bold if bold else QFont.Normal, mono=mono))
    lbl.setStyleSheet(f"color: rgba({color.red()},{color.green()},{color.blue()},{color.alpha()}); background: transparent;")
    lbl.setWordWrap(True)
    return lbl


class PolarStereoLiteApp(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PolarStereo-Micro · 最小 CNN 质量门控与 SGBM 双目立体匹配工作台")
        self.setWindowIcon(QIcon(prism_logo_pixmap(64)))
        self.resize(1560, 940)
        self.setStyleSheet(build_global_qss())

        self.pipeline = JointQualityGatePipeline(models_dir=OUT_MODELS, prefer_numpy=getattr(sys, "frozen", False))
        self.presets = self._discover_presets()
        self.cur_left: Optional[np.ndarray] = None
        self.cur_right: Optional[np.ndarray] = None
        self.cur_calib: Optional[Dict[str, object]] = None
        self.cur_gt: Optional[np.ndarray] = None
        self.cur_name: str = ""

        root = AuroraGlassCanvas()
        self.setCentralWidget(root)
        main_lay = QVBoxLayout(root)
        main_lay.setContentsMargins(16, 12, 16, 14)
        main_lay.setSpacing(12)

        main_lay.addWidget(self._build_topbar())
        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_tab1_main())
        self.stack.addWidget(self._build_tab2_degradations())
        self.stack.addWidget(self._build_tab3_metrics())
        main_lay.addWidget(self.stack, 1)

        if self.presets:
            self.load_preset(list(self.presets.keys())[0])

    def _discover_presets(self) -> Dict[str, Tuple[Path, Path, Optional[Path], Optional[Path]]]:
        out: Dict[str, Tuple[Path, Path, Optional[Path], Optional[Path]]] = {}
        for sid in ("Adirondack", "Pipes", "Recycle", "Shelves", "Teddy"):
            d = MB_ROOT / sid
            if (d / "im0.png").exists():
                cal = d / "calib.txt" if (d / "calib.txt").exists() else None
                gt = d / "disp0GT.pfm" if (d / "disp0GT.pfm").exists() else None
                tag = "测试集" if sid in ("Adirondack", "Pipes", "Recycle") else "验证集"
                out[f"[Middlebury {tag}] {sid}"] = (d / "im0.png", d / "im1.png", cal, gt)
        for nm, cn in [("feather_01", "羽毛实拍 01"), ("feather_02", "羽毛实拍 02"), ("dark_abnormal_01", "全暗异常帧 01")]:
            d = REAL_MICRO / nm
            if (d / "im0.png").exists():
                out[f"[真实显微] {cn}"] = (d / "im0.png", d / "im1.png", None, None)
        return out

    def _build_topbar(self) -> QWidget:
        bar = FrostedGlassCard(accent=TEAL, radius=16, alpha_body=170)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(14)

        logo = QLabel()
        logo.setPixmap(prism_logo_pixmap(42))
        lay.addWidget(logo)

        tcol = QVBoxLayout()
        tcol.setSpacing(2)
        t_main = _label("PolarStereo-Micro", 22, INK, bold=True)
        t_main.setWordWrap(False)
        t_sub = _label("MinimalQualityCNN + SGBM 双目质量门控", 13, INK2)
        t_sub.setWordWrap(False)
        tcol.addWidget(t_main)
        tcol.addWidget(t_sub)
        lay.addLayout(tcol)
        lay.addStretch(1)

        self.nav = GlassSegmentedNav([
            "  01 CNN 质检与 SGBM  ",
            "  02 异常退化测试  ",
            "  03 实验指标与图表  ",
        ])
        self.nav.tabChanged.connect(self._on_tab_change)
        lay.addWidget(self.nav)
        lay.addStretch(1)

        badge = FrostedGlassCard(accent=VIOLET, radius=11, alpha_body=135)
        bl = QHBoxLayout(badge)
        bl.setContentsMargins(14, 7, 14, 7)
        b_lbl = _label(f"● {self.pipeline.backend_name}", 14, TEAL_SOFT, bold=True, mono=True)
        b_lbl.setWordWrap(False)
        bl.addWidget(b_lbl)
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
        lay.setSpacing(12)

        # 左控制栏
        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        ctrl = FrostedGlassCard(accent=TEAL, radius=16)
        cl = QVBoxLayout(ctrl)
        cl.setContentsMargins(18, 16, 18, 16)
        cl.setSpacing(10)
        cl.addWidget(_label("样本选择与参数设置", 17, INK, bold=True))

        cl.addWidget(_label("预设双视图样本", 14, INK2))
        self.combo_preset = QComboBox()
        self.combo_preset.addItems(list(self.presets.keys()))
        self.combo_preset.currentTextChanged.connect(self.load_preset)
        cl.addWidget(self.combo_preset)

        btn_load = GlassButton("导入本地左右图…", accent=VIOLET)
        btn_load.clicked.connect(self._open_local_pair)
        cl.addWidget(btn_load)

        cl.addWidget(_label("SGBM 匹配模式", 14, INK2))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["SGBM-HH4 (默认 bs=5)", "SGBM-HH4 (bs=7)", "SGBM-Filtered (HH4+LRC+中值)"])
        cl.addWidget(self.combo_mode)

        cl.addWidget(_label("视差搜索范围 numDisparities", 14, INK2))
        self.combo_ndisp = QComboBox()
        self.combo_ndisp.addItems(["自动 / 标定", "64", "96", "128", "160"])
        cl.addWidget(self.combo_ndisp)

        self.lbl_qthr = _label(f"CNN 异常阈值：{self.pipeline.quality_threshold:.2f}", 14, INK2, mono=True)
        cl.addWidget(self.lbl_qthr)
        self.sl_qthr = QSlider(Qt.Horizontal)
        self.sl_qthr.setRange(10, 90)
        self.sl_qthr.setValue(int(round(self.pipeline.quality_threshold * 100)))
        self.sl_qthr.valueChanged.connect(lambda v: self.lbl_qthr.setText(f"CNN 异常阈值：{v/100:.2f}"))
        cl.addWidget(self.sl_qthr)

        self.lbl_vthr = _label(f"最小有效视差：{self.pipeline.min_valid_ratio:.2f}", 14, INK2, mono=True)
        cl.addWidget(self.lbl_vthr)
        self.sl_vthr = QSlider(Qt.Horizontal)
        self.sl_vthr.setRange(5, 70)
        self.sl_vthr.setValue(int(round(self.pipeline.min_valid_ratio * 100)))
        self.sl_vthr.valueChanged.connect(lambda v: self.lbl_vthr.setText(f"最小有效视差：{v/100:.2f}"))
        cl.addWidget(self.sl_vthr)

        btn_run = GlassButton("运行联合质量门控与 SGBM", accent=TEAL, primary=True)
        btn_run.clicked.connect(self.run_current)
        cl.addWidget(btn_run)
        left_col.addWidget(ctrl)

        # 状态决策卡
        self.card_status = FrostedGlassCard(accent=EMERALD, radius=16)
        sl = QVBoxLayout(self.card_status)
        sl.setContentsMargins(18, 16, 18, 16)
        sl.setSpacing(9)
        sl.addWidget(_label("联合门控判定结果", 17, INK, bold=True))
        self.lbl_decision = _label("等待运行…", 19, EMERALD, bold=True)
        sl.addWidget(self.lbl_decision)
        self.lbl_cnn_prob = _label("CNN 异常概率：--", 15, INK2, mono=True)
        sl.addWidget(self.lbl_cnn_prob)
        self.lbl_valid_ratio = _label("SGBM 有效比例：--", 15, INK2, mono=True)
        sl.addWidget(self.lbl_valid_ratio)
        self.lbl_disp_stat = _label("视差均值 / 耗时：--", 15, INK2, mono=True)
        sl.addWidget(self.lbl_disp_stat)
        self.lbl_depth_note = _label("", 14, INK2)
        sl.addWidget(self.lbl_depth_note)
        left_col.addWidget(self.card_status)
        left_col.addStretch(1)

        left_wrap = QWidget()
        left_wrap.setFixedWidth(420)
        left_wrap.setLayout(left_col)
        lay.addWidget(left_wrap)

        # 右侧 2×2 光学视窗
        grid_card = FrostedGlassCard(accent=VIOLET, radius=16)
        gl = QGridLayout(grid_card)
        gl.setContentsMargins(14, 14, 14, 14)
        gl.setSpacing(10)
        self.vp_left = ImageViewport("左视图 (im0)")
        self.vp_right = ImageViewport("右视图 (im1)")
        self.vp_disp = ImageViewport("SGBM 视差彩图")
        self.vp_mask = ImageViewport("有效视差掩膜 / 相对深度")
        gl.addWidget(self.vp_left, 0, 0)
        gl.addWidget(self.vp_right, 0, 1)
        gl.addWidget(self.vp_disp, 1, 0)
        gl.addWidget(self.vp_mask, 1, 1)
        lay.addWidget(grid_card, 1)
        return w

    # ------------------------------------------------------------------ Tab 2
    def _build_tab2_degradations(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        ctrl = FrostedGlassCard(accent=AMBER, radius=16)
        ctrl.setFixedWidth(410)
        cl = QVBoxLayout(ctrl)
        cl.setContentsMargins(18, 16, 18, 16)
        cl.setSpacing(12)
        cl.addWidget(_label("异常退化与告警对比测试", 17, INK, bold=True))
        cl.addWidget(_label("选择退化类型（基于当前左/右图）", 14, INK2))
        self.combo_deg = QComboBox()
        for k in DEGRADATION_TYPES:
            self.combo_deg.addItem(f"{DEGRADATION_CN[k]} ({k})", k)
        self.combo_deg.currentIndexChanged.connect(self._run_degradation_preview)
        cl.addWidget(self.combo_deg)

        btn_deg = GlassButton("重新生成并检测", accent=AMBER, primary=True)
        btn_deg.clicked.connect(self._run_degradation_preview)
        cl.addWidget(btn_deg)

        self.lbl_deg_summary = _label("选择退化类型查看正常与异常帧对比。", 15, INK2)
        cl.addWidget(self.lbl_deg_summary)
        cl.addStretch(1)
        lay.addWidget(ctrl)

        grid_card = FrostedGlassCard(accent=TEAL, radius=16)
        gl = QGridLayout(grid_card)
        gl.setContentsMargins(14, 14, 14, 14)
        gl.setSpacing(10)
        self.vp_deg_norm = ImageViewport("原始正常左图")
        self.vp_deg_norm_d = ImageViewport("正常帧 SGBM 视差")
        self.vp_deg_abn = ImageViewport("退化后左图")
        self.vp_deg_abn_d = ImageViewport("退化帧 SGBM 视差（诊断）")
        gl.addWidget(self.vp_deg_norm, 0, 0)
        gl.addWidget(self.vp_deg_norm_d, 0, 1)
        gl.addWidget(self.vp_deg_abn, 1, 0)
        gl.addWidget(self.vp_deg_abn_d, 1, 1)
        lay.addWidget(grid_card, 1)
        return w

    # ------------------------------------------------------------------ Tab 3
    def _build_tab3_metrics(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(4, 4, 8, 12)
        lay.setSpacing(14)

        # 顶排实测卡片
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        sgbm_p = OUT_METRICS / "sgbm_benchmark.json"
        cnn_p = OUT_METRICS / "cnn_quality_cv.json"
        joint_p = OUT_METRICS / "joint_pipeline_eval.json"

        kpis = []
        if sgbm_p.exists():
            sg = json.loads(sgbm_p.read_text(encoding="utf-8"))["summary_table"][0]
            kpis.append(("SGBM-HH4 默认 (15景)", f"{sg['all15_epe']:.3f} px", f"有效率 {sg['all15_valid_pct']:.1f}% · {sg['all15_ms']:.0f} ms", TEAL))
        if cnn_p.exists():
            cd = json.loads(cnn_p.read_text(encoding="utf-8"))
            r0 = cd["summary_table"][0]
            kpis.append(("MinimalQualityCNN (6ch)", f"AUC {r0['roc_auc_mean']:.4f}", f"24,305 参数 · 召回 {r0['recall_mean']*100:.1f}%", VIOLET))
        if joint_p.exists():
            jd = json.loads(joint_p.read_text(encoding="utf-8"))["test_summary"]
            kpis.append(("联合门控 (独立测试集)", f"拦截 {jd['abnormal_rejected']}/{jd['abnormal_total']}", f"正常放行 {jd['normal_accepted']}/{jd['normal_total']}", EMERALD))

        for title, val, sub, col in kpis:
            card = FrostedGlassCard(accent=col, radius=14)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(18, 14, 18, 14)
            cl.addWidget(_label(title, 14, INK2))
            cl.addWidget(_label(val, 28, col, bold=True, mono=True))
            cl.addWidget(_label(sub, 14, INK2))
            kpi_row.addWidget(card)
        lay.addLayout(kpi_row)

        fig_titles = [
            ("fig01_pipeline_architecture.png", "图 1 · 双模块串联架构与三态门控"),
            ("fig02_data_and_degradations.png", "图 2 · 场景族划分与 6 类合成退化样例"),
            ("fig03_sgbm_benchmark.png", "图 3 · SGBM 参数与后处理对比"),
            ("fig04_cnn_evaluation.png", "图 4 · 最小 CNN 5 折交叉验证结果"),
            ("fig05_normal_vs_abnormal_gate.png", "图 5 · 正常 vs 异常帧视差与门控告警"),
            ("fig06_real_micro_demo.png", "图 6 · 真实显微样本定性检查"),
        ]
        grid = QGridLayout()
        grid.setSpacing(12)
        for i, (fname, title) in enumerate(fig_titles):
            p = OUT_FIGS / fname
            card = FrostedGlassCard(accent=TEAL if i % 2 == 0 else VIOLET, radius=14)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(14, 12, 14, 12)
            cl.addWidget(_label(title, 16, INK, bold=True))
            img_lbl = QLabel()
            img_lbl.setAlignment(Qt.AlignCenter)
            if p.exists():
                pm = QPixmap(str(p)).scaled(640, 420, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                img_lbl.setPixmap(pm)
            else:
                img_lbl.setText("图表尚未生成")
            cl.addWidget(img_lbl)
            grid.addWidget(card, i // 2, i % 2)
        lay.addLayout(grid)

        scroll.setWidget(inner)
        return scroll

    # ------------------------------------------------------------------ 逻辑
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
        self.run_current()

    def _open_local_pair(self) -> None:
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
        self.cur_name = Path(lp).name
        self.run_current()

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
            nd = 64 if max(self.cur_left.shape[:2]) > 800 else 128
        max_w = 640 if self.cur_left.shape[1] > 900 else None
        return SGBMConfig(num_disparities=nd, block_size=bs, use_lrc_median=lrc, max_width=max_w)

    def run_current(self) -> None:
        if self.cur_left is None or self.cur_right is None:
            return
        q_thr = self.sl_qthr.value() / 100.0
        v_thr = self.sl_vthr.value() / 100.0
        cfg = self._build_sgbm_cfg()
        res = self.pipeline.run(
            self.cur_left, self.cur_right,
            sgbm_config=cfg, calib=self.cur_calib,
            quality_threshold=q_thr, min_valid_ratio=v_thr,
            diagnostic_sgbm=True,
        )
        self.vp_left.set_bgr(res["left_bgr"])
        self.vp_right.set_bgr(res["right_bgr"])

        disp = res["disparity"]
        mask = res["valid_mask"]
        if disp is not None and mask is not None:
            col = colorize_disparity(disp, mask, vmax=float(cfg.num_disparities) * 0.85)
            self.vp_disp.set_bgr(col)
            if res["depth"] is not None:
                d_col = colorize_disparity(res["depth"], np.isfinite(res["depth"]))
                self.vp_mask.set_bgr(d_col)
            else:
                m_img = cv2.cvtColor((mask.astype(np.uint8) * 255), cv2.COLOR_GRAY2BGR)
                self.vp_mask.set_bgr(m_img)

        dc = res["decision_code"]
        color = EMERALD if dc == "accepted" else (CRIMSON if dc == "cnn_reject" else AMBER)
        self.lbl_decision.setText(f"● {res['status']}")
        self.lbl_decision.setStyleSheet(f"color: rgba({color.red()},{color.green()},{color.blue()},255); background: transparent;")
        self.lbl_cnn_prob.setText(f"CNN 异常概率：{res['cnn_probability']:.4f}  (阈值 {q_thr:.2f})")
        vr = res["sgbm_valid_ratio"]
        self.lbl_valid_ratio.setText(f"SGBM 有效比例：{(vr or 0)*100:.2f}%  (下限 {v_thr*100:.0f}%)")
        dm = float(np.nanmean(disp)) if disp is not None and np.any(np.isfinite(disp)) else 0.0
        self.lbl_disp_stat.setText(f"视差均值：{dm:.2f} px  |  耗时：{res['runtime_ms']:.1f} ms")
        self.lbl_depth_note.setText(str(res["depth_note"]))

    def _run_degradation_preview(self) -> None:
        if self.cur_left is None or self.cur_right is None:
            return
        kind = self.combo_deg.currentData()
        cfg = self._build_sgbm_cfg()
        rng = np.random.default_rng(42)

        res_n = self.pipeline.run(self.cur_left, self.cur_right, sgbm_config=cfg, diagnostic_sgbm=True)
        if kind == "normal":
            l_a, r_a = self.cur_left.copy(), self.cur_right.copy()
        else:
            l_a, r_a = apply_synthetic_degradation(self.cur_left, self.cur_right, kind, rng)
        res_a = self.pipeline.run(l_a, r_a, sgbm_config=cfg, diagnostic_sgbm=True)

        self.vp_deg_norm.set_bgr(res_n["left_bgr"])
        self.vp_deg_norm_d.set_bgr(colorize_disparity(res_n["disparity"], res_n["valid_mask"], vmax=float(cfg.num_disparities) * 0.85))
        self.vp_deg_abn.set_bgr(res_a["left_bgr"])
        self.vp_deg_abn_d.set_bgr(colorize_disparity(res_a["disparity"], res_a["valid_mask"], vmax=float(cfg.num_disparities) * 0.85))

        self.lbl_deg_summary.setText(
            f"【正常原图】\n"
            f"CNN 异常概率：{res_n['cnn_probability']:.4f}\n"
            f"SGBM 有效率：{(res_n['sgbm_valid_ratio'] or 0)*100:.1f}%\n"
            f"判定：{res_n['status']}\n\n"
            f"【{DEGRADATION_CN[kind]}】\n"
            f"CNN 异常概率：{res_a['cnn_probability']:.4f}\n"
            f"SGBM 有效率：{(res_a['sgbm_valid_ratio'] or 0)*100:.1f}%\n"
            f"判定：{res_a['status']}"
        )


def main() -> None:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication.instance() or QApplication(sys.argv)
    register_system_fonts()
    win = PolarStereoLiteApp()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
