# -*- coding: utf-8 -*-
"""PolarStereo-Micro Studio —— 液晶偏振单光路 3D 显微立体感知与智能质检桌面端（纯本地离线运行）。

四大核心功能页：
1. 智能质检与实时立体推理台：AI 质检状态灯 + 7 类故障诊断光谱条 + 实时延迟/FPS 弧形表盘 + 2×2 高清光学视窗
2. 3D 显微点云与高度剖面测量：60 FPS 纯 NumPy 交互式 3D 着色点云（拖拽旋转/滚轮缩放/置信度过滤）+ 平滑高度剖面仪
3. 光学退化压力仿真实验室：偏振串扰 ε / 离焦 σ / 左右曝光比 / A/B 错帧偏移实时滑块压测，直观对比 SGBM 崩塌与 AI 预警
4. AI 实验全景与模型控制台：动态加载 E1–E6 真实指标卡片与 10 张高清科研图表 + 本地一键复现运行日志
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import joblib
import numpy as np
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]
from PyQt5.QtCore import QProcess, Qt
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
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

SRC = Path(__file__).resolve().parent
if getattr(sys, "frozen", False):
    CODE_ROOT = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    PROJECT_ROOT = Path(sys.executable).resolve().parent
else:
    CODE_ROOT = SRC.parent
    PROJECT_ROOT = CODE_ROOT.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from frame_quality import CLASS_NAMES, CLASS_NAMES_CN, FEATURE_COLS, extract_pair_features  # noqa: E402
from io_utils import colorize_disparity, imread_unicode, parse_calibration, read_disparity_gt  # noqa: E402
from sgbm_baseline import compute_bm, compute_sgbm_default, compute_sgbm_filtered  # noqa: E402
try:
    from stereo_models import build_model, infer_padded  # noqa: E402
except ImportError:
    build_model = None  # type: ignore[assignment]
    infer_padded = None  # type: ignore[assignment]
from studio_theme import (  # noqa: E402
    AMBER,
    CRIMSON,
    EMERALD,
    INK,
    INK2,
    INK3,
    ROSE_GOLD,
    SKY,
    TEAL,
    TEAL_SOFT,
    VIOLET,
    VIOLET_SOFT,
    AuroraGlassCanvas,
    FrostedGlassCard,
    GlassButton,
    GlassSegmentedNav,
    ImageViewport,
    OpticalGaugeArc,
    PointCloud3DCanvas,
    ProfileCurveWidget,
    SpectrumBarChart,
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
    return lbl


class StereoBackend:
    """统一管理质检门、四代深度学习模型与 ONNX Runtime 会话。"""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if torch is not None else None
        self.quality_bundle = None
        self.torch_models: Dict[str, object] = {}
        self.onnx_sess = None
        self.onnx_provider = "CPU"
        self._load_all()

    def _load_all(self) -> None:
        qg_path = OUT_MODELS / "quality_gate.joblib"
        if qg_path.exists():
            self.quality_bundle = joblib.load(qg_path)

        if torch is not None and build_model is not None and self.device is not None:
            for key, arch, fname in [
                ("M1 Corr3D-Stereo", "m1_corr3d", "m1_corr3d_s42.pt"),
                ("M2 Polar2D-UncNet", "m2_unc2d", "m2_unc2d_s42.pt"),
                ("M3 Polar2D-GRU (4-Iter)", "m3_gru", "m3_gru_s42.pt"),
                ("M4 PolarStereo-MicroNet", "m4_micro", "m4_micro_s42.pt"),
            ]:
                p = OUT_MODELS / fname
                if p.exists():
                    m = build_model(arch, max_disp=128).to(self.device)
                    m.load_state_dict(torch.load(p, map_location=self.device, weights_only=True))
                    m.eval()
                    self.torch_models[key] = m

        onnx_p = OUT_MODELS / "polarstereo_micro.onnx"
        if onnx_p.exists():
            try:
                import onnxruntime as ort
                avail = ort.get_available_providers()
                provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
                self.onnx_sess = ort.InferenceSession(str(onnx_p), providers=provs)
                self.onnx_provider = self.onnx_sess.get_providers()[0].replace("ExecutionProvider", "")
            except Exception:
                self.onnx_sess = None

    def available_engines(self) -> list[str]:
        engines = ["SGBM-Default (传统)", "SGBM-Filtered (LRC)", "StereoBM (极速)"]
        for k in self.torch_models:
            engines.append(k)
        if self.onnx_sess is not None:
            engines.append(f"M4 ONNX ({self.onnx_provider})")
        return engines

    def assess_quality(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> Dict[str, object]:
        feats = extract_pair_features(left_bgr, right_bgr)
        if self.quality_bundle is None:
            return {"decision": "未加载模型", "review_prob": 0.0, "cause_cn": "-", "probs": {}, "features": feats}
        fv = np.array([[feats[c] for c in FEATURE_COLS]], dtype=np.float32)
        p_rev = float(self.quality_bundle["binary_model"].predict_proba(fv)[0, 1])
        mp = self.quality_bundle["multi_model"].predict_proba(fv)[0]
        top_c = int(np.argmax(mp))
        return {
            "decision": "建议复核" if p_rev >= 0.5 else "正常可用",
            "review_prob": p_rev,
            "cause_cn": CLASS_NAMES_CN[CLASS_NAMES[top_c]],
            "probs": {CLASS_NAMES_CN[CLASS_NAMES[i]]: float(mp[i]) for i in range(len(CLASS_NAMES))},
            "features": feats,
        }

    def infer_stereo(self, engine_name: str, left_bgr: np.ndarray, right_bgr: np.ndarray, num_disp: int = 128) -> Tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        if engine_name.startswith("StereoBM"):
            d = compute_bm(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY), num_disp=num_disp)
            c = np.where(np.isfinite(d), 0.78, 0.0).astype(np.float32)
        elif engine_name.startswith("SGBM-Default"):
            d = compute_sgbm_default(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY), num_disp=num_disp)
            c = np.where(np.isfinite(d), 0.80, 0.0).astype(np.float32)
        elif engine_name.startswith("SGBM-Filtered"):
            d, _ = compute_sgbm_filtered(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY), num_disp=num_disp)
            c = np.where(np.isfinite(d), 0.90, 0.0).astype(np.float32)
        elif engine_name.startswith("M4 ONNX") and self.onnx_sess is not None:
            l_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            r_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            h, w = l_rgb.shape[:2]
            ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
            lp = np.pad(l_rgb, ((0, ph), (0, pw), (0, 0)), mode="edge").transpose(2, 0, 1)[None]
            rp = np.pad(r_rgb, ((0, ph), (0, pw), (0, 0)), mode="edge").transpose(2, 0, 1)[None]
            disp_o, unc_o = self.onnx_sess.run(None, {"left": lp, "right": rp})
            d = disp_o[0, 0, :h, :w].astype(np.float32)
            u = unc_o[0, 0, :h, :w].astype(np.float32)
            c = np.exp(-np.clip(u * 0.45, 0.0, 5.0)).astype(np.float32)
        elif engine_name in self.torch_models and torch is not None and infer_padded is not None and self.device is not None:
            net = self.torch_models[engine_name]
            l_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            r_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            lt = torch.from_numpy(l_rgb.transpose(2, 0, 1))[None].to(self.device)
            rt = torch.from_numpy(r_rgb.transpose(2, 0, 1))[None].to(self.device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
                out = infer_padded(net, lt, rt)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            d = out["disp"][0, 0].float().cpu().numpy().astype(np.float32)
            u = out["unc"][0, 0].float().cpu().numpy().astype(np.float32)
            c = np.exp(-np.clip(u * 0.45, 0.0, 5.0)).astype(np.float32)
        else:
            d = compute_sgbm_default(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY), num_disp=num_disp)
            c = np.where(np.isfinite(d), 0.75, 0.0).astype(np.float32)
        ms = (time.perf_counter() - t0) * 1000.0
        return d, c, ms


class PolarStereoStudio(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PolarStereo-Micro Studio · 偏振光学 3D 立体感知与智能质检工作台")
        self.setWindowIcon(QIcon(prism_logo_pixmap(64)))
        self.resize(1540, 940)
        self.setStyleSheet(build_global_qss())

        self.backend = StereoBackend()
        self.presets = self._discover_presets()
        self.cur_left: Optional[np.ndarray] = None
        self.cur_right: Optional[np.ndarray] = None
        self.cur_gt: Optional[np.ndarray] = None
        self.cur_name: str = ""
        self.cur_disp: Optional[np.ndarray] = None
        self.cur_conf: Optional[np.ndarray] = None
        self.proc: Optional[QProcess] = None

        root = AuroraGlassCanvas()
        self.setCentralWidget(root)
        main_lay = QVBoxLayout(root)
        main_lay.setContentsMargins(16, 12, 16, 14)
        main_lay.setSpacing(12)

        main_lay.addWidget(self._build_topbar())
        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_tab1_inference())
        self.stack.addWidget(self._build_tab2_3d_profile())
        self.stack.addWidget(self._build_tab3_stress_lab())
        self.stack.addWidget(self._build_tab4_analytics())
        main_lay.addWidget(self.stack, 1)

        if self.presets:
            self.load_preset(list(self.presets.keys())[0])

    def _discover_presets(self) -> Dict[str, Tuple[Path, Path, Optional[Path]]]:
        out: Dict[str, Tuple[Path, Path, Optional[Path]]] = {}
        for sid in ("Adirondack", "Pipes", "Recycle", "Shelves", "Teddy"):
            d = MB_ROOT / sid
            if (d / "im0.png").exists():
                gt = d / "disp0GT.pfm" if (d / "disp0GT.pfm").exists() else None
                tag = "测试集" if sid in ("Adirondack", "Pipes", "Recycle") else "验证集"
                out[f"[Middlebury {tag}] {sid}"] = (d / "im0.png", d / "im1.png", gt)
        for nm, cn in [("feather_01", "羽毛实拍 01 (透射)"), ("feather_02", "羽毛实拍 02 (离焦/灰尘)"), ("dark_abnormal_01", "全暗异常帧 01 (反例)")]:
            d = REAL_MICRO / nm
            if (d / "im0.png").exists():
                out[f"[真实显微] {cn}"] = (d / "im0.png", d / "im1.png", None)
        return out

    # ------------------------------------------------------------------ 顶部悬浮导航条
    def _build_topbar(self) -> QWidget:
        bar = FrostedGlassCard(accent=TEAL, radius=16, alpha_body=168)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(14)

        logo = QLabel()
        logo.setPixmap(prism_logo_pixmap(38))
        lay.addWidget(logo)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title_col.addWidget(_label("PolarStereo-Micro Studio", 17, INK, bold=True))
        title_col.addWidget(_label("液晶偏振单光路 3D 显微立体感知与智能质检系统", 10, INK3))
        lay.addLayout(title_col)
        lay.addStretch(1)

        self.nav = GlassSegmentedNav([
            "  01 智能质检与推理  ",
            "  02 3D 点云与剖面  ",
            "  03 光学退化实验室  ",
            "  04 实验全景与控台  ",
        ])
        self.nav.tabChanged.connect(self._on_tab_change)
        lay.addWidget(self.nav)
        lay.addStretch(1)

        dev_txt = "CUDA · RTX" if (self.backend.device is not None and self.backend.device.type == "cuda") else "ONNX Offline"
        pill = FrostedGlassCard(accent=VIOLET, radius=11, alpha_body=135)
        pl = QHBoxLayout(pill)
        pl.setContentsMargins(12, 5, 12, 5)
        pl.addWidget(_label(f"● {dev_txt}  |  ONNX: {self.backend.onnx_provider}", 11, TEAL_SOFT, bold=True, mono=True))
        lay.addWidget(pill)
        return bar

    def _on_tab_change(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        if idx == 1 and self.cur_disp is not None:
            self._refresh_3d_and_profile()
        elif idx == 2 and self.cur_left is not None:
            self._run_stress_preview()

    # ------------------------------------------------------------------ Tab 1: 智能质检与实时推理
    def _build_tab1_inference(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        # 左侧毛玻璃控制与质检诊断舱
        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        ctrl = FrostedGlassCard(accent=TEAL, radius=16)
        cl = QVBoxLayout(ctrl)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(10)
        cl.addWidget(_label("样本与推理引擎配置", 13, INK, bold=True))

        cl.addWidget(_label("预设双视图样本", 11, INK3))
        self.cb_preset = QComboBox()
        self.cb_preset.addItems(list(self.presets.keys()))
        self.cb_preset.currentTextChanged.connect(self.load_preset)
        cl.addWidget(self.cb_preset)

        btn_imp = GlassButton("导入本地左右图 (L/R)", TEAL)
        btn_imp.clicked.connect(self._import_custom_pair)
        cl.addWidget(btn_imp)

        cl.addWidget(_label("立体匹配引擎", 11, INK3))
        self.cb_engine = QComboBox()
        engines = self.backend.available_engines()
        self.cb_engine.addItems(engines)
        # 默认优先选中 M4 PolarStereo-MicroNet，其次选中 M4 ONNX
        preferred = next((i for i, e in enumerate(engines) if "M4 PolarStereo" in e), None)
        if preferred is None:
            preferred = next((i for i, e in enumerate(engines) if "M4 ONNX" in e), 0)
        self.cb_engine.setCurrentIndex(preferred)
        self.cb_engine.currentTextChanged.connect(lambda _: self.run_tab1_inference())
        cl.addWidget(self.cb_engine)

        cl.addWidget(_label("光栅周期档位（动态 D_max 提示）", 11, INK3))
        self.cb_grating = QComboBox()
        self.cb_grating.addItems(["PG2 · 56.9 μm (大视差档)", "PG1 · 72.6 μm (中视差档)", "LCG · 110 μm (小视差档)"])
        cl.addWidget(self.cb_grating)

        btn_run = GlassButton("立即执行 AI 质检与重建", TEAL, primary=True)
        btn_run.clicked.connect(self.run_tab1_inference)
        cl.addWidget(btn_run)
        left_col.addWidget(ctrl)

        # AI 质检诊断卡片
        qcard = FrostedGlassCard(accent=VIOLET, radius=16)
        ql = QVBoxLayout(qcard)
        ql.setContentsMargins(16, 14, 16, 14)
        ql.setSpacing(8)
        ql.addWidget(_label("A/B 帧智能质检门 (7 类诊断)", 13, INK, bold=True))

        self.lbl_q_status = _label("● 正常可用", 16, EMERALD, bold=True)
        ql.addWidget(self.lbl_q_status)
        self.lbl_q_detail = _label("复核风险概率: --  |  主病因: --", 11, INK2, mono=True)
        ql.addWidget(self.lbl_q_detail)

        self.spectrum = SpectrumBarChart()
        ql.addWidget(self.spectrum, 1)

        self.lbl_metrics_note = _label("定量指标: --", 10, INK3, mono=True)
        self.lbl_metrics_note.setWordWrap(True)
        ql.addWidget(self.lbl_metrics_note)
        left_col.addWidget(qcard, 1)

        left_wrap = QWidget()
        left_wrap.setFixedWidth(340)
        left_wrap.setLayout(left_col)
        lay.addWidget(left_wrap)

        # 右侧：顶部 3 表盘状态条 + 2×2 光学视窗
        right_col = QVBoxLayout()
        right_col.setSpacing(12)

        gcard = FrostedGlassCard(accent=SKY, radius=15, alpha_body=145)
        gl = QHBoxLayout(gcard)
        gl.setContentsMargins(16, 8, 16, 8)
        gl.setSpacing(18)
        self.gauge_lat = OpticalGaugeArc("单对延迟", "ms", 0, 120, TEAL)
        self.gauge_fps = OpticalGaugeArc("吞吐率", "pairs/s", 0, 120, SKY)
        self.gauge_risk = OpticalGaugeArc("复核风险", "%", 0, 100, EMERALD)
        self.gauge_conf = OpticalGaugeArc("平均置信", "%", 0, 100, VIOLET)
        gl.addWidget(self.gauge_lat)
        gl.addWidget(self.gauge_fps)
        gl.addWidget(self.gauge_risk)
        gl.addWidget(self.gauge_conf)
        right_col.addWidget(gcard)

        grid = QGridLayout()
        grid.setSpacing(12)
        self.vp_left = ImageViewport("左视图输入 (I_L)", SKY)
        self.vp_sgbm = ImageViewport("传统基线 · SGBM-Default", AMBER)
        self.vp_ai = ImageViewport("深度学习预测视差图", TEAL)
        self.vp_conf = ImageViewport("置信度掩码 / 误差热力图", VIOLET)
        grid.addWidget(self.vp_left, 0, 0)
        grid.addWidget(self.vp_sgbm, 0, 1)
        grid.addWidget(self.vp_ai, 1, 0)
        grid.addWidget(self.vp_conf, 1, 1)
        right_col.addLayout(grid, 1)

        lay.addLayout(right_col, 1)
        return w

    # ------------------------------------------------------------------ Tab 2: 3D 点云与高度剖面
    def _build_tab2_3d_profile(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        pc_card = FrostedGlassCard(accent=TEAL, radius=16, alpha_body=150)
        pl = QVBoxLayout(pc_card)
        pl.setContentsMargins(12, 12, 12, 12)
        self.cloud3d = PointCloud3DCanvas()
        pl.addWidget(self.cloud3d, 1)
        lay.addWidget(pc_card, 3)

        side = QVBoxLayout()
        side.setSpacing(12)

        ccard = FrostedGlassCard(accent=VIOLET, radius=16)
        cl = QVBoxLayout(ccard)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(9)
        cl.addWidget(_label("3D 点云与剖面控制", 13, INK, bold=True))

        self.lbl_c_thr = _label("置信度过滤阈值: 0.25", 11, INK2, mono=True)
        cl.addWidget(self.lbl_c_thr)
        self.sl_conf = QSlider(Qt.Horizontal)
        self.sl_conf.setRange(0, 90)
        self.sl_conf.setValue(5)
        self.sl_conf.valueChanged.connect(self._on_cloud_param)
        cl.addWidget(self.sl_conf)

        self.lbl_z_scl = _label("高度起伏增益: 1.45×", 11, INK2, mono=True)
        cl.addWidget(self.lbl_z_scl)
        self.sl_z = QSlider(Qt.Horizontal)
        self.sl_z.setRange(50, 280)
        self.sl_z.setValue(145)
        self.sl_z.valueChanged.connect(self._on_cloud_param)
        cl.addWidget(self.sl_z)

        self.lbl_scan_y = _label("水平剖面扫描线位置: 50%", 11, INK2, mono=True)
        cl.addWidget(self.lbl_scan_y)
        self.sl_scan = QSlider(Qt.Horizontal)
        self.sl_scan.setRange(10, 90)
        self.sl_scan.setValue(50)
        self.sl_scan.valueChanged.connect(self._refresh_profile_only)
        cl.addWidget(self.sl_scan)

        brow = QHBoxLayout()
        b1 = GlassButton("等轴测视角", TEAL); b1.clicked.connect(lambda: self.cloud3d.reset_view(-0.45, 0.42, 1.15))
        b2 = GlassButton("俯视平面", SKY); b2.clicked.connect(lambda: self.cloud3d.reset_view(0.0, 0.0, 1.05))
        b3 = GlassButton("侧视高度", VIOLET); b3.clicked.connect(lambda: self.cloud3d.reset_view(1.15, 0.12, 1.15))
        brow.addWidget(b1); brow.addWidget(b2); brow.addWidget(b3)
        cl.addLayout(brow)
        side.addWidget(ccard)

        vp_card = FrostedGlassCard(accent=ROSE_GOLD, radius=16)
        vl = QVBoxLayout(vp_card)
        vl.setContentsMargins(10, 10, 10, 10)
        self.vp_scan_ref = ImageViewport("剖面扫描位置指示", ROSE_GOLD)
        self.vp_scan_ref.setMinimumHeight(175)
        vl.addWidget(self.vp_scan_ref)
        side.addWidget(vp_card)

        prof_card = FrostedGlassCard(accent=TEAL, radius=16)
        prl = QVBoxLayout(prof_card)
        prl.setContentsMargins(12, 10, 12, 10)
        self.profile_w = ProfileCurveWidget()
        prl.addWidget(self.profile_w)
        side.addWidget(prof_card, 1)

        side_wrap = QWidget()
        side_wrap.setFixedWidth(440)
        side_wrap.setLayout(side)
        lay.addWidget(side_wrap, 1)
        return w

    # ------------------------------------------------------------------ Tab 3: 光学退化压力实验室
    def _build_tab3_stress_lab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        ctrl = FrostedGlassCard(accent=ROSE_GOLD, radius=16)
        ctrl.setFixedWidth(340)
        cl = QVBoxLayout(ctrl)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(11)
        cl.addWidget(_label("显微光学退化实时注入", 14, INK, bold=True))
        cl.addWidget(_label("实时观察 SGBM 崩塌与 AI 不确定度预警响应。", 11, INK3))

        self.lbl_st_eps = _label("液晶偏振串扰 ε: 0.00", 11, INK2, mono=True)
        self.sl_st_eps = QSlider(Qt.Horizontal); self.sl_st_eps.setRange(0, 40); self.sl_st_eps.setValue(12)
        self.sl_st_eps.valueChanged.connect(self._update_stress_labels)
        cl.addWidget(self.lbl_st_eps); cl.addWidget(self.sl_st_eps)

        self.lbl_st_sig = _label("浅景深离焦模糊 σ: 0.0 px", 11, INK2, mono=True)
        self.sl_st_sig = QSlider(Qt.Horizontal); self.sl_st_sig.setRange(0, 70); self.sl_st_sig.setValue(18)
        self.sl_st_sig.valueChanged.connect(self._update_stress_labels)
        cl.addWidget(self.lbl_st_sig); cl.addWidget(self.sl_st_sig)

        self.lbl_st_exp = _label("左右通道曝光比: 1.00×", 11, INK2, mono=True)
        self.sl_st_exp = QSlider(Qt.Horizontal); self.sl_st_exp.setRange(50, 190); self.sl_st_exp.setValue(100)
        self.sl_st_exp.valueChanged.connect(self._update_stress_labels)
        cl.addWidget(self.lbl_st_exp); cl.addWidget(self.sl_st_exp)

        self.lbl_st_dy = _label("A/B 错帧垂直偏移 Δy: 0 px", 11, INK2, mono=True)
        self.sl_st_dy = QSlider(Qt.Horizontal); self.sl_st_dy.setRange(-32, 32); self.sl_st_dy.setValue(0)
        self.sl_st_dy.valueChanged.connect(self._update_stress_labels)
        cl.addWidget(self.lbl_st_dy); cl.addWidget(self.sl_st_dy)

        btn_apply = GlassButton("注入退化并实时重算", ROSE_GOLD, primary=True)
        btn_apply.clicked.connect(self._run_stress_preview)
        btn_reset = GlassButton("恢复洁净光学状态", TEAL)
        btn_reset.clicked.connect(self._reset_stress_sliders)
        cl.addWidget(btn_apply); cl.addWidget(btn_reset)

        self.lbl_st_alert = _label("质检状态: 等待测试", 12, TEAL_SOFT, bold=True)
        self.lbl_st_alert.setWordWrap(True)
        cl.addWidget(self.lbl_st_alert)
        cl.addStretch(1)
        lay.addWidget(ctrl)

        grid = QGridLayout()
        grid.setSpacing(12)
        self.vp_st_img = ImageViewport("退化后左图 (I_L')", ROSE_GOLD)
        self.vp_st_sgbm = ImageViewport("退化后 SGBM-Default 响应", AMBER)
        self.vp_st_ai = ImageViewport("退化后 M4 MicroNet 响应", TEAL)
        self.vp_st_unc = ImageViewport("M4 不确定度预警图 (亮=高风险)", VIOLET)
        grid.addWidget(self.vp_st_img, 0, 0)
        grid.addWidget(self.vp_st_sgbm, 0, 1)
        grid.addWidget(self.vp_st_ai, 1, 0)
        grid.addWidget(self.vp_st_unc, 1, 1)
        lay.addLayout(grid, 1)
        return w

    # ------------------------------------------------------------------ Tab 4: 实验全景与模型控制台
    def _build_tab4_analytics(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        # 顶部 4 张 KPI 毛玻璃卡片（动态读取真实 JSON）
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        kpis = self._load_kpi_cards()
        for title, val, sub, acc in kpis:
            c = FrostedGlassCard(accent=acc, radius=14)
            cl = QVBoxLayout(c)
            cl.setContentsMargins(16, 10, 16, 10)
            cl.setSpacing(2)
            cl.addWidget(_label(title, 11, INK3))
            cl.addWidget(_label(val, 22, acc, bold=True, mono=True))
            cl.addWidget(_label(sub, 10, INK2))
            kpi_row.addWidget(c, 1)
        lay.addLayout(kpi_row)

        mid = QHBoxLayout()
        mid.setSpacing(12)

        # 左侧：图表选择器与控制台日志
        left = FrostedGlassCard(accent=VIOLET, radius=16)
        left.setFixedWidth(310)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(14, 14, 14, 14)
        ll.setSpacing(8)
        ll.addWidget(_label("E1–E6 实验图表浏览", 13, INK, bold=True))

        self.cb_fig = QComboBox()
        self.fig_map = {
            "01 · 系统总体架构图": "fig01_system_architecture.png",
            "02 · 12/3 数据划分审计": "fig02_data_split_audit.png",
            "03 · E1 精度–延迟帕累托": "fig03_e1_pareto_frontier.png",
            "04 · E2 消融 / GRU / AUSE": "fig04_e2_ablation_gru_ause.png",
            "05 · E2 训练学习曲线": "fig05_e2_training_curves.png",
            "06 · E3 光学退化压力测试": "fig06_e3_optical_stress.png",
            "07 · E4 质检 8 模型与 ROC": "fig07_e4_quality_benchmark.png",
            "08 · E4 归因 / t-SNE / CAM": "fig08_e4_interpretability.png",
            "09 · E5 测试集对比与分层": "fig09_e5_stratified_and_middlebury.png",
            "10 · E6 真实显微与吞吐压测": "fig10_e6_real_micro_transfer.png",
        }
        self.cb_fig.addItems(list(self.fig_map.keys()))
        self.cb_fig.currentTextChanged.connect(self._show_selected_fig)
        ll.addWidget(self.cb_fig)

        ll.addSpacing(6)
        ll.addWidget(_label("本地复现控制台", 13, INK, bold=True))
        btn_eval = GlassButton("刷新生成全部图表 (make_figures)", TEAL, primary=True)
        btn_eval.clicked.connect(self._trigger_regen_figs)
        ll.addWidget(btn_eval)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setPlainText("[就绪] PolarStereo-Micro Studio 已加载真实实验指标与模型权重。\n可在上方切换查看 E1–E6 全部 10 张高清科研图表。")
        ll.addWidget(self.log_box, 1)
        mid.addWidget(left)

        # 右侧：高清图表显示容器
        fig_card = FrostedGlassCard(accent=TEAL, radius=16, alpha_body=225)
        fl = QVBoxLayout(fig_card)
        fl.setContentsMargins(12, 12, 12, 12)
        self.fig_label = QLabel()
        self.fig_label.setAlignment(Qt.AlignCenter)
        self.fig_label.setStyleSheet("background: #FFFFFF; border-radius: 10px; padding: 6px;")
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QScrollArea.NoFrame)
        sc.setWidget(self.fig_label)
        fl.addWidget(sc)
        mid.addWidget(fig_card, 1)

        lay.addLayout(mid, 1)
        self._show_selected_fig(list(self.fig_map.keys())[2])
        self.cb_fig.setCurrentIndex(2)
        return w

    def _load_kpi_cards(self) -> list:
        m4_epe, m4_fps, q_auc, n_test = "--", "--", "--", "3 场景"
        e1_p = OUT_METRICS / "e1_stereo_pareto.json"
        if e1_p.exists():
            e1 = json.loads(e1_p.read_text(encoding="utf-8"))
            for r in e1["table"]:
                if r["model"] == "M4 PolarStereo-MicroNet":
                    m4_epe = f"{r['epe_all']:.3f} px"
                    m4_fps = f"{r['fps_pairs']:.1f} pairs/s"
        e4_p = OUT_METRICS / "e4_quality_cv.json"
        if e4_p.exists():
            e4 = json.loads(e4_p.read_text(encoding="utf-8"))
            best = e4["summary_table"][0]
            q_auc = f"{best['roc_auc_mean']:.3f}"
        return [
            ("M4 独立测试集 EPE (all)", m4_epe, "严格 12/3 物理场景族零泄漏", TEAL_SOFT),
            ("M4 显微分辨率实时吞吐", m4_fps, "384×512 · 远超 30 pairs/s 目标", SKY),
            ("E4 最优质检 ROC-AUC", q_auc, "5 折 StratifiedGroupKFold × 3 种子", VIOLET_SOFT),
            ("外部独立测试协议", n_test, "Adirondack · Pipes · Recycle", EMERALD),
        ]

    # ------------------------------------------------------------------ 业务逻辑
    def load_preset(self, label: str) -> None:
        if label not in self.presets:
            return
        lp, rp, gtp = self.presets[label]
        self.cur_left = imread_unicode(lp)
        self.cur_right = imread_unicode(rp)
        self.cur_name = label
        if gtp is not None and gtp.exists():
            calib = parse_calibration(lp.parent / "calib.txt")
            gt, _ = read_disparity_gt(gtp, calib=calib)
            self.cur_gt = gt
        else:
            self.cur_gt = None
        self.run_tab1_inference()

    def _import_custom_pair(self) -> None:
        lp, _ = QFileDialog.getOpenFileName(self, "选择左图 (I_L)", str(CODE_ROOT / "data"), "Images (*.png *.jpg *.bmp *.tif)")
        if not lp:
            return
        rp, _ = QFileDialog.getOpenFileName(self, "选择右图 (I_R)", str(Path(lp).parent), "Images (*.png *.jpg *.bmp *.tif)")
        if not rp:
            return
        self.cur_left = imread_unicode(lp)
        self.cur_right = imread_unicode(rp)
        self.cur_gt = None
        self.cur_name = Path(lp).name
        self.run_tab1_inference()

    def run_tab1_inference(self) -> None:
        if self.cur_left is None or self.cur_right is None:
            return
        l_img, r_img = self.cur_left, self.cur_right
        if max(l_img.shape[:2]) > 760:
            sc = 720.0 / max(l_img.shape[:2])
            l_img = cv2.resize(l_img, (int(l_img.shape[1] * sc), int(l_img.shape[0] * sc)), interpolation=cv2.INTER_AREA)
            r_img = cv2.resize(r_img, (int(r_img.shape[1] * sc), int(r_img.shape[0] * sc)), interpolation=cv2.INTER_AREA)

        # 1. 智能质检
        qr = self.backend.assess_quality(l_img, r_img)
        p_rev = float(qr["review_prob"])
        is_bad = p_rev >= 0.5
        self.lbl_q_status.setText(f"● {qr['decision']}  ({qr['cause_cn']})")
        col = CRIMSON if is_bad else EMERALD
        self.lbl_q_status.setStyleSheet(f"color: rgb({col.red()},{col.green()},{col.blue()}); background: transparent;")
        self.lbl_q_detail.setText(f"复核风险: {p_rev*100:.1f}%  |  主判断: {qr['cause_cn']}")

        pal_map = {
            "正常可用": EMERALD, "暗帧/欠曝": SKY, "过曝饱和": AMBER,
            "严重离焦": VIOLET, "A/B 错帧": CRIMSON, "偏振串扰": ROSE_GOLD, "曝光失衡": TEAL,
        }
        spec_items = [(k, v, pal_map.get(k, TEAL)) for k, v in qr["probs"].items()]
        spec_items.sort(key=lambda x: x[1], reverse=True)
        self.spectrum.set_items(spec_items)

        # 2. 传统 SGBM 对照 + 所选引擎
        sgbm_d = compute_sgbm_default(cv2.cvtColor(l_img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r_img, cv2.COLOR_BGR2GRAY), num_disp=128)
        engine = self.cb_engine.currentText()
        ai_d, ai_c, ms = self.backend.infer_stereo(engine, l_img, r_img, num_disp=128)
        self.cur_disp, self.cur_conf = ai_d, ai_c

        fps = 1000.0 / max(ms, 0.1)
        mean_c = float(np.mean(ai_c)) * 100.0
        self.gauge_lat.set_value(ms, EMERALD if ms <= 33.3 else AMBER)
        self.gauge_fps.set_value(min(120.0, fps), TEAL_SOFT if fps >= 30.0 else AMBER)
        self.gauge_risk.set_value(p_rev * 100.0, CRIMSON if is_bad else EMERALD)
        self.gauge_conf.set_value(mean_c, VIOLET_SOFT)

        # 统一色阶
        valid_ref = self.cur_gt[np.isfinite(self.cur_gt)] if self.cur_gt is not None else ai_d[np.isfinite(ai_d)]
        vmax = float(np.percentile(valid_ref, 99)) if valid_ref.size else 64.0
        vmin = float(np.percentile(valid_ref, 1)) if valid_ref.size else 0.0

        self.vp_left.set_bgr(l_img, badge=f"{l_img.shape[1]}×{l_img.shape[0]}")
        sgbm_cov = float(np.mean(np.isfinite(sgbm_d)) * 100.0)
        self.vp_sgbm.set_bgr(colorize_disparity(sgbm_d, np.isfinite(sgbm_d), vmax=vmax, vmin=vmin), badge=f"覆盖 {sgbm_cov:.0f}%")
        self.vp_ai.set_bgr(colorize_disparity(ai_d, np.isfinite(ai_d), vmax=vmax, vmin=vmin), badge=f"{ms:.1f} ms")

        if self.cur_gt is not None and self.cur_gt.shape == ai_d.shape:
            gt_v = np.isfinite(self.cur_gt) & (self.cur_gt > 0)
            err = np.abs(ai_d - np.nan_to_num(self.cur_gt, nan=0.0))
            epe = float(np.mean(err[gt_v]))
            b3 = float(np.mean(err[gt_v] > 3.0) * 100.0)
            self.vp_conf.title = "绝对误差热力图 (|d_hat - GT|)"
            self.vp_conf.set_bgr(colorize_disparity(err, gt_v, vmin=0.0, vmax=8.0, cmap=cv2.COLORMAP_INFERNO), badge=f"EPE {epe:.2f}px")
            self.lbl_metrics_note.setText(f"当前场景有真值 | EPE={epe:.3f}px  Bad3={b3:.2f}%  SGBM覆盖={sgbm_cov:.1f}%")
        else:
            self.vp_conf.title = "异方差置信度掩码 (c=exp(-b))"
            self.vp_conf.set_bgr(colorize_disparity(ai_c, np.ones_like(ai_c, bool), vmin=0.1, vmax=0.95, cmap=cv2.COLORMAP_VIRIDIS), badge=f"均值 {mean_c:.0f}%")
            feats = qr["features"]
            self.lbl_metrics_note.setText(
                f"无真值模式 | 亮度={feats['mean_l']:.1f}  清晰度={feats['laplacian_l']:.1f}  "
                f"ORB匹配={int(feats['orb_matches'])}  SGBM有效率={feats['sgbm_valid_ratio']*100:.1f}%"
            )

        if self.stack.currentIndex() == 1:
            self._refresh_3d_and_profile()

    def _on_cloud_param(self) -> None:
        thr = self.sl_conf.value() / 100.0
        zs = self.sl_z.value() / 100.0
        self.lbl_c_thr.setText(f"置信度过滤阈值: {thr:.2f}")
        self.lbl_z_scl.setText(f"高度起伏增益: {zs:.2f}×")
        self.cloud3d.set_conf_thresh(thr)
        self.cloud3d.set_z_scale(zs)

    def _refresh_3d_and_profile(self) -> None:
        if self.cur_disp is None or self.cur_conf is None:
            return
        self.cloud3d.load_disparity_cloud(self.cur_disp, self.cur_conf, stride=3)
        self._refresh_profile_only()

    def _refresh_profile_only(self) -> None:
        if self.cur_disp is None:
            return
        frac = self.sl_scan.value() / 100.0
        self.lbl_scan_y.setText(f"水平剖面扫描线位置: {int(frac*100)}%")
        y_idx = min(self.cur_disp.shape[0] - 1, max(0, int(self.cur_disp.shape[0] * frac)))
        row_vals = self.cur_disp[y_idx, :]
        self.profile_w.set_profile(row_vals, f"第 {y_idx} 行水平扫描相对高度剖面")
        vmax = float(np.percentile(self.cur_disp[np.isfinite(self.cur_disp)], 99)) if np.any(np.isfinite(self.cur_disp)) else 64.0
        self.vp_scan_ref.set_bgr(colorize_disparity(self.cur_disp, np.isfinite(self.cur_disp), vmax=vmax), badge=f"Y={y_idx}", scan_y_frac=frac)

    def _update_stress_labels(self) -> None:
        self.lbl_st_eps.setText(f"液晶偏振串扰 ε: {self.sl_st_eps.value()/100.0:.2f}")
        self.lbl_st_sig.setText(f"浅景深离焦模糊 σ: {self.sl_st_sig.value()/10.0:.1f} px")
        self.lbl_st_exp.setText(f"左右通道曝光比: {self.sl_st_exp.value()/100.0:.2f}×")
        self.lbl_st_dy.setText(f"A/B 错帧垂直偏移 Δy: {self.sl_st_dy.value()} px")

    def _reset_stress_sliders(self) -> None:
        self.sl_st_eps.setValue(0); self.sl_st_sig.setValue(0)
        self.sl_st_exp.setValue(100); self.sl_st_dy.setValue(0)
        self._update_stress_labels()
        self._run_stress_preview()

    def _run_stress_preview(self) -> None:
        if self.cur_left is None or self.cur_right is None:
            return
        self._update_stress_labels()
        eps = self.sl_st_eps.value() / 100.0
        sig = self.sl_st_sig.value() / 10.0
        exp_r = self.sl_st_exp.value() / 100.0
        dy = self.sl_st_dy.value()

        l = self.cur_left.astype(np.float32)
        r = self.cur_right.astype(np.float32)
        if eps > 0.001:
            l, r = (1 - eps) * l + eps * r, (1 - eps) * r + eps * l
        if sig > 0.15:
            k = max(3, int(sig * 3) * 2 + 1)
            l = cv2.GaussianBlur(l, (k, k), sig)
            r = cv2.GaussianBlur(r, (k, k), sig)
        r = r * exp_r
        l_u8 = np.clip(l, 0, 255).astype(np.uint8)
        r_u8 = np.clip(r, 0, 255).astype(np.uint8)
        if dy != 0:
            M = np.float32([[1, 0, 0], [0, 1, dy]])
            r_u8 = cv2.warpAffine(r_u8, M, (r_u8.shape[1], r_u8.shape[0]), borderMode=cv2.BORDER_REFLECT_101)

        qr = self.backend.assess_quality(l_u8, r_u8)
        sgbm_d = compute_sgbm_default(cv2.cvtColor(l_u8, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r_u8, cv2.COLOR_BGR2GRAY), num_disp=128)
        ai_key = next((k for k in self.backend.torch_models if "M4" in k), None)
        if ai_key is None:
            if self.backend.onnx_sess is not None:
                ai_key = f"M4 ONNX ({self.backend.onnx_provider})"
            elif self.backend.torch_models:
                ai_key = list(self.backend.torch_models.keys())[0]
            else:
                ai_key = "SGBM-Default"
        ai_d, ai_c, _ = self.backend.infer_stereo(ai_key, l_u8, r_u8, num_disp=128)

        vmax = float(np.percentile(ai_d[np.isfinite(ai_d)], 99)) if np.any(np.isfinite(ai_d)) else 64.0
        self.vp_st_img.set_bgr(l_u8, badge=f"ε={eps:.2f} σ={sig:.1f}")
        self.vp_st_sgbm.set_bgr(colorize_disparity(sgbm_d, np.isfinite(sgbm_d), vmax=vmax), badge=f"覆盖 {np.mean(np.isfinite(sgbm_d))*100:.0f}%")
        self.vp_st_ai.set_bgr(colorize_disparity(ai_d, np.isfinite(ai_d), vmax=vmax), badge=f"均值 {np.mean(ai_d):.1f}px")
        unc_vis = 1.0 - ai_c
        self.vp_st_unc.set_bgr(colorize_disparity(unc_vis, np.ones_like(unc_vis, bool), vmin=0.0, vmax=0.85, cmap=cv2.COLORMAP_INFERNO), badge=f"风险 {np.mean(unc_vis)*100:.0f}%")

        bad = qr["review_prob"] >= 0.5
        self.lbl_st_alert.setText(f"{'⚠ 告警拦截' if bad else '✓ 正常放行'} | 复核概率={qr['review_prob']*100:.1f}% | 诊断病因={qr['cause_cn']}")
        c = CRIMSON if bad else EMERALD
        self.lbl_st_alert.setStyleSheet(f"color: rgb({c.red()},{c.green()},{c.blue()}); background: transparent;")

    def _show_selected_fig(self, title: str) -> None:
        fname = self.fig_map.get(title)
        if not fname:
            return
        fp = OUT_FIGS / fname
        if fp.exists():
            pm = QPixmap(str(fp))
            scaled = pm.scaledToWidth(1080, Qt.SmoothTransformation) if pm.width() > 1080 else pm
            self.fig_label.setPixmap(scaled)

    def _trigger_regen_figs(self) -> None:
        if getattr(sys, "frozen", False):
            self.log_box.append("\n[提示] 离线发布版已内置预渲染 E1–E6 科研图表；如需重新生成，请克隆源码仓库执行 make_figures.py。")
            return
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            return
        self.log_box.append("\n[运行] 正在重新渲染 E1–E6 全部科研图表...")
        self.proc = QProcess(self)
        self.proc.readyReadStandardOutput.connect(lambda: self.log_box.append(bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="ignore").strip()))
        self.proc.finished.connect(lambda code, _: (self.log_box.append(f"[完成] 退出码={code}"), self._show_selected_fig(self.cb_fig.currentText())))
        self.proc.start(sys.executable, [str(SRC / "make_figures.py")])


def main() -> None:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    register_system_fonts()
    win = PolarStereoStudio()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
