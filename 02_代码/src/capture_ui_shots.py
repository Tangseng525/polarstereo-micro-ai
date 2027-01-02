# -*- coding: utf-8 -*-
"""自动采集「LCPG OPTICAL BENCH」离线桌面端多视角高清截图（含最大化与 3D 视图验证）。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

SRC = Path(__file__).resolve().parent
CODE_ROOT = SRC.parent
REPO_ROOT = CODE_ROOT.parent
OUT_SHOT = REPO_ROOT / "06_截图"
DOC_ASSET = REPO_ROOT / "docs" / "assets"
PREVIEW_DIR = CODE_ROOT / "outputs" / "_pdf_preview"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from desktop_app import PolarStereoLiteApp  # noqa: E402
from studio_theme import register_system_fonts  # noqa: E402


def _grab(win, *paths: Path) -> None:
    QApplication.processEvents()
    pm = win.grab()
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        pm.save(str(path), "PNG")
        print(f"[截图] {path}")


def _select_preset(win: PolarStereoLiteApp, substr: str) -> None:
    for k in win.presets:
        if substr in k:
            win.combo_preset.setCurrentText(k)
            QApplication.processEvents()
            return


def main() -> None:
    OUT_SHOT.mkdir(parents=True, exist_ok=True)
    DOC_ASSET.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

    app = QApplication.instance() or QApplication([])
    register_system_fonts()
    win = PolarStereoLiteApp()
    win.resize(1600, 960)
    win.show()

    # 1. 公开测试集正常放行（Adirondack）
    win.nav.set_active(0)
    win.btn_view_2d.click()
    _select_preset(win, "Adirondack")
    _grab(win, OUT_SHOT / "ui_normal_accepted.png", DOC_ASSET / "ui_normal_accepted.png")

    # 2. 真实显微反射暗场域偏移告警（iron_pit_p17）
    _select_preset(win, "铁板凹坑")
    _grab(win, OUT_SHOT / "ui_real_micro_alert.png", DOC_ASSET / "ui_real_micro_alert.png")

    # 3. 真实显微透射明场合格放行（aspergillus_p16）
    _select_preset(win, "曲霉菌丝")
    _grab(win, OUT_SHOT / "ui_real_micro_accepted.png", DOC_ASSET / "ui_real_micro_accepted.png")

    # 4. 真实显微 3D 交互点云与高度剖面曲线（aspergillus_p16）
    win.btn_view_3d.click()
    _grab(win, OUT_SHOT / "ui_real_micro_3d.png", DOC_ASSET / "ui_real_micro_3d.png")

    # 5. Tab 2 退化对抗对比页（Pipes 错帧）
    win.btn_view_2d.click()
    win.nav.set_active(1)
    _select_preset(win, "Pipes")
    win.deg_chips["misaligned"].click()
    _grab(win, OUT_SHOT / "ui_degradation_compare.png", DOC_ASSET / "ui_degradation_compare.png")

    # 6. 真实显微草履虫放行验证图
    _select_preset(win, "明场单细胞")
    _grab(win, PREVIEW_DIR / "ui_paramecium_accepted.png")

    # 7. 用户真实屏幕 2560x1600@150% 最大化逻辑尺寸（1707x987）验收图
    win.resize(1707, 987)
    win.nav.set_active(0)
    _select_preset(win, "曲霉菌丝")
    _grab(win, PREVIEW_DIR / "ui_maximized_1707x987.png")

    win.nav.set_active(2)
    _grab(win, PREVIEW_DIR / "ui_tab3_max.png")

    win.close()


if __name__ == "__main__":
    main()
