# -*- coding: utf-8 -*-
"""自动采集精简双模块桌面端高清截图（正常放行 / 异常告警 / 真实显微）。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

SRC = Path(__file__).resolve().parent
CODE_ROOT = SRC.parent
REPO_ROOT = CODE_ROOT.parent
OUT_SHOT = REPO_ROOT / "06_截图"
DOC_ASSET = REPO_ROOT / "docs" / "assets"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from desktop_app import PolarStereoLiteApp  # noqa: E402
from studio_theme import register_system_fonts  # noqa: E402


def _grab(win, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    QApplication.processEvents()
    pm = win.grab()
    pm.save(str(path), "PNG")
    print(f"[截图] {path}")


def main() -> None:
    OUT_SHOT.mkdir(parents=True, exist_ok=True)
    DOC_ASSET.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    register_system_fonts()
    win = PolarStereoLiteApp()
    win.resize(1460, 880)
    win.show()

    # 1. 正常放行（Adirondack）
    win.nav.set_active(0)
    for k in win.presets:
        if "Adirondack" in k:
            win.combo_preset.setCurrentText(k)
            break
    _grab(win, OUT_SHOT / "ui_normal_accepted.png")
    _grab(win, DOC_ASSET / "ui_normal_accepted.png")

    # 2. 真实显微异常拦截（dark_abnormal_01）
    for k in win.presets:
        if "全暗异常帧" in k:
            win.combo_preset.setCurrentText(k)
            break
    _grab(win, OUT_SHOT / "ui_real_micro_alert.png")
    _grab(win, DOC_ASSET / "ui_real_micro_alert.png")

    # 3. 退化对比页（错帧 / 偏振串扰）
    win.nav.set_active(1)
    for k in win.presets:
        if "Pipes" in k:
            win.combo_preset.setCurrentText(k)
            break
    idx_mis = win.combo_deg.findData("misaligned")
    if idx_mis >= 0:
        win.combo_deg.setCurrentIndex(idx_mis)
    _grab(win, OUT_SHOT / "ui_degradation_compare.png")
    _grab(win, DOC_ASSET / "ui_degradation_compare.png")

    win.close()


if __name__ == "__main__":
    main()
